//! Stage 2 ThinLTO miss-partition runner: decode, Phase O, whole-program B1, ABI planning,
//! miss batch lowering, and clean partition persistence.

use std::borrow::{Borrow, Cow};
use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::sync::Arc;

use mires_jir_ssa::repr::{Func, PreAbi, VerifiedFunc};
use mires_object::index_vec::IndexVec;
use mires_object::item::AllocatorProvider;
use mires_object::jir::hash::{Hash128, Hasher128};
use mires_object::jir::interns::Interns;
use mires_object::jir::semantic::{Body, BodySemantic, CallSemantic, ItemId, StandardOperation};
use mires_object::object::{ItemKind, SectionId};

use crate::analysis::byte_views::ByteViewPlan;
use crate::analysis::heap::partition_facts as heap_partition_facts;
use crate::analysis::heap::TrackedSet;
use crate::daemon::{CachedPreAbiFn, LinkCaches};
use crate::diag::Sink;
use crate::item::{JsName, LinkItem, LinkJir};
use crate::jir::decline::Decline;
use crate::link::compile::fat_region::FatRegionEnv;
use crate::link::compile::{
    B1Step, HeapSnapshot, InstalledStrRegion, NativeContainerModes, WithoutReprBodiesMapGuard,
};
use crate::link::partition::cache::{exe_fingerprint, PartitionCache, ProgramB1Key};
use crate::link::partition::{self, decode_name_set, PartIdx};
use crate::lower::bigint::BigIntNames;
use crate::lower::bstr::{is_fat_str_bridged_nstr_op, FatStrOptCtx};
use crate::lower::js::host::{DropGlueIndex, ItemIndex};
use crate::lower::js::unsize::VtableIndex;
use crate::opt::devirtualize::DevirtStats;
use crate::opt::inline::InlineStats;
use crate::opt::pass_config::{PassConfig, PassGroup};
use crate::opts::Opts;
use crate::plan::abi_flat::AbiPlan;
use crate::plan::enum_repr::EnumReprPlan;
use crate::plan::flat_fields::FlatFieldsPlan;
use crate::plan::flat_i64_array::{compute_post_o_ir_live_set, FlatI64ArrayPlan};
use crate::plan::native_types::ReprOutcome;
use crate::plan::soa_vec::SoaPlan;

use super::super::stage1::{B1StrRegionPlan, ThinLtoPlan, WholeProgramB1Passes};
use super::abi::{
    compute_post_abi_erased_cast_facts, compute_whole_program_post_abi_windowed,
    install_and_rewrite_partition_abis, plan_and_screen_miss_partitions, PartitionAbiInstallCtx,
    PartitionAbiInstallWork, PartitionAbiPlanCtx, PlannedMissAbis, PostAbiWindowedCfg,
    WholeProgramWindowedInput,
};
use super::decode::{decode_for_miss_partitions, MissDecodeCtx, MissDecodeSet};
use super::persist::{persist_clean_miss_partitions, persist_gate, PersistB1Plan, PersistMissCtx};
use super::phase_o::{
    compute_fmt_write_cha_digest, run_miss_partitions_phase_o, PartitionPreAbi, PhaseOCacheCtx,
    PhaseOConfig,
};
use super::post_o_cache::{
    self, CachedArrayIdentityResult, CachedDeadStaticOnceResult, CachedFieldEffectsOptSnapshot,
    CachedInstallFatRegion, CachedInstalledStrRegion, CachedPostOHeapResult,
    CachedPromoteSymbolOnceResult, CachedPruneDropsResult, CachedReactMemoEquivResult,
    CachedReactMemoResult, CachedStageFnDigest, FieldEffectsOptDecision, PostAbiGroupDigestInput,
    PostOB1MemCache, PreONonFnHandoff, StageFnDigests,
};
use super::{
    build_cached_evicted_fn_header, compute_pre_abi_fn_key, finalize_evicted_fn_header,
    finalize_evicted_fn_header_in_place, hash_opt_hash, materialize_defined_and_live,
    object_section_checksum, AbiRewrittenFuncMap, ArrayParamMaps, FreshTypeIndex, MissMode,
    ObjectEnumReprHashCache, PartitionWork, PreAbiFuncMap, ThinLtoHitSpliceState,
    ThinLtoIndexInput, ThinLtoItemOutcome, ThinLtoLowerBatchInput, ThinLtoLowerEnv, ThinLtoLowerer,
    ZERO_HASH,
};

#[derive(Default)]
pub(super) struct ThinLtoAccumulatedStats {
    pub(super) inline_stats: InlineStats,
    pub(super) devirt_stats: DevirtStats,
    pub(super) dce_items: BTreeSet<JsName>,
    pub(super) range_asserts: u64,
    pub(super) range_comparisons: u64,
    pub(super) witnesses_recorded: u64,
    pub(super) witnesses_failed: u64,
    pub(super) abi_json: Option<String>,
    pub(super) react_report: Option<mires_jsast::artifact::ReactArtifactReport>,
}

pub(super) struct ThinLtoMissCtx<'a> {
    pub(super) dcx: &'a Sink,
    pub(super) table: &'a mut BTreeMap<JsName, LinkItem>,
    pub(super) reachable: &'a [JsName],
    pub(super) extra_reachable: &'a [JsName],
    pub(super) extra_live: &'a HashSet<JsName>,
    pub(super) partitions: &'a IndexVec<PartIdx, PartitionWork>,
    pub(super) plan: &'a mut ThinLtoPlan,
    pub(super) opts: &'a Opts,
    pub(super) devirt_policy: crate::link::DevirtWorldPolicy,
    pub(super) runner: &'a dyn ThinLtoLowerer,
    pub(super) cache: Option<&'a PartitionCache>,
    pub(super) ram_caches: Option<&'a LinkCaches>,
    pub(super) bigint_names: Option<&'a BigIntNames>,
}

/// Stage 2 wrapper around the shared [`HeapSnapshot`] plus pre-`native_types` locked container
/// modes so post-O refreshes either commit a compatible `native_types` upgrade or clamp modes.
pub(super) struct Stage2HeapState {
    snapshot: HeapSnapshot,
    locked_modes: NativeContainerModes,
}

impl Stage2HeapState {
    fn from_plan(plan: &ThinLtoPlan) -> Self {
        Self {
            locked_modes: NativeContainerModes::from_heap(&plan.heap),
            snapshot: HeapSnapshot {
                byte_views: plan.byte_views,
                heap: plan.heap.clone(),
                plain_box_only: plan.plain_box_only(),
                windowed_chunk_slice_params: BTreeMap::new(),
                has_int_to_ptr: plan.has_int_to_ptr(),
            },
        }
    }

    fn refresh_from_partition_facts<F: std::borrow::Borrow<Func>>(
        &mut self,
        table: &BTreeMap<JsName, LinkItem>,
        funcs: &BTreeMap<JsName, Result<F, Decline>>,
        plan: &ThinLtoPlan,
        repr_bodies: &BTreeMap<JsName, crate::plan::native_types::NativeBody>,
        opts: &Opts,
    ) {
        let Some(ref facts) = plan.part_heap_facts else {
            return;
        };
        let fact_refs: Vec<&heap_partition_facts::PartitionHeapFacts> = facts.iter().collect();
        let iso_override = if repr_bodies.is_empty() {
            plan.heap_iso_override
        } else {
            None
        };
        let solved =
            heap_partition_facts::solve_heap_and_byte_views_from_partition_facts_with_allocator(
                &fact_refs,
                plan.allocator_provider,
                opts,
                plan.str_prov.is_fat(),
                plan.str_prov.string_observed(),
                repr_bodies,
                iso_override,
            );
        self.snapshot.byte_views = solved.byte_views;
        self.snapshot.heap = solved.analysis.plan;
        if !repr_bodies.is_empty() {
            self.locked_modes.clamp_heap(&mut self.snapshot.heap);
        }
        self.snapshot
            .refresh_post_ssa_enum_fields(table, funcs, Some(&plan.enum_repr));
        self.snapshot.plain_box_only = solved.analysis.plain_box_only;
        self.snapshot.has_int_to_ptr = solved.analysis.has_int_to_ptr;
    }

    fn compute_from_funcs<F: std::borrow::Borrow<Func> + Sync>(
        table: &BTreeMap<JsName, LinkItem>,
        funcs: &BTreeMap<JsName, Result<F, Decline>>,
        repr_bodies: &BTreeMap<JsName, crate::plan::native_types::NativeBody>,
        plan: &ThinLtoPlan,
        opts: &Opts,
        ram_cache: Option<&PostOB1MemCache>,
        digests: Option<&StageFnDigests>,
    ) -> (ByteViewPlan, crate::analysis::heap::HeapAnalysis) {
        let byte_views = crate::analysis::byte_views::analyze_reachable_cached(
            table,
            funcs,
            repr_bodies,
            opts.roots(),
            Some(&plan.pod_flat),
            ram_cache,
            digests,
        );
        let analysis = crate::analysis::heap::analyze_reachable_with_str_prov_and_pod_flat_cached(
            crate::analysis::heap::HeapAnalysisInput {
                table,
                funcs,
                native_bodies: repr_bodies,
                opts,
                byte_views,
                fat_str: plan.str_prov.is_fat(),
                string_provenance_observed: plan.str_prov.string_observed(),
                pod_flat: Some(&plan.pod_flat),
            },
            crate::analysis::heap::HeapAnalysisExtras::PostOThinLto,
            ram_cache,
            digests,
        );
        (byte_views, analysis)
    }

    fn install_from_funcs<F: std::borrow::Borrow<Func> + Sync>(
        &mut self,
        table: &BTreeMap<JsName, LinkItem>,
        funcs: &BTreeMap<JsName, Result<F, Decline>>,
        repr_bodies: &BTreeMap<JsName, crate::plan::native_types::NativeBody>,
        plan: &ThinLtoPlan,
        byte_views: ByteViewPlan,
        analysis: crate::analysis::heap::HeapAnalysis,
    ) {
        self.snapshot.byte_views = byte_views;
        self.snapshot.heap = analysis.plan;
        // Stage 1's pre-O `AddrFreeRefParams` is a sound whole-program greatest fixpoint over all
        // reachable JIR items (including `repr.bodies` callees excluded from `compute_from_funcs`)
        // and matches Section 9 of each partition's Stage 1 cache key. Copy ONLY the addr-free maps
        // so `self.snapshot.heap`'s fresh `HeapPlanExt` (`ptr_world`, per-type `Vec`/`Rc` sets) stays intact.
        self.snapshot.heap.copy_addr_free_maps_from(&plan.heap);
        if !repr_bodies.is_empty() {
            self.locked_modes.clamp_heap(&mut self.snapshot.heap);
        }
        self.snapshot
            .refresh_post_ssa_enum_fields(table, funcs, Some(&plan.enum_repr));
        self.snapshot.plain_box_only = analysis.plain_box_only;
        self.snapshot.has_int_to_ptr = analysis.has_int_to_ptr;
    }

    /// Fast-path install on a `b1_post_o_heap` cache hit: restores cached `smi_u32_fields` and
    /// `split_i64_fields` directly instead of re-running the two full-program post-SSA field scans.
    fn install_from_cached_hit(
        &mut self,
        repr_bodies: &BTreeMap<JsName, crate::plan::native_types::NativeBody>,
        plan: &ThinLtoPlan,
        byte_views: ByteViewPlan,
        analysis: crate::analysis::heap::HeapAnalysis,
        smi_u32_fields: BTreeSet<(mires_object::jir::types::TypeId, u32)>,
        split_i64_fields: BTreeSet<(mires_object::jir::types::TypeId, u32)>,
    ) {
        self.snapshot.byte_views = byte_views;
        self.snapshot.heap = analysis.plan;
        self.snapshot.heap.copy_addr_free_maps_from(&plan.heap);
        if !repr_bodies.is_empty() {
            self.locked_modes.clamp_heap(&mut self.snapshot.heap);
        }
        self.snapshot.heap.set_smi_u32_fields(smi_u32_fields);
        self.snapshot.heap.set_split_i64_fields(split_i64_fields);
        self.snapshot.plain_box_only = analysis.plain_box_only;
        self.snapshot.has_int_to_ptr = analysis.has_int_to_ptr;
    }

    fn refresh_from_funcs<F: std::borrow::Borrow<Func> + Sync>(
        &mut self,
        table: &BTreeMap<JsName, LinkItem>,
        funcs: &BTreeMap<JsName, Result<F, Decline>>,
        repr_bodies: &BTreeMap<JsName, crate::plan::native_types::NativeBody>,
        plan: &ThinLtoPlan,
        opts: &Opts,
    ) {
        let (byte_views, analysis) =
            Self::compute_from_funcs(table, funcs, repr_bodies, plan, opts, None, None);
        self.install_from_funcs(table, funcs, repr_bodies, plan, byte_views, analysis);
    }
}

/// Stage-scoped memoized environment component digests shared across all whole-program B1 passes
/// so unchanged tables (`live`, `defined`, `item_index`, `vtable_index`, `drop_glue_index`,
/// `repr.bodies`, `pod_flat`, `heap`, `roots`, `enum_repr` post-SSA field candidates) are hashed
/// at most once per mutation instead of 4-8 times.
#[derive(Default)]
struct StageEnvDigests {
    live: Option<Hash128>,
    defined: Option<Hash128>,
    item_index: Option<Hash128>,
    vtable_index: Option<Hash128>,
    drop_glue_index: Option<Hash128>,
    repr_bodies: Option<Hash128>,
    repr_keys: Option<Hash128>,
    pod_flat: Option<Hash128>,
    heap: Option<Hash128>,
    roots: Option<Hash128>,
    enum_smi_split: Option<Hash128>,
}

impl StageEnvDigests {
    fn invalidate_live(&mut self) {
        self.live = None;
    }

    fn invalidate_defined(&mut self) {
        self.defined = None;
    }

    fn invalidate_item_index(&mut self) {
        self.item_index = None;
    }

    fn invalidate_repr(&mut self) {
        self.repr_bodies = None;
        self.repr_keys = None;
    }

    fn invalidate_heap(&mut self) {
        self.heap = None;
    }

    fn live(&mut self, live: &BTreeSet<JsName>) -> Hash128 {
        *self.live.get_or_insert_with(|| {
            let mut h = Hasher128::new();
            post_o_cache::hash_name_set(&mut h, live);
            h.finish()
        })
    }

    fn defined(&mut self, defined: &BTreeSet<JsName>) -> Hash128 {
        *self.defined.get_or_insert_with(|| {
            let mut h = Hasher128::new();
            post_o_cache::hash_name_set(&mut h, defined);
            h.finish()
        })
    }

    fn item_index(&mut self, items: &ItemIndex) -> Hash128 {
        *self.item_index.get_or_insert_with(|| {
            let mut h = Hasher128::new();
            post_o_cache::hash_item_index(&mut h, items);
            h.finish()
        })
    }

    fn vtable_index(&mut self, vtables: &VtableIndex) -> Hash128 {
        *self.vtable_index.get_or_insert_with(|| {
            let mut h = Hasher128::new();
            post_o_cache::hash_vtable_index(&mut h, vtables);
            h.finish()
        })
    }

    fn drop_glue_index(&mut self, dg: &DropGlueIndex) -> Hash128 {
        *self.drop_glue_index.get_or_insert_with(|| {
            let mut h = Hasher128::new();
            post_o_cache::hash_drop_glue_index(&mut h, dg);
            h.finish()
        })
    }

    fn repr_bodies(
        &mut self,
        bodies: &BTreeMap<JsName, crate::plan::native_types::NativeBody>,
    ) -> Hash128 {
        *self.repr_bodies.get_or_insert_with(|| {
            let mut h = Hasher128::new();
            post_o_cache::hash_repr_bodies(&mut h, bodies);
            h.finish()
        })
    }

    fn repr_keys(
        &mut self,
        bodies: &BTreeMap<JsName, crate::plan::native_types::NativeBody>,
    ) -> Hash128 {
        *self.repr_keys.get_or_insert_with(|| {
            let mut h = Hasher128::new();
            h.write(&(bodies.len() as u64).to_le_bytes());
            for name in bodies.keys() {
                post_o_cache::hash_str_lp(&mut h, name.as_str());
            }
            h.finish()
        })
    }

    fn pod_flat(&mut self, pod_flat: &crate::plan::pod_flat::PodFlatPlan) -> Hash128 {
        *self.pod_flat.get_or_insert_with(|| {
            let mut h = Hasher128::new();
            post_o_cache::hash_pod_flat_plan(&mut h, pod_flat);
            h.finish()
        })
    }

    fn heap(&mut self, heap: &crate::analysis::heap::HeapPlan) -> Hash128 {
        *self.heap.get_or_insert_with(|| heap.content_digest())
    }

    fn roots(&mut self, roots: &[String]) -> Hash128 {
        *self.roots.get_or_insert_with(|| {
            let mut h = Hasher128::new();
            post_o_cache::hash_roots(&mut h, roots);
            h.finish()
        })
    }

    fn enum_smi_split(&mut self, enum_repr: &EnumReprPlan) -> Hash128 {
        *self.enum_smi_split.get_or_insert_with(|| {
            let mut h = Hasher128::new();
            post_o_cache::hash_type_field_set(&mut h, &enum_repr.smi_u32_fields);
            post_o_cache::hash_type_field_set(&mut h, &enum_repr.split_i64_fields);
            h.finish()
        })
    }
}

pub(super) struct BuiltMissWork {
    miss_offered: Vec<JsName>,
    item_index: ItemIndex,
    drop_glue_index: DropGlueIndex,
    vtable_index: VtableIndex,
    vec_oob_asserts: crate::lower::js::host::VecOobAssertIndex,
    built_funcs: PreAbiFuncMap,
    eff_heap: Stage2HeapState,
    pre_o_mutated: BTreeSet<JsName>,
    pre_abi_hit_names: BTreeSet<JsName>,
    pre_o_digest_ineligible: BTreeSet<JsName>,
    pre_o_non_fn_handoff: Option<PreONonFnHandoff>,
    fresh_type_index: FreshTypeIndex,
}

pub(super) struct PhaseOCollected {
    part_pre_abi: Vec<PartitionPreAbi>,
    part_post_o_keys: Vec<Option<Hash128>>,
    extra_pre_abi: PreAbiFuncMap,
    part_o_witnesses: BTreeMap<PartIdx, (u32, u32)>,
    pre_o_non_fn_handoff: Option<PreONonFnHandoff>,
}

pub(super) struct PostOB1Outputs {
    post_o_witnesses_failed: u32,
    str_region: InstalledStrRegion,
    fat_str_opt: FatStrOptCtx,
    global_windowed: BTreeMap<JsName, u64>,
    part_array_params: Vec<ArrayParamMaps>,
    flat_i64_array: FlatI64ArrayPlan,
    flat_fields: FlatFieldsPlan,
    post_o_digests: Option<StageFnDigests>,
    env_digests: StageEnvDigests,
}

/// Phase-decomposed runner for Stage 2 ThinLTO cache misses.
pub(super) struct ThinLtoMissRunner<'a> {
    dcx: &'a Sink,
    table: &'a mut BTreeMap<JsName, LinkItem>,
    partitions: &'a IndexVec<PartIdx, PartitionWork>,
    plan: &'a mut ThinLtoPlan,
    opts: &'a Opts,
    devirt_policy: crate::link::DevirtWorldPolicy,
    runner: &'a dyn ThinLtoLowerer,
    cache: Option<&'a PartitionCache>,
    ram_caches: Option<&'a LinkCaches>,
    opts_digest: Hash128,
    bigint_names: Option<&'a BigIntNames>,
    spliced: &'a mut ThinLtoHitSpliceState,
    stats: &'a mut ThinLtoAccumulatedStats,
    miss_mode: MissMode,
    defined: BTreeSet<JsName>,
    live: BTreeSet<JsName>,
    reachable_mut: Vec<JsName>,
    extra_miss_offered: Vec<JsName>,
}

fn collect_vec_oob_skip_set(
    table: &BTreeMap<JsName, LinkItem>,
    names: &[JsName],
) -> BTreeSet<JsName> {
    let mut skip = BTreeSet::new();
    for name in names {
        let Some(item) = table.get(name) else {
            continue;
        };
        let Some(BodySemantic::Standard(op)) = item.jir.semantic() else {
            continue;
        };
        if matches!(
            op,
            StandardOperation::VecRemove
                | StandardOperation::VecSwapRemove
                | StandardOperation::VecInsert
                | StandardOperation::VecSplitOff
        ) {
            skip.insert(name.clone());
            if op == StandardOperation::VecInsert {
                for hop in &item.refs {
                    skip.insert(hop.clone());
                    if let Some(hop_item) = table.get(hop) {
                        for hop2 in &hop_item.refs {
                            skip.insert(hop2.clone());
                        }
                    }
                }
            }
        }
    }
    skip
}

fn populate_pre_abi_cache<'a>(
    pre_abi_cache: &crate::daemon::PreAbiFuncMemCache,
    table: &BTreeMap<JsName, LinkItem>,
    opts: &Opts,
    enum_hash_cache: &mut ObjectEnumReprHashCache<'_>,
    vec_oob_skip_set: &BTreeSet<JsName>,
    extra_skip_set: Option<&BTreeSet<JsName>>,
    entries: impl IntoIterator<Item = (&'a JsName, &'a Result<VerifiedFunc<PreAbi>, Decline>)>,
) {
    let load_origins = partition::needs_origins(opts);
    let mut shared_obj_interns: BTreeMap<(Option<Hash128>, Option<Hash128>), Arc<Interns>> =
        BTreeMap::new();
    for (name, res) in entries {
        let Ok(vf) = res else {
            continue;
        };
        if vec_oob_skip_set.contains(name) || extra_skip_set.is_some_and(|skip| skip.contains(name))
        {
            continue;
        }
        let Some(item) = table.get(name) else {
            continue;
        };
        let Some(fn_body) = item.jir.body().and_then(Body::as_fn) else {
            continue;
        };
        let Some(key) = compute_pre_abi_fn_key(item, opts, enum_hash_cache) else {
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
                if let (Some(obj), Some(summary)) =
                    (partition::backing_object(&item.jir), item.jir.summary())
                {
                    match obj.origins(summary) {
                        Ok(Some(origin_table)) => Some(Arc::new(origin_table)),
                        Ok(None) | Err(_) => continue,
                    }
                } else {
                    continue;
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

fn redecode_evicted_repr_bodies(
    table: &mut BTreeMap<JsName, LinkItem>,
    repr_bodies: &BTreeMap<JsName, crate::plan::native_types::NativeBody>,
) {
    for name in repr_bodies.keys() {
        if let Some(item) = table.get_mut(name) {
            if item.jir.fn_header().is_some() {
                if let Err(err) = item.jir.ensure_decoded_fn() {
                    debug_assert!(
                        false,
                        "re-decoding evicted repr body `{}` failed: {err}",
                        name.as_str()
                    );
                }
            }
        }
    }
}

pub(super) fn run_thin_lto_misses(
    ctx: ThinLtoMissCtx<'_>,
    extra_miss_offered: Vec<JsName>,
    spliced: &mut ThinLtoHitSpliceState,
    stats: &mut ThinLtoAccumulatedStats,
) -> Vec<JsName> {
    let runner = ThinLtoMissRunner::new(ctx, extra_miss_offered, spliced, stats);
    runner.run()
}

impl<'a> ThinLtoMissRunner<'a> {
    fn new(
        ctx: ThinLtoMissCtx<'a>,
        extra_miss_offered: Vec<JsName>,
        spliced: &'a mut ThinLtoHitSpliceState,
        stats: &'a mut ThinLtoAccumulatedStats,
    ) -> Self {
        let ThinLtoMissCtx {
            dcx,
            table,
            reachable,
            extra_reachable,
            extra_live,
            partitions,
            plan,
            opts,
            devirt_policy,
            runner,
            cache,
            ram_caches,
            bigint_names,
        } = ctx;
        let opts_digest = if ram_caches.is_some() {
            super::super::stage1::thin_lto_opts_hash_for_policy(opts, devirt_policy)
        } else {
            ZERO_HASH
        };
        let miss_mode = MissMode::from_plan(plan, spliced.outcomes.is_empty());
        let mut reachable_mut = Vec::with_capacity(reachable.len() + extra_reachable.len());
        reachable_mut.extend(reachable.iter().cloned());
        reachable_mut.extend(extra_reachable.iter().cloned());
        let (defined, live) = crate::profile::time("thin_lto.defined_live", || {
            materialize_defined_and_live(table, &reachable_mut, extra_live)
        });
        Self {
            dcx,
            table,
            partitions,
            plan,
            opts,
            devirt_policy,
            runner,
            cache,
            ram_caches,
            opts_digest,
            bigint_names,
            spliced,
            stats,
            miss_mode,
            defined,
            live,
            reachable_mut,
            extra_miss_offered,
        }
    }

    fn run(mut self) -> Vec<JsName> {
        let mut work = self.decode_and_build_work();
        let mut repr = self.run_pre_o_native_types(&mut work);
        let has_custom_allocator = self.table.values().any(|item| {
            matches!(
                item.allocator_provider,
                AllocatorProvider::Custom | AllocatorProvider::Conflict
            )
        });
        let mut collected =
            self.run_phase_o_and_collect(&mut work, &mut repr, has_custom_allocator);
        let post_o =
            self.run_post_o_b1_passes(&mut work, &mut collected, &mut repr, has_custom_allocator);
        self.run_phase_b2_and_phase_c(work, collected, repr, post_o, has_custom_allocator)
    }

    fn decode_and_build_work(&mut self) -> BuiltMissWork {
        // Step 3a: Minimal decode set for miss partitions + their imports/deps/CHA targets.
        let approx_work_count: usize = self
            .spliced
            .miss_indices
            .iter()
            .map(|&idx| {
                let w = &self.partitions[idx];
                w.offered_items.len() + w.slice.inline_imports.len()
            })
            .sum::<usize>()
            + self.extra_miss_offered.len();
        // `indexes::build_scoped_indexes_inner` inspects `item.jir.body()` on `work_names` only
        // when `table.len() > 1024 && work_names.len() * 8 < table.len()`. Skip S3 decode via
        // `LinkJir::EvictedFn` whenever full indexing will run (including all `WholeProgramB1`
        // builds); when scoped indexing runs, decode S3 first and still hit `PreAbiFuncMemCache`
        // to skip `build_funcs`.
        let allow_skip_s3_decode = self.miss_mode.is_whole_program()
            || self.table.len() <= 1024
            || approx_work_count.saturating_mul(8) >= self.table.len();
        let MissDecodeSet {
            miss_offered,
            import_names,
            cha_vtable_names,
            cha_target_methods,
            mut pre_abi_hits,
        } = crate::profile::time("thin_lto.decode_miss", || {
            decode_for_miss_partitions(
                self.table,
                &mut self.reachable_mut,
                &mut self.live,
                &mut self.extra_miss_offered,
                &MissDecodeCtx {
                    dcx: self.dcx,
                    partitions: self.partitions,
                    miss_indices: &self.spliced.miss_indices,
                    plan: self.plan,
                    opts: self.opts,
                    run_whole_program_b1: self.miss_mode.is_whole_program(),
                    pre_abi_cache: self.ram_caches.map(|c| &c.pre_abi_fns),
                    allow_skip_s3_decode,
                },
            )
        });

        // Merge Stage 1 `PreAbiFuncMemCache` hits so Stage 2 honors `vec_oob_skip_set`,
        // `allow_skip_s3_decode` (scoped indexing), and `finalize_evicted_fn_header`.
        if !self.plan.stage1_pre_abi_hits.is_empty() {
            for (name, cached) in std::mem::take(&mut self.plan.stage1_pre_abi_hits) {
                pre_abi_hits.entry(name).or_insert(cached);
            }
        }

        // Build `VerifiedFunc<PreAbi>` for miss items + inline imports + CHA devirt targets.
        let mut build_names: BTreeSet<JsName> = miss_offered.iter().cloned().collect();
        build_names.extend(import_names.iter().cloned());
        build_names.extend(cha_target_methods.iter().cloned());
        if self.opts.is_optimized() && !self.plan.hook_install_reachable {
            for hook in &self.plan.unused_custom_panic_hook_names {
                if self
                    .table
                    .get(hook)
                    .is_some_and(|it| it.jir.has_body_or_header())
                {
                    build_names.insert(hook.clone());
                }
            }
        }
        let build_list: Vec<JsName> = build_names.into_iter().collect();

        // When scoped indexing runs (`!allow_skip_s3_decode`), `build_scoped_indexes_inner`
        // inspects `item.jir.body()` on `build_list`. Re-decode any `EvictedFn` items from Stage 1
        // inside `build_list` and drop their stale `prebuilt_funcs` / `specialized_items` /
        // `pre_abi_hits` entries so rebuilt SSA is paired with the freshly decoded CGU `Interns`
        // rather than a stale `PreAbiFuncMemCache` entry's `StrId`/`BytesId`/`SourceFactId`s.
        if !allow_skip_s3_decode {
            let mut redecode_scoped: Vec<JsName> = Vec::new();
            for name in &build_list {
                if let Some(item) = self.table.get_mut(name) {
                    if matches!(item.jir, LinkJir::EvictedFn { .. }) {
                        let prev = std::mem::take(&mut item.jir);
                        if let LinkJir::EvictedFn {
                            summary, object, ..
                        } = prev
                        {
                            item.jir = LinkJir::Encoded {
                                summary,
                                object,
                                linked_interns: None,
                            };
                            pre_abi_hits.remove(name);
                            self.plan.specialized_items.remove(name);
                            self.plan.prebuilt_funcs.remove(name);
                            redecode_scoped.push(name.clone());
                        }
                    }
                }
            }
            if !redecode_scoped.is_empty() {
                decode_name_set(self.dcx, self.table, &redecode_scoped, self.opts);
            }
        }

        // Fail-closed safeguard for `discover_vec_oob_assert_for_item`: never leave `VecInsert`
        // helpers evicted when `VecInsert` is reachable in `build_list`. Undo any `EvictedFn`
        // (whether from Stage 1 `stage1_pre_abi_hits` or Stage 2 decode), clear its stale
        // `specialized_items` / `prebuilt_funcs` entries so `specialize_miss_enum_repr` always
        // re-specializes the freshly decoded body to match Cold Run 1's `Interns` universe!
        let vec_oob_skip_set = collect_vec_oob_skip_set(self.table, &build_list);
        let vec_oob_undo_hits = undo_evicted_vec_oob_helpers(
            self.dcx,
            self.table,
            self.opts,
            &vec_oob_skip_set,
            &mut pre_abi_hits,
            &mut self.plan.specialized_items,
            &mut self.plan.prebuilt_funcs,
        );

        // Pre-ABI cache hits already carry Stage-1 `enum_repr`-specialized `Arc<Interns>`; mark
        // them specialized so `specialize_miss_enum_repr` never double-specializes them.
        for name in pre_abi_hits.keys() {
            self.plan.specialized_items.insert(name.clone());
        }

        // Specialize `TypeTable`s and `ConstTree`s for every miss item, inline import, CHA target,
        // CHA vtable, undone `vec_oob_skip_set` helper, and miss external dep BEFORE
        // `build_indexes`, `build_funcs`, and Phase O, skipping items already specialized in
        // Stage 1.
        specialize_miss_enum_repr(
            self.table,
            &self.plan.enum_repr,
            &mut self.plan.specialized_items,
            &MissEnumSpecScope {
                build_list: &build_list,
                miss_offered: &miss_offered,
                import_names: &import_names,
                cha_vtable_names: &cha_vtable_names,
                cha_target_methods: &cha_target_methods,
                extra_specialize: &vec_oob_undo_hits,
                partitions: self.partitions,
                miss_indices: &self.spliced.miss_indices,
                whole_program_reachable: self
                    .miss_mode
                    .is_whole_program()
                    .then_some(self.reachable_mut.as_slice()),
            },
        );

        let fresh_type_index = self.evict_conflicting_pre_abi_hits(&build_list, &mut pre_abi_hits);

        let (item_index, drop_glue_index, vtable_index, vec_oob_asserts) =
            crate::profile::time("thin_lto.build_indexes", || {
                self.runner.build_indexes(ThinLtoIndexInput {
                    table: self.table,
                    work_names: &build_list,
                    cha_vtable_names: &cha_vtable_names,
                    summary_vtables: &self.plan.vtables_from_summary,
                    summary_drop_glues: &self.plan.drop_glue_from_summary,
                    any_missing_summary: self.plan.any_missing_summary(),
                })
            });

        let (
            built_funcs,
            really_missing_build_list,
            pre_abi_installed_names,
            stage1_tid_ineligible,
        ) = self.probe_and_build_miss_funcs(
            &build_list,
            &vec_oob_skip_set,
            &mut pre_abi_hits,
            &fresh_type_index,
            &item_index,
            &drop_glue_index,
            &vtable_index,
            &vec_oob_asserts,
        );
        let pre_abi_hit_names: BTreeSet<JsName> = pre_abi_hits.keys().cloned().collect();
        let mut pre_o_digest_ineligible: BTreeSet<JsName> = vec_oob_skip_set;
        pre_o_digest_ineligible.extend(stage1_tid_ineligible);
        pre_o_digest_ineligible.extend(self.plan.unused_custom_panic_hook_names.iter().cloned());
        let mut built_funcs = built_funcs;
        let mut pre_o_mutated: BTreeSet<JsName> = BTreeSet::new();

        let eff_heap = crate::profile::time("thin_lto.pre_o_setup", || {
            if self.miss_mode.is_whole_program()
                && (!really_missing_build_list.is_empty() || !pre_abi_installed_names.is_empty())
            {
                let any_new_tid = really_missing_build_list
                    .iter()
                    .chain(pre_abi_installed_names.iter())
                    .any(|name| {
                        let thin_tid = self
                            .table
                            .get(name)
                            .and_then(|it| it.jir.summary())
                            .and_then(|s| s.thin())
                            .is_some_and(|t| {
                                t.flags
                                    .contains(crate::jir::summary::ThinFlags::HAS_TYPE_ID)
                            });
                        thin_tid
                            || built_funcs
                                .get(name)
                                .and_then(|r| r.as_ref().ok())
                                .zip(self.table.get(name).and_then(|it| it.jir.interns()))
                                .is_some_and(|(func, interns)| {
                                    partition::func_uses_type_id(func, interns)
                                })
                    });
                if any_new_tid {
                    let tid_touched =
                        crate::opt::type_id_fold::fold_const_type_id_branches_tracking(
                            self.table,
                            &self.live,
                            &mut built_funcs,
                            false,
                        );
                    pre_o_mutated.extend(tid_touched);
                }
            }

            if self.opts.is_optimized()
                && !self.plan.hook_install_reachable
                && !self.plan.unused_custom_panic_hook_names.is_empty()
            {
                let folded_hooks = crate::link::compile::fold_unused_custom_panic_hook_in_funcs_for(
                    self.table,
                    &self.plan.unused_custom_panic_hook_names,
                    &mut built_funcs,
                );
                for name in folded_hooks {
                    pre_o_mutated.insert(name.clone());
                    if let Some(item) = self.table.get_mut(&name) {
                        item.refs.clear();
                    }
                }
            }

            let mut eff_heap = Stage2HeapState::from_plan(self.plan);
            if !built_funcs.is_empty() {
                eff_heap.snapshot.refresh_post_ssa_enum_fields(
                    self.table,
                    &built_funcs,
                    Some(&self.plan.enum_repr),
                );
            }
            eff_heap
        });

        BuiltMissWork {
            miss_offered,
            item_index,
            drop_glue_index,
            vtable_index,
            vec_oob_asserts,
            built_funcs,
            eff_heap,
            pre_o_mutated,
            pre_abi_hit_names,
            pre_o_digest_ineligible,
            pre_o_non_fn_handoff: None,
            fresh_type_index,
        }
    }

    /// Builds [`FreshTypeIndex`] over freshly decoded objects and evicts any `PreAbiFuncMemCache`
    /// hits whose cached CGU `Arc<Interns>` disagrees with fresh objects on a shared `TypeId`
    /// (e.g. after adding/removing `impl Drop` or editing struct/enum layout), re-decoding and
    /// re-specializing evicted items from their current objects before `build_indexes` and Phase O.
    fn evict_conflicting_pre_abi_hits(
        &mut self,
        build_list: &[JsName],
        pre_abi_hits: &mut BTreeMap<JsName, Arc<CachedPreAbiFn>>,
    ) -> FreshTypeIndex {
        let has_enum_plan = !self.plan.enum_repr.decisions.is_empty()
            || !self.plan.enum_repr.newtype_erasures.is_empty()
            || !self.plan.enum_repr.immutable_int_tag_enums.is_empty();
        let mut fresh_type_index = if self.ram_caches.is_some() {
            FreshTypeIndex::from_decoded_table(
                self.table,
                &self.plan.specialized_items,
                has_enum_plan,
            )
        } else {
            return FreshTypeIndex::default();
        };
        if pre_abi_hits.is_empty() || fresh_type_index.is_empty() {
            return fresh_type_index;
        }
        let build_set: BTreeSet<&JsName> = build_list.iter().collect();
        let whole_prog = self.miss_mode.is_whole_program();
        loop {
            let mut checked: Vec<(Arc<Interns>, bool)> = Vec::new();
            let mut conflicting_names: Vec<JsName> = Vec::new();
            for (name, cached) in pre_abi_hits.iter() {
                let conflicts = if let Some((_, res)) = checked
                    .iter()
                    .find(|(arc, _)| Arc::ptr_eq(arc, &cached.interns))
                {
                    *res
                } else {
                    let res = fresh_type_index.conflicts_with(&cached.interns);
                    checked.push((Arc::clone(&cached.interns), res));
                    res
                };
                if conflicts {
                    conflicting_names.push(name.clone());
                }
            }
            if conflicting_names.is_empty() {
                break;
            }
            let mut redecode_conflict: Vec<JsName> = Vec::new();
            for name in conflicting_names {
                pre_abi_hits.remove(&name);
                self.plan.specialized_items.remove(&name);
                self.plan.prebuilt_funcs.remove(&name);
                if let Some(item) = self.table.get_mut(&name) {
                    if matches!(item.jir, LinkJir::EvictedFn { .. }) {
                        let prev = std::mem::take(&mut item.jir);
                        if let LinkJir::EvictedFn {
                            summary, object, ..
                        } = prev
                        {
                            item.jir = LinkJir::Encoded {
                                summary,
                                object,
                                linked_interns: None,
                            };
                            if whole_prog || build_set.contains(&name) {
                                redecode_conflict.push(name);
                            }
                        }
                    }
                }
            }
            if redecode_conflict.is_empty() {
                break;
            }
            decode_name_set(self.dcx, self.table, &redecode_conflict, self.opts);
            super::super::stage1::specialize_enum_subset_once(
                self.table,
                &self.plan.enum_repr,
                &redecode_conflict,
                &mut self.plan.specialized_items,
            );
            for name in &redecode_conflict {
                if let Some(item) = self.table.get(name) {
                    fresh_type_index.ingest_item(item);
                }
            }
            if pre_abi_hits.is_empty() {
                break;
            }
        }
        fresh_type_index
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "internal helper bundling Stage-2 index borrows for PreAbiFuncMemCache probing and build_funcs"
    )]
    fn probe_and_build_miss_funcs(
        &mut self,
        build_list: &[JsName],
        vec_oob_skip_set: &BTreeSet<JsName>,
        pre_abi_hits: &mut BTreeMap<JsName, Arc<CachedPreAbiFn>>,
        fresh_type_index: &FreshTypeIndex,
        item_index: &ItemIndex,
        drop_glue_index: &DropGlueIndex,
        vtable_index: &VtableIndex,
        vec_oob_asserts: &crate::lower::js::host::VecOobAssertIndex,
    ) -> (PreAbiFuncMap, Vec<JsName>, Vec<JsName>, Vec<JsName>) {
        let empty_flat_i64_array = FlatI64ArrayPlan::default();
        let empty_flat_fields = FlatFieldsPlan::default();
        let mut built_funcs = std::mem::take(&mut self.plan.prebuilt_funcs);
        let mut enum_hash_cache = ObjectEnumReprHashCache::new(&self.plan.enum_repr);
        let mut stage1_tid_ineligible: Vec<JsName> = Vec::new();

        // Cold `ReleaseSpeed`/`ReleaseSize` builds often construct SSA in Stage 1b/1c
        // (`self.plan.prebuilt_funcs`). Populate `PreAbiFuncMemCache` from pure `prebuilt_funcs`
        // (guaranteed untouched by `type_id_fold` and excluding unused panic-hook targets) so
        // warm 1-line edits hit `PreAbiFuncMemCache` for untouched crates immediately.
        if let Some(pre_abi_cache) = self.ram_caches.map(|c| &c.pre_abi_fns) {
            if !built_funcs.is_empty() {
                let any_stage1_type_id = self.live.iter().any(|name| {
                    self.table
                        .get(name)
                        .and_then(|it| it.jir.summary())
                        .and_then(|s| s.thin())
                        .is_some_and(|t| {
                            t.flags
                                .contains(crate::jir::summary::ThinFlags::HAS_TYPE_ID)
                        })
                }) || built_funcs.iter().any(|(name, res)| {
                    res.as_ref()
                        .ok()
                        .zip(self.table.get(name).and_then(|it| it.jir.interns()))
                        .is_some_and(|(func, interns)| partition::func_uses_type_id(func, interns))
                });
                if !any_stage1_type_id {
                    populate_pre_abi_cache(
                        pre_abi_cache,
                        self.table,
                        self.opts,
                        &mut enum_hash_cache,
                        vec_oob_skip_set,
                        Some(&self.plan.unused_custom_panic_hook_names),
                        built_funcs.iter(),
                    );
                } else {
                    stage1_tid_ineligible.extend(built_funcs.keys().cloned());
                }
            }
        }

        let (pre_abi_installed_names, really_missing_build_list) =
            crate::profile::time("thin_lto.pre_abi_install", || {
                let build_set: BTreeSet<&JsName> = build_list.iter().collect();
                let to_install: Vec<(&JsName, &Arc<CachedPreAbiFn>)> = pre_abi_hits
                    .iter()
                    .filter(|(name, _)| {
                        build_set.contains(name) && !built_funcs.contains_key(*name)
                    })
                    .collect();
                let mut pre_abi_installed_names: Vec<JsName> = Vec::with_capacity(to_install.len());
                if to_install.len() > 32 && crate::par::num_threads() > 1 {
                    let cloned = crate::par::map(&to_install, |&(name, cached)| {
                        (name.clone(), cached.func.clone())
                    });
                    for (name, func) in cloned {
                        built_funcs.insert(name.clone(), Ok(func));
                        pre_abi_installed_names.push(name);
                    }
                } else {
                    for (name, cached) in to_install {
                        built_funcs.insert(name.clone(), Ok(cached.func.clone()));
                        pre_abi_installed_names.push(name.clone());
                    }
                }
                let missing_build_list: Vec<JsName> = build_list
                    .iter()
                    .filter(|name| !built_funcs.contains_key(*name))
                    .cloned()
                    .collect();
                let mut really_missing_build_list: Vec<JsName> =
                    Vec::with_capacity(missing_build_list.len());
                if let Some(pre_abi_cache) = self.ram_caches.map(|c| &c.pre_abi_fns) {
                    let mut checked_interns: Vec<(Arc<Interns>, bool)> = Vec::new();
                    for name in &missing_build_list {
                        if vec_oob_skip_set.contains(name) {
                            really_missing_build_list.push(name.clone());
                            continue;
                        }
                        let hit = self.table.get(name).and_then(|item| {
                            let has_obj = matches!(
                                item.jir,
                                LinkJir::Decoded {
                                    object: Some(_),
                                    ..
                                } | LinkJir::Encoded { .. }
                                    | LinkJir::EvictedFn { .. }
                            );
                            if !has_obj {
                                return None;
                            }
                            let key =
                                compute_pre_abi_fn_key(item, self.opts, &mut enum_hash_cache)?;
                            pre_abi_cache.get(key).filter(|cached| {
                                if key.requires_origins() && cached.origins.is_none() {
                                    return false;
                                }
                                if fresh_type_index.is_empty() {
                                    return true;
                                }
                                let conflicts = if let Some((_, res)) = checked_interns
                                    .iter()
                                    .find(|(arc, _)| Arc::ptr_eq(arc, &cached.interns))
                                {
                                    *res
                                } else {
                                    let res = fresh_type_index.conflicts_with(&cached.interns);
                                    checked_interns.push((Arc::clone(&cached.interns), res));
                                    res
                                };
                                !conflicts
                            })
                        });
                        if let Some(cached) = hit {
                            if let Some(item) = self.table.get_mut(name) {
                                let prev = std::mem::take(&mut item.jir);
                                let (summary, object) = match prev {
                                    LinkJir::Decoded {
                                        summary,
                                        object: Some(object),
                                        ..
                                    }
                                    | LinkJir::Encoded {
                                        summary, object, ..
                                    }
                                    | LinkJir::EvictedFn {
                                        summary, object, ..
                                    } => (summary, object),
                                    other => {
                                        item.jir = other;
                                        really_missing_build_list.push(name.clone());
                                        continue;
                                    }
                                };
                                item.jir = LinkJir::EvictedFn {
                                    summary,
                                    object,
                                    linked_interns: Some(Arc::clone(&cached.interns)),
                                    header: Box::new(cached.base_header.clone()),
                                    origins: cached
                                        .origins
                                        .as_ref()
                                        .map(|o| Box::new((**o).clone())),
                                };
                            }
                            built_funcs.insert(name.clone(), Ok(cached.func.clone()));
                            pre_abi_hits.insert(name.clone(), cached);
                            pre_abi_installed_names.push(name.clone());
                        } else {
                            really_missing_build_list.push(name.clone());
                        }
                    }
                } else {
                    really_missing_build_list = missing_build_list;
                }
                (pre_abi_installed_names, really_missing_build_list)
            });

        if !really_missing_build_list.is_empty() {
            let build_env = ThinLtoLowerEnv {
                opts: self.opts,
                devirt_policy: self.devirt_policy,
                items: item_index,
                drop_glue: drop_glue_index,
                vec_oob_asserts,
                vtables: vtable_index,
                byte_views: self.plan.byte_views,
                heap: &self.plan.heap,
                pod_flat: &self.plan.pod_flat,
                flat_i64_array: &empty_flat_i64_array,
                flat_fields: &empty_flat_fields,
                erased_cast_facts: self.plan.erased_cast_facts.as_ref(),
                enum_repr: &self.plan.enum_repr,
                fat_str: self.plan.fat_str(),
                track_panic_unwind: self.plan.track_panic_unwind(),
            };
            let newly_built = crate::profile::time("thin_lto.build_funcs", || {
                self.runner
                    .build_funcs(self.table, &really_missing_build_list, &build_env)
            });

            // Populate `PreAbiFuncMemCache` BEFORE `type_id_fold` and unused panic-hook folding so
            // cached entries always store pure `build_func` SSA paired with shared `Arc<Interns>`.
            if let Some(pre_abi_cache) = self.ram_caches.map(|c| &c.pre_abi_fns) {
                populate_pre_abi_cache(
                    pre_abi_cache,
                    self.table,
                    self.opts,
                    &mut enum_hash_cache,
                    vec_oob_skip_set,
                    None,
                    newly_built.iter(),
                );
            }

            built_funcs.extend(newly_built);
        }

        // Finalize direct-call `boundary_call_tys` on every `EvictedFn` hit against this link's
        // lowered function set (zero-clone fast path when every direct call is lowered).
        if !pre_abi_hits.is_empty() {
            crate::profile::time("thin_lto.pre_abi_install", || {
                let mut live_jir_fn_ids: HashSet<ItemId> =
                    HashSet::with_capacity(built_funcs.len());
                let mut live_jir_fn_names: HashSet<&str> =
                    HashSet::with_capacity(built_funcs.len() + self.spliced.outcomes.len());
                for (name, res) in &built_funcs {
                    if let Ok(vf) = res {
                        live_jir_fn_ids.insert(vf.item);
                        live_jir_fn_names.insert(name.as_str());
                    }
                }
                for (name, outcome) in &self.spliced.outcomes {
                    if matches!(outcome, ThinLtoItemOutcome::Applied { .. }) {
                        live_jir_fn_names.insert(name.as_str());
                    }
                }
                for (name, cached) in pre_abi_hits.iter() {
                    if let Some(item) = self.table.get_mut(name) {
                        if let LinkJir::EvictedFn { header, .. } = &mut item.jir {
                            finalize_evicted_fn_header_in_place(
                                header,
                                &cached.base_header,
                                &cached.direct_call_boundary_tys,
                                &live_jir_fn_ids,
                                &live_jir_fn_names,
                            );
                        }
                    }
                }
            });
        }

        (
            built_funcs,
            really_missing_build_list,
            pre_abi_installed_names,
            stage1_tid_ineligible,
        )
    }

    #[expect(
        clippy::too_many_lines,
        reason = "runs pre-O native_types planning, symbol-once promotion, and digest/heap invalidation in one stage"
    )]
    fn run_pre_o_native_types(&mut self, work: &mut BuiltMissWork) -> ReprOutcome {
        // Whole-program B1 #1: `plan::native_types` (`Box`/`BTreeMap`/`HashMap`) before Phase O so
        // committed `repr.bodies` are excluded from Phase O inlining and refresh `HeapPlan` before
        // `prune_drops`.
        let strategy = self.miss_mode.strategy();
        let run_native = strategy.runs_whole_program(B1Step::NativeTypes)
            && self.miss_mode.passes().is_some_and(|p| p.native_types);
        if !run_native {
            return ReprOutcome::default();
        }
        // Mirror `monolithic.rs`: promote pure `js_once` initializers and devirtualize immutable /
        // `const LocalKey` `fn`-pointer indirect calls BEFORE `plan::native_types::plan_and_commit`
        // (`rc_cell::plan_and_commit`), so `RefCell` guards spanning `thread_local!` reads see
        // direct callees instead of opaque `RCallee::Indirect` calls.
        let pre_sym_touched =
            if self.opts.is_optimized() && strategy.runs_whole_program(B1Step::DeadStaticOnce) {
                crate::profile::time("thin_lto.b1_pre_repr_promote_symbol_once", || {
                    crate::opt::dead_static_once::promote_pure_symbol_once(
                        self.table,
                        &mut work.built_funcs,
                        &self.live,
                        self.opts,
                        &work.item_index,
                    )
                })
            } else {
                BTreeSet::new()
            };
        if !pre_sym_touched.is_empty() {
            self.stats.dce_items.extend(pre_sym_touched.iter().cloned());
            work.pre_o_mutated.extend(pre_sym_touched.iter().cloned());
        }
        let post_o_cache = self.ram_caches.map(|c| &c.post_o_b1);
        let mut pre_o_non_fn_handoff: Option<PreONonFnHandoff> = None;
        let mut outcome = crate::profile::time("thin_lto.b1_native_types", || {
            if let Some(cache) = post_o_cache {
                let mut pre_o_digests = crate::profile::time("thin_lto.stage_fn_digests", || {
                    type PreOKeyInput<'b> =
                        (&'b JsName, &'b LinkItem, &'b VerifiedFunc<PreAbi>, Hash128);
                    let mut enum_hash_cache = ObjectEnumReprHashCache::new(&self.plan.enum_repr);
                    let mut key_inputs: Vec<PreOKeyInput<'_>> =
                        Vec::with_capacity(work.built_funcs.len());
                    for (name, item) in self.table.iter() {
                        if item.kind != ItemKind::Fn
                            || work.pre_o_mutated.contains(name)
                            || work.pre_o_digest_ineligible.contains(name)
                        {
                            continue;
                        }
                        let Some(Ok(vf)) = work.built_funcs.get(name) else {
                            continue;
                        };
                        let Some(obj) = partition::backing_object(&item.jir) else {
                            continue;
                        };
                        let Some(enum_h) = enum_hash_cache.hash_for_object(obj) else {
                            continue;
                        };
                        key_inputs.push((name, item, vf, enum_h));
                    }
                    let opts = self.opts;
                    let pre_o_fn_keys: Vec<(&JsName, Hash128)> =
                        if key_inputs.len() > 256 && crate::par::num_threads() > 1 {
                            let chunk_size =
                                (key_inputs.len() / (crate::par::num_threads() * 4)).clamp(64, 256);
                            let chunks: Vec<&[PreOKeyInput<'_>]> =
                                key_inputs.chunks(chunk_size).collect();
                            crate::par::map(&chunks, |chunk| {
                            let mut out = Vec::with_capacity(chunk.len());
                            for &(name, item, vf, enum_h) in *chunk {
                                if let Some(fn_key) = compute_pre_o_fn_digest_key_with_enum_hash(
                                    name, item, vf, opts, enum_h,
                                ) {
                                    out.push((name, fn_key));
                                }
                            }
                            out
                        })
                        .into_iter()
                        .flatten()
                        .collect()
                        } else {
                            let mut out = Vec::with_capacity(key_inputs.len());
                            for &(name, item, vf, enum_h) in &key_inputs {
                                if let Some(fn_key) = compute_pre_o_fn_digest_key_with_enum_hash(
                                    name, item, vf, opts, enum_h,
                                ) {
                                    out.push((name, fn_key));
                                }
                            }
                            out
                        };
                    StageFnDigests::compute_pre_o_cached(
                        self.table,
                        &work.built_funcs,
                        cache,
                        &pre_o_fn_keys,
                        |name, item| {
                            (!work.pre_abi_hit_names.contains(name))
                                .then(|| {
                                    compute_trusted_obj_universe_key(
                                        name,
                                        item,
                                        &self.plan.specialized_items,
                                        true,
                                        &mut enum_hash_cache,
                                    )
                                })
                                .flatten()
                        },
                    )
                });
                let mut env_h = Hasher128::new();
                env_h.write(b"mires.b1.pre_o_native_types.v2\0");
                env_h.write(&self.opts_digest.to_bytes());
                env_h.write(&pre_o_digests.universes_digest(&self.live).to_bytes());
                post_o_cache::hash_name_set(&mut env_h, &self.live);
                env_h.write(&work.eff_heap.snapshot.heap.content_digest().to_bytes());
                post_o_cache::hash_drop_glue_index(&mut env_h, &work.drop_glue_index);
                let env_digest = env_h.finish();

                if let Some(cached) = cache.probe_native_types(
                    env_digest,
                    &pre_o_digests.exact,
                    |n, ssa_func| {
                        let exact = pre_o_digests.exact_of(n)?;
                        let item = self.table.get(n)?;
                        let interns = item.jir.interns()?;
                        Some(post_o_cache::compute_func_interns_binding_hash(
                            n,
                            ssa_func.as_func(),
                            item,
                            interns,
                            exact,
                        ))
                    },
                    |n| pre_o_digests.equiv_for_fn(n, self.table, &work.built_funcs),
                ) {
                    pre_o_non_fn_handoff =
                        Some(pre_o_digests.into_pre_o_non_fn_handoff(self.table.len()));
                    return (*cached).clone();
                }

                let repr_live = crate::analysis::heap::filter_live_for_repr(
                    self.table,
                    &work.built_funcs,
                    &self.live,
                    self.opts,
                    &work.eff_heap.snapshot.heap,
                );
                let repr_cx = crate::plan::native_types::ReprCx {
                    opts: self.opts,
                    drop_glue: &work.drop_glue_index,
                    heap: &work.eff_heap.snapshot.heap,
                };
                let computed = crate::plan::native_types::plan_and_commit_cached(
                    self.table,
                    &work.built_funcs,
                    &repr_live,
                    &repr_cx,
                    Some(cache),
                    Some(&pre_o_digests),
                );
                let equiv = pre_o_digests.get_or_compute_all_equiv_cached(
                    self.table,
                    &work.built_funcs,
                    Some(cache),
                );
                cache.insert_native_types(
                    env_digest,
                    Arc::clone(&pre_o_digests.exact),
                    equiv,
                    |n, ssa_func| {
                        let exact = pre_o_digests.exact_of(n)?;
                        let item = self.table.get(n)?;
                        let interns = item.jir.interns()?;
                        Some(post_o_cache::compute_func_interns_binding_hash(
                            n,
                            ssa_func.as_func(),
                            item,
                            interns,
                            exact,
                        ))
                    },
                    Arc::new(computed.clone()),
                );
                pre_o_non_fn_handoff =
                    Some(pre_o_digests.into_pre_o_non_fn_handoff(self.table.len()));
                computed
            } else {
                let repr_live = crate::analysis::heap::filter_live_for_repr(
                    self.table,
                    &work.built_funcs,
                    &self.live,
                    self.opts,
                    &work.eff_heap.snapshot.heap,
                );
                let repr_cx = crate::plan::native_types::ReprCx {
                    opts: self.opts,
                    drop_glue: &work.drop_glue_index,
                    heap: &work.eff_heap.snapshot.heap,
                };
                crate::plan::native_types::plan_and_commit(
                    self.table,
                    &work.built_funcs,
                    &repr_live,
                    &repr_cx,
                )
            }
        });
        if !pre_sym_touched.is_empty() {
            outcome.touched.extend(pre_sym_touched);
        }
        crate::profile::time("thin_lto.b1_native_types_apply", || {
            for (name, ssa_func) in &outcome.ssa_bodies {
                work.built_funcs.insert(name.clone(), Ok(ssa_func.clone()));
                work.pre_o_mutated.insert(name.clone());
            }
            if !outcome.authenticated_random_state_ctors.is_empty() {
                let rs_dirty = crate::profile::time("thin_lto.b1_random_state_dce", || {
                    crate::plan::native_types::eliminate_dead_random_state_calls(
                        self.table,
                        &mut work.built_funcs,
                        &outcome.authenticated_random_state_ctors,
                        &outcome.discarding_hasher_callees,
                    )
                });
                work.pre_o_mutated.extend(rs_dirty);
            }
            if !outcome.bodies.is_empty() {
                if let Some(ref mut handoff) = pre_o_non_fn_handoff {
                    for name in outcome.bodies.keys() {
                        handoff.note_table_item_mutated(name);
                    }
                }
                redecode_evicted_repr_bodies(self.table, &outcome.bodies);
            }
            work.pre_o_non_fn_handoff = pre_o_non_fn_handoff;
            if !outcome.bodies.is_empty() || !outcome.ssa_bodies.is_empty() {
                if outcome.ssa_bodies.is_empty() {
                    work.eff_heap.refresh_from_partition_facts(
                        self.table,
                        &work.built_funcs,
                        self.plan,
                        &outcome.bodies,
                        self.opts,
                    );
                } else {
                    let mut excluded_for_facts = outcome.bodies.clone();
                    for name in outcome.ssa_bodies.keys() {
                        excluded_for_facts.entry(name.clone()).or_insert_with(|| {
                            crate::plan::native_types::NativeBody {
                                parameters: Vec::new(),
                                statements: Vec::new(),
                            }
                        });
                    }
                    work.eff_heap.refresh_from_partition_facts(
                        self.table,
                        &work.built_funcs,
                        self.plan,
                        &excluded_for_facts,
                        self.opts,
                    );
                }
            }
        });
        outcome
    }

    #[expect(
        clippy::too_many_lines,
        reason = "orchestrates Phase O partition prep, parallel execution, post-O key pre-computation, and parallel drop"
    )]
    fn run_phase_o_and_collect(
        &mut self,
        work: &mut BuiltMissWork,
        repr: &mut ReprOutcome,
        has_custom_allocator: bool,
    ) -> PhaseOCollected {
        // Step 3b: Partition-independent Phase O across miss partitions.
        let repr_body_names: BTreeSet<JsName> = repr.bodies.keys().cloned().collect();
        let may_run_fat_region = self
            .miss_mode
            .passes()
            .is_some_and(WholeProgramB1Passes::may_run_fat_region);
        let run_partition_fmt_kernel = self.opts.is_optimized()
            && work.eff_heap.snapshot.heap.native_string_enabled()
            && !self.plan.fat_str()
            && !may_run_fat_region;
        let empty_flat_i64_array = FlatI64ArrayPlan::default();
        let empty_flat_fields = FlatFieldsPlan::default();
        let phase_o_cache = self.ram_caches.map(|c| &c.phase_o_parts);
        let (item_to_part, fmt_write_cha_digest, table_has_vtables, table_fn_count) =
            crate::profile::time("thin_lto.phase_o_prep", || {
                if phase_o_cache.is_some() {
                    let mut item_to_part = BTreeMap::new();
                    for (p_idx, part_work) in self.partitions.iter_enumerated() {
                        for name in &part_work.slice.items {
                            item_to_part.insert(name.clone(), p_idx);
                        }
                    }
                    let fmt_digest = if run_partition_fmt_kernel {
                        compute_fmt_write_cha_digest(self.table, &work.item_index)
                    } else {
                        ZERO_HASH
                    };
                    let mut has_vtables = false;
                    let mut fn_count = 0usize;
                    for item in self.table.values() {
                        match item.kind {
                            ItemKind::Vtable => has_vtables = true,
                            ItemKind::Fn => fn_count += 1,
                            _ => {}
                        }
                    }
                    (item_to_part, fmt_digest, has_vtables, fn_count)
                } else {
                    (BTreeMap::new(), ZERO_HASH, false, 0)
                }
            });
        let phase_o_results = {
            let phase_o_env = ThinLtoLowerEnv {
                opts: self.opts,
                devirt_policy: self.devirt_policy,
                items: &work.item_index,
                drop_glue: &work.drop_glue_index,
                vec_oob_asserts: &work.vec_oob_asserts,
                vtables: &work.vtable_index,
                byte_views: work.eff_heap.snapshot.byte_views,
                heap: &work.eff_heap.snapshot.heap,
                pod_flat: &self.plan.pod_flat,
                flat_i64_array: &empty_flat_i64_array,
                flat_fields: &empty_flat_fields,
                erased_cast_facts: self.plan.erased_cast_facts.as_ref(),
                enum_repr: &self.plan.enum_repr,
                fat_str: self.plan.fat_str(),
                track_panic_unwind: self.plan.track_panic_unwind(),
            };
            let phase_o_cache_ctx = phase_o_cache.map(|cache| PhaseOCacheCtx {
                cache,
                pre_o_mutated: &work.pre_o_mutated,
                opts_digest: self.opts_digest,
                heap_snapshot: &work.eff_heap.snapshot,
                fmt_write_cha_digest,
                table_has_vtables,
                table_fn_count,
                item_to_part: &item_to_part,
                fresh_type_index: &work.fresh_type_index,
            });
            crate::profile::time("thin_lto.phase_o", || {
                run_miss_partitions_phase_o(
                    self.partitions,
                    &self.spliced.miss_indices,
                    &PhaseOConfig {
                        table: self.table,
                        built_funcs: &work.built_funcs,
                        plan: self.plan,
                        env: &phase_o_env,
                        has_custom_allocator,
                        skip_repr_bodies: &repr_body_names,
                        run_partition_fmt_kernel,
                        cache: phase_o_cache_ctx,
                    },
                )
            })
        };

        // Apply each miss partition's Phase O metadata updates strictly to its own disjoint items,
        // compute per-partition Post-O digest keys in parallel, and drop `work.built_funcs` in
        // parallel before post-O B1 passes and partition-local ABI planning.
        crate::profile::time("thin_lto.phase_o_collect", || {
            let mut live_jir_fn_ids_for_evict: Option<(HashSet<ItemId>, HashSet<&str>)> = None;
            let mut part_pre_abi: Vec<PartitionPreAbi> = Vec::with_capacity(phase_o_results.len());
            let mut res_origins_keys_per_part: Vec<BTreeSet<JsName>> =
                Vec::with_capacity(phase_o_results.len());
            let track_owned_in_miss_parts = !self.extra_miss_offered.is_empty();
            let mut owned_in_miss_parts: BTreeSet<JsName> = BTreeSet::new();
            let mut part_o_witnesses: BTreeMap<PartIdx, (u32, u32)> = BTreeMap::new();
            let mut all_fmt_touched: BTreeSet<JsName> = BTreeSet::new();
            let mut post_o_key_enum_cache = self
                .ram_caches
                .map(|_| ObjectEnumReprHashCache::new(&self.plan.enum_repr));
            let mut pre_o_non_fn_handoff = work.pre_o_non_fn_handoff.take();
            for res in phase_o_results {
                part_o_witnesses
                    .insert(res.part_idx, (res.witnesses_recorded, res.witnesses_failed));
                self.stats.witnesses_recorded += u64::from(res.witnesses_recorded);
                self.stats.witnesses_failed += u64::from(res.witnesses_failed);
                self.stats.inline_stats.merge(res.inline_stats);
                self.stats.devirt_stats.applied += res.devirt_stats.applied;
                self.stats.devirt_stats.items.extend(res.devirt_stats.items);
                self.stats.dce_items.extend(res.dce_items);
                all_fmt_touched.extend(res.fmt_touched);

                let res_origins_keys: BTreeSet<JsName> = if post_o_key_enum_cache.is_some() {
                    res.origins.keys().cloned().collect()
                } else {
                    BTreeSet::new()
                };

                for (name, arc) in res.interns {
                    if repr_body_names.contains(&name) {
                        continue;
                    }
                    if let Some(item) = self.table.get_mut(&name) {
                        if item.kind != ItemKind::Fn
                            || (res.cached_intern_items.contains(&name)
                                && !res.funcs.get(&name).is_some_and(Result::is_ok))
                        {
                            continue;
                        }
                        if res.cached_intern_items.contains(&name)
                            && matches!(
                                item.jir,
                                LinkJir::Decoded {
                                    object: Some(_),
                                    ..
                                }
                            )
                            && item
                                .jir
                                .interns()
                                .is_none_or(|cur| !std::ptr::eq(cur, arc.as_ref()))
                        {
                            let (live_ids, live_name_strs) = live_jir_fn_ids_for_evict
                                .get_or_insert_with(|| {
                                    let mut ids = HashSet::with_capacity(work.built_funcs.len());
                                    let mut names = HashSet::with_capacity(
                                        work.built_funcs.len() + self.spliced.outcomes.len(),
                                    );
                                    for (n, r) in &work.built_funcs {
                                        if let Ok(vf) = r {
                                            ids.insert(vf.item);
                                            names.insert(n.as_str());
                                        }
                                    }
                                    for (n, out) in &self.spliced.outcomes {
                                        if matches!(out, ThinLtoItemOutcome::Applied { .. }) {
                                            names.insert(n.as_str());
                                        }
                                    }
                                    (ids, names)
                                });
                            item.jir.evict_fn_body(|fb, ins| {
                                let (base, direct) = build_cached_evicted_fn_header(fb, ins);
                                finalize_evicted_fn_header(&base, &direct, live_ids, live_name_strs)
                            });
                        }
                        item.jir.use_shared_interns(arc);
                        if let Some(ref mut handoff) = pre_o_non_fn_handoff {
                            handoff.note_table_item_mutated(&name);
                        }
                    }
                }
                for (name, origins) in res.origins {
                    if let Some(item) = self.table.get_mut(&name) {
                        if item.kind != ItemKind::Fn
                            || !res.funcs.get(&name).is_some_and(Result::is_ok)
                        {
                            continue;
                        }
                        let _prev = item.jir.replace_origins(origins);
                        if let Some(ref mut handoff) = pre_o_non_fn_handoff {
                            handoff.note_table_item_mutated(&name);
                        }
                    }
                }
                for (name, summary) in res.summaries {
                    if let Some(item) = self.table.get_mut(&name) {
                        if item.kind != ItemKind::Fn
                            || !res.funcs.get(&name).is_some_and(Result::is_ok)
                        {
                            continue;
                        }
                        let _prev = item.jir.replace_summary(summary);
                        if let Some(ref mut handoff) = pre_o_non_fn_handoff {
                            handoff.note_table_item_mutated(&name);
                        }
                    }
                }
                if track_owned_in_miss_parts {
                    owned_in_miss_parts.extend(res.funcs.keys().cloned());
                }
                res_origins_keys_per_part.push(res_origins_keys);
                part_pre_abi.push(PartitionPreAbi {
                    part_idx: res.part_idx,
                    funcs: res.funcs,
                });
            }
            drop(live_jir_fn_ids_for_evict);

            // Pre-warm `ObjectEnumReprHashCache` once across unique backing objects, then compute
            // `part_post_o_keys` in parallel across miss partitions.
            let part_post_o_keys: Vec<Option<Hash128>> =
                if let Some(mut enum_cache) = post_o_key_enum_cache.take() {
                    for entry in &part_pre_abi {
                        let pw = &self.partitions[entry.part_idx];
                        for name in pw
                            .offered_items
                            .iter()
                            .chain(pw.slice.inline_imports.iter())
                        {
                            if let Some(obj) = self
                                .table
                                .get(name)
                                .and_then(|it| partition::backing_object(&it.jir))
                            {
                                enum_cache.hash_for_object(obj);
                            }
                        }
                    }
                    let key_input = PartPostOKeyInput {
                        table: self.table,
                        built_funcs: &work.built_funcs,
                        pre_o_mutated: &work.pre_o_mutated,
                        plan: self.plan,
                        opts: self.opts,
                        opts_digest: self.opts_digest,
                        heap: &work.eff_heap.snapshot.heap,
                        has_custom_allocator,
                        skip_repr_bodies: &repr_body_names,
                        run_partition_fmt_kernel,
                        fmt_write_cha_digest,
                    };
                    let part_indices: Vec<usize> = (0..part_pre_abi.len()).collect();
                    let compute_one = |&pos: &usize| {
                        let entry = &part_pre_abi[pos];
                        compute_part_post_o_digest_key(
                            &self.partitions[entry.part_idx],
                            &entry.funcs,
                            &res_origins_keys_per_part[pos],
                            &key_input,
                            &enum_cache,
                        )
                    };
                    if part_indices.len() > 8 && crate::par::num_threads() > 1 {
                        crate::par::map(&part_indices, compute_one)
                    } else {
                        part_indices.iter().map(compute_one).collect()
                    }
                } else {
                    vec![None; part_pre_abi.len()]
                };

            if self.miss_mode.is_whole_program() && !all_fmt_touched.is_empty() {
                repr.touched.extend(all_fmt_touched.iter().cloned());
            }

            // Collect any uncached extra miss items (not owned by a regular miss partition).
            let mut extra_pre_abi: PreAbiFuncMap = BTreeMap::new();
            for name in &self.extra_miss_offered {
                if !owned_in_miss_parts.contains(name) {
                    if let Some(built) = work.built_funcs.remove(name) {
                        extra_pre_abi.insert(name.clone(), built);
                    }
                }
            }
            // Drop remaining `work.built_funcs` in parallel to avoid a serial multi-ms drop tail.
            if work.built_funcs.len() > 64 && crate::par::num_threads() > 1 {
                let mut to_drop: Vec<Option<Result<VerifiedFunc<PreAbi>, Decline>>> =
                    std::mem::take(&mut work.built_funcs)
                        .into_values()
                        .map(Some)
                        .collect();
                crate::par::for_each_mut(&mut to_drop, |slot| {
                    drop(slot.take());
                });
            } else {
                work.built_funcs.clear();
            }

            PhaseOCollected {
                part_pre_abi,
                part_post_o_keys,
                extra_pre_abi,
                part_o_witnesses,
                pre_o_non_fn_handoff,
            }
        })
    }

    #[expect(
        clippy::too_many_lines,
        reason = "sequential Stage-2 post-O B1 pass driver sharing one gathered PreAbiFuncMap, StageFnDigests, StageEnvDigests, and daemon RAM snapshot caches"
    )]
    fn run_post_o_b1_passes(
        &mut self,
        work: &mut BuiltMissWork,
        collected: &mut PhaseOCollected,
        repr: &mut ReprOutcome,
        has_custom_allocator: bool,
    ) -> PostOB1Outputs {
        let strategy = self.miss_mode.strategy();
        let passes = PassConfig::from_opts(self.opts);
        let run_flat_i64 = strategy.runs_whole_program(B1Step::FlatI64Array)
            && passes.is_optimized()
            && passes.group_enabled(PassGroup::I64Pair);
        let run_flat_fields =
            strategy.runs_whole_program(B1Step::FlatFields) && passes.is_optimized();
        let needs_whole_map = self.miss_mode.is_whole_program()
            || strategy.runs_whole_program(B1Step::DeadStaticOnce)
            || strategy.runs_whole_program(B1Step::Utf16StrPlan)
            || strategy.runs_whole_program(B1Step::StrRegion)
            || strategy.runs_whole_program(B1Step::TailCallOpt)
            || run_flat_i64
            || run_flat_fields;

        let mut post_o_digests: Option<StageFnDigests> = None;
        let mut env_digests = StageEnvDigests::default();

        if !needs_whole_map {
            if !collected.extra_pre_abi.is_empty() {
                let _touched = crate::opt::tail_call::run_self_tail_calls(
                    self.table,
                    &mut collected.extra_pre_abi,
                    None,
                    None,
                );
            }
            let mut part_array_params: Vec<ArrayParamMaps> = Vec::new();
            if self.opts.is_optimized()
                && !work.eff_heap.snapshot.byte_views.raw_byte_derefs()
                && !collected.part_pre_abi.is_empty()
            {
                part_array_params = crate::profile::time("thin_lto.b1_array_identity", || {
                    let compute_one = |entry: &PartitionPreAbi| {
                        let scope: BTreeSet<JsName> = entry.funcs.keys().cloned().collect();
                        crate::analysis::heap::array_identity::compute_partition_array_params(
                            self.table,
                            &entry.funcs,
                            &scope,
                            Some(&self.plan.pod_flat),
                        )
                    };
                    if collected.part_pre_abi.len() > 1 && crate::par::num_threads() > 1 {
                        crate::par::map(&collected.part_pre_abi, compute_one)
                    } else {
                        collected.part_pre_abi.iter().map(compute_one).collect()
                    }
                });
            }
            if !collected.part_pre_abi.is_empty() || !collected.extra_pre_abi.is_empty() {
                let all_refs =
                    collect_all_pre_abi_refs(&collected.part_pre_abi, &collected.extra_pre_abi);
                work.eff_heap.snapshot.refresh_post_ssa_enum_fields(
                    self.table,
                    &all_refs,
                    Some(&self.plan.enum_repr),
                );
            }
            return PostOB1Outputs {
                post_o_witnesses_failed: 0,
                str_region: InstalledStrRegion::uniform(self.plan.fat_str()),
                fat_str_opt: FatStrOptCtx::default(),
                global_windowed: BTreeMap::new(),
                part_array_params,
                flat_i64_array: FlatI64ArrayPlan::default(),
                flat_fields: FlatFieldsPlan::default(),
                post_o_digests,
                env_digests,
            };
        }

        // Gather `part_pre_abi` + `extra_pre_abi` into one whole-program map ONCE for all
        // post-O B1 passes, eliminating 7+ full-program BTreeMap scatter/gather & ref-map rebuilds.
        let (mut all_funcs, owner_part_pos) =
            crate::profile::time("thin_lto.post_o_gather", || {
                let mut owner_part_pos: BTreeMap<JsName, usize> = BTreeMap::new();
                let mut all_funcs: PreAbiFuncMap = BTreeMap::new();
                for (pos, entry) in collected.part_pre_abi.iter_mut().enumerate() {
                    for (name, res) in std::mem::take(&mut entry.funcs) {
                        owner_part_pos.insert(name.clone(), pos);
                        all_funcs.insert(name, res);
                    }
                }
                for (name, res) in std::mem::take(&mut collected.extra_pre_abi) {
                    all_funcs.insert(name, res);
                }
                (all_funcs, owner_part_pos)
            });

        let (mut post_o_witnesses_failed, cached_post_o_str_prov) =
            if strategy.runs_whole_program(B1Step::DeadStaticOnce) {
                self.run_whole_program_post_o_refresh(
                    work,
                    collected,
                    &mut all_funcs,
                    &owner_part_pos,
                    repr,
                    &mut post_o_digests,
                    &mut env_digests,
                )
            } else {
                (0, None)
            };

        if strategy.runs_whole_program(B1Step::Utf16StrPlan) && !self.plan.fat_str() {
            self.run_whole_program_utf16_str_plan(
                work,
                collected,
                &mut all_funcs,
                &owner_part_pos,
                repr,
                &mut post_o_digests,
                &mut env_digests,
            );
        }

        let (str_region, fat_str_opt) = if strategy.runs_whole_program(B1Step::StrRegion) {
            match self.miss_mode.passes().map(|p| p.str_region) {
                Some(B1StrRegionPlan::FatRegion) => self.run_whole_program_fat_region(
                    work,
                    collected,
                    &mut all_funcs,
                    &owner_part_pos,
                    repr,
                    &mut post_o_witnesses_failed,
                    cached_post_o_str_prov.as_ref(),
                    &mut post_o_digests,
                    &mut env_digests,
                ),
                Some(B1StrRegionPlan::HostStrRegion) if !self.plan.fat_str() => (
                    self.run_whole_program_host_str_region(
                        work,
                        collected,
                        &all_funcs,
                        &owner_part_pos,
                        repr,
                        &mut post_o_digests,
                        &mut env_digests,
                    ),
                    FatStrOptCtx::default(),
                ),
                Some(B1StrRegionPlan::HostStrRegion | B1StrRegionPlan::None) | None => (
                    InstalledStrRegion::uniform(self.plan.fat_str()),
                    FatStrOptCtx::default(),
                ),
            }
        } else {
            (
                InstalledStrRegion::uniform(self.plan.fat_str()),
                FatStrOptCtx::default(),
            )
        };

        if strategy.runs_whole_program(B1Step::TailCallOpt) {
            let (tco_touched, repr_changed) = crate::profile::time("thin_lto.b1_tail_call", || {
                run_whole_program_tail_call_opt_on_map(
                    self.table,
                    &mut all_funcs,
                    repr,
                    has_custom_allocator,
                )
            });
            if repr_changed {
                env_digests.invalidate_repr();
            }
            if !tco_touched.is_empty() {
                if let Some(d) = post_o_digests.as_mut() {
                    d.update_touched(&tco_touched, self.table, &all_funcs);
                }
            }
        }

        // Step 3b-1b: Identity-free array parameters, windowed chunk-slice parameters, and post-SSA
        // SMI `u32` / split `i64` field filtering.
        let post_o_cache = self.ram_caches.map(|c| &c.post_o_b1);
        let mut global_windowed: BTreeMap<JsName, u64> = BTreeMap::new();
        if self.opts.is_optimized()
            && !work.eff_heap.snapshot.byte_views.raw_byte_derefs()
            && self.miss_mode.is_whole_program()
        {
            if let (Some(cache), true) = (post_o_cache, post_o_digests.is_none()) {
                let pre_o_handoff = collected.pre_o_non_fn_handoff.take();
                post_o_digests = Some(self.compute_post_o_digests_from_owner_map(
                    &all_funcs,
                    &owner_part_pos,
                    &collected.part_post_o_keys,
                    pre_o_handoff.as_ref(),
                    cache,
                ));
            }
            crate::profile::time("thin_lto.b1_array_identity", || {
                let (id_free, windowed) = if let (Some(cache), Some(d)) =
                    (post_o_cache, post_o_digests.as_mut())
                {
                    let mut env_h = Hasher128::new();
                    env_h.write(b"mires.b1.array_identity.v1\0");
                    env_h.write(&d.all_universes_digest().to_bytes());
                    env_h.write(&env_digests.repr_keys(&repr.bodies).to_bytes());
                    env_h.write(&env_digests.pod_flat(&self.plan.pod_flat).to_bytes());
                    let env_digest = env_h.finish();

                    if let Some(hit) = cache.probe_array_identity(env_digest, &d.exact, |n| {
                        d.equiv_for_fn(n, self.table, &all_funcs)
                    }) {
                        (hit.id_free.clone(), hit.windowed.clone())
                    } else {
                        let scope: BTreeSet<JsName> = all_funcs
                            .keys()
                            .filter(|name| !repr.bodies.contains_key(*name))
                            .cloned()
                            .collect();
                        let (id_free, windowed) =
                            crate::analysis::heap::array_identity::compute_partition_array_params(
                                self.table,
                                &all_funcs,
                                &scope,
                                Some(&self.plan.pod_flat),
                            );
                        let equiv =
                            d.get_or_compute_all_equiv_cached(self.table, &all_funcs, Some(cache));
                        cache.insert_array_identity(
                            env_digest,
                            Arc::clone(&d.exact),
                            equiv,
                            Arc::new(CachedArrayIdentityResult {
                                id_free: id_free.clone(),
                                windowed: windowed.clone(),
                            }),
                        );
                        (id_free, windowed)
                    }
                } else {
                    let scope: BTreeSet<JsName> = all_funcs
                        .keys()
                        .filter(|name| !repr.bodies.contains_key(*name))
                        .cloned()
                        .collect();
                    crate::analysis::heap::array_identity::compute_partition_array_params(
                        self.table,
                        &all_funcs,
                        &scope,
                        Some(&self.plan.pod_flat),
                    )
                };
                work.eff_heap
                    .snapshot
                    .heap
                    .set_identity_free_array_params(id_free);
                env_digests.invalidate_heap();
                global_windowed = windowed;
                if str_region.has_added_items() {
                    work.eff_heap.snapshot.refresh_post_ssa_enum_fields(
                        self.table,
                        &all_funcs,
                        Some(&self.plan.enum_repr),
                    );
                    env_digests.invalidate_heap();
                }
            });
        }

        if let (true, Some(cache), true) = (
            run_flat_i64 || run_flat_fields,
            post_o_cache,
            post_o_digests.is_none(),
        ) {
            let pre_o_handoff = collected.pre_o_non_fn_handoff.take();
            post_o_digests = Some(self.compute_post_o_digests_from_owner_map(
                &all_funcs,
                &owner_part_pos,
                &collected.part_post_o_keys,
                pre_o_handoff.as_ref(),
                cache,
            ));
        }

        let flat_i64_array = if run_flat_i64 {
            crate::profile::time("thin_lto.b1_flat_i64_array", || {
                if let (Some(cache), Some(d)) = (post_o_cache, post_o_digests.as_mut()) {
                    let live_d = env_digests.live(&self.live);
                    let mut env_h = Hasher128::new();
                    env_h.write(b"mires.b1.flat_i64.v3\0");
                    env_h.write(&self.opts_digest.to_bytes());
                    env_h.write(&d.universes_digest_cached(&self.live, live_d).to_bytes());
                    env_h.write(&live_d.to_bytes());
                    env_h.write(&env_digests.repr_bodies(&repr.bodies).to_bytes());
                    let env_digest = env_h.finish();

                    if let Some(hit) = cache.probe_flat_i64(env_digest, &d.exact, |n| {
                        d.equiv_for_fn(n, self.table, &all_funcs)
                    }) {
                        return hit;
                    }
                    let post_o_live = compute_post_o_ir_live_set(
                        self.table,
                        &all_funcs,
                        &repr.bodies,
                        &self.live,
                        self.opts,
                    );
                    let computed = FlatI64ArrayPlan::analyze_cached(
                        self.table,
                        &all_funcs,
                        &repr.bodies,
                        &post_o_live,
                        self.opts,
                        Some(cache),
                        Some(d),
                    );
                    let equiv =
                        d.get_or_compute_all_equiv_cached(self.table, &all_funcs, Some(cache));
                    cache.insert_flat_i64(
                        env_digest,
                        Arc::clone(&d.exact),
                        equiv,
                        computed.clone(),
                    );
                    computed
                } else {
                    let post_o_live = compute_post_o_ir_live_set(
                        self.table,
                        &all_funcs,
                        &repr.bodies,
                        &self.live,
                        self.opts,
                    );
                    FlatI64ArrayPlan::analyze(
                        self.table,
                        &all_funcs,
                        &repr.bodies,
                        &post_o_live,
                        self.opts,
                    )
                }
            })
        } else {
            FlatI64ArrayPlan::default()
        };
        let flat_fields = if run_flat_fields {
            crate::profile::time("thin_lto.b1_flat_fields", || {
                if let (Some(cache), Some(d)) = (post_o_cache, post_o_digests.as_mut()) {
                    let live_d = env_digests.live(&self.live);
                    let mut env_h = Hasher128::new();
                    env_h.write(b"mires.b1.flat_fields.v3\0");
                    env_h.write(&self.opts_digest.to_bytes());
                    env_h.write(&d.universes_digest_cached(&self.live, live_d).to_bytes());
                    env_h.write(&live_d.to_bytes());
                    env_h.write(&env_digests.repr_bodies(&repr.bodies).to_bytes());
                    env_h.write(&env_digests.pod_flat(&self.plan.pod_flat).to_bytes());
                    post_o_cache::hash_flat_i64_plan(&mut env_h, &flat_i64_array);
                    env_h.write(&env_digests.heap(&work.eff_heap.snapshot.heap).to_bytes());
                    let env_digest = env_h.finish();

                    if let Some(hit) = cache.probe_flat_fields(env_digest, &d.exact, |n| {
                        d.equiv_for_fn(n, self.table, &all_funcs)
                    }) {
                        return hit;
                    }
                    let flat_fields_live = crate::plan::flat_fields::compute_flat_fields_live_set(
                        self.table,
                        &all_funcs,
                        &repr.bodies,
                        &self.live,
                        self.opts,
                        &work.eff_heap.snapshot.heap,
                    );
                    let computed = FlatFieldsPlan::analyze_with_heap_cached(
                        self.table,
                        &all_funcs,
                        &repr.bodies,
                        &flat_fields_live,
                        self.opts,
                        Some(&self.plan.pod_flat),
                        Some(&flat_i64_array),
                        Some(&work.eff_heap.snapshot.heap),
                        Some(cache),
                        Some(d),
                    );
                    let equiv =
                        d.get_or_compute_all_equiv_cached(self.table, &all_funcs, Some(cache));
                    cache.insert_flat_fields(
                        env_digest,
                        Arc::clone(&d.exact),
                        equiv,
                        computed.clone(),
                    );
                    computed
                } else {
                    let flat_fields_live = crate::plan::flat_fields::compute_flat_fields_live_set(
                        self.table,
                        &all_funcs,
                        &repr.bodies,
                        &self.live,
                        self.opts,
                        &work.eff_heap.snapshot.heap,
                    );
                    FlatFieldsPlan::analyze_with_heap(
                        self.table,
                        &all_funcs,
                        &repr.bodies,
                        &flat_fields_live,
                        self.opts,
                        Some(&self.plan.pod_flat),
                        Some(&flat_i64_array),
                        Some(&work.eff_heap.snapshot.heap),
                    )
                }
            })
        } else {
            FlatFieldsPlan::default()
        };

        // Scatter `all_funcs` back into `part_pre_abi` / `extra_pre_abi` ONCE before Phase B2.
        crate::profile::time("thin_lto.post_o_gather", || {
            for (name, res) in all_funcs {
                if let Some(&pos) = owner_part_pos.get(&name) {
                    collected.part_pre_abi[pos].funcs.insert(name, res);
                } else {
                    collected.extra_pre_abi.insert(name, res);
                }
            }
        });

        PostOB1Outputs {
            post_o_witnesses_failed,
            str_region,
            fat_str_opt,
            global_windowed,
            part_array_params: Vec::new(),
            flat_i64_array,
            flat_fields,
            post_o_digests,
            env_digests,
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "shared Stage-2 whole-program post-O B1 state without redundant map rebuilds"
    )]
    fn run_whole_program_utf16_str_plan(
        &mut self,
        work: &mut BuiltMissWork,
        collected: &mut PhaseOCollected,
        all_funcs: &mut PreAbiFuncMap,
        owner_part_pos: &BTreeMap<JsName, usize>,
        repr: &mut ReprOutcome,
        post_o_digests: &mut Option<StageFnDigests>,
        env_digests: &mut StageEnvDigests,
    ) {
        let post_o_cache = self.ram_caches.map(|c| &c.post_o_b1);
        crate::profile::time("thin_lto.b1_utf16_str_plan", || {
            if let Some(cache) = post_o_cache {
                if post_o_digests.is_none() {
                    let pre_o_handoff = collected.pre_o_non_fn_handoff.take();
                    *post_o_digests = Some(self.compute_post_o_digests_from_owner_map(
                        all_funcs,
                        owner_part_pos,
                        &collected.part_post_o_keys,
                        pre_o_handoff.as_ref(),
                        cache,
                    ));
                }
            }
            let utf16_plan = if let (Some(cache), Some(d)) = (post_o_cache, post_o_digests.as_mut())
            {
                let live_d = env_digests.live(&self.live);
                let mut env_h = Hasher128::new();
                env_h.write(b"mires.b1.utf16_str.v3\0");
                env_h.write(&self.opts_digest.to_bytes());
                env_h.write(&d.universes_digest_cached(&self.live, live_d).to_bytes());
                env_h.write(&live_d.to_bytes());
                env_h.write(&env_digests.repr_bodies(&repr.bodies).to_bytes());
                env_h.write(&env_digests.heap(&work.eff_heap.snapshot.heap).to_bytes());
                env_h.write(&[u8::from(self.plan.fat_str())]);
                let env_digest = env_h.finish();

                if let Some(hit) = cache.probe_utf16_str(env_digest, &d.exact, |n| {
                    d.equiv_for_fn(n, self.table, all_funcs)
                }) {
                    hit
                } else {
                    let computed = crate::analysis::utf16_str::compute_utf16_str_plan(
                        self.table,
                        all_funcs,
                        repr,
                        &self.live,
                        &work.eff_heap.snapshot.heap,
                        self.plan.fat_str(),
                        self.opts,
                    );
                    let equiv =
                        d.get_or_compute_all_equiv_cached(self.table, all_funcs, Some(cache));
                    cache.insert_utf16_str(
                        env_digest,
                        Arc::clone(&d.exact),
                        equiv,
                        computed.clone(),
                    );
                    computed
                }
            } else {
                crate::analysis::utf16_str::compute_utf16_str_plan(
                    self.table,
                    all_funcs,
                    repr,
                    &self.live,
                    &work.eff_heap.snapshot.heap,
                    self.plan.fat_str(),
                    self.opts,
                )
            };
            if utf16_plan.enabled {
                work.eff_heap.snapshot.heap.set_utf16_str_enabled(true);
                env_digests.invalidate_heap();
                let mut touched_ssa: BTreeSet<JsName> = BTreeSet::new();
                if PassConfig::from_opts(self.opts).native_representations() {
                    let mut repr_live = crate::analysis::heap::filter_live_for_repr(
                        self.table,
                        all_funcs,
                        &self.live,
                        self.opts,
                        &work.eff_heap.snapshot.heap,
                    );
                    // Preserve already-committed `repr` items that Phase O (`inline`,
                    // `prune_drops`, `react_memo`) made unreachable from root SSA bodies so
                    // `plan_and_commit_post_o` does not drop them and trigger a false rollback.
                    for name in repr
                        .bodies
                        .keys()
                        .chain(repr.ssa_bodies.keys())
                        .chain(repr.noop_drop_glues.iter())
                        .chain(repr.rc_cell_ops.keys())
                        .chain(repr.map_inline_ops.keys())
                    {
                        if self.live.contains(name) {
                            repr_live.insert(name.clone());
                        }
                    }
                    let repr_cx = crate::plan::native_types::ReprCx {
                        opts: self.opts,
                        drop_glue: &work.drop_glue_index,
                        heap: &work.eff_heap.snapshot.heap,
                    };
                    let new_repr = crate::plan::native_types::plan_and_commit_post_o_cached(
                        self.table,
                        all_funcs,
                        &repr_live,
                        &repr_cx,
                        repr,
                        post_o_cache,
                        post_o_digests.as_ref(),
                    );
                    if !repr.is_compatible_post_o_upgrade(&new_repr) {
                        if crate::analysis::utf16_str::repr_needs_utf16_str_upgrade(
                            self.table,
                            repr,
                            &utf16_plan,
                        ) {
                            if crate::analysis::utf16_str::debug_enabled() {
                                eprintln!(
                                    "[utf16_str] rolled back: incompatible post-O repr upgrade with [u16] repr deps"
                                );
                            }
                            work.eff_heap.snapshot.heap.disable_utf16_str();
                            env_digests.invalidate_heap();
                        } else if crate::analysis::utf16_str::debug_enabled() {
                            eprintln!(
                                "[utf16_str] kept prior repr (no [u16] repr deps) after post-O repr mismatch"
                            );
                        }
                    } else {
                        let new_ssa: Vec<(JsName, VerifiedFunc<PreAbi>)> = new_repr
                            .ssa_bodies
                            .iter()
                            .filter(|(name, _)| !repr.ssa_bodies.contains_key(*name))
                            .map(|(name, f)| (name.clone(), f.clone()))
                            .collect();
                        let mut merged_touched = std::mem::take(&mut repr.touched);
                        merged_touched.extend(new_repr.touched.iter().cloned());
                        *repr = new_repr;
                        repr.touched = merged_touched;
                        env_digests.invalidate_repr();
                        for (name, ssa_func) in new_ssa {
                            touched_ssa.insert(name.clone());
                            if all_funcs.contains_key(&name) {
                                all_funcs.insert(name, Ok(ssa_func));
                            }
                        }
                    }
                }
                if !touched_ssa.is_empty() {
                    if let Some(d) = post_o_digests.as_mut() {
                        d.update_touched(&touched_ssa, self.table, all_funcs);
                    }
                }
                if work.eff_heap.snapshot.heap.utf16_str_enabled() {
                    crate::analysis::utf16_str::install_utf16_str_stub_bodies(
                        &utf16_plan,
                        all_funcs,
                        &self.live,
                        repr,
                    );
                    env_digests.invalidate_repr();
                }
                if !repr.bodies.is_empty() {
                    redecode_evicted_repr_bodies(self.table, &repr.bodies);
                }
            }
        });
    }

    #[expect(
        clippy::too_many_lines,
        reason = "orchestrates Phase B2 ABI planning/rewriting, incremental Post-ABI digest transition, whole-program field effects, and Phase C lowering"
    )]
    fn run_phase_b2_and_phase_c(
        mut self,
        work: BuiltMissWork,
        collected: PhaseOCollected,
        repr: ReprOutcome,
        mut post_o: PostOB1Outputs,
        has_custom_allocator: bool,
    ) -> Vec<JsName> {
        let passes = PassConfig::from_opts(self.opts);
        let strategy = self.miss_mode.strategy();

        // Step 3b-2: Parallel partition-local (or whole-program cross-partition under
        // `WholeProgramB1`) `AbiPlan` + `LocalAbiScreener` over immutable `table`.
        let run_abi_flat = passes.flat_abi() && !crate::link::is_chunked(self.opts, self.table);
        let part_abis: PlannedMissAbis = if run_abi_flat && !collected.part_pre_abi.is_empty() {
            let base_abi_excluded = collect_base_abi_excluded(
                &collected.part_pre_abi,
                &collected.extra_pre_abi,
                &repr,
                &post_o.str_region,
                &post_o.global_windowed,
            );
            let phase_b2_env = ThinLtoLowerEnv {
                opts: self.opts,
                devirt_policy: self.devirt_policy,
                items: &work.item_index,
                drop_glue: &work.drop_glue_index,
                vec_oob_asserts: &work.vec_oob_asserts,
                vtables: &work.vtable_index,
                byte_views: work.eff_heap.snapshot.byte_views,
                heap: &work.eff_heap.snapshot.heap,
                pod_flat: &self.plan.pod_flat,
                flat_i64_array: &post_o.flat_i64_array,
                flat_fields: &post_o.flat_fields,
                erased_cast_facts: self.plan.erased_cast_facts.as_ref(),
                enum_repr: &self.plan.enum_repr,
                fat_str: self.plan.fat_str(),
                track_panic_unwind: self.plan.track_panic_unwind(),
            };
            crate::profile::time("thin_lto.abi_flat", || {
                plan_and_screen_miss_partitions(
                    &PartitionAbiPlanCtx {
                        table: self.table,
                        live: &self.live,
                        partitions: self.partitions,
                        plan: self.plan,
                        env: &phase_b2_env,
                        has_custom_allocator,
                        base_abi_excluded: &base_abi_excluded,
                        committed_native_types: &repr.committed_native_types,
                        part_array_params: &post_o.part_array_params,
                        host_str: post_o.str_region.host_str_mask(),
                        part_abi_cache: self.ram_caches.map(|c| &c.part_abis),
                        opts_digest: self.opts_digest,
                    },
                    &collected.part_pre_abi,
                    self.runner,
                )
            })
        } else {
            PlannedMissAbis::PerPartition(
                (0..collected.part_pre_abi.len())
                    .map(|_| AbiPlan::default())
                    .collect(),
            )
        };

        let extra_miss_offered_for_persist = if self.miss_mode.is_whole_program() {
            self.extra_miss_offered.clone()
        } else {
            Vec::new()
        };
        let post_abi_win_cfg = PostAbiWindowedCfg {
            miss_mode: self.miss_mode,
            opts: self.opts,
            raw_byte_derefs: work.eff_heap.snapshot.byte_views.raw_byte_derefs(),
            pod_flat: &self.plan.pod_flat,
        };
        let (mut rewritten_funcs, miss_groups) =
            crate::profile::time("thin_lto.abi_install", || {
                install_and_rewrite_partition_abis(
                    self.table,
                    &mut self.defined,
                    &mut self.live,
                    &PartitionAbiInstallCtx {
                        partitions: self.partitions,
                        win_cfg: post_abi_win_cfg,
                    },
                    PartitionAbiInstallWork {
                        part_pre_abi: collected.part_pre_abi,
                        part_abis,
                        part_array_params: post_o.part_array_params,
                        extra_miss_offered: std::mem::take(&mut self.extra_miss_offered),
                        extra_pre_abi: collected.extra_pre_abi,
                    },
                )
            });
        post_o.env_digests.invalidate_live();
        post_o.env_digests.invalidate_defined();

        let run_fe = self.miss_mode.is_whole_program()
            && self.opts.is_optimized()
            && (passes.ssa_gvn() || passes.ssa_range());
        let run_soa = strategy.runs_whole_program(B1Step::SoaPlan)
            && self.miss_mode.passes().is_some_and(|p| p.soa)
            && work.eff_heap.snapshot.heap.native_vec_enabled()
            && passes.soa_vec();
        let post_o_cache = self.ram_caches.map(|c| &c.post_o_b1);
        let mut post_abi_digests: Option<StageFnDigests> = (run_fe || run_soa)
            .then(|| {
                post_o_cache.map(|cache| {
                    crate::profile::time("thin_lto.stage_fn_digests", || {
                        if let Some(prev) = post_o.post_o_digests.take() {
                            let (abi_groups, untracked_dirty) = collect_post_abi_dirty_groups(
                                &miss_groups,
                                &rewritten_funcs,
                                &prev,
                            );
                            prev.advance_to_post_abi_cached(
                                self.table,
                                &rewritten_funcs,
                                cache,
                                &abi_groups,
                                &untracked_dirty,
                            )
                        } else {
                            StageFnDigests::compute(self.table, &rewritten_funcs, None)
                        }
                    })
                })
            })
            .flatten();

        let mut part_o_witnesses = collected.part_o_witnesses;
        if run_fe {
            self.run_whole_program_field_effects_prepass(
                &mut rewritten_funcs,
                &miss_groups,
                &repr.bodies,
                has_custom_allocator,
                &mut post_o.post_o_witnesses_failed,
                &mut part_o_witnesses,
                &mut post_abi_digests,
                &mut post_o.env_digests,
            );
        }

        // Post-ABI whole-program windowed chunk-slice parameters in bounded B1 mode (keeping pre-ABI
        // `pre_abi_global_windowed` and `windowed_fallback_funcs` for fail-closed ABI rollback).
        let pre_abi_global_windowed = post_o.global_windowed.clone();
        let mut windowed_fallback_funcs: AbiRewrittenFuncMap = BTreeMap::new();
        if self.miss_mode.is_whole_program()
            && self.opts.is_optimized()
            && !work.eff_heap.snapshot.byte_views.raw_byte_derefs()
            && miss_groups.iter().any(|g| g.abi.is_speculative())
        {
            let (post_abi_windowed, fallback) =
                crate::profile::time("thin_lto.b1_windowed_post_abi", || {
                    compute_whole_program_post_abi_windowed(WholeProgramWindowedInput {
                        table: self.table,
                        rewritten_funcs: &rewritten_funcs,
                        miss_groups: &miss_groups,
                        live: &self.live,
                        repr_bodies: &repr.bodies,
                        pod_flat: &self.plan.pod_flat,
                        str_region: &post_o.str_region,
                        pre_abi_windowed: &pre_abi_global_windowed,
                    })
                });
            post_o.global_windowed = post_abi_windowed;
            windowed_fallback_funcs = fallback;
        }

        // Whole-program B1 post-ABI `ErasedCastFacts` refresh when Stage 1c failed closed or
        // disqualified an ADT candidate that post-O inlining / `repr.bodies` may have cleared.
        let refreshed_erased_cast = if strategy.runs_whole_program(B1Step::PostAbiErasedCast)
            && self.opts.is_optimized()
            && (self.plan.erased_cast_facts.is_none()
                || self.plan.had_disqualified_erased_adt_candidate)
        {
            Some(crate::profile::time("thin_lto.b1_post_abi_ecast", || {
                compute_post_abi_erased_cast_facts(
                    self.table,
                    &rewritten_funcs,
                    &repr.bodies,
                    &self.live,
                    self.opts,
                )
            }))
        } else {
            None
        };
        let erased_cast_changed = refreshed_erased_cast
            .as_ref()
            .is_some_and(|fresh| fresh != &self.plan.erased_cast_facts);
        let effective_erased_cast_facts = match &refreshed_erased_cast {
            Some(fresh) => fresh.as_ref(),
            None => self.plan.erased_cast_facts.as_ref(),
        };

        // Whole-program B1 #3: `SoaPlan` over `AbiRewritten` functions.
        let soa_plan = Self::plan_whole_program_soa(
            run_soa,
            self.table,
            &mut self.defined,
            &mut self.live,
            self.opts,
            self.opts_digest,
            &rewritten_funcs,
            &repr.bodies,
            &work.eff_heap.snapshot.heap,
            &self.plan.pod_flat,
            post_o_cache,
            post_abi_digests.as_mut(),
            &mut post_o.env_digests,
        );

        let persist_batch =
            persist_gate::PersistableBatch::try_new(persist_gate::PersistCheckInput {
                stage1: persist_gate::PersistAnalysisSnapshot {
                    heap: &self.plan.heap,
                    byte_views: self.plan.byte_views.mode(),
                    plain_box_only: self.plan.plain_box_only(),
                    has_int_to_ptr: self.plan.has_int_to_ptr(),
                },
                post_o: persist_gate::PersistAnalysisSnapshot {
                    heap: &work.eff_heap.snapshot.heap,
                    byte_views: work.eff_heap.snapshot.byte_views.mode(),
                    plain_box_only: work.eff_heap.snapshot.plain_box_only,
                    has_int_to_ptr: work.eff_heap.snapshot.has_int_to_ptr,
                },
                miss_mode: self.miss_mode,
                erased_cast_changed,
                str_region_speculative: post_o.str_region.is_speculative_region(),
                witnesses_failed: post_o.post_o_witnesses_failed,
            });
        let cache_enabled = self.cache.is_some() && persist_batch.is_some();

        let eff_flat_fields = post_o
            .flat_fields
            .prune_soa_conflicts(self.table, &self.live, &soa_plan);

        if crate::env::knob_enabled(crate::env::EnvKnob::ExplainRepr) {
            let hp = &work.eff_heap.snapshot.heap;
            eprintln!(
                "[repr] heap: typed_mode={:?} nvec={} nstr={} w2={:?} boxed_defs={} packed_vecs={} smi_u32={} split_i64={} fat_str={} host_str={:?}",
                hp.typed_heap_mode(),
                hp.native_vec_enabled(),
                hp.native_string_enabled(),
                hp.world2_mode(),
                hp.boxed_defs().exact_len(),
                hp.packed_arr_vec_types().len(),
                hp.smi_u32_fields().len(),
                hp.split_i64_fields().len(),
                hp.fat_str(),
                match &post_o.str_region {
                    InstalledStrRegion::HostUtf16Whole => "whole".to_owned(),
                    InstalledStrRegion::HostUtf16Partition(p) => {
                        format!("part({})", p.host_items.len())
                    }
                    InstalledStrRegion::UniformBytes
                    | InstalledStrRegion::UniformFat
                    | InstalledStrRegion::PartitionedFat(_) => "off".to_owned(),
                },
            );
            eprintln!(
                "[repr] plans: repr_touched={} soa_types={} null_niche={} sentinel_niche={} pod_flat_active={} flat_i64_arr_active={} flat_fields_active={}",
                repr.touched.len(),
                soa_plan.layouts().len(),
                self.plan.enum_repr.null_niche_count(),
                self.plan.enum_repr.sentinel_niche_count(),
                !self.plan.pod_flat.is_empty(),
                !post_o.flat_i64_array.is_empty(),
                !eff_flat_fields.is_empty(),
            );
            for dec in &repr.block.decisions {
                eprintln!(
                    "[repr.decision] {} family={} chosen={} decline={:?}",
                    dec.subject,
                    dec.family,
                    dec.choice.chosen_str(),
                    dec.choice.decline_str(),
                );
            }
        }

        // Step 3c: Partition-independent Phase C (LPT-sorted across all cores) + Stage 6/7 commit.
        let miss_out = crate::profile::time("thin_lto.phase_c", || {
            self.runner.lower_miss_batch(ThinLtoLowerBatchInput {
                dcx: self.dcx,
                table: self.table,
                defined: &mut self.defined,
                live: &mut self.live,
                miss_offered: &work.miss_offered,
                miss_groups,
                funcs: rewritten_funcs,
                env: ThinLtoLowerEnv {
                    opts: self.opts,
                    devirt_policy: self.devirt_policy,
                    items: &work.item_index,
                    drop_glue: &work.drop_glue_index,
                    vec_oob_asserts: &work.vec_oob_asserts,
                    vtables: &work.vtable_index,
                    byte_views: work.eff_heap.snapshot.byte_views,
                    heap: &work.eff_heap.snapshot.heap,
                    pod_flat: &self.plan.pod_flat,
                    flat_i64_array: &post_o.flat_i64_array,
                    flat_fields: eff_flat_fields.as_ref(),
                    erased_cast_facts: effective_erased_cast_facts,
                    enum_repr: &self.plan.enum_repr,
                    fat_str: self.plan.fat_str(),
                    track_panic_unwind: self.plan.track_panic_unwind(),
                },
                repr: &repr,
                soa: &soa_plan,
                str_region: &post_o.str_region,
                fat_str_opt: &post_o.fat_str_opt,
                windowed_chunk_slice_params: &post_o.global_windowed,
                pre_abi_windowed_chunk_slice_params: &pre_abi_global_windowed,
                windowed_fallback_funcs,
                plain_box_only: work.eff_heap.snapshot.plain_box_only,
                spill_prefix: &self.plan.spill_prefix,
                sentinel_err: &self.plan.sentinel_err,
                hit_hoist_synth_names: &self.spliced.hit_hoist_synth_names,
                has_int_to_ptr: work.eff_heap.snapshot.has_int_to_ptr,
                bigint_names: self.bigint_names,
                all_bigints: &mut self.spliced.all_bigints,
                miss_mode: self.miss_mode,
                cache_enabled,
            })
        });

        Self::record_miss_batch_stats(self.spliced, self.stats, &miss_out);
        crate::profile::time("thin_lto.finish_miss_batch", || {
            self.finish_miss_batch(
                persist_batch,
                miss_out,
                &part_o_witnesses,
                &post_o.str_region,
                work.eff_heap.snapshot,
                erased_cast_changed,
                &extra_miss_offered_for_persist,
            );
        });
        self.reachable_mut
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "internal Stage-2 commit/persistence handoff carrying resolved post-O B1 state"
    )]
    fn finish_miss_batch(
        &mut self,
        persist_batch: Option<persist_gate::PersistableBatch>,
        miss_out: super::ThinLtoLowerBatchOutput,
        part_o_witnesses: &BTreeMap<PartIdx, (u32, u32)>,
        str_region: &InstalledStrRegion,
        mut snapshot: HeapSnapshot,
        erased_cast_changed: bool,
        extra_miss_offered: &[JsName],
    ) {
        if str_region.is_fat_partition() {
            snapshot.heap.set_fat_str(false);
        }

        // Step 3d: Persist clean miss partitions atomically to disk cache.
        if let (Some(cache), Some(batch)) = (self.cache, persist_batch) {
            let mut all_known_synth = std::mem::take(&mut self.spliced.hit_synth_names);
            all_known_synth.extend(miss_out.synthesized_names.iter().cloned());
            let b1 = self.miss_mode.is_whole_program().then(|| {
                let b1_key = self.plan.b1_plan.program_key().expect(
                    "invariant: MissMode::WholeProgramB1 always carries ThinLtoB1Plan::WholeProgram key",
                );
                PersistB1Plan {
                    key: ProgramB1Key::from_hash(b1_key),
                    str_region,
                    final_heap: &snapshot.heap,
                    byte_views: snapshot.byte_views,
                    react_report: self.stats.react_report.as_ref(),
                    plain_box_only: snapshot.plain_box_only,
                    has_int_to_ptr: snapshot.has_int_to_ptr,
                    erased_cast_changed,
                    extra_miss_offered,
                    total_witnesses_recorded: self.stats.witnesses_recorded,
                    all_bigints: &self.spliced.all_bigints,
                }
            });
            persist_clean_miss_partitions(
                batch,
                &PersistMissCtx {
                    cache,
                    table: self.table,
                    partitions: self.partitions,
                    miss_indices: &self.spliced.miss_indices,
                    miss_out: &miss_out,
                    part_o_witnesses,
                    all_known_synth: &all_known_synth,
                    b1,
                },
            );
        }

        self.plan.host_str_mode = str_region.host_str_mode();
        self.plan.byte_views = snapshot.byte_views;
        self.plan.heap = snapshot.heap;

        self.spliced.added_items |= miss_out.added_items;
        self.spliced.any_needs_box_sym_non_enum |= miss_out.any_needs_box_sym_non_enum;
        self.spliced.lex_facts.extend(miss_out.lex_facts);
        self.spliced.outcomes.extend(miss_out.outcomes);
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "internal whole-program SoA planner helper extracted from Phase B2/C driver"
    )]
    fn plan_whole_program_soa(
        enabled: bool,
        table: &BTreeMap<JsName, LinkItem>,
        defined: &mut BTreeSet<JsName>,
        live: &mut BTreeSet<JsName>,
        opts: &Opts,
        opts_digest: Hash128,
        rewritten_funcs: &AbiRewrittenFuncMap,
        repr_bodies: &BTreeMap<JsName, crate::plan::native_types::NativeBody>,
        heap: &crate::analysis::heap::HeapPlan,
        pod_flat: &crate::plan::pod_flat::PodFlatPlan,
        post_o_cache: Option<&PostOB1MemCache>,
        post_abi_digests: Option<&mut StageFnDigests>,
        env_digests: &mut StageEnvDigests,
    ) -> SoaPlan {
        if !enabled {
            return SoaPlan::default();
        }
        let planned = crate::profile::time("thin_lto.b1_soa_plan", || {
            if let (Some(cache), Some(d)) = (post_o_cache, post_abi_digests) {
                let live_d = env_digests.live(live);
                let mut env_h = Hasher128::new();
                env_h.write(b"mires.b1.soa_plan.v3\0");
                env_h.write(&opts_digest.to_bytes());
                env_h.write(&d.universes_digest_cached(live, live_d).to_bytes());
                env_h.write(&live_d.to_bytes());
                env_h.write(&env_digests.repr_bodies(repr_bodies).to_bytes());
                env_h.write(&env_digests.heap(heap).to_bytes());
                env_h.write(&env_digests.pod_flat(pod_flat).to_bytes());
                let env_digest = env_h.finish();

                if let Some(hit) = cache.probe_soa_plan(env_digest, &d.exact, |n| {
                    d.equiv_for_fn(n, table, rewritten_funcs)
                }) {
                    return hit;
                }
                let computed = crate::plan::soa_vec::plan_with_pod_flat_cached(
                    table,
                    rewritten_funcs,
                    repr_bodies,
                    live,
                    opts,
                    heap,
                    Some(pod_flat),
                    Some(cache),
                    Some(d),
                );
                let equiv = d.get_or_compute_all_equiv_cached(table, rewritten_funcs, Some(cache));
                cache.insert_soa_plan(env_digest, Arc::clone(&d.exact), equiv, computed.clone());
                computed
            } else {
                crate::plan::soa_vec::plan_with_pod_flat(
                    table,
                    rewritten_funcs,
                    repr_bodies,
                    live,
                    opts,
                    heap,
                    Some(pod_flat),
                )
            }
        });
        for helper in planned.all_helper_names() {
            defined.insert(helper.clone());
            live.insert(helper);
        }
        planned
    }

    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "whole-program field-effects analyze + opt prepass with zero-clone daemon RAM caching"
    )]
    fn run_whole_program_field_effects_prepass(
        &mut self,
        rewritten_funcs: &mut AbiRewrittenFuncMap,
        miss_groups: &IndexVec<crate::link::partition::GroupIdx, super::ThinLtoMissGroup>,
        repr_bodies: &BTreeMap<JsName, crate::plan::native_types::NativeBody>,
        has_custom_allocator: bool,
        post_o_witnesses_failed: &mut u32,
        part_o_witnesses: &mut BTreeMap<PartIdx, (u32, u32)>,
        post_abi_digests: &mut Option<StageFnDigests>,
        env_digests: &mut StageEnvDigests,
    ) {
        let table = &*self.table;
        let live = &self.live;
        let opts = self.opts;
        let opt_cache = self.ram_caches.map(|c| &c.opt_fns);
        let post_o_cache = self.ram_caches.map(|c| &c.post_o_b1);
        let opts_digest = self.opts_digest;

        // Exclude partition ABI spill/sentinel names from `live` when analyzing whole-program
        // field immutability; every real missing item stays fail-closed inside `field_effects`.
        let mut excluded_synth: BTreeSet<JsName> = BTreeSet::new();
        let mut item_part: BTreeMap<&JsName, PartIdx> = BTreeMap::new();
        for group in miss_groups.iter() {
            if let Some(plan) = group.abi.plan() {
                for register in plan.spill_names() {
                    excluded_synth.insert(register.clone());
                }
                if let Some(sentinel) = plan.sentinel_err_name() {
                    excluded_synth.insert(sentinel.clone());
                }
            }
            if let Some(part_idx) = group.kind.part_idx() {
                for name in group.offered_items.iter().chain(group.abi.clones().iter()) {
                    item_part.insert(name, part_idx);
                }
            }
        }
        let live_for_fe: BTreeSet<JsName> = live
            .iter()
            .filter(|name| !excluded_synth.contains(*name))
            .cloned()
            .collect();
        let live_for_fe_digest = post_o_cache.map(|_| {
            if excluded_synth.is_empty() {
                env_digests.live(live)
            } else {
                let mut h = Hasher128::new();
                post_o_cache::hash_name_set(&mut h, &live_for_fe);
                h.finish()
            }
        });
        let field_effects: Arc<crate::analysis::field_effects::FieldEffects> =
            crate::profile::time("thin_lto.b1_field_effects.analyze", || {
                if let (Some(cache), Some(d)) = (post_o_cache, post_abi_digests.as_mut()) {
                    let fe_live_d = live_for_fe_digest.expect("computed when post_o_cache is Some");
                    let mut env_h = Hasher128::new();
                    env_h.write(b"mires.b1.field_effects.v3\0");
                    env_h.write(
                        &d.universes_digest_cached(&live_for_fe, fe_live_d)
                            .to_bytes(),
                    );
                    env_h.write(&fe_live_d.to_bytes());
                    env_h.write(&env_digests.repr_bodies(repr_bodies).to_bytes());
                    env_h.write(&[u8::from(has_custom_allocator)]);
                    let env_digest = env_h.finish();

                    if let Some(hit) = cache.probe_field_effects(env_digest, &d.exact, |n| {
                        d.equiv_for_fn(n, table, rewritten_funcs)
                    }) {
                        return hit;
                    }
                    let computed = Arc::new(crate::analysis::field_effects::analyze_cached(
                        table,
                        rewritten_funcs,
                        repr_bodies,
                        &live_for_fe,
                        has_custom_allocator,
                        Some(cache),
                        Some(d),
                    ));
                    let equiv =
                        d.get_or_compute_all_equiv_cached(table, rewritten_funcs, Some(cache));
                    cache.insert_field_effects(
                        env_digest,
                        Arc::clone(&d.exact),
                        equiv,
                        Arc::clone(&computed),
                    );
                    computed
                } else {
                    Arc::new(crate::analysis::field_effects::analyze(
                        table,
                        rewritten_funcs,
                        repr_bodies,
                        &live_for_fe,
                        has_custom_allocator,
                    ))
                }
            });

        let witness_enabled = crate::opt::witness::enabled();
        let mut fe_modified_new: BTreeSet<JsName> = BTreeSet::new();
        let mut fe_precomputed_digests: BTreeMap<JsName, CachedStageFnDigest> = BTreeMap::new();
        let mut miss_candidates: Vec<(JsName, Option<Hash128>)> = Vec::new();
        let mut record_fn_stats = |name: &JsName, fn_stats: &crate::opt::OptStats| {
            self.stats.range_asserts += u64::from(fn_stats.asserts_removed);
            self.stats.range_comparisons += u64::from(fn_stats.range_comparisons_folded);
            self.stats.witnesses_recorded += u64::from(fn_stats.witnesses_recorded);
            self.stats.witnesses_failed += u64::from(fn_stats.witnesses_failed);
            *post_o_witnesses_failed =
                post_o_witnesses_failed.saturating_add(fn_stats.witnesses_failed);
            if fn_stats.witnesses_recorded > 0 || fn_stats.witnesses_failed > 0 {
                if let Some(&part_idx) = item_part.get(name) {
                    let entry = part_o_witnesses.entry(part_idx).or_insert((0, 0));
                    entry.0 = entry.0.saturating_add(fn_stats.witnesses_recorded);
                    entry.1 = entry.1.saturating_add(fn_stats.witnesses_failed);
                }
            }
            if fn_stats.ast_dce_changed {
                self.stats.dce_items.insert(name.clone());
            }
        };

        let dynamic_witness_enabled = crate::opt::dynamic_witness::enabled();
        let fe_opt_env_hash = post_o_cache.map(|_| {
            let mut h = Hasher128::new();
            h.write(b"mires.b1.fe_opt_env.v2\0");
            h.write(&opts_digest.to_bytes());
            h.write(&[u8::from(witness_enabled), u8::from(dynamic_witness_enabled)]);
            h.write(&field_effects.content_digest().to_bytes());
            h.finish()
        });

        let has_fe_stats = |s: &crate::opt::OptStats| -> bool {
            s.asserts_removed > 0
                || s.range_comparisons_folded > 0
                || s.witnesses_recorded > 0
                || s.witnesses_failed > 0
                || s.ast_dce_changed
        };

        let mut snap_env_digest: Option<Hash128> = None;
        let mut snap_dirty = false;
        let mut snap_modified_funcs: BTreeMap<
            JsName,
            (
                Arc<VerifiedFunc<mires_jir_ssa::repr::AbiRewritten>>,
                crate::opt::OptStats,
            ),
        > = BTreeMap::new();
        let mut snap_unchanged_nonzero_stats: Vec<(JsName, crate::opt::OptStats)> = Vec::new();
        let mut any_fe_witness_failed = false;

        let results = crate::profile::time("thin_lto.b1_field_effects.opt", || {
            if let (Some(cache), Some(d), Some(env_h)) =
                (post_o_cache, post_abi_digests.as_ref(), fe_opt_env_hash)
            {
                let fe_live_d = live_for_fe_digest.expect("computed when post_o_cache is Some");
                let mut sh = Hasher128::new();
                sh.write(b"mires.b1.fe_opt.snap.v2\0");
                sh.write(&env_h.to_bytes());
                sh.write(&fe_live_d.to_bytes());
                sh.write(&env_digests.repr_keys(repr_bodies).to_bytes());
                for name in &live_for_fe {
                    if !repr_bodies.contains_key(name) {
                        if let Some(Ok(vf)) = rewritten_funcs.get(name) {
                            let policy = vf.carrier_policy();
                            if policy != mires_jir_ssa::repr::CarrierPolicy::BASELINE {
                                post_o_cache::hash_str_lp(&mut sh, name.as_str());
                                post_o_cache::hash_carrier_policy(&mut sh, policy);
                            }
                        }
                    }
                }
                let s_env = sh.finish();
                snap_env_digest = Some(s_env);

                let compute_fn_key = |name: &JsName,
                                      vf: &VerifiedFunc<mires_jir_ssa::repr::AbiRewritten>|
                 -> Option<Hash128> {
                    let lrh = d.local_raw_of(name)?;
                    let mut kh = Hasher128::new();
                    kh.write(b"mires.b1.fe_opt.fn.v2\0");
                    kh.write(&lrh.to_bytes());
                    kh.write(&env_h.to_bytes());
                    post_o_cache::hash_carrier_policy(&mut kh, vf.carrier_policy());
                    Some(kh.finish())
                };

                if let Some(snap) = cache.get_fe_opt_snapshot(s_env) {
                    let unchanged_stats_map: BTreeMap<&JsName, &crate::opt::OptStats> = snap
                        .unchanged_nonzero_stats
                        .iter()
                        .map(|(n, s)| (n, s))
                        .collect();
                    let mut changed_eligible: Vec<(JsName, Option<Hash128>)> = Vec::new();
                    let mut to_clone_modified: Vec<(
                        JsName,
                        Arc<VerifiedFunc<mires_jir_ssa::repr::AbiRewritten>>,
                    )> = Vec::new();
                    for name in &live_for_fe {
                        if repr_bodies.contains_key(name)
                            || table.get(name).is_none_or(|it| it.jir.interns().is_none())
                        {
                            continue;
                        }
                        let Some(Ok(vf)) = rewritten_funcs.get(name) else {
                            continue;
                        };
                        let cur_lr = d.local_raw_of(name);
                        if cur_lr.is_some() && cur_lr == snap.fn_local_raw_hashes.get(name).copied()
                        {
                            if let Some((cached_vf, fn_stats)) = snap.modified_funcs.get(name) {
                                record_fn_stats(name, fn_stats);
                                if fn_stats.witnesses_failed > 0 {
                                    any_fe_witness_failed = true;
                                }
                                to_clone_modified.push((name.clone(), Arc::clone(cached_vf)));
                                if let Some(&dig) = snap.modified_fn_digests.get(name) {
                                    fe_precomputed_digests.insert(name.clone(), dig);
                                } else {
                                    fe_modified_new.insert(name.clone());
                                }
                                snap_modified_funcs.insert(
                                    name.clone(),
                                    (Arc::clone(cached_vf), fn_stats.clone()),
                                );
                            } else if let Some(&fn_stats) = unchanged_stats_map.get(name) {
                                record_fn_stats(name, fn_stats);
                                if fn_stats.witnesses_failed > 0 {
                                    any_fe_witness_failed = true;
                                }
                                snap_unchanged_nonzero_stats.push((name.clone(), fn_stats.clone()));
                            }
                        } else {
                            snap_dirty = true;
                            changed_eligible.push((name.clone(), compute_fn_key(name, vf)));
                        }
                    }
                    if to_clone_modified.len() > 32 && crate::par::num_threads() > 1 {
                        let cloned = crate::par::map_owned(to_clone_modified, |(n, arc)| {
                            (n, (*arc).clone())
                        });
                        for (name, vf) in cloned {
                            rewritten_funcs.insert(name, Ok(vf));
                        }
                    } else {
                        for (name, arc) in to_clone_modified {
                            rewritten_funcs.insert(name, Ok((*arc).clone()));
                        }
                    }
                    if !changed_eligible.is_empty() {
                        let probe_keys: Vec<Hash128> =
                            changed_eligible.iter().filter_map(|&(_, k)| k).collect();
                        let hits = if probe_keys.is_empty() {
                            Vec::new()
                        } else {
                            cache.get_fe_opt_batch(&probe_keys)
                        };
                        let mut hit_iter = hits.into_iter();
                        for (name, key_opt) in changed_eligible {
                            let hit = key_opt.and_then(|_| hit_iter.next().flatten());
                            match hit {
                                Some(FieldEffectsOptDecision::Unchanged(fn_stats)) => {
                                    record_fn_stats(&name, &fn_stats);
                                    if fn_stats.witnesses_failed > 0 {
                                        any_fe_witness_failed = true;
                                    }
                                    if has_fe_stats(&fn_stats) {
                                        snap_unchanged_nonzero_stats.push((name, fn_stats));
                                    }
                                }
                                Some(FieldEffectsOptDecision::Changed { func, stats }) => {
                                    record_fn_stats(&name, &stats);
                                    if stats.witnesses_failed > 0 {
                                        any_fe_witness_failed = true;
                                    }
                                    rewritten_funcs.insert(name.clone(), Ok((*func).clone()));
                                    fe_modified_new.insert(name.clone());
                                    snap_modified_funcs.insert(name, (func, stats));
                                }
                                None => {
                                    miss_candidates.push((name, key_opt));
                                }
                            }
                        }
                    }
                } else {
                    snap_dirty = true;
                    let eligible: Vec<JsName> = live_for_fe
                        .iter()
                        .filter(|name| {
                            !repr_bodies.contains_key(*name)
                                && table
                                    .get(*name)
                                    .is_some_and(|it| it.jir.interns().is_some())
                                && rewritten_funcs.get(*name).is_some_and(Result::is_ok)
                        })
                        .cloned()
                        .collect();
                    let keys: Vec<Option<Hash128>> = eligible
                        .iter()
                        .map(|name| {
                            let vf = rewritten_funcs.get(name)?.as_ref().ok()?;
                            compute_fn_key(name, vf)
                        })
                        .collect();
                    let probe_keys: Vec<Hash128> = keys.iter().copied().flatten().collect();
                    let hits = cache.get_fe_opt_batch(&probe_keys);
                    let mut hit_iter = hits.into_iter();
                    let mut to_clone_changed: Vec<(
                        JsName,
                        Arc<VerifiedFunc<mires_jir_ssa::repr::AbiRewritten>>,
                    )> = Vec::new();
                    for (name, key_opt) in eligible.into_iter().zip(keys) {
                        let hit = key_opt.and_then(|_| hit_iter.next().flatten());
                        match hit {
                            Some(FieldEffectsOptDecision::Unchanged(fn_stats)) => {
                                record_fn_stats(&name, &fn_stats);
                                if fn_stats.witnesses_failed > 0 {
                                    any_fe_witness_failed = true;
                                }
                                if has_fe_stats(&fn_stats) {
                                    snap_unchanged_nonzero_stats.push((name, fn_stats));
                                }
                            }
                            Some(FieldEffectsOptDecision::Changed { func, stats }) => {
                                record_fn_stats(&name, &stats);
                                if stats.witnesses_failed > 0 {
                                    any_fe_witness_failed = true;
                                }
                                to_clone_changed.push((name.clone(), Arc::clone(&func)));
                                fe_modified_new.insert(name.clone());
                                snap_modified_funcs.insert(name, (func, stats));
                            }
                            None => {
                                miss_candidates.push((name, key_opt));
                            }
                        }
                    }
                    if to_clone_changed.len() > 32 && crate::par::num_threads() > 1 {
                        let cloned =
                            crate::par::map_owned(to_clone_changed, |(n, arc)| (n, (*arc).clone()));
                        for (name, vf) in cloned {
                            rewritten_funcs.insert(name, Ok(vf));
                        }
                    } else {
                        for (name, arc) in to_clone_changed {
                            rewritten_funcs.insert(name, Ok((*arc).clone()));
                        }
                    }
                }
            } else {
                for name in &live_for_fe {
                    if !repr_bodies.contains_key(name)
                        && table.get(name).is_some_and(|it| it.jir.interns().is_some())
                        && rewritten_funcs.get(name).is_some_and(Result::is_ok)
                    {
                        miss_candidates.push((name.clone(), None));
                    }
                }
            }

            if miss_candidates.is_empty() {
                return Vec::new();
            }

            let mut work: Vec<(
                JsName,
                VerifiedFunc<mires_jir_ssa::repr::AbiRewritten>,
                &crate::jir::Interns,
                Option<Hash128>,
            )> = Vec::with_capacity(miss_candidates.len());
            for (name, fe_key) in miss_candidates {
                let Some(interns) = table.get(&name).and_then(|item| item.jir.interns()) else {
                    continue;
                };
                if let Some(Ok(func)) = rewritten_funcs.remove(&name) {
                    work.push((name, func, interns, fe_key));
                }
            }
            if work.is_empty() {
                return Vec::new();
            }
            // Schedule heaviest functions first (LPT by op-weighted block cost) so giant functions
            // never create a late-wave tail across `par::map_owned` chunks.
            work.sort_by(|a, b| {
                let weight = |f: &VerifiedFunc<mires_jir_ssa::repr::AbiRewritten>| -> usize {
                    f.as_func()
                        .blocks
                        .iter()
                        .map(|blk| blk.plain_ops.len() + 2)
                        .sum()
                };
                weight(&b.1).cmp(&weight(&a.1)).then_with(|| a.0.cmp(&b.0))
            });
            let type_cache = opt_cache.map(|_| {
                crate::link::compile::fn_cache::TypeTableHashCache::from_interns(
                    work.iter().map(|(_, _, interns, _)| *interns),
                )
            });
            let field_effects_ref = field_effects.as_ref();
            crate::par::map_owned(work, |(name, func, interns, fe_key)| {
                let pre_ir_hash =
                    fe_key.map(|_| post_o_cache::hash_func_ir_only_raw(func.as_func(), interns));
                let key = opt_cache.zip(type_cache.as_ref()).map(|(_, tc)| {
                    crate::link::compile::fn_cache::compute_field_effects_opt_key(
                        &name,
                        &func,
                        interns,
                        opts_digest,
                        field_effects_ref,
                        tc,
                    )
                });
                if let (Some(cache), Some(k)) = (opt_cache, key) {
                    if let Some(cached) = cache.get(k) {
                        let unchanged = pre_ir_hash.is_some_and(|pre| {
                            post_o_cache::hash_func_ir_only_raw(cached.func.as_func(), interns)
                                == pre
                        });
                        let fe_pending = fe_key.map(|fk| {
                            let decision = if unchanged {
                                FieldEffectsOptDecision::Unchanged(cached.stats.clone())
                            } else {
                                FieldEffectsOptDecision::Changed {
                                    func: Arc::new(cached.func.clone()),
                                    stats: cached.stats.clone(),
                                }
                            };
                            (fk, decision)
                        });
                        return (
                            name,
                            Ok(cached.func.clone()),
                            cached.stats.clone(),
                            None,
                            fe_pending,
                            !unchanged,
                        );
                    }
                }
                let mut fn_stats = crate::opt::OptStats::default();
                let saved = witness_enabled.then(|| func.clone());
                let outcome = crate::opt::pipeline::optimize_verified_field_effects_prepass(
                    func,
                    &interns.types,
                    interns,
                    opts,
                    None,
                    None,
                    field_effects_ref,
                    Some(name.as_str()),
                    &mut fn_stats,
                );
                let res = match outcome {
                    Err(Decline::Proof(_)) if saved.is_some() => {
                        let recovered = saved.expect("checked above");
                        let recorded = fn_stats.witnesses_recorded;
                        let failed = fn_stats.witnesses_failed.max(1);
                        fn_stats = crate::opt::OptStats {
                            witnesses_recorded: recorded,
                            witnesses_failed: failed,
                            ..crate::opt::OptStats::default()
                        };
                        Ok(recovered)
                    }
                    other => other,
                };
                let unchanged = match (&res, pre_ir_hash) {
                    (Ok(opt_fn), Some(pre)) => {
                        post_o_cache::hash_func_ir_only_raw(opt_fn.as_func(), interns) == pre
                    }
                    _ => false,
                };
                let pending = match (&res, key) {
                    (Ok(opt_fn), Some(k)) if fn_stats.witnesses_failed == 0 => Some((
                        k,
                        Arc::new(crate::daemon::CachedOptFunc {
                            func: opt_fn.clone(),
                            stats: fn_stats.clone(),
                        }),
                    )),
                    _ => None,
                };
                let fe_pending = match (&res, fe_key) {
                    (Ok(opt_fn), Some(fk)) if fn_stats.witnesses_failed == 0 => Some((
                        fk,
                        if unchanged {
                            FieldEffectsOptDecision::Unchanged(fn_stats.clone())
                        } else {
                            FieldEffectsOptDecision::Changed {
                                func: Arc::new(opt_fn.clone()),
                                stats: fn_stats.clone(),
                            }
                        },
                    )),
                    _ => None,
                };
                (name, res, fn_stats, pending, fe_pending, !unchanged)
            })
        });
        let mut fe_decisions_to_insert: Vec<(Hash128, FieldEffectsOptDecision)> = Vec::new();
        for (name, res, fn_stats, pending, fe_pending, was_changed) in results {
            if let (Some(cache), Some((k, entry))) = (opt_cache, pending) {
                cache.insert(k, entry);
            }
            if let Some(entry) = fe_pending {
                fe_decisions_to_insert.push(entry);
            }
            record_fn_stats(&name, &fn_stats);
            if fn_stats.witnesses_failed > 0 {
                any_fe_witness_failed = true;
            }
            if was_changed {
                if snap_dirty {
                    if let Ok(ref vf) = res {
                        snap_modified_funcs
                            .insert(name.clone(), (Arc::new(vf.clone()), fn_stats.clone()));
                    }
                }
                fe_modified_new.insert(name.clone());
            } else if snap_dirty && has_fe_stats(&fn_stats) {
                snap_unchanged_nonzero_stats.push((name.clone(), fn_stats));
            }
            rewritten_funcs.insert(name, res);
        }
        let pre_fe_local_raw = if snap_dirty && !any_fe_witness_failed {
            post_abi_digests
                .as_ref()
                .map(|d| Arc::clone(&d.local_raw_id))
        } else {
            None
        };
        if !fe_precomputed_digests.is_empty() || !fe_modified_new.is_empty() {
            if let Some(d) = post_abi_digests.as_mut() {
                d.apply_precomputed_and_update_with_cache(
                    &fe_precomputed_digests,
                    &fe_modified_new,
                    self.table,
                    rewritten_funcs,
                    false,
                    post_o_cache,
                );
            }
        }
        if let Some(cache) = post_o_cache {
            if !fe_decisions_to_insert.is_empty() {
                cache.insert_fe_opt_batch(fe_decisions_to_insert);
            }
            if snap_dirty && !any_fe_witness_failed {
                if let (Some(s_env), Some(pre_lr), Some(d)) =
                    (snap_env_digest, pre_fe_local_raw, post_abi_digests.as_ref())
                {
                    let mut modified_fn_digests = BTreeMap::new();
                    for name in snap_modified_funcs.keys() {
                        if let Some(dig) = d.snapshot_fn_digest(name) {
                            modified_fn_digests.insert(name.clone(), dig);
                        }
                    }
                    cache.insert_fe_opt_snapshot(
                        s_env,
                        Arc::new(CachedFieldEffectsOptSnapshot {
                            fn_local_raw_hashes: pre_lr,
                            modified_funcs: snap_modified_funcs,
                            modified_fn_digests,
                            unchanged_nonzero_stats: snap_unchanged_nonzero_stats,
                        }),
                    );
                }
            }
        }
    }

    fn record_miss_batch_stats(
        spliced: &mut ThinLtoHitSpliceState,
        stats: &mut ThinLtoAccumulatedStats,
        miss_out: &super::ThinLtoLowerBatchOutput,
    ) {
        for abi_summary in miss_out.part_abi_summary.values() {
            spliced.max_spills = spliced.max_spills.max(abi_summary.spills_used);
            spliced.any_sentinel_err |= abi_summary.uses_sentinel_err;
        }
        stats.abi_json = miss_out.abi_json.clone();

        for outcome in miss_out.outcomes.values() {
            if let ThinLtoItemOutcome::Applied {
                stats: item_stats, ..
            } = outcome
            {
                stats.range_asserts += u64::from(item_stats.asserts_removed);
                stats.range_comparisons += u64::from(item_stats.range_comparisons_folded);
            }
        }
        for &(rec, fail) in miss_out.item_witnesses.values() {
            stats.witnesses_recorded += u64::from(rec);
            stats.witnesses_failed += u64::from(fail);
        }
    }
}

fn collect_direct_fn_refs_in_const(
    tree: &mires_object::jir::semantic::ConstTree,
    interns: &Interns,
    item_refs: &BTreeSet<JsName>,
    out: &mut BTreeSet<JsName>,
) {
    use mires_object::jir::semantic::{ConstTree, GlobalReference};
    match tree {
        ConstTree::Global {
            target: GlobalReference::Function(dir),
            ..
        } => {
            if let Some(s) = interns.str(dir.link_name) {
                if let Some(existing) = item_refs.get(s) {
                    out.insert(existing.clone());
                }
            }
        }
        ConstTree::Aggregate(elems)
        | ConstTree::Variant { fields: elems, .. }
        | ConstTree::Slice(elems)
        | ConstTree::ConstSlot {
            elements: elems, ..
        } => {
            for el in elems {
                collect_direct_fn_refs_in_const(el, interns, item_refs, out);
            }
        }
        ConstTree::Reference(inner) | ConstTree::Dyn { data: inner, .. } => {
            collect_direct_fn_refs_in_const(inner, interns, item_refs, out);
        }
        _ => {}
    }
}

fn collect_direct_fn_refs_in_item_refs(
    func: &Func,
    interns: &Interns,
    item_refs: &BTreeSet<JsName>,
) -> BTreeSet<JsName> {
    use mires_jir_ssa::repr::{OpKind, RCallee};
    let mut out = BTreeSet::new();
    for block in &func.blocks {
        for op in block.all_ops() {
            match &op.kind {
                OpKind::Const(tree) => {
                    collect_direct_fn_refs_in_const(tree, interns, item_refs, &mut out);
                }
                OpKind::Call {
                    callee: RCallee::Direct { link_name, .. },
                    ..
                } => {
                    if let Some(s) = interns.str(*link_name) {
                        if let Some(existing) = item_refs.get(s) {
                            out.insert(existing.clone());
                        }
                    }
                }
                _ => {}
            }
        }
    }
    out
}

pub(super) fn collect_all_pre_abi_refs<'a>(
    part_pre_abi: &'a [PartitionPreAbi],
    extra_pre_abi: &'a PreAbiFuncMap,
) -> BTreeMap<JsName, Result<&'a Func, Decline>> {
    let mut out = BTreeMap::new();
    for entry in part_pre_abi {
        for (name, res) in &entry.funcs {
            out.insert(
                name.clone(),
                match res {
                    Ok(vf) => Ok(vf.as_func()),
                    Err(d) => Err(d.clone()),
                },
            );
        }
    }
    for (name, res) in extra_pre_abi {
        out.insert(
            name.clone(),
            match res {
                Ok(vf) => Ok(vf.as_func()),
                Err(d) => Err(d.clone()),
            },
        );
    }
    out
}

pub(super) fn collect_base_abi_excluded(
    part_pre_abi: &[PartitionPreAbi],
    extra_pre_abi: &PreAbiFuncMap,
    repr: &ReprOutcome,
    str_region: &InstalledStrRegion,
    global_windowed: &BTreeMap<JsName, u64>,
) -> BTreeSet<ItemId> {
    let mut abi_excluded: BTreeSet<ItemId> = str_region.abi_excluded_ids().collect();
    if repr.bodies.is_empty() && global_windowed.is_empty() {
        return abi_excluded;
    }
    let mut name_to_id: BTreeMap<&str, ItemId> = BTreeMap::new();
    for entry in part_pre_abi {
        for (name, res) in &entry.funcs {
            if let Ok(func) = res {
                name_to_id.insert(name.as_str(), func.item);
            }
        }
    }
    for (name, res) in extra_pre_abi {
        if let Ok(func) = res {
            name_to_id.insert(name.as_str(), func.item);
        }
    }
    for source in repr.bodies.keys() {
        if let Some(&id) = name_to_id.get(source.as_str()) {
            abi_excluded.insert(id);
        }
    }
    for body in repr.bodies.values() {
        for stmt in &body.statements {
            crate::jsast::visit_idents(stmt, &mut |ident| {
                if let Some(&id) = name_to_id.get(ident) {
                    abi_excluded.insert(id);
                }
            });
        }
    }
    for name in global_windowed.keys() {
        if let Some(&id) = name_to_id.get(name.as_str()) {
            abi_excluded.insert(id);
        }
    }
    abi_excluded
}

impl ThinLtoMissRunner<'_> {
    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "post-O refresh coordinates dead_static_once, post_o_heap, prune_drops, and react_memo on one gathered PreAbiFuncMap"
    )]
    fn run_whole_program_post_o_refresh(
        &mut self,
        work: &mut BuiltMissWork,
        collected: &mut PhaseOCollected,
        all_funcs: &mut PreAbiFuncMap,
        owner_part_pos: &BTreeMap<JsName, usize>,
        repr: &mut ReprOutcome,
        post_o_digests: &mut Option<StageFnDigests>,
        env_digests: &mut StageEnvDigests,
    ) -> (
        u32,
        Option<crate::analysis::str_provenance::CachedPostOStrProv>,
    ) {
        let post_o_cache = self.ram_caches.map(|c| &c.post_o_b1);
        if self.opts.is_optimized() {
            if let Some(cache) = post_o_cache {
                if post_o_digests.is_none() {
                    let handoff = collected.pre_o_non_fn_handoff.take();
                    *post_o_digests = Some(self.compute_post_o_digests_from_owner_map(
                        all_funcs,
                        owner_part_pos,
                        &collected.part_post_o_keys,
                        handoff.as_ref(),
                        cache,
                    ));
                }
            }
            let witness_flags = [
                u8::from(crate::opt::witness::enabled()),
                u8::from(crate::opt::dynamic_witness::enabled()),
            ];
            let mut dso_touched = crate::profile::time("thin_lto.b1_dead_static_once", || {
                if let (Some(cache), Some(d)) = (post_o_cache, post_o_digests.as_mut()) {
                    let live_d = env_digests.live(&self.live);
                    let mut env_h = Hasher128::new();
                    env_h.write(b"mires.b1.dead_static_once.v2\0");
                    env_h.write(&self.opts_digest.to_bytes());
                    env_h.write(&env_digests.roots(self.opts.roots()).to_bytes());
                    env_h.write(&d.universes_digest_cached(&self.live, live_d).to_bytes());
                    env_h.write(&live_d.to_bytes());
                    env_h.write(&env_digests.item_index(&work.item_index).to_bytes());
                    env_h.write(&witness_flags);
                    for (name, res) in all_funcs.iter() {
                        if let Ok(vf) = res {
                            let policy = vf.carrier_policy();
                            if policy != mires_jir_ssa::repr::CarrierPolicy::BASELINE {
                                post_o_cache::hash_str_lp(&mut env_h, name.as_str());
                                post_o_cache::hash_carrier_policy(&mut env_h, policy);
                            }
                        }
                    }
                    let env_digest = env_h.finish();

                    if let Some(hit) = cache.probe_dead_static_once(
                        env_digest,
                        &d.exact,
                        |n| d.local_raw_of(n),
                        |n, vf_func| {
                            let item = self.table.get(n)?;
                            let cur_ins = item.jir.interns()?;
                            let ex = d.exact_of(n)?;
                            Some(post_o_cache::compute_func_interns_binding_hash(
                                n, vf_func, item, cur_ins, ex,
                            ))
                        },
                        |n| d.equiv_for_fn_dso(n, self.table, all_funcs),
                    ) {
                        let mut touched = BTreeSet::new();
                        for (name, vf) in hit.modified_funcs {
                            all_funcs.insert(name.clone(), Ok((*vf).clone()));
                            touched.insert(name);
                        }
                        return touched;
                    }
                    let pre_exact = Arc::clone(&d.exact);
                    let pre_equiv =
                        d.get_or_compute_all_equiv_dso_cached(self.table, all_funcs, Some(cache));
                    let touched = crate::opt::dead_static_once::run(
                        self.table,
                        all_funcs,
                        &self.live,
                        self.opts,
                        &work.item_index,
                    );
                    let mut touched_input_local_raw_hashes = BTreeMap::new();
                    let mut touched_output_binding_hashes = BTreeMap::new();
                    let mut modified_funcs = BTreeMap::new();
                    let mut all_valid = true;
                    for name in &touched {
                        let (Some(Ok(vf)), Some(item), Some(lraw), Some(&ex)) = (
                            all_funcs.get(name),
                            self.table.get(name),
                            d.local_raw_of(name),
                            pre_exact.get(name),
                        ) else {
                            all_valid = false;
                            break;
                        };
                        let Some(cur_ins) = item.jir.interns() else {
                            all_valid = false;
                            break;
                        };
                        touched_input_local_raw_hashes.insert(name.clone(), lraw);
                        touched_output_binding_hashes.insert(
                            name.clone(),
                            post_o_cache::compute_func_interns_binding_hash(
                                name,
                                vf.as_func(),
                                item,
                                cur_ins,
                                ex,
                            ),
                        );
                        modified_funcs.insert(name.clone(), Arc::new(vf.clone()));
                    }
                    if all_valid {
                        cache.insert_dead_static_once(
                            env_digest,
                            pre_exact,
                            pre_equiv,
                            CachedDeadStaticOnceResult {
                                modified_funcs,
                                touched_input_local_raw_hashes,
                                touched_output_binding_hashes,
                            },
                        );
                    }
                    touched
                } else {
                    crate::opt::dead_static_once::run(
                        self.table,
                        all_funcs,
                        &self.live,
                        self.opts,
                        &work.item_index,
                    )
                }
            });
            if !dso_touched.is_empty() {
                if let Some(d) = post_o_digests.as_mut() {
                    d.update_touched(&dso_touched, self.table, all_funcs);
                }
            }
            let sym_touched = crate::profile::time("thin_lto.b1_promote_symbol_once", || {
                if let (Some(cache), Some(d)) = (post_o_cache, post_o_digests.as_mut()) {
                    let live_d = env_digests.live(&self.live);
                    let mut env_h = Hasher128::new();
                    env_h.write(b"mires.b1.promote_symbol_once.v2\0");
                    env_h.write(&self.opts_digest.to_bytes());
                    env_h.write(&env_digests.roots(self.opts.roots()).to_bytes());
                    env_h.write(&d.universes_digest_cached(&self.live, live_d).to_bytes());
                    env_h.write(&live_d.to_bytes());
                    env_h.write(&env_digests.item_index(&work.item_index).to_bytes());
                    env_h.write(&witness_flags);
                    for (name, res) in all_funcs.iter() {
                        if let Ok(vf) = res {
                            let policy = vf.carrier_policy();
                            if policy != mires_jir_ssa::repr::CarrierPolicy::BASELINE {
                                post_o_cache::hash_str_lp(&mut env_h, name.as_str());
                                post_o_cache::hash_carrier_policy(&mut env_h, policy);
                            }
                        }
                    }
                    let env_digest = env_h.finish();

                    if let Some(hit) = cache.probe_promote_symbol_once(
                        env_digest,
                        &d.exact,
                        |entry| {
                            post_o_cache::validate_promote_symbol_once_entry(entry, self.table, d)
                        },
                        |n| d.equiv_for_fn(n, self.table, all_funcs),
                    ) {
                        let mut touched = BTreeSet::new();
                        for (name, (vf, ins_opt, added_refs)) in hit.modified_funcs {
                            all_funcs.insert(name.clone(), Ok((*vf).clone()));
                            if let Some(item) = self.table.get_mut(&name) {
                                if let Some(arc) = ins_opt {
                                    item.jir.use_shared_interns(arc);
                                }
                                item.refs.extend(added_refs);
                            }
                            touched.insert(name);
                        }
                        return touched;
                    }
                    let pre_exact = Arc::clone(&d.exact);
                    let pre_equiv =
                        d.get_or_compute_all_equiv_cached(self.table, all_funcs, Some(cache));
                    let pre_interns_arcs: BTreeMap<JsName, Option<Arc<Interns>>> = all_funcs
                        .keys()
                        .map(|n| {
                            (
                                n.clone(),
                                self.table
                                    .get(n)
                                    .and_then(post_o_cache::extract_linked_interns_arc),
                            )
                        })
                        .collect();
                    let touched = crate::opt::dead_static_once::promote_pure_symbol_once(
                        self.table,
                        all_funcs,
                        &self.live,
                        self.opts,
                        &work.item_index,
                    );
                    let mut touched_input_local_raw_hashes = BTreeMap::new();
                    let mut touched_input_raw_hashes = BTreeMap::new();
                    let mut touched_output_binding_hashes = BTreeMap::new();
                    let mut modified_funcs = BTreeMap::new();
                    let mut all_valid = true;
                    for name in &touched {
                        let (Some(Ok(vf)), Some(item), Some(lraw)) = (
                            all_funcs.get(name),
                            self.table.get(name),
                            d.local_raw_of(name),
                        ) else {
                            all_valid = false;
                            break;
                        };
                        touched_input_local_raw_hashes.insert(name.clone(), lraw);
                        let post_arc = post_o_cache::extract_linked_interns_arc(item);
                        let pre_arc = pre_interns_arcs.get(name).and_then(Option::as_ref);
                        let interns_changed = match (pre_arc, post_arc.as_ref()) {
                            (None, None) => false,
                            (Some(a), Some(b)) => !Arc::ptr_eq(a, b),
                            _ => true,
                        };
                        let ins_arc = if interns_changed { post_arc } else { None };
                        if ins_arc.is_some() {
                            let Some(raw) = d.raw_of(name) else {
                                all_valid = false;
                                break;
                            };
                            touched_input_raw_hashes.insert(name.clone(), raw);
                        } else {
                            let (Some(cur_ins), Some(&ex)) =
                                (item.jir.interns(), pre_exact.get(name))
                            else {
                                all_valid = false;
                                break;
                            };
                            touched_output_binding_hashes.insert(
                                name.clone(),
                                post_o_cache::compute_func_interns_binding_hash(
                                    name,
                                    vf.as_func(),
                                    item,
                                    cur_ins,
                                    ex,
                                ),
                            );
                        }
                        let direct_refs = item
                            .jir
                            .interns()
                            .map(|ins| {
                                collect_direct_fn_refs_in_item_refs(vf.as_func(), ins, &item.refs)
                            })
                            .unwrap_or_default();
                        modified_funcs
                            .insert(name.clone(), (Arc::new(vf.clone()), ins_arc, direct_refs));
                    }
                    if all_valid {
                        cache.insert_promote_symbol_once(
                            env_digest,
                            pre_exact,
                            pre_equiv,
                            CachedPromoteSymbolOnceResult {
                                modified_funcs,
                                touched_input_local_raw_hashes,
                                touched_input_raw_hashes,
                                touched_output_binding_hashes,
                            },
                        );
                    }
                    touched
                } else {
                    crate::opt::dead_static_once::promote_pure_symbol_once(
                        self.table,
                        all_funcs,
                        &self.live,
                        self.opts,
                        &work.item_index,
                    )
                }
            });
            if !sym_touched.is_empty() {
                if let Some(d) = post_o_digests.as_mut() {
                    d.update_touched(&sym_touched, self.table, all_funcs);
                }
            }
            dso_touched.extend(sym_touched);
            if !dso_touched.is_empty() {
                self.stats.dce_items.extend(dso_touched.iter().cloned());
                repr.touched.extend(dso_touched);
            }
        }

        let mut new_post_o_ssa: Vec<(JsName, VerifiedFunc<PreAbi>)> = Vec::new();
        let mut cached_post_o_str_prov: Option<
            crate::analysis::str_provenance::CachedPostOStrProv,
        > = None;
        let mut repr_upgraded = false;
        crate::profile::time("thin_lto.b1_post_o_heap", || {
            if let Some(cache) = post_o_cache {
                if post_o_digests.is_none() {
                    let handoff = collected.pre_o_non_fn_handoff.take();
                    *post_o_digests = Some(self.compute_post_o_digests_from_owner_map(
                        all_funcs,
                        owner_part_pos,
                        &collected.part_post_o_keys,
                        handoff.as_ref(),
                        cache,
                    ));
                }
            }
            type PostSsaFieldSets = (
                BTreeSet<(mires_object::jir::types::TypeId, u32)>,
                BTreeSet<(mires_object::jir::types::TypeId, u32)>,
            );
            type PostOHeapInsertKey = (
                Hash128,
                Arc<BTreeMap<JsName, Hash128>>,
                Arc<BTreeMap<JsName, Hash128>>,
            );
            let mut cached_post_ssa_fields: Option<PostSsaFieldSets> = None;
            let mut miss_insert_key: Option<PostOHeapInsertKey> = None;
            let (byte_views, analysis) = if let (Some(cache), Some(d)) =
                (post_o_cache, post_o_digests.as_mut())
            {
                let mut env_h = Hasher128::new();
                env_h.write(b"mires.b1.post_o_heap.v3\0");
                env_h.write(&self.opts_digest.to_bytes());
                env_h.write(&env_digests.roots(self.opts.roots()).to_bytes());
                env_h.write(&d.all_universes_digest().to_bytes());
                env_h.write(&[
                    u8::from(self.plan.str_prov.is_fat()),
                    u8::from(self.plan.str_prov.is_fat_decoupled()),
                    u8::from(self.plan.str_prov.string_observed()),
                    u8::from(work.eff_heap.locked_modes.native_string),
                    u8::from(work.eff_heap.locked_modes.native_vec),
                ]);
                env_h.write(&env_digests.pod_flat(&self.plan.pod_flat).to_bytes());
                env_h.write(&env_digests.repr_bodies(&repr.bodies).to_bytes());
                env_h.write(&env_digests.enum_smi_split(&self.plan.enum_repr).to_bytes());
                let env_digest = env_h.finish();

                if let Some(hit) = cache.probe_post_o_heap(env_digest, &d.exact, |n| {
                    d.equiv_for_fn(n, self.table, all_funcs)
                }) {
                    if let Some(ref sp) = hit.post_o_str_prov {
                        if self.plan.str_prov.is_fat_decoupled() {
                            self.plan
                                .str_prov
                                .observe_string_provenance(sp.plan.string_provenance_observed());
                        }
                        cached_post_o_str_prov = Some((**sp).clone());
                    }
                    cached_post_ssa_fields = Some((hit.smi_u32_fields, hit.split_i64_fields));
                    (hit.byte_views, hit.analysis)
                } else {
                    if self.plan.str_prov.is_fat_decoupled() {
                        let post_prov =
                            crate::analysis::str_provenance::analyze_plan_cached_for_region(
                                self.table,
                                all_funcs,
                                &repr.bodies,
                                self.opts.roots(),
                            );
                        self.plan
                            .str_prov
                            .observe_string_provenance(post_prov.plan.string_provenance_observed());
                        cached_post_o_str_prov = Some(post_prov);
                    }
                    let (bv, an) = Stage2HeapState::compute_from_funcs(
                        self.table,
                        all_funcs,
                        &repr.bodies,
                        self.plan,
                        self.opts,
                        Some(cache),
                        Some(d),
                    );
                    let equiv =
                        d.get_or_compute_all_equiv_cached(self.table, all_funcs, Some(cache));
                    miss_insert_key = Some((env_digest, Arc::clone(&d.exact), equiv));
                    (bv, an)
                }
            } else {
                if self.plan.str_prov.is_fat_decoupled() {
                    let post_prov = crate::analysis::str_provenance::analyze_plan_cached_for_region(
                        self.table,
                        all_funcs,
                        &repr.bodies,
                        self.opts.roots(),
                    );
                    self.plan
                        .str_prov
                        .observe_string_provenance(post_prov.plan.string_provenance_observed());
                    cached_post_o_str_prov = Some(post_prov);
                }
                Stage2HeapState::compute_from_funcs(
                    self.table,
                    all_funcs,
                    &repr.bodies,
                    self.plan,
                    self.opts,
                    None,
                    None,
                )
            };
            // Mirror monolithic `driver.rs`: when Phase O + `repr.bodies` eliminate raw-allocator
            // fallbacks (e.g. `hashbrown` or `from_iter_in_place` -> `shrink_impl_runtime`) and unlock
            // `native_string_enabled` / `native_vec_enabled`, re-emit `repr.bodies` against the
            // upgraded `HeapPlan` instead of clamping the upgrade back down to stale pre-repr modes.
            if (!repr.bodies.is_empty() || !repr.ssa_bodies.is_empty())
                && work.eff_heap.locked_modes.is_upgraded_by(&analysis.plan)
            {
                let repr_live = crate::analysis::heap::filter_live_for_repr(
                    self.table,
                    all_funcs,
                    &self.live,
                    self.opts,
                    &analysis.plan,
                );
                let repr_cx = crate::plan::native_types::ReprCx {
                    opts: self.opts,
                    drop_glue: &work.drop_glue_index,
                    heap: &analysis.plan,
                };
                let new_repr = crate::profile::time("thin_lto.b1_native_types.post_o", || {
                    crate::plan::native_types::plan_and_commit_post_o_cached(
                        self.table,
                        all_funcs,
                        &repr_live,
                        &repr_cx,
                        repr,
                        post_o_cache,
                        post_o_digests.as_ref(),
                    )
                });
                let (verify_bv, verify_analysis) = Stage2HeapState::compute_from_funcs(
                    self.table,
                    all_funcs,
                    &new_repr.bodies,
                    self.plan,
                    self.opts,
                    post_o_cache,
                    post_o_digests.as_ref(),
                );
                let upgraded_modes = NativeContainerModes::from_heap(&analysis.plan);
                if NativeContainerModes::from_heap(&verify_analysis.plan) == upgraded_modes
                    && repr.is_compatible_post_o_upgrade(&new_repr)
                {
                    new_post_o_ssa = new_repr
                        .ssa_bodies
                        .iter()
                        .filter(|(name, _)| !repr.ssa_bodies.contains_key(*name))
                        .map(|(name, f)| (name.clone(), f.clone()))
                        .collect();
                    let mut merged_touched = std::mem::take(&mut repr.touched);
                    merged_touched.extend(new_repr.touched.iter().cloned());
                    *repr = new_repr;
                    repr.touched = merged_touched;
                    repr_upgraded = true;
                    env_digests.invalidate_repr();
                    work.eff_heap.locked_modes = upgraded_modes;
                    work.eff_heap.install_from_funcs(
                        self.table,
                        all_funcs,
                        &repr.bodies,
                        self.plan,
                        verify_bv,
                        verify_analysis,
                    );
                    env_digests.invalidate_heap();
                    return;
                }
            }
            if let Some((smi_u32, split_i64)) = cached_post_ssa_fields {
                work.eff_heap.install_from_cached_hit(
                    &repr.bodies,
                    self.plan,
                    byte_views,
                    analysis,
                    smi_u32,
                    split_i64,
                );
            } else {
                let analysis_for_cache = miss_insert_key.is_some().then(|| analysis.clone());
                work.eff_heap.install_from_funcs(
                    self.table,
                    all_funcs,
                    &repr.bodies,
                    self.plan,
                    byte_views,
                    analysis,
                );
                if let (Some(cache), Some((env_digest, exact, equiv)), Some(an_cache)) =
                    (post_o_cache, miss_insert_key, analysis_for_cache)
                {
                    cache.insert_post_o_heap(
                        env_digest,
                        exact,
                        equiv,
                        CachedPostOHeapResult {
                            byte_views,
                            analysis: an_cache,
                            post_o_str_prov: cached_post_o_str_prov
                                .as_ref()
                                .map(|p| Arc::new(p.clone())),
                            smi_u32_fields: work.eff_heap.snapshot.heap.smi_u32_fields().clone(),
                            split_i64_fields: work
                                .eff_heap
                                .snapshot
                                .heap
                                .split_i64_fields()
                                .clone(),
                        },
                    );
                }
            }
            env_digests.invalidate_heap();
        });
        if repr_upgraded || !new_post_o_ssa.is_empty() {
            cached_post_o_str_prov = None;
        }
        if !new_post_o_ssa.is_empty() {
            let mut ssa_touched = BTreeSet::new();
            for (name, ssa_func) in new_post_o_ssa {
                ssa_touched.insert(name.clone());
                if all_funcs.contains_key(&name) {
                    all_funcs.insert(name, Ok(ssa_func));
                }
            }
            if let Some(d) = post_o_digests.as_mut() {
                d.update_touched(&ssa_touched, self.table, all_funcs);
            }
        }
        if !repr.bodies.is_empty() {
            redecode_evicted_repr_bodies(self.table, &repr.bodies);
        }

        let passes = PassConfig::from_opts(self.opts);
        if !passes.o_group() {
            return (0, cached_post_o_str_prov);
        }

        let mut witnesses_failed = 0u32;
        {
            let mut active_funcs = WithoutReprBodiesMapGuard::new(all_funcs, &repr.bodies);

            if !repr.authenticated_random_state_ctors.is_empty() {
                let rs_dirty = crate::profile::time("thin_lto.b1_post_random_state_dce", || {
                    crate::plan::native_types::eliminate_dead_random_state_calls(
                        self.table,
                        &mut active_funcs,
                        &repr.authenticated_random_state_ctors,
                        &repr.discarding_hasher_callees,
                    )
                });
                if !rs_dirty.is_empty() {
                    cached_post_o_str_prov = None;
                    if let Some(d) = post_o_digests.as_mut() {
                        d.update_touched(&rs_dirty, self.table, &active_funcs);
                    }
                    self.stats.dce_items.extend(rs_dirty);
                }
            }

            let post_pruned_drops = crate::profile::time("thin_lto.b1_post_prune_drops", || {
                let noop_dyn_drops = crate::opt::devirtualize::WorldClosure::from_cha_targets(
                    self.plan.cha_targets.clone(),
                )
                .noop_dyn_drop_traits(self.table);
                if let (Some(cache), Some(d)) = (post_o_cache, post_o_digests.as_mut()) {
                    let mut env_h = Hasher128::new();
                    env_h.write(b"mires.b1.post_prune_drops.v3\0");
                    env_h.write(&d.all_universes_digest().to_bytes());
                    env_h.write(&[u8::from(crate::opt::witness::enabled())]);
                    env_h.write(&env_digests.heap(&work.eff_heap.snapshot.heap).to_bytes());
                    env_h.write(&env_digests.repr_keys(&repr.bodies).to_bytes());
                    post_o_cache::hash_name_set(&mut env_h, &repr.noop_drop_glues);
                    post_o_cache::hash_type_set(&mut env_h, &repr.committed_rcfree_types);
                    env_h.write(&(noop_dyn_drops.len() as u64).to_le_bytes());
                    for def in &noop_dyn_drops {
                        env_h.write(&def.crate_id.to_le_bytes());
                        env_h.write(&def.local_hash.to_le_bytes());
                    }
                    for (name, res) in active_funcs.iter() {
                        if let Ok(vf) = res {
                            let policy = vf.carrier_policy();
                            if policy != mires_jir_ssa::repr::CarrierPolicy::BASELINE {
                                post_o_cache::hash_str_lp(&mut env_h, name.as_str());
                                post_o_cache::hash_carrier_policy(&mut env_h, policy);
                            }
                        }
                    }
                    let env_digest = env_h.finish();

                    if let Some(hit) = cache.probe_prune_drops(
                        env_digest,
                        &d.exact,
                        |n| d.local_raw_of(n),
                        |n| d.equiv_for_fn(n, self.table, &active_funcs),
                    ) {
                        let mut touched = BTreeSet::new();
                        for (name, vf) in hit.modified_funcs {
                            active_funcs.insert(name.clone(), Ok((*vf).clone()));
                            touched.insert(name);
                        }
                        return touched;
                    }
                    let pre_exact = Arc::clone(&d.exact);
                    let pre_equiv =
                        d.get_or_compute_all_equiv_cached(self.table, &active_funcs, Some(cache));
                    let touched =
                        crate::opt::prune_drops::run_with_extra_noops_rcfree_dyn_and_cache(
                            self.table,
                            &mut active_funcs,
                            &work.eff_heap.snapshot.heap,
                            &repr.noop_drop_glues,
                            &repr.committed_rcfree_types,
                            &noop_dyn_drops,
                            Some(cache),
                            Some(d),
                        );
                    let touched_input_local_raw_hashes: Option<BTreeMap<JsName, Hash128>> = touched
                        .iter()
                        .map(|n| d.local_raw_of(n).map(|h| (n.clone(), h)))
                        .collect();
                    if let Some(touched_input_local_raw_hashes) = touched_input_local_raw_hashes {
                        let mut modified_funcs = BTreeMap::new();
                        for name in &touched {
                            if let Some(Ok(vf)) = active_funcs.get(name) {
                                modified_funcs.insert(name.clone(), Arc::new(vf.clone()));
                            }
                        }
                        cache.insert_prune_drops(
                            env_digest,
                            pre_exact,
                            pre_equiv,
                            CachedPruneDropsResult {
                                modified_funcs,
                                touched_input_local_raw_hashes,
                            },
                        );
                    }
                    touched
                } else {
                    crate::opt::prune_drops::run_with_extra_noops_rcfree_and_dyn_noops(
                        self.table,
                        &mut active_funcs,
                        &work.eff_heap.snapshot.heap,
                        &repr.noop_drop_glues,
                        &repr.committed_rcfree_types,
                        &noop_dyn_drops,
                    )
                }
            });
            if !post_pruned_drops.is_empty() {
                cached_post_o_str_prov = None;
                if let Some(d) = post_o_digests.as_mut() {
                    d.update_touched(&post_pruned_drops, self.table, &active_funcs);
                }
                self.stats.dce_items.extend(post_pruned_drops);
                if passes.ssa_dce() {
                    let invoke_candidates: BTreeSet<JsName> = if post_o_digests.is_some() {
                        active_funcs
                            .iter()
                            .filter_map(|(n, res)| {
                                res.as_ref()
                                    .ok()
                                    .filter(|f| f.has_invoke())
                                    .map(|_| n.clone())
                            })
                            .collect()
                    } else {
                        BTreeSet::new()
                    };
                    let pruned = crate::profile::time("thin_lto.b1_post_prune_invoke", || {
                        crate::opt::prune_invoke::run_checked(
                            self.table,
                            &mut active_funcs,
                            &self.live,
                            self.opts.roots(),
                        )
                    });
                    if pruned.modified > 0 && !invoke_candidates.is_empty() {
                        if let Some(d) = post_o_digests.as_mut() {
                            d.update_touched(&invoke_candidates, self.table, &active_funcs);
                        }
                    }
                    self.stats.witnesses_recorded += u64::from(pruned.witnesses_recorded);
                    self.stats.witnesses_failed += u64::from(pruned.witnesses_failed);
                    witnesses_failed = pruned.witnesses_failed;
                }
            }

            if self.opts.is_optimized() {
                let mut react_digests_updated = false;
                let memo_out = crate::profile::time("thin_lto.b1_react_memo", || {
                    if let (Some(cache), Some(d)) = (post_o_cache, post_o_digests.as_mut()) {
                        // O(1) non-React fast path: when zero live functions carry any React
                        // hook/HostBox/memo-slot/island/no-memo marker (tracked fail-closed in
                        // `StageFnDigests`), `react_memo` is guaranteed to be an exact no-op.
                        if !d.has_any_react_memo_marker(&self.live) {
                            return crate::opt::react_memo::ReactMemoOutcome::default();
                        }
                        let live_d = env_digests.live(&self.live);
                        let witness_flags = [
                            u8::from(crate::opt::witness::enabled()),
                            u8::from(crate::opt::dynamic_witness::enabled()),
                        ];
                        let mut env_h = Hasher128::new();
                        env_h.write(b"mires.b1.react_memo.v5\0");
                        env_h.write(&d.universes_digest_cached(&self.live, live_d).to_bytes());
                        env_h.write(&live_d.to_bytes());
                        env_h.write(&env_digests.repr_keys(&repr.bodies).to_bytes());
                        env_h.write(&env_digests.item_index(&work.item_index).to_bytes());
                        env_h.write(&env_digests.heap(&work.eff_heap.snapshot.heap).to_bytes());
                        post_o_cache::hash_type_set(&mut env_h, &repr.committed_rcfree_types);
                        env_h.write(&witness_flags);
                        env_h.write(
                            &crate::opt::react_memo::compute_live_table_meta_digest(
                                self.table, &self.live,
                            )
                            .to_bytes(),
                        );
                        for (name, res) in active_funcs.iter() {
                            if let Ok(vf) = res {
                                let policy = vf.carrier_policy();
                                if policy != mires_jir_ssa::repr::CarrierPolicy::BASELINE {
                                    post_o_cache::hash_str_lp(&mut env_h, name.as_str());
                                    post_o_cache::hash_carrier_policy(&mut env_h, policy);
                                }
                            }
                        }
                        let env_digest = env_h.finish();

                        if let Some(hit) = cache.probe_react_memo_exact(env_digest, &d.raw_id) {
                            for (name, (vf, ins_opt)) in hit.modified_funcs {
                                active_funcs.insert(name.clone(), Ok(vf));
                                if let (Some(arc), Some(item)) =
                                    (ins_opt, self.table.get_mut(&name))
                                {
                                    item.jir.use_shared_interns(arc);
                                }
                            }
                            for (name, extra) in hit.extra_refs_added {
                                if let Some(item) = self.table.get_mut(&name) {
                                    item.refs.extend(extra);
                                }
                            }
                            if !hit.touched.is_empty() {
                                if hit.post_memo_fn_digests.len() == hit.touched.len() {
                                    d.apply_precomputed_and_update_with_cache(
                                        &hit.post_memo_fn_digests,
                                        &BTreeSet::new(),
                                        self.table,
                                        &active_funcs,
                                        false,
                                        Some(cache),
                                    );
                                } else {
                                    d.update_touched_with_cache(
                                        &hit.touched,
                                        self.table,
                                        &active_funcs,
                                        Some(cache),
                                    );
                                }
                                react_digests_updated = true;
                            }
                            return crate::opt::react_memo::ReactMemoOutcome {
                                touched: hit.touched,
                                report: hit.report,
                                has_island_dispatch: false,
                                report_reg_callers: BTreeSet::new(),
                                extra_refs_added: BTreeMap::new(),
                            };
                        }

                        let prog_eq = d.program_react_equiv_digest(
                            &self.live,
                            self.table,
                            &active_funcs,
                            Some(cache),
                            &BTreeMap::new(),
                        );
                        let equiv_key = post_o_cache::combine_hash(
                            b"mires.b1.react_memo_equiv.v1\0",
                            env_digest,
                            prog_eq,
                        );
                        if let Some(entry) = cache.get_react_memo_equiv(equiv_key) {
                            let touched_ok = entry.touched_input_local_raw_hashes.len()
                                == entry.touched.len()
                                && entry.touched_input_local_raw_hashes.iter().all(|(n, &lh)| {
                                    if d.local_raw_of(n) != Some(lh) {
                                        return false;
                                    }
                                    let Some((_, ins_opt)) = entry.modified_funcs.get(n) else {
                                        return false;
                                    };
                                    let Some(cached_arc) = ins_opt.as_ref() else {
                                        return true;
                                    };
                                    let Some(item) = self.table.get(n) else {
                                        return false;
                                    };
                                    if matches!(item.jir, LinkJir::Decoded { .. })
                                        && entry.touched_input_raw_hashes.get(n).copied()
                                            != d.raw_of(n)
                                    {
                                        return false;
                                    }
                                    match (item.jir.origins(), entry.modified_origins.get(n)) {
                                        (Some(cur_orig), Some(cached_orig)) => {
                                            if !matches!(
                                                item.jir,
                                                LinkJir::Decoded { .. } | LinkJir::EvictedFn { .. }
                                            ) {
                                                return false;
                                            }
                                            let Some(cur_ins) = item.jir.interns() else {
                                                return false;
                                            };
                                            if mires_object::jir::summary::ThinSummary::compute_origin_full_hash(
                                                Some(cached_orig),
                                                cached_arc,
                                            ) != mires_object::jir::summary::ThinSummary::compute_origin_full_hash(
                                                Some(cur_orig),
                                                cur_ins,
                                            ) {
                                                return false;
                                            }
                                        }
                                        (Some(cur_orig), None) => {
                                            let Some(cur_ins) = item.jir.interns() else {
                                                return false;
                                            };
                                            if mires_object::jir::summary::ThinSummary::compute_origin_full_hash(
                                                Some(cur_orig),
                                                cached_arc,
                                            ) != mires_object::jir::summary::ThinSummary::compute_origin_full_hash(
                                                Some(cur_orig),
                                                cur_ins,
                                            ) {
                                                return false;
                                            }
                                        }
                                        (None, None) => {}
                                        (None, Some(_)) => return false,
                                    }
                                    true
                                });
                            let reg_callers_ok = entry
                                .report_reg_caller_local_raw_hashes
                                .iter()
                                .all(|(n, &lh)| d.local_raw_of(n) == Some(lh));
                            if touched_ok && reg_callers_ok {
                                for (name, (vf, ins_opt)) in &entry.modified_funcs {
                                    active_funcs.insert(name.clone(), Ok((**vf).clone()));
                                    if let (Some(arc), Some(item)) =
                                        (ins_opt.as_ref(), self.table.get_mut(name))
                                    {
                                        item.jir.use_shared_interns(Arc::clone(arc));
                                        if let Some(cached_orig) = entry.modified_origins.get(name)
                                        {
                                            let _prev_orig =
                                                item.jir.replace_origins((**cached_orig).clone());
                                        }
                                    }
                                }
                                for (name, extra) in &entry.extra_refs_added {
                                    if let Some(item) = self.table.get_mut(name) {
                                        item.refs.extend(extra.iter().cloned());
                                    }
                                }
                                if !entry.touched.is_empty() {
                                    if entry.post_memo_fn_digests.len() == entry.touched.len() {
                                        d.apply_precomputed_and_update_with_cache(
                                            &entry.post_memo_fn_digests,
                                            &BTreeSet::new(),
                                            self.table,
                                            &active_funcs,
                                            false,
                                            Some(cache),
                                        );
                                    } else {
                                        d.update_touched_with_cache(
                                            &entry.touched,
                                            self.table,
                                            &active_funcs,
                                            Some(cache),
                                        );
                                    }
                                    react_digests_updated = true;
                                }
                                return crate::opt::react_memo::ReactMemoOutcome {
                                    touched: entry.touched.clone(),
                                    report: entry.report.clone(),
                                    has_island_dispatch: false,
                                    report_reg_callers: BTreeSet::new(),
                                    extra_refs_added: BTreeMap::new(),
                                };
                            }
                        }

                        let pre_raw_all = Arc::clone(&d.raw_id);
                        let out = crate::opt::react_memo::run_with_rcfree_cached(
                            self.table,
                            &mut active_funcs,
                            &self.live,
                            &work.item_index,
                            &work.eff_heap.snapshot.heap,
                            &repr.committed_rcfree_types,
                            Some(cache),
                            Some(d),
                        );
                        let touched_input_local_raw_hashes: Option<BTreeMap<JsName, Hash128>> = out
                            .touched
                            .iter()
                            .map(|n| d.local_raw_of(n).map(|h| (n.clone(), h)))
                            .collect();
                        let touched_input_raw_hashes: Option<BTreeMap<JsName, Hash128>> = out
                            .touched
                            .iter()
                            .map(|n| d.raw_of(n).map(|h| (n.clone(), h)))
                            .collect();
                        let report_reg_caller_local_raw_hashes: Option<BTreeMap<JsName, Hash128>> =
                            out.report_reg_callers
                                .iter()
                                .map(|n| d.local_raw_of(n).map(|h| (n.clone(), h)))
                                .collect();
                        if !out.touched.is_empty() {
                            d.update_touched_with_cache(
                                &out.touched,
                                self.table,
                                &active_funcs,
                                Some(cache),
                            );
                            react_digests_updated = true;
                        }
                        let mut post_memo_fn_digests = BTreeMap::new();
                        let mut modified_funcs = BTreeMap::new();
                        let mut modified_funcs_arc = BTreeMap::new();
                        let mut modified_origins = BTreeMap::new();
                        for name in &out.touched {
                            if let Some(dig) = d.snapshot_fn_digest(name) {
                                post_memo_fn_digests.insert(name.clone(), dig);
                            }
                            if let Some(Ok(vf)) = active_funcs.get(name) {
                                let (ins_arc, orig_arc) =
                                    self.table.get(name).map_or((None, None), |it| {
                                        let arc = match &it.jir {
                                            LinkJir::Decoded { linked_interns, .. }
                                            | LinkJir::Encoded { linked_interns, .. }
                                            | LinkJir::EvictedFn { linked_interns, .. }
                                            | LinkJir::SummaryOnly { linked_interns, .. } => {
                                                linked_interns.clone()
                                            }
                                            LinkJir::Synthesized => None,
                                        };
                                        let orig = if arc.is_some() {
                                            it.jir.origins().map(|o| Arc::new(o.clone()))
                                        } else {
                                            None
                                        };
                                        (arc, orig)
                                    });
                                if let Some(orig) = orig_arc {
                                    modified_origins.insert(name.clone(), orig);
                                }
                                modified_funcs.insert(name.clone(), (vf.clone(), ins_arc.clone()));
                                modified_funcs_arc
                                    .insert(name.clone(), (Arc::new(vf.clone()), ins_arc));
                            }
                        }
                        cache.insert_react_memo_exact(
                            env_digest,
                            pre_raw_all,
                            CachedReactMemoResult {
                                modified_funcs,
                                extra_refs_added: out.extra_refs_added.clone(),
                                touched: out.touched.clone(),
                                report: out.report.clone(),
                                post_memo_fn_digests: post_memo_fn_digests.clone(),
                            },
                        );
                        if !out.has_island_dispatch {
                            if let (
                                Some(touched_input_local_raw_hashes),
                                Some(touched_input_raw_hashes),
                                Some(report_reg_caller_local_raw_hashes),
                            ) = (
                                touched_input_local_raw_hashes,
                                touched_input_raw_hashes,
                                report_reg_caller_local_raw_hashes,
                            ) {
                                cache.insert_react_memo_equiv(
                                    equiv_key,
                                    Arc::new(CachedReactMemoEquivResult {
                                        modified_funcs: modified_funcs_arc,
                                        modified_origins,
                                        extra_refs_added: out.extra_refs_added.clone(),
                                        touched: out.touched.clone(),
                                        report: out.report.clone(),
                                        touched_input_local_raw_hashes,
                                        touched_input_raw_hashes,
                                        report_reg_caller_local_raw_hashes,
                                        post_memo_fn_digests,
                                    }),
                                );
                            }
                        }
                        out
                    } else {
                        crate::opt::react_memo::run_with_rcfree(
                            self.table,
                            &mut active_funcs,
                            &self.live,
                            &work.item_index,
                            &work.eff_heap.snapshot.heap,
                            &repr.committed_rcfree_types,
                        )
                    }
                });
                self.stats.react_report = memo_out.report;
                if !memo_out.touched.is_empty() {
                    cached_post_o_str_prov = None;
                    if !react_digests_updated {
                        if let Some(d) = post_o_digests.as_mut() {
                            d.update_touched_with_cache(
                                &memo_out.touched,
                                self.table,
                                &active_funcs,
                                post_o_cache,
                            );
                        }
                    }
                    repr.touched.extend(memo_out.touched);
                }
            }
        }

        (witnesses_failed, cached_post_o_str_prov)
    }

    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "orchestrates fat_region planning, fmt_kernel commit, Layer-1 install_fat_region caching/replay, and incremental Post-O digest updates"
    )]
    fn run_whole_program_fat_region(
        &mut self,
        work: &mut BuiltMissWork,
        collected: &mut PhaseOCollected,
        all_funcs: &mut PreAbiFuncMap,
        owner_part_pos: &BTreeMap<JsName, usize>,
        repr: &mut ReprOutcome,
        post_o_witnesses_failed: &mut u32,
        cached_post_o_str_prov: Option<&crate::analysis::str_provenance::CachedPostOStrProv>,
        post_o_digests: &mut Option<StageFnDigests>,
        env_digests: &mut StageEnvDigests,
    ) -> (InstalledStrRegion, FatStrOptCtx) {
        let post_o_cache = self.ram_caches.map(|c| &c.post_o_b1);

        let fast_direct_bytes = work.eff_heap.snapshot.fast_direct_bytes();
        let region_plan = crate::profile::time("thin_lto.b1_fat_region_plan", || {
            if let Some(cache) = post_o_cache {
                if post_o_digests.is_none() {
                    let handoff = collected.pre_o_non_fn_handoff.take();
                    *post_o_digests = Some(self.compute_post_o_digests_from_owner_map(
                        all_funcs,
                        owner_part_pos,
                        &collected.part_post_o_keys,
                        handoff.as_ref(),
                        cache,
                    ));
                }
            }
            if let (Some(cache), Some(d)) = (post_o_cache, post_o_digests.as_mut()) {
                let fat_region_enabled =
                    crate::env::read_bool_knob(crate::env::EnvKnob::FatStrRegion) != Some(false);
                let str_prov_mode_tag = match crate::analysis::str_provenance::env_mode() {
                    crate::analysis::str_provenance::StrProvenanceMode::Auto => 0u8,
                    crate::analysis::str_provenance::StrProvenanceMode::Fat => 1,
                    crate::analysis::str_provenance::StrProvenanceMode::Off => 2,
                };
                let mut env_h = Hasher128::new();
                env_h.write(b"mires.b1.fat_region.v4\0");
                env_h.write(&self.opts_digest.to_bytes());
                env_h.write(&d.all_universes_digest().to_bytes());
                env_h.write(&env_digests.repr_bodies(&repr.bodies).to_bytes());
                env_h.write(&env_digests.vtable_index(&work.vtable_index).to_bytes());
                env_h.write(&env_digests.roots(self.opts.roots()).to_bytes());
                env_h.write(&[
                    u8::from(work.eff_heap.snapshot.heap.native_string_enabled()),
                    u8::from(fast_direct_bytes),
                    u8::from(fat_region_enabled),
                    str_prov_mode_tag,
                ]);
                let env_digest = env_h.finish();

                if let Some(hit) = cache.probe_fat_region(env_digest, &d.exact, |n| {
                    d.equiv_for_fn(n, self.table, all_funcs)
                }) {
                    return hit;
                }
                let computed = if let Some(cached) = cached_post_o_str_prov {
                    crate::analysis::str_provenance::compute_fat_region_with_cached_analysis(
                        crate::analysis::str_provenance::CachedFatRegionInput {
                            table: self.table,
                            funcs: all_funcs,
                            native_bodies: &repr.bodies,
                            vtables_index: &work.vtable_index,
                            extra_roots: self.opts.roots(),
                            native_string_enabled: work
                                .eff_heap
                                .snapshot
                                .heap
                                .native_string_enabled(),
                            fast_str_hooks_enabled: fast_direct_bytes,
                            cached,
                        },
                    )
                } else {
                    crate::analysis::str_provenance::compute_fat_region(
                        self.table,
                        all_funcs,
                        &repr.bodies,
                        &work.vtable_index,
                        self.opts.roots(),
                        work.eff_heap.snapshot.heap.native_string_enabled(),
                        fast_direct_bytes,
                    )
                };
                let equiv = d.get_or_compute_all_equiv_cached(self.table, all_funcs, Some(cache));
                cache.insert_fat_region(env_digest, Arc::clone(&d.exact), equiv, computed.clone());
                computed
            } else if let Some(cached) = cached_post_o_str_prov {
                crate::analysis::str_provenance::compute_fat_region_with_cached_analysis(
                    crate::analysis::str_provenance::CachedFatRegionInput {
                        table: self.table,
                        funcs: all_funcs,
                        native_bodies: &repr.bodies,
                        vtables_index: &work.vtable_index,
                        extra_roots: self.opts.roots(),
                        native_string_enabled: work.eff_heap.snapshot.heap.native_string_enabled(),
                        fast_str_hooks_enabled: fast_direct_bytes,
                        cached,
                    },
                )
            } else {
                crate::analysis::str_provenance::compute_fat_region(
                    self.table,
                    all_funcs,
                    &repr.bodies,
                    &work.vtable_index,
                    self.opts.roots(),
                    work.eff_heap.snapshot.heap.native_string_enabled(),
                    fast_direct_bytes,
                )
            }
        });

        let mut fat_mutated_fns: BTreeSet<JsName> = BTreeSet::new();
        if let crate::analysis::str_provenance::FatStrRegion::Active(active) = &region_plan {
            if work.eff_heap.snapshot.heap.native_string_enabled() {
                let mut skip_bodies: BTreeSet<JsName> = repr.bodies.keys().cloned().collect();
                skip_bodies.extend(active.fat_only.iter().cloned());
                skip_bodies.extend(active.shared_clones.iter().cloned());
                let fmt_touched = crate::profile::time("thin_lto.b1_fmt_kernel", || {
                    crate::lower::semantic_ops::fmt_kernel::commit_universal_native_string_sites(
                        self.table,
                        all_funcs,
                        &self.live,
                        &skip_bodies,
                        &work.item_index,
                    )
                });
                if !fmt_touched.is_empty() {
                    fat_mutated_fns.extend(fmt_touched.iter().cloned());
                    if PassConfig::from_opts(self.opts).ssa_dce() {
                        let mut active_funcs =
                            WithoutReprBodiesMapGuard::new(all_funcs, &repr.bodies);
                        let invoke_candidates: BTreeSet<JsName> = if post_o_digests.is_some() {
                            active_funcs
                                .iter()
                                .filter_map(|(n, res)| {
                                    res.as_ref()
                                        .ok()
                                        .filter(|f| f.has_invoke())
                                        .map(|_| n.clone())
                                })
                                .collect()
                        } else {
                            BTreeSet::new()
                        };
                        let pruned = crate::opt::prune_invoke::run_checked(
                            self.table,
                            &mut active_funcs,
                            &self.live,
                            self.opts.roots(),
                        );
                        if pruned.modified > 0 {
                            fat_mutated_fns.extend(invoke_candidates);
                        }
                        self.stats.witnesses_recorded += u64::from(pruned.witnesses_recorded);
                        self.stats.witnesses_failed += u64::from(pruned.witnesses_failed);
                        *post_o_witnesses_failed =
                            post_o_witnesses_failed.saturating_add(pruned.witnesses_failed);
                    }
                    work.eff_heap.refresh_from_funcs(
                        self.table,
                        all_funcs,
                        &repr.bodies,
                        self.plan,
                        self.opts,
                    );
                    env_digests.invalidate_heap();
                    repr.touched.extend(fmt_touched);
                }
            }
        }

        if !fat_mutated_fns.is_empty() {
            if let Some(d) = post_o_digests.as_mut() {
                d.update_touched(&fat_mutated_fns, self.table, all_funcs);
            }
        }

        let install_fast_direct_bytes = work.eff_heap.snapshot.fast_direct_bytes();
        let pre_native_string_enabled = work.eff_heap.snapshot.heap.native_string_enabled();
        let pre_string_cap_obs = work.eff_heap.snapshot.heap.string_capacity_observed();
        let mut install_cache_miss_state: Option<InstallFatMissCapture> = None;
        let mut install_cache_hit_state: Option<(Arc<CachedInstallFatRegion>, BTreeSet<JsName>)> =
            None;

        let (str_region, fat_str_opt) =
            crate::profile::time("thin_lto.b1_install_fat_region", || {
                if let (Some(cache), Some(d)) = (post_o_cache, post_o_digests.as_mut()) {
                    let mut env_h = Hasher128::new();
                    env_h.write(b"mires.b1.install_fat_region.v2\0");
                    env_h.write(&self.opts_digest.to_bytes());
                    env_h.write(&[
                        u8::from(self.plan.fat_str()),
                        u8::from(install_fast_direct_bytes),
                        u8::from(pre_native_string_enabled),
                        u8::from(pre_string_cap_obs),
                    ]);
                    post_o_cache::hash_fat_str_region(&mut env_h, &region_plan);
                    env_h.write(&d.all_universes_digest().to_bytes());
                    env_h.write(&env_digests.defined(&self.defined).to_bytes());
                    env_h.write(&env_digests.live(&self.live).to_bytes());
                    env_h.write(&(work.miss_offered.len() as u64).to_le_bytes());
                    for n in &work.miss_offered {
                        post_o_cache::hash_str_lp(&mut env_h, n.as_str());
                    }
                    env_h.write(&env_digests.item_index(&work.item_index).to_bytes());
                    env_h.write(&env_digests.vtable_index(&work.vtable_index).to_bytes());
                    env_h.write(&env_digests.repr_bodies(&repr.bodies).to_bytes());
                    let install_env_digest = env_h.finish();

                    if let Some(hit) = cache.probe_install_fat_region(
                        install_env_digest,
                        &d.exact,
                        |n| d.local_raw_of(n),
                        |n| d.equiv_for_fn(n, self.table, all_funcs),
                    ) {
                        for (name, item) in &hit.added_table_items {
                            self.table.insert(name.clone(), item.clone());
                        }
                        for (name, item) in &hit.updated_vtable_items {
                            self.table.insert(name.clone(), item.clone());
                        }
                        let mut funcs_to_clone: Vec<(JsName, Arc<VerifiedFunc<PreAbi>>)> =
                            Vec::with_capacity(
                                hit.added_funcs.len() + hit.modified_existing_funcs.len(),
                            );
                        for (name, vf) in &hit.added_funcs {
                            funcs_to_clone.push((name.clone(), Arc::clone(vf)));
                        }
                        for (name, body) in &hit.added_repr_bodies {
                            repr.bodies.insert(name.clone(), body.clone());
                        }
                        if !hit.added_repr_bodies.is_empty() {
                            env_digests.invalidate_repr();
                        }
                        for (id, entry) in &hit.added_item_index {
                            work.item_index.insert(*id, entry.clone());
                        }
                        if !hit.added_item_index.is_empty() {
                            env_digests.invalidate_item_index();
                        }
                        if hit.disabled_native_string {
                            work.eff_heap.snapshot.heap.disable_native_string();
                            env_digests.invalidate_heap();
                        }
                        let mut replay_edited: BTreeSet<JsName> = BTreeSet::new();
                        for (name, &prev_lr) in &hit.pre_install_fn_local_raw {
                            if d.local_raw_of(name) == Some(prev_lr) {
                                if let Some((_, vf)) = hit.modified_existing_funcs.get(name) {
                                    funcs_to_clone.push((name.clone(), Arc::clone(vf)));
                                }
                            } else if let (Some(Ok(vf)), Some(interns)) = (
                                all_funcs.get_mut(name),
                                self.table.get(name).and_then(|it| it.jir.interns()),
                            ) {
                                replay_fat_region_on_edited_fn(
                                    vf,
                                    interns,
                                    &hit,
                                    repr.bodies.contains_key(name),
                                );
                                replay_edited.insert(name.clone());
                            }
                        }
                        if funcs_to_clone.len() > 32 && crate::par::num_threads() > 1 {
                            let cloned = crate::par::map_owned(funcs_to_clone, |(n, arc)| {
                                (n, (*arc).clone())
                            });
                            for (name, vf) in cloned {
                                all_funcs.insert(name, Ok(vf));
                            }
                        } else {
                            for (name, arc) in funcs_to_clone {
                                all_funcs.insert(name, Ok((*arc).clone()));
                            }
                        }
                        let str_reg = hit.str_region.to_installed();
                        if str_reg.has_added_items() {
                            for added in str_reg.added_items() {
                                work.miss_offered.push(added.clone());
                                self.defined.insert(added.clone());
                                self.live.insert(added.clone());
                            }
                            work.miss_offered.sort();
                            work.miss_offered.dedup();
                            env_digests.invalidate_defined();
                            env_digests.invalidate_live();
                        }
                        let opt_ctx = hit.fat_str_opt.clone();
                        install_cache_hit_state = Some((hit, replay_edited));
                        return (str_reg, opt_ctx);
                    }

                    // Miss: capture pre-install state so we can build `CachedInstallFatRegion`.
                    let candidate_names: Vec<JsName> = match &region_plan {
                        crate::analysis::str_provenance::FatStrRegion::Active(active) => {
                            active.fat_only.iter().cloned().collect()
                        }
                        crate::analysis::str_provenance::FatStrRegion::Disabled => all_funcs
                            .keys()
                            .filter(|n| !repr.bodies.contains_key(*n))
                            .cloned()
                            .collect(),
                    };
                    let mut pre_ir_raw: BTreeMap<JsName, Hash128> = BTreeMap::new();
                    let mut pre_install_fn_local_raw: BTreeMap<JsName, Hash128> = BTreeMap::new();
                    for name in &candidate_names {
                        if let (Some(Ok(vf)), Some(ins)) = (
                            all_funcs.get(name),
                            self.table.get(name).and_then(|it| it.jir.interns()),
                        ) {
                            pre_ir_raw.insert(
                                name.clone(),
                                post_o_cache::hash_func_ir_only_raw(vf.as_func(), ins),
                            );
                        }
                        if let Some(lr) = d.local_raw_of(name) {
                            pre_install_fn_local_raw.insert(name.clone(), lr);
                        }
                    }
                    let orig_repr_keys: BTreeSet<JsName> = repr.bodies.keys().cloned().collect();
                    let orig_item_ids: BTreeSet<ItemId> = work.item_index.keys().copied().collect();
                    let pre_exact = Arc::clone(&d.exact);
                    let pre_equiv =
                        d.get_or_compute_all_equiv_cached(self.table, all_funcs, Some(cache));
                    let pre_local_raw_all = Arc::clone(&d.local_raw_id);
                    install_cache_miss_state = Some(InstallFatMissCapture {
                        install_env_digest,
                        pre_exact,
                        pre_equiv,
                        pre_local_raw_all,
                        pre_ir_raw,
                        pre_install_fn_local_raw,
                        orig_repr_keys,
                        orig_item_ids,
                        pre_native_string_enabled,
                    });
                }

                let mut fat_env = FatRegionEnv {
                    defined: &mut self.defined,
                    live: &mut self.live,
                    names: &mut work.miss_offered,
                    items: &mut work.item_index,
                    vtables: &work.vtable_index,
                    byte_views: work.eff_heap.snapshot.byte_views,
                    heap: &mut work.eff_heap.snapshot.heap,
                    fat_str: self.plan.fat_str(),
                    opts: self.opts,
                };
                let installed =
                    crate::link::compile::fat_region::install_fat_region_and_bodies_no_undo(
                        self.table,
                        &mut fat_env,
                        all_funcs,
                        &mut repr.bodies,
                        &region_plan,
                    );
                env_digests.invalidate_defined();
                env_digests.invalidate_live();
                env_digests.invalidate_item_index();
                env_digests.invalidate_repr();
                env_digests.invalidate_heap();
                installed
            });

        if str_region.has_added_items() {
            self.spliced.added_items = true;
            self.extra_miss_offered
                .extend(str_region.added_items().cloned());
            self.extra_miss_offered.sort();
            self.extra_miss_offered.dedup();
        }
        if !repr.bodies.is_empty() {
            redecode_evicted_repr_bodies(self.table, &repr.bodies);
        }

        // Incrementally update `post_o_digests` (NEVER wipe to `None`!) and populate the
        // `install_fat_region` cache on miss.
        if let Some((hit, replay_edited)) = install_cache_hit_state {
            if let Some(d) = post_o_digests.as_mut() {
                let mut precomputed = hit.added_fn_digests.clone();
                for (name, &dig) in &hit.modified_fn_digests {
                    if !replay_edited.contains(name) {
                        precomputed.insert(name.clone(), dig);
                    }
                }
                let recompute_non_fn = str_region.has_added_items()
                    || !hit.updated_vtable_items.is_empty()
                    || !hit.added_repr_bodies.is_empty();
                d.apply_precomputed_and_update_with_cache(
                    &precomputed,
                    &replay_edited,
                    self.table,
                    all_funcs,
                    recompute_non_fn,
                    post_o_cache,
                );
            }
        } else if let Some(capture) = install_cache_miss_state {
            let mut modified_existing: BTreeSet<JsName> = BTreeSet::new();
            for (name, &pre_h) in &capture.pre_ir_raw {
                if let (Some(Ok(vf)), Some(ins)) = (
                    all_funcs.get(name),
                    self.table.get(name).and_then(|it| it.jir.interns()),
                ) {
                    if post_o_cache::hash_func_ir_only_raw(vf.as_func(), ins) != pre_h {
                        modified_existing.insert(name.clone());
                    }
                }
            }
            let mut fat_dirty: BTreeSet<JsName> = str_region.added_items().cloned().collect();
            fat_dirty.extend(modified_existing.iter().cloned());
            let updated_vtables: BTreeSet<JsName> = match &region_plan {
                crate::analysis::str_provenance::FatStrRegion::Active(a) => {
                    a.fat_only_vtables.clone()
                }
                crate::analysis::str_provenance::FatStrRegion::Disabled => BTreeSet::new(),
            };
            let recompute_non_fn = str_region.has_added_items()
                || !updated_vtables.is_empty()
                || repr.bodies.len() != capture.orig_repr_keys.len();
            if let Some(d) = post_o_digests.as_mut() {
                d.add_or_update_items_with_cache(
                    &fat_dirty,
                    self.table,
                    all_funcs,
                    recompute_non_fn,
                    post_o_cache,
                );
                if let Some(cache) = post_o_cache {
                    if let Some(cached_entry) = build_cached_install_fat_region(
                        &capture,
                        &region_plan,
                        &str_region,
                        &fat_str_opt,
                        self.table,
                        all_funcs,
                        &repr.bodies,
                        &work.item_index,
                        work.eff_heap.snapshot.heap.native_string_enabled(),
                        self.plan.fat_str()
                            && PassConfig::from_opts(self.opts).is_optimized()
                            && PassConfig::from_opts(self.opts).bstr_opt(),
                        &modified_existing,
                        d,
                    ) {
                        cache.insert_install_fat_region(
                            capture.install_env_digest,
                            capture.pre_exact,
                            capture.pre_equiv,
                            Arc::new(cached_entry),
                        );
                    }
                }
            }
        } else if let Some(d) = post_o_digests.as_mut() {
            let mut fat_dirty: BTreeSet<JsName> = str_region.added_items().cloned().collect();
            match &region_plan {
                crate::analysis::str_provenance::FatStrRegion::Active(a) => {
                    fat_dirty.extend(a.fat_only.iter().cloned());
                }
                crate::analysis::str_provenance::FatStrRegion::Disabled => {
                    fat_dirty.extend(all_funcs.keys().cloned());
                }
            }
            d.add_or_update_items(&fat_dirty, self.table, all_funcs, true);
        }

        (str_region, fat_str_opt)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "shared Stage-2 whole-program post-O B1 state without redundant map rebuilds"
    )]
    fn run_whole_program_host_str_region(
        &mut self,
        work: &mut BuiltMissWork,
        collected: &mut PhaseOCollected,
        all_funcs: &PreAbiFuncMap,
        owner_part_pos: &BTreeMap<JsName, usize>,
        repr: &mut ReprOutcome,
        post_o_digests: &mut Option<StageFnDigests>,
        env_digests: &mut StageEnvDigests,
    ) -> InstalledStrRegion {
        let post_o_cache = self.ram_caches.map(|c| &c.post_o_b1);
        let host_plan = crate::profile::time("thin_lto.b1_host_str_region_plan", || {
            if let Some(cache) = post_o_cache {
                if post_o_digests.is_none() {
                    let pre_o_handoff = collected.pre_o_non_fn_handoff.take();
                    *post_o_digests = Some(self.compute_post_o_digests_from_owner_map(
                        all_funcs,
                        owner_part_pos,
                        &collected.part_post_o_keys,
                        pre_o_handoff.as_ref(),
                        cache,
                    ));
                }
            }
            let input = crate::analysis::host_str_region::HostStrRegionInput {
                table: self.table,
                funcs: all_funcs,
                repr_bodies: &repr.bodies,
                item_index: &work.item_index,
                drop_glue: &work.drop_glue_index,
                native_string_enabled: work.eff_heap.snapshot.heap.native_string_enabled(),
                native_vec_enabled: work.eff_heap.snapshot.heap.native_vec_enabled()
                    && !work.eff_heap.snapshot.heap.has_disqualified_vecs(),
                string_capacity_observed: work.eff_heap.snapshot.heap.string_capacity_observed(),
            };
            if let (Some(cache), Some(d)) = (post_o_cache, post_o_digests.as_mut()) {
                let mut env_h = Hasher128::new();
                env_h.write(b"mires.b1.host_str_region.v5\0");
                env_h.write(&self.opts_digest.to_bytes());
                env_h.write(&d.all_universes_digest().to_bytes());
                env_h.write(&env_digests.repr_bodies(&repr.bodies).to_bytes());
                env_h.write(&env_digests.item_index(&work.item_index).to_bytes());
                env_h.write(
                    &env_digests
                        .drop_glue_index(&work.drop_glue_index)
                        .to_bytes(),
                );
                env_h.write(&[
                    u8::from(input.native_string_enabled),
                    u8::from(input.native_vec_enabled),
                    u8::from(input.string_capacity_observed),
                    u8::from(crate::analysis::host_str_region::env_enabled()),
                ]);
                let env_digest = env_h.finish();

                if let Some(hit) = cache.probe_host_str_region(env_digest, &d.exact, |n| {
                    d.equiv_for_fn(n, self.table, all_funcs)
                }) {
                    return hit;
                }
                let computed = crate::analysis::host_str_region::compute_host_str_region_cached(
                    input,
                    Some(cache),
                    Some(d),
                );
                let equiv = d.get_or_compute_all_equiv_cached(self.table, all_funcs, Some(cache));
                cache.insert_host_str_region(
                    env_digest,
                    Arc::clone(&d.exact),
                    equiv,
                    computed.clone(),
                );
                computed
            } else {
                crate::analysis::host_str_region::compute_host_str_region(input)
            }
        });
        let mut fat_env = FatRegionEnv {
            defined: &mut self.defined,
            live: &mut self.live,
            names: &mut work.miss_offered,
            items: &mut work.item_index,
            vtables: &work.vtable_index,
            byte_views: work.eff_heap.snapshot.byte_views,
            heap: &mut work.eff_heap.snapshot.heap,
            fat_str: self.plan.fat_str(),
            opts: self.opts,
        };
        let installed = crate::profile::time("thin_lto.b1_install_host_str_region", || {
            crate::link::compile::fat_region::install_host_region_and_bodies(
                self.table,
                &mut fat_env,
                &mut repr.bodies,
                &host_plan,
            )
        });
        if installed.has_added_items() {
            env_digests.invalidate_defined();
            env_digests.invalidate_live();
            env_digests.invalidate_item_index();
            env_digests.invalidate_repr();
            env_digests.invalidate_heap();
            self.spliced.added_items = true;
            let added_set: BTreeSet<JsName> = installed.added_items().cloned().collect();
            self.extra_miss_offered.extend(added_set.iter().cloned());
            self.extra_miss_offered.sort();
            self.extra_miss_offered.dedup();
            if let Some(d) = post_o_digests.as_mut() {
                d.add_or_update_items(&added_set, self.table, all_funcs, true);
            }
        } else {
            env_digests.invalidate_repr();
            env_digests.invalidate_heap();
        }
        if !repr.bodies.is_empty() {
            redecode_evicted_repr_bodies(self.table, &repr.bodies);
        }
        installed
    }

    fn compute_post_o_digests_from_owner_map<F: Borrow<Func> + Sync>(
        &self,
        funcs: &BTreeMap<JsName, Result<F, Decline>>,
        owner_part_pos: &BTreeMap<JsName, usize>,
        part_post_o_keys: &[Option<Hash128>],
        pre_o_non_fn: Option<&PreONonFnHandoff>,
        cache: &PostOB1MemCache,
    ) -> StageFnDigests {
        crate::profile::time("thin_lto.stage_fn_digests", || {
            let mut by_part: Vec<Vec<JsName>> = vec![Vec::new(); part_post_o_keys.len()];
            for (name, &pos) in owner_part_pos {
                if let Some(slot) = by_part.get_mut(pos) {
                    slot.push(name.clone());
                }
            }
            let part_groups: Vec<(Option<Hash128>, Vec<JsName>)> =
                part_post_o_keys.iter().copied().zip(by_part).collect();
            let mut enum_hash_cache = ObjectEnumReprHashCache::new(&self.plan.enum_repr);
            StageFnDigests::compute_post_o_cached(
                self.table,
                funcs,
                cache,
                &part_groups,
                pre_o_non_fn,
                |name, item| {
                    (!funcs.get(name).is_some_and(Result::is_ok)
                        && !matches!(item.jir, LinkJir::EvictedFn { .. }))
                    .then(|| {
                        compute_trusted_obj_universe_key(
                            name,
                            item,
                            &self.plan.specialized_items,
                            item.kind != ItemKind::Fn,
                            &mut enum_hash_cache,
                        )
                    })
                    .flatten()
                },
            )
        })
    }
}

fn compute_pre_o_fn_digest_key_with_enum_hash(
    name: &JsName,
    item: &LinkItem,
    vf: &VerifiedFunc<PreAbi>,
    opts: &Opts,
    enum_repr_hash: Hash128,
) -> Option<Hash128> {
    if item.kind != ItemKind::Fn {
        return None;
    }
    let summary = item.jir.summary()?;
    if !summary.has_body() || summary.decline().is_some() {
        return None;
    }
    let semantic_hash = summary.semantic_hash()?;
    let thin = summary.thin().filter(|t| t.has_canonical_hashes())?;
    let load_origins = partition::needs_origins(opts);
    let fold_runtime_checks = PassConfig::from_opts(opts).fold_runtime_checks();

    let mut kh = Hasher128::new();
    kh.write(b"mires.post_o_cache.pre_o_fn_digest.v2\0");
    kh.write(&exe_fingerprint().to_bytes());
    post_o_cache::hash_item_metadata_pub(&mut kh, name, item);
    post_o_cache::hash_semantic_key(&mut kh, &summary.key);
    kh.write(&semantic_hash.to_bytes());
    kh.write(&thin.types_hash.to_bytes());
    kh.write(&enum_repr_hash.to_bytes());
    post_o_cache::hash_carrier_policy(&mut kh, vf.carrier_policy());
    kh.write(&[u8::from(fold_runtime_checks)]);
    if load_origins {
        kh.write(&[
            1,
            u8::from(opts.source_map()),
            u8::from(opts.minify().is_enabled()),
        ]);
        kh.write(&thin.origin_full_hash.to_bytes());
    } else if thin
        .flags
        .contains(crate::jir::summary::ThinFlags::MAY_READ_ORIGIN_SPANS)
    {
        kh.write(&[2]);
        kh.write(&thin.origin_full_hash.to_bytes());
    } else {
        kh.write(&[0]);
    }
    Some(kh.finish())
}

fn compute_trusted_obj_universe_key(
    name: &JsName,
    item: &LinkItem,
    specialized_items: &BTreeSet<JsName>,
    allow_specialized_arc: bool,
    enum_hash_cache: &mut ObjectEnumReprHashCache<'_>,
) -> Option<Hash128> {
    let obj = partition::backing_object(&item.jir)?;
    let interns_ck = object_section_checksum(obj, SectionId::Interns)?;
    let mut h = Hasher128::new();
    h.write(b"mires.post_o_cache.universe_by_obj.v2\0");
    h.write(&exe_fingerprint().to_bytes());
    h.write(&interns_ck.to_bytes());
    if post_o_cache::extract_linked_interns_arc(item).is_none() {
        // Raw unspecialized `obj.interns()` — disjoint from `enum_repr`-specialized `Arc<Interns>`.
        h.write(&[0]);
        Some(h.finish())
    } else if allow_specialized_arc && specialized_items.contains(name) {
        let enum_h = enum_hash_cache.hash_for_object(obj)?;
        h.write(&[1]);
        h.write(&enum_h.to_bytes());
        Some(h.finish())
    } else {
        // Fail closed when `linked_interns` may be a Phase-O merged or custom `Arc<Interns>`.
        None
    }
}

fn hash_tracked_type_ids_for_digest(
    hasher: &mut Hasher128,
    set: &TrackedSet<mires_object::jir::types::TypeId>,
) {
    match set {
        TrackedSet::All => hasher.write(&[1]),
        TrackedSet::Exact(tys) => {
            hasher.write(&[0]);
            hasher.write(&(tys.len() as u64).to_le_bytes());
            for &ty in tys {
                hasher.write(&ty.0.to_le_bytes());
            }
        }
    }
}

struct PartPostOKeyInput<'a> {
    table: &'a BTreeMap<JsName, LinkItem>,
    built_funcs: &'a PreAbiFuncMap,
    pre_o_mutated: &'a BTreeSet<JsName>,
    plan: &'a ThinLtoPlan,
    opts: &'a Opts,
    opts_digest: Hash128,
    heap: &'a crate::analysis::heap::HeapPlan,
    has_custom_allocator: bool,
    skip_repr_bodies: &'a BTreeSet<JsName>,
    run_partition_fmt_kernel: bool,
    fmt_write_cha_digest: Hash128,
}

fn compute_part_post_o_digest_key(
    work: &PartitionWork,
    res_funcs: &PreAbiFuncMap,
    res_origins_keys: &BTreeSet<JsName>,
    input: &PartPostOKeyInput<'_>,
    enum_cache: &ObjectEnumReprHashCache<'_>,
) -> Option<Hash128> {
    let slice = &work.slice;
    let plan = input.plan;
    let passes = PassConfig::from_opts(input.opts);
    let load_origins = partition::needs_origins(input.opts);

    let any_type_id = work
        .offered_items
        .iter()
        .chain(slice.inline_imports.iter())
        .any(|name| {
            if input.skip_repr_bodies.contains(name) {
                return false;
            }
            let thin_has_tid = input
                .table
                .get(name)
                .and_then(|it| it.jir.summary())
                .and_then(|s| s.thin())
                .is_some_and(|t| {
                    t.flags
                        .contains(crate::jir::summary::ThinFlags::HAS_TYPE_ID)
                });
            thin_has_tid
                || input
                    .built_funcs
                    .get(name)
                    .and_then(|r| r.as_ref().ok())
                    .zip(input.table.get(name).and_then(|it| it.jir.interns()))
                    .is_some_and(|(func, interns)| partition::func_uses_type_id(func, interns))
        });

    let mut h = Hasher128::new();
    h.write(b"mires.post_o_cache.part_post_o_digests.v2\0");
    h.write(&exe_fingerprint().to_bytes());
    h.write(&slice.narrow_key.raw().to_bytes());
    h.write(&input.opts_digest.to_bytes());
    post_o_cache::hash_str_lp(&mut h, &slice.partition.crate_name);
    h.write(&slice.partition.bucket.to_le_bytes());

    let inline_fat_str = if plan.str_prov.is_fat_decoupled() && input.opts.is_optimized() {
        false
    } else {
        plan.fat_str()
    };
    h.write(&[
        u8::from(inline_fat_str),
        u8::from(plan.track_panic_unwind()),
        u8::from(input.has_custom_allocator),
        u8::from(input.run_partition_fmt_kernel),
        u8::from(crate::opt::witness::enabled()),
        u8::from(load_origins),
        u8::from(any_type_id),
    ]);

    if passes.ssa_dce() {
        let prune_heap = if plan.heap_iso_override.is_some()
            && (input.heap.native_vec_enabled() || input.heap.has_typed_heap())
        {
            Cow::Owned(input.heap.without_typed_heap_or_native_vec())
        } else {
            Cow::Borrowed(input.heap)
        };
        h.write(&[
            1,
            u8::from(prune_heap.is_unregistered_typed_heap()),
            u8::from(prune_heap.raw_alloc_reachable()),
            u8::from(prune_heap.native_string_enabled()),
            u8::from(prune_heap.native_vec_enabled()),
            u8::from(prune_heap.has_vec_from_raw_disqualified()),
            u8::from(prune_heap.has_disqualified_vecs()),
        ]);
        if prune_heap.native_vec_enabled() {
            match prune_heap.ext() {
                Some(ext) => {
                    h.write(&[1]);
                    hash_tracked_type_ids_for_digest(&mut h, &ext.vec_internally_accessed);
                    hash_tracked_type_ids_for_digest(&mut h, &ext.vec_from_raw_disqualified);
                }
                None => h.write(&[0]),
            }
        }
    } else {
        h.write(&[0]);
    }

    if input.run_partition_fmt_kernel {
        h.write(&input.fmt_write_cha_digest.to_bytes());
    }
    match &plan.enum_repr.sentinel_none {
        Some(s) => {
            h.write(&[1]);
            post_o_cache::hash_str_lp(&mut h, s.as_str());
        }
        None => h.write(&[0]),
    }
    match &plan.enum_repr.err_box_ctor {
        Some(s) => {
            h.write(&[1]);
            post_o_cache::hash_str_lp(&mut h, s.as_str());
        }
        None => h.write(&[0]),
    }

    let mut skip_in_p: Vec<&JsName> = work
        .offered_items
        .iter()
        .chain(slice.inline_imports.iter())
        .filter(|name| input.skip_repr_bodies.contains(*name))
        .collect();
    skip_in_p.sort_unstable();
    skip_in_p.dedup();
    h.write(&(skip_in_p.len() as u64).to_le_bytes());
    for name in skip_in_p {
        post_o_cache::hash_str_lp(&mut h, name.as_str());
    }

    if passes.devirt() || passes.ssa_dce() {
        h.write(&(slice.relevant_cha.len() as u64).to_le_bytes());
        for (trait_def, target) in &slice.relevant_cha {
            h.write(&trait_def.crate_id.to_le_bytes());
            h.write(&trait_def.local_hash.to_le_bytes());
            match target.vtables() {
                Some((vts, complete)) => {
                    h.write(&[1, u8::from(complete)]);
                    h.write(&(vts.len() as u64).to_le_bytes());
                    for vt_name in vts {
                        post_o_cache::hash_str_lp(&mut h, vt_name.as_str());
                        if let Some(vt_item) = input.table.get(vt_name) {
                            hash_opt_hash(
                                &mut h,
                                vt_item.jir.summary().and_then(
                                    mires_object::jir::summary::ItemSummary::semantic_hash,
                                ),
                            );
                            if passes.devirt() {
                                if let (Some(vt_body), Some(vt_interns)) = (
                                    vt_item.jir.body().and_then(Body::as_vtable),
                                    vt_item.jir.interns(),
                                ) {
                                    let mut target_names: Vec<JsName> = Vec::new();
                                    for m in &vt_body.methods {
                                        if let mires_object::jir::semantic::VtableMethod::Method(
                                            t,
                                        ) = m
                                        {
                                            if let Some(sym) = vt_interns.str(t.link_name) {
                                                target_names.push(JsName::new(sym.to_owned()));
                                            }
                                        }
                                    }
                                    if let Some(dr) = vt_body.drop_in_place {
                                        if let Some(sym) = vt_interns.str(dr.link_name) {
                                            target_names.push(JsName::new(sym.to_owned()));
                                        }
                                    }
                                    h.write(&(target_names.len() as u64).to_le_bytes());
                                    for tname in target_names {
                                        post_o_cache::hash_str_lp(&mut h, tname.as_str());
                                        match input.built_funcs.get(&tname) {
                                            Some(Ok(vf)) => {
                                                h.write(&[1]);
                                                post_o_cache::hash_signature_pub(&mut h, &vf.sig);
                                                h.write(&vf.item.definition.crate_id.to_le_bytes());
                                                h.write(
                                                    &vf.item.definition.local_hash.to_le_bytes(),
                                                );
                                                h.write(&vf.item.instantiation.to_le_bytes());
                                            }
                                            Some(Err(d)) => {
                                                h.write(&[2]);
                                                post_o_cache::hash_str_lp(&mut h, d.code());
                                            }
                                            None => h.write(&[0]),
                                        }
                                    }
                                } else {
                                    h.write(&[0]);
                                }
                            }
                        } else {
                            h.write(&[0]);
                        }
                    }
                }
                None => h.write(&[0]),
            }
        }
    }

    // Hash pre-O Ok/Err presence, pre-O mutations, and backing object metadata across `P` and
    // `imp`. Offered items hash full `SectionId::Interns` checksum + `enum_repr` slice; inline
    // imports hash only `enum_repr` slice (their canonical summary/types/origins are already
    // covered by `slice.narrow_key`, and any Phase-O re-inline creates a fresh `Arc<Interns>`
    // caught fail-closed by `Arc::ptr_eq` in `compute_post_o_cached`).
    for (is_offered, name) in work
        .offered_items
        .iter()
        .map(|n| (true, n))
        .chain(slice.inline_imports.iter().map(|n| (false, n)))
    {
        if let Some(item) = input.table.get(name) {
            if matches!(item.jir, LinkJir::Synthesized) {
                h.write(&[2]);
                post_o_cache::hash_item_metadata_pub(&mut h, name, item);
            } else {
                let obj = partition::backing_object(&item.jir)?;
                let eh = enum_cache.get_cached(obj)?;
                if is_offered {
                    let ck = object_section_checksum(obj, SectionId::Interns)?;
                    h.write(&[1]);
                    h.write(&ck.to_bytes());
                } else {
                    h.write(&[3]);
                }
                h.write(&eh.to_bytes());
            }
        } else {
            h.write(&[0]);
        }
        match input.built_funcs.get(name) {
            Some(Ok(vf)) => {
                if input.pre_o_mutated.contains(name) {
                    let ins = input.table.get(name)?.jir.interns()?;
                    h.write(&[2]);
                    post_o_cache::hash_str_lp(&mut h, name.as_str());
                    h.write(&post_o_cache::hash_func_ir_only_raw(vf.as_func(), ins).to_bytes());
                } else {
                    h.write(&[1]);
                }
            }
            Some(Err(d)) => {
                h.write(&[3]);
                post_o_cache::hash_str_lp(&mut h, d.code());
            }
            None => h.write(&[0]),
        }
    }

    // Hash item metadata & result Ok/Err set for every function returned in `res_funcs`.
    h.write(&(res_funcs.len() as u64).to_le_bytes());
    for (name, res) in res_funcs {
        post_o_cache::hash_str_lp(&mut h, name.as_str());
        match res {
            Ok(_) => h.write(&[1]),
            Err(d) => {
                h.write(&[0]);
                post_o_cache::hash_str_lp(&mut h, d.code());
                continue;
            }
        }
        let item = input.table.get(name)?;
        post_o_cache::hash_item_metadata_pub(&mut h, name, item);
        // Fail closed if an item unexpectedly carries hydrated origins when `!load_origins`
        // without Phase O having installed them or canonical `MAY_READ_ORIGIN_SPANS` coverage.
        if !load_origins && !res_origins_keys.contains(name) && item.jir.origins().is_some() {
            let has_canonical_may_read =
                item.jir.summary().and_then(|s| s.thin()).is_some_and(|t| {
                    t.has_canonical_hashes()
                        && t.flags
                            .contains(crate::jir::summary::ThinFlags::MAY_READ_ORIGIN_SPANS)
                });
            if !has_canonical_may_read {
                return None;
            }
        }
    }

    Some(h.finish())
}

fn collect_post_abi_dirty_groups<'a>(
    miss_groups: &'a IndexVec<crate::link::partition::GroupIdx, super::ThinLtoMissGroup>,
    rewritten_funcs: &AbiRewrittenFuncMap,
    prev: &StageFnDigests,
) -> (Vec<PostAbiGroupDigestInput<'a>>, BTreeSet<JsName>) {
    let mut abi_groups: Vec<PostAbiGroupDigestInput<'a>> = Vec::new();
    let mut untracked_dirty: BTreeSet<JsName> = BTreeSet::new();
    let mut covered: BTreeSet<&JsName> = BTreeSet::new();

    for group in miss_groups.iter() {
        if let Some(plan) = group.abi.plan() {
            let site_retargeted: BTreeSet<JsName> =
                plan.site_retargeted_callers().cloned().collect();
            let mut dirty_fns: Vec<JsName> = Vec::new();
            for clone in group.abi.clones() {
                covered.insert(clone);
                dirty_fns.push(clone.clone());
            }
            for name in &group.offered_items {
                covered.insert(name);
                let unchanged = match rewritten_funcs.get(name) {
                    Some(Ok(vf)) => {
                        plan.noop_witness_for(name, vf.item).is_some()
                            && prev.exact_of(name).is_some()
                    }
                    Some(Err(_)) => prev.is_declined(name),
                    None => prev.exact_of(name).is_none() && !prev.is_declined(name),
                };
                if !unchanged {
                    dirty_fns.push(name.clone());
                }
            }
            if !dirty_fns.is_empty() {
                abi_groups.push(PostAbiGroupDigestInput {
                    plan,
                    dirty_fns,
                    site_retargeted,
                });
            }
        } else {
            for name in &group.offered_items {
                covered.insert(name);
                let unchanged = match rewritten_funcs.get(name) {
                    Some(Ok(_)) => prev.exact_of(name).is_some(),
                    Some(Err(_)) => prev.is_declined(name),
                    None => prev.exact_of(name).is_none() && !prev.is_declined(name),
                };
                if !unchanged
                    && (rewritten_funcs.contains_key(name)
                        || prev.exact_of(name).is_some()
                        || prev.is_declined(name))
                {
                    untracked_dirty.insert(name.clone());
                }
            }
        }
    }

    for (name, res) in rewritten_funcs {
        if !covered.contains(name) {
            if res.is_err() && prev.is_declined(name) {
                continue;
            }
            untracked_dirty.insert(name.clone());
        }
    }
    for name in prev.exact.keys() {
        if !rewritten_funcs.contains_key(name) {
            untracked_dirty.insert(name.clone());
        }
    }

    (abi_groups, untracked_dirty)
}

struct InstallFatMissCapture {
    install_env_digest: Hash128,
    pre_exact: Arc<BTreeMap<JsName, Hash128>>,
    pre_equiv: Arc<BTreeMap<JsName, Hash128>>,
    pre_local_raw_all: Arc<BTreeMap<JsName, Hash128>>,
    pre_ir_raw: BTreeMap<JsName, Hash128>,
    pre_install_fn_local_raw: BTreeMap<JsName, Hash128>,
    orig_repr_keys: BTreeSet<JsName>,
    orig_item_ids: BTreeSet<ItemId>,
    pre_native_string_enabled: bool,
}

fn replay_fat_region_on_edited_fn(
    vf: &mut VerifiedFunc<PreAbi>,
    interns: &Interns,
    hit: &CachedInstallFatRegion,
    is_repr_body: bool,
) {
    if !hit.region_id_retargets.is_empty() || !hit.region_name_retargets.is_empty() {
        let remap = |item: ItemId, link_name| {
            hit.region_id_retargets.get(&item).copied().or_else(|| {
                interns
                    .str(link_name)
                    .and_then(|target_str| hit.region_name_retargets.get(target_str).copied())
            })
        };
        vf.retarget_direct_items(remap, remap);
    }
    if !is_repr_body && (!hit.std_id_retargets.is_empty() || !hit.std_name_retargets.is_empty()) {
        let remap = |item: ItemId, link_name| {
            hit.std_id_retargets.get(&item).copied().or_else(|| {
                interns
                    .str(link_name)
                    .and_then(|target_str| hit.std_name_retargets.get(target_str).copied())
            })
        };
        vf.retarget_direct_items(remap, |_, _| None);
    }
    if !is_repr_body && hit.map_bridged_nstr_semantics {
        vf.map_call_semantics(|semantic| {
            if matches!(
                semantic,
                CallSemantic::Standard(std_op) if is_fat_str_bridged_nstr_op(*std_op)
            ) {
                *semantic = CallSemantic::Ordinary;
            }
        });
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "captures exact post-install delta, retarget maps, and fail-closed source local_raw hashes for install_fat_region caching"
)]
fn build_cached_install_fat_region(
    capture: &InstallFatMissCapture,
    region_plan: &crate::analysis::str_provenance::FatStrRegion,
    str_region: &InstalledStrRegion,
    fat_str_opt: &FatStrOptCtx,
    table: &BTreeMap<JsName, LinkItem>,
    all_funcs: &PreAbiFuncMap,
    repr_bodies: &BTreeMap<JsName, crate::plan::native_types::NativeBody>,
    item_index: &ItemIndex,
    post_native_string_enabled: bool,
    ran_fat_install: bool,
    modified_existing: &BTreeSet<JsName>,
    post_digests: &StageFnDigests,
) -> Option<CachedInstallFatRegion> {
    let mut added_table_items = BTreeMap::new();
    let mut added_funcs = BTreeMap::new();
    let mut added_fn_digests = BTreeMap::new();
    for added in str_region.added_items() {
        let item = table.get(added)?;
        added_table_items.insert(added.clone(), item.clone());
        if let Some(Ok(vf)) = all_funcs.get(added) {
            added_funcs.insert(added.clone(), Arc::new(vf.clone()));
            let dig = post_digests.snapshot_fn_digest(added)?;
            added_fn_digests.insert(added.clone(), dig);
        }
    }

    let mut updated_vtable_items = BTreeMap::new();
    if let crate::analysis::str_provenance::FatStrRegion::Active(active) = region_plan {
        for vt in &active.fat_only_vtables {
            if let Some(item) = table.get(vt) {
                updated_vtable_items.insert(vt.clone(), item.clone());
            }
        }
    }

    let mut added_repr_bodies = BTreeMap::new();
    for (name, body) in repr_bodies {
        if !capture.orig_repr_keys.contains(name) {
            added_repr_bodies.insert(name.clone(), body.clone());
        }
    }

    let mut added_item_index = Vec::new();
    for (&id, entry) in item_index {
        if !capture.orig_item_ids.contains(&id) {
            added_item_index.push((id, entry.clone()));
        }
    }

    let mut modified_existing_funcs = BTreeMap::new();
    let mut modified_fn_digests = BTreeMap::new();
    for name in modified_existing {
        let pre_lr = *capture.pre_install_fn_local_raw.get(name)?;
        let vf = all_funcs.get(name)?.as_ref().ok()?;
        modified_existing_funcs.insert(name.clone(), (pre_lr, Arc::new(vf.clone())));
        let dig = post_digests.snapshot_fn_digest(name)?;
        modified_fn_digests.insert(name.clone(), dig);
    }

    // Reconstruct exact region/std retarget maps and fail-closed `cloned_source_local_raw_hashes`
    // so any edited `fat_only` function can replay retargeting + call-semantic mapping cleanly.
    let mut cloned_source_local_raw_hashes = BTreeMap::new();
    let mut region_id_retargets = BTreeMap::new();
    let mut region_name_retargets = BTreeMap::new();
    let mut std_id_retargets = BTreeMap::new();
    let mut std_name_retargets = BTreeMap::new();
    let mut can_replay_edited_fat_only = true;

    let cached_str_region = CachedInstalledStrRegion::from_installed(str_region);
    if let (
        crate::analysis::str_provenance::FatStrRegion::Active(active),
        CachedInstalledStrRegion::PartitionedFat {
            fat_call_retargets, ..
        },
    ) = (region_plan, &cached_str_region)
    {
        let mut clone_name_to_synth_id: BTreeMap<&str, ItemId> = BTreeMap::new();
        for (&synth_id, clone_name) in fat_call_retargets {
            clone_name_to_synth_id.insert(clone_name.as_str(), synth_id);
        }
        let mut accounted_clones: BTreeSet<&str> = BTreeSet::new();

        for orig_name in &active.shared_clones {
            let lr = *capture.pre_local_raw_all.get(orig_name)?;
            cloned_source_local_raw_hashes.insert(orig_name.clone(), lr);
            if let Some(Ok(orig_fn)) = all_funcs.get(orig_name) {
                if let Some(clone_str) = fat_str_opt.vtable_remaps.get(orig_name.as_str()) {
                    if let Some(&synth_id) = clone_name_to_synth_id.get(clone_str.as_str()) {
                        region_id_retargets.insert(orig_fn.item, synth_id);
                        region_name_retargets.insert(orig_name.clone(), synth_id);
                        accounted_clones.insert(clone_str.as_str());
                    } else {
                        can_replay_edited_fat_only = false;
                    }
                } else {
                    can_replay_edited_fat_only = false;
                }
            }
        }
        for exit_name in active.exit_str_params.keys() {
            let lr = *capture.pre_local_raw_all.get(exit_name)?;
            cloned_source_local_raw_hashes.insert(exit_name.clone(), lr);
            if let Some(Ok(exit_fn)) = all_funcs.get(exit_name) {
                let prefix = format!("{}$f2b", exit_name.as_str());
                let matches: Vec<(&str, ItemId)> = clone_name_to_synth_id
                    .iter()
                    .filter(|(cn, _)| {
                        cn.strip_prefix(&prefix).is_some_and(|rest| {
                            rest.is_empty() || rest.bytes().all(|b| b.is_ascii_digit())
                        })
                    })
                    .map(|(&cn, &id)| (cn, id))
                    .collect();
                if matches.len() == 1 {
                    let (cn, synth_id) = matches[0];
                    region_id_retargets.insert(exit_fn.item, synth_id);
                    region_name_retargets.insert(exit_name.clone(), synth_id);
                    accounted_clones.insert(cn);
                } else {
                    can_replay_edited_fat_only = false;
                }
            }
        }
        for entry_name in active.entry_str_params.keys() {
            let lr = *capture.pre_local_raw_all.get(entry_name)?;
            cloned_source_local_raw_hashes.insert(entry_name.clone(), lr);
        }

        // Remaining `fat_call_retargets` entries come from `install_fast_str_op_bodies` and
        // `install_nstr_bridges` (`{orig}$fstr*` clones).
        for (&synth_id, clone_name) in fat_call_retargets {
            if accounted_clones.contains(clone_name.as_str()) {
                continue;
            }
            let Some((orig_prefix, _)) = clone_name.as_str().rsplit_once("$fstr") else {
                can_replay_edited_fat_only = false;
                continue;
            };
            let orig_name = JsName::new(orig_prefix.to_owned());
            if let Some(orig_item) = table.get(&orig_name) {
                if let Some(&lr) = capture.pre_local_raw_all.get(&orig_name) {
                    cloned_source_local_raw_hashes.insert(orig_name.clone(), lr);
                }
                if let Some(orig_id) = orig_item.jir.body_item_id() {
                    std_id_retargets.insert(orig_id, synth_id);
                }
                std_name_retargets.insert(orig_name, synth_id);
            } else {
                can_replay_edited_fat_only = false;
            }
        }
    } else if matches!(
        region_plan,
        crate::analysis::str_provenance::FatStrRegion::Active(_)
    ) {
        can_replay_edited_fat_only = false;
    }

    let disabled_native_string = capture.pre_native_string_enabled && !post_native_string_enabled;
    let map_bridged_nstr_semantics = ran_fat_install && post_native_string_enabled;

    Some(CachedInstallFatRegion {
        str_region: cached_str_region,
        fat_str_opt: fat_str_opt.clone(),
        disabled_native_string,
        added_table_items,
        updated_vtable_items,
        added_funcs,
        added_repr_bodies,
        added_item_index,
        modified_existing_funcs,
        cloned_source_local_raw_hashes,
        pre_install_fn_local_raw: capture.pre_install_fn_local_raw.clone(),
        region_id_retargets,
        region_name_retargets,
        std_id_retargets,
        std_name_retargets,
        map_bridged_nstr_semantics,
        can_replay_edited_fat_only,
        added_fn_digests,
        modified_fn_digests,
    })
}

fn run_whole_program_tail_call_opt_on_map(
    table: &mut BTreeMap<JsName, LinkItem>,
    all_funcs: &mut PreAbiFuncMap,
    repr: &mut ReprOutcome,
    has_custom_allocator: bool,
) -> (BTreeSet<JsName>, bool) {
    let mut touched = BTreeSet::new();
    let drop_stats = crate::opt::tail_call::eliminate_recursive_drop_glue(
        table,
        all_funcs,
        &mut repr.bodies,
        None,
        crate::opt::tail_call::DropGlueTcoOptions {
            has_custom_allocator,
            allow_cross_universe: true,
        },
    );
    let repr_changed = !drop_stats.repr_bodies_replaced.is_empty();
    if repr_changed {
        touched.extend(drop_stats.repr_bodies_replaced.iter().cloned());
        repr.touched.extend(drop_stats.repr_bodies_replaced);
    }

    {
        let mut active_funcs = WithoutReprBodiesMapGuard::new(all_funcs, &repr.bodies);
        let self_tco =
            crate::opt::tail_call::run_self_tail_calls(table, &mut active_funcs, None, None);
        touched.extend(self_tco);
    }

    (touched, repr_changed)
}

fn undo_evicted_vec_oob_helpers(
    dcx: &Sink,
    table: &mut BTreeMap<JsName, LinkItem>,
    opts: &Opts,
    vec_oob_skip_set: &BTreeSet<JsName>,
    pre_abi_hits: &mut BTreeMap<JsName, Arc<CachedPreAbiFn>>,
    specialized_items: &mut BTreeSet<JsName>,
    prebuilt_funcs: &mut PreAbiFuncMap,
) -> Vec<JsName> {
    let mut undo_hits: Vec<JsName> = Vec::new();
    if vec_oob_skip_set.is_empty() {
        return undo_hits;
    }
    for name in vec_oob_skip_set {
        pre_abi_hits.remove(name);
        if let Some(item) = table.get_mut(name) {
            if matches!(item.jir, LinkJir::EvictedFn { .. }) {
                let prev = std::mem::take(&mut item.jir);
                if let LinkJir::EvictedFn {
                    summary, object, ..
                } = prev
                {
                    item.jir = LinkJir::Encoded {
                        summary,
                        object,
                        linked_interns: None,
                    };
                    specialized_items.remove(name);
                    prebuilt_funcs.remove(name);
                    undo_hits.push(name.clone());
                }
            }
        }
    }
    if !undo_hits.is_empty() {
        decode_name_set(dcx, table, &undo_hits, opts);
    }
    undo_hits
}

struct MissEnumSpecScope<'a> {
    build_list: &'a [JsName],
    miss_offered: &'a [JsName],
    import_names: &'a BTreeSet<JsName>,
    cha_vtable_names: &'a BTreeSet<JsName>,
    cha_target_methods: &'a BTreeSet<JsName>,
    extra_specialize: &'a [JsName],
    partitions: &'a IndexVec<PartIdx, PartitionWork>,
    miss_indices: &'a [PartIdx],
    whole_program_reachable: Option<&'a [JsName]>,
}

fn specialize_miss_enum_repr(
    table: &mut BTreeMap<JsName, LinkItem>,
    enum_repr: &EnumReprPlan,
    specialized_items: &mut BTreeSet<JsName>,
    scope: &MissEnumSpecScope<'_>,
) {
    if enum_repr.decisions.is_empty()
        && enum_repr.newtype_erasures.is_empty()
        && enum_repr.immutable_int_tag_enums.is_empty()
    {
        return;
    }
    crate::profile::time("thin_lto.apply_enum", || {
        let mut specialize_names: BTreeSet<JsName> = scope.build_list.iter().cloned().collect();
        specialize_names.extend(scope.cha_vtable_names.iter().cloned());
        specialize_names.extend(scope.extra_specialize.iter().cloned());
        for name in scope
            .miss_offered
            .iter()
            .chain(scope.import_names.iter())
            .chain(scope.cha_target_methods.iter())
        {
            if let Some(item) = table.get(name) {
                for dep in &item.refs {
                    if table
                        .get(dep)
                        .is_some_and(|it| it.jir.has_body_or_header() && it.jir.interns().is_some())
                    {
                        specialize_names.insert(dep.clone());
                    }
                }
            }
        }
        for &idx in scope.miss_indices {
            for dep in &scope.partitions[idx].slice.external_deps {
                if table
                    .get(dep)
                    .is_some_and(|it| it.jir.has_body_or_header() && it.jir.interns().is_some())
                {
                    specialize_names.insert(dep.clone());
                }
            }
        }
        if let Some(all_reach) = scope.whole_program_reachable {
            for name in all_reach {
                if table
                    .get(name)
                    .is_some_and(|it| it.jir.has_body_or_header() && it.jir.interns().is_some())
                {
                    specialize_names.insert(name.clone());
                }
            }
        }
        let specialize_list: Vec<JsName> = specialize_names.into_iter().collect();
        super::super::stage1::specialize_enum_subset_once(
            table,
            enum_repr,
            &specialize_list,
            specialized_items,
        );
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use mires_object::item::ItemMap;
    use mires_object::jir::codec::Codec;
    use mires_object::jir::hash::HashAlgorithm;
    use mires_object::jir::origin::OriginTable;
    use mires_object::jir::semantic::{
        AbiSignature, BasicBlock, DefinitionId, FnBody, Local, LocalRole, Signature, Terminator,
    };
    use mires_object::jir::summary::SemanticKey;
    use mires_object::jir::types::{
        IntFacts, IntWidth, JsFacts, JsShape, LayoutFacts, TypeDescriptor, TypeId, TypeKind,
    };
    use mires_object::jir::JIR_SCHEMA;
    use mires_object::object::{Header, ItemInput, ItemInputBody, ItemMeta, Linkage, Writer};

    #[test]
    fn trusted_obj_universe_key_separates_raw_from_specialized_and_fails_closed() {
        let mut ins = Interns::new();
        let t_u32 = TypeId(1);
        ins.types.insert(TypeDescriptor {
            id: t_u32,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).expect("non-zero")),
            js: JsFacts {
                shape: JsShape::Int(IntFacts {
                    signed: false,
                    width: IntWidth::W32,
                }),
                ..JsFacts::plain(t_u32)
            },
        });
        let s_origin = ins.intern_str("demo::uk");
        let item_id = ItemId {
            definition: DefinitionId {
                crate_id: 9,
                local_hash: 1,
            },
            instantiation: 0,
        };
        let mut locals = IndexVec::new();
        locals.push(Local {
            role: LocalRole::Return,
            ty: t_u32,
        });
        let mut blocks = IndexVec::new();
        blocks.push(BasicBlock {
            cleanup: false,
            statements: Vec::new(),
            terminator: Terminator::Return,
        });
        let fn_body = Body::Function(FnBody {
            item: item_id,
            semantic: BodySemantic::Ordinary,
            signature: Signature {
                arguments: vec![],
                result: t_u32,
                abi: AbiSignature::default(),
            },
            locals,
            blocks,
        });
        let name = JsName::new("test_trusted_uk".to_owned());
        let mut writer = Writer::new(
            Header {
                jir_schema: JIR_SCHEMA,
                rustc_version_hash: 1,
                data_layout: String::new(),
                crate_name: "uk_crate".to_owned(),
                codec: Codec::None,
                hash: HashAlgorithm::SipHash13x128,
            },
            ins.clone(),
        );
        let empty_origins = OriginTable::empty(s_origin);
        writer.push_item(ItemInput {
            key: SemanticKey {
                link_name: name.clone(),
                item: Some(fn_body.item()),
            },
            body: ItemInputBody::Available {
                body: &fn_body,
                origins: &empty_origins,
            },
            deps: Vec::new(),
            kind: ItemKind::Fn,
            linkage: Linkage::internal(),
            meta: ItemMeta {
                debug_path: "demo::test_trusted_uk".to_owned(),
                dts: None,
                allocator_provider: AllocatorProvider::Default,
                zombies: Vec::new(),
            },
        });
        let bytes = writer.finish(&BTreeMap::new());
        let raw_obj = mires_object::object::read(&bytes)
            .expect("read obj")
            .expect("valid magic");
        let (object, tables) = raw_obj.into_parts();
        let obj = Arc::new(object);
        let summary = Arc::new(tables.records[0].summary.clone());

        let mk_item = |linked: Option<Arc<Interns>>| LinkItem {
            name: name.clone(),
            kind: ItemKind::Fn,
            js: String::new(),
            linkage: Linkage::internal(),
            refs: BTreeSet::new(),
            debug_path: "demo::test_trusted_uk".to_owned(),
            crate_name: "uk_crate".to_owned(),
            map: ItemMap::default(),
            dts: None,
            optimization: Default::default(),
            synthesized: None,
            allocator_provider: AllocatorProvider::Default,
            zombies: Vec::new(),
            jir: LinkJir::Encoded {
                summary: Arc::clone(&summary),
                object: Arc::clone(&obj),
                linked_interns: linked,
            },
        };

        let raw_item = mk_item(None);
        let spec_item = mk_item(Some(Arc::new(ins)));
        let enum_repr = EnumReprPlan::default();
        let mut cache = ObjectEnumReprHashCache::new(&enum_repr);
        let specialized = BTreeSet::from([name.clone()]);
        let empty = BTreeSet::new();

        let k_raw =
            compute_trusted_obj_universe_key(&name, &raw_item, &specialized, true, &mut cache)
                .expect("raw key");
        let k_spec =
            compute_trusted_obj_universe_key(&name, &spec_item, &specialized, true, &mut cache)
                .expect("specialized key");
        assert_ne!(
            k_raw, k_spec,
            "raw unspecialized obj.interns() and specialized Arc<Interns> MUST have disjoint universe_by_obj keys"
        );
        assert_eq!(
            compute_trusted_obj_universe_key(&name, &raw_item, &empty, false, &mut cache),
            Some(k_raw),
            "raw unspecialized obj.interns() stays valid even when allow_specialized_arc=false"
        );
        assert_eq!(
            compute_trusted_obj_universe_key(&name, &spec_item, &empty, true, &mut cache),
            None,
            "unlisted Arc<Interns> must fail closed"
        );
        assert_eq!(
            compute_trusted_obj_universe_key(&name, &spec_item, &specialized, false, &mut cache),
            None,
            "Arc<Interns> when allow_specialized_arc=false (e.g. post-Phase-O Fn) must fail closed"
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "end-to-end synthetic Run 1 (Decoded) -> Run 2 (EvictedFn) regression test for vec_oob_skip_set re-specialization"
    )]
    fn vec_oob_skip_set_undo_evicted_fn_respecializes_and_hits_pre_o_native_types_env_digest() {
        use mires_jir_ssa::repr::{FuncBuilder, OpKind, RTerm};
        use mires_object::jir::origin::{Origin, OriginId, OriginKind};
        use mires_object::jir::semantic::ConstTree;
        use mires_object::jir::types::{
            AdtKind, EnumBoundaryKind, EnumMeta, EnumTagLayout, FieldDescriptor, FieldKey,
            NominalAbi, PinnedBoundary, SpecializedEnumRepr, VariantDescriptor, VariantIdx,
            WireEnumRepr,
        };

        let mut ins = Interns::new();
        let t_u32 = TypeId(1);
        let t_opt_u32 = TypeId(2);
        let s_none = ins.intern_str("None");
        let s_some = ins.intern_str("Some");
        let s_f0 = ins.intern_str("_0");
        let s_origin = ins.intern_str("alloc::vec");
        ins.types.insert(TypeDescriptor {
            id: t_u32,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).expect("non-zero")),
            js: JsFacts {
                shape: JsShape::Int(IntFacts {
                    signed: false,
                    width: IntWidth::W32,
                }),
                ..JsFacts::plain(t_u32)
            },
        });
        ins.types.insert(TypeDescriptor {
            id: t_opt_u32,
            name: Some(s_some),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 500,
                },
                args: vec![t_u32],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Enum {
                    variants: vec![
                        VariantDescriptor {
                            name: s_none,
                            logical_discr: 0,
                            fields: Vec::new().into(),
                        },
                        VariantDescriptor {
                            name: s_some,
                            logical_discr: 1,
                            fields: vec![FieldDescriptor {
                                key: FieldKey::Name(s_f0),
                                ty: t_u32,
                                offset: 0,
                            }]
                            .into(),
                        },
                    ]
                    .into(),
                    tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                    result_ok_variant: None,
                    tag_key: None,
                    meta: EnumMeta {
                        structural_eq: false,
                        boundary_kind: EnumBoundaryKind::None,
                    },
                },
            },
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).expect("non-zero")),
            js: JsFacts {
                shape: JsShape::Enum(WireEnumRepr::Tag { fieldless: false }),
                ..JsFacts::plain(t_opt_u32)
            },
        });

        let mk_body = |hash: u64, semantic: BodySemantic| {
            let item_id = ItemId {
                definition: DefinitionId {
                    crate_id: 2,
                    local_hash: hash,
                },
                instantiation: 0,
            };
            let mut locals = IndexVec::new();
            locals.push(Local {
                role: LocalRole::Return,
                ty: t_u32,
            });
            let mut blocks = IndexVec::new();
            blocks.push(BasicBlock {
                cleanup: false,
                statements: Vec::new(),
                terminator: Terminator::Return,
            });
            Body::Function(FnBody {
                item: item_id,
                semantic,
                signature: Signature {
                    arguments: vec![],
                    result: t_u32,
                    abi: AbiSignature::default(),
                },
                locals,
                blocks,
            })
        };

        let n_vec_insert = JsName::new("vec_insert".to_owned());
        let n_insert_mut = JsName::new("insert_mut".to_owned());
        let n_assert_failed = JsName::new("assert_failed".to_owned());

        let b_vec_insert = mk_body(1, BodySemantic::Standard(StandardOperation::VecInsert));
        let b_insert_mut = mk_body(2, BodySemantic::Ordinary);
        let b_assert_failed = mk_body(3, BodySemantic::Ordinary);

        let mut writer = Writer::new(
            Header {
                jir_schema: JIR_SCHEMA,
                rustc_version_hash: 1,
                data_layout: String::new(),
                crate_name: "alloc".to_owned(),
                codec: Codec::None,
                hash: HashAlgorithm::SipHash13x128,
            },
            ins,
        );
        let valid_origins = OriginTable {
            origins: vec![Origin {
                kind: OriginKind::Terminator,
                source: None,
                local_name: None,
                inline_stack: Vec::new(),
            }]
            .into(),
            statements: Vec::new(),
            terminators: vec![OriginId(0)].into(),
            locals: vec![OriginId(0)].into(),
            item_path: s_origin,
            root: None,
        };
        for (name, body, deps) in [
            (&n_vec_insert, &b_vec_insert, vec![n_insert_mut.clone()]),
            (&n_insert_mut, &b_insert_mut, vec![n_assert_failed.clone()]),
            (&n_assert_failed, &b_assert_failed, Vec::new()),
        ] {
            writer.push_item(ItemInput {
                key: SemanticKey {
                    link_name: name.clone(),
                    item: Some(body.item()),
                },
                body: ItemInputBody::Available {
                    body,
                    origins: &valid_origins,
                },
                deps,
                kind: ItemKind::Fn,
                linkage: Linkage::internal(),
                meta: ItemMeta {
                    debug_path: format!("alloc::vec::{}", name.as_str()),
                    dts: None,
                    allocator_provider: AllocatorProvider::Default,
                    zombies: Vec::new(),
                },
            });
        }
        let bytes = writer.finish(&BTreeMap::new());
        let raw_obj = mires_object::object::read(&bytes)
            .expect("read obj")
            .expect("valid magic");
        let (object, tables) = raw_obj.into_parts();
        let obj = Arc::new(object);
        let summaries: BTreeMap<JsName, Arc<mires_object::jir::summary::ItemSummary>> = tables
            .records
            .into_iter()
            .map(|r| (r.summary.key.link_name.clone(), Arc::new(r.summary)))
            .collect();

        let mut enum_repr = EnumReprPlan {
            sentinel_none: Some(JsName::new("__mires_none".to_owned())),
            ..EnumReprPlan::default()
        };
        enum_repr.decisions.insert(
            t_opt_u32,
            SpecializedEnumRepr::SentinelNiche {
                none_variant: VariantIdx(0),
                some_variant: VariantIdx(1),
                some_field: mires_object::jir::types::FieldIdx(0),
            },
        );

        let mk_ssa = |id: ItemId| -> VerifiedFunc<PreAbi> {
            let mut fb = FuncBuilder::new(
                id,
                Signature {
                    arguments: vec![],
                    result: t_u32,
                    abi: AbiSignature::default(),
                },
            );
            let c = fb.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Scalar {
                    bits: 1,
                    width: IntWidth::W32,
                }),
                t_u32,
                OriginId(0),
            );
            fb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(c)));
            fb.finish()
                .into_verified_with_interns::<PreAbi>(obj.interns().expect("interns"))
                .expect("valid PreAbi func")
        };

        let mk_table = |evict_helpers: Option<&Arc<Interns>>| {
            let mut tbl = BTreeMap::new();
            for (name, body, refs) in [
                (
                    &n_vec_insert,
                    &b_vec_insert,
                    BTreeSet::from([n_insert_mut.clone()]),
                ),
                (
                    &n_insert_mut,
                    &b_insert_mut,
                    BTreeSet::from([n_assert_failed.clone()]),
                ),
                (&n_assert_failed, &b_assert_failed, BTreeSet::new()),
            ] {
                let summary = Arc::clone(&summaries[name]);
                let jir = match evict_helpers {
                    Some(spec_arc) if name != &n_vec_insert => {
                        let fn_body = body.as_fn().expect("fn body");
                        let (base_header, _) =
                            build_cached_evicted_fn_header(fn_body, Some(spec_arc.as_ref()));
                        LinkJir::EvictedFn {
                            summary,
                            object: Arc::clone(&obj),
                            linked_interns: Some(Arc::clone(spec_arc)),
                            header: Box::new(base_header),
                            origins: None,
                        }
                    }
                    _ => LinkJir::Decoded {
                        summary,
                        object: Some(Arc::clone(&obj)),
                        linked_interns: None,
                        body: Box::new(body.clone()),
                        origins: None,
                    },
                };
                tbl.insert(
                    name.clone(),
                    LinkItem {
                        name: name.clone(),
                        kind: ItemKind::Fn,
                        js: String::new(),
                        linkage: Linkage::internal(),
                        refs,
                        debug_path: format!("alloc::vec::{}", name.as_str()),
                        crate_name: "alloc".to_owned(),
                        map: ItemMap::default(),
                        dts: None,
                        optimization: Default::default(),
                        synthesized: None,
                        allocator_provider: AllocatorProvider::Default,
                        zombies: Vec::new(),
                        jir,
                    },
                );
            }
            tbl
        };

        let opts = Opts::default();
        let dcx = Sink::default();
        let live: BTreeSet<JsName> = [
            n_vec_insert.clone(),
            n_insert_mut.clone(),
            n_assert_failed.clone(),
        ]
        .into_iter()
        .collect();
        let build_list = vec![
            n_vec_insert.clone(),
            n_insert_mut.clone(),
            n_assert_failed.clone(),
        ];
        let funcs: PreAbiFuncMap = [
            (n_vec_insert.clone(), Ok(mk_ssa(b_vec_insert.item()))),
            (n_insert_mut.clone(), Ok(mk_ssa(b_insert_mut.item()))),
            (n_assert_failed.clone(), Ok(mk_ssa(b_assert_failed.item()))),
        ]
        .into_iter()
        .collect();

        // Run 1 (COLD): all 3 decoded & enum-specialized.
        let mut table_r1 = mk_table(None);
        let mut spec_r1 = BTreeSet::new();
        let empty_parts: IndexVec<PartIdx, PartitionWork> = IndexVec::new();
        specialize_miss_enum_repr(
            &mut table_r1,
            &enum_repr,
            &mut spec_r1,
            &MissEnumSpecScope {
                build_list: &build_list,
                miss_offered: &build_list,
                import_names: &BTreeSet::new(),
                cha_vtable_names: &BTreeSet::new(),
                cha_target_methods: &BTreeSet::new(),
                extra_specialize: &[],
                partitions: &empty_parts,
                miss_indices: &[],
                whole_program_reachable: Some(&build_list),
            },
        );
        let spec_arc = post_o_cache::extract_linked_interns_arc(&table_r1[&n_insert_mut])
            .expect("Run 1 insert_mut must carry enum-specialized Arc<Interns>");
        assert!(spec_arc.types.sentinel_none().is_some());

        let cache = PostOB1MemCache::new();
        let mut d_r1 =
            StageFnDigests::compute_pre_o_cached(&table_r1, &funcs, &cache, &[], |_, _| None);
        let env_r1 = d_r1.universes_digest(&live);
        let eq_r1 = d_r1.get_or_compute_all_equiv_cached(&table_r1, &funcs, Some(&cache));
        cache.insert_native_types(
            env_r1,
            Arc::clone(&d_r1.exact),
            eq_r1,
            |_, _| None,
            Arc::new(ReprOutcome::default()),
        );

        // Run 2 (WARM): `insert_mut` and `assert_failed` arrive as `EvictedFn` from Stage-1
        // `PreAbiFuncMemCache` with stale entries in `specialized_items` and `prebuilt_funcs`.
        let mut table_r2 = mk_table(Some(&spec_arc));
        let mut spec_r2 = BTreeSet::from([n_insert_mut.clone(), n_assert_failed.clone()]);
        let mut prebuilt_r2 = PreAbiFuncMap::from([
            (n_insert_mut.clone(), Ok(mk_ssa(b_insert_mut.item()))),
            (n_assert_failed.clone(), Ok(mk_ssa(b_assert_failed.item()))),
        ]);
        let mut pre_abi_hits_r2: BTreeMap<JsName, Arc<CachedPreAbiFn>> = BTreeMap::new();
        let vec_oob_skip = collect_vec_oob_skip_set(&table_r2, &build_list);
        assert!(vec_oob_skip.contains(&n_vec_insert));
        assert!(vec_oob_skip.contains(&n_insert_mut));
        assert!(vec_oob_skip.contains(&n_assert_failed));

        let undo_hits = undo_evicted_vec_oob_helpers(
            &dcx,
            &mut table_r2,
            &opts,
            &vec_oob_skip,
            &mut pre_abi_hits_r2,
            &mut spec_r2,
            &mut prebuilt_r2,
        );
        assert_eq!(undo_hits.len(), 2);
        assert!(
            !spec_r2.contains(&n_insert_mut) && !spec_r2.contains(&n_assert_failed),
            "undone EvictedFn helpers must be removed from specialized_items"
        );
        assert!(
            !prebuilt_r2.contains_key(&n_insert_mut) && !prebuilt_r2.contains_key(&n_assert_failed),
            "undone EvictedFn helpers must be removed from stale prebuilt_funcs"
        );

        specialize_miss_enum_repr(
            &mut table_r2,
            &enum_repr,
            &mut spec_r2,
            &MissEnumSpecScope {
                build_list: &build_list,
                miss_offered: &build_list,
                import_names: &BTreeSet::new(),
                cha_vtable_names: &BTreeSet::new(),
                cha_target_methods: &BTreeSet::new(),
                extra_specialize: &undo_hits,
                partitions: &empty_parts,
                miss_indices: &[],
                whole_program_reachable: Some(&build_list),
            },
        );
        assert!(
            matches!(table_r2[&n_insert_mut].jir, LinkJir::Decoded { .. })
                && table_r2[&n_insert_mut]
                    .jir
                    .interns()
                    .is_some_and(|i| i.types.sentinel_none().is_some()),
            "undone insert_mut must be re-decoded and re-specialized"
        );
        assert!(
            matches!(table_r2[&n_assert_failed].jir, LinkJir::Decoded { .. })
                && table_r2[&n_assert_failed]
                    .jir
                    .interns()
                    .is_some_and(|i| i.types.sentinel_none().is_some()),
            "undone assert_failed must be re-decoded and re-specialized"
        );

        let d_r2 =
            StageFnDigests::compute_pre_o_cached(&table_r2, &funcs, &cache, &[], |_, _| None);
        let env_r2 = d_r2.universes_digest(&live);
        assert_eq!(
            env_r2, env_r1,
            "Run 2 warm universes_digest must match Run 1 cold after vec_oob_skip_set undo"
        );
        assert!(
            cache
                .probe_native_types(
                    env_r2,
                    &d_r2.exact,
                    |_, _| None,
                    |n| d_r2.equiv_for_fn(n, &table_r2, &funcs),
                )
                .is_some(),
            "Run 1 (Decoded) -> Run 2 (EvictedFn pre_abi_hit undone by vec_oob_skip_set) must hit native_types 100%"
        );
    }
}
