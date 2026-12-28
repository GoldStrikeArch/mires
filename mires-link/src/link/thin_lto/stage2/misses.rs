//! Stage 2 ThinLTO miss-partition runner: decode, Phase O, whole-program B1, ABI planning,
//! miss batch lowering, and clean partition persistence.

use std::collections::{BTreeMap, BTreeSet, HashSet};

use mires_jir_ssa::repr::{Func, PreAbi, VerifiedFunc};
use mires_object::index_vec::IndexVec;
use mires_object::item::AllocatorProvider;
use mires_object::jir::semantic::ItemId;

use crate::analysis::byte_views::ByteViewPlan;
use crate::analysis::heap::partition_facts as heap_partition_facts;
use crate::diag::Sink;
use crate::item::{JsName, LinkItem};
use crate::jir::decline::Decline;
use crate::link::compile::fat_region::FatRegionEnv;
use crate::link::compile::{
    B1Step, HeapSnapshot, InstalledStrRegion, NativeContainerModes, WithoutReprBodiesMapGuard,
};
use crate::link::partition::cache::PartitionCache;
use crate::link::partition::{self, PartIdx};
use crate::lower::bigint::BigIntNames;
use crate::lower::bstr::FatStrOptCtx;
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
    PartitionAbiInstallWork, PartitionAbiPlanCtx, PostAbiWindowedCfg, WholeProgramWindowedInput,
};
use super::decode::{decode_for_miss_partitions, MissDecodeCtx, MissDecodeSet};
use super::persist::{persist_clean_miss_partitions, persist_gate, PersistMissCtx};
use super::phase_o::{run_miss_partitions_phase_o, PartitionPreAbi, PhaseOConfig};
use super::{
    materialize_defined_and_live, AbiRewrittenFuncMap, ArrayParamMaps, MissMode, PartitionWork,
    PreAbiFuncMap, ThinLtoHitSpliceState, ThinLtoIndexInput, ThinLtoItemOutcome,
    ThinLtoLowerBatchInput, ThinLtoLowerEnv, ThinLtoLowerer,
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
    ) -> (ByteViewPlan, crate::analysis::heap::HeapAnalysis) {
        let byte_views = crate::analysis::byte_views::analyze_reachable(
            table,
            funcs,
            repr_bodies,
            opts.roots(),
            Some(&plan.pod_flat),
        );
        let analysis = crate::analysis::heap::analyze_reachable_with_str_prov_and_pod_flat_ex(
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

    fn refresh_from_funcs<F: std::borrow::Borrow<Func> + Sync>(
        &mut self,
        table: &BTreeMap<JsName, LinkItem>,
        funcs: &BTreeMap<JsName, Result<F, Decline>>,
        repr_bodies: &BTreeMap<JsName, crate::plan::native_types::NativeBody>,
        plan: &ThinLtoPlan,
        opts: &Opts,
    ) {
        let (byte_views, analysis) =
            Self::compute_from_funcs(table, funcs, repr_bodies, plan, opts);
        self.install_from_funcs(table, funcs, repr_bodies, plan, byte_views, analysis);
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
}

pub(super) struct PhaseOCollected {
    part_pre_abi: Vec<PartitionPreAbi>,
    extra_pre_abi: PreAbiFuncMap,
    part_o_witnesses: BTreeMap<PartIdx, (u32, u32)>,
}

pub(super) struct PostOB1Outputs {
    post_o_witnesses_failed: u32,
    str_region: InstalledStrRegion,
    fat_str_opt: FatStrOptCtx,
    global_windowed: BTreeMap<JsName, u64>,
    part_array_params: Vec<ArrayParamMaps>,
    flat_i64_array: FlatI64ArrayPlan,
    flat_fields: FlatFieldsPlan,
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
    bigint_names: Option<&'a BigIntNames>,
    spliced: &'a mut ThinLtoHitSpliceState,
    stats: &'a mut ThinLtoAccumulatedStats,
    miss_mode: MissMode,
    defined: BTreeSet<JsName>,
    live: BTreeSet<JsName>,
    reachable_mut: Vec<JsName>,
    extra_miss_offered: Vec<JsName>,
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
            bigint_names,
        } = ctx;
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
        let MissDecodeSet {
            miss_offered,
            import_names,
            cha_vtable_names,
            cha_target_methods,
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
                },
            )
        });

        // Build `VerifiedFunc<PreAbi>` for miss items + inline imports + CHA devirt targets.
        let mut build_names: BTreeSet<JsName> = miss_offered.iter().cloned().collect();
        build_names.extend(import_names.iter().cloned());
        build_names.extend(cha_target_methods.iter().cloned());
        if self.opts.is_optimized() && !self.plan.hook_install_reachable {
            for hook in &self.plan.unused_custom_panic_hook_names {
                if self
                    .table
                    .get(hook)
                    .is_some_and(|it| it.jir.body().is_some())
                {
                    build_names.insert(hook.clone());
                }
            }
        }
        let build_list: Vec<JsName> = build_names.into_iter().collect();

        // Specialize `TypeTable`s and `ConstTree`s for every miss item, inline import, CHA target,
        // CHA vtable, and miss external dep BEFORE `build_indexes`, `build_funcs`, and Phase O,
        // skipping items already specialized in Stage 1.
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
                partitions: self.partitions,
                miss_indices: &self.spliced.miss_indices,
                whole_program_reachable: self
                    .miss_mode
                    .is_whole_program()
                    .then_some(self.reachable_mut.as_slice()),
            },
        );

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

        let empty_flat_i64_array = FlatI64ArrayPlan::default();
        let empty_flat_fields = FlatFieldsPlan::default();
        let mut built_funcs = std::mem::take(&mut self.plan.prebuilt_funcs);
        let missing_build_list: Vec<JsName> = build_list
            .iter()
            .filter(|name| !built_funcs.contains_key(*name))
            .cloned()
            .collect();
        if !missing_build_list.is_empty() {
            let build_env = ThinLtoLowerEnv {
                opts: self.opts,
                devirt_policy: self.devirt_policy,
                items: &item_index,
                drop_glue: &drop_glue_index,
                vec_oob_asserts: &vec_oob_asserts,
                vtables: &vtable_index,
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
                    .build_funcs(self.table, &missing_build_list, &build_env)
            });
            built_funcs.extend(newly_built);
            if self.miss_mode.is_whole_program() {
                let any_new_tid = missing_build_list.iter().any(|name| {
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
                    crate::opt::type_id_fold::fold_const_type_id_branches(
                        self.table,
                        &self.live,
                        &mut built_funcs,
                    );
                }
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

        BuiltMissWork {
            miss_offered,
            item_index,
            drop_glue_index,
            vtable_index,
            vec_oob_asserts,
            built_funcs,
            eff_heap,
        }
    }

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
        let mut outcome = crate::profile::time("thin_lto.b1_native_types", || {
            crate::plan::native_types::plan_and_commit(
                self.table,
                &work.built_funcs,
                &repr_live,
                &repr_cx,
            )
        });
        if !pre_sym_touched.is_empty() {
            outcome.touched.extend(pre_sym_touched);
        }
        for (name, ssa_func) in &outcome.ssa_bodies {
            work.built_funcs.insert(name.clone(), Ok(ssa_func.clone()));
        }
        if !outcome.authenticated_random_state_ctors.is_empty() {
            crate::profile::time("thin_lto.b1_random_state_dce", || {
                crate::plan::native_types::eliminate_dead_random_state_calls(
                    self.table,
                    &mut work.built_funcs,
                    &outcome.authenticated_random_state_ctors,
                    &outcome.discarding_hasher_callees,
                )
            });
        }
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
        outcome
    }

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
                    },
                )
            })
        };

        // Apply each miss partition's Phase O metadata updates strictly to its own disjoint items
        // before post-O B1 passes and parallel partition-local ABI planning.
        let mut part_pre_abi: Vec<PartitionPreAbi> = Vec::with_capacity(phase_o_results.len());
        let mut owned_in_miss_parts: BTreeSet<JsName> = BTreeSet::new();
        let mut part_o_witnesses: BTreeMap<PartIdx, (u32, u32)> = BTreeMap::new();
        let mut all_fmt_touched: BTreeSet<JsName> = BTreeSet::new();
        for res in phase_o_results {
            part_o_witnesses.insert(res.part_idx, (res.witnesses_recorded, res.witnesses_failed));
            self.stats.witnesses_recorded += u64::from(res.witnesses_recorded);
            self.stats.witnesses_failed += u64::from(res.witnesses_failed);
            self.stats.inline_stats.merge(res.inline_stats);
            self.stats.devirt_stats.applied += res.devirt_stats.applied;
            self.stats.devirt_stats.items.extend(res.devirt_stats.items);
            self.stats.dce_items.extend(res.dce_items);
            all_fmt_touched.extend(res.fmt_touched);

            for (name, arc) in res.interns {
                if let Some(item) = self.table.get_mut(&name) {
                    item.jir.use_shared_interns(arc);
                }
            }
            for (name, origins) in res.origins {
                if let Some(item) = self.table.get_mut(&name) {
                    let _ = item.jir.replace_origins(origins);
                }
            }
            for (name, summary) in res.summaries {
                if let Some(item) = self.table.get_mut(&name) {
                    let _ = item.jir.replace_summary(summary);
                }
            }
            owned_in_miss_parts.extend(res.funcs.keys().cloned());
            part_pre_abi.push(PartitionPreAbi {
                part_idx: res.part_idx,
                funcs: res.funcs,
            });
        }
        if self.miss_mode.is_whole_program() && !all_fmt_touched.is_empty() {
            repr.touched.extend(all_fmt_touched.iter().cloned());
        }

        // Collect any uncached extra miss items (not owned by a regular miss partition).
        let mut extra_pre_abi: PreAbiFuncMap = BTreeMap::new();
        for name in &self.extra_miss_offered {
            if !owned_in_miss_parts.contains(name) {
                if let Some(built) = work.built_funcs.get(name) {
                    extra_pre_abi.insert(name.clone(), built.clone());
                }
            }
        }
        work.built_funcs.clear();

        PhaseOCollected {
            part_pre_abi,
            extra_pre_abi,
            part_o_witnesses,
        }
    }

    fn run_post_o_b1_passes(
        &mut self,
        work: &mut BuiltMissWork,
        collected: &mut PhaseOCollected,
        repr: &mut ReprOutcome,
        has_custom_allocator: bool,
    ) -> PostOB1Outputs {
        let strategy = self.miss_mode.strategy();

        let post_o_witnesses_failed = if strategy.runs_whole_program(B1Step::DeadStaticOnce) {
            self.run_whole_program_post_o_refresh(work, collected, repr)
        } else {
            0
        };

        if strategy.runs_whole_program(B1Step::Utf16StrPlan) && !self.plan.fat_str() {
            self.run_whole_program_utf16_str_plan(work, collected, repr);
        }

        let (str_region, fat_str_opt) = if strategy.runs_whole_program(B1Step::StrRegion) {
            match self.miss_mode.passes().map(|p| p.str_region) {
                Some(B1StrRegionPlan::FatRegion) => {
                    self.run_whole_program_fat_region(work, collected, repr)
                }
                Some(B1StrRegionPlan::HostStrRegion) if !self.plan.fat_str() => (
                    self.run_whole_program_host_str_region(work, collected, repr),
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
            crate::profile::time("thin_lto.b1_tail_call", || {
                run_whole_program_tail_call_opt(
                    self.table,
                    &mut collected.part_pre_abi,
                    &mut collected.extra_pre_abi,
                    repr,
                    has_custom_allocator,
                );
            });
        } else if !collected.extra_pre_abi.is_empty() {
            let _ = crate::opt::tail_call::run_self_tail_calls(
                self.table,
                &mut collected.extra_pre_abi,
                None,
                None,
            );
        }

        // Step 3b-1b: Identity-free array parameters, windowed chunk-slice parameters, and post-SSA
        // SMI `u32` / split `i64` field filtering.
        let mut global_windowed: BTreeMap<JsName, u64> = BTreeMap::new();
        let mut part_array_params: Vec<ArrayParamMaps> = Vec::new();
        if self.opts.is_optimized() && !work.eff_heap.snapshot.byte_views.raw_byte_derefs() {
            if self.miss_mode.is_whole_program() {
                let all_refs =
                    collect_all_pre_abi_refs(&collected.part_pre_abi, &collected.extra_pre_abi);
                let scope: BTreeSet<JsName> = all_refs
                    .keys()
                    .filter(|name| !repr.bodies.contains_key(*name))
                    .cloned()
                    .collect();
                let (id_free, windowed) =
                    crate::analysis::heap::array_identity::compute_partition_array_params(
                        self.table,
                        &all_refs,
                        &scope,
                        Some(&self.plan.pod_flat),
                    );
                work.eff_heap
                    .snapshot
                    .heap
                    .set_identity_free_array_params(id_free);
                global_windowed = windowed;
                if str_region.has_added_items() {
                    work.eff_heap.snapshot.refresh_post_ssa_enum_fields(
                        self.table,
                        &all_refs,
                        Some(&self.plan.enum_repr),
                    );
                }
            } else if !collected.part_pre_abi.is_empty() {
                let compute_one = |entry: &PartitionPreAbi| {
                    let scope: BTreeSet<JsName> = entry.funcs.keys().cloned().collect();
                    crate::analysis::heap::array_identity::compute_partition_array_params(
                        self.table,
                        &entry.funcs,
                        &scope,
                        Some(&self.plan.pod_flat),
                    )
                };
                part_array_params =
                    if collected.part_pre_abi.len() > 1 && crate::par::num_threads() > 1 {
                        crate::par::map(&collected.part_pre_abi, compute_one)
                    } else {
                        collected.part_pre_abi.iter().map(compute_one).collect()
                    };
            }
        }
        if !self.miss_mode.is_whole_program()
            && (!collected.part_pre_abi.is_empty() || !collected.extra_pre_abi.is_empty())
        {
            let all_refs =
                collect_all_pre_abi_refs(&collected.part_pre_abi, &collected.extra_pre_abi);
            work.eff_heap.snapshot.refresh_post_ssa_enum_fields(
                self.table,
                &all_refs,
                Some(&self.plan.enum_repr),
            );
        }

        let passes = PassConfig::from_opts(self.opts);
        let run_flat_i64 = strategy.runs_whole_program(B1Step::FlatI64Array)
            && passes.is_optimized()
            && passes.group_enabled(PassGroup::I64Pair);
        let run_flat_fields =
            strategy.runs_whole_program(B1Step::FlatFields) && passes.is_optimized();
        let (all_refs, post_o_live, flat_fields_live) = if run_flat_i64 || run_flat_fields {
            let all_refs =
                collect_all_pre_abi_refs(&collected.part_pre_abi, &collected.extra_pre_abi);
            let post_o_live = run_flat_i64.then(|| {
                compute_post_o_ir_live_set(
                    self.table,
                    &all_refs,
                    &repr.bodies,
                    &self.live,
                    self.opts,
                )
            });
            let flat_fields_live = run_flat_fields.then(|| {
                crate::plan::flat_fields::compute_flat_fields_live_set(
                    self.table,
                    &all_refs,
                    &repr.bodies,
                    &self.live,
                    self.opts,
                    &work.eff_heap.snapshot.heap,
                )
            });
            (Some(all_refs), post_o_live, flat_fields_live)
        } else {
            (None, None, None)
        };
        let flat_i64_array = if run_flat_i64 {
            crate::profile::time("thin_lto.b1_flat_i64_array", || {
                FlatI64ArrayPlan::analyze(
                    self.table,
                    all_refs.as_ref().expect("computed above"),
                    &repr.bodies,
                    post_o_live.as_ref().expect("computed above"),
                    self.opts,
                )
            })
        } else {
            FlatI64ArrayPlan::default()
        };
        let flat_fields = if run_flat_fields {
            crate::profile::time("thin_lto.b1_flat_fields", || {
                FlatFieldsPlan::analyze_with_heap(
                    self.table,
                    all_refs.as_ref().expect("computed above"),
                    &repr.bodies,
                    flat_fields_live.as_ref().expect("computed above"),
                    self.opts,
                    Some(&self.plan.pod_flat),
                    Some(&flat_i64_array),
                    Some(&work.eff_heap.snapshot.heap),
                )
            })
        } else {
            FlatFieldsPlan::default()
        };

        PostOB1Outputs {
            post_o_witnesses_failed,
            str_region,
            fat_str_opt,
            global_windowed,
            part_array_params,
            flat_i64_array,
            flat_fields,
        }
    }

    fn run_whole_program_utf16_str_plan(
        &mut self,
        work: &mut BuiltMissWork,
        collected: &mut PhaseOCollected,
        repr: &mut ReprOutcome,
    ) {
        crate::profile::time("thin_lto.b1_utf16_str_plan", || {
            let all_refs =
                collect_all_pre_abi_refs(&collected.part_pre_abi, &collected.extra_pre_abi);
            let utf16_plan = crate::analysis::utf16_str::compute_utf16_str_plan(
                self.table,
                &all_refs,
                repr,
                &self.live,
                &work.eff_heap.snapshot.heap,
                self.plan.fat_str(),
                self.opts,
            );
            if utf16_plan.enabled {
                work.eff_heap.snapshot.heap.set_utf16_str_enabled(true);
                if PassConfig::from_opts(self.opts).native_representations() {
                    let mut repr_live = crate::analysis::heap::filter_live_for_repr(
                        self.table,
                        &all_refs,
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
                    let new_repr = crate::plan::native_types::plan_and_commit_post_o(
                        self.table, &all_refs, &repr_live, &repr_cx, repr,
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
                        drop(all_refs);
                        for (name, ssa_func) in new_ssa {
                            let mut inserted = false;
                            for entry in &mut collected.part_pre_abi {
                                if entry.funcs.contains_key(&name) {
                                    entry.funcs.insert(name.clone(), Ok(ssa_func.clone()));
                                    inserted = true;
                                }
                            }
                            if !inserted && collected.extra_pre_abi.contains_key(&name) {
                                collected.extra_pre_abi.insert(name, Ok(ssa_func));
                            }
                        }
                    }
                }
                if work.eff_heap.snapshot.heap.utf16_str_enabled() {
                    let all_refs_stub =
                        collect_all_pre_abi_refs(&collected.part_pre_abi, &collected.extra_pre_abi);
                    crate::analysis::utf16_str::install_utf16_str_stub_bodies(
                        &utf16_plan,
                        &all_refs_stub,
                        &self.live,
                        repr,
                    );
                }
            }
        });
    }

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

        // Step 3b-2: Parallel partition-local `AbiPlan` + `LocalAbiScreener` over immutable `table`.
        let run_abi_flat = passes.flat_abi() && !crate::link::is_chunked(self.opts, self.table);
        let part_abis: Vec<AbiPlan> = if run_abi_flat && !collected.part_pre_abi.is_empty() {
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
                    },
                    &collected.part_pre_abi,
                    self.runner,
                )
            })
        } else {
            (0..collected.part_pre_abi.len())
                .map(|_| AbiPlan::default())
                .collect()
        };

        let post_abi_win_cfg = PostAbiWindowedCfg {
            miss_mode: self.miss_mode,
            opts: self.opts,
            raw_byte_derefs: work.eff_heap.snapshot.byte_views.raw_byte_derefs(),
            pod_flat: &self.plan.pod_flat,
        };
        let (mut rewritten_funcs, miss_groups) = install_and_rewrite_partition_abis(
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
                extra_miss_offered: self.extra_miss_offered,
                extra_pre_abi: collected.extra_pre_abi,
            },
        );

        let mut part_o_witnesses = collected.part_o_witnesses;
        if self.miss_mode.is_whole_program()
            && self.opts.is_optimized()
            && (passes.ssa_gvn() || passes.ssa_range())
        {
            Self::run_whole_program_field_effects_prepass(
                self.table,
                &self.live,
                self.opts,
                self.stats,
                &mut rewritten_funcs,
                &miss_groups,
                &repr.bodies,
                has_custom_allocator,
                &mut post_o.post_o_witnesses_failed,
                &mut part_o_witnesses,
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
        let run_soa = strategy.runs_whole_program(B1Step::SoaPlan)
            && self.miss_mode.passes().is_some_and(|p| p.soa)
            && work.eff_heap.snapshot.heap.native_vec_enabled()
            && passes.soa_vec();
        let soa_plan = Self::plan_whole_program_soa(
            run_soa,
            self.table,
            &mut self.defined,
            &mut self.live,
            self.opts,
            &rewritten_funcs,
            &repr.bodies,
            &work.eff_heap.snapshot.heap,
            &self.plan.pod_flat,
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

        // Step 3d: Persist clean miss partitions atomically to disk cache.
        if let (Some(cache), Some(batch)) = (self.cache, persist_batch) {
            let mut all_known_synth = std::mem::take(&mut self.spliced.hit_synth_names);
            all_known_synth.extend(miss_out.synthesized_names.iter().cloned());
            persist_clean_miss_partitions(
                batch,
                &PersistMissCtx {
                    cache,
                    table: self.table,
                    partitions: self.partitions,
                    miss_indices: &self.spliced.miss_indices,
                    miss_out: &miss_out,
                    part_o_witnesses: &part_o_witnesses,
                    all_known_synth: &all_known_synth,
                },
            );
        }

        let mut final_heap = work.eff_heap.snapshot.heap;
        if post_o.str_region.is_fat_partition() {
            final_heap.set_fat_str(false);
        }
        self.plan.host_str_mode = post_o.str_region.host_str_mode();
        self.plan.byte_views = work.eff_heap.snapshot.byte_views;
        self.plan.heap = final_heap;

        self.spliced.added_items |= miss_out.added_items;
        self.spliced.any_needs_box_sym_non_enum |= miss_out.any_needs_box_sym_non_enum;
        self.spliced.outcomes.extend(miss_out.outcomes);
        self.reachable_mut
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
        rewritten_funcs: &AbiRewrittenFuncMap,
        repr_bodies: &BTreeMap<JsName, crate::plan::native_types::NativeBody>,
        heap: &crate::analysis::heap::HeapPlan,
        pod_flat: &crate::plan::pod_flat::PodFlatPlan,
    ) -> SoaPlan {
        if !enabled {
            return SoaPlan::default();
        }
        let planned = crate::profile::time("thin_lto.b1_soa_plan", || {
            crate::plan::soa_vec::plan_with_pod_flat(
                table,
                rewritten_funcs,
                repr_bodies,
                live,
                opts,
                heap,
                Some(pod_flat),
            )
        });
        for helper in planned.all_helper_names() {
            defined.insert(helper.clone());
            live.insert(helper);
        }
        planned
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "internal whole-program FieldEffects prepass driver over AbiRewritten miss funcs"
    )]
    fn run_whole_program_field_effects_prepass(
        table: &BTreeMap<JsName, LinkItem>,
        live: &BTreeSet<JsName>,
        opts: &Opts,
        stats: &mut ThinLtoAccumulatedStats,
        rewritten_funcs: &mut AbiRewrittenFuncMap,
        miss_groups: &IndexVec<crate::link::partition::GroupIdx, super::ThinLtoMissGroup>,
        repr_bodies: &BTreeMap<JsName, crate::plan::native_types::NativeBody>,
        has_custom_allocator: bool,
        post_o_witnesses_failed: &mut u32,
        part_o_witnesses: &mut BTreeMap<PartIdx, (u32, u32)>,
    ) {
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
        let field_effects = crate::profile::time("thin_lto.b1_field_effects.analyze", || {
            crate::analysis::field_effects::analyze(
                table,
                rewritten_funcs,
                repr_bodies,
                &live_for_fe,
                has_custom_allocator,
            )
        });
        let mut work: Vec<(
            JsName,
            VerifiedFunc<mires_jir_ssa::repr::AbiRewritten>,
            &crate::jir::Interns,
        )> = Vec::new();
        for name in &live_for_fe {
            if repr_bodies.contains_key(name) {
                continue;
            }
            let Some(interns) = table.get(name).and_then(|item| item.jir.interns()) else {
                continue;
            };
            if rewritten_funcs.get(name).is_some_and(Result::is_ok) {
                if let Some(Ok(func)) = rewritten_funcs.remove(name) {
                    work.push((name.clone(), func, interns));
                }
            }
        }
        if work.is_empty() {
            return;
        }
        let witness_enabled = crate::opt::witness::enabled();
        let results = crate::profile::time("thin_lto.b1_field_effects.opt", || {
            crate::par::map_owned(work, |(name, func, interns)| {
                let mut fn_stats = crate::opt::OptStats::default();
                let saved = witness_enabled.then(|| func.clone());
                let outcome = crate::opt::pipeline::optimize_verified_field_effects_prepass(
                    func,
                    &interns.types,
                    interns,
                    opts,
                    None,
                    None,
                    &field_effects,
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
                (name, res, fn_stats)
            })
        });
        for (name, res, fn_stats) in results {
            stats.range_asserts += u64::from(fn_stats.asserts_removed);
            stats.range_comparisons += u64::from(fn_stats.range_comparisons_folded);
            stats.witnesses_recorded += u64::from(fn_stats.witnesses_recorded);
            stats.witnesses_failed += u64::from(fn_stats.witnesses_failed);
            *post_o_witnesses_failed =
                post_o_witnesses_failed.saturating_add(fn_stats.witnesses_failed);
            if fn_stats.witnesses_recorded > 0 || fn_stats.witnesses_failed > 0 {
                if let Some(&part_idx) = item_part.get(&name) {
                    let entry = part_o_witnesses.entry(part_idx).or_insert((0, 0));
                    entry.0 = entry.0.saturating_add(fn_stats.witnesses_recorded);
                    entry.1 = entry.1.saturating_add(fn_stats.witnesses_failed);
                }
            }
            if fn_stats.ast_dce_changed {
                stats.dce_items.insert(name.clone());
            }
            rewritten_funcs.insert(name, res);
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
    fn run_whole_program_post_o_refresh(
        &mut self,
        work: &mut BuiltMissWork,
        collected: &mut PhaseOCollected,
        repr: &mut ReprOutcome,
    ) -> u32 {
        let part_pre_abi = &mut collected.part_pre_abi;
        let extra_pre_abi = &mut collected.extra_pre_abi;
        if self.opts.is_optimized() {
            let mut owner_part_pos: BTreeMap<JsName, usize> = BTreeMap::new();
            let mut all_funcs: PreAbiFuncMap = BTreeMap::new();
            for (pos, entry) in part_pre_abi.iter_mut().enumerate() {
                for (name, res) in std::mem::take(&mut entry.funcs) {
                    owner_part_pos.insert(name.clone(), pos);
                    all_funcs.insert(name, res);
                }
            }
            for (name, res) in std::mem::take(extra_pre_abi) {
                all_funcs.insert(name, res);
            }
            let mut dso_touched = crate::profile::time("thin_lto.b1_dead_static_once", || {
                crate::opt::dead_static_once::run(
                    self.table,
                    &mut all_funcs,
                    &self.live,
                    self.opts,
                    &work.item_index,
                )
            });
            let sym_touched = crate::profile::time("thin_lto.b1_promote_symbol_once", || {
                crate::opt::dead_static_once::promote_pure_symbol_once(
                    self.table,
                    &mut all_funcs,
                    &self.live,
                    self.opts,
                    &work.item_index,
                )
            });
            dso_touched.extend(sym_touched);
            if !dso_touched.is_empty() {
                self.stats.dce_items.extend(dso_touched.iter().cloned());
                repr.touched.extend(dso_touched);
            }
            for (name, res) in all_funcs {
                if let Some(&pos) = owner_part_pos.get(&name) {
                    part_pre_abi[pos].funcs.insert(name, res);
                } else {
                    extra_pre_abi.insert(name, res);
                }
            }
        }

        let mut new_post_o_ssa: Vec<(JsName, VerifiedFunc<PreAbi>)> = Vec::new();
        crate::profile::time("thin_lto.b1_post_o_heap", || {
            let all_refs = collect_all_pre_abi_refs(part_pre_abi, extra_pre_abi);
            if self.plan.str_prov.is_fat_decoupled() {
                let post_prov = crate::analysis::str_provenance::analyze_plan(
                    self.table,
                    &all_refs,
                    &repr.bodies,
                    self.opts.roots(),
                );
                self.plan
                    .str_prov
                    .observe_string_provenance(post_prov.string_provenance_observed());
            }
            let (byte_views, analysis) = Stage2HeapState::compute_from_funcs(
                self.table,
                &all_refs,
                &repr.bodies,
                self.plan,
                self.opts,
            );
            // Mirror monolithic `driver.rs`: when Phase O + `repr.bodies` eliminate raw-allocator
            // fallbacks (e.g. `hashbrown` or `from_iter_in_place` -> `shrink_impl_runtime`) and unlock
            // `native_string_enabled` / `native_vec_enabled`, re-emit `repr.bodies` against the
            // upgraded `HeapPlan` instead of clamping the upgrade back down to stale pre-repr modes.
            if (!repr.bodies.is_empty() || !repr.ssa_bodies.is_empty())
                && work.eff_heap.locked_modes.is_upgraded_by(&analysis.plan)
            {
                let repr_live = crate::analysis::heap::filter_live_for_repr(
                    self.table,
                    &all_refs,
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
                    crate::plan::native_types::plan_and_commit_post_o(
                        self.table, &all_refs, &repr_live, &repr_cx, repr,
                    )
                });
                let (verify_bv, verify_analysis) = Stage2HeapState::compute_from_funcs(
                    self.table,
                    &all_refs,
                    &new_repr.bodies,
                    self.plan,
                    self.opts,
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
                    work.eff_heap.locked_modes = upgraded_modes;
                    work.eff_heap.install_from_funcs(
                        self.table,
                        &all_refs,
                        &repr.bodies,
                        self.plan,
                        verify_bv,
                        verify_analysis,
                    );
                    return;
                }
            }
            work.eff_heap.install_from_funcs(
                self.table,
                &all_refs,
                &repr.bodies,
                self.plan,
                byte_views,
                analysis,
            );
        });
        if !new_post_o_ssa.is_empty() {
            for (name, ssa_func) in new_post_o_ssa {
                let mut inserted = false;
                for entry in part_pre_abi.iter_mut() {
                    if entry.funcs.contains_key(&name) {
                        entry.funcs.insert(name.clone(), Ok(ssa_func.clone()));
                        inserted = true;
                    }
                }
                if !inserted && extra_pre_abi.contains_key(&name) {
                    extra_pre_abi.insert(name, Ok(ssa_func));
                }
            }
        }

        let passes = PassConfig::from_opts(self.opts);
        if !passes.o_group() {
            return 0;
        }

        let mut owner_part_pos: BTreeMap<JsName, usize> = BTreeMap::new();
        let mut all_funcs: PreAbiFuncMap = BTreeMap::new();
        for (pos, entry) in part_pre_abi.iter_mut().enumerate() {
            for (name, res) in std::mem::take(&mut entry.funcs) {
                owner_part_pos.insert(name.clone(), pos);
                all_funcs.insert(name, res);
            }
        }
        for (name, res) in std::mem::take(extra_pre_abi) {
            all_funcs.insert(name, res);
        }

        let mut witnesses_failed = 0u32;
        {
            let mut active_funcs = WithoutReprBodiesMapGuard::new(&mut all_funcs, &repr.bodies);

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
                    self.stats.dce_items.extend(rs_dirty);
                }
            }

            let post_pruned_drops = crate::profile::time("thin_lto.b1_post_prune_drops", || {
                let noop_dyn_drops = crate::opt::devirtualize::WorldClosure::from_cha_targets(
                    self.plan.cha_targets.clone(),
                )
                .noop_dyn_drop_traits(self.table);
                crate::opt::prune_drops::run_with_extra_noops_rcfree_and_dyn_noops(
                    self.table,
                    &mut active_funcs,
                    &work.eff_heap.snapshot.heap,
                    &repr.noop_drop_glues,
                    &repr.committed_rcfree_types,
                    &noop_dyn_drops,
                )
            });
            if !post_pruned_drops.is_empty() {
                self.stats.dce_items.extend(post_pruned_drops);
                if passes.ssa_dce() {
                    let pruned = crate::profile::time("thin_lto.b1_post_prune_invoke", || {
                        crate::opt::prune_invoke::run_checked(
                            self.table,
                            &mut active_funcs,
                            &self.live,
                            self.opts.roots(),
                        )
                    });
                    self.stats.witnesses_recorded += u64::from(pruned.witnesses_recorded);
                    self.stats.witnesses_failed += u64::from(pruned.witnesses_failed);
                    witnesses_failed = pruned.witnesses_failed;
                }
            }

            if self.opts.is_optimized() {
                let memo_out = crate::profile::time("thin_lto.b1_react_memo", || {
                    crate::opt::react_memo::run_with_rcfree(
                        self.table,
                        &mut active_funcs,
                        &self.live,
                        &work.item_index,
                        &work.eff_heap.snapshot.heap,
                        &repr.committed_rcfree_types,
                    )
                });
                self.stats.react_report = memo_out.report;
                if !memo_out.touched.is_empty() {
                    repr.touched.extend(memo_out.touched);
                }
            }
        }

        for (name, res) in all_funcs {
            if let Some(&pos) = owner_part_pos.get(&name) {
                part_pre_abi[pos].funcs.insert(name, res);
            } else {
                extra_pre_abi.insert(name, res);
            }
        }
        witnesses_failed
    }

    fn run_whole_program_fat_region(
        &mut self,
        work: &mut BuiltMissWork,
        collected: &mut PhaseOCollected,
        repr: &mut ReprOutcome,
    ) -> (InstalledStrRegion, FatStrOptCtx) {
        let part_pre_abi = &mut collected.part_pre_abi;
        let extra_pre_abi = &mut collected.extra_pre_abi;
        let mut owner_part_pos: BTreeMap<JsName, usize> = BTreeMap::new();
        let mut all_funcs: PreAbiFuncMap = BTreeMap::new();
        for (pos, entry) in part_pre_abi.iter_mut().enumerate() {
            for (name, res) in std::mem::take(&mut entry.funcs) {
                owner_part_pos.insert(name.clone(), pos);
                all_funcs.insert(name, res);
            }
        }
        for (name, res) in std::mem::take(extra_pre_abi) {
            all_funcs.insert(name, res);
        }

        let fast_direct_bytes = work.eff_heap.snapshot.fast_direct_bytes();
        let region_plan = crate::profile::time("thin_lto.b1_fat_region_plan", || {
            crate::analysis::str_provenance::compute_fat_region(
                self.table,
                &all_funcs,
                &repr.bodies,
                &work.vtable_index,
                self.opts.roots(),
                work.eff_heap.snapshot.heap.native_string_enabled(),
                fast_direct_bytes,
            )
        });

        if let crate::analysis::str_provenance::FatStrRegion::Active(active) = &region_plan {
            if work.eff_heap.snapshot.heap.native_string_enabled() {
                let mut skip_bodies: BTreeSet<JsName> = repr.bodies.keys().cloned().collect();
                skip_bodies.extend(active.fat_only.iter().cloned());
                skip_bodies.extend(active.shared_clones.iter().cloned());
                let fmt_touched = crate::profile::time("thin_lto.b1_fmt_kernel", || {
                    crate::lower::semantic_ops::fmt_kernel::commit_universal_native_string_sites(
                        self.table,
                        &mut all_funcs,
                        &self.live,
                        &skip_bodies,
                        &work.item_index,
                    )
                });
                if !fmt_touched.is_empty() {
                    if PassConfig::from_opts(self.opts).ssa_dce() {
                        let mut active_funcs =
                            WithoutReprBodiesMapGuard::new(&mut all_funcs, &repr.bodies);
                        let pruned = crate::opt::prune_invoke::run_checked(
                            self.table,
                            &mut active_funcs,
                            &self.live,
                            self.opts.roots(),
                        );
                        self.stats.witnesses_recorded += u64::from(pruned.witnesses_recorded);
                        self.stats.witnesses_failed += u64::from(pruned.witnesses_failed);
                    }
                    work.eff_heap.refresh_from_funcs(
                        self.table,
                        &all_funcs,
                        &repr.bodies,
                        self.plan,
                        self.opts,
                    );
                    repr.touched.extend(fmt_touched);
                }
            }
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
        let (str_region, fat_str_opt) =
            crate::profile::time("thin_lto.b1_install_fat_region", || {
                crate::link::compile::fat_region::install_fat_region_and_bodies_no_undo(
                    self.table,
                    &mut fat_env,
                    &mut all_funcs,
                    &mut repr.bodies,
                    &region_plan,
                )
            });

        if str_region.has_added_items() {
            self.spliced.added_items = true;
            self.extra_miss_offered
                .extend(str_region.added_items().cloned());
            self.extra_miss_offered.sort();
            self.extra_miss_offered.dedup();
        }

        for (name, res) in all_funcs {
            if let Some(&pos) = owner_part_pos.get(&name) {
                part_pre_abi[pos].funcs.insert(name, res);
            } else {
                extra_pre_abi.insert(name, res);
            }
        }

        (str_region, fat_str_opt)
    }

    fn run_whole_program_host_str_region(
        &mut self,
        work: &mut BuiltMissWork,
        collected: &PhaseOCollected,
        repr: &mut ReprOutcome,
    ) -> InstalledStrRegion {
        let host_plan = crate::profile::time("thin_lto.b1_host_str_region_plan", || {
            let all_refs =
                collect_all_pre_abi_refs(&collected.part_pre_abi, &collected.extra_pre_abi);
            crate::analysis::host_str_region::compute_host_str_region(
                crate::analysis::host_str_region::HostStrRegionInput {
                    table: self.table,
                    funcs: &all_refs,
                    repr_bodies: &repr.bodies,
                    item_index: &work.item_index,
                    drop_glue: &work.drop_glue_index,
                    native_string_enabled: work.eff_heap.snapshot.heap.native_string_enabled(),
                    native_vec_enabled: work.eff_heap.snapshot.heap.native_vec_enabled(),
                    string_capacity_observed: work
                        .eff_heap
                        .snapshot
                        .heap
                        .string_capacity_observed(),
                },
            )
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
            self.spliced.added_items = true;
            self.extra_miss_offered
                .extend(installed.added_items().cloned());
            self.extra_miss_offered.sort();
            self.extra_miss_offered.dedup();
        }
        installed
    }
}

pub(super) fn run_whole_program_tail_call_opt(
    table: &mut BTreeMap<JsName, LinkItem>,
    part_pre_abi: &mut [PartitionPreAbi],
    extra_pre_abi: &mut PreAbiFuncMap,
    repr: &mut ReprOutcome,
    has_custom_allocator: bool,
) {
    let mut owner_part_pos: BTreeMap<JsName, usize> = BTreeMap::new();
    let mut all_funcs: PreAbiFuncMap = BTreeMap::new();
    for (pos, entry) in part_pre_abi.iter_mut().enumerate() {
        for (name, res) in std::mem::take(&mut entry.funcs) {
            owner_part_pos.insert(name.clone(), pos);
            all_funcs.insert(name, res);
        }
    }
    for (name, res) in std::mem::take(extra_pre_abi) {
        all_funcs.insert(name, res);
    }

    let drop_stats = crate::opt::tail_call::eliminate_recursive_drop_glue(
        table,
        &mut all_funcs,
        &mut repr.bodies,
        None,
        crate::opt::tail_call::DropGlueTcoOptions {
            has_custom_allocator,
            allow_cross_universe: true,
        },
    );
    if !drop_stats.repr_bodies_replaced.is_empty() {
        repr.touched.extend(drop_stats.repr_bodies_replaced);
    }

    {
        let mut active_funcs = WithoutReprBodiesMapGuard::new(&mut all_funcs, &repr.bodies);
        let _ = crate::opt::tail_call::run_self_tail_calls(table, &mut active_funcs, None, None);
    }

    for (name, res) in all_funcs {
        if let Some(&pos) = owner_part_pos.get(&name) {
            part_pre_abi[pos].funcs.insert(name, res);
        } else {
            extra_pre_abi.insert(name, res);
        }
    }
}

struct MissEnumSpecScope<'a> {
    build_list: &'a [JsName],
    miss_offered: &'a [JsName],
    import_names: &'a BTreeSet<JsName>,
    cha_vtable_names: &'a BTreeSet<JsName>,
    cha_target_methods: &'a BTreeSet<JsName>,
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
        for name in scope
            .miss_offered
            .iter()
            .chain(scope.import_names.iter())
            .chain(scope.cha_target_methods.iter())
        {
            if let Some(item) = table.get(name) {
                for dep in &item.refs {
                    if table.get(dep).is_some_and(|it| it.jir.interns().is_some()) {
                        specialize_names.insert(dep.clone());
                    }
                }
            }
        }
        for &idx in scope.miss_indices {
            for dep in &scope.partitions[idx].slice.external_deps {
                if table.get(dep).is_some_and(|it| it.jir.interns().is_some()) {
                    specialize_names.insert(dep.clone());
                }
            }
        }
        if let Some(all_reach) = scope.whole_program_reachable {
            for name in all_reach {
                if table.get(name).is_some_and(|it| it.jir.interns().is_some()) {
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
