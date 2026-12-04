//! Multi-phase lane driver: Phase A (JIR-R build), Phase O, Phase B1/B2 planning, Phase C
//! transactional lowering with retry, and installation into the link item table.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use crate::analysis::arena::ProgramBoundsFacts;
use crate::analysis::byte_views::ByteViewPlan;
use crate::analysis::effects::Summaries as EffectsSummaries;
use crate::analysis::heap::HeapPlan;
use crate::diag::Sink;
use crate::item::{item_map, ItemKind, ItemMap, JsItem, JsName, LinkItem, LinkJir, Linkage};
use crate::jir::decline::{Decline, LowerDecline, OpClass, ProofDecline};
use crate::jir::repr::{Func, OpKind};
use crate::jir::semantic::{
    BodyKind, BodySemantic, CallSemantic, Callee, DefinitionId, DropGlue, ItemId,
    StandardOperation, VtableEntry,
};
use crate::jsast;
use crate::lower::bstr::FatStrOptCtx;
use crate::lower::js::host::{DropGlueIndex, ItemEntry, ItemIndex};
use crate::lower::js::unsize::VtableIndex;
use crate::lower::{lower_item, LowerInput, LoweredItem};
use crate::opt::OptStats;
use crate::opts::{OptimizerPass, Opts};
use crate::plan::abi_flat::AbiPlan;
use crate::plan::enum_repr::EnumReprPlan;
use crate::plan::native_types::{NativeBody, ReprOutcome};
use crate::plan::soa_vec::SoaPlan;

use super::o_group::{merge_o_stats, o_group, o_group_with_cache, OGroupCache};
use super::report::{LaneDisposition, LaneOutcome, LaneRun, OGroup, Passes};

/// Lowers every promoted reachable item in `table` from its JIR-S body, in place.
///
/// Called once per lane pass, immediately after the bodies are decoded and before anything
/// downstream reads the printed text.
///
/// # Three phases
///
/// A whole-program pass needs every item's JIR-R at once, and a per-item pass needs to run after
/// it, so the driver is no longer one loop:
///
/// * **A** builds the [`Func`] of every offered function ([`crate::lower::build_func`]). A `static`
///   and a vtable have no `Func` and skip to C.
/// * **B** plans the flat direct-call ABI over all of them and rewrites callees and callers.
/// * **C** runs [`crate::opt::optimize_with_facts`] over each `Func` and prints it
///   ([`crate::lower::lower_func`]).
///
/// Phase C produces declarations without touching the table, and the whole of it is applied
/// afterwards. That is what makes the **retry** affordable: an item the ABI plan changed that then
/// declines in C would leave its callers printing calls in the old shape, which is a miscompile, so
/// the run restarts from A with an **empty** plan. One retry is a fixed point — the empty plan
/// touches nothing, so nothing it touched can decline.
pub(crate) fn run(
    dcx: &Sink,
    table: &mut BTreeMap<JsName, LinkItem>,
    reachable: &[JsName],
    opts: &Opts,
) -> LaneRun {
    let fault = abi_fault();
    run_with_opts(dcx, table, reachable, opts, fault.as_deref())
}

pub(super) fn run_with_opts(
    dcx: &Sink,
    table: &mut BTreeMap<JsName, LinkItem>,
    reachable: &[JsName],
    opts: &Opts,
    fault: Option<&str>,
) -> LaneRun {
    let _lane_scope = crate::profile::scope("lane.total");
    LaneDriver::new(dcx, table, reachable, opts, fault).execute()
}

/// Owned program-wide indexes and analyses held alongside [`LaneDriver`], borrowable as a [`Ctx`]
/// independently of `table`, `defined`, and `live`.
struct LaneIndexes<'a> {
    opts: &'a Opts,
    items: ItemIndex,
    drop_glue: DropGlueIndex,
    vtables: VtableIndex,
    byte_views: ByteViewPlan,
    heap: HeapPlan,
    plain_box_only: bool,
    fat_str: bool,
    str_prov_string_obs: bool,
    track_panic_unwind: bool,
}

impl<'a> LaneIndexes<'a> {
    fn ctx(&self) -> Ctx<'_> {
        Ctx {
            opts: self.opts,
            items: &self.items,
            drop_glue: &self.drop_glue,
            vtables: &self.vtables,
            byte_views: self.byte_views,
            heap: &self.heap,
            fat_str: self.fat_str,
            track_panic_unwind: self.track_panic_unwind,
        }
    }

    /// Context passed to Phase O (`o_group`): when `fat_str` is active but owned `String`
    /// provenance is unobserved under `js-str=bytes`, run Phase O with `fat_str = false` so
    /// `opt/inline.rs` preserves `NativeString`, `String` drop glue, and `fast_str_op` boundaries
    /// for decoupled native-`String` lowering and fast fat-slice `NativeBody` substitution.
    fn o_group_ctx(&self) -> Ctx<'_> {
        let mut ctx = self.ctx();
        if self.fat_str
            && self.opts.is_optimized()
            && crate::lower::bstr::enabled_for(self.opts)
            && !self.str_prov_string_obs
        {
            ctx.fat_str = false;
        }
        ctx
    }

    fn default_analysis_ctx(&self, default_heap: &'a HeapPlan) -> Ctx<'_> {
        Ctx {
            opts: self.opts,
            items: &self.items,
            drop_glue: &self.drop_glue,
            vtables: &self.vtables,
            byte_views: ByteViewPlan::default(),
            heap: default_heap,
            fat_str: false,
            track_panic_unwind: self.track_panic_unwind,
        }
    }
}

fn clone_jir_shell(jir: &mut LinkJir) -> LinkJir {
    let summary = jir.summary.take();
    let body = jir.body.take();
    let origins = jir.origins.take();
    let shell = jir.clone();
    jir.summary = summary;
    jir.body = body;
    jir.origins = origins;
    shell
}

fn restore_jir_shell(jir: &mut LinkJir, shell: &LinkJir) {
    let summary = jir.summary.take();
    let body = jir.body.take();
    let origins = jir.origins.take();
    *jir = shell.clone();
    jir.summary = summary;
    jir.body = body;
    jir.origins = origins;
}

/// Lightweight O(1)-per-item snapshot of each `LinkItem`'s `Arc<Object>` and `Option<Arc<Interns>>`
/// handles (empty `LinkJir` shells), avoiding full `BTreeMap<JsName, LinkItem>` deep clones for
/// rare Phase A/C retries.
struct JirShellSnapshot {
    shells: Vec<(JsName, LinkJir)>,
}

impl JirShellSnapshot {
    fn capture(table: &mut BTreeMap<JsName, LinkItem>) -> Self {
        let mut shells = Vec::with_capacity(table.len());
        for (name, item) in table.iter_mut() {
            if item.jir.interns().is_some() {
                shells.push((name.clone(), clone_jir_shell(&mut item.jir)));
            }
        }
        Self { shells }
    }

    fn restore(&self, table: &mut BTreeMap<JsName, LinkItem>) {
        for (name, shell) in &self.shells {
            if let Some(item) = table.get_mut(name) {
                restore_jir_shell(&mut item.jir, shell);
            }
        }
    }
}

/// Incremental undo log recording original per-item `origins`, `summary`, `body`, and `js` values
/// displaced while mutating `self.table` in place during Stages 2–4 so a rare Phase C retry
/// restores `self.table` to its exact Stage A pristine state without cloning the table.
#[derive(Default)]
pub(super) struct TableUndoLog {
    origins: BTreeMap<JsName, Option<crate::jir::origin::OriginTable>>,
    summaries: BTreeMap<JsName, Option<crate::jir::summary::ItemSummary>>,
    bodies: BTreeMap<JsName, Option<crate::jir::semantic::Body>>,
    js: BTreeMap<JsName, String>,
}

impl TableUndoLog {
    pub(super) fn record_origins(
        &mut self,
        name: &JsName,
        prev: Option<crate::jir::origin::OriginTable>,
    ) {
        self.origins.entry(name.clone()).or_insert(prev);
    }

    pub(super) fn record_summary(
        &mut self,
        name: &JsName,
        prev: Option<crate::jir::summary::ItemSummary>,
    ) {
        self.summaries.entry(name.clone()).or_insert(prev);
    }

    fn record_body(&mut self, name: &JsName, prev: Option<crate::jir::semantic::Body>) {
        self.bodies.entry(name.clone()).or_insert(prev);
    }

    fn record_js(&mut self, name: &JsName, prev: String) {
        self.js.entry(name.clone()).or_insert(prev);
    }

    fn restore(&mut self, table: &mut BTreeMap<JsName, LinkItem>) {
        for (name, prev) in std::mem::take(&mut self.origins) {
            if let Some(item) = table.get_mut(&name) {
                item.jir.origins = prev;
            }
        }
        for (name, prev) in std::mem::take(&mut self.summaries) {
            if let Some(item) = table.get_mut(&name) {
                item.jir.summary = prev;
            }
        }
        for (name, prev) in std::mem::take(&mut self.bodies) {
            if let Some(item) = table.get_mut(&name) {
                item.jir.body = prev;
            }
        }
        for (name, prev) in std::mem::take(&mut self.js) {
            if let Some(item) = table.get_mut(&name) {
                item.js = prev;
            }
        }
    }
}

/// Outputs of Phase A (enum specialization and initial JIR-R build).
struct StageA {
    unspec_shells: Option<JirShellSnapshot>,
    enum_body_undo: Vec<(JsName, crate::jir::semantic::Body)>,
    enum_excluded: BTreeSet<rcgjs_object::jir::semantic::TypeId>,
    enum_plan: EnumReprPlan,
    pristine_shells: Option<JirShellSnapshot>,
}

/// Installed region-scoped `fat_str` partition (`fat_items` lowered with `fat_str = true`,
/// remaining items lowered with `fat_str = false`).
#[derive(Default)]
struct InstalledFatRegion {
    enabled: bool,
    fat_items: BTreeSet<JsName>,
    added_items: BTreeSet<JsName>,
    added_item_ids: Vec<ItemId>,
    fat_call_retargets: crate::lower::CallRetargets,
    bstr_call_retargets: crate::lower::CallRetargets,
    fat_vtables: Option<VtableIndex>,
    abi_excluded_ids: BTreeSet<ItemId>,
}

impl InstalledFatRegion {
    fn is_fat(&self, name: &JsName, default_fat_str: bool, plan: Option<&AbiPlan>) -> bool {
        if !self.enabled {
            return default_fat_str;
        }
        if self.fat_items.contains(name) {
            return true;
        }
        plan.and_then(|p| p.clones().get(name))
            .is_some_and(|src| self.fat_items.contains(src))
    }

    fn vtables_for<'a>(
        &'a self,
        is_fat: bool,
        default_vtables: &'a VtableIndex,
    ) -> &'a VtableIndex {
        if self.enabled && is_fat {
            self.fat_vtables.as_ref().unwrap_or(default_vtables)
        } else {
            default_vtables
        }
    }

    fn merged_retargets(
        &self,
        is_fat: bool,
        plan_retargets: &crate::lower::CallRetargets,
    ) -> Option<crate::lower::CallRetargets> {
        if !self.enabled {
            return None;
        }
        let base = if is_fat {
            &self.fat_call_retargets
        } else {
            &self.bstr_call_retargets
        };
        if base.is_empty() {
            return None;
        }
        let mut merged = base.clone();
        for (&id, target) in plan_retargets {
            merged.insert(id, target.clone());
        }
        Some(merged)
    }
}

/// Outputs of pre-representation Phase O, Phase B1 native types, and post-representation Phase O.
struct StageB1 {
    funcs: BTreeMap<JsName, Result<Func, Decline>>,
    table_undo: TableUndoLog,
    o_stats: OGroup,
    effects: Option<EffectsSummaries>,
    o_range_asserts: u64,
    o_range_comparisons: u64,
    repr_ran: bool,
    repr: ReprOutcome,
    pre_repr_native_string: bool,
    pre_repr_native_vec: bool,
    fat_str_opt: FatStrOptCtx,
    fat_region: InstalledFatRegion,
}

/// Outputs of Phase B2 physical ABI planning and pricing.
struct StageB2 {
    plan: AbiPlan,
    abi_clone_names: BTreeSet<JsName>,
}

/// Synthetic item names prepared before transactional Phase C lowering.
struct SyntheticNames {
    bstr_const_items: Vec<LinkItem>,
    bigint_names: Option<crate::lower::bigint::BigIntNames>,
}

/// Final Phase C lowering outputs passed to outcome commitment.
struct LoweringResult {
    lowered: Vec<Lowered>,
    final_soa_plan: Arc<SoaPlan>,
    plan_retries: u32,
}

/// Orchestrates all stages of one lane pass over `table`.
struct LaneDriver<'a> {
    dcx: &'a Sink,
    table: &'a mut BTreeMap<JsName, LinkItem>,
    reachable: &'a [JsName],
    opts: &'a Opts,
    fault: Option<&'a str>,
    defined: BTreeSet<JsName>,
    live: BTreeSet<JsName>,
    indexes: LaneIndexes<'a>,
    original_names: Vec<JsName>,
    names: Vec<JsName>,
}

impl<'a> LaneDriver<'a> {
    fn new(
        dcx: &'a Sink,
        table: &'a mut BTreeMap<JsName, LinkItem>,
        reachable: &'a [JsName],
        opts: &'a Opts,
        fault: Option<&'a str>,
    ) -> Self {
        // The names the reachability walk can follow, taken before any item is replaced. Cloned
        // rather than borrowed because the loop below holds `&mut` on one item of the same table.
        let defined: BTreeSet<JsName> = table.keys().cloned().collect();
        // What the walk has already decoded, ordered and will print. A lowering may reference any of
        // it, whether or not the baseline did; see `apply`.
        let live: BTreeSet<JsName> = reachable.iter().cloned().collect();
        // Every item of the program by its semantic identity: what the host lowering resolves a
        // closure body's name and arity through (`lower/js/host.rs`).
        let (items, drop_glue) = item_index(table);
        let vtables = vtable_index(table);
        let original_names = offered(table, reachable, opts);
        let names = original_names.clone();
        Self {
            dcx,
            table,
            reachable,
            opts,
            fault,
            defined,
            live,
            indexes: LaneIndexes {
                opts,
                items,
                drop_glue,
                vtables,
                byte_views: ByteViewPlan::default(),
                heap: HeapPlan::default(),
                plain_box_only: false,
                fat_str: false,
                str_prov_string_obs: false,
                track_panic_unwind: false,
            },
            original_names,
            names,
        }
    }

    fn execute(mut self) -> LaneRun {
        let (mut stage_a, initial_funcs) = self.specialize_enums_and_build_a();
        self.indexes.track_panic_unwind =
            crate::opt::prune_invoke::program_uses_js_panic_error(self.table, &initial_funcs);
        let mut stage_b1 = self.run_pre_repr_o_and_b1(&stage_a, initial_funcs);
        let mut stage_b2 = self.plan_and_price_abi(&mut stage_b1);
        let synth = self.prepare_synthetic_names(
            &stage_b2.plan,
            &stage_b1.repr,
            stage_b1.fat_region.enabled,
            &mut stage_b1.table_undo,
        );
        let mut result = self.lower_with_retry(&mut stage_a, &mut stage_b1, &mut stage_b2, &synth);
        // Remove any tentative ABI or fat-region clones that did not lower `Ok` so downstream
        // passes (`hoist_consts`, `commit_outcomes`) see the exact same `self.table` entries as
        // staging clones in a scratch table and copying them in only on `Ok`.
        if !stage_b2.abi_clone_names.is_empty() || !stage_b1.fat_region.added_items.is_empty() {
            let lowered_ok: BTreeSet<&JsName> = result
                .lowered
                .iter()
                .filter_map(|(name, res, _, _)| res.is_ok().then_some(name))
                .collect();
            for name in stage_b2
                .abi_clone_names
                .iter()
                .chain(stage_b1.fat_region.added_items.iter())
            {
                if !lowered_ok.contains(name) {
                    self.table.remove(name);
                }
            }
        }
        let added_items = self.install_synthesized_items(
            &mut result.lowered,
            &stage_b2.plan,
            &stage_a.enum_plan,
            &stage_b2.abi_clone_names,
            &stage_b1.fat_region,
            &stage_b1.repr.synth_consts,
            synth,
        );
        self.commit_outcomes(result, &stage_b1, &stage_b2, added_items)
    }

    fn install_enum_sentinels(&mut self, enum_plan: &EnumReprPlan) {
        for sentinel in enum_plan.sentinel_items() {
            self.defined.insert(sentinel.name.clone());
            self.live.insert(sentinel.name.clone());
            self.table.insert(sentinel.name.clone(), sentinel);
        }
    }

    fn run_o_if_enabled(
        &mut self,
        funcs: &mut BTreeMap<JsName, Result<Func, Decline>>,
        undo: Option<&mut TableUndoLog>,
    ) -> (OGroup, Option<OGroupCache>) {
        if self.opts.analyzes(OptimizerPass::AstDce) {
            let ctx = self.indexes.o_group_ctx();
            o_group(self.table, funcs, &ctx, &self.live, undo)
        } else {
            (OGroup::default(), None)
        }
    }

    /// Stage 1: specialize enums (when `opts.is_optimized()`), build initial JIR-R `Func`s, retry
    /// enum exclusions on Phase A declines, and initialize byte-view / heap analyses.
    fn specialize_enums_and_build_a(
        &mut self,
    ) -> (StageA, BTreeMap<JsName, Result<Func, Decline>>) {
        // Link-time whole-program enum specialization (`EnumRepr::NullNiche` and `EnumRepr::IntTag`)
        // runs BEFORE Phase A `build_funcs` when optimizing so SSA cell boxing, `SetDiscriminant`,
        // `needs_clone`, `fresh_container`, and `PointerForm::Thin -> Slot` all observe one
        // consistent `TypeTable`. Skipped completely under `Off`.
        let mut enum_excluded: BTreeSet<rcgjs_object::jir::semantic::TypeId> = BTreeSet::new();
        let allow_enum_repr = !crate::lower::js::pass_disabled("enum_repr");
        let unspec_shells = crate::profile::time("lane.A.clone_unspec", || {
            (self.opts.is_optimized() && allow_enum_repr)
                .then(|| JirShellSnapshot::capture(self.table))
        });
        let mut enum_body_undo: Vec<(JsName, crate::jir::semantic::Body)> = Vec::new();
        let mut enum_plan = if allow_enum_repr {
            crate::profile::time("lane.A.enum_repr", || {
                crate::plan::enum_repr::specialize_table_with_body_undo(
                    self.table,
                    self.reachable,
                    &self.original_names,
                    &enum_excluded,
                    self.opts,
                    unspec_shells.is_some().then_some(&mut enum_body_undo),
                )
            })
        } else {
            EnumReprPlan::default()
        };
        self.install_enum_sentinels(&enum_plan);

        // Phase A, once: the plan is made over the same Funcs the first pass rewrites, and a retry
        // rebuilds them because the rewrite consumed them.
        let default_heap = HeapPlan::default();
        let mut pristine_funcs = {
            let _scope = crate::profile::scope("lane.A.build_funcs");
            let ctx = self.indexes.default_analysis_ctx(&default_heap);
            build_funcs(self.table, &self.original_names, &ctx)
        };
        if !enum_plan.is_empty() {
            let declined_a: Vec<JsName> = pristine_funcs
                .iter()
                .filter_map(|(n, res)| res.is_err().then_some(n.clone()))
                .collect();
            if !declined_a.is_empty() {
                if let Some(unspec) = &unspec_shells {
                    let prev_len = enum_excluded.len();
                    let spec_shells = JirShellSnapshot::capture(self.table);
                    let removed_sentinel = enum_plan
                        .sentinel_none
                        .as_ref()
                        .and_then(|s| self.table.remove(s));
                    unspec.restore(self.table);
                    crate::plan::enum_repr::collect_item_signature_types(
                        self.table,
                        &declined_a,
                        &mut enum_excluded,
                    );
                    if enum_excluded.len() > prev_len {
                        if let Some(old_sentinel) = &enum_plan.sentinel_none {
                            self.defined.remove(old_sentinel);
                            self.live.remove(old_sentinel);
                        }
                        for (name, body) in enum_body_undo.drain(..) {
                            if let Some(item) = self.table.get_mut(&name) {
                                item.jir.body = Some(body);
                            }
                        }
                        enum_plan = crate::plan::enum_repr::specialize_table_with_body_undo(
                            self.table,
                            self.reachable,
                            &self.original_names,
                            &enum_excluded,
                            self.opts,
                            Some(&mut enum_body_undo),
                        );
                        self.install_enum_sentinels(&enum_plan);
                        let ctx = self.indexes.default_analysis_ctx(&default_heap);
                        pristine_funcs = build_funcs(self.table, &self.original_names, &ctx);
                    } else {
                        spec_shells.restore(self.table);
                        if let Some(sentinel) = removed_sentinel {
                            self.table.insert(sentinel.name.clone(), sentinel);
                        }
                    }
                }
            }
        }
        crate::opt::type_id_fold::fold_const_type_id_branches(
            self.table,
            &self.live,
            &mut pristine_funcs,
        );
        if self.opts.is_optimized() {
            fold_unused_custom_panic_hook(self.table, &self.live, &mut pristine_funcs);
        }
        let empty_native_bodies = BTreeMap::new();
        let str_prov = crate::profile::time("lane.A.str_prov", || {
            crate::analysis::str_provenance::analyze_plan(
                self.table,
                &pristine_funcs,
                &empty_native_bodies,
                &self.opts.roots,
            )
        });
        self.indexes.fat_str = str_prov.fat_str;
        self.indexes.str_prov_string_obs = str_prov.string_provenance_observed;
        let (byte_views, heap, plain_box_only) = crate::profile::time("lane.A.heap", || {
            refresh_heap_analyses(
                self.table,
                &pristine_funcs,
                &empty_native_bodies,
                self.opts,
                &enum_plan,
                self.indexes.fat_str,
                self.indexes.str_prov_string_obs,
            )
        });
        self.indexes.byte_views = byte_views;
        self.indexes.heap = heap;
        self.indexes.plain_box_only = plain_box_only;
        // Effects-summary coverage (phase 5, W5b): analysis only, stderr only, computed on demand.
        if std::env::var("RCGJS_SUMMARY_REPORT").is_ok_and(|value| value == "1") {
            crate::analysis::effects::print_report(self.table, &pristine_funcs);
        }
        let pristine_shells = crate::profile::time("lane.A.clone_pristine", || {
            self.opts
                .is_optimized()
                .then(|| JirShellSnapshot::capture(self.table))
        });
        (
            StageA {
                unspec_shells,
                enum_body_undo,
                enum_excluded,
                enum_plan,
                pristine_shells,
            },
            pristine_funcs,
        )
    }

    /// Stage 2: run pre-repr Phase O, Phase B1 native container planning, drop-glue pruning,
    /// post-repr Phase O, and universal `NativeString` format-kernel commitment.
    #[allow(
        clippy::too_many_lines,
        reason = "stage 2 sequences O-group, native container planning, region partitioning, and fmt kernel"
    )]
    fn run_pre_repr_o_and_b1(
        &mut self,
        stage_a: &StageA,
        mut funcs: BTreeMap<JsName, Result<Func, Decline>>,
    ) -> StageB1 {
        let mut table_undo = TableUndoLog::default();
        let empty_native_bodies = BTreeMap::new();
        let (mut o_stats, mut o_cache) = crate::profile::time("lane.O", || {
            self.run_o_if_enabled(
                &mut funcs,
                self.opts.is_optimized().then_some(&mut table_undo),
            )
        });
        if self.indexes.fat_str && !self.indexes.str_prov_string_obs {
            let post_prov = crate::analysis::str_provenance::analyze_plan(
                self.table,
                &funcs,
                &empty_native_bodies,
                &self.opts.roots,
            );
            self.indexes.str_prov_string_obs |= post_prov.string_provenance_observed;
        }
        let (byte_views, heap, plain_box_only) =
            crate::profile::time("lane.B1.heap_pre_repr", || {
                refresh_heap_analyses(
                    self.table,
                    &funcs,
                    &empty_native_bodies,
                    self.opts,
                    &stage_a.enum_plan,
                    self.indexes.fat_str,
                    self.indexes.str_prov_string_obs,
                )
            });
        self.indexes.byte_views = byte_views;
        self.indexes.heap = heap;
        self.indexes.plain_box_only = plain_box_only;
        let mut pre_repr_native_string = self.indexes.heap.native_string_enabled;
        let mut pre_repr_native_vec = self.indexes.heap.native_vec_enabled;

        // Phase B1: whole-type native container lowering (`Box<T, Global>` drop-glue elision and
        // order-unobserved `BTreeMap<K, V, Global>` -> JS `Map`).
        let repr_ran = self.opts.analyzes(OptimizerPass::NativeRepresentations);
        let mut repr = if repr_ran {
            let repr_live = crate::analysis::heap::filter_live_for_repr(
                self.table,
                &funcs,
                &self.live,
                self.opts,
                &self.indexes.heap,
            );
            let repr_cx = crate::plan::native_types::ReprCx {
                opts: self.opts,
                drop_glue: &self.indexes.drop_glue,
                heap: &self.indexes.heap,
            };
            crate::profile::time("lane.B1.native_types", || {
                crate::plan::native_types::plan_and_commit(self.table, &funcs, &repr_live, &repr_cx)
            })
        } else {
            ReprOutcome::default()
        };
        if self.opts.analyzes(OptimizerPass::AstDce) {
            let pruned_drops = crate::profile::time("lane.B1.prune_drops", || {
                crate::opt::prune_drops::run(self.table, &mut funcs, &self.indexes.heap)
            });
            if let Some(cache) = o_cache.as_mut() {
                cache.mark_dirty(pruned_drops);
            }
            let mut excluded: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::new();
            for name in repr.bodies.keys() {
                if let Some(entry) = funcs.remove(name) {
                    excluded.insert(name.clone(), entry);
                }
            }
            let ctx = self.indexes.o_group_ctx();
            let post_o = crate::profile::time("lane.O.post_repr", || {
                o_group_with_cache(
                    self.table,
                    &mut funcs,
                    &ctx,
                    &self.live,
                    true,
                    &mut o_cache,
                    self.opts.is_optimized().then_some(&mut table_undo),
                )
            });
            merge_o_stats(&mut o_stats, post_o);
            let post_pruned_drops =
                crate::opt::prune_drops::run(self.table, &mut funcs, &self.indexes.heap);
            if !post_pruned_drops.is_empty() && crate::opt::pipeline::OPass::Dce.enabled() {
                let pruned = crate::profile::time("lane.B1.post_prune_invoke", || {
                    crate::opt::prune_invoke::run_checked(
                        self.table,
                        &mut funcs,
                        &self.live,
                        &self.opts.roots,
                    )
                });
                o_stats.witnesses_recorded += pruned.witnesses_recorded;
                o_stats.witnesses_failed += pruned.witnesses_failed;
            }
            funcs.extend(excluded);
        }
        if self.indexes.fat_str && !self.indexes.str_prov_string_obs {
            let post_prov = crate::analysis::str_provenance::analyze_plan(
                self.table,
                &funcs,
                &repr.bodies,
                &self.opts.roots,
            );
            self.indexes.str_prov_string_obs |= post_prov.string_provenance_observed;
        }
        let pre_refresh_heap = self.indexes.heap.clone();
        if repr_ran && (!pre_repr_native_string || !pre_repr_native_vec) {
            // Post-repr Phase O (`allow_std_post_repr = true`) can inline and prune cold stdlib
            // fallback paths (e.g. `from_iter_in_place` -> `needs_realloc() == false` ->
            // `Global::shrink_impl_runtime`), unlocking `native_string_enabled` /
            // `native_vec_enabled`. Re-emit `repr.bodies` against the upgraded `HeapPlan` when
            // that happens so native bodies and lowered items stay in lockstep instead of clamping
            // the post-O upgrade back down to the stale pre-repr flags.
            let (_, post_o_heap, _) = crate::profile::time("lane.B1.heap_post_o_check", || {
                refresh_heap_analyses(
                    self.table,
                    &funcs,
                    &repr.bodies,
                    self.opts,
                    &stage_a.enum_plan,
                    self.indexes.fat_str,
                    self.indexes.str_prov_string_obs,
                )
            });
            let upgraded = (post_o_heap.native_string_enabled && !pre_repr_native_string)
                || (post_o_heap.native_vec_enabled && !pre_repr_native_vec);
            if upgraded {
                let repr_live = crate::analysis::heap::filter_live_for_repr(
                    self.table,
                    &funcs,
                    &self.live,
                    self.opts,
                    &post_o_heap,
                );
                let repr_cx = crate::plan::native_types::ReprCx {
                    opts: self.opts,
                    drop_glue: &self.indexes.drop_glue,
                    heap: &post_o_heap,
                };
                let new_repr = crate::profile::time("lane.B1.native_types.post_o", || {
                    crate::plan::native_types::plan_and_commit(
                        self.table, &funcs, &repr_live, &repr_cx,
                    )
                });
                let (_, verify_heap, _) = refresh_heap_analyses(
                    self.table,
                    &funcs,
                    &new_repr.bodies,
                    self.opts,
                    &stage_a.enum_plan,
                    self.indexes.fat_str,
                    self.indexes.str_prov_string_obs,
                );
                if verify_heap.native_string_enabled == post_o_heap.native_string_enabled
                    && verify_heap.native_vec_enabled == post_o_heap.native_vec_enabled
                {
                    repr = new_repr;
                    pre_repr_native_string = post_o_heap.native_string_enabled;
                    pre_repr_native_vec = post_o_heap.native_vec_enabled;
                }
            }
        }
        crate::profile::time("lane.B1.heap_post_repr", || {
            self.refresh_heap_post_repr(
                &funcs,
                &repr.bodies,
                &stage_a.enum_plan,
                pre_repr_native_string,
                pre_repr_native_vec,
            );
        });
        if self.opts.analyzes(OptimizerPass::AstDce) && self.indexes.heap != pre_refresh_heap {
            let excluded = remove_repr_bodies(&mut funcs, &repr.bodies);
            let refreshed_drops =
                crate::opt::prune_drops::run(self.table, &mut funcs, &self.indexes.heap);
            if !refreshed_drops.is_empty() && crate::opt::pipeline::OPass::Dce.enabled() {
                let pruned = crate::profile::time("lane.B1.refreshed_prune_invoke", || {
                    crate::opt::prune_invoke::run_checked(
                        self.table,
                        &mut funcs,
                        &self.live,
                        &self.opts.roots,
                    )
                });
                o_stats.witnesses_recorded += pruned.witnesses_recorded;
                o_stats.witnesses_failed += pruned.witnesses_failed;
            }
            funcs.extend(excluded);
        }

        let fast_direct_bytes = self.indexes.heap.typed_heap_enabled
            && !self.indexes.heap.non_rc_raw_alloc_reachable
            && !self.indexes.byte_views.raw_byte_derefs;
        let region_plan = if self.indexes.fat_str
            && self.opts.is_optimized()
            && crate::lower::bstr::enabled_for(self.opts)
            && !crate::lower::js::pass_disabled("bstr_opt")
        {
            crate::profile::time("lane.B1.fat_region_plan", || {
                crate::analysis::str_provenance::compute_fat_region(
                    self.table,
                    &funcs,
                    &repr.bodies,
                    &self.indexes.vtables,
                    &self.opts.roots,
                    self.indexes.heap.native_string_enabled,
                    fast_direct_bytes,
                )
            })
        } else {
            crate::analysis::str_provenance::FatStrRegion::default()
        };

        // Universal `NativeString` call-site format kernel (`format!`/`write!`/`writeln!`): runs
        // once `heap.native_string_enabled` is finalized after post-repr inlining and before
        // `abi_flat` and Phase C, so helper functions containing `format!`/`write!` remain
        // baseline during inlining and every proven site lowers inline to `{ s, cap }` / `out.s +=`.
        // Under whole-program `fat_str = true`, skipped; under region-scoped `fat_str`, runs on
        // all non-fat (`!R`) functions while skipping `R` functions.
        if self.opts.is_optimized()
            && self.indexes.heap.native_string_enabled
            && (!self.indexes.fat_str || region_plan.enabled)
        {
            let mut skip_bodies: BTreeSet<JsName> = repr.bodies.keys().cloned().collect();
            if region_plan.enabled {
                skip_bodies.extend(region_plan.fat_only.iter().cloned());
                skip_bodies.extend(region_plan.shared_clones.iter().cloned());
            }
            let fmt_touched = crate::profile::time("lane.B1.fmt_kernel", || {
                crate::lower::semantic_ops::fmt_kernel::commit_universal_native_string_sites(
                    self.table,
                    &mut funcs,
                    &self.live,
                    &skip_bodies,
                    &self.indexes.items,
                )
            });
            if !fmt_touched.is_empty() {
                if self.opts.analyzes(OptimizerPass::AstDce)
                    && crate::opt::pipeline::OPass::Dce.enabled()
                {
                    let excluded = remove_repr_bodies(&mut funcs, &repr.bodies);
                    let pruned = crate::profile::time("lane.B1.fmt_prune_invoke", || {
                        crate::opt::prune_invoke::run_checked(
                            self.table,
                            &mut funcs,
                            &self.live,
                            &self.opts.roots,
                        )
                    });
                    o_stats.witnesses_recorded += pruned.witnesses_recorded;
                    o_stats.witnesses_failed += pruned.witnesses_failed;
                    funcs.extend(excluded);
                }
                // Eliminating MIR-inlined `Arguments` (`&raw const *s as NonNull<()>`) can
                // remove the last raw-pointer erasure of `String` / formatted types from
                // `heap.boxed_defs`; refresh before Phase B2/C.
                self.refresh_heap_post_repr(
                    &funcs,
                    &repr.bodies,
                    &stage_a.enum_plan,
                    pre_repr_native_string,
                    pre_repr_native_vec,
                );
                repr.touched.extend(fmt_touched);
            }
        }

        let (fat_region, fat_str_opt) = crate::profile::time("lane.B1.install_fat_region", || {
            self.install_fat_region_and_bodies(
                &mut funcs,
                &mut repr.bodies,
                &region_plan,
                self.opts.is_optimized().then_some(&mut table_undo),
            )
        });
        let (effects, o_range_asserts, o_range_comparisons) =
            o_cache.map_or((None, 0, 0), |cache| {
                let (summaries, asserts, comps) = cache.into_effects_and_range();
                (Some(summaries), asserts, comps)
            });

        StageB1 {
            funcs,
            table_undo,
            o_stats,
            effects,
            o_range_asserts,
            o_range_comparisons,
            repr_ran,
            repr,
            pre_repr_native_string,
            pre_repr_native_vec,
            fat_str_opt,
            fat_region,
        }
    }

    #[allow(
        clippy::too_many_lines,
        reason = "region cloning, vtable remapping, entry adapters, and fast fat-slice bridges"
    )]
    fn install_fat_region_and_bodies(
        &mut self,
        funcs: &mut BTreeMap<JsName, Result<Func, Decline>>,
        repr_bodies: &mut BTreeMap<JsName, NativeBody>,
        region_plan: &crate::analysis::str_provenance::FatStrRegion,
        mut table_undo: Option<&mut TableUndoLog>,
    ) -> (InstalledFatRegion, FatStrOptCtx) {
        if !self.indexes.fat_str
            || !self.opts.is_optimized()
            || !crate::lower::bstr::enabled_for(self.opts)
            || crate::lower::js::pass_disabled("bstr_opt")
        {
            return (InstalledFatRegion::default(), FatStrOptCtx::default());
        }
        let mut installed = InstalledFatRegion::default();
        let mut opt_ctx = FatStrOptCtx::default();
        let mut next_hash: u64 = 1;

        // 0. If region-scoped `fat_str` is enabled, install `$fstr` clones for shared downward
        //    callees, clone shared `&str`-carrying vtables, install `$b2f` entry adapters, and
        //    retarget `R` calls/drops to the `$fstr` clones.
        if region_plan.enabled {
            installed.enabled = true;
            installed
                .fat_items
                .extend(region_plan.fat_only.iter().cloned());
            installed
                .fat_items
                .extend(region_plan.fat_statics.iter().cloned());
            installed
                .fat_items
                .extend(region_plan.fat_only_vtables.iter().cloned());

            // Allocate unique `$fstr` clone names and synthetic `ItemId`s (`crate_id = u64::MAX - 2`).
            let mut clone_name_map: BTreeMap<JsName, (JsName, ItemId)> = BTreeMap::new();
            let mut orig_id_to_clone: BTreeMap<ItemId, (JsName, ItemId)> = BTreeMap::new();
            for orig_name in &region_plan.shared_clones {
                let Some(orig_item) = self.table.get(orig_name).cloned() else {
                    continue;
                };
                let Some(Ok(orig_func)) = funcs.get(orig_name).cloned() else {
                    continue;
                };
                let mut clone_name = JsName::new(format!("{}$fstr", orig_name.as_str()));
                while self.table.contains_key(&clone_name) || self.defined.contains(&clone_name) {
                    next_hash += 1;
                    clone_name = JsName::new(format!("{}$fstr{next_hash}", orig_name.as_str()));
                }
                let synth_id = loop {
                    let id = ItemId {
                        definition: DefinitionId {
                            crate_id: u64::MAX - 2,
                            local_hash: next_hash,
                        },
                        instantiation: 0,
                    };
                    next_hash += 1;
                    if !self.indexes.items.contains_key(&id) {
                        break id;
                    }
                };
                let orig_id = orig_func.item;
                let mut cloned_item =
                    crate::plan::native_types::clone_link_item(orig_item, &clone_name);
                if let Some(body) = cloned_item.jir.body.as_mut() {
                    body.item = synth_id;
                }
                if let Some(summary) = cloned_item.jir.summary.as_mut() {
                    summary.key.item = Some(synth_id);
                }
                let mut cloned_func = orig_func;
                cloned_func.item = synth_id;
                if let Some(orig_entry) = self.indexes.items.get(&orig_id).cloned() {
                    let mut entry = orig_entry;
                    entry.name = clone_name.as_str().to_owned();
                    self.indexes.items.insert(synth_id, entry);
                    installed.added_item_ids.push(synth_id);
                }
                self.table.insert(clone_name.clone(), cloned_item);
                funcs.insert(clone_name.clone(), Ok(cloned_func));
                installed.fat_items.insert(clone_name.clone());
                installed.added_items.insert(clone_name.clone());
                installed
                    .fat_call_retargets
                    .insert(synth_id, clone_name.clone());
                opt_ctx.vtable_remaps.insert(
                    orig_name.as_str().to_owned(),
                    clone_name.as_str().to_owned(),
                );
                clone_name_map.insert(orig_name.clone(), (clone_name.clone(), synth_id));
                orig_id_to_clone.insert(orig_id, (clone_name, synth_id));
            }

            // Allocate `$fstr` clones for shared `&str`-carrying vtables.
            let mut vtable_clone_names: BTreeMap<JsName, JsName> = BTreeMap::new();
            for vt_name in &region_plan.shared_vtables {
                let mut clone_vt = JsName::new(format!("{}$fstr", vt_name.as_str()));
                while self.table.contains_key(&clone_vt) || self.defined.contains(&clone_vt) {
                    next_hash += 1;
                    clone_vt = JsName::new(format!("{}$fstr{next_hash}", vt_name.as_str()));
                }
                vtable_clone_names.insert(vt_name.clone(), clone_vt.clone());
                opt_ctx
                    .vtable_remaps
                    .insert(vt_name.as_str().to_owned(), clone_vt.as_str().to_owned());
            }

            let remap_vtable_item = |vt_item: &mut LinkItem| {
                let Some(orig_interns) = vt_item.jir.interns().cloned() else {
                    return;
                };
                let mut new_interns = orig_interns;
                let mut changed = false;
                if let Some(body) = vt_item.jir.body.as_mut() {
                    if let BodyKind::Vtable { entries, .. } = &mut body.kind {
                        for entry in entries {
                            match entry {
                                VtableEntry::Method(d) | VtableEntry::Drop(Some(d)) => {
                                    if let Some(mname) =
                                        new_interns.str(d.link_name).map(str::to_owned)
                                    {
                                        let key = JsName::new(mname);
                                        if let Some((clone_n, clone_id)) = clone_name_map.get(&key)
                                        {
                                            d.item = *clone_id;
                                            d.link_name = new_interns.intern_str(clone_n.as_str());
                                            changed = true;
                                        }
                                    }
                                }
                                VtableEntry::TraitVPtr(sv) => {
                                    if let Some(sname) = new_interns.str(*sv).map(str::to_owned) {
                                        let key = JsName::new(sname);
                                        if let Some(clone_sv) = vtable_clone_names.get(&key) {
                                            *sv = new_interns.intern_str(clone_sv.as_str());
                                            changed = true;
                                        }
                                    }
                                }
                                _ => {}
                            }
                        }
                    }
                }
                if changed {
                    vt_item.jir.use_shared_interns(Arc::new(new_interns));
                }
            };

            // Remap `fat_only_vtables` in place in `self.table`.
            for vt_name in &region_plan.fat_only_vtables {
                if let Some(vt_item) = self.table.get_mut(vt_name) {
                    if let Some(log) = table_undo.as_deref_mut() {
                        log.record_body(vt_name, vt_item.jir.body.clone());
                    }
                    remap_vtable_item(vt_item);
                }
            }

            // Clone and remap `shared_vtables` into `self.table` and build `fat_vtables` index.
            if !vtable_clone_names.is_empty() {
                let mut fat_vt_idx = self.indexes.vtables.clone();
                for (orig_vt, clone_vt) in &vtable_clone_names {
                    if let Some(orig_item) = self.table.get(orig_vt).cloned() {
                        let mut cloned_vt =
                            crate::plan::native_types::clone_link_item(orig_item, clone_vt);
                        remap_vtable_item(&mut cloned_vt);
                        if let Some(BodyKind::Vtable {
                            concrete,
                            trait_ref,
                            ..
                        }) = cloned_vt.jir.body.as_ref().map(|b| &b.kind)
                        {
                            fat_vt_idx
                                .insert((*concrete, *trait_ref), clone_vt.as_str().to_owned());
                        }
                        self.table.insert(clone_vt.clone(), cloned_vt);
                        installed.fat_items.insert(clone_vt.clone());
                        installed.added_items.insert(clone_vt.clone());
                    }
                }
                installed.fat_vtables = Some(fat_vt_idx);
            }

            // Install thin `$f2b` downward exit adapters for large shared single-`&str`-param
            // callees kept in `!R` (`fat_str = false`).
            for (exit_name, &str_param_idx) in &region_plan.exit_str_params {
                let Some(exit_item) = self.table.get(exit_name).cloned() else {
                    continue;
                };
                let Some(Ok(exit_func)) = funcs.get(exit_name) else {
                    continue;
                };
                let exit_id = exit_func.item;
                let param_count = exit_func.sig.arguments.len();
                let has_loc = exit_func.sig.abi.caller_location;
                let mut adapter_name = JsName::new(format!("{}$f2b", exit_name.as_str()));
                while self.table.contains_key(&adapter_name) || self.defined.contains(&adapter_name)
                {
                    next_hash += 1;
                    adapter_name = JsName::new(format!("{}$f2b{next_hash}", exit_name.as_str()));
                }
                let synth_id = loop {
                    let id = ItemId {
                        definition: DefinitionId {
                            crate_id: u64::MAX - 2,
                            local_hash: next_hash,
                        },
                        instantiation: 0,
                    };
                    next_hash += 1;
                    if !self.indexes.items.contains_key(&id) {
                        break id;
                    }
                };
                let mut params: Vec<String> = (0..param_count).map(|i| format!("$p{i}")).collect();
                let mut call_args: Vec<jsast::Expr> = (0..param_count)
                    .map(|i| {
                        let p = jsast::id(format!("$p{i}"));
                        if i == str_param_idx {
                            jsast::cond(
                                jsast::binary(
                                    jsast::BinOp::StrictEq,
                                    jsast::member(p.clone(), rcgjs_object::ptr::LEN),
                                    jsast::num(0),
                                ),
                                jsast::string(""),
                                jsast::rt_call(
                                    "bstr_of",
                                    vec![
                                        jsast::member(p.clone(), rcgjs_object::ptr::BUF),
                                        jsast::member(p.clone(), rcgjs_object::ptr::OFF),
                                        jsast::member(p, rcgjs_object::ptr::LEN),
                                    ],
                                ),
                            )
                        } else {
                            p
                        }
                    })
                    .collect();
                if has_loc {
                    params.push("$loc".to_owned());
                    call_args.push(jsast::id("$loc"));
                }
                let adapter_body = NativeBody {
                    parameters: params,
                    statements: vec![jsast::ret(jsast::call(
                        jsast::id(exit_name.as_str()),
                        call_args,
                    ))],
                };
                let mut adapter_item =
                    crate::plan::native_types::clone_link_item(exit_item, &adapter_name);
                if let Some(body) = adapter_item.jir.body.as_mut() {
                    body.item = synth_id;
                }
                if let Some(summary) = adapter_item.jir.summary.as_mut() {
                    summary.key.item = Some(synth_id);
                }
                if let Some(mut entry) = self.indexes.items.get(&exit_id).cloned() {
                    entry.name = adapter_name.as_str().to_owned();
                    entry.standard = None;
                    self.indexes.items.insert(synth_id, entry);
                    installed.added_item_ids.push(synth_id);
                }
                self.table.insert(adapter_name.clone(), adapter_item);
                repr_bodies.insert(adapter_name.clone(), adapter_body);
                installed.fat_items.insert(adapter_name.clone());
                installed.added_items.insert(adapter_name.clone());
                installed
                    .fat_call_retargets
                    .insert(synth_id, adapter_name.clone());
                installed.abi_excluded_ids.insert(exit_id);
                installed.abi_excluded_ids.insert(synth_id);
                clone_name_map.insert(exit_name.clone(), (adapter_name.clone(), synth_id));
                orig_id_to_clone.insert(exit_id, (adapter_name, synth_id));
            }

            // Retarget direct calls and drops inside all `fat_items` functions from `orig_id`
            // (or `orig_name`) -> `clone_id` so `fat_items` exclusively call `$fstr` clones and
            // `$f2b` exit adapters.
            if !clone_name_map.is_empty() {
                for fname in &installed.fat_items {
                    let Some(Ok(func)) = funcs.get_mut(fname) else {
                        continue;
                    };
                    let Some(interns) = self.table.get(fname).and_then(|i| i.jir.interns()) else {
                        continue;
                    };
                    for block in &mut func.blocks {
                        for op in block.all_ops_mut() {
                            match &mut op.kind {
                                OpKind::Call {
                                    callee: Callee::Direct { item, link_name },
                                    ..
                                }
                                | OpKind::Drop {
                                    glue: DropGlue::Direct { item, link_name },
                                    ..
                                } => {
                                    if let Some(&(_, clone_id)) = orig_id_to_clone.get(item) {
                                        *item = clone_id;
                                    } else if let Some(target_str) = interns.str(*link_name) {
                                        if let Some(&(_, clone_id)) = clone_name_map.get(target_str)
                                        {
                                            *item = clone_id;
                                        }
                                    }
                                }
                                _ => {}
                            }
                        }
                    }
                }
            }

            // Install thin `$b2f` boundary entry adapters for any `!R -> R` entry with 1 `&str` param.
            for (entry_name, &str_param_idx) in &region_plan.entry_str_params {
                let Some(entry_item) = self.table.get(entry_name).cloned() else {
                    continue;
                };
                let Some(Ok(entry_func)) = funcs.get(entry_name) else {
                    continue;
                };
                let entry_id = entry_func.item;
                let param_count = entry_func.sig.arguments.len();
                let has_loc = entry_func.sig.abi.caller_location;
                let mut adapter_name = JsName::new(format!("{}$b2f", entry_name.as_str()));
                while self.table.contains_key(&adapter_name) || self.defined.contains(&adapter_name)
                {
                    next_hash += 1;
                    adapter_name = JsName::new(format!("{}$b2f{next_hash}", entry_name.as_str()));
                }
                let mut params: Vec<String> = (0..param_count).map(|i| format!("$p{i}")).collect();
                let mut call_args: Vec<jsast::Expr> = (0..param_count)
                    .map(|i| {
                        let p = jsast::id(format!("$p{i}"));
                        if i == str_param_idx {
                            jsast::rt_call("bstr_bytes", vec![p])
                        } else {
                            p
                        }
                    })
                    .collect();
                if has_loc {
                    params.push("$loc".to_owned());
                    call_args.push(jsast::id("$loc"));
                }
                let adapter_body = NativeBody {
                    parameters: params,
                    statements: vec![jsast::ret(jsast::call(
                        jsast::id(entry_name.as_str()),
                        call_args,
                    ))],
                };
                let adapter_item =
                    crate::plan::native_types::clone_link_item(entry_item, &adapter_name);
                self.table.insert(adapter_name.clone(), adapter_item);
                repr_bodies.insert(adapter_name.clone(), adapter_body);
                installed.fat_items.insert(adapter_name.clone());
                installed.added_items.insert(adapter_name.clone());
                installed.bstr_call_retargets.insert(entry_id, adapter_name);
                installed.abi_excluded_ids.insert(entry_id);
            }
        }

        // 1. Align `NativeMap` `KeyLowering::FatStrRef` lookups with `{ s: byteString, cap }`
        //    `NativeString` keys so non-ASCII keys match identically.
        if self.indexes.heap.native_string_enabled {
            for body in repr_bodies.values_mut() {
                crate::lower::bstr::rewrite_bytes_str_to_bstr_of(&mut body.statements);
            }
        }

        // 1b. Record authenticated `core::char::encode_utf8_raw*` names (and `$fstr` clones)
        //     for constant-char `starts_with`/`ends_with`/`eq` folding inside `fat_str` items.
        for (id, entry) in &self.indexes.items {
            if !entry.is_core {
                continue;
            }
            let is_encode_utf8 = entry
                .name
                .starts_with("core$char$methods$encode_utf8_raw$h")
                || entry
                    .name
                    .starts_with("core$char$methods$encode_utf8_raw_unchecked$h")
                || entry.name.starts_with("core$char$encode_utf8_raw$h")
                || entry
                    .name
                    .starts_with("core$char$encode_utf8_raw_unchecked$h")
                || entry.name.starts_with("core$char$methods$encode_utf8$h");
            if is_encode_utf8 {
                let _ = id;
                opt_ctx.encode_utf8.insert(entry.name.clone());
                if let Some(cloned) = opt_ctx.vtable_remaps.get(&entry.name).cloned() {
                    opt_ctx.encode_utf8.insert(cloned);
                }
            }
        }

        // Helper for region-scoped mode: allocate a dedicated `$fstr` `NativeBody` clone so `!R`
        // callers never invoke a fat-slice body while `R` callers retarget cleanly to the clone.
        let mut fat_std_name_retargets: BTreeMap<JsName, ItemId> = BTreeMap::new();
        let mut fat_std_id_retargets: BTreeMap<ItemId, ItemId> = BTreeMap::new();

        // 2. Install fast `Uint8Array` fat-slice `NativeBody`s for all live `is_fast_str_op()`
        //    items when Tier A typed heap is active and raw byte views are absent.
        let fast_direct_bytes = self.indexes.heap.typed_heap_enabled
            && !self.indexes.heap.non_rc_raw_alloc_reachable
            && !self.indexes.byte_views.raw_byte_derefs;
        opt_ctx.fast_direct_bytes = fast_direct_bytes;
        let offered_set: BTreeSet<JsName> = self.names.iter().cloned().collect();
        if fast_direct_bytes {
            let mut fast_ops = Vec::new();
            for (name, item) in self.table.iter() {
                if !self.live.contains(name)
                    || !offered_set.contains(name)
                    || repr_bodies.contains_key(name)
                {
                    continue;
                }
                let Some(body) = item.jir.body.as_ref() else {
                    continue;
                };
                let BodySemantic::Standard(op) = body.semantic else {
                    continue;
                };
                if !op.is_fast_str_op() {
                    continue;
                }
                if let Some((native_body, cmp_variants)) =
                    build_fat_str_fast_op_body(op, item, body)
                {
                    fast_ops.push((name.clone(), body.item, op, native_body, cmp_variants));
                }
            }
            for (name, orig_id, op, native_body, cmp_variants) in fast_ops {
                let installed_name = if installed.enabled {
                    let Some(orig_item) = self.table.get(&name).cloned() else {
                        continue;
                    };
                    let mut clone_name = JsName::new(format!("{}$fstr", name.as_str()));
                    while self.table.contains_key(&clone_name) || self.defined.contains(&clone_name)
                    {
                        next_hash += 1;
                        clone_name = JsName::new(format!("{}$fstr{next_hash}", name.as_str()));
                    }
                    let synth_id = loop {
                        let id = ItemId {
                            definition: DefinitionId {
                                crate_id: u64::MAX - 2,
                                local_hash: next_hash,
                            },
                            instantiation: 0,
                        };
                        next_hash += 1;
                        if !self.indexes.items.contains_key(&id) {
                            break id;
                        }
                    };
                    let mut cloned_item =
                        crate::plan::native_types::clone_link_item(orig_item, &clone_name);
                    if let Some(body) = cloned_item.jir.body.as_mut() {
                        body.item = synth_id;
                    }
                    if let Some(summary) = cloned_item.jir.summary.as_mut() {
                        summary.key.item = Some(synth_id);
                    }
                    if let Some(mut entry) = self.indexes.items.get(&orig_id).cloned() {
                        entry.name = clone_name.as_str().to_owned();
                        entry.standard = None;
                        self.indexes.items.insert(synth_id, entry);
                        installed.added_item_ids.push(synth_id);
                    }
                    self.table.insert(clone_name.clone(), cloned_item);
                    repr_bodies.insert(clone_name.clone(), native_body);
                    installed.fat_items.insert(clone_name.clone());
                    installed.added_items.insert(clone_name.clone());
                    installed
                        .fat_call_retargets
                        .insert(synth_id, clone_name.clone());
                    installed.abi_excluded_ids.insert(synth_id);
                    fat_std_name_retargets.insert(name, synth_id);
                    fat_std_id_retargets.insert(orig_id, synth_id);
                    clone_name
                } else {
                    repr_bodies.insert(name.clone(), native_body);
                    name
                };
                match op {
                    StandardOperation::BstrEq => {
                        opt_ctx.str_eq.insert(installed_name.as_str().to_owned());
                    }
                    StandardOperation::BstrCmp => {
                        if let Some(variants) = cmp_variants {
                            opt_ctx
                                .str_cmp
                                .insert(installed_name.as_str().to_owned(), variants);
                        }
                    }
                    StandardOperation::BstrStartsWith => {
                        opt_ctx
                            .str_starts_with
                            .insert(installed_name.as_str().to_owned());
                    }
                    StandardOperation::BstrEndsWith => {
                        opt_ctx
                            .str_ends_with
                            .insert(installed_name.as_str().to_owned());
                    }
                    _ => {}
                }
            }
        }

        // 3. Bridge the 10 `&str`-crossing `NativeString` operations inside `fat_str = true`
        //    functions (`fat_items` when region-scoped, or all functions when whole-program):
        //    in region-scoped mode, install dedicated `$fstr` bridge `NativeBody`s and retarget
        //    calls inside `fat_items` while leaving `!R` untouched; in whole-program mode,
        //    install directly on the callee items.
        if self.indexes.heap.native_string_enabled {
            let mut bridge_targets: BTreeMap<JsName, StandardOperation> = BTreeMap::new();
            let mut unbridgeable = false;
            if !installed.enabled {
                for (name, item) in self.table.iter() {
                    if !self.live.contains(name) || !offered_set.contains(name) {
                        continue;
                    }
                    if let Some(BodySemantic::Standard(op)) =
                        item.jir.body.as_ref().map(|b| b.semantic)
                    {
                        if is_fat_str_bridged_nstr_op(op) {
                            bridge_targets.insert(name.clone(), op);
                        }
                    }
                }
            }
            for (fname, entry) in funcs.iter() {
                if repr_bodies.contains_key(fname)
                    || (installed.enabled && !installed.fat_items.contains(fname))
                {
                    continue;
                }
                let Ok(func) = entry else { continue };
                let Some(interns) = self.table.get(fname).and_then(|item| item.jir.interns())
                else {
                    continue;
                };
                for block in &func.blocks {
                    for op in block.all_ops() {
                        if let OpKind::Call {
                            callee,
                            semantic: CallSemantic::Standard(std_op),
                            ..
                        } = &op.kind
                        {
                            if !is_fat_str_bridged_nstr_op(*std_op) {
                                continue;
                            }
                            let Callee::Direct { link_name, .. } = callee else {
                                unbridgeable = true;
                                continue;
                            };
                            let Some(target_str) = interns.str(*link_name) else {
                                unbridgeable = true;
                                continue;
                            };
                            let target_name = JsName::new(target_str.to_owned());
                            if !offered_set.contains(&target_name)
                                || !self.table.contains_key(&target_name)
                            {
                                unbridgeable = true;
                                continue;
                            }
                            bridge_targets.entry(target_name).or_insert(*std_op);
                        }
                    }
                }
            }
            if unbridgeable {
                // Fail closed if any `&str`-crossing `NativeString` call cannot be routed to a
                // bridged `NativeBody` (e.g. under partial `lane_only` filtering).
                self.indexes.heap.native_string_enabled = false;
            } else {
                for (target_name, op) in bridge_targets {
                    let installed_name = if installed.enabled {
                        let Some(orig_item) = self.table.get(&target_name).cloned() else {
                            continue;
                        };
                        let orig_id = orig_item.jir.body.as_ref().map(|b| b.item);
                        let mut clone_name = JsName::new(format!("{}$fstr", target_name.as_str()));
                        while self.table.contains_key(&clone_name)
                            || self.defined.contains(&clone_name)
                        {
                            next_hash += 1;
                            clone_name =
                                JsName::new(format!("{}$fstr{next_hash}", target_name.as_str()));
                        }
                        let synth_id = loop {
                            let id = ItemId {
                                definition: DefinitionId {
                                    crate_id: u64::MAX - 2,
                                    local_hash: next_hash,
                                },
                                instantiation: 0,
                            };
                            next_hash += 1;
                            if !self.indexes.items.contains_key(&id) {
                                break id;
                            }
                        };
                        let mut cloned_item =
                            crate::plan::native_types::clone_link_item(orig_item, &clone_name);
                        if let Some(body) = cloned_item.jir.body.as_mut() {
                            body.item = synth_id;
                        }
                        if let Some(summary) = cloned_item.jir.summary.as_mut() {
                            summary.key.item = Some(synth_id);
                        }
                        if let Some(oid) = orig_id {
                            if let Some(mut entry) = self.indexes.items.get(&oid).cloned() {
                                entry.name = clone_name.as_str().to_owned();
                                entry.standard = None;
                                self.indexes.items.insert(synth_id, entry);
                                installed.added_item_ids.push(synth_id);
                            }
                            fat_std_id_retargets.insert(oid, synth_id);
                        }
                        self.table.insert(clone_name.clone(), cloned_item);
                        repr_bodies.insert(clone_name.clone(), build_fat_str_nstr_bridge_body(op));
                        installed.fat_items.insert(clone_name.clone());
                        installed.added_items.insert(clone_name.clone());
                        installed
                            .fat_call_retargets
                            .insert(synth_id, clone_name.clone());
                        installed.abi_excluded_ids.insert(synth_id);
                        fat_std_name_retargets.insert(target_name, synth_id);
                        clone_name
                    } else {
                        if !repr_bodies.contains_key(&target_name) {
                            repr_bodies
                                .insert(target_name.clone(), build_fat_str_nstr_bridge_body(op));
                        }
                        target_name
                    };
                    match op {
                        StandardOperation::NativeStrAsStr | StandardOperation::StringAsStr => {
                            opt_ctx
                                .nstr_as_str
                                .insert(installed_name.as_str().to_owned());
                        }
                        StandardOperation::NativeStrFromStr => {
                            opt_ctx
                                .nstr_from_str
                                .insert(installed_name.as_str().to_owned());
                        }
                        StandardOperation::NativeStrPushStr => {
                            opt_ctx
                                .nstr_push_str
                                .insert(installed_name.as_str().to_owned());
                        }
                        _ => {}
                    }
                }
                for (fname, entry) in funcs.iter_mut() {
                    if repr_bodies.contains_key(fname)
                        || (installed.enabled && !installed.fat_items.contains(fname))
                    {
                        continue;
                    }
                    let Ok(func) = entry else { continue };
                    for block in &mut func.blocks {
                        for op in block.all_ops_mut() {
                            if let OpKind::Call { semantic, .. } = &mut op.kind {
                                if matches!(
                                    semantic,
                                    CallSemantic::Standard(std_op)
                                        if is_fat_str_bridged_nstr_op(*std_op)
                                ) {
                                    *semantic = CallSemantic::Ordinary;
                                }
                            }
                        }
                    }
                }
            }
        }

        // Retarget calls inside `fat_items` to the dedicated `$fstr` fast-str and bridge clones.
        if installed.enabled && !fat_std_name_retargets.is_empty() {
            for fname in &installed.fat_items {
                if repr_bodies.contains_key(fname) {
                    continue;
                }
                let Some(Ok(func)) = funcs.get_mut(fname) else {
                    continue;
                };
                let Some(interns) = self.table.get(fname).and_then(|i| i.jir.interns()) else {
                    continue;
                };
                for block in &mut func.blocks {
                    for op in block.all_ops_mut() {
                        if let OpKind::Call {
                            callee: Callee::Direct { item, link_name },
                            ..
                        } = &mut op.kind
                        {
                            if let Some(&synth_id) = fat_std_id_retargets.get(item) {
                                *item = synth_id;
                            } else if let Some(target_str) = interns.str(*link_name) {
                                if let Some(&synth_id) = fat_std_name_retargets.get(target_str) {
                                    *item = synth_id;
                                }
                            }
                        }
                    }
                }
            }
        }

        // Register all added region items (`$fstr` clones, vtables, `$b2f` adapters, bridges).
        if !installed.added_items.is_empty() {
            for added in &installed.added_items {
                self.names.push(added.clone());
                self.defined.insert(added.clone());
                self.live.insert(added.clone());
            }
            self.names.sort();
            self.names.dedup();
        }

        (installed, opt_ctx)
    }

    fn refresh_heap_post_repr(
        &mut self,
        funcs: &BTreeMap<JsName, Result<Func, Decline>>,
        repr_bodies: &BTreeMap<JsName, NativeBody>,
        enum_plan: &EnumReprPlan,
        pre_repr_native_string: bool,
        pre_repr_native_vec: bool,
    ) {
        let (byte_views, mut heap, plain_box_only) = refresh_heap_analyses(
            self.table,
            funcs,
            repr_bodies,
            self.opts,
            enum_plan,
            self.indexes.fat_str,
            self.indexes.str_prov_string_obs,
        );
        if !repr_bodies.is_empty() {
            // `repr.bodies` were emitted against `pre_repr_native_string` / `pre_repr_native_vec`;
            // keep the post-repr heap plan in lockstep so native bodies and lowered items agree.
            heap.native_string_enabled &= pre_repr_native_string;
            heap.native_vec_enabled &= pre_repr_native_vec;
        }
        self.indexes.byte_views = byte_views;
        self.indexes.heap = heap;
        self.indexes.plain_box_only = plain_box_only;
    }

    /// Stage 3: plan and locally cost-screen the Phase B2 flat direct-call ABI and install ABI
    /// clones into `self.table` / `funcs`.
    fn plan_and_price_abi(&mut self, stage_b1: &mut StageB1) -> StageB2 {
        let mut abi_excluded: BTreeSet<crate::jir::semantic::ItemId> = stage_b1
            .repr
            .bodies
            .keys()
            .filter_map(|source| {
                stage_b1
                    .funcs
                    .get(source)?
                    .as_ref()
                    .ok()
                    .map(|func| func.item)
            })
            .collect();
        // Synthetic `NativeBody` ASTs (e.g. ordered map `key_clone`/`val_clone`/`key_eq`/drop
        // helpers) call referenced Rust items using the baseline calling convention, so those
        // callees must never be rewritten in place to a flat ABI.
        for body in stage_b1.repr.bodies.values() {
            for stmt in &body.statements {
                crate::jsast::visit_idents(stmt, &mut |ident| {
                    if let Some(Ok(func)) = stage_b1.funcs.get(ident) {
                        abi_excluded.insert(func.item);
                    }
                });
            }
        }
        abi_excluded.extend(stage_b1.fat_region.abi_excluded_ids.iter().copied());
        let mut plan = if crate::lower::js::pass_disabled("abi_flat") {
            AbiPlan::default()
        } else {
            crate::profile::time("lane.B2.abi_flat", || {
                crate::plan::abi_flat::plan_excluding_with_fat_str(
                    self.table,
                    &stage_b1.funcs,
                    self.opts,
                    &abi_excluded,
                    self.indexes.fat_str,
                    Some(&self.indexes.heap),
                    Some(&stage_b1.repr.committed_native_types),
                )
            })
        };
        if !plan.is_empty() {
            let _scope = crate::profile::scope("lane.B2.physical");
            let ctx = self.indexes.ctx();
            let screener = LocalAbiScreener::new(
                self.table,
                &stage_b1.funcs,
                &ctx,
                stage_b1.repr.has_native_map,
                &stage_b1.fat_region,
                &plan,
            );
            plan = crate::plan::physical_cost::evaluate_groups_local(&plan, |candidate| {
                screener.screen_local(candidate)
            });
        }
        let abi_clone_names: BTreeSet<JsName> = plan.clones().keys().cloned().collect();
        if self.opts.is_optimized() {
            plan.install_clones(self.table, &mut stage_b1.funcs);
            for clone in &abi_clone_names {
                self.names.push(clone.clone());
                self.defined.insert(clone.clone());
                self.live.insert(clone.clone());
            }
            self.names.sort();
            self.names.dedup();
        }
        StageB2 {
            plan,
            abi_clone_names,
        }
    }

    /// Stage 4: register planned spill/sentinel/helper names, rewrite byte-string const items, and
    /// allocate ES2018 BigInt hoist names before Phase C.
    fn prepare_synthetic_names(
        &mut self,
        plan: &AbiPlan,
        repr: &ReprOutcome,
        fat_region_enabled: bool,
        table_undo: &mut TableUndoLog,
    ) -> SyntheticNames {
        // A spill register is an item the lane is about to add, so a lowering that names one names
        // something the link step has prepared. Known before phase C prints anything, because that
        // is where a lowering is checked against these two sets.
        for register in plan.spill_names() {
            self.defined.insert(register.clone());
            self.live.insert(register.clone());
        }
        for const_name in repr.synth_consts.keys() {
            self.defined.insert(const_name.clone());
            self.live.insert(const_name.clone());
        }
        if let Some(sentinel) = plan.sentinel_err_name() {
            self.defined.insert(sentinel.clone());
            self.live.insert(sentinel.clone());
        }
        for helper in crate::lower::js::i64_pair::HELPER_NAMES {
            if !self.table.contains_key(*helper) {
                let helper_name = JsName::new((*helper).to_owned());
                self.defined.insert(helper_name.clone());
                self.live.insert(helper_name);
            }
        }
        for helper in
            crate::lower::js::value::all_large_enum_clone_helper_names(self.table, self.reachable)
        {
            if !self.table.contains_key(&helper) {
                self.defined.insert(helper.clone());
                self.live.insert(helper);
            }
        }
        let mut bstr_const_items = Vec::new();
        if (!self.indexes.fat_str || fat_region_enabled)
            && crate::lower::bstr::enabled_for(self.opts)
            && !crate::lower::js::pass_disabled("bstr_opt")
        {
            let record_undo = self.opts.is_optimized();
            for (name, item) in self.table.iter_mut() {
                if item.kind == rcgjs_object::object::ItemKind::Const
                    && name.as_str().starts_with("loc$h")
                    && self.live.contains(name)
                {
                    if let Some(rewritten) =
                        crate::link::hoist_consts::rewrite_bstr_location_const_item(&item.js)
                    {
                        let prev = std::mem::replace(&mut item.js, rewritten);
                        if record_undo {
                            table_undo.record_js(name, prev);
                        }
                    }
                }
            }
            for (name, item) in self.table.iter() {
                if item.kind == rcgjs_object::object::ItemKind::Const
                    && name.as_str().starts_with("s$h")
                    && self.live.contains(name)
                {
                    if let Some(bs_item) = crate::link::hoist_consts::synthesize_bstr_const_item(
                        name.as_str(),
                        &item.js,
                        self.opts,
                    ) {
                        if !self.table.contains_key(&bs_item.name)
                            && !self.defined.contains(&bs_item.name)
                        {
                            self.defined.insert(bs_item.name.clone());
                            self.live.insert(bs_item.name.clone());
                            bstr_const_items.push(bs_item);
                        }
                    }
                }
            }
        }
        // ES2018 spells a BigInt constant as a call that parses its digits whenever it runs, so
        // phase C names a module-level binding for each one instead (`lower/bigint.rs`). The prefix
        // is allocated around every name the program spells, its first-pass clones and registers
        // included; a retry spells a subset of those.
        let bigint_names = if self.opts.ecma_target == crate::opts::EcmaTarget::Es2018 {
            crate::lower::bigint::BigIntNames::allocate(self.table, plan.spill_names())
        } else {
            None
        };
        SyntheticNames {
            bstr_const_items,
            bigint_names,
        }
    }

    /// Stage 5: rewrite with Phase B2 + SoA planning and run Phase C transactional lowering,
    /// retrying from pristine inputs whenever a planned or enum-specialized item declines.
    fn lower_with_retry(
        &mut self,
        stage_a: &mut StageA,
        stage_b1: &mut StageB1,
        stage_b2: &mut StageB2,
        synth: &SyntheticNames,
    ) -> LoweringResult {
        let emitting_plans = self.opts.is_optimized();
        let mut funcs = std::mem::take(&mut stage_b1.funcs);
        let mut plan_retries = 0u32;
        let mut enum_retries = 0u32;
        let mut soa_allowed = !crate::lower::js::pass_disabled("soa_vec");
        let mut active_soa_helpers: Vec<JsName> = Vec::new();

        loop {
            {
                let _rewrite_scope = crate::profile::scope("lane.rewrite");
                stage_b2.plan.rewrite(&mut funcs, self.table);
            }
            for helper in active_soa_helpers.drain(..) {
                self.defined.remove(&helper);
                self.live.remove(&helper);
            }
            let soa_plan = if soa_allowed && emitting_plans {
                crate::profile::time("lane.C.soa_plan", || {
                    Arc::new(crate::plan::soa_vec::plan(
                        self.table,
                        &funcs,
                        &stage_b1.repr.bodies,
                        &self.live,
                        self.opts,
                        &self.indexes.heap,
                    ))
                })
            } else {
                Arc::new(SoaPlan::default())
            };
            active_soa_helpers = soa_plan.all_helper_names();
            for helper in &active_soa_helpers {
                self.defined.insert(helper.clone());
                self.live.insert(helper.clone());
            }

            // Phase C.
            let (lowered, retry) = crate::profile::time("lane.C.lower_all", || {
                let ctx = self.indexes.ctx();
                let lcx = LowerAllCx {
                    table: self.table,
                    names: &self.names,
                    ctx: &ctx,
                    plan: &stage_b2.plan,
                    repr: &stage_b1.repr,
                    soa: &soa_plan,
                    fat_region: &stage_b1.fat_region,
                    effects: stage_b1.effects.as_ref(),
                    defined: &self.defined,
                    live: &self.live,
                    fault: self.fault,
                    bigints: synth.bigint_names.as_ref(),
                };
                lower_all(&lcx, funcs)
            });

            let enum_conflict_items =
                self.find_enum_conflicts(stage_a, stage_b1, stage_b2, &lowered, enum_retries);
            let needs_retry = !enum_conflict_items.is_empty()
                || (retry
                    && (!stage_b2.plan.is_empty()
                        || !stage_b1.repr.touched.is_empty()
                        || !soa_plan.is_empty()));
            if needs_retry {
                if !soa_plan.is_empty() {
                    soa_allowed = false;
                }
                for helper in active_soa_helpers.drain(..) {
                    self.defined.remove(&helper);
                    self.live.remove(&helper);
                }
                plan_retries += 1;
                if !enum_conflict_items.is_empty() {
                    enum_retries += 1;
                }
                funcs = self.reset_for_retry(stage_a, stage_b1, stage_b2, &enum_conflict_items);
                continue;
            }
            return LoweringResult {
                lowered,
                final_soa_plan: soa_plan,
                plan_retries,
            };
        }
    }

    fn find_enum_conflicts(
        &mut self,
        stage_a: &StageA,
        stage_b1: &StageB1,
        stage_b2: &StageB2,
        lowered: &[Lowered],
        enum_retries: u32,
    ) -> Vec<JsName> {
        if stage_a.enum_plan.is_empty() || enum_retries >= 2 {
            return Vec::new();
        }
        let declined_c: Vec<JsName> = lowered
            .iter()
            .filter_map(|(n, res, _, _)| res.is_err().then_some(n.clone()))
            .collect();
        if declined_c.is_empty() {
            return Vec::new();
        }
        let Some(unspec) = &stage_a.unspec_shells else {
            return Vec::new();
        };
        let saved_shells = JirShellSnapshot::capture(self.table);
        let mut removed: Vec<LinkItem> = Vec::new();
        for name in stage_b2
            .abi_clone_names
            .iter()
            .chain(stage_b1.fat_region.added_items.iter())
            .chain(stage_a.enum_plan.sentinel_none.iter())
        {
            if let Some(item) = self.table.remove(name) {
                removed.push(item);
            }
        }
        unspec.restore(self.table);
        let mut sig_tys = BTreeSet::new();
        crate::plan::enum_repr::collect_item_signature_types(self.table, &declined_c, &mut sig_tys);
        for item in removed {
            self.table.insert(item.name.clone(), item);
        }
        saved_shells.restore(self.table);
        if sig_tys.iter().any(|t| {
            stage_a.enum_plan.decisions.contains_key(t)
                || stage_a
                    .enum_plan
                    .smi_u32_fields
                    .iter()
                    .any(|(st, _)| st == t)
        }) {
            declined_c
        } else {
            Vec::new()
        }
    }

    fn reset_for_retry(
        &mut self,
        stage_a: &mut StageA,
        stage_b1: &mut StageB1,
        stage_b2: &mut StageB2,
        enum_conflict_items: &[JsName],
    ) -> BTreeMap<JsName, Result<Func, Decline>> {
        let _scope = crate::profile::scope("lane.retry");
        // BOTH plans are emptied (D1): the retried run rebuilds pristine Funcs and rewrites
        // nothing, so nothing it touched can decline. Each keeps its refusal accounting, so the
        // sidecar still says what was considered on a run that kept none of it.
        stage_b2.plan = stage_b2.plan.emptied();
        for const_name in stage_b1.repr.synth_consts.keys() {
            self.defined.remove(const_name);
            self.live.remove(const_name);
        }
        stage_b1.repr = stage_b1.repr.emptied();
        for clone in &stage_b2.abi_clone_names {
            self.table.remove(clone);
            self.defined.remove(clone);
            self.live.remove(clone);
        }
        for added in &stage_b1.fat_region.added_items {
            self.table.remove(added);
            self.defined.remove(added);
            self.live.remove(added);
        }
        for id in &stage_b1.fat_region.added_item_ids {
            self.indexes.items.remove(id);
        }
        stage_b1.fat_region = InstalledFatRegion::default();
        self.names.clone_from(&self.original_names);
        stage_b1.table_undo.restore(self.table);
        if !enum_conflict_items.is_empty() {
            if let Some(unspec) = &stage_a.unspec_shells {
                if let Some(old_sentinel) = &stage_a.enum_plan.sentinel_none {
                    self.table.remove(old_sentinel);
                    self.defined.remove(old_sentinel);
                    self.live.remove(old_sentinel);
                }
                unspec.restore(self.table);
                for (name, body) in stage_a.enum_body_undo.drain(..) {
                    if let Some(item) = self.table.get_mut(&name) {
                        item.jir.body = Some(body);
                    }
                }
                crate::plan::enum_repr::collect_item_signature_types(
                    self.table,
                    enum_conflict_items,
                    &mut stage_a.enum_excluded,
                );
                stage_a.enum_plan = crate::plan::enum_repr::specialize_table_with_body_undo(
                    self.table,
                    self.reachable,
                    &self.original_names,
                    &stage_a.enum_excluded,
                    self.opts,
                    Some(&mut stage_a.enum_body_undo),
                );
                self.install_enum_sentinels(&stage_a.enum_plan);
                stage_a.pristine_shells = Some(JirShellSnapshot::capture(self.table));
            } else if let Some(pristine) = &stage_a.pristine_shells {
                pristine.restore(self.table);
            }
        } else if let Some(pristine) = &stage_a.pristine_shells {
            pristine.restore(self.table);
        }
        let mut funcs = {
            let ctx = self.indexes.ctx();
            build_funcs(self.table, &self.original_names, &ctx)
        };
        crate::opt::type_id_fold::fold_const_type_id_branches(self.table, &self.live, &mut funcs);
        if self.opts.is_optimized() {
            fold_unused_custom_panic_hook(self.table, &self.live, &mut funcs);
        }
        // The O group re-runs on the pristine table and Funcs (both `run_o` and `post_o`,
        // matching a plan-less run), so the retried program is byte-identical to
        // `js-jir-flat-abi=off`.
        let (retry_o, mut retry_cache) = self.run_o_if_enabled(
            &mut funcs,
            self.opts.is_optimized().then_some(&mut stage_b1.table_undo),
        );
        stage_b1.o_stats = retry_o;
        if self.opts.is_optimized() && self.opts.analyzes(OptimizerPass::AstDce) {
            let ctx = self.indexes.o_group_ctx();
            let post_o = o_group_with_cache(
                self.table,
                &mut funcs,
                &ctx,
                &self.live,
                true,
                &mut retry_cache,
                Some(&mut stage_b1.table_undo),
            );
            merge_o_stats(&mut stage_b1.o_stats, post_o);
        }
        if self.indexes.fat_str && !self.indexes.str_prov_string_obs {
            let post_prov = crate::analysis::str_provenance::analyze_plan(
                self.table,
                &funcs,
                &stage_b1.repr.bodies,
                &self.opts.roots,
            );
            self.indexes.str_prov_string_obs |= post_prov.string_provenance_observed;
        }
        let (effects, o_range_asserts, o_range_comparisons) =
            retry_cache.map_or((None, 0, 0), |cache| {
                let (summaries, asserts, comps) = cache.into_effects_and_range();
                (Some(summaries), asserts, comps)
            });
        stage_b1.effects = effects;
        stage_b1.o_range_asserts = o_range_asserts;
        stage_b1.o_range_comparisons = o_range_comparisons;
        let (byte_views, mut heap, plain_box_only) = refresh_heap_analyses(
            self.table,
            &funcs,
            &stage_b1.repr.bodies,
            self.opts,
            &stage_a.enum_plan,
            self.indexes.fat_str,
            self.indexes.str_prov_string_obs,
        );
        if !stage_b1.repr.bodies.is_empty() {
            heap.native_string_enabled &= stage_b1.pre_repr_native_string;
            heap.native_vec_enabled &= stage_b1.pre_repr_native_vec;
        }
        self.indexes.byte_views = byte_views;
        self.indexes.heap = heap;
        self.indexes.plain_box_only = plain_box_only;
        let region_plan = if self.indexes.fat_str
            && self.opts.is_optimized()
            && crate::lower::bstr::enabled_for(self.opts)
            && !crate::lower::js::pass_disabled("bstr_opt")
        {
            crate::analysis::str_provenance::compute_fat_region(
                self.table,
                &funcs,
                &stage_b1.repr.bodies,
                &self.indexes.vtables,
                &self.opts.roots,
                self.indexes.heap.native_string_enabled,
                self.indexes.heap.typed_heap_enabled
                    && !self.indexes.heap.non_rc_raw_alloc_reachable
                    && !self.indexes.byte_views.raw_byte_derefs,
            )
        } else {
            crate::analysis::str_provenance::FatStrRegion::default()
        };
        let (fat_region, fat_str_opt) = self.install_fat_region_and_bodies(
            &mut funcs,
            &mut stage_b1.repr.bodies,
            &region_plan,
            self.opts.is_optimized().then_some(&mut stage_b1.table_undo),
        );
        stage_b1.fat_region = fat_region;
        stage_b1.fat_str_opt = fat_str_opt;
        funcs
    }

    /// Stage 6: hoist constant tables and ES2018 BigInts and insert synthesized spill, BigInt, and
    /// byte-string constant items into `self.table`.
    #[allow(
        clippy::too_many_arguments,
        reason = "installs outputs from stages A, B1, B2, and C into self.table"
    )]
    fn install_synthesized_items(
        &mut self,
        lowered: &mut Vec<Lowered>,
        plan: &AbiPlan,
        enum_plan: &EnumReprPlan,
        abi_clone_names: &BTreeSet<JsName>,
        fat_region: &InstalledFatRegion,
        repr_synth_consts: &BTreeMap<JsName, jsast::Expr>,
        synth: SyntheticNames,
    ) -> bool {
        // The spill registers the plan needs are items like any other, and they have to be in the
        // table and reachable before a lowering that names them is checked against either.
        let spills = plan.spill_items();
        let mut added_items = !spills.is_empty()
            || enum_plan.sentinel_none.is_some()
            || !abi_clone_names.is_empty()
            || !fat_region.added_items.is_empty();
        // Synthesize deduplicated deep-clone helpers for large enums BEFORE `hoist_consts::run`
        // so internal tag encoding and BigInt hoisting process them in lockstep with callers.
        let mut clone_referenced: BTreeSet<JsName> = lowered
            .iter()
            .filter_map(|(_, res, _, _)| res.as_ref().ok())
            .flat_map(|lowering| lowering.refs.iter().cloned())
            .collect();
        for item in self.table.values() {
            clone_referenced.extend(item.refs.iter().cloned());
        }
        let existing_names: BTreeSet<JsName> = self.table.keys().cloned().collect();
        for (helper_name, helper_lowering) in crate::lower::js::value::needed_enum_clone_lowerings(
            self.table,
            self.reachable,
            &clone_referenced,
            &existing_names,
        ) {
            self.defined.insert(helper_name.clone());
            self.live.insert(helper_name.clone());
            if let std::collections::btree_map::Entry::Vacant(slot) =
                self.table.entry(helper_name.clone())
            {
                slot.insert(LinkItem {
                    name: helper_name.clone(),
                    kind: ItemKind::Fn,
                    js: String::new(),
                    refs: helper_lowering.refs.clone(),
                    zombies: Vec::new(),
                    linkage: Linkage::internal(),
                    debug_path: "large enum clone helper".to_owned(),
                    crate_name: "generated".to_owned(),
                    order: None,
                    map: ItemMap::default(),
                    dts: None,
                    optimization: Default::default(),
                    allocator_provider: Default::default(),
                    jir: Default::default(),
                });
                lowered.push((helper_name, Ok(helper_lowering), OptStats::default(), None));
                added_items = true;
            }
        }
        // Synthesize shared module-level `const` bindings for pure immutable promoted constant
        // references (`ConstTree::Reference`, e.g. `&RawWakerVTable::new(...)`) BEFORE
        // `hoist_consts::run` so internal tag encoding and `apply` process them in lockstep.
        let mut const_refs: BTreeMap<JsName, jsast::Expr> = BTreeMap::new();
        for (const_name, expr) in repr_synth_consts {
            const_refs
                .entry(const_name.clone())
                .or_insert_with(|| expr.clone());
        }
        for (_, res, _, _) in lowered.iter_mut() {
            if let Ok(lowering) = res {
                for (const_name, expr) in std::mem::take(&mut lowering.hoisted_consts) {
                    const_refs.entry(const_name).or_insert(expr);
                }
            }
        }
        let rewrite_fat_str_consts = self.indexes.fat_str
            && self.opts.is_optimized()
            && crate::lower::bstr::enabled_for(self.opts)
            && !crate::lower::js::pass_disabled("bstr_opt");
        let es2018_target = self.opts.ecma_target == crate::opts::EcmaTarget::Es2018;
        for (const_name, mut expr) in const_refs {
            if rewrite_fat_str_consts {
                if let jsast::Expr::Call(callee, args) = &mut expr {
                    if args.len() == 1
                        && matches!(
                            callee.as_ref(),
                            jsast::Expr::Member(obj, member)
                                if member == "str_bytes"
                                    && matches!(obj.as_ref(), jsast::Expr::Ident(id) if id == "__rt")
                        )
                    {
                        if let jsast::Expr::Str(text) = &args[0] {
                            let encoded = crate::lower::bstr::byte_string(text);
                            **callee = jsast::member(jsast::id("__rt"), "bstr_bytes");
                            args[0] = jsast::Expr::Str(encoded);
                        }
                    }
                }
            }
            if es2018_target && expr_contains_bigint(&expr) {
                let fallback = match &expr {
                    jsast::Expr::Array(_) => jsast::array(Vec::new()),
                    jsast::Expr::Object(_) => jsast::object(Vec::new()),
                    _ => jsast::undefined(),
                };
                let has_bigint = jsast::binary(
                    jsast::BinOp::StrictEq,
                    jsast::unary(jsast::UnOp::TypeOf, jsast::id("BigInt")),
                    jsast::string("function"),
                );
                expr = jsast::cond(has_bigint, expr, fallback);
            }
            let decl = jsast::const_(const_name.as_str(), expr);
            let refs = refs_of(&decl, &const_name);
            self.defined.insert(const_name.clone());
            self.live.insert(const_name.clone());
            if let std::collections::btree_map::Entry::Vacant(slot) =
                self.table.entry(const_name.clone())
            {
                slot.insert(LinkItem {
                    name: const_name.clone(),
                    kind: ItemKind::Const,
                    js: String::new(),
                    refs: refs.clone(),
                    zombies: Vec::new(),
                    linkage: Linkage::internal(),
                    debug_path: "hoisted constant reference".to_owned(),
                    crate_name: "generated".to_owned(),
                    order: None,
                    map: ItemMap::default(),
                    dts: None,
                    optimization: Default::default(),
                    allocator_provider: Default::default(),
                    jir: Default::default(),
                });
                lowered.push((
                    const_name,
                    Ok(LoweredItem {
                        decl,
                        refs,
                        names: Vec::new(),
                        loc: None,
                        dts: None,
                        zombies: Vec::new(),
                        js_alloc_origins: Vec::new(),
                        bigints: BTreeSet::new(),
                        hoisted_consts: BTreeMap::new(),
                    }),
                    OptStats::default(),
                    None,
                ));
                added_items = true;
            }
        }
        if self.opts.is_optimized() {
            if !crate::lower::js::pass_disabled("hoist_consts") {
                added_items |= crate::profile::time("lane.S6.hoist_consts", || {
                    crate::link::hoist_consts::run(
                        self.table,
                        lowered,
                        &mut self.defined,
                        &mut self.live,
                        self.opts,
                        self.indexes.fat_str,
                    )
                });
            }
            if self.indexes.fat_str
                && fat_region.enabled
                && crate::lower::bstr::enabled_for(self.opts)
                && !crate::lower::js::pass_disabled("bstr_opt")
            {
                for (name, item) in self.table.iter_mut() {
                    if item.kind == ItemKind::Const
                        && name.as_str().starts_with("$hc")
                        && self.live.contains(name)
                    {
                        if let Some(rewritten) =
                            crate::link::hoist_consts::rewrite_bstr_location_const_item(&item.js)
                        {
                            item.js = rewritten;
                        }
                    }
                }
            }
            if let Some(names) = &synth.bigint_names {
                for (item_name, result, _, _) in lowered.iter_mut() {
                    let Ok(lowering) = result else { continue };
                    if !matches!(lowering.decl, jsast::Stmt::FunctionDecl { .. }) {
                        continue;
                    }
                    crate::lower::bigint::hoist(&mut lowering.decl, names, &mut lowering.bigints);
                    lowering.refs = refs_of(&lowering.decl, item_name);
                }
            }
        }
        for spill in spills {
            // Never `insert`: a register's name was allocated around every name the program already
            // spells (`plan::abi_flat::allocate_spill_names`), and overwriting an item that the
            // program does define would delete it. Unreachable, and a hard error if it ever is not.
            match self.table.entry(spill.name.clone()) {
                std::collections::btree_map::Entry::Vacant(slot) => {
                    slot.insert(spill);
                }
                std::collections::btree_map::Entry::Occupied(slot) => self.dcx.err(format!(
                    "rustc_codegen_js: the flat direct-call ABI allocated the spill register name                  `{}`, which the program already defines; this is a compiler bug, please report it",
                    slot.key().as_str()
                )),
            }
        }

        // One `const` per BigInt constant the lowerings name, plus the `BigInt` test and the
        // throwing function the guarded uses name, the same way: prepared before `apply` checks a
        // lowering against `defined` and `live`, and never over an item the program defines (the
        // prefix was allocated around all of them). A binding no installed item ends up naming is
        // unreachable and is not printed.
        let constants: BTreeSet<&String> = lowered
            .iter()
            .filter_map(|(_, result, _, _)| result.as_ref().ok())
            .flat_map(|lowering| &lowering.bigints)
            .collect();
        let mut added_bigints = false;
        let support = match &synth.bigint_names {
            Some(names) if !constants.is_empty() => names.support(self.opts).to_vec(),
            _ => Vec::new(),
        };
        let hoisted = constants.into_iter().filter_map(|digits| {
            synth
                .bigint_names
                .as_ref()
                .and_then(|names| names.item(digits, self.opts))
        });
        for constant in support.into_iter().chain(hoisted) {
            self.defined.insert(constant.name.clone());
            self.live.insert(constant.name.clone());
            match self.table.entry(constant.name.clone()) {
                std::collections::btree_map::Entry::Vacant(slot) => {
                    slot.insert(constant);
                    added_bigints = true;
                }
                std::collections::btree_map::Entry::Occupied(slot) => self.dcx.err(format!(
                    "rustc_codegen_js: the BigInt constant hoist allocated the name `{}`, which the \
                     program already defines; this is a compiler bug, please report it",
                    slot.key().as_str()
                )),
            }
        }
        let mut added_bstr_consts = false;
        for bs_item in synth.bstr_const_items {
            if let std::collections::btree_map::Entry::Vacant(slot) =
                self.table.entry(bs_item.name.clone())
            {
                slot.insert(bs_item);
                added_bstr_consts = true;
            }
        }
        added_items || added_bigints || added_bstr_consts
    }

    /// Stage 7: apply every lowered declaration into `self.table`, emit diagnostics for any
    /// declined item, install required runtime helper items, and assemble the final [`LaneRun`].
    fn commit_outcomes(
        self,
        result: LoweringResult,
        stage_b1: &StageB1,
        stage_b2: &StageB2,
        added_items: bool,
    ) -> LaneRun {
        let mut passes = Passes::default();
        let mut range_asserts: u64 = stage_b1.o_range_asserts;
        let mut range_comparisons: u64 = stage_b1.o_range_comparisons;
        let mut witnesses_recorded: u64 = u64::from(
            stage_b1.o_stats.witnesses_recorded + stage_b1.o_stats.inline.witnesses_recorded,
        );
        let mut witnesses_failed: u64 =
            u64::from(stage_b1.o_stats.witnesses_failed + stage_b1.o_stats.inline.witnesses_failed);
        let prepared_commits = crate::profile::time("lane.S7.prepare_commits", || {
            prepare_commits(
                self.table,
                &self.defined,
                &self.live,
                self.opts,
                self.indexes.fat_str,
                self.indexes.plain_box_only,
                &stage_b1.fat_region,
                &stage_b2.plan,
                &stage_b1.fat_str_opt,
                result.lowered,
            )
        });
        let mut outcomes = BTreeMap::new();
        for prepared in prepared_commits {
            range_asserts += u64::from(prepared.stats.asserts_removed);
            range_comparisons += u64::from(prepared.stats.range_comparisons_folded);
            witnesses_recorded += u64::from(prepared.stats.witnesses_recorded);
            witnesses_failed += u64::from(prepared.stats.witnesses_failed);
            let Some(item) = self.table.get_mut(&prepared.name) else {
                continue;
            };
            let class = item
                .jir
                .summary
                .as_ref()
                .map(|s| s.class)
                .unwrap_or_default();
            let bytes_baseline = item.js.len();
            let mut host_args = prepared.stats.host_args.clone();
            let mut slice_iterator_final_emitted = 0;
            let disposition = match prepared.action {
                CommitAction::Missing => continue,
                CommitAction::Declined(decline) => LaneDisposition::Fallback {
                    decline,
                    refs_equal: true,
                },
                CommitAction::Applied(ready) => {
                    let applied = ready.install(item);
                    if self.opts.applies(OptimizerPass::AstDce) {
                        host_args.final_emitted = prepared.stats.host_args.would_lower;
                        slice_iterator_final_emitted =
                            prepared.stats.slice_iterator_loops_would_lower;
                    }
                    record_applied_passes(
                        &mut passes,
                        item,
                        &prepared.name,
                        &prepared.stats,
                        &stage_b1.o_stats,
                        self.opts,
                    );
                    LaneDisposition::Jir {
                        bytes_jir: applied.bytes,
                        bytes_min: applied.bytes_min,
                        refs_equal: !applied.refs_changed,
                    }
                }
                CommitAction::Refused { message, decline } => {
                    self.dcx.err(message);
                    LaneDisposition::Fallback {
                        decline,
                        refs_equal: false,
                    }
                }
            };
            let outcome = LaneOutcome {
                name: prepared.name.clone(),
                class,
                disposition,
                bytes_baseline,
                alloc_json: prepared.alloc,
                js_alloc_json: prepared.js_alloc_json,
                host_args,
                slice_iterator_would_lower: prepared.stats.slice_iterator_loops_would_lower,
                slice_iterator_final_emitted,
            };
            outcomes.insert(prepared.name, outcome);
        }

        // JIR is the only lowering lane: any offered item that fails to lower is a hard link error.
        for outcome in outcomes.values().filter(|o| !o.is_jir()) {
            let mut diag = self.dcx.struct_err(format!(
                "rustc_codegen_js: JIR lowering of `{}` failed ({:?})",
                outcome.name.as_str(),
                outcome.decline()
            ));
            if let Some(item) = self.table.get(&outcome.name) {
                diag.note(format!("in `{}`", item.debug_path));
            }
            diag.emit();
        }

        let referenced: BTreeSet<JsName> = self
            .table
            .values()
            .flat_map(|item| item.refs.iter().cloned())
            .collect();
        let existing: BTreeSet<JsName> = self.table.keys().cloned().collect();
        let helper_items = crate::lower::js::i64_pair::needed_helper_items(&referenced, &existing);
        let soa_helper_items = crate::lower::js::soa::needed_helper_items(
            &result.final_soa_plan,
            &referenced,
            &existing,
        );
        let added_items = added_items || !helper_items.is_empty() || !soa_helper_items.is_empty();
        for helper in helper_items.into_iter().chain(soa_helper_items) {
            if let std::collections::btree_map::Entry::Vacant(slot) =
                self.table.entry(helper.name.clone())
            {
                slot.insert(helper);
            }
        }

        // When region-scoped `fat_str` kept every root/export outside `R` and zero hybrid
        // `str_bytes` / `bytes_str` helpers remain in any live item, report `fat_str = false` to
        // `link.rs` so host export facades use fast `StrHostMode::Bytes`.
        let leftover_hybrid =
            if stage_b1.fat_region.enabled && crate::lower::bstr::enabled_for(self.opts) {
                self.live.iter().find_map(|name| {
                    let item = self.table.get(name)?;
                    let helper = crate::lower::bstr::leftover_helper(&item.js)?;
                    Some((name.as_str().to_owned(), helper))
                })
            } else {
                None
            };
        if let Some((ref bad_name, helper)) = leftover_hybrid {
            if std::env::var("RCGJS_STR_PROV_DEBUG").is_ok() {
                eprintln!(
                    "[str-prov.region] keeping fat_str=true: live item `{bad_name}` has `{helper}`"
                );
            }
        }
        let final_fat_str = if stage_b1.fat_region.enabled
            && crate::lower::bstr::enabled_for(self.opts)
            && leftover_hybrid.is_none()
        {
            false
        } else {
            self.indexes.fat_str
        };

        LaneRun {
            outcomes,
            passes,
            o: stage_b1.o_stats.clone(),
            range_asserts,
            range_comparisons,
            witnesses_recorded,
            witnesses_failed,
            abi_json: stage_b2.plan.json(true),
            // The representation plan's accounting (Phase 4, D12): present whenever its analysis
            // ran.
            repr: stage_b1.repr_ran.then(|| stage_b1.repr.block.clone()),
            plan_retries: result.plan_retries,
            added_items,
            byte_views: self.indexes.byte_views,
            native_vec_enabled: self.indexes.heap.native_vec_enabled,
            fat_str: final_fat_str,
            heap: self.indexes.heap,
        }
    }
}

/// Records pass counts and item optimization metadata for a successfully applied item.
fn record_applied_passes(
    passes: &mut Passes,
    item: &mut LinkItem,
    name: &JsName,
    stats: &OptStats,
    o_stats: &OGroup,
    opts: &Opts,
) {
    // What `js-opt-report`'s `passes.applied` reads: a pass is applied to an item only when it
    // changed the item AND that item's lowering is what was printed.
    if stats.sroa_changed {
        passes.would_apply.sroa += 1;
        if opts.applies(OptimizerPass::Sroa) {
            passes.applied.sroa += 1;
            item.optimization.applied.insert("sroa".to_owned());
        }
    }
    if stats.ast_dce_changed || o_stats.dce_items.contains(name) {
        passes.would_apply.ast_dce += 1;
        if opts.applies(OptimizerPass::AstDce) {
            passes.applied.ast_dce += 1;
            item.optimization.applied.insert("ast-dce".to_owned());
        }
    }
    // The O group's item counts. Only the lane sidecar carries them: the report's `passes.applied`
    // names are v1's five, and `inline`/`devirt` are not among them, so `item.optimization` is left
    // alone.
    if o_stats.inline.items.contains(name) {
        passes.would_apply.inline += 1;
        if opts.applies(OptimizerPass::AstDce) {
            passes.applied.inline += 1;
        }
    }
    if o_stats.devirt.items.contains(name) {
        passes.would_apply.devirt += 1;
        if opts.applies(OptimizerPass::AstDce) {
            passes.applied.devirt += 1;
        }
    }
}

/// Recomputes the reachable byte-view policy, heap plan, and post-SSA SMI `u32` fields together
/// so the `raw_byte_derefs` guard cannot drift between initial lowering and retries.
fn remove_repr_bodies(
    funcs: &mut BTreeMap<JsName, Result<Func, Decline>>,
    repr_bodies: &BTreeMap<JsName, NativeBody>,
) -> BTreeMap<JsName, Result<Func, Decline>> {
    let mut excluded = BTreeMap::new();
    for name in repr_bodies.keys() {
        if let Some(entry) = funcs.remove(name) {
            excluded.insert(name.clone(), entry);
        }
    }
    excluded
}

fn refresh_heap_analyses(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<Func, Decline>>,
    native_bodies: &BTreeMap<JsName, NativeBody>,
    opts: &Opts,
    enum_plan: &EnumReprPlan,
    fat_str: bool,
    str_prov_string_obs: bool,
) -> (ByteViewPlan, HeapPlan, bool) {
    let byte_views =
        crate::analysis::byte_views::analyze_reachable(table, funcs, native_bodies, &opts.roots);
    let analysis = crate::analysis::heap::analyze_reachable_with_str_prov_ex(
        table,
        funcs,
        native_bodies,
        opts,
        byte_views,
        fat_str,
        str_prov_string_obs,
    );
    let mut heap = analysis.plan;
    heap.smi_u32_fields = if byte_views.raw_byte_derefs {
        BTreeSet::new()
    } else {
        crate::analysis::heap::filter_smi_u32_fields_post_ssa(
            table,
            funcs,
            &enum_plan.smi_u32_fields,
        )
    };
    (byte_views, heap, analysis.plain_box_only)
}

/// What every lowering of one lane pass shares: the options and the program-wide indexes/analyses.
pub(super) struct Ctx<'a> {
    pub(super) opts: &'a Opts,
    pub(super) items: &'a ItemIndex,
    pub(super) drop_glue: &'a DropGlueIndex,
    pub(super) vtables: &'a VtableIndex,
    pub(super) byte_views: ByteViewPlan,
    pub(super) heap: &'a HeapPlan,
    pub(super) fat_str: bool,
    pub(super) track_panic_unwind: bool,
}

/// The names the lane offers to the lowerer, sorted and deduplicated.
///
/// `reachable` is a walk order; the sidecar and the binary search over its rows are by name. An
/// item is offered when it carries a decoded body, its class is promoted, it is not on the allow
/// list, and `js-lane-only` (when given) names it — see the file header.
fn offered(table: &BTreeMap<JsName, LinkItem>, reachable: &[JsName], opts: &Opts) -> Vec<JsName> {
    let only: BTreeSet<&str> = opts.lane_only.iter().map(String::as_str).collect();
    let mut names: Vec<JsName> = reachable
        .iter()
        .filter(|name| {
            let Some(item) = table.get(*name) else {
                return false;
            };
            // A body the link step decoded is the whole of what the lowerer can be given: an item
            // without one was never encoded (it is synthesized) and is not a lane decision at all.
            let (Some(_), Some(summary), Some(_)) = (
                item.jir.body.as_ref(),
                item.jir.summary.as_ref(),
                item.jir.interns(),
            ) else {
                return false;
            };
            opts.lane_classes.contains(summary.class)
                && (only.is_empty() || only.contains(name.as_str()))
        })
        .cloned()
        .collect();
    names.sort();
    names.dedup();
    names
}

/// One item's declaration, or the decline that stopped it, what the passes did to it, and its
/// alloc-site accounting as the sidecar's `alloc` block (`None` for an item with no `Func`).
type Lowered = (
    JsName,
    Result<LoweredItem, Decline>,
    OptStats,
    Option<String>,
);

/// The lowerer's view of one item, or `None` when the item is not a lane decision.
pub(super) fn lower_input<'a>(
    name: &'a JsName,
    item: &'a LinkItem,
    ctx: &Ctx<'a>,
    spills: &'a [JsName],
) -> Option<LowerInput<'a>> {
    lower_input_with_retargets(name, item, ctx, spills, crate::lower::EMPTY_CALL_RETARGETS)
}

fn lower_input_with_retargets<'a>(
    name: &'a JsName,
    item: &'a LinkItem,
    ctx: &Ctx<'a>,
    spills: &'a [JsName],
    call_retargets: &'a crate::lower::CallRetargets,
) -> Option<LowerInput<'a>> {
    let interns = item.jir.interns()?;
    Some(LowerInput {
        name,
        summary: item.jir.summary.as_ref()?,
        body: item.jir.body.as_ref()?,
        origins: item.jir.origins.as_ref(),
        interns,
        table: &interns.types,
        opts: ctx.opts,
        items: ctx.items,
        drop_glue: ctx.drop_glue,
        vtables: ctx.vtables,
        spills,
        abi: None,
        final_lowering: false,
        call_retargets,
        bigints: None,
        byte_views: ctx.byte_views,
        heap: Some(ctx.heap),
        nested_clone: crate::lower::NestedClone::default(),
        fat_str: ctx.fat_str,
        track_panic_unwind: ctx.track_panic_unwind,
    })
}

/// Compact local measurements for one lowered function during Phase B2 ABI screening.
struct LocalLowering {
    bytes: u64,
    alloc: (u64, u64, u64),
    direct_calls: BTreeSet<JsName>,
    loop_calls: BTreeSet<JsName>,
}

impl LocalLowering {
    fn from_measured(measured: crate::plan::cost::MeasuredItem, opts: &Opts) -> Self {
        let sites = &measured.sites;
        let to_names = |callees: &BTreeSet<String>| {
            callees
                .iter()
                .map(|callee| JsName::new(callee.clone()))
                .collect()
        };
        let mut decl = measured.lowered.decl;
        crate::minify::shorten_locals_for_measurement(&mut decl);
        let bytes = jsast::program_to_string_with_str_repr(
            std::slice::from_ref(&decl),
            jsast::Style::Compact,
            opts.ecma_target,
            opts.str_repr,
        )
        .len() as u64;
        Self {
            bytes,
            alloc: (sites.total(), sites.in_loop(), measured.alloc_term),
            direct_calls: to_names(sites.direct_calls()),
            loop_calls: to_names(sites.loop_calls()),
        }
    }
}

/// Computes transitively loop-called function names directly from JIR-R CFGs so local ABI
/// screening does not have to lower untouched functions.
fn compute_hot_items(
    source_table: &BTreeMap<JsName, LinkItem>,
    source_funcs: &BTreeMap<JsName, Result<Func, Decline>>,
) -> BTreeSet<JsName> {
    let mut direct_calls: BTreeMap<JsName, BTreeSet<JsName>> = BTreeMap::new();
    let mut hot_work: Vec<JsName> = Vec::new();
    for (name, entry) in source_funcs {
        let Ok(func) = entry else { continue };
        let Some(interns) = source_table.get(name).and_then(|item| item.jir.interns()) else {
            continue;
        };
        let looping = crate::opt::cfg::Cfg::of(func).looping_blocks();
        let mut callees = BTreeSet::new();
        for block in &func.blocks {
            let in_loop = looping.get(block.id.0 as usize).copied().unwrap_or(false);
            for op in block.all_ops() {
                let link_name = match &op.kind {
                    crate::jir::repr::OpKind::Call {
                        callee: crate::jir::semantic::Callee::Direct { link_name, .. },
                        ..
                    }
                    | crate::jir::repr::OpKind::Drop {
                        glue: crate::jir::semantic::DropGlue::Direct { link_name, .. },
                        ..
                    } => *link_name,
                    _ => continue,
                };
                if let Some(callee_str) = interns.str(link_name) {
                    let callee_name = JsName::new(callee_str.to_owned());
                    if in_loop {
                        hot_work.push(callee_name.clone());
                    }
                    callees.insert(callee_name);
                }
            }
        }
        if !callees.is_empty() {
            direct_calls.insert(name.clone(), callees);
        }
    }
    let mut hot_items = BTreeSet::new();
    while let Some(name) = hot_work.pop() {
        if hot_items.contains(&name) {
            continue;
        }
        if let Some(callees) = direct_calls.get(&name) {
            hot_work.extend(callees.iter().cloned());
        }
        hot_items.insert(name);
    }
    hot_items
}

/// All non-clone function names whose bodies are affected by `abi`.
fn affected_non_clone_names(abi: &AbiPlan) -> BTreeSet<JsName> {
    let mut affected: BTreeSet<JsName> = BTreeSet::new();
    affected.extend(abi.touched_names().iter().cloned());
    affected.extend(abi.retargeted_callers().cloned());
    affected.extend(abi.site_retargeted_callers().cloned());
    affected.extend(abi.target_names().cloned());
    for clone in abi.clones().keys() {
        affected.remove(clone);
    }
    affected
}

/// Local-delta physical ABI screener: precomputes untouched baseline lowerings in parallel and
/// then lowers only the functions touched by each economic group after its ABI rewrite.
struct LocalAbiScreener<'a> {
    source_table: &'a BTreeMap<JsName, LinkItem>,
    source_funcs: &'a BTreeMap<JsName, Result<Func, Decline>>,
    ctx: &'a Ctx<'a>,
    has_native_map: bool,
    fat_region: &'a InstalledFatRegion,
    hot_items: BTreeSet<JsName>,
    baseline_cache: BTreeMap<JsName, Option<LocalLowering>>,
}

impl<'a> LocalAbiScreener<'a> {
    fn new(
        source_table: &'a BTreeMap<JsName, LinkItem>,
        source_funcs: &'a BTreeMap<JsName, Result<Func, Decline>>,
        ctx: &'a Ctx<'a>,
        has_native_map: bool,
        fat_region: &'a InstalledFatRegion,
        candidate: &AbiPlan,
    ) -> Self {
        let hot_items = compute_hot_items(source_table, source_funcs);
        let mut ordered: Vec<JsName> = affected_non_clone_names(candidate).into_iter().collect();
        ordered.sort_by(|a, b| {
            let blocks = |name: &JsName| {
                source_funcs
                    .get(name)
                    .and_then(|entry| entry.as_ref().ok())
                    .map_or(0, |func| func.blocks.len())
            };
            blocks(b).cmp(&blocks(a)).then_with(|| a.cmp(b))
        });
        let empty_abi = AbiPlan::default();
        let lowered = crate::par::map(&ordered, |name| {
            source_funcs
                .get(name)
                .and_then(|entry| entry.as_ref().ok())
                .and_then(|func| {
                    let item = source_table.get(name)?;
                    let is_fat = fat_region.is_fat(name, ctx.fat_str, None);
                    let plan_retargets = empty_abi.call_retargets(name);
                    let merged = fat_region.merged_retargets(is_fat, plan_retargets);
                    let retargets = merged.as_ref().unwrap_or(plan_retargets);
                    let mut input = lower_input_with_retargets(
                        name,
                        item,
                        ctx,
                        empty_abi.spill_names(),
                        retargets,
                    )?;
                    input.fat_str = is_fat;
                    input.vtables = fat_region.vtables_for(is_fat, ctx.vtables);
                    input.abi = Some(&empty_abi);
                    input.nested_clone.map = has_native_map;
                    crate::profile::bump(crate::profile::Counter::LowerPhysical);
                    crate::plan::cost::lower_item(&input, func)
                        .ok()
                        .map(|m| LocalLowering::from_measured(m, ctx.opts))
                })
        });
        let baseline_cache = ordered.into_iter().zip(lowered).collect();
        Self {
            source_table,
            source_funcs,
            ctx,
            has_native_map,
            fat_region,
            hot_items,
            baseline_cache,
        }
    }

    fn baseline_lowering(&self, name: &JsName) -> Option<&LocalLowering> {
        self.baseline_cache.get(name).and_then(Option::as_ref)
    }

    /// Computes the uncompressed local minified-byte and allocation deltas over only the
    /// functions touched by `abi` (plus any private clones and spill registers it adds).
    fn screen_local(&self, abi: &AbiPlan) -> Option<crate::plan::physical_cost::LocalDelta> {
        crate::profile::bump(crate::profile::Counter::TrialPhysical);
        if abi.is_empty() {
            return Some(crate::plan::physical_cost::LocalDelta::default());
        }

        let affected = affected_non_clone_names(abi);

        let mut clone_items: BTreeMap<JsName, LinkItem> = BTreeMap::new();
        let mut trial_funcs: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::new();
        for name in &affected {
            if let Some(entry) = self.source_funcs.get(name) {
                trial_funcs.insert(name.clone(), entry.clone());
            }
        }
        abi.install_clones_into(
            self.source_table,
            self.source_funcs,
            &mut clone_items,
            &mut trial_funcs,
        );
        abi.rewrite_subset(&mut trial_funcs, self.source_table, &clone_items);

        let mut after_lowerings: BTreeMap<JsName, LocalLowering> = BTreeMap::new();
        let lower_one =
            |name: &JsName, entry: &Result<Func, Decline>| -> Result<Option<LocalLowering>, ()> {
                let Ok(func) = entry else {
                    return if abi.touches(name) { Err(()) } else { Ok(None) };
                };
                let Some(item) = clone_items
                    .get(name)
                    .or_else(|| self.source_table.get(name))
                else {
                    return Err(());
                };
                let is_fat = self.fat_region.is_fat(name, self.ctx.fat_str, Some(abi));
                let plan_retargets = abi.call_retargets(name);
                let merged = self.fat_region.merged_retargets(is_fat, plan_retargets);
                let retargets = merged.as_ref().unwrap_or(plan_retargets);
                let Some(mut input) =
                    lower_input_with_retargets(name, item, self.ctx, abi.spill_names(), retargets)
                else {
                    return Err(());
                };
                input.fat_str = is_fat;
                input.vtables = self.fat_region.vtables_for(is_fat, self.ctx.vtables);
                input.abi = Some(abi);
                input.nested_clone.map = self.has_native_map;
                crate::profile::bump(crate::profile::Counter::LowerPhysical);
                match crate::plan::cost::lower_item(&input, func) {
                    Ok(measured) => Ok(Some(LocalLowering::from_measured(measured, self.ctx.opts))),
                    Err(_) if abi.touches(name) => Err(()),
                    Err(_) => Ok(None),
                }
            };
        if trial_funcs.len() >= 64 && crate::par::num_threads() > 1 {
            // Giant ABI-connected parser clusters (hundreds of mutually recursive functions)
            // would otherwise serialize all of `lane.B2.physical` on a single core. Lower them
            // heaviest-first across all cores with early abort on any touched-item decline.
            let mut work: Vec<(&JsName, &Result<Func, Decline>)> = trial_funcs.iter().collect();
            work.sort_by(|(na, ea), (nb, eb)| {
                let blocks = |e: &Result<Func, Decline>| e.as_ref().map_or(0, |f| f.blocks.len());
                blocks(eb).cmp(&blocks(ea)).then_with(|| na.cmp(nb))
            });
            let aborted = std::sync::atomic::AtomicBool::new(false);
            let results = crate::par::map(&work, |&(name, entry)| {
                if aborted.load(std::sync::atomic::Ordering::Relaxed) {
                    return Err(());
                }
                let res = lower_one(name, entry);
                if res.is_err() {
                    aborted.store(true, std::sync::atomic::Ordering::Relaxed);
                }
                res
            });
            for ((name, _), res) in work.into_iter().zip(results) {
                match res {
                    Ok(Some(lowering)) => {
                        after_lowerings.insert(name.clone(), lowering);
                    }
                    Ok(None) => {}
                    Err(()) => return None,
                }
            }
        } else {
            for (name, entry) in &trial_funcs {
                match lower_one(name, entry) {
                    Ok(Some(lowering)) => {
                        after_lowerings.insert(name.clone(), lowering);
                    }
                    Ok(None) => {}
                    Err(()) => return None,
                }
            }
        }

        let weight_alloc = self.ctx.opts.weight_alloc;
        let mut before_min: u64 = 0;
        let mut delta_min: i64 = abi
            .spill_items()
            .iter()
            .map(|item| item.js.len() as i64)
            .sum();
        let mut delta_alloc: i64 = 0;
        let mut delta_loop_alloc: i64 = 0;
        let mut delta_alloc_term: i64 = 0;
        let mut call_graph_changed = false;

        for (name, after) in &after_lowerings {
            let is_clone = clone_items.contains_key(name);
            let hot = self.hot_items.contains(name);
            let (after_alloc, after_lex_loops, after_lex_term) = after.alloc;
            let after_eff_loops = if hot { after_alloc } else { after_lex_loops };
            let after_eff_term =
                propagated_alloc_term(after_alloc, after_lex_term, hot, weight_alloc);
            delta_min += after.bytes as i64;
            delta_alloc += after_alloc as i64;
            delta_loop_alloc += after_eff_loops as i64;
            delta_alloc_term += after_eff_term as i64;

            if is_clone {
                call_graph_changed = true;
            } else {
                let before = self.baseline_lowering(name)?;
                let (before_alloc, before_lex_loops, before_lex_term) = before.alloc;
                let before_eff_loops = if hot { before_alloc } else { before_lex_loops };
                let before_eff_term =
                    propagated_alloc_term(before_alloc, before_lex_term, hot, weight_alloc);
                before_min = before_min.saturating_add(before.bytes);
                delta_min -= before.bytes as i64;
                delta_alloc -= before_alloc as i64;
                delta_loop_alloc -= before_eff_loops as i64;
                delta_alloc_term -= before_eff_term as i64;
                if before.direct_calls != after.direct_calls
                    || before.loop_calls != after.loop_calls
                {
                    call_graph_changed = true;
                }
            }
        }

        Some(crate::plan::physical_cost::LocalDelta {
            before_min,
            delta_min,
            delta_alloc,
            delta_loop_alloc,
            delta_alloc_term,
            call_graph_changed,
        })
    }
}

/// Charges every allocation in a transitively loop-called item at depth one or deeper.
///
/// The declaration-local term already carries exact higher lexical depths, so propagation is a
/// lower bound rather than a replacement. Keeping this calculation beside the final direct-call
/// closure makes `loop_allocations` and the balanced profile's score describe the same emitted
/// program.
pub(super) fn propagated_alloc_term(
    allocations: u64,
    lexical_term: u64,
    transitively_hot: bool,
    weight_alloc: u64,
) -> u64 {
    if transitively_hot {
        lexical_term.max(allocations.saturating_mul(weight_alloc).saturating_mul(4))
    } else {
        lexical_term
    }
}

/// Phase A: the JIR-R of every offered **function**, or the decline that stopped it.
/// When `std::panicking::set_hook` is unreachable in the whole-program link graph, no custom
/// panic hook can ever be installed at runtime. Folding `std::panicking::has_custom_hook() -> bool`
/// (and its direct call sites) to `false` lets Phase O eliminate the dead `invoke_custom_hook` /
/// `PANIC_HOOK_CUSTOM` / `PanicHookInfo` / `<&str as Any>` branches before `str_provenance` and
/// `heap` analyses run.
fn fold_unused_custom_panic_hook(
    table: &mut BTreeMap<JsName, LinkItem>,
    live: &BTreeSet<JsName>,
    funcs: &mut BTreeMap<JsName, Result<Func, Decline>>,
) {
    let is_std_panicking_item = |item: &LinkItem, tail: &str| {
        item.crate_name == "std"
            && (item.debug_path == tail
                || item
                    .debug_path
                    .strip_prefix("std::")
                    .is_some_and(|rest| rest == tail))
    };
    let hook_install_reachable = live.iter().any(|name| {
        table.get(name).is_some_and(|item| {
            item.crate_name == "std"
                && (item.debug_path.ends_with("::set_hook")
                    || item.debug_path.ends_with("::update_hook"))
        })
    });
    if hook_install_reachable {
        return;
    }
    let has_custom_names: BTreeSet<JsName> = live
        .iter()
        .filter(|name| {
            table
                .get(*name)
                .is_some_and(|item| is_std_panicking_item(item, "panicking::has_custom_hook"))
        })
        .cloned()
        .collect();
    if has_custom_names.is_empty() {
        return;
    }
    let mut folded_names: BTreeSet<JsName> = BTreeSet::new();
    for name in &has_custom_names {
        let Some(Ok(func)) = funcs.get_mut(name) else {
            continue;
        };
        if !func.params.is_empty() {
            continue;
        }
        let Some(item) = table.get_mut(name) else {
            continue;
        };
        let is_bool_ret = item.jir.interns().is_some_and(|interns| {
            matches!(
                interns.types.get(func.sig.result).map(|d| &d.kind),
                Some(rcgjs_object::jir::types::TypeKind::Bool)
            )
        });
        if !is_bool_ret {
            continue;
        }
        let origin = func
            .blocks
            .get(rcgjs_object::jir::repr::RBlockId(0))
            .and_then(|b| b.plain_ops.first().map(|op| op.origin))
            .unwrap_or(rcgjs_object::jir::OriginId(0));
        let mut values = rcgjs_object::index_vec::IndexVec::new();
        let ret_val = values.push(rcgjs_object::jir::repr::ValueDef {
            ty: func.sig.result,
            carrier: rcgjs_object::jir::repr::Carrier::Baseline,
            origin,
        });
        let mut blocks = rcgjs_object::index_vec::IndexVec::new();
        blocks.push(rcgjs_object::jir::repr::RBlock {
            id: rcgjs_object::jir::repr::RBlockId(0),
            params: Vec::new(),
            plain_ops: vec![rcgjs_object::jir::repr::Op {
                result: Some(ret_val),
                origin,
                kind: rcgjs_object::jir::repr::OpKind::Const(
                    rcgjs_object::jir::semantic::ConstTree::Scalar { bits: 0, bytes: 1 },
                ),
            }],
            term: rcgjs_object::jir::repr::RTerm::Return(Some(ret_val)),
        });
        func.sig.abi.inline = rcgjs_object::jir::semantic::InlineHint::Always;
        func.values = values;
        func.cells = rcgjs_object::index_vec::IndexVec::new();
        func.blocks = blocks;
        item.refs.clear();
        folded_names.insert(name.clone());
    }
    if folded_names.is_empty() {
        return;
    }
    if std::env::var_os("RCGJS_STR_PROV_DEBUG").is_some() {
        eprintln!(
            "[panic-hook] folded {} unused `has_custom_hook` symbol(s) to false",
            folded_names.len()
        );
    }
    // Directly substitute calls to folded `has_custom_hook()` with `false` even inside `#[cold]`
    // panic functions so Phase O CFG simplification immediately removes dead hook branches.
    for (fname, res) in funcs.iter_mut() {
        let Ok(func) = res else {
            continue;
        };
        let Some(interns) = table.get(fname).and_then(|it| it.jir.interns()) else {
            continue;
        };
        for block in &mut func.blocks {
            for op in &mut block.plain_ops {
                if let rcgjs_object::jir::repr::OpKind::Call {
                    callee: Callee::Direct { link_name, .. },
                    args,
                    ..
                } = &op.kind
                {
                    if args.is_empty()
                        && interns
                            .str(*link_name)
                            .is_some_and(|s| folded_names.contains(s))
                    {
                        op.kind = rcgjs_object::jir::repr::OpKind::Const(
                            rcgjs_object::jir::semantic::ConstTree::Scalar { bits: 0, bytes: 1 },
                        );
                    }
                }
            }
            let replace_invoke = match &block.term {
                rcgjs_object::jir::repr::RTerm::Invoke { op, normal, .. } => match &op.kind {
                    rcgjs_object::jir::repr::OpKind::Call {
                        callee: Callee::Direct { link_name, .. },
                        args,
                        ..
                    } if args.is_empty()
                        && interns
                            .str(*link_name)
                            .is_some_and(|s| folded_names.contains(s)) =>
                    {
                        Some((op.result, op.origin, normal.0, normal.1.clone()))
                    }
                    _ => None,
                },
                _ => None,
            };
            if let Some((result, origin, normal_block, normal_args)) = replace_invoke {
                block.plain_ops.push(rcgjs_object::jir::repr::Op {
                    result,
                    origin,
                    kind: rcgjs_object::jir::repr::OpKind::Const(
                        rcgjs_object::jir::semantic::ConstTree::Scalar { bits: 0, bytes: 1 },
                    ),
                });
                block.term = rcgjs_object::jir::repr::RTerm::Goto(normal_block, normal_args);
            }
        }
    }
}

///
/// A `static` and a vtable are absent: they have no `Func`, and phase C lowers them from the
/// body's own tree.
pub(super) fn build_funcs(
    table: &BTreeMap<JsName, LinkItem>,
    names: &[JsName],
    ctx: &Ctx<'_>,
) -> BTreeMap<JsName, Result<Func, Decline>> {
    let mut eligible: Vec<(&JsName, &LinkItem)> = names
        .iter()
        .filter_map(|name| {
            let item = table.get(name)?;
            let body = item.jir.body.as_ref()?;
            if item.jir.summary.is_none()
                || item.jir.interns().is_none()
                || !body.kind.is_function()
            {
                return None;
            }
            Some((name, item))
        })
        .collect();
    eligible.sort_by(|(a_name, a_item), (b_name, b_item)| {
        let blocks = |item: &LinkItem| {
            item.jir
                .body
                .as_ref()
                .and_then(crate::jir::Body::as_function)
                .map_or(0, |(_, blocks)| blocks.len())
        };
        blocks(b_item)
            .cmp(&blocks(a_item))
            .then_with(|| a_name.cmp(b_name))
    });
    let built = crate::par::map(&eligible, |&(name, item)| {
        // Phase A never prints, so the register names it would print are not needed here.
        let input = lower_input(name, item, ctx, &[]).expect("eligible item has JIR inputs");
        crate::lower::build_func(&input)
    });
    eligible
        .into_iter()
        .zip(built)
        .map(|((name, _), res)| (name.clone(), res))
        .collect()
}

fn opt_debug_func() -> Option<&'static str> {
    static FILTER: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    FILTER
        .get_or_init(|| std::env::var("RCGJS_OPT_DEBUG_FUNC").ok())
        .as_deref()
}

fn repr_debug_solve() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("RCGJS_REPR_DEBUG_SOLVE").is_ok())
}

/// Shared immutable inputs for [`prepare_opt_func`].
struct OptFuncCx<'a> {
    opts: &'a Opts,
    bounds_facts: Option<&'a ProgramBoundsFacts>,
    effects: Option<&'a EffectsSummaries>,
}

/// Shared immutable inputs for Phase C [`lower_all`].
struct LowerAllCx<'a> {
    table: &'a BTreeMap<JsName, LinkItem>,
    names: &'a [JsName],
    ctx: &'a Ctx<'a>,
    plan: &'a AbiPlan,
    repr: &'a ReprOutcome,
    soa: &'a SoaPlan,
    fat_region: &'a InstalledFatRegion,
    effects: Option<&'a EffectsSummaries>,
    defined: &'a BTreeSet<JsName>,
    live: &'a BTreeSet<JsName>,
    fault: Option<&'a str>,
    bigints: Option<&'a crate::lower::bigint::BigIntNames>,
}

/// Runs the per-function optimizer and (when lane telemetry is requested) alloc-site counter for
/// one item in Phase C.
fn prepare_opt_func(
    name: &JsName,
    func: &mut Func,
    interns: &crate::jir::Interns,
    opt_cx: &OptFuncCx<'_>,
) -> Result<(OptStats, Option<String>), Decline> {
    let mut stats = OptStats::default();
    let saved = crate::opt::witness::enabled().then(|| func.clone());
    let outcome = crate::opt::pipeline::optimize_with_facts_and_effects(
        func,
        &interns.types,
        interns,
        opt_cx.opts,
        opt_cx.bounds_facts,
        opt_cx.effects,
        &mut stats,
    );
    match outcome {
        Err(Decline::Proof(_)) if saved.is_some() => {
            *func = saved.expect("checked above");
            let recorded = stats.witnesses_recorded;
            let failed = stats.witnesses_failed.max(1);
            stats = OptStats {
                witnesses_recorded: recorded,
                witnesses_failed: failed,
                ..OptStats::default()
            };
            let alloc = opt_cx
                .opts
                .needs_lane_telemetry()
                .then(|| crate::analysis::alloc_sites::AllocSites::of(func, interns).to_json());
            Ok((stats, alloc))
        }
        Err(decline) => {
            if opt_debug_func().is_some_and(|filter| name.as_str().contains(filter)) {
                eprintln!("opt-func: {} declined: {decline}", name.as_str());
            }
            Err(decline)
        }
        Ok(()) => {
            // The `RCGJS_O_DEBUG_FUNC` precedent, after the per-item passes: the exact `Func`
            // the alloc analysis counts and the printer prints.
            if opt_debug_func().is_some_and(|filter| name.as_str().contains(filter)) {
                eprintln!("opt-func: {} = {func:#?}", name.as_str());
            }
            let alloc = opt_cx
                .opts
                .needs_lane_telemetry()
                .then(|| crate::analysis::alloc_sites::AllocSites::of(func, interns).to_json());
            Ok((stats, alloc))
        }
    }
}

/// Pre-optimizes all eligible functions and computes whole-program ASCII facts when `js-str=bytes`
/// is enabled.
fn prepare_bstr_ascii(
    lcx: &LowerAllCx<'_>,
    funcs: &mut BTreeMap<JsName, Result<Func, Decline>>,
    opt_cx: &OptFuncCx<'_>,
    prepared_meta: &mut BTreeMap<JsName, (OptStats, Option<String>)>,
) -> crate::analysis::ascii::AsciiFacts {
    let mut work: Vec<(JsName, Func, &crate::jir::Interns)> = Vec::new();
    for name in lcx.names {
        if lcx.repr.bodies.contains_key(name)
            || lcx.fat_region.is_fat(name, lcx.ctx.fat_str, Some(lcx.plan))
        {
            continue;
        }
        let Some(item) = lcx.table.get(name) else {
            continue;
        };
        if item.jir.summary.is_none() || item.jir.body.is_none() {
            continue;
        }
        let Some(interns) = item.jir.interns() else {
            continue;
        };
        if !funcs.get(name).is_some_and(Result::is_ok) {
            continue;
        }
        if let Some(Ok(func)) = funcs.remove(name) {
            work.push((name.clone(), func, interns));
        }
    }
    work.sort_by(|(a_name, a_func, _), (b_name, b_func, _)| {
        b_func
            .blocks
            .len()
            .cmp(&a_func.blocks.len())
            .then_with(|| a_name.cmp(b_name))
    });
    let prepared = crate::par::map_owned(work, |(name, mut func, interns)| {
        let res = prepare_opt_func(&name, &mut func, interns, opt_cx);
        (name, func, res)
    });
    for (name, func, res) in prepared {
        match res {
            Ok(meta) => {
                funcs.insert(name.clone(), Ok(func));
                prepared_meta.insert(name, meta);
            }
            Err(decline) => {
                funcs.insert(name, Err(decline));
            }
        }
    }
    let live_funcs: BTreeMap<JsName, &Func> = funcs
        .iter()
        .filter_map(|(name, res)| {
            if lcx.repr.bodies.contains_key(name)
                || lcx.fat_region.is_fat(name, lcx.ctx.fat_str, Some(lcx.plan))
            {
                return None;
            }
            res.as_ref().ok().map(|f| (name.clone(), f))
        })
        .collect();
    let roots: BTreeSet<JsName> = lcx
        .ctx
        .opts
        .roots
        .iter()
        .map(|r| JsName::new(r.clone()))
        .collect();
    crate::analysis::ascii::compute(
        &live_funcs,
        lcx.table,
        lcx.repr,
        lcx.plan,
        &roots,
        lcx.defined,
        lcx.live,
    )
}

struct LowerWorkItem<'a> {
    idx: usize,
    name: &'a JsName,
    item: &'a LinkItem,
    func: Option<Result<Func, Decline>>,
    prepared: Option<(OptStats, Option<String>)>,
}

fn lower_one_item(
    lcx: &LowerAllCx<'_>,
    opt_cx: &OptFuncCx<'_>,
    ascii: Option<&crate::analysis::ascii::AsciiFacts>,
    work: LowerWorkItem<'_>,
) -> (usize, Lowered, bool) {
    let LowerWorkItem {
        idx,
        name,
        item,
        func,
        prepared,
    } = work;
    let is_fat = lcx.fat_region.is_fat(name, lcx.ctx.fat_str, Some(lcx.plan));
    let plan_retargets = lcx.plan.call_retargets(name);
    let merged = lcx.fat_region.merged_retargets(is_fat, plan_retargets);
    let retargets = merged.as_ref().unwrap_or(plan_retargets);
    let mut input =
        lower_input_with_retargets(name, item, lcx.ctx, lcx.plan.spill_names(), retargets)
            .expect("pre-filtered item has JIR inputs");
    input.fat_str = is_fat;
    input.vtables = lcx.fat_region.vtables_for(is_fat, lcx.ctx.vtables);
    input.abi = Some(lcx.plan);
    input.final_lowering = true;
    input.bigints = lcx.bigints;
    input.nested_clone.map = lcx.repr.has_native_map;
    crate::profile::bump(crate::profile::Counter::LowerFinal);
    let mut stats = OptStats::default();
    let mut alloc = None;
    let mut result = match lcx.repr.bodies.get(name) {
        // A committed standard-operation item: the registry's native body replaces the `Func`
        // whole (Phase 4, D7), exactly like the `RCGJS_REPR_FORCE` harness.
        Some(body) => Ok(native_body_item(
            name,
            body,
            (!lcx.ctx.opts.is_optimized())
                .then_some(lcx.bigints)
                .flatten(),
        )),
        None => match func {
            // A `static` or a vtable: no `Func`, no passes, lowered from its own tree.
            None => lower_item(&input),
            Some(Err(decline)) => Err(decline),
            Some(Ok(mut func)) => {
                let prepared = match prepared {
                    Some(meta) => Ok(meta),
                    None => prepare_opt_func(name, &mut func, input.interns, opt_cx),
                };
                match prepared {
                    Err(decline) => Err(decline),
                    Ok((opt_stats, opt_alloc)) => {
                        stats = opt_stats;
                        alloc = opt_alloc;
                        crate::lower::lower_func_with_plans(
                            &input,
                            &func,
                            (!is_fat).then(|| ascii.map(|a| a.for_item(name))).flatten(),
                            Some(lcx.soa),
                        )
                    }
                }
            }
        },
    };
    if let Err(decline) = &result {
        if opt_debug_func().is_some_and(|filter| name.as_str().contains(filter)) {
            eprintln!("opt-func: {} declined: {decline}", name.as_str());
        }
    }
    let touched = lcx.plan.touches(name) || lcx.repr.touched.contains(name);
    if touched && lcx.fault.is_some_and(|item| name.as_str().contains(item)) {
        result = Err(Decline::Lower(LowerDecline::Other {
            op: OpClass::Region,
            detail: "JSC_JIR_ABI_FAULT".to_owned(),
        }));
    }
    if touched && repr_debug_solve() {
        if let Err(decline) = &result {
            eprintln!("lane-retry: `{}` declined: {decline:?}", name.as_str());
        }
    }
    let soa_touched = !lcx.soa.is_empty() && lcx.soa.item_may_touch_soa(item);
    let item_retry = (touched || soa_touched)
        && match &result {
            Err(_) => true,
            Ok(lowering) => refusal(
                item,
                lowering,
                &refs_of(&lowering.decl, name),
                lcx.defined,
                lcx.live,
            )
            .is_err(),
        };
    (idx, (name.clone(), result, stats, alloc), item_retry)
}

/// Phase C: optimize and print each item. Returns the declarations and whether the run must retry.
///
/// Nothing here touches the table: a retry has to be decided before any item is replaced.
fn lower_all(
    lcx: &LowerAllCx<'_>,
    mut funcs: BTreeMap<JsName, Result<Func, Decline>>,
) -> (Vec<Lowered>, bool) {
    let bounds_facts = lcx.ctx.opts.is_optimized().then(|| {
        crate::analysis::arena::analyze(
            lcx.table,
            &funcs,
            &lcx.repr.bodies,
            lcx.live,
            lcx.ctx.opts,
            lcx.ctx.heap,
        )
    });
    let opt_cx = OptFuncCx {
        opts: lcx.ctx.opts,
        bounds_facts: bounds_facts.as_ref(),
        effects: lcx.effects,
    };
    let mut prepared_meta: BTreeMap<JsName, (OptStats, Option<String>)> = BTreeMap::new();
    let ascii = (lcx.ctx.opts.is_optimized()
        && (!lcx.ctx.fat_str || lcx.fat_region.enabled)
        && crate::lower::bstr::enabled_for(lcx.ctx.opts))
    .then(|| prepare_bstr_ascii(lcx, &mut funcs, &opt_cx, &mut prepared_meta));

    let mut work: Vec<LowerWorkItem<'_>> = Vec::with_capacity(lcx.names.len());
    for name in lcx.names {
        let Some(item) = lcx.table.get(name) else {
            continue;
        };
        if item.jir.interns().is_none() || item.jir.summary.is_none() || item.jir.body.is_none() {
            continue;
        }
        let func = funcs.remove(name);
        let prepared = prepared_meta.remove(name);
        let idx = work.len();
        work.push(LowerWorkItem {
            idx,
            name,
            item,
            func,
            prepared,
        });
    }
    let total = work.len();
    work.sort_by(|a, b| {
        let blocks = |w: &LowerWorkItem<'_>| {
            w.func
                .as_ref()
                .and_then(|res| res.as_ref().ok())
                .map_or(0, |f| f.blocks.len())
        };
        blocks(b).cmp(&blocks(a)).then_with(|| a.idx.cmp(&b.idx))
    });
    let results = crate::par::map_owned(work, |item_work| {
        lower_one_item(lcx, &opt_cx, ascii.as_ref(), item_work)
    });

    let mut ordered: Vec<Option<Lowered>> = (0..total).map(|_| None).collect();
    let mut retry = false;
    for (idx, entry, item_retry) in results {
        retry |= item_retry;
        ordered[idx] = Some(entry);
    }
    let lowered = ordered
        .into_iter()
        .map(|slot| slot.expect("every lowered item populated"))
        .collect();
    (lowered, retry)
}

/// The [`LoweredItem`] of one committed standard-operation body: the registry's statements as a
/// function declaration, its BigInt constants hoisted as `js::function::finish` hoists them, its
/// refs exactly as `finish` reports them (the driver demands equality with the declaration's own
/// identifiers).
fn native_body_item(
    name: &JsName,
    body: &NativeBody,
    bigint_names: Option<&crate::lower::bigint::BigIntNames>,
) -> LoweredItem {
    let mut decl = jsast::function(
        name.as_str().to_owned(),
        body.parameters.clone(),
        body.statements.clone(),
    );
    let mut bigints = BTreeSet::new();
    if let Some(names) = bigint_names {
        crate::lower::bigint::hoist(&mut decl, names, &mut bigints);
    }
    let refs = refs_of(&decl, name);
    LoweredItem {
        decl,
        refs,
        names: Vec::new(),
        loc: None,
        dts: None,
        zombies: Vec::new(),
        js_alloc_origins: Vec::new(),
        bigints,
        hoisted_consts: BTreeMap::new(),
    }
}

/// The item substring `JSC_JIR_ABI_FAULT` names, if any.
///
/// A **test-only** hook, and the only reason it is read in every build rather than behind
/// `debug_assertions` is that the fixtures run the release linker. What it does is make one item
/// the ABI plan rewrote (or any item while a ready driver is selected) decline in phase C,
/// which is the ordinary decline path — the whole run then rebuilds with an empty plan and prints
/// the baseline ABI. It can only ever make the link step keep *less* of a plan, so a build that
/// sets it by accident is slower, never wrong.
fn abi_fault() -> Option<String> {
    std::env::var("JSC_JIR_ABI_FAULT")
        .ok()
        .filter(|item| !item.is_empty())
}

/// Every item of the program by its [`crate::jir::ItemId`], with the JavaScript name and parameter
/// shape a host lowering needs to spell a call to it.
///
/// The index is built once per lane pass, before any item is replaced, for the same reason
/// `defined` is: the loop holds `&mut` on one item of the same table.
pub(super) fn item_index(table: &BTreeMap<JsName, LinkItem>) -> (ItemIndex, DropGlueIndex) {
    let mut index = ItemIndex::new();
    let mut drop_glue = DropGlueIndex::new();
    let (_, core_crate_ids) = crate::link::collect_panic_location_context(table);
    for (name, item) in table {
        let Some(summary) = item.jir.summary.as_ref() else {
            continue;
        };
        let Some(id) = summary.key.item else {
            continue;
        };
        let abi = summary.abi.unwrap_or_default();
        let caller_location_def = item
            .jir
            .body
            .as_ref()
            .zip(item.jir.interns())
            .and_then(|(body, interns)| crate::link::item_caller_location_def(body, interns));
        let is_zst_closure_receiver = item
            .jir
            .body
            .as_ref()
            .and_then(|body| body.signature.arguments.first().copied())
            .zip(item.jir.interns())
            .is_some_and(|(first, interns)| {
                interns.types.is_zst(first)
                    && matches!(
                        crate::lower::js::value::kind(&interns.types, interns.types.peeled(first)),
                        Some(crate::jir::types::TypeKind::Closure { .. })
                    )
            });
        index.insert(
            id,
            ItemEntry {
                name: name.as_str().to_owned(),
                params: abi.parameters as usize,
                abi_known: summary.abi.is_some(),
                result: item.jir.body.as_ref().map(|body| body.signature.result),
                arguments: item
                    .jir
                    .body
                    .as_ref()
                    .map(|body| body.signature.arguments.clone())
                    .unwrap_or_default(),
                caller_location: abi.caller_location,
                caller_location_def,
                is_core: core_crate_ids.contains(&id.definition.crate_id),
                is_zst_closure_receiver,
                standard: match item.jir.body.as_ref().map(|body| body.semantic) {
                    Some(BodySemantic::Standard(operation)) => Some(operation),
                    _ => None,
                },
            },
        );
        // A body that says it IS a type's drop glue is how a host lowering names the glue of a
        // closure or a future it hands to the runtime (`lower/js/host.rs`).
        if let Some(BodySemantic::DropGlue(ty)) = item.jir.body.as_ref().map(|body| body.semantic) {
            drop_glue.insert(ty, name.as_str().to_owned());
        }
    }
    (index, drop_glue)
}

/// Every vtable item of the program by the `(concrete type, principal trait)` pair it is the
/// vtable of, which is what an unsizing coercion to `dyn` names (`lower/js/unsize.rs`).
///
/// Built the same way and for the same reason as [`item_index`]: v1 asked its namer for the name,
/// and the only thing that knows it here is the vtable item itself.
pub(super) fn vtable_index(table: &BTreeMap<JsName, LinkItem>) -> VtableIndex {
    let mut index = VtableIndex::new();
    for (name, item) in table {
        let Some(body) = item.jir.body.as_ref() else {
            continue;
        };
        let crate::jir::BodyKind::Vtable {
            concrete,
            trait_ref,
            ..
        } = &body.kind
        else {
            continue;
        };
        index.insert((*concrete, *trait_ref), name.as_str().to_owned());
    }
    index
}

/// Purely formatted output of [`prepare_apply`], ready to install into a [`LinkItem`].
struct PreparedApply {
    js: String,
    refs: BTreeSet<JsName>,
    map: ItemMap,
    dts: Option<crate::dts::Dts>,
    zombies: Vec<crate::item::FlatZombie>,
    applied: Applied,
}

impl PreparedApply {
    fn install(self, item: &mut LinkItem) -> Applied {
        // The item now references what ITS body references, which is what `stub_missing`, the
        // chunk walk and any later `reach` read. Taken before `shorten_locals` for the reason the
        // backend takes it there: a renamed local is not a new reference.
        item.js = self.js;
        item.refs = self.refs;
        item.map = self.map;
        // A `.d.ts` signature is produced by a type walk the lowerer does not run yet, so `None`
        // means "nothing to say about it" rather than "this item has no signature": the baseline's
        // is kept. `kind`, `linkage` and `order` are never a lane's to change at all — they are
        // what the item IS, and printing it differently does not move it in the program.
        if self.dts.is_some() {
            item.dts = self.dts;
        }
        item.zombies = self.zombies;
        self.applied
    }
}

enum CommitAction {
    Missing,
    Declined(Decline),
    Applied(Box<PreparedApply>),
    Refused { message: String, decline: Decline },
}

struct PreparedCommit {
    name: JsName,
    stats: OptStats,
    alloc: Option<String>,
    js_alloc_json: Option<String>,
    action: CommitAction,
}

/// Fast O(prefix) pre-filter matching `post_opt::coalesce::collect_candidates(..., 221)`:
/// returns `true` iff `decl` is a `FunctionDecl` whose leading `let`/`const` prefix declares at
/// least 221 uninitialized `let` locals.
fn has_coalesce_uninit_threshold(decl: &jsast::Stmt) -> bool {
    let jsast::Stmt::FunctionDecl { body, .. } = decl else {
        return false;
    };
    let mut uninit = 0usize;
    for stmt in body {
        match stmt {
            jsast::Stmt::Let(_, init) => {
                if init.is_none() {
                    uninit += 1;
                    if uninit >= 221 {
                        return true;
                    }
                }
            }
            jsast::Stmt::Lets(decls) => {
                for (_, init) in decls {
                    if init.is_none() {
                        uninit += 1;
                        if uninit >= 221 {
                            return true;
                        }
                    }
                }
            }
            jsast::Stmt::Const(_, _) => {}
            _ => break,
        }
    }
    false
}

fn stmt_shallow_weight(stmt: &jsast::Stmt) -> usize {
    match stmt {
        jsast::Stmt::Lets(decls) => decls.len().max(1),
        jsast::Stmt::Switch(_, cases) => cases.iter().map(|c| c.body.len() + 1).sum::<usize>() + 1,
        jsast::Stmt::LoopForever(_, body) | jsast::Stmt::While(_, body) => {
            body.iter().map(stmt_shallow_weight).sum::<usize>() + 1
        }
        jsast::Stmt::If(_, then_b, else_b) => {
            1 + then_b.len() + else_b.as_ref().map_or(0, Vec::len)
        }
        jsast::Stmt::TryCatch { body, handler, .. } => 1 + body.len() + handler.len(),
        jsast::Stmt::Labeled(_, inner) => stmt_shallow_weight(inner) + 1,
        _ => 1,
    }
}

fn decl_work_weight(item: &LoweredItem) -> usize {
    let body_weight = match &item.decl {
        jsast::Stmt::FunctionDecl { body, .. } => body.iter().map(stmt_shallow_weight).sum(),
        _ => 1,
    };
    body_weight + item.names.len() + item.refs.len()
}

/// Runs the pure per-item rewrite, local coalescing, local shortening, and JS printing passes in
/// parallel while preserving the exact input order for diagnostic reporting and table installation.
#[allow(
    clippy::too_many_arguments,
    reason = "parallel commit preparation reads lane tables, region partition, and ABI plan"
)]
fn prepare_commits(
    table: &BTreeMap<JsName, LinkItem>,
    defined: &BTreeSet<JsName>,
    live: &BTreeSet<JsName>,
    opts: &Opts,
    fat_str: bool,
    plain_box_only: bool,
    fat_region: &InstalledFatRegion,
    plan: &AbiPlan,
    fat_str_opt_base: &FatStrOptCtx,
    lowered: Vec<Lowered>,
) -> Vec<PreparedCommit> {
    let needs_telemetry = opts.needs_lane_telemetry();
    let run_bstr_opt = !crate::lower::js::pass_disabled("bstr_opt");
    let run_post_opt = !crate::lower::js::pass_disabled("post_opt");
    let mut fat_str_opt = fat_str_opt_base.clone();
    if run_bstr_opt && fat_str && opts.is_optimized() && crate::lower::bstr::enabled_for(opts) {
        for (_, res, _, _) in &lowered {
            if let Ok(item) = res {
                if let jsast::Stmt::Const(name, jsast::Expr::Call(callee, args)) = &item.decl {
                    if args.len() == 1
                        && matches!(
                            callee.as_ref(),
                            jsast::Expr::Member(obj, member)
                                if member == "bstr_bytes"
                                    && matches!(obj.as_ref(), jsast::Expr::Ident(id) if id == "__rt")
                        )
                    {
                        if let jsast::Expr::Str(encoded) = &args[0] {
                            fat_str_opt
                                .const_bytes
                                .insert(name.clone(), encoded.clone());
                        }
                    }
                }
            }
        }
    }
    let ascii_statics = if run_bstr_opt
        && (!fat_str || fat_region.enabled)
        && crate::lower::bstr::enabled_for(opts)
    {
        let mut names = crate::link::hoist_consts::collect_ascii_const_names(table);
        for (_, res, _, _) in &lowered {
            if let Ok(item) = res {
                if let jsast::Stmt::Const(name, init) = &item.decl {
                    let is_ascii_const = match init {
                        jsast::Expr::Str(s) => s.is_ascii(),
                        jsast::Expr::Array(elems) if elems.len() == 1 => {
                            matches!(&elems[0], jsast::Expr::Str(s) if s.is_ascii())
                        }
                        _ => false,
                    };
                    if is_ascii_const {
                        names.insert(name.clone());
                    }
                }
            }
        }
        names
    } else {
        BTreeSet::new()
    };
    let needs_coalesce = run_post_opt
        && opts.is_optimized()
        && lowered.iter().any(|(_, res, _, _)| {
            res.as_ref()
                .is_ok_and(|item| has_coalesce_uninit_threshold(&item.decl))
        });
    let recursive_fns = needs_coalesce.then(|| {
        if crate::par::num_threads() <= 1 {
            crate::lower::js::post_opt::recursive_function_names(
                lowered
                    .iter()
                    .filter_map(|(_, res, _, _)| res.as_ref().ok().map(|item| &item.decl)),
            )
        } else {
            let decls: Vec<&jsast::Stmt> = lowered
                .iter()
                .filter_map(|(_, res, _, _)| res.as_ref().ok().map(|item| &item.decl))
                .collect();
            crate::lower::js::post_opt::recursive_function_names_par(&decls)
        }
    });
    let verify_cfg = crate::opt::witness::enabled().then(|| {
        let mut known_globals: BTreeSet<&str> = defined.iter().map(JsName::as_str).collect();
        for spill in plan.spill_names() {
            known_globals.insert(spill.as_str());
        }
        crate::lower::js::verify_ast::VerifyConfig {
            spills: plan.spill_names(),
            spills_exact: true,
            known_globals,
        }
    });
    let apply_ctx = ApplyCtx {
        defined,
        live,
        opts,
        ascii_statics: &ascii_statics,
        fat_str_opt: &fat_str_opt,
        plain_box_only,
        verify_cfg: verify_cfg.as_ref(),
    };
    let total = lowered.len();
    let mut work: Vec<(usize, Lowered)> = lowered.into_iter().enumerate().collect();
    work.sort_by(|(a_idx, a), (b_idx, b)| {
        let weight = |entry: &Lowered| entry.1.as_ref().ok().map_or(0, decl_work_weight);
        weight(b).cmp(&weight(a)).then_with(|| a_idx.cmp(b_idx))
    });
    let prepared = crate::par::map_owned(work, |(idx, (name, lowering_res, stats, alloc))| {
        let js_alloc_json = if needs_telemetry {
            lowering_res.as_ref().ok().map(|lowered_item| {
                crate::analysis::js_alloc::JsAllocSites::of_with_origins(
                    &lowered_item.decl,
                    &lowered_item.js_alloc_origins,
                )
                .to_json()
            })
        } else {
            None
        };
        let is_recursive = recursive_fns
            .as_ref()
            .is_some_and(|set| set.contains(name.as_str()));
        let item_fat = fat_region.is_fat(&name, fat_str, Some(plan));
        let action = match table.get(&name) {
            None => CommitAction::Missing,
            Some(item) => match lowering_res {
                Err(decline) => CommitAction::Declined(decline),
                Ok(lowered_item) => {
                    match prepare_apply(item, lowered_item, &apply_ctx, item_fat, is_recursive) {
                        Ok(ready) => CommitAction::Applied(Box::new(ready)),
                        Err((message, decline)) => CommitAction::Refused { message, decline },
                    }
                }
            },
        };
        (
            idx,
            PreparedCommit {
                name,
                stats,
                alloc,
                js_alloc_json,
                action,
            },
        )
    });
    let mut ordered: Vec<Option<PreparedCommit>> = (0..total).map(|_| None).collect();
    for (idx, commit) in prepared {
        ordered[idx] = Some(commit);
    }
    ordered
        .into_iter()
        .map(|slot| slot.expect("every commit item prepared"))
        .collect()
}

struct ApplyCtx<'a> {
    defined: &'a BTreeSet<JsName>,
    live: &'a BTreeSet<JsName>,
    opts: &'a Opts,
    ascii_statics: &'a BTreeSet<String>,
    fat_str_opt: &'a FatStrOptCtx,
    plain_box_only: bool,
    verify_cfg: Option<&'a crate::lower::js::verify_ast::VerifyConfig<'a>>,
}

/// Validates, post-rewrites, coalesces locals, shortens locals, and prints one lowering without
/// mutating `item` or touching the diagnostics sink.
fn prepare_apply(
    item: &LinkItem,
    mut lowered: LoweredItem,
    ctx: &ApplyCtx<'_>,
    fat_str: bool,
    is_recursive: bool,
) -> Result<PreparedApply, (String, Decline)> {
    let ApplyCtx {
        defined,
        live,
        opts,
        ascii_statics,
        fat_str_opt,
        plain_box_only,
        verify_cfg,
    } = *ctx;
    // Validate that the lowerer's declared `refs` match its emitted declaration BEFORE `bstr::rewrite`
    // rewrites `__rt.*` calls and updates `lowered.refs` accordingly.
    let pre_rewrite_refs = refs_of(&lowered.decl, &item.name);
    if lowered.refs != pre_rewrite_refs {
        let message = format!(
            "internal error: `{}` lowered with inconsistent refs (declared {:?}, actual {:?})",
            item.name, lowered.refs, pre_rewrite_refs
        );
        return Err((
            message,
            refs_disagreement("lowered refs disagree with declaration"),
        ));
    }
    let run_bstr_opt = !crate::lower::js::pass_disabled("bstr_opt");
    let run_fn_opt = !crate::lower::js::pass_disabled("fn_opt");
    let run_post_opt = !crate::lower::js::pass_disabled("post_opt");
    // `js-str=bytes`: the lowering spoke the hybrid's helpers; the installed item speaks the
    // byte-string ones (`lower/bstr.rs`).
    // A helper that became a property read (`str_len`) or nothing (`native_str_wf`) takes its
    // `__rt` mention with it, so the refs are the rewritten declaration's.
    let mut rewrote_decl = false;
    if !fat_str && crate::lower::bstr::enabled_for(opts) {
        if run_bstr_opt {
            crate::lower::bstr::rewrite_with_ascii_statics(&mut lowered.decl, opts, ascii_statics);
            if run_fn_opt {
                crate::lower::js::function::fold_bstr_in_bytes_decl(&mut lowered.decl);
            }
        } else {
            let mut unopt = opts.clone();
            unopt.optimizer = crate::opts::OptimizerMode::Off;
            let empty_statics = BTreeSet::new();
            crate::lower::bstr::rewrite_with_ascii_statics(
                &mut lowered.decl,
                &unopt,
                &empty_statics,
            );
        }
        rewrote_decl = true;
    } else if run_bstr_opt
        && fat_str
        && opts.is_optimized()
        && crate::lower::bstr::enabled_for(opts)
    {
        crate::lower::bstr::rewrite_fat_str_decl(&mut lowered.decl, fat_str_opt);
        rewrote_decl = true;
    }
    if run_bstr_opt && opts.is_optimized() && plain_box_only {
        crate::lower::bstr::rewrite_plain_boxes(&mut lowered.decl);
        rewrote_decl = true;
    }
    if rewrote_decl {
        lowered.refs = refs_of(&lowered.decl, &item.name);
    }
    let coalesced =
        run_post_opt && opts.is_optimized() && has_coalesce_uninit_threshold(&lowered.decl);
    if coalesced {
        crate::lower::js::post_opt::coalesce_disjoint_locals_decl(&mut lowered.decl, is_recursive);
    }
    if let Some(cfg) = verify_cfg {
        if let Err(errors) = crate::lower::js::verify_ast::verify_decl(&lowered.decl, cfg) {
            let message = format!(
                "internal error: JS-AST invariant verification failed for `{}` after post-link passes: {}",
                item.name,
                crate::lower::js::verify_ast::format_errors(&errors),
            );
            return Err((message, Decline::Proof(ProofDecline::Witness)));
        }
    }
    // Before `shorten_locals`, which renames locals and so changes the identifier set: the
    // baseline's `refs` was taken at the same point in the backend. When coalescing did not run,
    // `lowered.decl` has not changed since `lowered.refs` was verified or recomputed above.
    let refs = if coalesced {
        refs_of(&lowered.decl, &item.name)
    } else {
        lowered.refs.clone()
    };
    let refs_changed = match refusal(item, &lowered, &refs, defined, live) {
        Ok(changed) => changed,
        Err((message, what)) => {
            return Err((message, refs_disagreement(what)));
        }
    };
    let mut printed = JsItem {
        name: item.name.clone(),
        kind: item.kind,
        decl: lowered.decl,
        refs,
        zombies: Vec::new(),
        linkage: item.linkage.clone(),
        debug_path: item.debug_path.clone(),
        order: item.order.clone(),
        loc: lowered.loc,
        names: lowered.names,
        dts: lowered.dts,
        optimization: Default::default(),
        allocator_provider: Default::default(),
        jir: crate::item::JsItemJir::Synthesized,
    };
    crate::minify::shorten_locals(std::slice::from_mut(&mut printed), opts.minify);
    // What the item costs minified, measured only when lane telemetry is requested so ordinary
    // links skip cloning, local-shortening, and compact-printing every item a second time.
    let bytes_min = if opts.needs_lane_telemetry() {
        let mut measured = printed.decl.clone();
        crate::minify::shorten_locals_for_measurement(&mut measured);
        jsast::program_to_string_with_str_repr(
            std::slice::from_ref(&measured),
            jsast::Style::Compact,
            opts.ecma_target,
            opts.str_repr,
        )
        .len()
    } else {
        0
    };
    let (js, mappings) = printed.to_js_mapped(opts.comments, opts);
    let bytes = js.len();
    Ok(PreparedApply {
        js,
        refs: std::mem::take(&mut printed.refs),
        map: item_map(mappings),
        dts: printed.dts,
        zombies: lowered.zombies,
        applied: Applied {
            bytes,
            bytes_min,
            refs_changed,
        },
    })
}

/// Installs one lowering into its link item, and returns the bytes it printed and the bytes it
/// would take minified.
///
/// Printing is v1's exact path: the declaration goes into a [`JsItem`], through
/// `minify::shorten_locals` and `JsItem::to_js_mapped`, which is the pair the backend's own
/// `driver.rs` runs the baseline through. A lane that printed by another route would make every
/// golden a comparison of two printers rather than of two lowerings.
#[cfg(test)]
pub(super) fn apply(
    dcx: &Sink,
    item: &mut LinkItem,
    lowered: LoweredItem,
    defined: &BTreeSet<JsName>,
    live: &BTreeSet<JsName>,
    opts: &Opts,
    fat_str: bool,
) -> Result<Applied, Decline> {
    let empty_ascii = BTreeSet::new();
    let empty_fat_opt = FatStrOptCtx::default();
    let verify_cfg =
        crate::opt::witness::enabled().then(|| crate::lower::js::verify_ast::VerifyConfig {
            spills: &[],
            spills_exact: true,
            known_globals: defined.iter().map(JsName::as_str).collect(),
        });
    let ctx = ApplyCtx {
        defined,
        live,
        opts,
        ascii_statics: &empty_ascii,
        fat_str_opt: &empty_fat_opt,
        plain_box_only: false,
        verify_cfg: verify_cfg.as_ref(),
    };
    match prepare_apply(item, lowered, &ctx, fat_str, false) {
        Ok(prepared) => Ok(prepared.install(item)),
        Err((message, decline)) => {
            dcx.err(message);
            Err(decline)
        }
    }
}

/// What installing one lowering cost, and whether it moved the program's reachability.
pub(super) struct Applied {
    /// The bytes the lowering printed.
    pub(super) bytes: usize,
    /// The bytes it takes printed compact.
    pub(super) bytes_min: usize,
    /// Whether its linkable references differ from the baseline's.
    pub(super) refs_changed: bool,
}

/// Whether the driver may install `lowered` over `item`, and whether doing so moves what the item
/// reaches. `Err` is the message to report and the short name of the rule that refused it.
///
/// Split out of [`apply`] so phase C can ask the question before the table is touched: a lowering
/// the driver is going to refuse leaves the item on its baseline text, and for an item the ABI
/// plan rewrote that is the shape mismatch the retry exists to prevent.
fn refusal(
    item: &LinkItem,
    lowered: &LoweredItem,
    refs: &BTreeSet<JsName>,
    defined: &BTreeSet<JsName>,
    live: &BTreeSet<JsName>,
) -> Result<bool, (String, &'static str)> {
    if refs != &lowered.refs {
        return Err((
            format!(
                "rustc_codegen_js: the JIR lowering of `{}` declared references its declaration \
                 does not make; this is a compiler bug, please report it",
                item.name.as_str()
            ),
            "the lowering's declared refs",
        ));
    }
    let lowered_links = linkable(refs, defined);
    let baseline_links = linkable(&item.refs, defined);
    let unprepared: Vec<&&JsName> = lowered_links
        .iter()
        .filter(|name| !live.contains(**name) && !baseline_links.contains(*name))
        .collect();
    if !unprepared.is_empty() {
        return Err((
            format!(
                "rustc_codegen_js: the JIR lowering of `{}` references {unprepared:?}, which the \
                 link step did not prepare: not reachable, and not referenced by the baseline \
                 either. This is a compiler bug, please report it",
                item.name.as_str(),
            ),
            "what the link step prepared",
        ));
    }
    Ok(lowered_links != baseline_links)
}

/// The decline recorded for an item whose two lowerings do not agree about what they reference.
fn refs_disagreement(what: &str) -> Decline {
    Decline::Lower(LowerDecline::Other {
        op: OpClass::Other,
        detail: format!("the JIR lowering disagrees with {what}"),
    })
}

/// The subset of `refs` that has any effect on the program.
///
/// `refs` contains free identifier uses. Reachability follows names the item table defines;
/// `stub_missing` supplies a throwing body for an undefined namer-shaped `$h` name. Other free
/// names, such as JavaScript builtins, do not create dependencies between linked items.
fn linkable<'a>(refs: &'a BTreeSet<JsName>, defined: &BTreeSet<JsName>) -> BTreeSet<&'a JsName> {
    refs.iter()
        .filter(|name| defined.contains(*name) || crate::link::is_namer_name(name.as_str()))
        .collect()
}

/// Every free identifier `decl` mentions, its own name excluded: `JsItem::new`'s rule, which is
/// what the baseline's `refs` was built with.
pub(crate) fn refs_of(decl: &jsast::Stmt, name: &JsName) -> BTreeSet<JsName> {
    let mut refs = BTreeSet::new();
    jsast::visit_free_idents(decl, &mut |ident| {
        if ident != name.as_str() && !refs.contains(ident) {
            refs.insert(JsName::new(ident.to_owned()));
        }
    });
    refs
}

/// Whether `op` is a `NativeString` / `str` case-mapping operation whose signature crosses
/// between owned `String` (`{ s, cap }`) and `&str` (`{ $b, $o, $l }` under `fat_str = true`).
fn is_fat_str_bridged_nstr_op(op: StandardOperation) -> bool {
    matches!(
        op,
        StandardOperation::NativeStrFromStr
            | StandardOperation::NativeStrAsStr
            | StandardOperation::StringAsStr
            | StandardOperation::NativeStrPushStr
            | StandardOperation::NativeStrReplaceSlice
            | StandardOperation::NativeStrToAsciiLowercase
            | StandardOperation::NativeStrToAsciiUppercase
            | StandardOperation::NativeStrRepeat
            | StandardOperation::StrToLowercase
            | StandardOperation::StrToUppercase
    )
}

/// Helper expression: `s.$l === 0 ? "" : __rt.bstr_of(s.$b, s.$o, s.$l)`.
fn fat_slice_to_bstr(s: jsast::Expr) -> jsast::Expr {
    use rcgjs_object::ptr;
    jsast::cond(
        jsast::binary(
            jsast::BinOp::StrictEq,
            jsast::member(s.clone(), ptr::LEN),
            jsast::num(0),
        ),
        jsast::string(""),
        jsast::rt_call(
            "bstr_of",
            vec![
                jsast::member(s.clone(), ptr::BUF),
                jsast::member(s.clone(), ptr::OFF),
                jsast::member(s, ptr::LEN),
            ],
        ),
    )
}

/// Synthesizes the fat-slice bridge `NativeBody` for one `&str`-crossing `NativeString` operation.
fn build_fat_str_nstr_bridge_body(op: StandardOperation) -> NativeBody {
    use rcgjs_object::ptr;
    match op {
        StandardOperation::NativeStrFromStr => {
            let s = jsast::id("$p0");
            let t = jsast::id("$t");
            NativeBody {
                parameters: vec!["$p0".to_owned()],
                statements: vec![
                    jsast::const_("$t", fat_slice_to_bstr(s)),
                    jsast::ret(jsast::object_of(vec![
                        ("s", t.clone()),
                        ("cap", jsast::member(t, "length")),
                    ])),
                ],
            }
        }
        StandardOperation::NativeStrAsStr | StandardOperation::StringAsStr => NativeBody {
            parameters: vec!["$p0".to_owned()],
            statements: vec![jsast::ret(jsast::rt_call(
                "bstr_bytes",
                vec![jsast::member(jsast::id("$p0"), "s")],
            ))],
        },
        StandardOperation::NativeStrPushStr => {
            let dst = jsast::id("$p0");
            let rhs = jsast::id("$p1");
            NativeBody {
                parameters: vec!["$p0".to_owned(), "$p1".to_owned()],
                statements: vec![jsast::if_(
                    jsast::binary(
                        jsast::BinOp::StrictNe,
                        jsast::member(rhs.clone(), ptr::LEN),
                        jsast::num(0),
                    ),
                    vec![jsast::expr_stmt(jsast::compound_assign(
                        jsast::CompoundOp::Add,
                        jsast::member(dst, "s"),
                        jsast::rt_call(
                            "bstr_of",
                            vec![
                                jsast::member(rhs.clone(), ptr::BUF),
                                jsast::member(rhs.clone(), ptr::OFF),
                                jsast::member(rhs, ptr::LEN),
                            ],
                        ),
                    ))],
                )],
            }
        }
        StandardOperation::NativeStrReplaceSlice => {
            let s = jsast::id("$p0");
            let start = jsast::id("$p1");
            let end = jsast::id("$p2");
            let rep = jsast::id("$p3");
            let field = jsast::member(s, "s");
            let t = jsast::id("$t");
            let head = jsast::method_call(field.clone(), "slice", vec![jsast::num(0), start]);
            let tail = jsast::method_call(field.clone(), "slice", vec![end]);
            NativeBody {
                parameters: vec![
                    "$p0".to_owned(),
                    "$p1".to_owned(),
                    "$p2".to_owned(),
                    "$p3".to_owned(),
                ],
                statements: vec![
                    jsast::const_("$t", fat_slice_to_bstr(rep)),
                    jsast::assign_stmt(
                        field,
                        jsast::binary(
                            jsast::BinOp::Add,
                            jsast::binary(jsast::BinOp::Add, head, t),
                            tail,
                        ),
                    ),
                ],
            }
        }
        StandardOperation::NativeStrToAsciiLowercase => NativeBody {
            parameters: vec!["$p0".to_owned()],
            statements: vec![jsast::ret(jsast::rt_call(
                "nstr_ascii_lower",
                vec![fat_slice_to_bstr(jsast::id("$p0"))],
            ))],
        },
        StandardOperation::NativeStrToAsciiUppercase => NativeBody {
            parameters: vec!["$p0".to_owned()],
            statements: vec![jsast::ret(jsast::rt_call(
                "nstr_ascii_upper",
                vec![fat_slice_to_bstr(jsast::id("$p0"))],
            ))],
        },
        StandardOperation::NativeStrRepeat => NativeBody {
            parameters: vec!["$p0".to_owned(), "$p1".to_owned()],
            statements: vec![jsast::ret(jsast::rt_call(
                "nstr_repeat",
                vec![fat_slice_to_bstr(jsast::id("$p0")), jsast::id("$p1")],
            ))],
        },
        StandardOperation::StrToLowercase | StandardOperation::StrToUppercase => {
            let helper = if op == StandardOperation::StrToLowercase {
                "bstr_to_lowercase"
            } else {
                "bstr_to_uppercase"
            };
            let t = jsast::id("$t");
            NativeBody {
                parameters: vec!["$p0".to_owned()],
                statements: vec![
                    jsast::const_(
                        "$t",
                        jsast::rt_call(helper, vec![fat_slice_to_bstr(jsast::id("$p0"))]),
                    ),
                    jsast::ret(jsast::object_of(vec![
                        ("s", t.clone()),
                        ("cap", jsast::member(t, "length")),
                    ])),
                ],
            }
        }
        _ => unreachable!("non-bridged StandardOperation passed to build_fat_str_nstr_bridge_body"),
    }
}

/// Resolves the `(Less, Equal, Greater)` enum values of `core::cmp::Ordering` for `BstrCmp`.
fn ordering_variant_exprs(
    item: &LinkItem,
    body: &crate::jir::Body,
) -> Option<(jsast::Expr, jsast::Expr, jsast::Expr)> {
    let interns = item.jir.interns()?;
    let table = &interns.types;
    let ordering_ty = body.signature.result;
    let variant = |name: &str| -> Option<jsast::Expr> {
        let index = table
            .variants(table.peeled(ordering_ty))
            .iter()
            .position(|v| crate::lower::js::value::variant_name(interns, v) == name)?;
        crate::lower::js::value::enum_value(table, interns, ordering_ty, index as u32, Vec::new())
    };
    let less = variant("Less")?;
    let equal = variant("Equal")?;
    let greater = variant("Greater")?;
    Some((less, equal, greater))
}

fn expr_has_free_idents(expr: &jsast::Expr) -> bool {
    let mut found = false;
    jsast::visit_free_idents(&jsast::expr_stmt(expr.clone()), &mut |_| found = true);
    found
}

type OrderingExprs = (jsast::Expr, jsast::Expr, jsast::Expr);

/// Synthesizes a fast zero-WeakMap `Uint8Array` fat-slice `NativeBody` for one `is_fast_str_op()`
/// item (`rcgjs_str_eq`, `rcgjs_str_cmp`, `rcgjs_str_starts_with`, `rcgjs_str_ends_with`,
/// `rcgjs_str_contains`, `rcgjs_str_find_char`, `rcgjs_str_rfind_char`, `rcgjs_str_find_str`,
/// `rcgjs_str_rfind_str`).
#[allow(
    clippy::too_many_lines,
    reason = "self-contained JS AST builders for all 9 core::str fast-op fat-slice bodies"
)]
fn build_fat_str_fast_op_body(
    op: StandardOperation,
    item: &LinkItem,
    body: &crate::jir::Body,
) -> Option<(NativeBody, Option<OrderingExprs>)> {
    use jsast::{BinOp, CompoundOp, Stmt};
    use rcgjs_object::ptr;

    let a = jsast::id("$a");
    let b = jsast::id("$b");
    let unscaled_ab = jsast::binary(
        BinOp::And,
        jsast::binary(
            BinOp::StrictEq,
            jsast::member(a.clone(), ptr::SCALE),
            jsast::undefined(),
        ),
        jsast::binary(
            BinOp::StrictEq,
            jsast::member(b.clone(), ptr::SCALE),
            jsast::undefined(),
        ),
    );

    match op {
        StandardOperation::BstrEq => {
            if body.signature.arguments.len() != 2 {
                return None;
            }
            let n = jsast::id("$n");
            let ab = jsast::id("$ab");
            let bb = jsast::id("$bb");
            let ao = jsast::id("$ao");
            let bo = jsast::id("$bo");
            let i = jsast::id("$i");
            let stmts = vec![
                jsast::const_("$n", jsast::member(a.clone(), ptr::LEN)),
                jsast::if_(
                    jsast::binary(
                        BinOp::StrictNe,
                        n.clone(),
                        jsast::member(b.clone(), ptr::LEN),
                    ),
                    vec![jsast::ret(jsast::boolean(false))],
                ),
                jsast::if_(
                    jsast::binary(BinOp::StrictEq, n.clone(), jsast::num(0)),
                    vec![jsast::ret(jsast::boolean(true))],
                ),
                jsast::const_("$ab", jsast::member(a.clone(), ptr::BUF)),
                jsast::const_("$bb", jsast::member(b.clone(), ptr::BUF)),
                jsast::const_("$ao", jsast::member(a.clone(), ptr::OFF)),
                jsast::const_("$bo", jsast::member(b.clone(), ptr::OFF)),
                jsast::if_(
                    jsast::binary(
                        BinOp::And,
                        jsast::binary(BinOp::StrictEq, ab.clone(), bb.clone()),
                        jsast::binary(BinOp::StrictEq, ao.clone(), bo.clone()),
                    ),
                    vec![jsast::ret(jsast::boolean(true))],
                ),
                jsast::if_(
                    unscaled_ab,
                    vec![
                        jsast::let_("$i", jsast::num(0)),
                        jsast::while_(
                            jsast::binary(BinOp::Lt, i.clone(), n.clone()),
                            vec![
                                jsast::if_(
                                    jsast::binary(
                                        BinOp::StrictNe,
                                        jsast::index(ab, jsast::binary(BinOp::Add, ao, i.clone())),
                                        jsast::index(bb, jsast::binary(BinOp::Add, bo, i.clone())),
                                    ),
                                    vec![jsast::ret(jsast::boolean(false))],
                                ),
                                jsast::expr_stmt(jsast::compound_assign(
                                    CompoundOp::Add,
                                    i,
                                    jsast::num(1),
                                )),
                            ],
                        ),
                        jsast::ret(jsast::boolean(true)),
                    ],
                ),
                jsast::ret(jsast::binary(
                    BinOp::StrictEq,
                    jsast::rt_call("compare_bytes", vec![a, b, n]),
                    jsast::num(0),
                )),
            ];
            Some((
                NativeBody {
                    parameters: vec!["$a".to_owned(), "$b".to_owned()],
                    statements: stmts,
                },
                None,
            ))
        }
        StandardOperation::BstrCmp => {
            if body.signature.arguments.len() != 2 {
                return None;
            }
            let (less, equal, greater) = ordering_variant_exprs(item, body)?;
            let inline_variants = (!expr_has_free_idents(&less)
                && !expr_has_free_idents(&equal)
                && !expr_has_free_idents(&greater))
            .then(|| (less.clone(), equal.clone(), greater.clone()));
            let al = jsast::id("$al");
            let bl = jsast::id("$bl");
            let n = jsast::id("$n");
            let ab = jsast::id("$ab");
            let bb = jsast::id("$bb");
            let ao = jsast::id("$ao");
            let bo = jsast::id("$bo");
            let i = jsast::id("$i");
            let d = jsast::id("$d");
            let c = jsast::id("$c");
            let stmts = vec![
                jsast::const_("$al", jsast::member(a.clone(), ptr::LEN)),
                jsast::const_("$bl", jsast::member(b.clone(), ptr::LEN)),
                jsast::const_(
                    "$n",
                    jsast::cond(
                        jsast::binary(BinOp::Lt, al.clone(), bl.clone()),
                        al.clone(),
                        bl.clone(),
                    ),
                ),
                jsast::if_(
                    jsast::binary(BinOp::StrictNe, n.clone(), jsast::num(0)),
                    vec![
                        jsast::const_("$ab", jsast::member(a.clone(), ptr::BUF)),
                        jsast::const_("$bb", jsast::member(b.clone(), ptr::BUF)),
                        jsast::const_("$ao", jsast::member(a.clone(), ptr::OFF)),
                        jsast::const_("$bo", jsast::member(b.clone(), ptr::OFF)),
                        jsast::if_(
                            jsast::binary(
                                BinOp::Or,
                                jsast::binary(BinOp::StrictNe, ab.clone(), bb.clone()),
                                jsast::binary(BinOp::StrictNe, ao.clone(), bo.clone()),
                            ),
                            vec![jsast::if_else(
                                unscaled_ab,
                                vec![
                                    jsast::let_("$i", jsast::num(0)),
                                    jsast::while_(
                                        jsast::binary(BinOp::Lt, i.clone(), n.clone()),
                                        vec![
                                            jsast::const_(
                                                "$d",
                                                jsast::binary(
                                                    BinOp::Sub,
                                                    jsast::index(
                                                        ab,
                                                        jsast::binary(BinOp::Add, ao, i.clone()),
                                                    ),
                                                    jsast::index(
                                                        bb,
                                                        jsast::binary(BinOp::Add, bo, i.clone()),
                                                    ),
                                                ),
                                            ),
                                            jsast::if_(
                                                jsast::binary(
                                                    BinOp::StrictNe,
                                                    d.clone(),
                                                    jsast::num(0),
                                                ),
                                                vec![jsast::ret(jsast::cond(
                                                    jsast::binary(BinOp::Lt, d, jsast::num(0)),
                                                    less.clone(),
                                                    greater.clone(),
                                                ))],
                                            ),
                                            jsast::expr_stmt(jsast::compound_assign(
                                                CompoundOp::Add,
                                                i,
                                                jsast::num(1),
                                            )),
                                        ],
                                    ),
                                ],
                                vec![
                                    jsast::const_(
                                        "$c",
                                        jsast::rt_call("compare_bytes", vec![a, b, n]),
                                    ),
                                    jsast::if_(
                                        jsast::binary(BinOp::StrictNe, c.clone(), jsast::num(0)),
                                        vec![jsast::ret(jsast::cond(
                                            jsast::binary(BinOp::Lt, c, jsast::num(0)),
                                            less.clone(),
                                            greater.clone(),
                                        ))],
                                    ),
                                ],
                            )],
                        ),
                    ],
                ),
                jsast::ret(jsast::cond(
                    jsast::binary(BinOp::Lt, al.clone(), bl.clone()),
                    less,
                    jsast::cond(jsast::binary(BinOp::Gt, al, bl), greater, equal),
                )),
            ];
            Some((
                NativeBody {
                    parameters: vec!["$a".to_owned(), "$b".to_owned()],
                    statements: stmts,
                },
                inline_variants,
            ))
        }
        StandardOperation::BstrStartsWith | StandardOperation::BstrEndsWith => {
            if body.signature.arguments.len() != 2 {
                return None;
            }
            let is_ends = op == StandardOperation::BstrEndsWith;
            let pl = jsast::id("$pl");
            let hl = jsast::id("$hl");
            let hb = jsast::id("$hb");
            let pb = jsast::id("$pb");
            let ho = jsast::id("$ho");
            let po = jsast::id("$po");
            let i = jsast::id("$i");
            let ho_init = if is_ends {
                jsast::binary(
                    BinOp::Sub,
                    jsast::binary(BinOp::Add, jsast::member(a.clone(), ptr::OFF), hl.clone()),
                    pl.clone(),
                )
            } else {
                jsast::member(a.clone(), ptr::OFF)
            };
            let fallback_a = if is_ends {
                jsast::object_of(vec![(ptr::BUF, hb.clone()), (ptr::OFF, ho.clone())])
            } else {
                a.clone()
            };
            let stmts = vec![
                jsast::const_("$pl", jsast::member(b.clone(), ptr::LEN)),
                jsast::if_(
                    jsast::binary(BinOp::StrictEq, pl.clone(), jsast::num(0)),
                    vec![jsast::ret(jsast::boolean(true))],
                ),
                jsast::const_("$hl", jsast::member(a.clone(), ptr::LEN)),
                jsast::if_(
                    jsast::binary(BinOp::Lt, hl, pl.clone()),
                    vec![jsast::ret(jsast::boolean(false))],
                ),
                jsast::const_("$hb", jsast::member(a, ptr::BUF)),
                jsast::const_("$pb", jsast::member(b.clone(), ptr::BUF)),
                jsast::const_("$ho", ho_init),
                jsast::const_("$po", jsast::member(b.clone(), ptr::OFF)),
                jsast::if_(
                    jsast::binary(
                        BinOp::And,
                        jsast::binary(BinOp::StrictEq, hb.clone(), pb.clone()),
                        jsast::binary(BinOp::StrictEq, ho.clone(), po.clone()),
                    ),
                    vec![jsast::ret(jsast::boolean(true))],
                ),
                jsast::if_(
                    unscaled_ab,
                    vec![
                        jsast::let_("$i", jsast::num(0)),
                        jsast::while_(
                            jsast::binary(BinOp::Lt, i.clone(), pl.clone()),
                            vec![
                                jsast::if_(
                                    jsast::binary(
                                        BinOp::StrictNe,
                                        jsast::index(hb, jsast::binary(BinOp::Add, ho, i.clone())),
                                        jsast::index(pb, jsast::binary(BinOp::Add, po, i.clone())),
                                    ),
                                    vec![jsast::ret(jsast::boolean(false))],
                                ),
                                jsast::expr_stmt(jsast::compound_assign(
                                    CompoundOp::Add,
                                    i,
                                    jsast::num(1),
                                )),
                            ],
                        ),
                        jsast::ret(jsast::boolean(true)),
                    ],
                ),
                jsast::ret(jsast::binary(
                    BinOp::StrictEq,
                    jsast::rt_call("compare_bytes", vec![fallback_a, b, pl]),
                    jsast::num(0),
                )),
            ];
            Some((
                NativeBody {
                    parameters: vec!["$a".to_owned(), "$b".to_owned()],
                    statements: stmts,
                },
                None,
            ))
        }
        StandardOperation::BstrContains => {
            if body.signature.arguments.len() != 2 {
                return None;
            }
            let pl = jsast::id("$pl");
            let hl = jsast::id("$hl");
            let hb = jsast::id("$hb");
            let pb = jsast::id("$pb");
            let ho = jsast::id("$ho");
            let po = jsast::id("$po");
            let b0 = jsast::id("$b0");
            let lim = jsast::id("$lim");
            let i = jsast::id("$i");
            let j = jsast::id("$j");
            let ok = jsast::id("$ok");
            let stmts = vec![
                jsast::const_("$pl", jsast::member(b.clone(), ptr::LEN)),
                jsast::if_(
                    jsast::binary(BinOp::StrictEq, pl.clone(), jsast::num(0)),
                    vec![jsast::ret(jsast::boolean(true))],
                ),
                jsast::const_("$hl", jsast::member(a.clone(), ptr::LEN)),
                jsast::if_(
                    jsast::binary(BinOp::Lt, hl.clone(), pl.clone()),
                    vec![jsast::ret(jsast::boolean(false))],
                ),
                jsast::const_("$hb", jsast::member(a.clone(), ptr::BUF)),
                jsast::const_("$pb", jsast::member(b.clone(), ptr::BUF)),
                jsast::const_("$ho", jsast::member(a, ptr::OFF)),
                jsast::const_("$po", jsast::member(b, ptr::OFF)),
                jsast::const_("$b0", jsast::index(pb.clone(), po.clone())),
                jsast::const_(
                    "$lim",
                    jsast::binary(
                        BinOp::Sub,
                        jsast::binary(BinOp::Add, ho.clone(), hl),
                        pl.clone(),
                    ),
                ),
                jsast::let_("$i", ho),
                jsast::while_(
                    jsast::binary(BinOp::Le, i.clone(), lim),
                    vec![
                        jsast::if_(
                            jsast::binary(BinOp::StrictEq, jsast::index(hb.clone(), i.clone()), b0),
                            vec![
                                jsast::let_("$ok", jsast::boolean(true)),
                                jsast::let_("$j", jsast::num(1)),
                                jsast::while_(
                                    jsast::binary(BinOp::Lt, j.clone(), pl),
                                    vec![
                                        jsast::if_(
                                            jsast::binary(
                                                BinOp::StrictNe,
                                                jsast::index(
                                                    hb,
                                                    jsast::binary(BinOp::Add, i.clone(), j.clone()),
                                                ),
                                                jsast::index(
                                                    pb,
                                                    jsast::binary(BinOp::Add, po, j.clone()),
                                                ),
                                            ),
                                            vec![
                                                jsast::assign_stmt(
                                                    ok.clone(),
                                                    jsast::boolean(false),
                                                ),
                                                Stmt::Break(None),
                                            ],
                                        ),
                                        jsast::expr_stmt(jsast::compound_assign(
                                            CompoundOp::Add,
                                            j,
                                            jsast::num(1),
                                        )),
                                    ],
                                ),
                                jsast::if_(ok, vec![jsast::ret(jsast::boolean(true))]),
                            ],
                        ),
                        jsast::expr_stmt(jsast::compound_assign(CompoundOp::Add, i, jsast::num(1))),
                    ],
                ),
                jsast::ret(jsast::boolean(false)),
            ];
            Some((
                NativeBody {
                    parameters: vec!["$a".to_owned(), "$b".to_owned()],
                    statements: stmts,
                },
                None,
            ))
        }
        StandardOperation::BstrFindChar | StandardOperation::BstrRfindChar => {
            if body.signature.arguments.len() != 4 {
                return None;
            }
            let reverse = op == StandardOperation::BstrRfindChar;
            let h = jsast::id("$h");
            let start = jsast::id("$s");
            let end = jsast::id("$e");
            let ch = jsast::id("$c");
            let hb = jsast::id("$hb");
            let ho = jsast::id("$ho");
            let i = jsast::id("$i");
            let p = jsast::id("$p");
            let pl = jsast::id("$pl");
            let b0 = jsast::id("$b0");
            let j = jsast::id("$j");
            let ok = jsast::id("$ok");
            let not_found = jsast::num(4_294_967_295.0);
            let ascii_loop = if reverse {
                vec![
                    jsast::let_("$i", jsast::binary(BinOp::Sub, end.clone(), jsast::num(1))),
                    jsast::while_(
                        jsast::binary(BinOp::Ge, i.clone(), start.clone()),
                        vec![
                            jsast::if_(
                                jsast::binary(
                                    BinOp::StrictEq,
                                    jsast::index(
                                        hb.clone(),
                                        jsast::binary(BinOp::Add, ho.clone(), i.clone()),
                                    ),
                                    ch.clone(),
                                ),
                                vec![jsast::ret(i.clone())],
                            ),
                            jsast::expr_stmt(jsast::compound_assign(
                                CompoundOp::Sub,
                                i.clone(),
                                jsast::num(1),
                            )),
                        ],
                    ),
                    jsast::ret(not_found.clone()),
                ]
            } else {
                vec![
                    jsast::let_("$i", start.clone()),
                    jsast::while_(
                        jsast::binary(BinOp::Lt, i.clone(), end.clone()),
                        vec![
                            jsast::if_(
                                jsast::binary(
                                    BinOp::StrictEq,
                                    jsast::index(
                                        hb.clone(),
                                        jsast::binary(BinOp::Add, ho.clone(), i.clone()),
                                    ),
                                    ch.clone(),
                                ),
                                vec![jsast::ret(i.clone())],
                            ),
                            jsast::expr_stmt(jsast::compound_assign(
                                CompoundOp::Add,
                                i.clone(),
                                jsast::num(1),
                            )),
                        ],
                    ),
                    jsast::ret(not_found.clone()),
                ]
            };
            let multi_init = if reverse {
                jsast::binary(BinOp::Sub, end.clone(), pl.clone())
            } else {
                start.clone()
            };
            let multi_cond = if reverse {
                jsast::binary(BinOp::Ge, i.clone(), start.clone())
            } else {
                jsast::binary(
                    BinOp::Le,
                    i.clone(),
                    jsast::binary(BinOp::Sub, end.clone(), pl.clone()),
                )
            };
            let multi_step = if reverse {
                CompoundOp::Sub
            } else {
                CompoundOp::Add
            };
            let stmts = vec![
                jsast::if_(
                    jsast::binary(
                        BinOp::Or,
                        jsast::binary(BinOp::Gt, start, end.clone()),
                        jsast::binary(BinOp::Gt, end, jsast::member(h.clone(), ptr::LEN)),
                    ),
                    vec![jsast::ret(not_found.clone())],
                ),
                jsast::const_("$hb", jsast::member(h.clone(), ptr::BUF)),
                jsast::const_("$ho", jsast::member(h, ptr::OFF)),
                jsast::if_(
                    jsast::binary(BinOp::Lt, ch.clone(), jsast::num(128)),
                    ascii_loop,
                ),
                jsast::const_("$p", jsast::rt_call("bstr_char", vec![ch])),
                jsast::const_("$pl", jsast::member(p.clone(), "length")),
                jsast::const_(
                    "$b0",
                    jsast::method_call(p.clone(), "charCodeAt", vec![jsast::num(0)]),
                ),
                jsast::let_("$i", multi_init),
                jsast::while_(
                    multi_cond,
                    vec![
                        jsast::if_(
                            jsast::binary(
                                BinOp::StrictEq,
                                jsast::index(
                                    hb.clone(),
                                    jsast::binary(BinOp::Add, ho.clone(), i.clone()),
                                ),
                                b0,
                            ),
                            vec![
                                jsast::let_("$ok", jsast::boolean(true)),
                                jsast::let_("$j", jsast::num(1)),
                                jsast::while_(
                                    jsast::binary(BinOp::Lt, j.clone(), pl),
                                    vec![
                                        jsast::if_(
                                            jsast::binary(
                                                BinOp::StrictNe,
                                                jsast::index(
                                                    hb,
                                                    jsast::binary(
                                                        BinOp::Add,
                                                        jsast::binary(BinOp::Add, ho, i.clone()),
                                                        j.clone(),
                                                    ),
                                                ),
                                                jsast::method_call(
                                                    p,
                                                    "charCodeAt",
                                                    vec![j.clone()],
                                                ),
                                            ),
                                            vec![
                                                jsast::assign_stmt(
                                                    ok.clone(),
                                                    jsast::boolean(false),
                                                ),
                                                Stmt::Break(None),
                                            ],
                                        ),
                                        jsast::expr_stmt(jsast::compound_assign(
                                            CompoundOp::Add,
                                            j,
                                            jsast::num(1),
                                        )),
                                    ],
                                ),
                                jsast::if_(ok, vec![jsast::ret(i.clone())]),
                            ],
                        ),
                        jsast::expr_stmt(jsast::compound_assign(multi_step, i, jsast::num(1))),
                    ],
                ),
                jsast::ret(not_found),
            ];
            Some((
                NativeBody {
                    parameters: vec![
                        "$h".to_owned(),
                        "$s".to_owned(),
                        "$e".to_owned(),
                        "$c".to_owned(),
                    ],
                    statements: stmts,
                },
                None,
            ))
        }
        StandardOperation::BstrFindStr | StandardOperation::BstrRfindStr => {
            if body.signature.arguments.len() != 4 {
                return None;
            }
            let reverse = op == StandardOperation::BstrRfindStr;
            let h = jsast::id("$h");
            let start = jsast::id("$s");
            let end = jsast::id("$e");
            let needle = jsast::id("$p");
            let pl = jsast::id("$pl");
            let hb = jsast::id("$hb");
            let ho = jsast::id("$ho");
            let pb = jsast::id("$pb");
            let po = jsast::id("$po");
            let b0 = jsast::id("$b0");
            let lim = jsast::id("$lim");
            let i = jsast::id("$i");
            let j = jsast::id("$j");
            let ok = jsast::id("$ok");
            let not_found = jsast::num(4_294_967_295.0);
            let init_i = if reverse { lim.clone() } else { start.clone() };
            let cond_i = if reverse {
                jsast::binary(BinOp::Ge, i.clone(), start.clone())
            } else {
                jsast::binary(BinOp::Le, i.clone(), lim)
            };
            let step_i = if reverse {
                CompoundOp::Sub
            } else {
                CompoundOp::Add
            };
            let invalid = jsast::binary(
                BinOp::Or,
                jsast::binary(
                    BinOp::Or,
                    jsast::binary(BinOp::StrictEq, pl.clone(), jsast::num(0)),
                    jsast::binary(BinOp::Gt, start.clone(), end.clone()),
                ),
                jsast::binary(
                    BinOp::Or,
                    jsast::binary(BinOp::Gt, end.clone(), jsast::member(h.clone(), ptr::LEN)),
                    jsast::binary(
                        BinOp::Lt,
                        jsast::binary(BinOp::Sub, end.clone(), start),
                        pl.clone(),
                    ),
                ),
            );
            let stmts = vec![
                jsast::const_("$pl", jsast::member(needle.clone(), ptr::LEN)),
                jsast::if_(invalid, vec![jsast::ret(not_found.clone())]),
                jsast::const_("$hb", jsast::member(h.clone(), ptr::BUF)),
                jsast::const_("$ho", jsast::member(h, ptr::OFF)),
                jsast::const_("$pb", jsast::member(needle.clone(), ptr::BUF)),
                jsast::const_("$po", jsast::member(needle, ptr::OFF)),
                jsast::const_("$b0", jsast::index(pb.clone(), po.clone())),
                jsast::const_("$lim", jsast::binary(BinOp::Sub, end, pl.clone())),
                jsast::let_("$i", init_i),
                jsast::while_(
                    cond_i,
                    vec![
                        jsast::if_(
                            jsast::binary(
                                BinOp::StrictEq,
                                jsast::index(
                                    hb.clone(),
                                    jsast::binary(BinOp::Add, ho.clone(), i.clone()),
                                ),
                                b0,
                            ),
                            vec![
                                jsast::let_("$ok", jsast::boolean(true)),
                                jsast::let_("$j", jsast::num(1)),
                                jsast::while_(
                                    jsast::binary(BinOp::Lt, j.clone(), pl),
                                    vec![
                                        jsast::if_(
                                            jsast::binary(
                                                BinOp::StrictNe,
                                                jsast::index(
                                                    hb,
                                                    jsast::binary(
                                                        BinOp::Add,
                                                        jsast::binary(BinOp::Add, ho, i.clone()),
                                                        j.clone(),
                                                    ),
                                                ),
                                                jsast::index(
                                                    pb,
                                                    jsast::binary(BinOp::Add, po, j.clone()),
                                                ),
                                            ),
                                            vec![
                                                jsast::assign_stmt(
                                                    ok.clone(),
                                                    jsast::boolean(false),
                                                ),
                                                Stmt::Break(None),
                                            ],
                                        ),
                                        jsast::expr_stmt(jsast::compound_assign(
                                            CompoundOp::Add,
                                            j,
                                            jsast::num(1),
                                        )),
                                    ],
                                ),
                                jsast::if_(ok, vec![jsast::ret(i.clone())]),
                            ],
                        ),
                        jsast::expr_stmt(jsast::compound_assign(step_i, i, jsast::num(1))),
                    ],
                ),
                jsast::ret(not_found),
            ];
            Some((
                NativeBody {
                    parameters: vec![
                        "$h".to_owned(),
                        "$s".to_owned(),
                        "$e".to_owned(),
                        "$p".to_owned(),
                    ],
                    statements: stmts,
                },
                None,
            ))
        }
        _ => None,
    }
}

/// Returns `true` if `expr` contains an `Expr::BigInt` literal anywhere inside its pure
/// container/subexpression tree (used to guard ES2018 module-level hoisted const initializers).
fn expr_contains_bigint(expr: &jsast::Expr) -> bool {
    match expr {
        jsast::Expr::BigInt(_) => true,
        jsast::Expr::Unary(_, inner) | jsast::Expr::Member(inner, _) => expr_contains_bigint(inner),
        jsast::Expr::Binary(_, a, b) | jsast::Expr::Index(a, b) => {
            expr_contains_bigint(a) || expr_contains_bigint(b)
        }
        jsast::Expr::Cond(c, t, f) => {
            expr_contains_bigint(c) || expr_contains_bigint(t) || expr_contains_bigint(f)
        }
        jsast::Expr::Array(elems) => elems.iter().any(expr_contains_bigint),
        jsast::Expr::Object(entries) => entries.iter().any(|(_, v)| expr_contains_bigint(v)),
        jsast::Expr::Call(callee, args) | jsast::Expr::New(callee, args) => {
            expr_contains_bigint(callee) || args.iter().any(expr_contains_bigint)
        }
        jsast::Expr::Arrow(_, jsast::ArrowBody::Expr(body)) => expr_contains_bigint(body),
        _ => false,
    }
}
