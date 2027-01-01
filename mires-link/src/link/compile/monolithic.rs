//! Monolithic Dev and Opt lowering lanes via the move-consumed `LaneSession` typestate chain.

use std::borrow::Borrow;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use crate::analysis::byte_views::{ByteViewMode, ByteViewPlan};
use crate::analysis::effects::Summaries as EffectsSummaries;
use crate::analysis::func_table::{AtEpoch, FuncTable, IrEpoch};
use crate::analysis::heap::HeapPlan;
use crate::analysis::reach::InterceptedOpPolicy;
use crate::diag::Sink;
use crate::item::{InternsSnapshot, ItemKind, JsName, LinkItem};
use crate::jir::decline::Decline;
use crate::jir::repr::{Func, PreAbi};
use crate::jsast;
use crate::lower::bstr::FatStrOptCtx;
use crate::lower::js::host::{DropGlueIndex, ItemIndex};
use crate::lower::js::unsize::VtableIndex;
use crate::lower::LoweredItem;
use crate::opt::pass_config::{PassConfig, PassGroup};
use crate::opt::post_dce::fold_unused_custom_panic_hook;
use crate::opt::OptStats;
use crate::opts::Opts;
use crate::plan::abi_flat::AbiPlan;
use crate::plan::enum_repr::EnumReprPlan;
use crate::plan::flat_fields::FlatFieldsPlan;
use crate::plan::flat_i64_array::{compute_post_o_ir_live_set, FlatI64ArrayPlan};
use crate::plan::native_types::{NativeBody, ReprOutcome};
use crate::plan::pod_flat::PodFlatPlan;
use crate::plan::soa_vec::SoaPlan;

use super::fat_region::{
    install_fat_region_and_bodies, B1Step, FatRegionEnv, HeapSnapshot, InstalledStrRegion,
    LaneStrategy, LinkWorld, NativeContainerModes, StrProvState, WithoutReprBodiesGuard, WorldTxn,
};
use super::o_group::{merge_o_stats, o_group, o_group_with_cache, OGroupCache, OGroupInputs};
use super::report::{LaneDisposition, LaneOutcome, LaneRun, OGroup, Passes};

use super::abi_screen::LocalAbiScreener;
use super::commit::{
    prepare_commits_sparse, refs_of, CommitItemMeta, CommitSink, DeclineSource, PrepareCommitsCx,
    PreparedApply,
};
use super::indexes::item_and_vtable_index_full;
use super::phase_c::{
    build_funcs, build_vtable_pic_index, evict_phase_a_fn_bodies, lower_all_streaming, offered,
    redecode_evicted_fn_bodies, Ctx, LowerAllCx, LoweredBody, LoweredRow, LoweringResult,
    PhaseCRow,
};
use super::stage6_synth::{
    collect_missing_enum_clone_refs_sparse, install_bigint_support_items, install_enum_sentinels,
    make_generated_link_item, str_range_from, wrap_es2018_bigint_const, SyntheticNames,
};

#[cfg(test)]
pub(super) fn run_with_opts(
    dcx: &Sink,
    table: &mut BTreeMap<JsName, LinkItem>,
    reachable: &[JsName],
    opts: &Opts,
    fault: Option<&str>,
) -> LaneRun {
    run_with_opts_and_policy(
        dcx,
        table,
        reachable,
        opts,
        crate::link::DevirtWorldPolicy::WholeProgram,
        fault,
    )
}

pub(super) fn run_with_opts_and_policy(
    dcx: &Sink,
    table: &mut BTreeMap<JsName, LinkItem>,
    reachable: &[JsName],
    opts: &Opts,
    devirt_policy: crate::link::DevirtWorldPolicy,
    fault: Option<&str>,
) -> LaneRun {
    let _lane_scope = crate::profile::scope("lane.total");
    LaneSession::new(dcx, table, reachable, opts, devirt_policy, fault)
        .build_phase_a()
        .run_phase_o_and_b1()
        .plan_abi_phase_b2()
        .lower_phase_c_with_retry()
        .install_synthesized()
        .commit()
}

/// Ordered monotonicity lattice of typed-heap deallocation noop assumptions.
///
/// `TypedAndRaw` implies `TypedOnly`, so downgrading is simply `later < earlier`.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
enum TypedDeallocAssumptions {
    Disabled,
    TypedOnly,
    TypedAndRaw,
}

/// Monotone [`HeapPlan`] assumptions relied upon by [`crate::opt::prune_drops::run`].
///
/// If a post-repr heap refresh revokes any assumption from `true` to `false` (for example
/// downgrading `typed_heap_mode` from `Unregistered` to `BlkRegistered` or `Off`, or newly
/// disqualifying a `Vec<T, Global>` type), any drop glues emptied pre-O under the stronger
/// assumption must be rolled back so `_blk`-registered or non-native allocations never skip
/// deallocation/poisoning.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(super) struct PruneDropsAssumptions {
    native_string: bool,
    native_vec: Option<crate::analysis::heap::TrackedSet<mires_object::jir::TypeId>>,
    typed_dealloc: TypedDeallocAssumptions,
}

impl PruneDropsAssumptions {
    pub(super) fn from_heap(heap: &HeapPlan) -> Self {
        let unregistered_typed =
            heap.is_unregistered_typed_heap() && !heap.has_vec_from_raw_disqualified();
        let typed_dealloc = if !unregistered_typed {
            TypedDeallocAssumptions::Disabled
        } else if !heap.raw_alloc_reachable() {
            TypedDeallocAssumptions::TypedAndRaw
        } else {
            TypedDeallocAssumptions::TypedOnly
        };
        Self {
            native_string: heap.native_string_enabled(),
            native_vec: heap.native_vec_enabled().then(|| heap.disqualified_vecs()),
            typed_dealloc,
        }
    }

    pub(super) fn downgraded_by(&self, later: &Self) -> bool {
        use crate::analysis::heap::TrackedSet;
        let vec_downgraded = match (&self.native_vec, &later.native_vec) {
            (None, _) => false,
            (Some(_), None) => true,
            (Some(TrackedSet::All), Some(_)) => false,
            (Some(TrackedSet::Exact(_)), Some(TrackedSet::All)) => true,
            (Some(TrackedSet::Exact(earlier)), Some(TrackedSet::Exact(later_set))) => {
                !later_set.is_subset(earlier)
            }
        };
        (self.native_string && !later.native_string)
            || vec_downgraded
            || later.typed_dealloc < self.typed_dealloc
    }
}

/// Owned program-wide indexes and analyses held alongside [`LaneCore`], borrowable as a [`Ctx`]
/// independently of [`LinkWorld`] / [`WorldTxn`].
pub(super) struct LaneIndexes<'a> {
    pub(super) opts: &'a Opts,
    pub(super) devirt_policy: crate::link::DevirtWorldPolicy,
    pub(super) items: ItemIndex,
    pub(super) drop_glue: DropGlueIndex,
    pub(super) vec_oob_asserts: crate::lower::js::host::VecOobAssertIndex,
    pub(super) vtables: VtableIndex,
    pub(super) heap_state: HeapSnapshot,
    pub(super) pod_flat: AtEpoch<PodFlatPlan>,
    pub(super) flat_i64_array: FlatI64ArrayPlan,
    pub(super) flat_fields: FlatFieldsPlan,
    pub(super) str_prov: StrProvState,
    pub(super) track_panic_unwind: bool,
}

impl LaneIndexes<'_> {
    pub(super) fn heap(&self) -> &HeapPlan {
        &self.heap_state.heap
    }

    fn pod_flat_fresh(&self, epoch: IrEpoch) -> &PodFlatPlan {
        self.pod_flat.expect_fresh(epoch, "lane.B1.pod_flat")
    }

    fn pod_flat(&self) -> &PodFlatPlan {
        self.pod_flat.as_conservative_stale()
    }

    fn flat_i64_array(&self) -> &FlatI64ArrayPlan {
        &self.flat_i64_array
    }

    fn flat_fields(&self) -> &FlatFieldsPlan {
        &self.flat_fields
    }

    fn windowed_chunk_slice_params(&self) -> &BTreeMap<JsName, u64> {
        &self.heap_state.windowed_chunk_slice_params
    }

    fn has_int_to_ptr(&self) -> bool {
        self.heap_state.has_int_to_ptr
    }

    fn byte_views(&self) -> ByteViewPlan {
        self.heap_state.byte_views
    }

    fn fat_str(&self) -> bool {
        self.str_prov.is_fat()
    }

    fn op_policy(&self) -> InterceptedOpPolicy {
        InterceptedOpPolicy::from_heap(&self.heap_state.heap, self.str_prov.is_fat())
    }

    fn fast_direct_bytes(&self) -> bool {
        self.heap_state.heap.typed_heap_enabled()
            && !self.heap_state.heap.non_rc_raw_alloc_reachable()
            && self.heap_state.byte_views.mode() != ByteViewMode::RawByteDerefs
    }

    fn ctx(&self) -> Ctx<'_> {
        Ctx {
            opts: self.opts,
            devirt_policy: self.devirt_policy,
            items: &self.items,
            drop_glue: &self.drop_glue,
            vec_oob_asserts: &self.vec_oob_asserts,
            vtables: &self.vtables,
            byte_views: self.heap_state.byte_views,
            heap: &self.heap_state.heap,
            fat_str: self.str_prov.is_fat(),
            track_panic_unwind: self.track_panic_unwind,
        }
    }

    /// When only borrowed strings expose offsets, preserve native owned-string
    /// operations through inlining even though some borrows need fat slices.
    fn o_group_ctx(&self) -> Ctx<'_> {
        let mut ctx = self.ctx();
        if self.str_prov.is_fat_decoupled() && self.opts.is_optimized() {
            ctx.fat_str = false;
        }
        ctx
    }
}

/// Keep shared intern handles alive across retries without cloning the entire item table.
pub(super) struct JirShellSnapshot {
    shells: BTreeMap<JsName, InternsSnapshot>,
}

impl JirShellSnapshot {
    pub(super) fn capture(table: &BTreeMap<JsName, LinkItem>) -> Self {
        let mut shells = BTreeMap::new();
        for (name, item) in table {
            if let Some(snapshot) = item.jir.snapshot_interns() {
                shells.insert(name.clone(), snapshot);
            }
        }
        Self { shells }
    }

    fn restore(&self, table: &mut BTreeMap<JsName, LinkItem>) {
        for (name, snapshot) in &self.shells {
            if let Some(item) = table.get_mut(name) {
                item.jir.restore_interns(snapshot);
            }
        }
    }
}

/// Epoch-stamped effects summaries: ABI planning queries [`Self::fresh`] against the current
/// [`FuncTable::epoch`], while conservative later passes read [`Self::latest`].
///
/// Any IR mutation automatically advances [`FuncTable::epoch`], so summaries can never silently
/// appear fresh after a pass mutates function bodies.
pub(super) struct EffectsState(pub(super) Option<AtEpoch<EffectsSummaries>>);

impl EffectsState {
    pub(super) const fn absent() -> Self {
        Self(None)
    }

    fn from_cache(cache: Option<OGroupCache>) -> (Self, u64, u64) {
        match cache {
            None => (Self(None), 0, 0),
            Some(cache) => {
                let (summaries, asserts, comps) = cache.into_effects_and_range();
                (Self(summaries), asserts, comps)
            }
        }
    }

    pub(super) fn fresh(&self, current_epoch: IrEpoch) -> Option<&EffectsSummaries> {
        self.0
            .as_ref()
            .and_then(|stamped| stamped.get_fresh(current_epoch))
    }

    pub(super) fn latest(&self) -> Option<&EffectsSummaries> {
        self.0.as_ref().map(AtEpoch::as_conservative_stale)
    }
}

/// Other passes can install bodies even when native representation planning is skipped.
/// Once that planner emits bodies, keep subsequent heap decisions compatible with them.
pub(super) enum ReprState {
    Skipped(ReprOutcome),
    Applied {
        outcome: ReprOutcome,
        locked_modes: NativeContainerModes,
    },
    /// Native representations were cleared for a fail-closed retry. Keeps `was_applied` so
    /// `js-opt-report` still emits an empty `ReprBlock` when planning had run, while preventing
    /// retry helpers such as `apply_utf16_str_plan` from re-committing `native_types`.
    RolledBack {
        outcome: ReprOutcome,
        was_applied: bool,
    },
}

impl ReprState {
    pub(super) fn outcome(&self) -> &ReprOutcome {
        match self {
            Self::Skipped(outcome)
            | Self::Applied { outcome, .. }
            | Self::RolledBack { outcome, .. } => outcome,
        }
    }

    pub(super) fn outcome_mut(&mut self) -> &mut ReprOutcome {
        match self {
            Self::Skipped(outcome)
            | Self::Applied { outcome, .. }
            | Self::RolledBack { outcome, .. } => outcome,
        }
    }

    pub(super) const fn allows_native_repr(&self) -> bool {
        matches!(self, Self::Applied { .. })
    }

    #[cfg(test)]
    pub(super) const fn is_applied(&self) -> bool {
        matches!(self, Self::Applied { .. })
    }

    #[cfg(test)]
    pub(super) const fn is_rolled_back(&self) -> bool {
        matches!(self, Self::RolledBack { .. })
    }

    const fn can_upgrade_modes(&self) -> bool {
        matches!(self, Self::Applied { locked_modes, .. } if locked_modes.can_upgrade())
    }

    const fn modes_upgraded_by(&self, heap: &HeapPlan) -> bool {
        matches!(self, Self::Applied { locked_modes, .. } if locked_modes.is_upgraded_by(heap))
    }

    fn replace_applied(&mut self, new_outcome: ReprOutcome, new_modes: NativeContainerModes) {
        *self = Self::Applied {
            outcome: new_outcome,
            locked_modes: new_modes,
        };
    }

    /// Clamps `heap` to the container modes locked when `outcome.bodies` were emitted.
    pub(super) fn clamp_heap_if_locked(&self, heap: &mut HeapPlan) {
        if let Self::Applied {
            outcome,
            locked_modes,
        } = self
        {
            if !outcome.bodies.is_empty() || !outcome.ssa_bodies.is_empty() {
                locked_modes.clamp_heap(heap);
            }
        }
    }

    pub(super) fn clear_for_retry(&mut self) {
        let was_applied = matches!(
            self,
            Self::Applied { .. }
                | Self::RolledBack {
                    was_applied: true,
                    ..
                }
        );
        let emptied = self.outcome().emptied();
        *self = Self::RolledBack {
            outcome: emptied,
            was_applied,
        };
    }

    pub(super) fn report_block(&self) -> Option<super::report::ReprBlock> {
        match self {
            Self::Skipped(_)
            | Self::RolledBack {
                was_applied: false, ..
            } => None,
            Self::Applied { outcome, .. }
            | Self::RolledBack {
                outcome,
                was_applied: true,
            } => Some(outcome.block.clone()),
        }
    }
}

#[derive(Default)]
pub(super) struct ActiveSoaHelpers(Vec<JsName>);

impl ActiveSoaHelpers {
    fn clear_world_txn(&mut self, world: &mut WorldTxn<'_>) {
        let (_txn, defined, live) = world.split_txn_and_sets_mut();
        for helper in self.0.drain(..) {
            defined.remove(&helper);
            live.remove(&helper);
        }
    }

    fn activate_world_txn(&mut self, plan: &SoaPlan, world: &mut WorldTxn<'_>) {
        self.clear_world_txn(world);
        self.0 = plan.all_helper_names();
        for helper in &self.0 {
            world.register_name(helper.clone());
        }
    }
}

/// Which speculative plans remain enabled in an active [`Speculation`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum SpeculativeTier {
    /// Initial optimized lowering attempt with all enabled speculative plans active.
    Full,
    /// Primary speculative plans (`abi_flat`, `native_types`, `soa_vec`, `pod_flat`,
    /// `flat_i64_array`) were rolled back; only string plans (`utf16_str`, `fat_region` /
    /// `host_str_region`) remain eligible.
    StrOnly,
}

/// Pristine Stage A artifacts preserved across optimized retries.
pub(super) struct OptPristine {
    pub(super) enum_plan: Option<EnumReprPlan>,
    /// Non-`Option`: every optimized lane captures original intern shells up front.
    pub(super) pristine_shells: JirShellSnapshot,
    pub(super) initial_str_prov: StrProvState,
}

struct StageB1Opt<'a> {
    world: WorldTxn<'a>,
    o_stats: OGroup,
    effects: EffectsState,
    o_range_asserts: u64,
    o_range_comparisons: u64,
    repr: ReprState,
    fat_str_opt: FatStrOptCtx,
    str_region: InstalledStrRegion,
    react_report: Option<AtEpoch<mires_jsast::artifact::ReactArtifactReport>>,
}

/// Release the undo log and native bodies before allocating the final rendered output.
struct StageB1Committed {
    o_stats: OGroup,
    o_range_asserts: u64,
    o_range_comparisons: u64,
    repr_report: Option<super::report::ReprBlock>,
    committed_iter_types: BTreeSet<mires_object::jir::TypeId>,
    committed_collections:
        BTreeMap<mires_object::jir::TypeId, crate::lower::semantic_ops::map::NativeCollectionKind>,
    fat_str_opt: FatStrOptCtx,
    str_region: InstalledStrRegion,
    react_report: Option<mires_jsast::artifact::ReactArtifactReport>,
}

impl StageB1Committed {
    fn dev(str_region: InstalledStrRegion) -> Self {
        Self {
            o_stats: OGroup::default(),
            o_range_asserts: 0,
            o_range_comparisons: 0,
            repr_report: None,
            committed_iter_types: BTreeSet::new(),
            committed_collections: BTreeMap::new(),
            fat_str_opt: FatStrOptCtx::default(),
            str_region,
            react_report: None,
        }
    }
}

struct StageB2 {
    plan: AbiPlan,
    abi_clone_names: BTreeSet<JsName>,
}

/// Complete transactional state of one speculative optimized lowering attempt.
///
/// Owned by value so [`Self::roll_back`] destructures every field exhaustively (no `..`),
/// preventing any speculative artifact, synthetic item, or transaction from leaking across
/// retries.
pub(super) struct Speculation<'a> {
    pub(super) world: WorldTxn<'a>,
    pub(super) tier: SpeculativeTier,
    pub(super) o_stats: OGroup,
    pub(super) effects: EffectsState,
    pub(super) o_range_asserts: u64,
    pub(super) o_range_comparisons: u64,
    pub(super) repr: ReprState,
    pub(super) fat_str_opt: FatStrOptCtx,
    pub(super) str_region: InstalledStrRegion,
    pub(super) react_report: Option<AtEpoch<mires_jsast::artifact::ReactArtifactReport>>,
    pub(super) abi_plan: AbiPlan,
    pub(super) abi_clone_names: BTreeSet<JsName>,
    pub(super) pre_abi_loc_undo: Vec<super::pre_abi_loc::PreAbiLocUndo>,
    pub(super) soa_allowed: bool,
    pub(super) active_soa_helpers: ActiveSoaHelpers,
}

/// Report-accounting shells preserved across [`Speculation::roll_back`].
pub(super) struct RollbackCarry {
    pub(super) emptied_abi: AbiPlan,
    pub(super) rolled_back_repr: ReprState,
}

impl<'a> Speculation<'a> {
    fn has_primary_plans(&self, core: &LaneCore<'_>, soa_plan: &SoaPlan) -> bool {
        !self.abi_plan.is_empty()
            || !self.repr.outcome().touched.is_empty()
            || !soa_plan.is_empty()
            || !core.indexes.pod_flat().is_empty()
            || !core.indexes.flat_i64_array().is_empty()
            || !core.indexes.flat_fields().is_empty()
    }

    fn has_str_plans(&self, core: &LaneCore<'_>) -> bool {
        self.str_region.is_speculative_region() || core.indexes.heap().utf16_str_enabled()
    }

    /// Commits the active [`WorldTxn`] and shrinks all Phase B1/B2 state into committed output.
    fn commit(self) -> (LinkWorld<'a>, StageB1Committed, StageB2) {
        let Self {
            world,
            tier: _,
            o_stats,
            effects,
            o_range_asserts,
            o_range_comparisons,
            repr,
            fat_str_opt,
            str_region,
            react_report,
            abi_plan,
            abi_clone_names,
            pre_abi_loc_undo: _,
            soa_allowed: _,
            active_soa_helpers: _,
        } = self;
        let repr_report = repr.report_block();
        let committed_iter_types = repr.outcome().committed_iter_types.clone();
        let committed_collections = repr.outcome().committed_collections().clone();
        drop(effects);
        drop(repr);
        let world = world.commit();
        (
            world,
            StageB1Committed {
                o_stats,
                o_range_asserts,
                o_range_comparisons,
                repr_report,
                committed_iter_types,
                committed_collections,
                fat_str_opt,
                str_region,
                react_report: react_report.map(AtEpoch::into_inner),
            },
            StageB2 {
                plan: abi_plan,
                abi_clone_names,
            },
        )
    }

    /// Exhaustively destructures every field (no `..`), cleans up synthetic items and indexes,
    /// rolls back the RAII [`WorldTxn`], and restores pristine Stage A intern shells and newtype
    /// constant rewrites.
    pub(super) fn roll_back(
        self,
        core: &mut LaneCore<'_>,
        pristine: &OptPristine,
    ) -> (LinkWorld<'a>, RollbackCarry) {
        let _scope = crate::profile::scope("lane.retry");
        let Self {
            mut world,
            tier: _,
            o_stats: _,
            effects: _,
            o_range_asserts: _,
            o_range_comparisons: _,
            mut repr,
            fat_str_opt: _,
            str_region,
            react_report: _,
            abi_plan,
            abi_clone_names,
            pre_abi_loc_undo,
            soa_allowed: _,
            mut active_soa_helpers,
        } = self;

        super::pre_abi_loc::PreAbiLocUndo::restore_all(pre_abi_loc_undo, &mut core.indexes.items);
        active_soa_helpers.clear_world_txn(&mut world);
        for register in abi_plan.spill_names() {
            world.unregister_name_if_absent(register);
        }
        if let Some(sentinel) = abi_plan.sentinel_err_name() {
            world.unregister_name_if_absent(sentinel);
        }
        for clone in abi_clone_names {
            world.remove_synthetic_item(&clone);
        }
        for added in str_region.added_items() {
            world.remove_synthetic_item(added);
        }
        for id in str_region.added_item_ids() {
            core.indexes.items.remove(id);
        }

        core.indexes.str_prov = pristine.initial_str_prov;
        core.indexes.pod_flat = AtEpoch::new(IrEpoch::INITIAL, PodFlatPlan::default());
        core.indexes.flat_i64_array = FlatI64ArrayPlan::default();
        core.indexes.flat_fields = FlatFieldsPlan::default();
        core.indexes.heap_state.heap.disable_utf16_str();
        core.names.clone_from(&core.original_names);

        // Restore original bodies before undoing edits. Re-decoding also lost the
        // newtype constant rewrites that the retained enum layout still requires.
        let redecoded = redecode_evicted_fn_bodies(world.table_mut(), &core.original_names);
        let mut world = world.rollback();
        pristine.pristine_shells.restore(world.table_mut());
        if let Some(enum_plan) = pristine.enum_plan.as_ref() {
            crate::plan::enum_repr::reapply_newtype_const_trees(
                world.table_mut(),
                enum_plan,
                &redecoded,
            );
        }

        let emptied_abi = abi_plan.emptied();
        repr.clear_for_retry();
        (
            world,
            RollbackCarry {
                emptied_abi,
                rolled_back_repr: repr,
            },
        )
    }
}

/// Terminal non-speculative lowering plans (used for Dev builds and after all speculative tiers
/// roll back to baseline). Holds a non-transactional [`LinkWorld`] and cannot roll back further.
struct BaselinePlans<'a> {
    world: LinkWorld<'a>,
    o_stats: OGroup,
    effects: EffectsState,
    o_range_asserts: u64,
    o_range_comparisons: u64,
    repr: ReprState,
    fat_str_opt: FatStrOptCtx,
    str_region: InstalledStrRegion,
    abi_plan: AbiPlan,
}

impl<'a> BaselinePlans<'a> {
    fn into_committed(self) -> (LinkWorld<'a>, StageB1Committed, StageB2) {
        let repr_report = self.repr.report_block();
        let committed_iter_types = self.repr.outcome().committed_iter_types.clone();
        let committed_collections = self.repr.outcome().committed_collections().clone();
        drop(self.effects);
        drop(self.repr);
        (
            self.world,
            StageB1Committed {
                o_stats: self.o_stats,
                o_range_asserts: self.o_range_asserts,
                o_range_comparisons: self.o_range_comparisons,
                repr_report,
                committed_iter_types,
                committed_collections,
                fat_str_opt: self.fat_str_opt,
                str_region: self.str_region,
                react_report: None,
            },
            StageB2 {
                plan: self.abi_plan,
                abi_clone_names: BTreeSet::new(),
            },
        )
    }
}

/// Statically bounded Phase C lowering attempt: either a transactional [`Speculation`] that can
/// roll back cleanly, or a terminal [`BaselinePlans`] with no speculative plans.
enum Attempt<'a> {
    Speculative(Box<Speculation<'a>>),
    Baseline(Box<BaselinePlans<'a>>),
}

struct SpeculativeDone<'a> {
    world: LinkWorld<'a>,
    stage_b1: StageB1Committed,
    stage_b2: StageB2,
    result: LoweringResult,
}

enum SpeculativeStepOutcome<'a> {
    Done(Box<SpeculativeDone<'a>>),
    Retry {
        spec: Box<Speculation<'a>>,
        allow_str_plans: bool,
    },
}

struct LaneSession<'a> {
    dcx: &'a Sink,
    table: &'a mut BTreeMap<JsName, LinkItem>,
    reachable: &'a [JsName],
    opts: &'a Opts,
    devirt_policy: crate::link::DevirtWorldPolicy,
    fault: Option<&'a str>,
}

pub(super) struct LaneCore<'a> {
    pub(super) dcx: &'a Sink,
    pub(super) reachable: &'a [JsName],
    pub(super) opts: &'a Opts,
    pub(super) fault: Option<&'a str>,
    pub(super) indexes: LaneIndexes<'a>,
    pub(super) original_names: Vec<JsName>,
    pub(super) names: Vec<JsName>,
}

/// Shrunk lane state entering [`PhaseCLowered`]: drops Phase A/B indexes (`items`, `drop_glue`,
/// `vtables`, `windowed_chunk_slice_params`, `original_names`, `names`, `fault`) by value instead
/// of manually clearing fields.
struct LaneCoreCommitted<'a> {
    dcx: &'a Sink,
    world: LinkWorld<'a>,
    reachable: &'a [JsName],
    opts: &'a Opts,
    byte_views: ByteViewPlan,
    heap: HeapPlan,
    plain_box_only: bool,
    str_prov: StrProvState,
    pod_flat: PodFlatPlan,
    flat_i64_array: FlatI64ArrayPlan,
    flat_fields: FlatFieldsPlan,
}

impl<'a> LaneCoreCommitted<'a> {
    fn from_core(core: LaneCore<'a>, world: LinkWorld<'a>) -> Self {
        let LaneCore {
            dcx,
            reachable,
            opts,
            fault: _,
            indexes,
            original_names: _,
            names: _,
        } = core;
        let LaneIndexes {
            opts: _,
            devirt_policy: _,
            items: _,
            drop_glue: _,
            vec_oob_asserts: _,
            vtables: _,
            heap_state,
            pod_flat,
            flat_i64_array,
            flat_fields,
            str_prov,
            track_panic_unwind: _,
        } = indexes;
        let HeapSnapshot {
            byte_views,
            heap,
            plain_box_only,
            windowed_chunk_slice_params: _,
            has_int_to_ptr: _,
        } = heap_state;
        Self {
            dcx,
            world,
            reachable,
            opts,
            byte_views,
            heap,
            plain_box_only,
            str_prov,
            pod_flat: pod_flat.into_inner(),
            flat_i64_array,
            flat_fields,
        }
    }

    fn into_final(self) -> LaneCoreFinal<'a> {
        let Self {
            dcx,
            world,
            reachable: _,
            opts,
            byte_views,
            mut heap,
            plain_box_only,
            str_prov,
            pod_flat: _,
            flat_i64_array: _,
            flat_fields: _,
        } = self;
        heap.disable_utf16_str();
        LaneCoreFinal {
            dcx,
            world,
            opts,
            byte_views,
            heap,
            plain_box_only,
            str_prov,
        }
    }
}

/// Shrunk lane state entering [`PhaseInstalled`]: drops `pod_flat`, `flat_i64_array`, and
/// `reachable` by value before Stage 6 hoisting and Stage 7 commit allocate peak output buffers.
struct LaneCoreFinal<'a> {
    dcx: &'a Sink,
    world: LinkWorld<'a>,
    opts: &'a Opts,
    byte_views: ByteViewPlan,
    heap: HeapPlan,
    plain_box_only: bool,
    str_prov: StrProvState,
}

struct PhaseADev<'a> {
    core: LaneCore<'a>,
    world: LinkWorld<'a>,
    funcs: FuncTable<PreAbi>,
}

struct PhaseAOpt<'a> {
    core: LaneCore<'a>,
    world: LinkWorld<'a>,
    pristine: OptPristine,
    funcs: FuncTable<PreAbi>,
}

enum PhaseA<'a> {
    Dev(Box<PhaseADev<'a>>),
    Opt(Box<PhaseAOpt<'a>>),
}

struct PhaseB1Dev<'a> {
    core: LaneCore<'a>,
    world: LinkWorld<'a>,
    str_region: InstalledStrRegion,
    funcs: FuncTable<PreAbi>,
}

struct PhaseB1Opt<'a> {
    core: LaneCore<'a>,
    pristine: OptPristine,
    stage_b1: StageB1Opt<'a>,
    funcs: FuncTable<PreAbi>,
}

enum PhaseB1Planned<'a> {
    Dev(Box<PhaseB1Dev<'a>>),
    Opt(Box<PhaseB1Opt<'a>>),
}

struct PhaseB2Dev<'a> {
    core: LaneCore<'a>,
    world: LinkWorld<'a>,
    str_region: InstalledStrRegion,
    abi_plan: AbiPlan,
    synth: SyntheticNames,
    funcs: FuncTable<PreAbi>,
}

/// Planning leaves signatures intact until the driver can rewrite both ends of each call.
struct PhaseB2Opt<'a> {
    core: LaneCore<'a>,
    pristine: OptPristine,
    speculation: Box<Speculation<'a>>,
    synth: SyntheticNames,
    funcs: FuncTable<PreAbi>,
}

enum PhaseB2Ready<'a> {
    Dev(Box<PhaseB2Dev<'a>>),
    Opt(Box<PhaseB2Opt<'a>>),
}

struct PhaseCLowered<'a> {
    core: LaneCoreCommitted<'a>,
    has_enum_sentinel: bool,
    stage_b1: StageB1Committed,
    stage_b2: StageB2,
    synth: SyntheticNames,
    result: LoweringResult,
}

struct PhaseInstalled<'a> {
    core: LaneCoreFinal<'a>,
    stage_b1: StageB1Committed,
    stage_b2: StageB2,
    result: LoweringResult,
    added_items: bool,
    unaudited_post_o_declined: BTreeSet<JsName>,
}

impl<'a> LaneSession<'a> {
    fn new(
        dcx: &'a Sink,
        table: &'a mut BTreeMap<JsName, LinkItem>,
        reachable: &'a [JsName],
        opts: &'a Opts,
        devirt_policy: crate::link::DevirtWorldPolicy,
        fault: Option<&'a str>,
    ) -> Self {
        Self {
            dcx,
            table,
            reachable,
            opts,
            devirt_policy,
            fault,
        }
    }

    fn build_phase_a(self) -> PhaseA<'a> {
        let Self {
            dcx,
            table,
            reachable,
            opts,
            devirt_policy,
            fault,
        } = self;
        let mut world = LinkWorld::from_reachable(table, reachable);
        // Every item of the program by its semantic identity: what the host lowering resolves a
        // closure body's name and arity through (`lower/js/host.rs`).
        let (items, drop_glue, vtables, vec_oob_asserts) =
            item_and_vtable_index_full(world.table());
        let original_names = offered(world.table(), reachable, opts);
        let names = original_names.clone();

        // Specialize before SSA construction so discriminants, cell boxing and pointer
        // forms all use the same type table.
        let allow_enum_repr = PassConfig::from_opts(opts).enum_repr();
        let enum_plan = allow_enum_repr.then(|| {
            let empty_excluded = BTreeSet::new();
            let plan = crate::profile::time("lane.A.enum_repr", || {
                crate::plan::enum_repr::specialize_table(
                    world.table_mut(),
                    reachable,
                    &original_names,
                    &empty_excluded,
                    opts,
                )
            });
            install_enum_sentinels(&mut world, &plan);
            plan
        });

        // A retry rebuilds the functions consumed by the first rewrite.
        let default_heap = HeapPlan::default();
        let phase_a_ctx = Ctx {
            opts,
            devirt_policy,
            items: &items,
            drop_glue: &drop_glue,
            vec_oob_asserts: &vec_oob_asserts,
            vtables: &vtables,
            byte_views: ByteViewPlan::default(),
            heap: &default_heap,
            fat_str: false,
            track_panic_unwind: false,
        };
        let mut pristine_funcs = {
            let _scope = crate::profile::scope("lane.A.build_funcs");
            build_funcs(world.table(), &original_names, &phase_a_ctx)
        };
        crate::opt::type_id_fold::fold_const_type_id_branches(
            world.table(),
            world.live(),
            &mut pristine_funcs,
        );
        if opts.is_optimized() {
            let (table, _defined, live) = world.split_mut();
            fold_unused_custom_panic_hook(table, live, &mut pristine_funcs);
        }
        let empty_native_bodies = BTreeMap::new();
        let str_prov_plan = crate::profile::time("lane.A.str_prov", || {
            crate::analysis::str_provenance::analyze_plan(
                world.table(),
                &pristine_funcs,
                &empty_native_bodies,
                opts.roots(),
            )
        });
        let str_prov = StrProvState::from_plan(&str_prov_plan);
        let heap_state = if opts.is_optimized() {
            crate::profile::time("lane.A.heap", || {
                refresh_heap_analyses(
                    world.table(),
                    &pristine_funcs,
                    &empty_native_bodies,
                    opts,
                    enum_plan.as_ref(),
                    str_prov,
                    None,
                )
            })
        } else {
            HeapSnapshot::conservative_dev(str_prov.is_fat())
        };
        // Effects-summary coverage: analysis only, stderr only, computed on demand.
        if crate::env::read_bool_knob(crate::env::EnvKnob::SummaryReport) == Some(true) {
            crate::analysis::effects::print_report(world.table(), &pristine_funcs);
        }
        let track_panic_unwind =
            crate::opt::prune_invoke::program_uses_js_panic_error(world.table(), &pristine_funcs);
        let pristine_shells = opts.is_optimized().then(|| {
            crate::profile::time("lane.A.clone_pristine", || {
                JirShellSnapshot::capture(world.table())
            })
        });
        // Once SSA owns the CFG, only a retry needs to decode the original body again.
        crate::profile::time("lane.A.evict_fn_bodies", || {
            evict_phase_a_fn_bodies(world.table_mut(), &pristine_funcs, opts);
        });

        let funcs = FuncTable::from_map(pristine_funcs);
        let core = LaneCore {
            dcx,
            reachable,
            opts,
            fault,
            indexes: LaneIndexes {
                opts,
                devirt_policy,
                items,
                drop_glue,
                vec_oob_asserts,
                vtables,
                heap_state,
                pod_flat: AtEpoch::new(funcs.epoch(), PodFlatPlan::default()),
                flat_i64_array: FlatI64ArrayPlan::default(),
                flat_fields: FlatFieldsPlan::default(),
                str_prov,
                track_panic_unwind,
            },
            original_names,
            names,
        };
        match pristine_shells {
            Some(pristine_shells) => PhaseA::Opt(Box::new(PhaseAOpt {
                core,
                world,
                pristine: OptPristine {
                    enum_plan,
                    pristine_shells,
                    initial_str_prov: str_prov,
                },
                funcs,
            })),
            None => PhaseA::Dev(Box::new(PhaseADev { core, world, funcs })),
        }
    }
}

struct OAndReprAttempt {
    o_stats: OGroup,
    effects: EffectsState,
    o_range_asserts: u64,
    o_range_comparisons: u64,
    repr: ReprState,
    needs_pre_o_drop_rollback: bool,
}

impl<'a> PhaseA<'a> {
    fn run_phase_o_and_b1(self) -> PhaseB1Planned<'a> {
        match self {
            Self::Dev(dev) => PhaseB1Planned::Dev(Box::new(dev.run_phase_o_and_b1())),
            Self::Opt(opt) => PhaseB1Planned::Opt(Box::new(opt.run_phase_o_and_b1())),
        }
    }
}

impl<'a> PhaseADev<'a> {
    fn run_phase_o_and_b1(mut self) -> PhaseB1Dev<'a> {
        if LaneStrategy::MonolithicDev.runs_whole_program(B1Step::TailCallOpt) {
            crate::profile::time("lane.O.tail_call", || {
                let has_custom_allocator =
                    crate::opt::tail_call::table_has_custom_allocator(self.world.table());
                let mut empty_repr = BTreeMap::new();
                let table = self.world.table_mut();
                self.funcs.mutate_batch(|entries, _| {
                    let drop_stats = crate::opt::tail_call::eliminate_recursive_drop_glue(
                        table,
                        entries,
                        &mut empty_repr,
                        None,
                        crate::opt::tail_call::DropGlueTcoOptions {
                            has_custom_allocator,
                            allow_cross_universe: true,
                        },
                    );
                    let self_tco =
                        crate::opt::tail_call::run_self_tail_calls(table, entries, None, None);
                    !drop_stats.funcs_transformed.is_empty() || !self_tco.is_empty()
                });
            });
        }
        let str_region = InstalledStrRegion::uniform(self.core.indexes.fat_str());
        PhaseB1Dev {
            core: self.core,
            world: self.world,
            str_region,
            funcs: self.funcs,
        }
    }
}

/// Restores Stage A IR and rebuilds `funcs` after a transactional rollback.
fn restore_pristine_stage_a(
    core: &mut LaneCore<'_>,
    world: &mut LinkWorld<'_>,
    pristine: &OptPristine,
    funcs: &mut FuncTable<PreAbi>,
    refresh_heap: bool,
) {
    let ctx = core.indexes.ctx();
    let mut rebuilt = build_funcs(world.table(), &core.original_names, &ctx);
    crate::opt::type_id_fold::fold_const_type_id_branches(
        world.table(),
        world.live(),
        &mut rebuilt,
    );
    if core.opts.is_optimized() {
        let (table, _defined, live) = world.split_mut();
        fold_unused_custom_panic_hook(table, live, &mut rebuilt);
    }
    evict_phase_a_fn_bodies(world.table_mut(), &rebuilt, core.opts);
    *funcs = FuncTable::from_map(rebuilt);
    core.indexes.str_prov = pristine.initial_str_prov;
    core.indexes.pod_flat = AtEpoch::new(funcs.epoch(), PodFlatPlan::default());
    if refresh_heap {
        let empty_native_bodies = BTreeMap::new();
        core.indexes.heap_state = refresh_heap_analyses(
            world.table(),
            funcs.as_map(),
            &empty_native_bodies,
            core.opts,
            pristine.enum_plan.as_ref(),
            core.indexes.str_prov,
            None,
        );
    }
}

/// Attempts a post-O upgrade of `repr` when post-repr inlining unlocked `native_string_enabled`
/// or `native_vec_enabled`.
fn try_upgrade_post_o_repr(
    core: &LaneCore<'_>,
    world: &WorldTxn<'_>,
    funcs: &mut FuncTable<PreAbi>,
    repr: &mut ReprState,
    enum_plan: Option<&EnumReprPlan>,
) -> Option<HeapSnapshot> {
    if !repr.can_upgrade_modes() {
        return None;
    }
    // Post-repr Phase O (`allow_std_post_repr = true`) can inline and prune cold stdlib
    // fallback paths (e.g. `from_iter_in_place` -> `needs_realloc() == false` ->
    // `Global::shrink_impl_runtime`), unlocking `native_string_enabled` /
    // `native_vec_enabled`. Re-emit `repr.bodies` against the upgraded `HeapPlan` when
    // that happens so native bodies and lowered items stay in lockstep instead of
    // clamping the post-O upgrade back down to the stale pre-repr flags.
    let snapshot = crate::profile::time("lane.B1.heap_post_o_check", || {
        refresh_heap_analyses(
            world.table(),
            funcs.as_map(),
            &repr.outcome().bodies,
            core.opts,
            enum_plan,
            core.indexes.str_prov,
            Some(core.indexes.pod_flat()),
        )
    });
    if !repr.modes_upgraded_by(&snapshot.heap) {
        return Some(snapshot);
    }
    let repr_live = crate::analysis::heap::filter_live_for_repr(
        world.table(),
        funcs.as_map(),
        world.live(),
        core.opts,
        &snapshot.heap,
    );
    let repr_cx = crate::plan::native_types::ReprCx {
        opts: core.opts,
        drop_glue: &core.indexes.drop_glue,
        heap: &snapshot.heap,
    };
    let new_repr = crate::profile::time("lane.B1.native_types.post_o", || {
        crate::plan::native_types::plan_and_commit_post_o(
            world.table(),
            funcs.as_map(),
            &repr_live,
            &repr_cx,
            repr.outcome(),
        )
    });
    let verify_snapshot = crate::profile::time("lane.B1.heap_post_o_verify", || {
        refresh_heap_analyses(
            world.table(),
            funcs.as_map(),
            &new_repr.bodies,
            core.opts,
            enum_plan,
            core.indexes.str_prov,
            Some(core.indexes.pod_flat()),
        )
    });
    let upgraded_modes = NativeContainerModes::from_heap(&snapshot.heap);
    if NativeContainerModes::from_heap(&verify_snapshot.heap) == upgraded_modes
        && repr.outcome().is_compatible_post_o_upgrade(&new_repr)
    {
        for (name, ssa_func) in &new_repr.ssa_bodies {
            if !repr.outcome().ssa_bodies.contains_key(name) {
                funcs.replace_ok(name.clone(), ssa_func.clone());
            }
        }
        if !new_repr.authenticated_random_state_ctors.is_empty() {
            let table = world.table();
            funcs.mutate_batch(|entries, batch_touched| {
                let rs_dirty = crate::plan::native_types::eliminate_dead_random_state_calls(
                    table,
                    entries,
                    &new_repr.authenticated_random_state_ctors,
                    &new_repr.discarding_hasher_callees,
                );
                let changed = !rs_dirty.is_empty();
                batch_touched.extend(rs_dirty);
                changed
            });
        }
        let mut new_repr = new_repr;
        let mut merged_touched = repr.outcome().touched.clone();
        merged_touched.extend(new_repr.touched.iter().cloned());
        new_repr.touched = merged_touched;
        repr.replace_applied(new_repr, upgraded_modes);
        Some(verify_snapshot)
    } else {
        Some(snapshot)
    }
}

/// Runs one transactional attempt of Pre-Repr O-group -> DeadStaticOnce -> PodFlat ->
/// NativeTypes -> Pre-O PruneDrops -> Post-Repr O-group -> Post-O Heap Refresh.
fn run_opt_o_and_repr_once<'a>(
    core: &mut LaneCore<'_>,
    world: LinkWorld<'a>,
    funcs: &mut FuncTable<PreAbi>,
    enum_plan: Option<&EnumReprPlan>,
    allow_pre_o_prune_drops: bool,
) -> (WorldTxn<'a>, OAndReprAttempt) {
    let strategy = LaneStrategy::MonolithicOpt;
    let passes = PassConfig::from_opts(core.opts);
    let empty_native_bodies = BTreeMap::new();
    let mut world = world.begin_txn();

    let (mut o_stats, mut o_cache) = if strategy.runs_whole_program(B1Step::PreReprOGroup) {
        crate::profile::time("lane.O", || core.run_o_if_enabled(&mut world, funcs))
    } else {
        (OGroup::default(), None)
    };

    if strategy.runs_whole_program(B1Step::DeadStaticOnce) {
        let mut dso_touched = BTreeSet::new();
        {
            let (table, _defined, live) = world.split_table_and_sets_mut();
            funcs.mutate_batch(|entries, batch_touched| {
                let mut touched = crate::profile::time("lane.B1.dead_static_once", || {
                    crate::opt::dead_static_once::run(
                        table,
                        entries,
                        live,
                        core.opts,
                        &core.indexes.items,
                    )
                });
                let sym_touched = crate::profile::time("lane.B1.promote_symbol_once", || {
                    crate::opt::dead_static_once::promote_pure_symbol_once(
                        table,
                        entries,
                        live,
                        core.opts,
                        &core.indexes.items,
                    )
                });
                touched.extend(sym_touched);
                let changed = !touched.is_empty();
                batch_touched.extend(touched.iter().cloned());
                dso_touched = touched;
                changed
            });
        }
        if !dso_touched.is_empty() {
            if let Some(cache) = o_cache.as_mut() {
                cache.mark_dirty(dso_touched);
            }
        }
    }

    core.refresh_str_prov_string_obs(world.table(), funcs.as_map(), &empty_native_bodies);
    let pod_flat_plan = if strategy.runs_whole_program(B1Step::PodFlat) && passes.pod_flat() {
        crate::profile::time("lane.B1.pod_flat", || {
            PodFlatPlan::analyze(
                world.table(),
                funcs.as_map(),
                &empty_native_bodies,
                world.live(),
                core.opts,
            )
        })
    } else {
        PodFlatPlan::default()
    };
    core.indexes.pod_flat = AtEpoch::new(funcs.epoch(), pod_flat_plan);
    core.indexes.heap_state = crate::profile::time("lane.B1.heap_pre_repr", || {
        refresh_heap_analyses(
            world.table(),
            funcs.as_map(),
            &empty_native_bodies,
            core.opts,
            enum_plan,
            core.indexes.str_prov,
            Some(core.indexes.pod_flat_fresh(funcs.epoch())),
        )
    });
    let pre_repr_native_modes = NativeContainerModes::from_heap(core.indexes.heap());

    let mut repr =
        if strategy.runs_whole_program(B1Step::NativeTypes) && passes.native_representations() {
            let repr_live = crate::analysis::heap::filter_live_for_repr(
                world.table(),
                funcs.as_map(),
                world.live(),
                core.opts,
                core.indexes.heap(),
            );
            let repr_cx = crate::plan::native_types::ReprCx {
                opts: core.opts,
                drop_glue: &core.indexes.drop_glue,
                heap: core.indexes.heap(),
            };
            let outcome = crate::profile::time("lane.B1.native_types", || {
                crate::plan::native_types::plan_and_commit(
                    world.table(),
                    funcs.as_map(),
                    &repr_live,
                    &repr_cx,
                )
            });
            if !outcome.ssa_bodies.is_empty() {
                let mut dirty = Vec::with_capacity(outcome.ssa_bodies.len());
                for (name, ssa_func) in &outcome.ssa_bodies {
                    funcs.replace_ok(name.clone(), ssa_func.clone());
                    dirty.push(name.clone());
                }
                if let Some(cache) = o_cache.as_mut() {
                    cache.mark_dirty(dirty);
                }
            }
            if !outcome.authenticated_random_state_ctors.is_empty() {
                let mut rs_dirty = BTreeSet::new();
                let table = world.table();
                funcs.mutate_batch(|entries, batch_touched| {
                    let dirty = crate::profile::time("lane.B1.random_state_dce", || {
                        crate::plan::native_types::eliminate_dead_random_state_calls(
                            table,
                            entries,
                            &outcome.authenticated_random_state_ctors,
                            &outcome.discarding_hasher_callees,
                        )
                    });
                    let changed = !dirty.is_empty();
                    batch_touched.extend(dirty.iter().cloned());
                    rs_dirty = dirty;
                    changed
                });
                if let Some(cache) = o_cache.as_mut() {
                    cache.mark_dirty(rs_dirty);
                }
            }
            ReprState::Applied {
                outcome,
                locked_modes: pre_repr_native_modes,
            }
        } else {
            ReprState::Skipped(ReprOutcome::default())
        };

    let pre_prune_assumptions = PruneDropsAssumptions::from_heap(core.indexes.heap());
    let pre_noop_drop_glues = repr.outcome().noop_drop_glues.clone();
    let pre_committed_rcfree = repr.outcome().committed_rcfree_types.clone();
    let mut had_pre_o_pruned_drops = false;

    let (effects, o_range_asserts, o_range_comparisons) = if strategy
        .runs_whole_program(B1Step::PostReprOGroup)
        && passes.o_group()
    {
        if allow_pre_o_prune_drops && strategy.runs_whole_program(B1Step::PreOPruneDrops) {
            let mut pruned_drops = BTreeSet::new();
            {
                let table = world.table();
                let heap = core.indexes.heap();
                funcs.mutate_batch(|entries, batch_touched| {
                    let pruned = crate::profile::time("lane.B1.prune_drops", || {
                        crate::opt::prune_drops::run_with_extra_noops_and_rcfree(
                            table,
                            entries,
                            heap,
                            &repr.outcome().noop_drop_glues,
                            &repr.outcome().committed_rcfree_types,
                        )
                    });
                    let changed = !pruned.is_empty();
                    batch_touched.extend(pruned.iter().cloned());
                    pruned_drops = pruned;
                    changed
                });
            }
            had_pre_o_pruned_drops = !pruned_drops.is_empty();
            if let Some(cache) = o_cache.as_mut() {
                cache.mark_dirty(pruned_drops);
            }
            if strategy.runs_whole_program(B1Step::PreOReactMemoZeroCopy) {
                let mut zc_touched = BTreeSet::new();
                {
                    let mut guarded = WithoutReprBodiesGuard::new(funcs, &repr.outcome().bodies);
                    let (table, _defined, live) = world.split_table_and_sets_mut();
                    let items = &core.indexes.items;
                    let heap = core.indexes.heap();
                    guarded.mutate_batch(|entries, batch_touched| {
                        let touched = crate::profile::time("lane.B1.react_memo_zero_copy", || {
                            crate::opt::react_memo::run_pre_post_repr_zero_copy(
                                table, entries, live, items, heap,
                            )
                        });
                        let changed = !touched.is_empty();
                        batch_touched.extend(touched.iter().cloned());
                        zc_touched = touched;
                        changed
                    });
                }
                if !zc_touched.is_empty() {
                    had_pre_o_pruned_drops = true;
                    if let Some(cache) = o_cache.as_mut() {
                        cache.mark_dirty(zc_touched);
                    }
                }
            }
        }
        {
            let mut guarded = WithoutReprBodiesGuard::new(funcs, &repr.outcome().bodies);
            let ctx = core.indexes.o_group_ctx();
            let (txn, _defined, live) = world.split_txn_and_sets_mut();
            let post_o = crate::profile::time("lane.O.post_repr", || {
                o_group_with_cache(
                    txn,
                    &mut guarded,
                    OGroupInputs {
                        ctx: &ctx,
                        live,
                        allow_std_post_repr: true,
                        extra_deletable_when_unused: &repr
                            .outcome()
                            .authenticated_random_state_ctors,
                    },
                    &mut o_cache,
                )
            });
            merge_o_stats(&mut o_stats, post_o);
        }
        EffectsState::from_cache(o_cache)
    } else {
        EffectsState::from_cache(o_cache)
    };

    core.refresh_str_prov_string_obs(world.table(), funcs.as_map(), &repr.outcome().bodies);
    let post_o_snapshot = if strategy.runs_whole_program(B1Step::PostONativeTypesUpgrade) {
        try_upgrade_post_o_repr(core, &world, funcs, &mut repr, enum_plan)
    } else {
        None
    };
    if let Some(snapshot) = post_o_snapshot {
        core.install_heap_post_repr(snapshot, &repr);
    } else {
        crate::profile::time("lane.B1.heap_post_repr", || {
            core.refresh_heap_post_repr(world.table(), funcs.as_map(), &repr, enum_plan);
        });
    }
    let post_repr_assumptions = PruneDropsAssumptions::from_heap(core.indexes.heap());
    let needs_pre_o_drop_rollback = had_pre_o_pruned_drops
        && (pre_prune_assumptions.downgraded_by(&post_repr_assumptions)
            || !pre_noop_drop_glues.is_subset(&repr.outcome().noop_drop_glues)
            || !pre_committed_rcfree.is_subset(&repr.outcome().committed_rcfree_types));

    (
        world,
        OAndReprAttempt {
            o_stats,
            effects,
            o_range_asserts,
            o_range_comparisons,
            repr,
            needs_pre_o_drop_rollback,
        },
    )
}

/// Runs post-repr tail-call elimination (`eliminate_recursive_drop_glue` + `run_self_tail_calls`)
/// on `funcs`, automatically advancing `funcs.epoch()` when any body changes.
fn run_b1_tail_call_opt(
    table: &mut BTreeMap<JsName, LinkItem>,
    funcs: &mut FuncTable<PreAbi>,
    repr: &mut ReprState,
) {
    let has_custom_allocator = crate::opt::tail_call::table_has_custom_allocator(table);
    let mut repr_bodies_replaced = BTreeSet::new();
    {
        let repr_bodies = &mut repr.outcome_mut().bodies;
        funcs.mutate_batch(|entries, batch_touched| {
            let drop_stats = crate::opt::tail_call::eliminate_recursive_drop_glue(
                table,
                entries,
                repr_bodies,
                None,
                crate::opt::tail_call::DropGlueTcoOptions {
                    has_custom_allocator,
                    allow_cross_universe: true,
                },
            );
            let changed = !drop_stats.funcs_transformed.is_empty();
            batch_touched.extend(drop_stats.funcs_transformed);
            repr_bodies_replaced = drop_stats.repr_bodies_replaced;
            changed
        });
    }
    {
        let mut guarded = WithoutReprBodiesGuard::new(funcs, &repr.outcome().bodies);
        guarded.mutate_batch(|entries, batch_touched| {
            let self_tco = crate::opt::tail_call::run_self_tail_calls(table, entries, None, None);
            let changed = !self_tco.is_empty();
            batch_touched.extend(self_tco);
            changed
        });
    }
    if !repr_bodies_replaced.is_empty() {
        repr.outcome_mut().touched.extend(repr_bodies_replaced);
    }
}

impl<'a> PhaseAOpt<'a> {
    fn run_phase_o_and_b1(mut self) -> PhaseB1Opt<'a> {
        // Bounded 2-attempt pre-O drop-pruning sequence (no `loop`): if the post-repr heap refresh
        // revokes an assumption that pre-O `prune_drops` relied on, roll back the RAII `WorldTxn`
        // once and replay with destructive drop pruning deferred until after post-repr heap refresh.
        let (mut world, first) = run_opt_o_and_repr_once(
            &mut self.core,
            self.world,
            &mut self.funcs,
            self.pristine.enum_plan.as_ref(),
            true,
        );
        let (mut world, attempt) = if first.needs_pre_o_drop_rollback {
            let redecoded =
                redecode_evicted_fn_bodies(world.table_mut(), &self.core.original_names);
            let mut restored_world = world.rollback();
            self.pristine
                .pristine_shells
                .restore(restored_world.table_mut());
            if let Some(enum_plan) = self.pristine.enum_plan.as_ref() {
                crate::plan::enum_repr::reapply_newtype_const_trees(
                    restored_world.table_mut(),
                    enum_plan,
                    &redecoded,
                );
            }
            restore_pristine_stage_a(
                &mut self.core,
                &mut restored_world,
                &self.pristine,
                &mut self.funcs,
                true,
            );
            run_opt_o_and_repr_once(
                &mut self.core,
                restored_world,
                &mut self.funcs,
                self.pristine.enum_plan.as_ref(),
                false,
            )
        } else {
            (world, first)
        };

        let OAndReprAttempt {
            mut o_stats,
            effects,
            o_range_asserts,
            o_range_comparisons,
            mut repr,
            needs_pre_o_drop_rollback: _,
        } = attempt;

        let strategy = LaneStrategy::MonolithicOpt;
        let post_repr_assumptions = PruneDropsAssumptions::from_heap(self.core.indexes.heap());
        let passes = PassConfig::from_opts(self.core.opts);

        if strategy.runs_whole_program(B1Step::PostReprPruneDrops) && passes.o_group() {
            let noop_dyn_drops = crate::opt::devirtualize::WorldClosure::analyze(
                world.table(),
                self.funcs.as_map(),
                world.live(),
            )
            .noop_dyn_drop_traits(world.table());
            let mut guarded = WithoutReprBodiesGuard::new(&mut self.funcs, &repr.outcome().bodies);
            let table = world.table();
            let live = world.live();
            let heap = self.core.indexes.heap();
            let pruned_any = guarded.mutate_batch(|entries, batch_touched| {
                let post_pruned_drops = crate::profile::time("lane.B1.post_prune_drops", || {
                    crate::opt::prune_drops::run_with_extra_noops_rcfree_and_dyn_noops(
                        table,
                        entries,
                        heap,
                        &repr.outcome().noop_drop_glues,
                        &repr.outcome().committed_rcfree_types,
                        &noop_dyn_drops,
                    )
                });
                let changed = !post_pruned_drops.is_empty();
                batch_touched.extend(post_pruned_drops);
                changed
            });
            if pruned_any && passes.ssa_dce() {
                guarded.mutate_batch(|entries, _| {
                    let pruned = crate::profile::time("lane.B1.post_prune_invoke", || {
                        crate::opt::prune_invoke::run_checked(
                            table,
                            entries,
                            live,
                            self.core.opts.roots(),
                        )
                    });
                    o_stats.witnesses_recorded += pruned.witnesses_recorded;
                    o_stats.witnesses_failed += pruned.witnesses_failed;
                    pruned.modified > 0
                });
            }
        }

        // Whole-program React SSA memoization (custom-hook `c(N)` memoization + verified
        // event-only `Callback` stabilization): runs after post-repr `o_group` + `prune_drops`,
        // before `plan_abi_phase_b2`.
        let react_report = if strategy.runs_whole_program(B1Step::ReactMemo) {
            let mut memo_report = None;
            let mut memo_touched = BTreeSet::new();
            {
                let mut guarded =
                    WithoutReprBodiesGuard::new(&mut self.funcs, &repr.outcome().bodies);
                let (table, _defined, live) = world.split_table_and_sets_mut();
                let items = &self.core.indexes.items;
                let heap = self.core.indexes.heap();
                let committed_rcfree = &repr.outcome().committed_rcfree_types;
                guarded.mutate_batch(|entries, batch_touched| {
                    let memo_out = crate::profile::time("lane.B1.react_memo", || {
                        crate::opt::react_memo::run_with_rcfree(
                            table,
                            entries,
                            live,
                            items,
                            heap,
                            committed_rcfree,
                        )
                    });
                    memo_report = memo_out.report;
                    let changed = !memo_out.touched.is_empty();
                    batch_touched.extend(memo_out.touched.iter().cloned());
                    memo_touched = memo_out.touched;
                    changed
                });
            }
            if !memo_touched.is_empty() {
                repr.outcome_mut().touched.extend(memo_touched);
            }
            memo_report.map(|report| AtEpoch::new(self.funcs.epoch(), report))
        } else {
            None
        };

        let region_plan = crate::profile::time("lane.B1.fat_region_plan", || {
            self.core.compute_fat_region_plan(
                world.table(),
                self.funcs.as_map(),
                &repr.outcome().bodies,
            )
        });

        // Let inlining see ordinary format calls. Decide which sites to rewrite
        // once the heap plan and string representation are known.
        let active_region = match &region_plan {
            crate::analysis::str_provenance::FatStrRegion::Active(r) => Some(r.as_ref()),
            crate::analysis::str_provenance::FatStrRegion::Disabled => None,
        };
        if strategy.runs_whole_program(B1Step::FmtKernel)
            && self.core.indexes.heap().native_string_enabled()
            && (!self.core.indexes.fat_str() || active_region.is_some())
        {
            let mut skip_bodies: BTreeSet<JsName> = repr.outcome().bodies.keys().cloned().collect();
            if let Some(region) = active_region {
                skip_bodies.extend(region.fat_only.iter().cloned());
                skip_bodies.extend(region.shared_clones.iter().cloned());
            }
            let mut fmt_touched = BTreeSet::new();
            {
                let table = world.table();
                let live = world.live();
                let items = &self.core.indexes.items;
                self.funcs.mutate_batch(|entries, batch_touched| {
                    let touched = crate::profile::time("lane.B1.fmt_kernel", || {
                        crate::lower::semantic_ops::fmt_kernel::commit_universal_native_string_sites(
                            table,
                            entries,
                            live,
                            &skip_bodies,
                            items,
                        )
                    });
                    let changed = !touched.is_empty();
                    batch_touched.extend(touched.iter().cloned());
                    fmt_touched = touched;
                    changed
                });
            }
            if !fmt_touched.is_empty() {
                if passes.ssa_dce() {
                    let mut guarded =
                        WithoutReprBodiesGuard::new(&mut self.funcs, &repr.outcome().bodies);
                    let table = world.table();
                    let live = world.live();
                    guarded.mutate_batch(|entries, _| {
                        let pruned = crate::profile::time("lane.B1.fmt_prune_invoke", || {
                            crate::opt::prune_invoke::run_checked(
                                table,
                                entries,
                                live,
                                self.core.opts.roots(),
                            )
                        });
                        o_stats.witnesses_recorded += pruned.witnesses_recorded;
                        o_stats.witnesses_failed += pruned.witnesses_failed;
                        pruned.modified > 0
                    });
                }
                // Eliminating MIR-inlined `Arguments` (`&raw const *s as NonNull<()>`) can
                // remove the last raw-pointer erasure of `String` / formatted types from
                // `heap.boxed_defs`; refresh before Phase B2/C.
                self.core.refresh_heap_post_repr(
                    world.table(),
                    self.funcs.as_map(),
                    &repr,
                    self.pristine.enum_plan.as_ref(),
                );
                debug_assert!(
                    !post_repr_assumptions
                        .downgraded_by(&PruneDropsAssumptions::from_heap(self.core.indexes.heap())),
                    "invariant: fmt_kernel must not downgrade heap drop-pruning assumptions"
                );
                repr.outcome_mut().touched.extend(fmt_touched);
            }
        }

        let (str_region, fat_str_opt) = self.core.install_b1_str_region_and_tail_call(
            &mut world,
            &mut self.funcs,
            &mut repr,
            &region_plan,
            strategy,
            passes,
        );

        PhaseB1Opt {
            core: self.core,
            pristine: self.pristine,
            stage_b1: StageB1Opt {
                world,
                o_stats,
                effects,
                o_range_asserts,
                o_range_comparisons,
                repr,
                fat_str_opt,
                str_region,
                react_report,
            },
            funcs: self.funcs,
        }
    }
}

impl LaneCore<'_> {
    fn install_b1_str_region_and_tail_call(
        &mut self,
        world: &mut WorldTxn<'_>,
        funcs: &mut FuncTable<PreAbi>,
        repr: &mut ReprState,
        region_plan: &crate::analysis::str_provenance::FatStrRegion,
        strategy: LaneStrategy,
        passes: PassConfig,
    ) -> (InstalledStrRegion, FatStrOptCtx) {
        if strategy.runs_whole_program(B1Step::Utf16StrPlan) && !self.indexes.fat_str() {
            crate::profile::time("lane.B1.utf16_str_plan", || {
                self.apply_utf16_str_plan(world.table(), world.live(), funcs, repr);
            });
        }

        let (str_region, fat_str_opt) = if strategy.runs_whole_program(B1Step::StrRegion) {
            if self.indexes.fat_str() {
                crate::profile::time("lane.B1.install_fat_region", || {
                    self.install_fat_region_and_bodies(
                        world,
                        funcs,
                        &mut repr.outcome_mut().bodies,
                        region_plan,
                    )
                })
            } else {
                let host_region = crate::profile::time("lane.B1.host_str_region", || {
                    let host_plan = self.compute_host_str_region_plan(
                        world.table(),
                        funcs.as_map(),
                        &repr.outcome().bodies,
                    );
                    self.install_host_region_and_bodies(
                        world,
                        &mut repr.outcome_mut().bodies,
                        &host_plan,
                    )
                });
                (host_region, FatStrOptCtx::default())
            }
        } else {
            (
                InstalledStrRegion::uniform(self.indexes.fat_str()),
                FatStrOptCtx::default(),
            )
        };
        if str_region.has_added_items() {
            funcs.mark_epoch_bumped();
        }
        if strategy.runs_whole_program(B1Step::TailCallOpt) {
            crate::profile::time("lane.B1.tail_call", || {
                run_b1_tail_call_opt(world.table_mut(), funcs, repr);
            });
        }
        // `FlatI64ArrayPlan::analyze` performs its own per-type raw-pointer, cast, `RawView`,
        // `Slot`, and memory-intrinsic audit, so unrelated `byte_views.raw_byte_derefs()`
        // elsewhere in the program cannot alias a committed flat `i64`/`u64` array.
        let run_flat_i64 = strategy.runs_whole_program(B1Step::FlatI64Array)
            && passes.group_enabled(PassGroup::I64Pair);
        let run_flat_fields =
            strategy.runs_whole_program(B1Step::FlatFields) && passes.is_optimized();
        let post_o_live = run_flat_i64.then(|| {
            compute_post_o_ir_live_set(
                world.table(),
                funcs.as_map(),
                &repr.outcome().bodies,
                world.live(),
                self.opts,
            )
        });
        let flat_fields_live = run_flat_fields.then(|| {
            crate::plan::flat_fields::compute_flat_fields_live_set(
                world.table(),
                funcs.as_map(),
                &repr.outcome().bodies,
                world.live(),
                self.opts,
                self.indexes.heap(),
            )
        });
        self.indexes.flat_i64_array = if run_flat_i64 {
            crate::profile::time("lane.B1.flat_i64_array", || {
                FlatI64ArrayPlan::analyze(
                    world.table(),
                    funcs.as_map(),
                    &repr.outcome().bodies,
                    post_o_live.as_ref().expect("computed above"),
                    self.opts,
                )
            })
        } else {
            FlatI64ArrayPlan::default()
        };
        self.indexes.flat_fields = if run_flat_fields {
            crate::profile::time("lane.B1.flat_fields", || {
                FlatFieldsPlan::analyze_with_heap(
                    world.table(),
                    funcs.as_map(),
                    &repr.outcome().bodies,
                    flat_fields_live.as_ref().expect("computed above"),
                    self.opts,
                    Some(self.indexes.pod_flat()),
                    Some(&self.indexes.flat_i64_array),
                    Some(self.indexes.heap()),
                )
            })
        } else {
            FlatFieldsPlan::default()
        };
        (str_region, fat_str_opt)
    }
}

impl<'a> PhaseB1Planned<'a> {
    fn plan_abi_phase_b2(self) -> PhaseB2Ready<'a> {
        match self {
            Self::Dev(dev) => PhaseB2Ready::Dev(Box::new(dev.plan_abi_phase_b2())),
            Self::Opt(opt) => PhaseB2Ready::Opt(Box::new(opt.plan_abi_phase_b2())),
        }
    }
}

impl<'a> PhaseB1Dev<'a> {
    fn plan_abi_phase_b2(mut self) -> PhaseB2Dev<'a> {
        let abi_plan = AbiPlan::default();
        let synth = self
            .core
            .prepare_synthetic_names_world(&mut self.world, &abi_plan);
        PhaseB2Dev {
            core: self.core,
            world: self.world,
            str_region: self.str_region,
            abi_plan,
            synth,
            funcs: self.funcs,
        }
    }
}

impl<'a> PhaseB1Opt<'a> {
    fn plan_abi_phase_b2(mut self) -> PhaseB2Opt<'a> {
        let mut pre_abi_loc_undo = Vec::new();
        if PassConfig::from_opts(self.core.opts).flat_abi() {
            let table = self.stage_b1.world.table();
            let live = self.stage_b1.world.live();
            let items = &mut self.core.indexes.items;
            let repr_mut = self.stage_b1.repr.outcome_mut();
            let str_region = &self.stage_b1.str_region;
            let opts = self.core.opts;
            self.funcs.mutate_batch(|entries, batch_touched| {
                let (undo, touched) = crate::profile::time("lane.B2.pre_abi_loc", || {
                    super::pre_abi_loc::strip_dead_caller_locations_pre_abi(
                        table, live, entries, items, repr_mut, str_region, opts,
                    )
                });
                let changed = !touched.is_empty();
                pre_abi_loc_undo = undo;
                batch_touched.extend(touched);
                changed
            });
        }
        let repr_outcome = self.stage_b1.repr.outcome();
        let mut abi_excluded: BTreeSet<crate::jir::semantic::ItemId> = repr_outcome
            .bodies
            .keys()
            .filter_map(|source| self.funcs.get_ok(source).map(|func| func.item))
            .collect();
        // Synthetic `NativeBody` ASTs (e.g. ordered map `key_clone`/`val_clone`/`key_eq`/drop
        // helpers) call referenced Rust items using the baseline calling convention, so those
        // callees must never be rewritten in place to a flat ABI.
        for body in repr_outcome.bodies.values() {
            for stmt in &body.statements {
                crate::jsast::visit_idents(stmt, &mut |ident| {
                    if let Some(Ok(func)) = self.funcs.as_map().get(ident) {
                        abi_excluded.insert(func.item);
                    }
                });
            }
        }
        abi_excluded.extend(self.stage_b1.str_region.abi_excluded_ids());
        if self.core.indexes.heap().native_string_enabled() && !self.core.indexes.fat_str() {
            crate::analysis::host_str_region::collect_str_join_abi_excluded_ids(
                self.stage_b1
                    .world
                    .live()
                    .iter()
                    .filter_map(|name| self.stage_b1.world.table().get(name)),
                &mut abi_excluded,
            );
        }
        // Preserve unflattened `&[[E; N]]` / `&mut [[E; N]]` parameters on functions proven safe
        // for windowed chunk slices so `abi_flat` does not strip `$w` into `(buf, off, len)` lanes
        // and force callers back onto `__rt.chunk_slice` (`new Proxy`).
        for name in self.core.indexes.windowed_chunk_slice_params().keys() {
            if let Some(func) = self.funcs.get_ok(name) {
                abi_excluded.insert(func.item);
            }
        }
        let encode_utf16_abi_opaque = !self.core.indexes.heap().utf16_str_enabled()
            && !self.core.indexes.fat_str()
            && (self.core.indexes.heap().native_string_enabled()
                || !matches!(
                    self.stage_b1.str_region.host_str_mask(),
                    crate::plan::bstr_abi::HostStrMask::None
                ));
        let mut abi_opaque_types;
        let opaque_types = if self.core.indexes.pod_flat().is_empty()
            && self.core.indexes.flat_i64_array.is_empty()
            && self.core.indexes.flat_fields.is_empty()
            && self.core.indexes.heap().split_i64_fields().is_empty()
            && !self.core.indexes.heap().utf16_str_enabled()
            && !encode_utf16_abi_opaque
        {
            Some(&repr_outcome.committed_native_types)
        } else {
            abi_opaque_types = repr_outcome.committed_native_types.clone();
            abi_opaque_types.extend(self.core.indexes.pod_flat().types());
            abi_opaque_types.extend(self.core.indexes.flat_i64_array.types());
            abi_opaque_types.extend(self.core.indexes.flat_fields.types());
            abi_opaque_types.extend(
                self.core
                    .indexes
                    .heap()
                    .split_i64_fields()
                    .iter()
                    .map(|&(ty, _)| ty),
            );
            if self.core.indexes.heap().utf16_str_enabled() {
                crate::analysis::utf16_str::collect_abi_opaque_types(
                    self.stage_b1
                        .world
                        .live()
                        .iter()
                        .filter_map(|name| self.stage_b1.world.table().get(name)),
                    &mut abi_opaque_types,
                );
            } else if encode_utf16_abi_opaque {
                crate::analysis::utf16_str::collect_encode_utf16_abi_opaque_types(
                    self.stage_b1
                        .world
                        .live()
                        .iter()
                        .filter_map(|name| self.stage_b1.world.table().get(name)),
                    &mut abi_opaque_types,
                );
            }
            Some(&abi_opaque_types)
        };
        let precomputed_effects = self.stage_b1.effects.fresh(self.funcs.epoch());
        let mut plan = if !PassConfig::from_opts(self.core.opts).flat_abi() {
            AbiPlan::default()
        } else {
            crate::profile::time("lane.B2.abi_flat", || {
                AbiPlan::plan_with_effects(
                    AbiPlan::input(
                        self.stage_b1.world.table(),
                        self.funcs.as_map(),
                        self.core.opts,
                        &abi_excluded,
                        self.core.indexes.op_policy(),
                    )
                    .with_opaque_types(opaque_types)
                    .with_precomputed_effects(precomputed_effects)
                    .with_host_str(self.stage_b1.str_region.host_str_mask()),
                )
            })
        };
        if !plan.is_empty() {
            let _scope = crate::profile::scope("lane.B2.physical");
            let screener = LocalAbiScreener::new(
                self.stage_b1.world.table(),
                self.funcs.as_map(),
                self.core.opts,
                &plan,
            );
            let is_release_speed =
                self.core.opts.profile() == Some(mires_object::opts::Profile::ReleaseSpeed);
            plan = crate::plan::physical_cost::evaluate_groups_local_for_profile(
                &plan,
                is_release_speed,
                |candidate| screener.screen_local(candidate),
            );
        }
        let abi_clone_names: BTreeSet<JsName> = plan.clones().keys().cloned().collect();
        let table_mut = self.stage_b1.world.table_mut();
        self.funcs.mutate_batch(|entries, batch_touched| {
            plan.install_clones(table_mut, entries);
            batch_touched.extend(abi_clone_names.iter().cloned());
            !abi_clone_names.is_empty()
        });
        self.core
            .register_offered_names_txn(&mut self.stage_b1.world, abi_clone_names.iter().cloned());
        let synth = self
            .core
            .prepare_synthetic_names_txn(&mut self.stage_b1.world, &plan);

        let StageB1Opt {
            world,
            o_stats,
            effects,
            o_range_asserts,
            o_range_comparisons,
            repr,
            fat_str_opt,
            str_region,
            react_report,
        } = self.stage_b1;
        let soa_allowed = PassConfig::from_opts(self.core.opts).soa_vec();
        PhaseB2Opt {
            core: self.core,
            pristine: self.pristine,
            speculation: Box::new(Speculation {
                world,
                tier: SpeculativeTier::Full,
                o_stats,
                effects,
                o_range_asserts,
                o_range_comparisons,
                repr,
                fat_str_opt,
                str_region,
                react_report,
                abi_plan: plan,
                abi_clone_names,
                pre_abi_loc_undo,
                soa_allowed,
                active_soa_helpers: ActiveSoaHelpers::default(),
            }),
            synth,
            funcs: self.funcs,
        }
    }
}

fn log_explain_repr(
    core: &LaneCore<'_>,
    table: &BTreeMap<JsName, LinkItem>,
    live: &BTreeSet<JsName>,
    abi_plan: &AbiPlan,
    repr: &ReprState,
    str_region: &InstalledStrRegion,
    result: &LoweringResult,
) {
    if !crate::env::knob_enabled(crate::env::EnvKnob::ExplainRepr) {
        return;
    }
    let hp = &core.indexes.heap_state.heap;
    let abi_drops = abi_plan.drop_reason_counts();
    let mut seen_tables: BTreeSet<crate::ptr_key::TypeTableKey<'_>> = BTreeSet::new();
    let mut null_niche_ids: BTreeSet<mires_object::jir::TypeId> = BTreeSet::new();
    let mut sentinel_niche_ids: BTreeSet<mires_object::jir::TypeId> = BTreeSet::new();
    for name in live {
        let Some(interns) = table.get(name).and_then(|item| item.jir.interns()) else {
            continue;
        };
        if !seen_tables.insert(crate::ptr_key::TypeTableKey::of(&interns.types)) {
            continue;
        }
        for desc in interns.types.iter() {
            match interns.types.specialized_enum_repr(desc.id) {
                Some(mires_object::jir::types::SpecializedEnumRepr::NullNiche { .. }) => {
                    null_niche_ids.insert(desc.id);
                }
                Some(mires_object::jir::types::SpecializedEnumRepr::SentinelNiche { .. }) => {
                    sentinel_niche_ids.insert(desc.id);
                }
                _ => {}
            }
        }
    }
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
        match str_region {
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
        "[repr] plans: repr_touched={} soa_types={} null_niche={} sentinel_niche={} pod_flat_active={} flat_i64_arr_active={} flat_fields_active={} abi_accepted={} abi_drops={:?}",
        repr.outcome().touched.len(),
        result.final_soa_plan.layouts().len(),
        null_niche_ids.len(),
        sentinel_niche_ids.len(),
        !core.indexes.pod_flat().is_empty(),
        !core.indexes.flat_i64_array().is_empty(),
        !core.indexes.flat_fields().is_empty(),
        abi_plan.flat_map().len(),
        abi_drops,
    );
    for dec in &repr.outcome().block.decisions {
        eprintln!(
            "[repr.decision] {} family={} chosen={} decline={:?}",
            dec.subject,
            dec.family,
            dec.choice.chosen_str(),
            dec.choice.decline_str(),
        );
    }
}

/// Removes tentative ABI or string-region clones that did not lower `Ok` so downstream passes
/// see the exact same table entries as staging clones and copying them in only on `Ok`.
fn prune_unlowered_clones(
    world: &mut LinkWorld<'_>,
    abi_clone_names: &BTreeSet<JsName>,
    str_region: &InstalledStrRegion,
    rows: &[PhaseCRow],
) {
    if abi_clone_names.is_empty() && !str_region.has_added_items() {
        return;
    }
    let lowered_ok: BTreeSet<&JsName> = rows
        .iter()
        .filter_map(|row| match row {
            PhaseCRow::Retained(r) => r.result.is_ok().then_some(&r.name),
            PhaseCRow::Streamed { name, .. } => Some(name),
            PhaseCRow::Declined { .. } => None,
        })
        .collect();
    for name in abi_clone_names.iter().chain(str_region.added_items()) {
        if !lowered_ok.contains(name) {
            world.table_mut().remove(name);
        }
    }
}

#[derive(Default)]
struct FieldEffectsPrepassSummary {
    range_asserts: u64,
    range_comparisons: u64,
    witnesses_recorded: u32,
    witnesses_failed: u32,
    dce_items: Vec<JsName>,
}

impl FieldEffectsPrepassSummary {
    fn fold_into(
        &self,
        o_stats: &mut OGroup,
        o_range_asserts: &mut u64,
        o_range_comparisons: &mut u64,
    ) {
        *o_range_asserts += self.range_asserts;
        *o_range_comparisons += self.range_comparisons;
        o_stats.witnesses_recorded += self.witnesses_recorded;
        o_stats.witnesses_failed += self.witnesses_failed;
        for name in &self.dce_items {
            o_stats.dce_items.insert(name.clone());
        }
    }
}

/// Computes whole-program [`crate::analysis::field_effects::FieldEffects`] over `rewritten_funcs`
/// and runs the verified LICM + GVN + Range prepass before Phase C streaming lowering.
#[expect(
    clippy::too_many_arguments,
    reason = "internal pipeline driver threading immutable tables and mutable AbiRewritten func map"
)]
fn run_field_effects_prepass(
    table: &BTreeMap<JsName, LinkItem>,
    rewritten_funcs: &mut BTreeMap<
        JsName,
        Result<crate::jir::repr::VerifiedFunc<crate::jir::repr::AbiRewritten>, Decline>,
    >,
    repr_bodies: &BTreeMap<JsName, NativeBody>,
    live: &BTreeSet<JsName>,
    abi_plan: &AbiPlan,
    reachable: &[JsName],
    opts: &Opts,
    effects: Option<&crate::analysis::effects::Summaries>,
) -> FieldEffectsPrepassSummary {
    let mut summary = FieldEffectsPrepassSummary::default();
    if !opts.is_optimized() {
        return summary;
    }
    let passes = PassConfig::from_opts(opts);
    if !passes.ssa_gvn() && !passes.ssa_range() {
        return summary;
    }
    // Exclude pre-registered synthetic JS helper names (spill registers, sentinel errors, i64
    // helpers, large-enum clone helpers) that do not correspond to Rust items in `table`, while
    // keeping every real missing item fail-closed inside `field_effects::analyze`.
    let mut excluded_synth: BTreeSet<JsName> = BTreeSet::new();
    for register in abi_plan.spill_names() {
        excluded_synth.insert(register.clone());
    }
    if let Some(sentinel) = abi_plan.sentinel_err_name() {
        excluded_synth.insert(sentinel.clone());
    }
    for helper in crate::lower::js::i64_pair::HELPER_NAMES {
        if !table.contains_key(*helper) {
            excluded_synth.insert(JsName::new((*helper).to_owned()));
        }
    }
    for helper in crate::lower::js::value::all_large_enum_clone_helper_names(table, reachable) {
        if !table.contains_key(&helper) {
            excluded_synth.insert(helper);
        }
    }
    let live_for_fe: BTreeSet<JsName> = live
        .iter()
        .filter(|name| !excluded_synth.contains(*name))
        .cloned()
        .collect();
    let field_effects = crate::profile::time("lane.C.field_effects.analyze", || {
        let has_custom_allocator = crate::opt::tail_call::table_has_custom_allocator(table);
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
        crate::jir::repr::VerifiedFunc<crate::jir::repr::AbiRewritten>,
        &crate::jir::Interns,
    )> = Vec::new();
    for name in live {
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
    let witness_enabled = crate::opt::witness::enabled();
    let results = crate::profile::time("lane.C.field_effects.opt", || {
        crate::par::map_owned(work, |(name, func, interns)| {
            let mut stats = OptStats::default();
            let saved = witness_enabled.then(|| func.clone());
            let outcome = crate::opt::pipeline::optimize_verified_field_effects_prepass(
                func,
                &interns.types,
                interns,
                opts,
                None,
                effects,
                &field_effects,
                Some(name.as_str()),
                &mut stats,
            );
            let res = match outcome {
                Err(Decline::Proof(_)) if saved.is_some() => {
                    let recovered = saved.expect("checked above");
                    let recorded = stats.witnesses_recorded;
                    let failed = stats.witnesses_failed.max(1);
                    stats = OptStats {
                        witnesses_recorded: recorded,
                        witnesses_failed: failed,
                        ..OptStats::default()
                    };
                    Ok(recovered)
                }
                other => other,
            };
            (name, res, stats)
        })
    });
    for (name, res, stats) in results {
        summary.range_asserts += u64::from(stats.asserts_removed);
        summary.range_comparisons += u64::from(stats.range_comparisons_folded);
        summary.witnesses_recorded += stats.witnesses_recorded;
        summary.witnesses_failed += stats.witnesses_failed;
        if stats.ast_dce_changed {
            summary.dce_items.push(name.clone());
        }
        rewritten_funcs.insert(name, res);
    }
    summary
}

/// Executes one transactional [`Speculation`] lowering attempt.
fn run_speculative_attempt<'a>(
    core: &LaneCore<'_>,
    synth: &SyntheticNames,
    mut spec: Box<Speculation<'a>>,
    funcs: FuncTable<PreAbi>,
    plan_retries: u32,
) -> SpeculativeStepOutcome<'a> {
    let mut rewritten_funcs = {
        let _rewrite_scope = crate::profile::scope("lane.rewrite");
        spec.abi_plan
            .rewrite_verified(funcs.into_map(), spec.world.table())
    };
    spec.active_soa_helpers.clear_world_txn(&mut spec.world);
    let fe_summary = run_field_effects_prepass(
        spec.world.table(),
        &mut rewritten_funcs,
        &spec.repr.outcome().bodies,
        spec.world.live(),
        &spec.abi_plan,
        core.reachable,
        core.opts,
        spec.effects.latest(),
    );
    // ABI rewriting shifts parameter positions. Keep the pre-rewrite map for
    // exclusions and recompute masks for emission.
    let post_abi_windowed =
        if !spec.abi_plan.is_empty() && !core.indexes.byte_views().raw_byte_derefs() {
            crate::profile::time("lane.C.windowed_chunk_slice_post_abi", || {
                let abi_plan = &spec.abi_plan;
                let str_region = &spec.str_region;
                let repr_bodies = &spec.repr.outcome().bodies;
                let post_abi_live: BTreeSet<JsName> = spec
                    .world
                    .live()
                    .iter()
                    .filter(|name| !repr_bodies.contains_key(*name))
                    .cloned()
                    .collect();
                Some(
                    crate::analysis::heap::compute_windowed_chunk_slice_params_post_abi(
                        spec.world.table(),
                        &rewritten_funcs,
                        &post_abi_live,
                        Some(core.indexes.pod_flat()),
                        abi_plan,
                        |caller| {
                            let str_repr = str_region.str_repr_for(caller, Some(abi_plan));
                            let plan_retargets = abi_plan.call_retargets(caller);
                            match str_region.merged_retargets_for(str_repr, plan_retargets) {
                                Some(merged) => std::borrow::Cow::Owned(merged),
                                None => std::borrow::Cow::Borrowed(plan_retargets),
                            }
                        },
                    ),
                )
            })
        } else {
            None
        };

    let soa_plan =
        if spec.soa_allowed && LaneStrategy::MonolithicOpt.runs_whole_program(B1Step::SoaPlan) {
            crate::profile::time("lane.C.soa_plan", || {
                Arc::new(crate::plan::soa_vec::plan_with_pod_flat(
                    spec.world.table(),
                    &rewritten_funcs,
                    &spec.repr.outcome().bodies,
                    spec.world.live(),
                    core.opts,
                    core.indexes.heap(),
                    Some(core.indexes.pod_flat()),
                ))
            })
        } else {
            Arc::new(SoaPlan::default())
        };
    spec.active_soa_helpers
        .activate_world_txn(&soa_plan, &mut spec.world);

    let eff_flat_fields = core.indexes.flat_fields().prune_soa_conflicts(
        spec.world.table(),
        spec.world.live(),
        &soa_plan,
    );
    let (rows, recursive_fns, retry) = crate::profile::time("lane.C.lower_all", || {
        let ctx = core.indexes.ctx();
        let windowed = post_abi_windowed
            .as_ref()
            .unwrap_or_else(|| core.indexes.windowed_chunk_slice_params());
        let vtable_pics = (ctx.devirt_policy.allows_whole_program()
            && matches!(
                core.opts.profile(),
                Some(mires_object::opts::Profile::ReleaseSpeed)
            ))
        .then(|| build_vtable_pic_index(spec.world.table(), spec.world.live()));
        let lcx = LowerAllCx {
            table: spec.world.table(),
            names: &core.names,
            ctx: &ctx,
            plan: &spec.abi_plan,
            repr: spec.repr.outcome(),
            repr_body_overrides: None,
            soa: &soa_plan,
            pod_flat: core.indexes.pod_flat(),
            flat_i64_array: core.indexes.flat_i64_array(),
            flat_fields: eff_flat_fields.as_ref(),
            str_region: &spec.str_region,
            effects: spec.effects.latest(),
            windowed_chunk_slice_params: windowed,
            has_int_to_ptr: core.indexes.has_int_to_ptr(),
            defined: spec.world.defined(),
            live: spec.world.live(),
            fault: core.fault,
            bigints: synth.bigint_names.as_ref(),
            vtable_pics: vtable_pics.as_ref(),
        };
        lower_all_streaming(
            &lcx,
            &spec.fat_str_opt,
            core.indexes.heap_state.plain_box_only,
            rewritten_funcs,
        )
    });
    let pruned_flat_fields = match eff_flat_fields {
        std::borrow::Cow::Owned(pruned) => Some(pruned),
        std::borrow::Cow::Borrowed(_) => None,
    };

    if retry {
        let has_primary = spec.has_primary_plans(core, &soa_plan);
        let has_str = spec.has_str_plans(core);
        match spec.tier {
            SpeculativeTier::Full if has_primary => {
                return SpeculativeStepOutcome::Retry {
                    spec,
                    allow_str_plans: true,
                };
            }
            SpeculativeTier::Full if has_str => {
                return SpeculativeStepOutcome::Retry {
                    spec,
                    allow_str_plans: false,
                };
            }
            SpeculativeTier::StrOnly if has_primary || has_str => {
                return SpeculativeStepOutcome::Retry {
                    spec,
                    allow_str_plans: false,
                };
            }
            SpeculativeTier::Full | SpeculativeTier::StrOnly => {}
        }
    }

    let result = LoweringResult {
        rows,
        final_soa_plan: soa_plan,
        pruned_flat_fields,
        plan_retries,
        recursive_fns,
    };
    log_explain_repr(
        core,
        spec.world.table(),
        spec.world.live(),
        &spec.abi_plan,
        &spec.repr,
        &spec.str_region,
        &result,
    );
    fe_summary.fold_into(
        &mut spec.o_stats,
        &mut spec.o_range_asserts,
        &mut spec.o_range_comparisons,
    );
    let (world, stage_b1, stage_b2) = spec.commit();
    SpeculativeStepOutcome::Done(Box::new(SpeculativeDone {
        world,
        stage_b1,
        stage_b2,
        result,
    }))
}

/// Executes one terminal [`BaselinePlans`] lowering attempt (never rolls back).
fn run_baseline_attempt<'a>(
    core: &LaneCore<'_>,
    synth: &SyntheticNames,
    mut baseline: Box<BaselinePlans<'a>>,
    funcs: FuncTable<PreAbi>,
    plan_retries: u32,
) -> (LinkWorld<'a>, StageB1Committed, StageB2, LoweringResult) {
    let mut rewritten_funcs = {
        let _rewrite_scope = crate::profile::scope("lane.rewrite");
        baseline
            .abi_plan
            .rewrite_verified(funcs.into_map(), baseline.world.table())
    };
    let fe_summary = run_field_effects_prepass(
        baseline.world.table(),
        &mut rewritten_funcs,
        &baseline.repr.outcome().bodies,
        baseline.world.live(),
        &baseline.abi_plan,
        core.reachable,
        core.opts,
        baseline.effects.latest(),
    );
    fe_summary.fold_into(
        &mut baseline.o_stats,
        &mut baseline.o_range_asserts,
        &mut baseline.o_range_comparisons,
    );
    let soa_plan = Arc::new(SoaPlan::default());
    let (rows, recursive_fns, _retry) = crate::profile::time("lane.C.lower_all", || {
        let ctx = core.indexes.ctx();
        let vtable_pics = (ctx.devirt_policy.allows_whole_program()
            && matches!(
                core.opts.profile(),
                Some(mires_object::opts::Profile::ReleaseSpeed)
            ))
        .then(|| build_vtable_pic_index(baseline.world.table(), baseline.world.live()));
        let lcx = LowerAllCx {
            table: baseline.world.table(),
            names: &core.names,
            ctx: &ctx,
            plan: &baseline.abi_plan,
            repr: baseline.repr.outcome(),
            repr_body_overrides: None,
            soa: &soa_plan,
            pod_flat: core.indexes.pod_flat(),
            flat_i64_array: core.indexes.flat_i64_array(),
            flat_fields: core.indexes.flat_fields(),
            str_region: &baseline.str_region,
            effects: baseline.effects.latest(),
            windowed_chunk_slice_params: core.indexes.windowed_chunk_slice_params(),
            has_int_to_ptr: core.indexes.has_int_to_ptr(),
            defined: baseline.world.defined(),
            live: baseline.world.live(),
            fault: core.fault,
            bigints: synth.bigint_names.as_ref(),
            vtable_pics: vtable_pics.as_ref(),
        };
        lower_all_streaming(
            &lcx,
            &baseline.fat_str_opt,
            core.indexes.heap_state.plain_box_only,
            rewritten_funcs,
        )
    });
    let result = LoweringResult {
        rows,
        final_soa_plan: soa_plan,
        pruned_flat_fields: None,
        plan_retries,
        recursive_fns,
    };
    log_explain_repr(
        core,
        baseline.world.table(),
        baseline.world.live(),
        &baseline.abi_plan,
        &baseline.repr,
        &baseline.str_region,
        &result,
    );
    let (world, stage_b1, stage_b2) = baseline.into_committed();
    (world, stage_b1, stage_b2, result)
}

/// Rebuilds IR and Phase O / string-region plans after [`Speculation::roll_back`], returning
/// either a `StrOnly` [`Attempt::Speculative`] (when `allow_str_plans` enabled a string plan)
/// or a terminal [`Attempt::Baseline`].
fn rebuild_attempt_after_rollback<'a>(
    core: &mut LaneCore<'_>,
    mut world: LinkWorld<'a>,
    pristine: &OptPristine,
    carry: RollbackCarry,
    allow_str_plans: bool,
) -> (Attempt<'a>, FuncTable<PreAbi>) {
    let mut funcs = FuncTable::new();
    restore_pristine_stage_a(core, &mut world, pristine, &mut funcs, false);
    let RollbackCarry {
        emptied_abi,
        mut rolled_back_repr,
    } = carry;
    core.refresh_heap_post_repr(
        world.table(),
        funcs.as_map(),
        &rolled_back_repr,
        pristine.enum_plan.as_ref(),
    );

    // Re-run Phase O (`run_o` and `post_o`) inside a `WorldTxn` on the pristine table and funcs
    // so the retried program matches a plan-less run byte-for-byte.
    let mut world = world.begin_txn();
    let (mut o_stats, mut retry_cache) = core.run_o_if_enabled(&mut world, &mut funcs);
    if PassConfig::from_opts(core.opts).o_group() {
        let ctx = core.indexes.o_group_ctx();
        let empty_extra_deletable = BTreeSet::new();
        let (txn, _defined, live) = world.split_txn_and_sets_mut();
        let post_o = o_group_with_cache(
            txn,
            &mut funcs,
            OGroupInputs {
                ctx: &ctx,
                live,
                allow_std_post_repr: true,
                extra_deletable_when_unused: &empty_extra_deletable,
            },
            &mut retry_cache,
        );
        merge_o_stats(&mut o_stats, post_o);
    }
    core.refresh_str_prov_string_obs(
        world.table(),
        funcs.as_map(),
        &rolled_back_repr.outcome().bodies,
    );
    let (effects, o_range_asserts, o_range_comparisons) = EffectsState::from_cache(retry_cache);
    core.refresh_heap_post_repr(
        world.table(),
        funcs.as_map(),
        &rolled_back_repr,
        pristine.enum_plan.as_ref(),
    );
    if allow_str_plans && !core.indexes.fat_str() {
        core.apply_utf16_str_plan(
            world.table(),
            world.live(),
            &mut funcs,
            &mut rolled_back_repr,
        );
    }
    let (str_region, fat_str_opt) = if !allow_str_plans {
        (
            InstalledStrRegion::uniform(core.indexes.fat_str()),
            FatStrOptCtx::default(),
        )
    } else if core.indexes.fat_str() {
        let region_plan = core.compute_fat_region_plan(
            world.table(),
            funcs.as_map(),
            &rolled_back_repr.outcome().bodies,
        );
        core.install_fat_region_and_bodies(
            &mut world,
            &mut funcs,
            &mut rolled_back_repr.outcome_mut().bodies,
            &region_plan,
        )
    } else {
        let host_plan = core.compute_host_str_region_plan(
            world.table(),
            funcs.as_map(),
            &rolled_back_repr.outcome().bodies,
        );
        let host_region = core.install_host_region_and_bodies(
            &mut world,
            &mut rolled_back_repr.outcome_mut().bodies,
            &host_plan,
        );
        (host_region, FatStrOptCtx::default())
    };
    if str_region.has_added_items() {
        funcs.mark_epoch_bumped();
    }
    run_b1_tail_call_opt(world.table_mut(), &mut funcs, &mut rolled_back_repr);

    let has_str_plans =
        str_region.is_speculative_region() || core.indexes.heap().utf16_str_enabled();
    let attempt = if allow_str_plans && has_str_plans {
        Attempt::Speculative(Box::new(Speculation {
            world,
            tier: SpeculativeTier::StrOnly,
            o_stats,
            effects,
            o_range_asserts,
            o_range_comparisons,
            repr: rolled_back_repr,
            fat_str_opt,
            str_region,
            react_report: None,
            abi_plan: emptied_abi,
            abi_clone_names: BTreeSet::new(),
            pre_abi_loc_undo: Vec::new(),
            soa_allowed: false,
            active_soa_helpers: ActiveSoaHelpers::default(),
        }))
    } else {
        // Terminal baseline attempt: commit the `WorldTxn` immediately to drop the undo log.
        Attempt::Baseline(Box::new(BaselinePlans {
            world: world.commit(),
            o_stats,
            effects,
            o_range_asserts,
            o_range_comparisons,
            repr: rolled_back_repr,
            fat_str_opt,
            str_region,
            abi_plan: emptied_abi,
        }))
    };
    (attempt, funcs)
}

impl<'a> PhaseB2Ready<'a> {
    /// Retry incompatible shared plans as a unit. Installing only the successful
    /// declarations could leave callers using a signature their callee rejected.
    fn lower_phase_c_with_retry(self) -> PhaseCLowered<'a> {
        match self {
            Self::Dev(dev) => dev.lower_phase_c(),
            Self::Opt(opt) => opt.lower_phase_c_with_retry(),
        }
    }
}

impl<'a> PhaseB2Dev<'a> {
    fn lower_phase_c(self) -> PhaseCLowered<'a> {
        let Self {
            core,
            world,
            str_region,
            abi_plan,
            synth,
            funcs,
        } = self;
        let baseline = Box::new(BaselinePlans {
            world,
            o_stats: OGroup::default(),
            effects: EffectsState::absent(),
            o_range_asserts: 0,
            o_range_comparisons: 0,
            repr: ReprState::Skipped(ReprOutcome::default()),
            fat_str_opt: FatStrOptCtx::default(),
            str_region,
            abi_plan,
        });
        let (world, _dev_b1, stage_b2, result) =
            run_baseline_attempt(&core, &synth, baseline, funcs, 0);
        let stage_b1 = StageB1Committed::dev(_dev_b1.str_region);
        PhaseCLowered {
            core: LaneCoreCommitted::from_core(core, world),
            has_enum_sentinel: false,
            stage_b1,
            stage_b2,
            synth,
            result,
        }
    }
}

impl<'a> PhaseB2Opt<'a> {
    /// Statically bounded lowering sequence (zero loops): `Full -> (optional StrOnly) ->
    /// (optional Baseline)`.
    fn lower_phase_c_with_retry(self) -> PhaseCLowered<'a> {
        let Self {
            mut core,
            pristine,
            speculation,
            synth,
            funcs,
        } = self;

        let (mut world, stage_b1, stage_b2, result) = match run_speculative_attempt(
            &core,
            &synth,
            speculation,
            funcs,
            0,
        ) {
            SpeculativeStepOutcome::Done(done) => {
                (done.world, done.stage_b1, done.stage_b2, done.result)
            }
            SpeculativeStepOutcome::Retry {
                spec,
                allow_str_plans,
            } => {
                let (world, carry) = spec.roll_back(&mut core, &pristine);
                let (next_attempt, retry_funcs) = rebuild_attempt_after_rollback(
                    &mut core,
                    world,
                    &pristine,
                    carry,
                    allow_str_plans,
                );
                match next_attempt {
                    Attempt::Baseline(baseline) => {
                        run_baseline_attempt(&core, &synth, baseline, retry_funcs, 1)
                    }
                    Attempt::Speculative(str_only_spec) => {
                        match run_speculative_attempt(&core, &synth, str_only_spec, retry_funcs, 1)
                        {
                            SpeculativeStepOutcome::Done(done) => {
                                (done.world, done.stage_b1, done.stage_b2, done.result)
                            }
                            SpeculativeStepOutcome::Retry {
                                spec: str_spec,
                                allow_str_plans: _,
                            } => {
                                let (world, carry) = str_spec.roll_back(&mut core, &pristine);
                                let (terminal_attempt, base_funcs) = rebuild_attempt_after_rollback(
                                    &mut core, world, &pristine, carry, false,
                                );
                                let Attempt::Baseline(baseline) = terminal_attempt else {
                                    unreachable!(
                                            "invariant: allow_str_plans = false always builds terminal BaselinePlans"
                                        );
                                };
                                run_baseline_attempt(&core, &synth, baseline, base_funcs, 2)
                            }
                        }
                    }
                }
            }
        };

        prune_unlowered_clones(
            &mut world,
            &stage_b2.abi_clone_names,
            &stage_b1.str_region,
            &result.rows,
        );

        let has_enum_sentinel = pristine
            .enum_plan
            .as_ref()
            .is_some_and(EnumReprPlan::has_synthesized_items);
        drop(pristine);
        PhaseCLowered {
            core: LaneCoreCommitted::from_core(core, world),
            has_enum_sentinel,
            stage_b1,
            stage_b2,
            synth,
            result,
        }
    }
}

impl<'a> PhaseCLowered<'a> {
    /// Stage 6: synthesize enum clone helpers, promoted constant references, constant tables,
    /// ABI spill registers, and ES2018 BigInt support items into `self.core.world`, then shrink
    /// [`LaneCoreCommitted`] into [`LaneCoreFinal`].
    fn install_synthesized(mut self) -> PhaseInstalled<'a> {
        use crate::link::hoist_consts::HoistSkippedSummary;

        let spills = self.stage_b2.plan.spill_items();
        let mut added_items = !spills.is_empty()
            || self.has_enum_sentinel
            || !self.stage_b2.abi_clone_names.is_empty()
            || self.stage_b1.str_region.has_added_items();

        // Synthesize deduplicated deep-clone helpers for large enums BEFORE `hoist_consts::run_sparse`
        // so internal tag encoding and BigInt hoisting process them in lockstep with callers.
        let mut clone_referenced =
            collect_missing_enum_clone_refs_sparse(&self.result.rows, self.core.world.table());
        let clone_prefix = crate::lower::js::value::LARGE_ENUM_CLONE_PREFIX;
        for item in self.core.world.table().values() {
            if item.refs.is_empty() {
                continue;
            }
            for r in item
                .refs
                .range::<str, _>(str_range_from(clone_prefix))
                .take_while(|r| r.as_str().starts_with(clone_prefix))
            {
                if !clone_referenced.contains(r) && !self.core.world.table().contains_key(r) {
                    clone_referenced.insert(r.clone());
                }
            }
        }
        if !clone_referenced.is_empty() {
            let committed_iter_types = &self.stage_b1.committed_iter_types;
            for (helper_name, helper_lowering) in
                crate::lower::js::value::needed_enum_clone_lowerings_for_table(
                    self.core.world.table(),
                    self.core.reachable,
                    &clone_referenced,
                    crate::lower::js::value::FlatPlans {
                        pod_flat: Some(&self.core.pod_flat),
                        flat_i64_array: Some(&self.core.flat_i64_array),
                        flat_fields: Some(
                            self.result
                                .pruned_flat_fields
                                .as_ref()
                                .unwrap_or(&self.core.flat_fields),
                        ),
                        split_i64_fields: Some(self.core.heap.split_i64_fields()),
                        soa: Some(&self.result.final_soa_plan),
                        native_map_iters: (!committed_iter_types.is_empty())
                            .then_some(committed_iter_types),
                        committed_collections: Some(&self.stage_b1.committed_collections),
                        heap: Some(&self.core.heap),
                        string_capacity_observed: Some(self.core.heap.string_capacity_observed()),
                    },
                )
            {
                let inserted = self.core.world.register_item(make_generated_link_item(
                    helper_name.clone(),
                    ItemKind::Fn,
                    helper_lowering.refs.clone(),
                    "large enum clone helper",
                ));
                if inserted {
                    self.result
                        .rows
                        .push(PhaseCRow::Retained(Box::new(LoweredRow {
                            name: helper_name,
                            result: Ok(LoweredBody::from_item(helper_lowering, false)),
                            stats: OptStats::default(),
                            alloc: None,
                        })));
                    added_items = true;
                }
            }
        }

        let eff_flat_fields = self
            .result
            .pruned_flat_fields
            .as_ref()
            .unwrap_or(&self.core.flat_fields);
        let unaudited_post_o_declined: BTreeSet<JsName> = self
            .result
            .rows
            .iter()
            .filter_map(|row| match row {
                PhaseCRow::Declined { name, .. } => {
                    let pre_abi_name = self.stage_b2.plan.clones().get(name).unwrap_or(name);
                    let skip_soa = self.core.heap.skips_hook(self.core.world.table().get(name));
                    let audited = eff_flat_fields.is_item_audited(pre_abi_name)
                        && self.core.flat_i64_array.is_item_audited(pre_abi_name)
                        && (skip_soa || self.result.final_soa_plan.is_item_audited(name));
                    (!audited).then(|| name.clone())
                }
                PhaseCRow::Retained(entry) if entry.result.is_err() => {
                    let name = &entry.name;
                    let pre_abi_name = self.stage_b2.plan.clones().get(name).unwrap_or(name);
                    let skip_soa = self.core.heap.skips_hook(self.core.world.table().get(name));
                    let audited = eff_flat_fields.is_item_audited(pre_abi_name)
                        && self.core.flat_i64_array.is_item_audited(pre_abi_name)
                        && (skip_soa || self.result.final_soa_plan.is_item_audited(name));
                    (!audited).then(|| name.clone())
                }
                _ => None,
            })
            .collect();

        // `pod_flat`, `flat_i64_array`, and `reachable` are no longer needed after enum-clone
        // helper synthesis: drop them by value before hoisting and Stage 7 allocate peak buffers.
        let mut final_core = self.core.into_final();

        // Synthesize shared module-level `const` bindings for pure immutable promoted constant
        // references (`ConstTree::Reference`, e.g. `&RawWakerVTable::new(...)`) BEFORE
        // `hoist_consts::run_sparse` so internal tag encoding and `apply` process them in lockstep.
        let mut const_refs: BTreeMap<JsName, jsast::Expr> = BTreeMap::new();
        for row in self.result.rows.iter_mut() {
            if let PhaseCRow::Retained(entry) = row {
                if let Ok(lowering) = &mut entry.result {
                    for (const_name, expr) in std::mem::take(&mut lowering.hoisted_consts) {
                        const_refs.entry(const_name).or_insert(expr);
                    }
                }
            }
        }
        let es2018_target = !final_core.opts.ecma_target().supports_bigint_literals();
        for (const_name, expr) in const_refs {
            let expr = wrap_es2018_bigint_const(expr, es2018_target);
            let decl = jsast::const_(const_name.as_str(), expr);
            let refs = refs_of(&decl, &const_name);
            let inserted = final_core.world.register_item(make_generated_link_item(
                const_name.clone(),
                ItemKind::Const,
                refs.clone(),
                "hoisted constant reference",
            ));
            if inserted {
                self.result
                    .rows
                    .push(PhaseCRow::Retained(Box::new(LoweredRow {
                        name: const_name,
                        result: Ok(LoweredBody::from_item(
                            LoweredItem {
                                decl,
                                refs,
                                names: Vec::new(),
                                loc: None,
                                dts: None,
                                zombies: Vec::new(),
                                js_alloc_origins: Vec::new(),
                                bigints: BTreeSet::new(),
                                hoisted_consts: BTreeMap::new(),
                            },
                            false,
                        )),
                        stats: OptStats::default(),
                        alloc: None,
                    })));
                added_items = true;
            }
        }

        let passes = PassConfig::from_opts(final_core.opts);
        if passes.is_optimized() {
            if passes.hoist_consts() {
                let mut skipped_summary = HoistSkippedSummary::default();
                for row in self.result.rows.iter_mut() {
                    if let PhaseCRow::Streamed { name, facts, .. } = row {
                        if let Some(item_facts) = facts.take() {
                            skipped_summary
                                .absorb(item_facts, final_core.world.live().contains(name));
                        }
                    }
                }
                let (table, defined, live) = final_core.world.split_mut();
                added_items |= crate::profile::time("lane.S6.hoist_consts", || {
                    crate::link::hoist_consts::run_sparse(
                        table,
                        &mut self.result.rows,
                        &skipped_summary,
                        defined,
                        live,
                        final_core.opts,
                        final_core.str_prov.is_fat(),
                    )
                });
            }
            if let Some(names) = &self.synth.bigint_names {
                for row in self.result.rows.iter_mut() {
                    let PhaseCRow::Retained(entry) = row else {
                        continue;
                    };
                    let Ok(lowering) = &mut entry.result else {
                        continue;
                    };
                    if !matches!(lowering.decl.as_stmt(), jsast::Stmt::FunctionDecl { .. }) {
                        continue;
                    }
                    let changed = lowering.decl.edit_if_changed(|decl| {
                        let prev_bigints = lowering.bigints.len();
                        crate::lower::bigint::hoist(decl, names, &mut lowering.bigints);
                        lowering.bigints.len() != prev_bigints
                    });
                    if changed {
                        lowering.refs = refs_of(lowering.decl.as_stmt(), &entry.name);
                    }
                }
            }
        }
        for spill in spills {
            // Never `insert`: a register's name was allocated around every name the program already
            // spells (`plan::abi_flat::allocate_spill_names`), and overwriting an item that the
            // program does define would delete it. Unreachable, and a hard error if it ever is not.
            final_core.world.insert_fresh_item_or_err(
                final_core.dcx,
                spill,
                "the flat direct-call ABI spill register",
            );
        }

        // One `const` per BigInt constant the lowerings name, plus the `BigInt` test and the
        // throwing function the guarded uses name, the same way: prepared before `apply` checks a
        // lowering against `defined` and `live`, and never over an item the program defines (the
        // prefix was allocated around all of them). A binding no installed item ends up naming is
        // unreachable and is not printed.
        let constants: BTreeSet<&str> = self
            .result
            .rows
            .iter()
            .filter_map(|row| match row {
                PhaseCRow::Retained(entry) => entry.result.as_ref().ok(),
                PhaseCRow::Streamed { .. } | PhaseCRow::Declined { .. } => None,
            })
            .flat_map(|lowering| lowering.bigints.iter().map(String::as_str))
            .collect();
        let added_bigints = match &self.synth.bigint_names {
            Some(names) => {
                let (table, defined, live) = final_core.world.split_mut();
                install_bigint_support_items(
                    final_core.dcx,
                    table,
                    defined,
                    live,
                    names,
                    constants,
                    final_core.opts,
                )
            }
            None => false,
        };

        PhaseInstalled {
            core: final_core,
            stage_b1: self.stage_b1,
            stage_b2: self.stage_b2,
            result: self.result,
            added_items: added_items || added_bigints,
            unaudited_post_o_declined,
        }
    }
}

struct MonolithicCommitSink<'a> {
    opts: &'a Opts,
    o_stats: &'a OGroup,
    passes: Passes,
    range_asserts: u64,
    range_comparisons: u64,
    witnesses_recorded: u64,
    witnesses_failed: u64,
    outcomes: BTreeMap<JsName, LaneOutcome>,
}

impl CommitSink for MonolithicCommitSink<'_> {
    type Extra = ();

    fn observe_stats(&mut self, stats: &OptStats) {
        self.range_asserts += u64::from(stats.asserts_removed);
        self.range_comparisons += u64::from(stats.range_comparisons_folded);
        self.witnesses_recorded += u64::from(stats.witnesses_recorded);
        self.witnesses_failed += u64::from(stats.witnesses_failed);
    }

    fn on_applied(
        &mut self,
        meta: CommitItemMeta<()>,
        ready: Box<PreparedApply>,
        item: &mut LinkItem,
    ) {
        let applied = ready.install(item);
        let mut host_args = meta.stats.host_args.clone();
        let mut slice_iterator_final_emitted = 0;
        if PassConfig::from_opts(self.opts).ast_dce() {
            host_args.final_emitted = meta.stats.host_args.would_lower;
            slice_iterator_final_emitted = meta.stats.slice_iterator_loops_would_lower;
        }
        record_applied_passes(
            &mut self.passes,
            item,
            &meta.name,
            &meta.stats,
            self.o_stats,
            self.opts,
        );
        self.outcomes.insert(
            meta.name.clone(),
            LaneOutcome {
                name: meta.name,
                class: meta.class,
                disposition: LaneDisposition::Jir {
                    bytes_jir: applied.bytes,
                    bytes_min: applied.bytes_min,
                    refs_equal: !applied.refs_changed,
                },
                alloc_json: meta.alloc,
                js_alloc_json: meta.js_alloc_json,
                host_args,
                slice_iterator_would_lower: meta.stats.slice_iterator_loops_would_lower,
                slice_iterator_final_emitted,
            },
        );
    }

    fn on_declined(&mut self, meta: CommitItemMeta<()>, decline: Decline, source: DeclineSource) {
        let host_args = meta.stats.host_args.clone();
        self.outcomes.insert(
            meta.name.clone(),
            LaneOutcome {
                name: meta.name,
                class: meta.class,
                disposition: LaneDisposition::Declined {
                    decline,
                    refs_equal: source.refs_equal(),
                },
                alloc_json: meta.alloc,
                js_alloc_json: meta.js_alloc_json,
                host_args,
                slice_iterator_would_lower: meta.stats.slice_iterator_loops_would_lower,
                slice_iterator_final_emitted: 0,
            },
        );
    }
}

impl PhaseInstalled<'_> {
    /// Stage 7: apply every lowered declaration into `self.core.world`, emit diagnostics for any
    /// declined item via the shared [`commit_prepared_items`] driver, install required runtime
    /// helper items, and assemble the final [`LaneRun`].
    fn commit(mut self) -> LaneRun {
        let prepared_commits = crate::profile::time("lane.S7.prepare_commits", || {
            prepare_commits_sparse(
                &PrepareCommitsCx {
                    table: self.core.world.table(),
                    defined: self.core.world.defined(),
                    live: self.core.world.live(),
                    opts: self.core.opts,
                    plain_box_only: self.core.plain_box_only,
                    str_region: &self.stage_b1.str_region,
                    plan: &self.stage_b2.plan,
                    fat_str_opt_base: &self.stage_b1.fat_str_opt,
                },
                self.result.rows,
                self.result.recursive_fns.as_ref(),
            )
        });
        let mut sink = MonolithicCommitSink {
            opts: self.core.opts,
            o_stats: &self.stage_b1.o_stats,
            passes: Passes::default(),
            range_asserts: self.stage_b1.o_range_asserts,
            range_comparisons: self.stage_b1.o_range_comparisons,
            witnesses_recorded: u64::from(
                self.stage_b1.o_stats.witnesses_recorded
                    + self.stage_b1.o_stats.inline.witnesses_recorded,
            ),
            witnesses_failed: u64::from(
                self.stage_b1.o_stats.witnesses_failed
                    + self.stage_b1.o_stats.inline.witnesses_failed,
            ),
            outcomes: BTreeMap::new(),
        };
        let unaudited_post_o = &self.unaudited_post_o_declined;
        super::commit::commit_prepared_items_with_post_o_filter(
            self.core.dcx,
            self.core.world.table_mut(),
            prepared_commits.into_iter().map(|c| (c, ())),
            &mut sink,
            Some(self.core.opts),
            |name| unaudited_post_o.contains(name),
        );

        let mut helper_candidates: BTreeSet<JsName> = crate::lower::js::i64_pair::HELPER_NAMES
            .iter()
            .map(|&name| JsName::new(name.to_owned()))
            .collect();
        helper_candidates.extend(self.result.final_soa_plan.all_helper_names());
        let mut existing: BTreeSet<JsName> = BTreeSet::new();
        for cand in &helper_candidates {
            if self.core.world.table().contains_key(cand) {
                existing.insert(cand.clone());
            }
        }
        let mut referenced: BTreeSet<JsName> = BTreeSet::new();
        let mut remaining: Vec<JsName> = helper_candidates.into_iter().collect();
        for item in self.core.world.table().values() {
            if remaining.is_empty() {
                break;
            }
            if item.refs.is_empty() {
                continue;
            }
            remaining.retain(|cand| {
                if item.refs.contains(cand) {
                    referenced.insert(cand.clone());
                    false
                } else {
                    true
                }
            });
        }
        let helper_items = crate::lower::js::i64_pair::needed_helper_items(&referenced, &existing);
        let soa_helper_items = crate::lower::js::soa::needed_helper_items(
            &self.result.final_soa_plan,
            &referenced,
            &existing,
        );
        let added_items =
            self.added_items || !helper_items.is_empty() || !soa_helper_items.is_empty();
        for helper in helper_items.into_iter().chain(soa_helper_items) {
            if let std::collections::btree_map::Entry::Vacant(slot) =
                self.core.world.table_mut().entry(helper.name.clone())
            {
                slot.insert(helper);
            }
        }

        // When region-scoped `fat_str` kept every root/export outside `R`, report `fat_str = false`
        // to `link.rs` so host export facades use fast `StrWireRepr::Bytes`.
        let final_fat_str = self.stage_b1.str_region.facade_fat_str();
        let mut heap = self.core.heap;
        heap.set_fat_str(final_fat_str);
        let host_str_mode = self.stage_b1.str_region.host_str_mode();

        let MonolithicCommitSink {
            outcomes,
            passes,
            range_asserts,
            range_comparisons,
            witnesses_recorded,
            witnesses_failed,
            ..
        } = sink;

        LaneRun {
            outcomes,
            passes,
            o: self.stage_b1.o_stats,
            range_asserts,
            range_comparisons,
            witnesses_recorded,
            witnesses_failed,
            abi_json: self.stage_b2.plan.json(true),
            // The representation plan's accounting: present whenever its analysis ran.
            repr: self.stage_b1.repr_report,
            plan_retries: self.result.plan_retries,
            added_items,
            byte_views: self.core.byte_views,
            heap,
            host_str_mode,
            react_report: self.stage_b1.react_report,
        }
    }
}

impl LaneCore<'_> {
    /// Registers newly offered clone names across `names` and `world` (`defined`, `live`) in
    /// lockstep.
    fn register_offered_names_txn(
        &mut self,
        world: &mut WorldTxn<'_>,
        names: impl IntoIterator<Item = JsName>,
    ) {
        let prev_len = self.names.len();
        for name in names {
            self.names.push(name.clone());
            world.register_name(name);
        }
        if self.names.len() != prev_len {
            self.names.sort();
            self.names.dedup();
        }
    }

    fn run_o_if_enabled(
        &mut self,
        world: &mut WorldTxn<'_>,
        funcs: &mut FuncTable<PreAbi>,
    ) -> (OGroup, Option<OGroupCache>) {
        if PassConfig::from_opts(self.opts).o_group() {
            let ctx = self.indexes.o_group_ctx();
            let (txn, _defined, live) = world.split_txn_and_sets_mut();
            o_group(txn, funcs, &ctx, live)
        } else {
            (OGroup::default(), None)
        }
    }

    fn refresh_str_prov_string_obs<F: Borrow<Func>>(
        &mut self,
        table: &BTreeMap<JsName, LinkItem>,
        funcs: &BTreeMap<JsName, Result<F, Decline>>,
        native_bodies: &BTreeMap<JsName, NativeBody>,
    ) {
        if self.indexes.str_prov.is_fat_decoupled() {
            let post_prov = crate::analysis::str_provenance::analyze_plan(
                table,
                funcs,
                native_bodies,
                self.opts.roots(),
            );
            self.indexes
                .str_prov
                .observe_string_provenance(post_prov.string_provenance_observed());
        }
    }

    fn compute_fat_region_plan<F: Borrow<Func>>(
        &self,
        table: &BTreeMap<JsName, LinkItem>,
        funcs: &BTreeMap<JsName, Result<F, Decline>>,
        repr_bodies: &BTreeMap<JsName, NativeBody>,
    ) -> crate::analysis::str_provenance::FatStrRegion {
        let passes = PassConfig::from_opts(self.opts);
        if self.indexes.fat_str() && passes.is_optimized() && passes.bstr_opt() {
            crate::analysis::str_provenance::compute_fat_region(
                table,
                funcs,
                repr_bodies,
                &self.indexes.vtables,
                self.opts.roots(),
                self.indexes.heap().native_string_enabled(),
                self.indexes.fast_direct_bytes(),
            )
        } else {
            crate::analysis::str_provenance::FatStrRegion::default()
        }
    }

    fn install_fat_region_and_bodies<S>(
        &mut self,
        world: &mut WorldTxn<'_>,
        funcs: &mut FuncTable<S>,
        repr_bodies: &mut BTreeMap<JsName, NativeBody>,
        region_plan: &crate::analysis::str_provenance::FatStrRegion,
    ) -> (InstalledStrRegion, FatStrOptCtx) {
        let fat_str = self.indexes.fat_str();
        let byte_views = self.indexes.byte_views();
        let (txn, defined, live) = world.split_txn_and_sets_mut();
        let mut env = FatRegionEnv {
            defined,
            live,
            names: &mut self.names,
            items: &mut self.indexes.items,
            vtables: &self.indexes.vtables,
            byte_views,
            heap: &mut self.indexes.heap_state.heap,
            fat_str,
            opts: self.opts,
        };
        let mut out = None;
        funcs.mutate_batch(|entries, batch_touched| {
            let (region, opt_ctx) =
                install_fat_region_and_bodies(txn, &mut env, entries, repr_bodies, region_plan);
            let changed = region.has_added_items();
            batch_touched.extend(region.added_items().cloned());
            out = Some((region, opt_ctx));
            changed
        });
        out.expect("mutate_batch executes closure once")
    }

    /// Computes and installs `Utf16StrPlan` when eligible. Any SSA body update advances
    /// `funcs.epoch()` automatically via [`FuncTable::replace_ok`].
    fn apply_utf16_str_plan(
        &mut self,
        table: &BTreeMap<JsName, LinkItem>,
        live: &BTreeSet<JsName>,
        funcs: &mut FuncTable<PreAbi>,
        repr: &mut ReprState,
    ) {
        let plan = crate::analysis::utf16_str::compute_utf16_str_plan(
            table,
            funcs.as_map(),
            repr.outcome(),
            live,
            self.indexes.heap(),
            self.indexes.fat_str(),
            self.opts,
        );
        if !plan.enabled {
            return;
        }
        self.indexes.heap_state.heap.set_utf16_str_enabled(true);
        if repr.allows_native_repr() && PassConfig::from_opts(self.opts).native_representations() {
            let mut repr_live = crate::analysis::heap::filter_live_for_repr(
                table,
                funcs.as_map(),
                live,
                self.opts,
                self.indexes.heap(),
            );
            for name in repr.outcome().touched.iter() {
                if live.contains(name) {
                    repr_live.insert(name.clone());
                }
            }
            let repr_cx = crate::plan::native_types::ReprCx {
                opts: self.opts,
                drop_glue: &self.indexes.drop_glue,
                heap: self.indexes.heap(),
            };
            let new_repr = crate::plan::native_types::plan_and_commit_post_o(
                table,
                funcs.as_map(),
                &repr_live,
                &repr_cx,
                repr.outcome(),
            );
            let cur = repr.outcome();
            if cur.is_compatible_post_o_upgrade(&new_repr) {
                let out = repr.outcome_mut();
                for (name, ssa_func) in &new_repr.ssa_bodies {
                    if !out.ssa_bodies.contains_key(name) {
                        funcs.replace_ok(name.clone(), ssa_func.clone());
                    }
                }
                let mut merged_touched = std::mem::take(&mut out.touched);
                merged_touched.extend(new_repr.touched.iter().cloned());
                *out = new_repr;
                out.touched = merged_touched;
            } else if crate::analysis::utf16_str::repr_needs_utf16_str_upgrade(table, cur, &plan) {
                self.indexes.heap_state.heap.disable_utf16_str();
                return;
            }
        }
        crate::analysis::utf16_str::install_utf16_str_stub_bodies(
            &plan,
            funcs.as_map(),
            live,
            repr.outcome_mut(),
        );
    }

    fn compute_host_str_region_plan<F: Borrow<Func>>(
        &self,
        table: &BTreeMap<JsName, LinkItem>,
        funcs: &BTreeMap<JsName, Result<F, Decline>>,
        repr_bodies: &BTreeMap<JsName, NativeBody>,
    ) -> crate::analysis::host_str_region::HostStrRegion {
        let passes = PassConfig::from_opts(self.opts);
        if !self.indexes.fat_str()
            && passes.is_optimized()
            && passes.bstr_opt()
            && crate::analysis::host_str_region::env_enabled()
        {
            crate::analysis::host_str_region::compute_host_str_region(
                crate::analysis::host_str_region::HostStrRegionInput {
                    table,
                    funcs,
                    repr_bodies,
                    item_index: &self.indexes.items,
                    drop_glue: &self.indexes.drop_glue,
                    native_string_enabled: self.indexes.heap().native_string_enabled(),
                    native_vec_enabled: self.indexes.heap().native_vec_enabled()
                        && !self.indexes.heap().has_disqualified_vecs(),
                    string_capacity_observed: self.indexes.heap().string_capacity_observed(),
                },
            )
        } else {
            crate::analysis::host_str_region::HostStrRegion::Disabled
        }
    }

    fn install_host_region_and_bodies(
        &mut self,
        world: &mut WorldTxn<'_>,
        repr_bodies: &mut BTreeMap<JsName, NativeBody>,
        host_plan: &crate::analysis::host_str_region::HostStrRegion,
    ) -> InstalledStrRegion {
        let fat_str = self.indexes.fat_str();
        let byte_views = self.indexes.byte_views();
        let (table, defined, live) = world.split_table_and_sets_mut();
        let mut env = FatRegionEnv {
            defined,
            live,
            names: &mut self.names,
            items: &mut self.indexes.items,
            vtables: &self.indexes.vtables,
            byte_views,
            heap: &mut self.indexes.heap_state.heap,
            fat_str,
            opts: self.opts,
        };
        crate::link::compile::fat_region::install_host_region_and_bodies(
            table,
            &mut env,
            repr_bodies,
            host_plan,
        )
    }

    fn install_heap_post_repr(&mut self, mut snapshot: HeapSnapshot, repr: &ReprState) {
        // `repr.bodies` were emitted against `repr`'s locked container modes; keep the post-repr
        // heap plan in lockstep so native bodies and lowered items agree.
        repr.clamp_heap_if_locked(&mut snapshot.heap);
        self.indexes.heap_state = snapshot;
    }

    fn refresh_heap_post_repr<F: Borrow<Func> + Sync>(
        &mut self,
        table: &BTreeMap<JsName, LinkItem>,
        funcs: &BTreeMap<JsName, Result<F, Decline>>,
        repr: &ReprState,
        enum_plan: Option<&EnumReprPlan>,
    ) {
        if !self.opts.is_optimized() {
            self.indexes.heap_state =
                HeapSnapshot::conservative_dev(self.indexes.str_prov.is_fat());
            return;
        }
        let snapshot = refresh_heap_analyses(
            table,
            funcs,
            &repr.outcome().bodies,
            self.opts,
            enum_plan,
            self.indexes.str_prov,
            Some(self.indexes.pod_flat()),
        );
        self.install_heap_post_repr(snapshot, repr);
    }

    /// Reference validation needs the names of synthetic items before they are emitted.
    fn prepare_synthetic_names_world(
        &self,
        world: &mut LinkWorld<'_>,
        plan: &AbiPlan,
    ) -> SyntheticNames {
        for register in plan.spill_names() {
            world.register_name(register.clone());
        }
        if let Some(sentinel) = plan.sentinel_err_name() {
            world.register_name(sentinel.clone());
        }
        for helper in crate::lower::js::i64_pair::HELPER_NAMES {
            if !world.table().contains_key(*helper) {
                world.register_name(JsName::new((*helper).to_owned()));
            }
        }
        for helper in crate::lower::js::value::all_large_enum_clone_helper_names(
            world.table(),
            self.reachable,
        ) {
            if !world.table().contains_key(&helper) {
                world.register_name(helper);
            }
        }
        let bigint_names = if !self.opts.ecma_target().supports_bigint_literals() {
            crate::lower::bigint::BigIntNames::allocate(world.table(), plan.spill_names())
        } else {
            None
        };
        SyntheticNames { bigint_names }
    }

    pub(super) fn prepare_synthetic_names_txn(
        &self,
        world: &mut WorldTxn<'_>,
        plan: &AbiPlan,
    ) -> SyntheticNames {
        for register in plan.spill_names() {
            world.register_name(register.clone());
        }
        if let Some(sentinel) = plan.sentinel_err_name() {
            world.register_name(sentinel.clone());
        }
        for helper in crate::lower::js::i64_pair::HELPER_NAMES {
            if !world.table().contains_key(*helper) {
                world.register_name(JsName::new((*helper).to_owned()));
            }
        }
        for helper in crate::lower::js::value::all_large_enum_clone_helper_names(
            world.table(),
            self.reachable,
        ) {
            if !world.table().contains_key(&helper) {
                world.register_name(helper);
            }
        }
        // Avoid collisions with private clones and spill registers as well as user symbols.
        let bigint_names = if !self.opts.ecma_target().supports_bigint_literals() {
            crate::lower::bigint::BigIntNames::allocate(world.table(), plan.spill_names())
        } else {
            None
        };
        SyntheticNames { bigint_names }
    }
}

/// Records pass counts and item optimization metadata for a successfully applied item.
pub(super) fn record_applied_passes(
    passes: &mut Passes,
    item: &mut LinkItem,
    name: &JsName,
    stats: &OptStats,
    o_stats: &OGroup,
    opts: &Opts,
) {
    // What `js-opt-report`'s `passes.applied` reads: a pass is applied to an item only when it
    // changed the item AND that item's lowering is what was printed.
    let pass_cfg = PassConfig::from_opts(opts);
    if stats.sroa_changed && pass_cfg.sroa_ast() {
        passes.applied.sroa += 1;
        item.optimization.applied.insert("sroa".to_owned());
    }
    if (stats.ast_dce_changed || o_stats.dce_items.contains(name)) && pass_cfg.ast_dce() {
        passes.applied.ast_dce += 1;
        item.optimization.applied.insert("ast-dce".to_owned());
    }
    if o_stats.inline.items.contains(name) && pass_cfg.o_group() {
        passes.applied.inline += 1;
    }
    if o_stats.devirt.items.contains(name) && pass_cfg.o_group() {
        passes.applied.devirt += 1;
    }
}

/// Recomputes the reachable byte-view policy, heap plan, and post-SSA SMI `u32` / split `i64`
/// fields together so the `raw_byte_derefs` guard cannot drift between initial lowering and
/// retries.
fn refresh_heap_analyses<F: Borrow<Func> + Sync>(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<F, Decline>>,
    native_bodies: &BTreeMap<JsName, NativeBody>,
    opts: &Opts,
    enum_plan: Option<&EnumReprPlan>,
    str_prov: StrProvState,
    pod_flat: Option<&PodFlatPlan>,
) -> HeapSnapshot {
    let byte_views = crate::analysis::byte_views::analyze_reachable(
        table,
        funcs,
        native_bodies,
        opts.roots(),
        pod_flat,
    );
    let analysis = crate::analysis::heap::analyze_reachable_with_str_prov_and_pod_flat_ex(
        crate::analysis::heap::HeapAnalysisInput {
            table,
            funcs,
            native_bodies,
            opts,
            byte_views,
            fat_str: str_prov.is_fat(),
            string_provenance_observed: str_prov.string_observed(),
            pod_flat,
        },
    );
    let mut snapshot = HeapSnapshot {
        byte_views,
        heap: analysis.plan,
        plain_box_only: analysis.plain_box_only,
        windowed_chunk_slice_params: analysis.windowed_chunk_slice_params,
        has_int_to_ptr: analysis.has_int_to_ptr,
    };
    snapshot.refresh_post_ssa_enum_fields(table, funcs, enum_plan);
    snapshot
}
