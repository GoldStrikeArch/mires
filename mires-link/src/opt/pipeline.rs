//! Rewrites consume the current IR. Check witnesses while the block and value IDs they
//! name still refer to that revision, before cleanup can renumber them.
//!
//! DCE can split a merge on a known discriminant, exposing an aggregate to escape analysis.
//! Scalarizing it in turn exposes redundant block parameters for the next DCE round.

use crate::analysis::arena::ProgramBoundsFacts;
use crate::analysis::effects::Summaries as EffectsSummaries;
use crate::analysis::field_effects::FieldEffects;
use crate::jir::decline::{Decline, LowerDecline, OpClass, ProofDecline};
use crate::jir::repr::{CarrierPolicy, Func, FuncMut, FuncStage, VerifiedFunc};
use crate::jir::TypeTable;
use crate::opts::Opts;

use super::pass_config::{JirPass, PassConfig, PassGroup};
use super::witness::{self, WitnessBatch, WitnessedPass};
use super::{dce, partial_escape::PeaStats, range};

#[path = "loop_unroll.rs"]
mod loop_unroll;

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct OptStats {
    pub host_args: super::host_args::HostArgsStats,
    /// Whether `sroa` (the partial escape analysis) changed the function.
    pub sroa_changed: bool,
    /// Whether `ast-dce` changed the function.
    pub ast_dce_changed: bool,
    /// Bounds-check asserts the range pass removed.
    pub asserts_removed: u32,
    /// Aligned slice-prefix comparisons the range pass folded.
    pub range_comparisons_folded: u32,
    /// Exact standard-library slice-adapter loops that would lower to checked cursors.
    pub slice_iterator_loops_would_lower: u32,
    /// Witnesses the passes recorded.
    pub witnesses_recorded: u32,
    pub witnesses_failed: u32,
    /// What the escape analysis saw.
    pub pea: PeaStats,
}

impl OptStats {
    /// Whether the range pass removed any bounds assert or folded any comparison.
    #[inline]
    pub const fn range_changed(&self) -> bool {
        self.asserts_removed > 0 || self.range_comparisons_folded > 0
    }
}

/// Operating mode of one per-function optimizer pipeline invocation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum PipelineMode {
    Full {
        inject_fault: bool,
        dynamic_witness: bool,
        max_pea_rounds: usize,
    },
    /// A sizing probe may defer verification until the end. Its scratch IR is never emitted.
    LightProbe,
}

impl PipelineMode {
    const fn verifies_steps(self) -> bool {
        matches!(self, Self::Full { .. })
    }

    const fn checks_witnesses(self) -> bool {
        matches!(self, Self::Full { .. })
    }

    const fn injects_fault(self) -> bool {
        matches!(
            self,
            Self::Full {
                inject_fault: true,
                ..
            }
        )
    }

    const fn dynamic_witness(self) -> bool {
        matches!(
            self,
            Self::Full {
                dynamic_witness: true,
                ..
            }
        )
    }

    const fn max_pea_rounds(self) -> usize {
        match self {
            Self::Full { max_pea_rounds, .. } => max_pea_rounds,
            Self::LightProbe => 1,
        }
    }

    const fn runs_gvn_and_range(self) -> bool {
        matches!(self, Self::Full { .. })
    }

    const fn sinks_pure_ops(self) -> bool {
        matches!(self, Self::Full { .. })
    }
}

/// Shared immutable inputs for one per-function optimizer pipeline invocation.
struct PipelineCx<'a> {
    table: &'a TypeTable,
    interns: &'a crate::jir::interns::Interns,
    opts: &'a Opts,
    facts: Option<&'a ProgramBoundsFacts>,
    effects: Option<&'a EffectsSummaries>,
    field_effects: Option<&'a FieldEffects>,
    fn_name: Option<&'a str>,
    mode: PipelineMode,
}

impl PipelineCx<'_> {
    #[inline]
    fn bisect_enabled(&self, pass: &'static str) -> bool {
        self.fn_name
            .is_none_or(|name| super::bisect::enabled(pass, name))
    }
}

/// Bitmask of fixpoint passes known to be clean (no-op on the current IR revision).
///
/// Maintained automatically by [`PipelineTarget::run_step`]: whenever any mutating step marks its
/// [`FuncMut`] dirty, every bit in that step's [`PipelineStep::invalidates_on_change`] mask is
/// cleared; whenever a fixpoint pass leaves its [`FuncMut`] clean, its own bit in
/// [`PipelineStep::certifies_on_unchanged`] is set.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
struct CleanMask(u8);

impl CleanMask {
    const EMPTY: Self = Self(0);
    const PROMOTE: Self = Self(1 << 0);
    const DCE: Self = Self(1 << 1);
    const PEA: Self = Self(1 << 2);
    const ALL: Self = Self(Self::PROMOTE.0 | Self::DCE.0 | Self::PEA.0);

    #[inline]
    const fn contains(self, bits: Self) -> bool {
        (self.0 & bits.0) == bits.0
    }

    #[inline]
    const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    #[inline]
    fn mark_clean(&mut self, bits: Self) {
        self.0 |= bits.0;
    }

    #[inline]
    fn invalidate(&mut self, bits: Self) {
        self.0 &= !bits.0;
    }
}

/// Canonical per-step identity for [`PipelineTarget::run_step`].
///
/// Centralizes the [`JirPass`] diagnostic label, the [`CleanMask`] bits automatically invalidated
/// when [`FuncMut`] is dirtied, and the [`CleanMask`] bit certified clean when [`FuncMut`] stays
/// unmodified, making forgotten manual `*_clean` resets structurally impossible.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum PipelineStep {
    HostArgs,
    PromoteCells,
    Dce,
    Pea,
    UnboxCells,
    PostRangeSliceForward,
    SinkPure,
    SliceIter,
    SliceForward,
    LoopScalarPromote,
    Licm,
    Gvn,
    BceHoist,
    Range,
    LoopUnroll,
    MemoSlots,
    DynamicWitness,
}

impl PipelineStep {
    const fn jir_pass(self) -> JirPass {
        match self {
            Self::HostArgs => JirPass::HostArgs,
            Self::PromoteCells
            | Self::Pea
            | Self::UnboxCells
            | Self::PostRangeSliceForward
            | Self::SinkPure => JirPass::Pea,
            Self::Dce => JirPass::Dce,
            Self::SliceIter => JirPass::SliceIter,
            Self::SliceForward => JirPass::SliceForward,
            Self::LoopScalarPromote | Self::Licm => JirPass::Licm,
            Self::Gvn => JirPass::Gvn,
            Self::BceHoist => JirPass::BceHoist,
            Self::Range => JirPass::Range,
            Self::LoopUnroll => JirPass::LoopUnroll,
            Self::MemoSlots => JirPass::MemoSlots,
            Self::DynamicWitness => JirPass::DynamicWitness,
        }
    }

    const fn step_name(self) -> &'static str {
        match self {
            Self::LoopScalarPromote => "loop_scalar_promote",
            other => other.jir_pass().step_name(),
        }
    }

    /// Cleanliness bits invalidated automatically whenever this step mutates the function.
    const fn invalidates_on_change(self) -> CleanMask {
        match self {
            // Every optimizing IR rewrite can expose fresh cell promotions, escape-analysis
            // scalarizations, or dead code.
            Self::HostArgs
            | Self::PromoteCells
            | Self::Dce
            | Self::Pea
            | Self::UnboxCells
            | Self::PostRangeSliceForward
            | Self::SinkPure
            | Self::SliceIter
            | Self::SliceForward
            | Self::LoopScalarPromote
            | Self::Licm
            | Self::Gvn
            | Self::BceHoist
            | Self::Range
            | Self::LoopUnroll
            | Self::MemoSlots => CleanMask::ALL,
            // Dynamic witness materialization inserts verification trap checks only and does not
            // expose new optimization opportunities.
            Self::DynamicWitness => CleanMask::EMPTY,
        }
    }

    /// Cleanliness bit certified automatically whenever this fixpoint step leaves the function
    /// unchanged.
    const fn certifies_on_unchanged(self) -> CleanMask {
        match self {
            Self::PromoteCells => CleanMask::PROMOTE,
            Self::Dce => CleanMask::DCE,
            Self::Pea => CleanMask::PEA,
            Self::HostArgs
            | Self::UnboxCells
            | Self::PostRangeSliceForward
            | Self::SinkPure
            | Self::SliceIter
            | Self::SliceForward
            | Self::LoopScalarPromote
            | Self::Licm
            | Self::Gvn
            | Self::BceHoist
            | Self::Range
            | Self::LoopUnroll
            | Self::MemoSlots
            | Self::DynamicWitness => CleanMask::EMPTY,
        }
    }
}

/// Mutable progress and cleanliness state updated automatically by [`PipelineTarget::run_step`].
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
struct PipelineState {
    any_changed: bool,
    clean: CleanMask,
}

impl PipelineState {
    fn record_step(&mut self, step: PipelineStep, changed: bool) {
        if changed {
            self.any_changed = true;
            self.clean.invalidate(step.invalidates_on_change());
        } else {
            self.clean.mark_clean(step.certifies_on_unchanged());
        }
    }
}

/// Each step must return ownership of the target before another can mutate it.
trait PipelineTarget: Sized {
    fn as_func(&self) -> &Func;

    fn has_cells(&self) -> bool {
        !self.as_func().cells.is_empty()
    }

    fn run_step<T>(
        self,
        cx: &PipelineCx<'_>,
        step: PipelineStep,
        state: &mut PipelineState,
        mutate: impl FnOnce(&mut FuncMut<'_>) -> T,
    ) -> Result<(Self, T, bool), Decline>;
}

struct VerifiedTarget<S>(VerifiedFunc<S>);

impl<S> VerifiedTarget<S> {
    fn into_verified(self) -> VerifiedFunc<S> {
        self.0
    }
}

impl<S: FuncStage> PipelineTarget for VerifiedTarget<S> {
    fn as_func(&self) -> &Func {
        &self.0
    }

    fn run_step<T>(
        self,
        cx: &PipelineCx<'_>,
        step: PipelineStep,
        state: &mut PipelineState,
        mutate: impl FnOnce(&mut FuncMut<'_>) -> T,
    ) -> Result<(Self, T, bool), Decline> {
        let (next, out, dirty) = self
            .0
            .try_pass_tracked_with_interns(cx.interns, mutate)
            .map_err(|err| verify_decline(step.step_name(), err))?;
        state.record_step(step, dirty);
        Ok((Self(next), out, dirty))
    }
}

/// Borrowed `&mut Func` pipeline target for legacy and sizing-probe entry points.
struct RawTarget<'a> {
    func: &'a mut Func,
    /// Carrier policy frozen from the input function before any pass runs; ordinary optimization
    /// passes must preserve this policy without widening it.
    policy: CarrierPolicy,
}

impl<'a> RawTarget<'a> {
    fn new(func: &'a mut Func) -> Self {
        let policy = func
            .values
            .iter()
            .fold(CarrierPolicy::BASELINE, |acc, def| acc.with(def.carrier));
        Self { func, policy }
    }
}

impl PipelineTarget for RawTarget<'_> {
    fn as_func(&self) -> &Func {
        self.func
    }

    fn run_step<T>(
        self,
        cx: &PipelineCx<'_>,
        step: PipelineStep,
        state: &mut PipelineState,
        mutate: impl FnOnce(&mut FuncMut<'_>) -> T,
    ) -> Result<(Self, T, bool), Decline> {
        let (out, dirty) = FuncMut::track(self.func, mutate);
        if dirty && cx.mode.verifies_steps() {
            verified_with_interns(self.func, cx.interns, self.policy, step.step_name())?;
        }
        state.record_step(step, dirty);
        Ok((self, out, dirty))
    }
}

/// Runs a single witnessed [`PipelineTarget::run_step`] inside the unified [`WitnessedPass`]
/// epoch, verifying and flushing all recorded witnesses before releasing `target`.
fn run_witnessed_step<T: PipelineTarget, Out>(
    target: T,
    cx: &PipelineCx<'_>,
    step: PipelineStep,
    state: &mut PipelineState,
    stats: &mut OptStats,
    mutate: impl FnOnce(&mut FuncMut<'_>, &mut WitnessBatch) -> Out,
) -> Result<(T, Out, bool), Decline> {
    let (epoch, (out, dirty)) = WitnessedPass::begin(target).try_step(|target, witnesses| {
        let (target, out, dirty) =
            target.run_step(cx, step, state, |func| mutate(func, witnesses))?;
        Ok::<_, Decline>((target, (out, dirty)))
    })?;
    let target = epoch
        .finish_and_check(|witnesses, target| checked(witnesses, target.as_func(), cx, stats))?;
    Ok((target, out, dirty))
}

/// Runs a single DCE pass inside a witness epoch and flushes its witnesses before returning.
fn run_dce_step<T: PipelineTarget>(
    target: T,
    cx: &PipelineCx<'_>,
    dce_options: &dce::Options<'_>,
    stats: &mut OptStats,
    state: &mut PipelineState,
) -> Result<(T, bool), Decline> {
    let (next, changed, _) = run_witnessed_step(
        target,
        cx,
        PipelineStep::Dce,
        state,
        stats,
        |func, witnesses| {
            crate::profile::time("opt.dce", || {
                dce::run_tracked_with_interns(
                    func,
                    cx.table,
                    cx.interns,
                    dce_options,
                    &mut witnesses.closed,
                )
            })
        },
    )?;
    Ok((next, changed))
}

/// Runs witnessed BCE hoisting and `VtableEq` loop unswitching, followed by targeted GVN/DCE/LICM
/// when a versioned loop exposes a newly call-free fast clone.
fn run_bce_hoist_step<T: PipelineTarget>(
    mut target: T,
    cx: &PipelineCx<'_>,
    passes: PassConfig,
    dce_options: &dce::Options<'_>,
    stats: &mut OptStats,
    state: &mut PipelineState,
) -> Result<T, Decline> {
    let (next, versioned, _) = run_witnessed_step(
        target,
        cx,
        PipelineStep::BceHoist,
        state,
        stats,
        |func, witnesses| {
            crate::profile::time("opt.bce_hoist", || {
                super::bce_hoist::run_tracked(func, cx.table, &mut witnesses.anchored)
            })
        },
    )?;
    target = next;
    if versioned {
        stats.ast_dce_changed = true;
        if passes.ssa_gvn() && cx.bisect_enabled("gvn") {
            let emit_dw = cx.mode.dynamic_witness();
            let (next, gvn_changed, _) = run_witnessed_step(
                target,
                cx,
                PipelineStep::Gvn,
                state,
                stats,
                |func, witnesses| {
                    crate::profile::time("opt.gvn", || {
                        super::gvn::run_tracked_with_field_effects(
                            func,
                            cx.table,
                            Some(cx.interns),
                            cx.effects,
                            cx.field_effects,
                            &mut witnesses.closed,
                            emit_dw,
                        )
                    })
                },
            )?;
            target = next;
            if gvn_changed {
                if cx.bisect_enabled("dce") {
                    let (next, _) = run_dce_step(target, cx, dce_options, stats, state)?;
                    target = next;
                }
                if cx.bisect_enabled("licm") {
                    let (next, _) = run_licm_and_gvn(target, cx, dce_options, stats, state)?;
                    target = next;
                }
            }
        }
    }
    Ok(target)
}

/// Runs typed loop-invariant code motion followed by dominator-tree GVN and cleanup DCE.
fn run_licm_and_gvn<T: PipelineTarget>(
    mut target: T,
    cx: &PipelineCx<'_>,
    dce_options: &dce::Options<'_>,
    stats: &mut OptStats,
    state: &mut PipelineState,
) -> Result<(T, bool), Decline> {
    let emit_dw = cx.mode.dynamic_witness();
    let licm_changed = if cx.bisect_enabled("licm") {
        let (next, changed, _) = target.run_step(cx, PipelineStep::Licm, state, |func| {
            crate::profile::time("opt.licm", || {
                super::licm::run_tracked_with_field_effects(
                    func,
                    cx.table,
                    Some(cx.interns),
                    cx.effects,
                    cx.field_effects,
                    emit_dw,
                )
            })
        })?;
        target = next;
        changed
    } else {
        false
    };
    let gvn_changed = if cx.bisect_enabled("gvn") {
        let (next, changed, _) = run_witnessed_step(
            target,
            cx,
            PipelineStep::Gvn,
            state,
            stats,
            |func, witnesses| {
                crate::profile::time("opt.gvn", || {
                    super::gvn::run_tracked_with_field_effects(
                        func,
                        cx.table,
                        Some(cx.interns),
                        cx.effects,
                        cx.field_effects,
                        &mut witnesses.closed,
                        emit_dw,
                    )
                })
            },
        )?;
        target = next;
        changed
    } else {
        false
    };
    if licm_changed || gvn_changed {
        stats.ast_dce_changed = true;
    }
    if gvn_changed && cx.bisect_enabled("dce") {
        let (next, _) = run_dce_step(target, cx, dce_options, stats, state)?;
        target = next;
    }
    Ok((target, licm_changed || gvn_changed))
}

/// Runs the lane's optimizer over one function, in place.
///
/// Each pass runs only when `opts.applies` its name, and is verified only when it changed
/// something: an unchanged function was verified by the SSA builder already.
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "default-facts optimizer wrapper used by unit tests"
    )
)]
pub fn optimize(
    func: &mut Func,
    table: &TypeTable,
    interns: &crate::jir::interns::Interns,
    opts: &Opts,
    stats: &mut OptStats,
) -> Result<(), Decline> {
    optimize_with_facts(func, table, interns, opts, None, stats)
}

/// Runs the lane's optimizer over one function with optional whole-program
/// [`ProgramBoundsFacts`] for range analysis and witness verification.
pub fn optimize_with_facts(
    func: &mut Func,
    table: &TypeTable,
    interns: &crate::jir::interns::Interns,
    opts: &Opts,
    facts: Option<&ProgramBoundsFacts>,
    stats: &mut OptStats,
) -> Result<(), Decline> {
    optimize_with_facts_and_effects(func, table, interns, opts, facts, None, stats)
}

/// Runs the lane's optimizer over one function with optional whole-program
/// [`ProgramBoundsFacts`] and interprocedural [`EffectsSummaries`].
pub fn optimize_with_facts_and_effects(
    func: &mut Func,
    table: &TypeTable,
    interns: &crate::jir::interns::Interns,
    opts: &Opts,
    facts: Option<&ProgramBoundsFacts>,
    effects: Option<&EffectsSummaries>,
    stats: &mut OptStats,
) -> Result<(), Decline> {
    let cx = PipelineCx {
        table,
        interns,
        opts,
        facts,
        effects,
        field_effects: None,
        fn_name: None,
        mode: PipelineMode::Full {
            inject_fault: true,
            dynamic_witness: super::dynamic_witness::enabled(),
            max_pea_rounds: PassConfig::from_opts(opts).max_pea_rounds(),
        },
    };
    let (_, _) = run(RawTarget::new(func), &cx, stats)?;
    Ok(())
}

/// Runs the lane's optimizer over a [`VerifiedFunc<S>`] with optional whole-program
/// [`ProgramBoundsFacts`] and interprocedural [`EffectsSummaries`], preserving the verification
/// capability token, stage `S`, and [`CarrierPolicy`] with zero extra runtime `verify()` calls.
#[cfg_attr(
    not(test),
    expect(dead_code, reason = "unnamed optimizer wrapper used by unit tests")
)]
pub fn optimize_verified_with_facts_and_effects<S: FuncStage>(
    func: VerifiedFunc<S>,
    table: &TypeTable,
    interns: &crate::jir::interns::Interns,
    opts: &Opts,
    facts: Option<&ProgramBoundsFacts>,
    effects: Option<&EffectsSummaries>,
    stats: &mut OptStats,
) -> Result<VerifiedFunc<S>, Decline> {
    optimize_verified_with_facts_and_effects_named(
        func, table, interns, opts, facts, effects, None, stats,
    )
}

/// Like [`optimize_verified_with_facts_and_effects`], threading an optional function link name
/// for per-function `MIRES_BISECT` filtering.
#[expect(
    clippy::too_many_arguments,
    reason = "verified pipeline entry point threading immutable whole-program fact tables and bisect name"
)]
pub fn optimize_verified_with_facts_and_effects_named<S: FuncStage>(
    func: VerifiedFunc<S>,
    table: &TypeTable,
    interns: &crate::jir::interns::Interns,
    opts: &Opts,
    facts: Option<&ProgramBoundsFacts>,
    effects: Option<&EffectsSummaries>,
    fn_name: Option<&str>,
    stats: &mut OptStats,
) -> Result<VerifiedFunc<S>, Decline> {
    let cx = PipelineCx {
        table,
        interns,
        opts,
        facts,
        effects,
        field_effects: None,
        fn_name,
        mode: PipelineMode::Full {
            inject_fault: true,
            dynamic_witness: super::dynamic_witness::enabled(),
            max_pea_rounds: PassConfig::from_opts(opts).max_pea_rounds(),
        },
    };
    let (target, _) = run(VerifiedTarget(func), &cx, stats)?;
    Ok(target.into_verified())
}

/// Runs ONLY the [`FieldEffects`]-backed LICM, GVN, and Range passes (plus cleanup DCE) over a
/// [`VerifiedFunc<S>`] before Phase C streaming lowering, without running PEA/SliceIter/SinkPure
/// or injecting `MIRES_WITNESS_FAULT`.
#[expect(
    clippy::too_many_arguments,
    reason = "prepass entry point threading immutable whole-program fact tables, bisect name, and stats"
)]
pub fn optimize_verified_field_effects_prepass<S: FuncStage>(
    func: VerifiedFunc<S>,
    table: &TypeTable,
    interns: &crate::jir::interns::Interns,
    opts: &Opts,
    facts: Option<&ProgramBoundsFacts>,
    effects: Option<&EffectsSummaries>,
    field_effects: &FieldEffects,
    fn_name: Option<&str>,
    stats: &mut OptStats,
) -> Result<VerifiedFunc<S>, Decline> {
    let passes = PassConfig::from_opts(opts);
    if !passes.ssa_gvn() && !passes.ssa_range() {
        return Ok(func);
    }
    let cx = PipelineCx {
        table,
        interns,
        opts,
        facts,
        effects,
        field_effects: Some(field_effects),
        fn_name,
        mode: PipelineMode::Full {
            inject_fault: false,
            dynamic_witness: super::dynamic_witness::enabled(),
            max_pea_rounds: 0,
        },
    };
    let runs_constprop = passes.ssa_constprop() && cx.bisect_enabled("constprop");
    let runs_dce = passes.ast_dce() && cx.bisect_enabled("dce");
    let dce_options = dce::Options::with_policy(
        runs_constprop,
        passes.jir_pass(JirPass::Dce) && cx.bisect_enabled("dce"),
        None,
    );
    let mut state = PipelineState::default();
    let mut target = VerifiedTarget(func);

    if passes.ssa_gvn() && (cx.bisect_enabled("licm") || cx.bisect_enabled("gvn")) {
        let (next, _) = run_licm_and_gvn(target, &cx, &dce_options, stats, &mut state)?;
        target = next;
    }
    if passes.ssa_range() && cx.bisect_enabled("range") {
        let mut bce_shadows = Vec::new();
        let emit_bce_shadows = cx.mode.dynamic_witness();
        let (next, range, _) = run_witnessed_step(
            target,
            &cx,
            PipelineStep::Range,
            &mut state,
            stats,
            |func, witnesses| {
                crate::profile::time("opt.range", || {
                    range::run_tracked_with_all_facts(
                        func,
                        table,
                        interns,
                        cx.facts,
                        cx.effects,
                        cx.field_effects,
                        witnesses,
                        emit_bce_shadows.then_some(&mut bce_shadows),
                    )
                })
            },
        )?;
        target = next;
        if !bce_shadows.is_empty() {
            let (next, _, _) =
                target.run_step(&cx, PipelineStep::DynamicWitness, &mut state, |func| {
                    crate::profile::time("opt.dynamic_witness.bce", || {
                        super::dynamic_witness::materialize_bce_checks(
                            func.raw_mut(),
                            table,
                            Some(interns),
                            &bce_shadows,
                        )
                    })
                })?;
            target = next;
        }
        if range.changed() {
            stats.asserts_removed += range.asserts_removed;
            stats.range_comparisons_folded += range.comparisons_folded;
            if runs_dce {
                let (next, changed) = run_dce_step(target, &cx, &dce_options, stats, &mut state)?;
                target = next;
                if changed {
                    stats.ast_dce_changed = true;
                }
            }
        }
    }
    Ok(target.into_verified())
}

/// Runs the lane's optimizer without injecting `MIRES_WITNESS_FAULT`, for planning and sizing
/// probes that precede Phase C transactional lowering.
pub fn optimize_for_probe(
    func: &mut Func,
    table: &TypeTable,
    interns: &crate::jir::interns::Interns,
    opts: &Opts,
    stats: &mut OptStats,
) -> Result<(), Decline> {
    let cx = PipelineCx {
        table,
        interns,
        opts,
        facts: None,
        effects: None,
        field_effects: None,
        fn_name: None,
        mode: PipelineMode::Full {
            inject_fault: false,
            dynamic_witness: false,
            max_pea_rounds: PassConfig::from_opts(opts).max_pea_rounds(),
        },
    };
    let (_, _) = run(RawTarget::new(func), &cx, stats)?;
    Ok(())
}

/// Lightweight optimizer for throwaway slice-param escape probes (`plan::abi_flat`).
pub fn optimize_for_inline_probe(
    func: &mut Func,
    table: &TypeTable,
    interns: &crate::jir::interns::Interns,
    opts: &Opts,
    stats: &mut OptStats,
) -> Result<(), Decline> {
    let cx = PipelineCx {
        table,
        interns,
        opts,
        facts: None,
        effects: None,
        field_effects: None,
        fn_name: None,
        mode: PipelineMode::LightProbe,
    };
    let target = RawTarget::new(func);
    let policy = target.policy;
    let (_, any_changed) = run(target, &cx, stats)?;
    if any_changed {
        verified_with_interns(func, interns, policy, JirPass::InlineProbe.step_name())?;
    }
    Ok(())
}

/// Read-only candidate filter for `host_args::run`, preventing unnecessary `FuncMut::raw_mut()`
/// dirty marks on functions with no dynamic host `Invoke`/`Construct` marker calls.
fn has_host_args_candidate(func: &Func, interns: &crate::jir::interns::Interns) -> bool {
    use crate::jir::origin::CallerLocation;
    use crate::jir::repr::{OpKind, RCallee};
    use crate::jir::semantic::{CallSemantic, HostPayload};
    use mires_marker_abi::host::HostIntrinsic;

    func.blocks.iter().any(|block| {
        block.all_ops().any(|op| {
            matches!(
                &op.kind,
                OpKind::Call {
                    callee: RCallee::Direct { .. },
                    track_caller: CallerLocation::None | CallerLocation::NotTracked,
                    semantic: CallSemantic::Host(HostPayload::Marker { section, .. }),
                    ..
                } if matches!(
                    interns.str(*section).and_then(HostIntrinsic::from_section),
                    Some(HostIntrinsic::Invoke | HostIntrinsic::Construct)
                )
            )
        })
    })
}

/// Read-only candidate filter for `slice_forward::run_with_dynamic_witness`, preventing
/// unnecessary `FuncMut::raw_mut()` dirty marks on functions with no slice views or indexed reads.
fn has_slice_forward_candidate(
    func: &Func,
    table: &TypeTable,
    interns: &crate::jir::interns::Interns,
) -> bool {
    use crate::jir::repr::{OpKind, Proj, Root};

    let mut has_view = false;
    let mut has_indexed_borrow = false;
    for block in &func.blocks {
        for op in block.all_ops() {
            if !has_view {
                if let Some(res) = op.result {
                    if super::slice_forward::slice_view_parts(
                        table,
                        Some(interns),
                        &op.kind,
                        func.values[res].ty,
                    )
                    .is_some()
                    {
                        has_view = true;
                    }
                }
            }
            if !has_indexed_borrow
                && matches!(
                    &op.kind,
                    OpKind::BorrowView {
                        root: Root::Value(_),
                        path,
                        mutable: false,
                    } if matches!(path.as_slice(), [Proj::Deref, Proj::Index(_)])
                )
            {
                has_indexed_borrow = true;
            }
            if has_view && has_indexed_borrow {
                return true;
            }
        }
    }
    false
}

/// The passes themselves, over whichever target the caller supplied.
/// Returns the updated target and whether any pass modified the function.
fn run<T: PipelineTarget>(
    mut target: T,
    cx: &PipelineCx<'_>,
    stats: &mut OptStats,
) -> Result<(T, bool), Decline> {
    let table = cx.table;
    let interns = cx.interns;
    let passes = PassConfig::from_opts(cx.opts);
    let mut state = PipelineState::default();
    let runs_constprop = passes.ssa_constprop() && cx.bisect_enabled("constprop");
    let runs_dce = passes.ast_dce() && cx.bisect_enabled("dce");
    let dce_options = dce::Options::with_policy(
        runs_constprop,
        passes.jir_pass(JirPass::Dce) && cx.bisect_enabled("dce"),
        None,
    );
    if passes.ssa_host_args() && cx.bisect_enabled("host_args") {
        let (next, host_args, _) =
            target.run_step(cx, PipelineStep::HostArgs, &mut state, |func| {
                if !has_host_args_candidate(func.as_func(), interns) {
                    return super::host_args::HostArgsStats::default();
                }
                super::host_args::run(func.raw_mut(), table, interns)
            })?;
        target = next;
        stats.host_args = host_args;
        if stats.host_args.would_lower > 0 {
            stats.ast_dce_changed = true;
        }
    }

    // PEA keeps admitted native roots opaque and preserves their copies and borrows while
    // virtualizing unrelated baseline products. All active carriers are admitted.
    let runs_pea = passes.ssa_pea() && cx.bisect_enabled("pea");

    // `dce` then the escape analysis, to a short fixpoint: the first `dce` threads the
    // variant-per-path merges the escape analysis then scalarizes, and a scalarized outer object
    // exposes its inner one to the next round (a `Some((a, b))` merge takes two). The trailing
    // `dce` of the last round is the cleanup the escape analysis counts on: its optimistic
    // per-field parameters are deleted wherever nothing varies.
    for _ in 0..cx.mode.max_pea_rounds() {
        let mut round = false;
        if runs_pea && target.has_cells() && !state.clean.contains(CleanMask::PROMOTE) {
            let (next, promoted, _) =
                target.run_step(cx, PipelineStep::PromoteCells, &mut state, |func| {
                    crate::profile::time("opt.promote_cell", || {
                        super::partial_escape::promote_cell_borrows_tracked(func, table)
                    })
                })?;
            target = next;
            if promoted {
                stats.sroa_changed = true;
                round = true;
            }
        }
        if runs_dce && !state.clean.contains(CleanMask::DCE) {
            let (next, changed) = run_dce_step(target, cx, &dce_options, stats, &mut state)?;
            target = next;
            stats.ast_dce_changed |= changed;
            round |= changed;
        }
        if runs_pea && !state.clean.contains(CleanMask::PEA) {
            let (next, (pea, changed), _) =
                target.run_step(cx, PipelineStep::Pea, &mut state, |func| {
                    let pea = crate::profile::time("opt.pea", || {
                        super::partial_escape::run_with_options_tracked(
                            func,
                            table,
                            Some(interns),
                            super::partial_escape::SinkPureMode::Disabled,
                        )
                    });
                    let mut changed = pea.changed();
                    if !func.cells.is_empty()
                        && crate::profile::time("opt.unbox_cells", || {
                            super::partial_escape::unbox_cells_tracked(func, table)
                        })
                    {
                        changed = true;
                    }
                    if super::native_map_fold::fold_native_map_slot_refs_tracked(func, table) {
                        changed = true;
                    }
                    (pea, changed)
                })?;
            target = next;
            stats.pea.objects += pea.objects;
            stats.pea.scalarized += pea.scalarized;
            stats.pea.escaped += pea.escaped;
            stats.pea.params_added += pea.params_added;
            stats.pea.aux_changed |= pea.aux_changed;
            if changed {
                stats.sroa_changed = true;
                round = true;
            }
        }
        if !round {
            break;
        }
    }
    if stats.sroa_changed && runs_dce && !state.clean.contains(CleanMask::DCE) {
        let (next, changed) = run_dce_step(target, cx, &dce_options, stats, &mut state)?;
        target = next;
        stats.ast_dce_changed |= changed;
    }

    if passes.ssa_slice_iter() && cx.bisect_enabled("slice_iter") {
        let (next, _) = run_slice_iter(target, cx, &dce_options, stats, &mut state)?;
        target = next;
    }

    if passes.ast_dce() && cx.bisect_enabled("slice_forward") {
        let (next, _) = run_slice_forward(target, cx, &dce_options, stats, &mut state)?;
        target = next;
    }

    if cx.mode.runs_gvn_and_range()
        && passes.ssa_gvn()
        && passes.group_enabled(PassGroup::LoopOpt)
        && cx.bisect_enabled("loop_scalar_promote")
    {
        target = run_loop_scalar_promote(target, cx, runs_dce, &dce_options, stats, &mut state)?;
    }

    if cx.mode.runs_gvn_and_range()
        && passes.ssa_gvn()
        && (cx.bisect_enabled("licm") || cx.bisect_enabled("gvn"))
    {
        let (next, _) = run_licm_and_gvn(target, cx, &dce_options, stats, &mut state)?;
        target = next;
    }

    if cx.mode.runs_gvn_and_range() && passes.ssa_bce_hoist() && cx.bisect_enabled("bce_hoist") {
        // Verify `LoopVersioned` structural isomorphism immediately before `range` specializes
        // the fast clone by deleting bounds checks.
        target = run_bce_hoist_step(target, cx, passes, &dce_options, stats, &mut state)?;
    }

    if cx.mode.runs_gvn_and_range() && passes.ssa_range() && cx.bisect_enabled("range") {
        let mut bce_shadows = Vec::new();
        let emit_bce_shadows = cx.mode.dynamic_witness();
        // `BoundsRemoved` witnesses name blocks and values of the function as `range` left it;
        // `run_witnessed_step` checks and consumes the epoch before shadow-check block splitting
        // or cleanup DCE can renumber `target`.
        let (next, range, _) = run_witnessed_step(
            target,
            cx,
            PipelineStep::Range,
            &mut state,
            stats,
            |func, witnesses| {
                crate::profile::time("opt.range", || {
                    range::run_tracked_with_all_facts(
                        func,
                        table,
                        interns,
                        cx.facts,
                        cx.effects,
                        cx.field_effects,
                        witnesses,
                        emit_bce_shadows.then_some(&mut bce_shadows),
                    )
                })
            },
        )?;
        target = next;
        if !bce_shadows.is_empty() {
            let (next, _, _) =
                target.run_step(cx, PipelineStep::DynamicWitness, &mut state, |func| {
                    crate::profile::time("opt.dynamic_witness.bce", || {
                        super::dynamic_witness::materialize_bce_checks(
                            func.raw_mut(),
                            table,
                            Some(interns),
                            &bce_shadows,
                        )
                    })
                })?;
            target = next;
        }
        if range.changed() {
            stats.asserts_removed += range.asserts_removed;
            stats.range_comparisons_folded += range.comparisons_folded;
        }
    }

    // The removed asserts leave their comparisons and length reads dead; this cleanup's own
    // witnesses are payload-only and get their own epoch check.
    if stats.range_changed() && runs_dce {
        let (next, changed) = run_dce_step(target, cx, &dce_options, stats, &mut state)?;
        target = next;
        if changed {
            stats.ast_dce_changed = true;
        }
    }
    if cx.mode.runs_gvn_and_range() && passes.ssa_loop_unroll() && cx.bisect_enabled("loop_unroll")
    {
        let (next, unrolled, _) =
            target.run_step(cx, PipelineStep::LoopUnroll, &mut state, |func| {
                crate::profile::time("opt.loop_unroll", || loop_unroll::run_tracked(func, table))
            })?;
        target = next;
        if unrolled {
            stats.ast_dce_changed = true;
            if runs_dce {
                let (next, _) = run_dce_step(target, cx, &dce_options, stats, &mut state)?;
                target = next;
            }
            if passes.ssa_gvn() && (cx.bisect_enabled("licm") || cx.bisect_enabled("gvn")) {
                let (next, _) = run_licm_and_gvn(target, cx, &dce_options, stats, &mut state)?;
                target = next;
            }
        }
    }
    if runs_pea
        && !state
            .clean
            .contains(CleanMask::PEA.union(CleanMask::PROMOTE))
        && target.has_cells()
    {
        target = run_post_cell_cleanup(target, cx, runs_dce, &dce_options, stats, &mut state)?;
    } else if runs_pea && stats.range_changed() && cx.bisect_enabled("slice_forward") {
        target =
            run_post_range_slice_forward(target, cx, runs_dce, &dce_options, stats, &mut state)?;
    }
    if passes.ssa_memo_slots() && cx.bisect_enabled("memo_slots") {
        target = run_memo_slots(target, cx, &dce_options, stats, &mut state)?;
    }
    if cx.mode.dynamic_witness() {
        target = run_enum_repr_dynamic_witness(target, cx, &mut state)?;
    }
    if runs_pea && cx.mode.sinks_pure_ops() && cx.bisect_enabled("sink_pure") {
        let (next, sunk, _) = target.run_step(cx, PipelineStep::SinkPure, &mut state, |func| {
            crate::profile::time("opt.sink_pure", || {
                super::partial_escape::sink_pure_ops_tracked_with_interns(
                    func,
                    table,
                    Some(interns),
                )
            })
        })?;
        target = next;
        if sunk {
            stats.pea.aux_changed = true;
            stats.sroa_changed = true;
        }
    }
    Ok((target, state.any_changed))
}

/// Promotes loop-invariant scalar struct/tuple fields to SSA block parameters before LICM/GVN
/// and sweeps any dead field `BorrowView`s via follow-up DCE when promotion succeeded.
fn run_loop_scalar_promote<T: PipelineTarget>(
    mut target: T,
    cx: &PipelineCx<'_>,
    runs_dce: bool,
    dce_options: &dce::Options<'_>,
    stats: &mut OptStats,
    state: &mut PipelineState,
) -> Result<T, Decline> {
    let (next, promoted, _) =
        target.run_step(cx, PipelineStep::LoopScalarPromote, state, |func| {
            crate::profile::time("opt.loop_scalar_promote", || {
                super::loop_scalar_promote::run_tracked_with_all_facts(
                    func,
                    cx.table,
                    Some(cx.interns),
                    cx.effects,
                    cx.field_effects,
                )
            })
        })?;
    target = next;
    if promoted {
        stats.ast_dce_changed = true;
        if runs_dce {
            let (next, _) = run_dce_step(target, cx, dce_options, stats, state)?;
            target = next;
        }
    }
    Ok(target)
}

/// Runs lightweight post-`range` slice-view forwarding on cell-free functions where branch folding
/// newly exposed `split_at` / `split_first` forwarding opportunities before `sink_pure_ops`.
fn run_post_range_slice_forward<T: PipelineTarget>(
    mut target: T,
    cx: &PipelineCx<'_>,
    runs_dce: bool,
    dce_options: &dce::Options<'_>,
    stats: &mut OptStats,
    state: &mut PipelineState,
) -> Result<T, Decline> {
    let (next, forwarded, _) =
        target.run_step(cx, PipelineStep::PostRangeSliceForward, state, |func| {
            crate::profile::time("opt.pea.post_range_slice", || {
                super::partial_escape::forward_slice_views_post_range_tracked(
                    func,
                    cx.table,
                    Some(cx.interns),
                )
            })
        })?;
    target = next;
    if forwarded {
        stats.pea.aux_changed = true;
        stats.sroa_changed = true;
        if runs_dce {
            let (next, dce_changed) = run_dce_step(target, cx, dce_options, stats, state)?;
            target = next;
            stats.ast_dce_changed |= dce_changed;
        }
    }
    Ok(target)
}

/// Forwards indexed slice borrows and runs follow-up DCE when any borrow was rewritten.
fn run_slice_forward<T: PipelineTarget>(
    mut target: T,
    cx: &PipelineCx<'_>,
    dce_options: &dce::Options<'_>,
    stats: &mut OptStats,
    state: &mut PipelineState,
) -> Result<(T, bool), Decline> {
    let emit_dw = cx.mode.dynamic_witness();
    let (next, forwarded, _) = target.run_step(cx, PipelineStep::SliceForward, state, |func| {
        if !has_slice_forward_candidate(func.as_func(), cx.table, cx.interns) {
            return 0;
        }
        super::slice_forward::run_with_dynamic_witness(
            func.raw_mut(),
            cx.table,
            Some(cx.interns),
            emit_dw,
        )
    })?;
    target = next;
    if forwarded > 0 {
        if cx.bisect_enabled("dce") {
            let (next, dce_changed) = run_dce_step(target, cx, dce_options, stats, state)?;
            target = next;
            stats.ast_dce_changed |= dce_changed;
        }
        Ok((target, true))
    } else {
        Ok((target, false))
    }
}

/// Materializes `plan::enum_repr` dynamic shadow witnesses when `MIRES_DYNAMIC_WITNESS=1`.
fn run_enum_repr_dynamic_witness<T: PipelineTarget>(
    target: T,
    cx: &PipelineCx<'_>,
    state: &mut PipelineState,
) -> Result<T, Decline> {
    let (next, _, _) = target.run_step(cx, PipelineStep::DynamicWitness, state, |func| {
        crate::profile::time("opt.dynamic_witness.enum_repr", || {
            super::dynamic_witness::materialize_enum_repr_checks(
                func.raw_mut(),
                cx.table,
                Some(cx.interns),
            )
        })
    })?;
    Ok(next)
}

/// Compacts dead React memo-cache slots and follows up with cleanup DCE when slots were removed.
fn run_memo_slots<T: PipelineTarget>(
    mut target: T,
    cx: &PipelineCx<'_>,
    dce_options: &dce::Options<'_>,
    stats: &mut OptStats,
    state: &mut PipelineState,
) -> Result<T, Decline> {
    let (next, memo_changed, _) = target.run_step(cx, PipelineStep::MemoSlots, state, |func| {
        crate::profile::time("opt.memo_slots", || {
            super::memo_slots::run_tracked(func, cx.table, cx.interns)
        })
    })?;
    target = next;
    if memo_changed {
        stats.ast_dce_changed = true;
        if cx.bisect_enabled("dce") {
            let (next, _) = run_dce_step(target, cx, dce_options, stats, state)?;
            target = next;
        }
    }
    Ok(target)
}

/// Runs trailing cell-borrow promotion, cleanup DCE (if promoted), and cell unboxing when late
/// passes exposed newly unboxed or promotable cells.
fn run_post_cell_cleanup<T: PipelineTarget>(
    mut target: T,
    cx: &PipelineCx<'_>,
    runs_dce: bool,
    dce_options: &dce::Options<'_>,
    stats: &mut OptStats,
    state: &mut PipelineState,
) -> Result<T, Decline> {
    let table = cx.table;
    if !state.clean.contains(CleanMask::PROMOTE) {
        let (next, promoted, _) =
            target.run_step(cx, PipelineStep::PromoteCells, state, |func| {
                crate::profile::time("opt.promote_cell", || {
                    super::partial_escape::promote_cell_borrows_tracked(func, table)
                })
            })?;
        target = next;
        if promoted {
            stats.sroa_changed = true;
            if runs_dce {
                let (next, changed) = run_dce_step(target, cx, dce_options, stats, state)?;
                target = next;
                if changed {
                    stats.ast_dce_changed = true;
                }
            }
        }
    }
    if !state.clean.contains(CleanMask::PEA) {
        let (next, unboxed, _) = target.run_step(cx, PipelineStep::UnboxCells, state, |func| {
            crate::profile::time("opt.unbox_cells", || {
                super::partial_escape::unbox_cells_tracked(func, table)
            })
        })?;
        target = next;
        if unboxed {
            stats.sroa_changed = true;
        }
    }
    Ok(target)
}

/// Runs `slice_iter` once, validates any cursor witnesses before DCE renumbers blocks,
/// and cleans up the dead adapter graph inside the same verified step so `slice_iter`'s
/// deleted iterator-state ops are compacted before SSA verification runs. Returns the target
/// and whether any loop was lowered.
fn run_slice_iter<T: PipelineTarget>(
    target: T,
    cx: &PipelineCx<'_>,
    dce_options: &dce::Options<'_>,
    stats: &mut OptStats,
    state: &mut PipelineState,
) -> Result<(T, bool), Decline> {
    let (target, outcome, _) = target.run_step(cx, PipelineStep::SliceIter, state, |func| {
        let lowered = super::slice_iter::run_tracked_with_interns(func, cx.table, Some(cx.interns));
        if lowered.is_empty() {
            return Ok::<_, Decline>((0usize, false));
        }
        stats.slice_iterator_loops_would_lower += lowered.len() as u32;
        let mut slice_witnesses = WitnessBatch::new();
        for loop_info in &lowered {
            slice_witnesses.anchored.push(loop_info.to_witness());
        }
        // Validate `SliceCursorLoop` witnesses before cleanup DCE renumbers blocks/values.
        let slice_check = checked(&mut slice_witnesses, func, cx, stats);
        // `slice_iter` removes dead iterator-state ops/params and delegates ValueId compaction to
        // cleanup DCE; run DCE before `run_step` verifies the compacted IR.
        let mut dce_witnesses = WitnessBatch::new();
        let dce_changed = dce::run_tracked_with_interns(
            func,
            cx.table,
            cx.interns,
            dce_options,
            &mut dce_witnesses.closed,
        );
        slice_check?;
        if dce_changed {
            checked(&mut dce_witnesses, func, cx, stats)?;
        }
        Ok((lowered.len(), dce_changed))
    })?;
    let (lowered_count, dce_changed) = outcome?;
    if lowered_count == 0 {
        return Ok((target, false));
    }
    if dce_changed {
        stats.ast_dce_changed = true;
    }
    Ok((target, true))
}

/// Runs the independent witness checks over one batch, when they are enabled, and turns a
/// failure into the `proof.witness` decline.
fn checked(
    witnesses: &mut WitnessBatch,
    func: &Func,
    cx: &PipelineCx<'_>,
    stats: &mut OptStats,
) -> Result<(), Decline> {
    stats.witnesses_recorded += witnesses.len() as u32;
    if !cx.mode.checks_witnesses() || !witness::enabled() || witnesses.is_empty() {
        return Ok(());
    }
    if cx.mode.injects_fault() {
        if let Some(target) = witness::env_witness_fault() {
            witnesses.corrupt(target);
        }
    }
    let check_res = witnesses.check_with_all_facts(
        func,
        cx.table,
        Some(cx.interns),
        cx.facts,
        cx.effects,
        cx.field_effects,
    );
    if let Err(err) = check_res {
        if witness::strict_zero_failures() {
            eprintln!("[witness] failure: {err:?}");
        }
        stats.witnesses_failed += 1;
        return Err(Decline::Proof(ProofDecline::Witness));
    }
    Ok(())
}

fn verify_decline(step_name: &'static str, err: mires_object::jir::VerifyError) -> Decline {
    Decline::Lower(LowerDecline::Other {
        op: OpClass::Region,
        detail: format!("opt/{step_name}: {err}"),
    })
}

/// `Func::verify_carriers_with_interns` as a [`Decline`]: the item falls back rather than the
/// build failing.
///
/// Always checks against the caller's explicit [`CarrierPolicy`] (never widening carriers
/// implicitly).
fn verified_with_interns(
    func: &Func,
    interns: &crate::jir::interns::Interns,
    policy: CarrierPolicy,
    step_name: &'static str,
) -> Result<(), Decline> {
    crate::profile::time("opt.verify", || {
        func.verify_carriers_with_interns(interns, policy)
            .map_err(|err| verify_decline(step_name, err))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clean_mask_auto_invalidates_on_mutating_steps_and_certifies_fixpoint_unchanged() {
        let mut state = PipelineState::default();
        assert!(!state.any_changed);
        assert_eq!(state.clean, CleanMask::EMPTY);

        // Unchanged fixpoint steps certify only their own bit.
        state.record_step(PipelineStep::PromoteCells, false);
        assert!(state.clean.contains(CleanMask::PROMOTE));
        assert!(!state.clean.contains(CleanMask::DCE));
        assert!(!state.clean.contains(CleanMask::PEA));

        state.record_step(PipelineStep::Dce, false);
        state.record_step(PipelineStep::Pea, false);
        assert_eq!(state.clean, CleanMask::ALL);
        assert!(!state.any_changed);

        // Dynamic witness emission does not clear optimization cleanliness bits.
        state.record_step(PipelineStep::DynamicWitness, true);
        assert!(state.any_changed);
        assert_eq!(state.clean, CleanMask::ALL);

        // Mutating passes such as `bce_hoist`, `loop_unroll`, and `memo_slots` automatically
        // invalidate `PROMOTE`, `DCE`, and `PEA`.
        for step in [
            PipelineStep::BceHoist,
            PipelineStep::LoopUnroll,
            PipelineStep::MemoSlots,
            PipelineStep::Range,
            PipelineStep::LoopScalarPromote,
            PipelineStep::Licm,
            PipelineStep::Gvn,
            PipelineStep::SliceIter,
            PipelineStep::SliceForward,
        ] {
            let mut s = PipelineState {
                any_changed: false,
                clean: CleanMask::ALL,
            };
            s.record_step(step, false);
            assert_eq!(s.clean, CleanMask::ALL);
            s.record_step(step, true);
            assert!(s.any_changed);
            assert!(!s.clean.contains(CleanMask::PEA));
            assert!(!s.clean.contains(CleanMask::PROMOTE));
            assert!(!s.clean.contains(CleanMask::DCE));
        }

        // Verify distinct diagnostic labels for `LoopUnroll`, `MemoSlots`, and `DynamicWitness`.
        assert_eq!(
            PipelineStep::LoopScalarPromote.step_name(),
            "loop_scalar_promote"
        );
        assert_eq!(PipelineStep::LoopUnroll.jir_pass(), JirPass::LoopUnroll);
        assert_eq!(PipelineStep::MemoSlots.jir_pass(), JirPass::MemoSlots);
        assert_eq!(
            PipelineStep::DynamicWitness.jir_pass(),
            JirPass::DynamicWitness
        );
    }

    #[test]
    fn opt_stats_range_changed_is_derived_from_counters() {
        let mut stats = OptStats::default();
        assert!(!stats.range_changed());

        stats.asserts_removed = 1;
        assert!(stats.range_changed());

        stats.asserts_removed = 0;
        stats.range_comparisons_folded = 2;
        assert!(stats.range_changed());
    }

    #[test]
    fn pea_stats_changed_tracks_aux_without_forging_scalarized_count() {
        let mut stats = PeaStats::default();
        assert!(!stats.changed());
        assert_eq!(stats.scalarized + stats.escaped, stats.objects);

        stats.aux_changed = true;
        assert!(stats.changed());
        assert_eq!(stats.scalarized, 0);
        assert_eq!(stats.scalarized + stats.escaped, stats.objects);

        stats.objects = 3;
        stats.scalarized = 1;
        stats.escaped = 2;
        stats.aux_changed = false;
        assert!(stats.changed());
        assert_eq!(stats.scalarized + stats.escaped, stats.objects);
    }

    #[test]
    fn inline_probe_skips_gvn_and_range_while_full_pipeline_runs_both() {
        use crate::jir::interns::Interns;
        use crate::jir::repr::{FuncBuilder, OpKind, PreAbi, RAssertMessage, RTerm};
        use crate::jir::semantic::{
            AbiSignature, BinaryOp, ConstTree, DefinitionId, ItemId, Signature, TypeId,
        };
        use crate::jir::types::{IntFacts, JsFacts, LayoutFacts, TypeDescriptor, TypeKind};
        use crate::jir::OriginId;

        const U32: TypeId = TypeId(1);
        const BOOL: TypeId = TypeId(2);
        const O: OriginId = OriginId(0);
        let mut table = TypeTable::new();
        let width = mires_object::jir::types::IntWidth::W32;
        table.insert(TypeDescriptor {
            id: U32,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                shape: crate::jir::types::JsShape::Int(IntFacts {
                    signed: false,
                    width,
                }),
                ..JsFacts::plain(U32)
            },
        });
        table.insert(TypeDescriptor {
            id: BOOL,
            name: None,
            kind: TypeKind::Bool,
            layout: LayoutFacts::sized(1, std::num::NonZeroU64::new(1).unwrap()),
            js: JsFacts::plain(BOOL),
        });
        let interns = Interns {
            types: table.clone(),
            ..Interns::default()
        };
        let opts = crate::opts::Opts::default().with_optimizer(crate::opts::OptimizerConfig::on());

        // Duplicate `x + 1` (eliminated by GVN) plus a redundant `mask < 16` bounds assert after
        // `mask = x & 7` (eliminated by range).
        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 0,
                    local_hash: 2,
                },
                instantiation: 0,
            },
            Signature {
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
                arguments: vec![U32],
                result: U32,
            },
        );
        let e = FuncBuilder::ENTRY;
        let x = b.param(U32, O);
        let one = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: mires_object::jir::types::IntWidth::W32,
            }),
            U32,
            O,
        );
        let a1 = b.op(
            e,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: x,
                r: one,
                ty: U32,
            },
            U32,
            O,
        );
        let a2 = b.op(
            e,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: x,
                r: one,
                ty: U32,
            },
            U32,
            O,
        );
        let seven = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 7,
                width: mires_object::jir::types::IntWidth::W32,
            }),
            U32,
            O,
        );
        let mask = b.op(
            e,
            OpKind::Binary {
                op: BinaryOp::BitAnd,
                l: x,
                r: seven,
                ty: U32,
            },
            U32,
            O,
        );
        let sixteen = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 16,
                width: mires_object::jir::types::IntWidth::W32,
            }),
            U32,
            O,
        );
        let in_bounds = b.op(
            e,
            OpKind::Binary {
                op: BinaryOp::Lt,
                l: mask,
                r: sixteen,
                ty: U32,
            },
            BOOL,
            O,
        );
        b.effect(
            e,
            OpKind::Assert {
                cond: in_bounds,
                expected: true,
                msg: RAssertMessage::BoundsCheck {
                    length: sixteen,
                    index: mask,
                },
                track_caller: crate::jir::origin::CallerLocation::None,
            },
            O,
        );
        let sum = b.op(
            e,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: a1,
                r: a2,
                ty: U32,
            },
            U32,
            O,
        );
        b.terminate(e, RTerm::Return(Some(sum)));
        let func = b.finish();

        let count_adds = |f: &Func| {
            f.blocks[e]
                .all_ops()
                .filter(|op| {
                    matches!(
                        op.kind,
                        OpKind::Binary {
                            op: BinaryOp::Add,
                            ..
                        }
                    )
                })
                .count()
        };
        let count_asserts = |f: &Func| {
            f.blocks[e]
                .all_ops()
                .filter(|op| matches!(op.kind, OpKind::Assert { .. }))
                .count()
        };

        let mut probe_out = func.clone();
        let mut probe_stats = OptStats::default();
        optimize_for_inline_probe(&mut probe_out, &table, &interns, &opts, &mut probe_stats)
            .expect("probe ok");
        assert_eq!(probe_stats.asserts_removed, 0);
        assert_eq!(count_asserts(&probe_out), 1);
        assert_eq!(count_adds(&probe_out), 3);

        let full_in = func.into_verified::<PreAbi>(&table).expect("verifies");
        let mut full_stats = OptStats::default();
        let full_out = optimize_verified_with_facts_and_effects(
            full_in,
            &table,
            &interns,
            &opts,
            None,
            None,
            &mut full_stats,
        )
        .expect("full ok");
        assert_eq!(full_stats.asserts_removed, 1);
        assert_eq!(count_asserts(&full_out), 0);
        assert_eq!(count_adds(&full_out), 2);
    }

    #[test]
    fn full_pipeline_sinks_pure_ops_once_while_probes_skip_sinking() {
        use crate::jir::interns::Interns;
        use crate::jir::repr::{BlockTarget, FuncBuilder, OpKind, PreAbi, RTerm, SwitchCase};
        use crate::jir::semantic::{
            AbiSignature, BinaryOp, ConstTree, DefinitionId, ItemId, Signature, TypeId,
        };
        use crate::jir::types::{IntFacts, JsFacts, LayoutFacts, TypeDescriptor, TypeKind};
        use crate::jir::OriginId;

        const U32: TypeId = TypeId(1);
        const BOOL: TypeId = TypeId(2);
        const O: OriginId = OriginId(0);
        let mut table = TypeTable::new();
        let width = mires_object::jir::types::IntWidth::W32;
        table.insert(TypeDescriptor {
            id: U32,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                shape: crate::jir::types::JsShape::Int(IntFacts {
                    signed: false,
                    width,
                }),
                ..JsFacts::plain(U32)
            },
        });
        table.insert(TypeDescriptor {
            id: BOOL,
            name: None,
            kind: TypeKind::Bool,
            layout: LayoutFacts::sized(1, std::num::NonZeroU64::new(1).unwrap()),
            js: JsFacts::plain(BOOL),
        });
        let interns = Interns {
            types: table.clone(),
            ..Interns::default()
        };
        let opts = crate::opts::Opts::default().with_optimizer(crate::opts::OptimizerConfig::on());

        // Entry computes `cold_add = x + 1` used only in the `cold` arm.
        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 0,
                    local_hash: 3,
                },
                instantiation: 0,
            },
            Signature {
                abi: AbiSignature {
                    parameters: 2,
                    ..AbiSignature::default()
                },
                arguments: vec![BOOL, U32],
                result: U32,
            },
        );
        let entry = FuncBuilder::ENTRY;
        let hot = b.block();
        let cold = b.block();
        let cond = b.param(BOOL, O);
        let x = b.param(U32, O);
        let one = b.op(
            entry,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: mires_object::jir::types::IntWidth::W32,
            }),
            U32,
            O,
        );
        let cold_add = b.op(
            entry,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: x,
                r: one,
                ty: U32,
            },
            U32,
            O,
        );
        b.terminate(
            entry,
            RTerm::Switch {
                scrut: cond,
                scrut_ty: BOOL,
                cases: vec![SwitchCase {
                    value: 0,
                    target: BlockTarget::new(cold, Vec::new()),
                }],
                default: BlockTarget::new(hot, Vec::new()),
            },
        );
        b.terminate(hot, RTerm::Return(Some(x)));
        b.terminate(cold, RTerm::Return(Some(cold_add)));
        let func = b.finish();

        let has_add = |blk: &crate::jir::repr::RBlock| {
            blk.plain_ops.iter().any(|op| {
                matches!(
                    op.kind,
                    OpKind::Binary {
                        op: BinaryOp::Add,
                        ..
                    }
                )
            })
        };

        let mut inline_out = func.clone();
        let mut inline_stats = OptStats::default();
        optimize_for_inline_probe(&mut inline_out, &table, &interns, &opts, &mut inline_stats)
            .expect("inline probe ok");
        assert!(!inline_stats.sroa_changed);
        assert!(has_add(&inline_out.blocks[entry]));
        assert!(!has_add(&inline_out.blocks[cold]));

        let full_in = func.into_verified::<PreAbi>(&table).expect("verifies");
        let mut full_stats = OptStats::default();
        let full_out = optimize_verified_with_facts_and_effects(
            full_in,
            &table,
            &interns,
            &opts,
            None,
            None,
            &mut full_stats,
        )
        .expect("full ok");
        assert!(full_stats.sroa_changed);
        assert!(full_stats.pea.aux_changed);
        assert!(!has_add(&full_out.blocks[entry]));
        assert!(has_add(&full_out.blocks[cold]));
    }

    #[test]
    fn pipeline_skips_redundant_pea_when_dce_changed_before_clean_pea() {
        use crate::jir::interns::Interns;
        use crate::jir::repr::{FuncBuilder, OpKind, PreAbi, RTerm};
        use crate::jir::semantic::{
            AbiSignature, ConstTree, DefinitionId, ItemId, Signature, TypeId,
        };
        use crate::jir::types::{
            FieldDescriptor, IntFacts, JsFacts, LayoutFacts, TypeDescriptor, TypeKind,
        };
        use crate::jir::OriginId;

        const U32: TypeId = TypeId(1);
        const PAIR: TypeId = TypeId(2);
        const O: OriginId = OriginId(0);
        let mut table = TypeTable::new();
        let width = mires_object::jir::types::IntWidth::W32;
        table.insert(TypeDescriptor {
            id: U32,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                shape: crate::jir::types::JsShape::Int(IntFacts {
                    signed: false,
                    width,
                }),
                ..JsFacts::plain(U32)
            },
        });
        table.insert(TypeDescriptor {
            id: PAIR,
            name: None,
            kind: TypeKind::Tuple(vec![U32, U32]),
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                shape: crate::jir::types::JsShape::PositionalFields(
                    mires_object::index_vec::IndexVec::from(vec![
                        FieldDescriptor {
                            ty: U32,
                            offset: 0,
                            key: mires_object::jir::types::FieldKey::Index(0),
                        },
                        FieldDescriptor {
                            ty: U32,
                            offset: 4,
                            key: mires_object::jir::types::FieldKey::Index(1),
                        },
                    ]),
                ),
                ..JsFacts::plain(PAIR)
            },
        });
        let interns = Interns {
            types: table.clone(),
            ..Interns::default()
        };
        let opts = crate::opts::Opts::default().with_optimizer(crate::opts::OptimizerConfig::on());

        // Dead constant triggers round-0 DCE; escaping tuple `(x, x)` passed to `Throw` gives
        // PEA 1 candidate object that escapes (`changed = false`). Round 1 must not re-run PEA
        // on the unchanged IR (which would double-count `stats.pea.objects` / `escaped`).
        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 0,
                    local_hash: 4,
                },
                instantiation: 0,
            },
            Signature {
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
                arguments: vec![U32],
                result: U32,
            },
        );
        let entry = FuncBuilder::ENTRY;
        let x = b.param(U32, O);
        let _dead = b.op(
            entry,
            OpKind::Const(ConstTree::Scalar {
                bits: 99,
                width: mires_object::jir::types::IntWidth::W32,
            }),
            U32,
            O,
        );
        let pair = b.op(
            entry,
            OpKind::Aggregate {
                ty: PAIR,
                variant: 0,
                active_field: None,
                fields: vec![x, x],
            },
            PAIR,
            O,
        );
        b.terminate(entry, RTerm::Throw(Some(pair)));
        let func = b
            .finish()
            .into_verified::<PreAbi>(&table)
            .expect("verifies");

        let mut stats = OptStats::default();
        let _out = optimize_verified_with_facts_and_effects(
            func, &table, &interns, &opts, None, None, &mut stats,
        )
        .expect("optimize ok");
        assert!(stats.ast_dce_changed);
        assert!(!stats.sroa_changed);
        assert_eq!(stats.pea.objects, 1);
        assert_eq!(stats.pea.escaped, 1);
        assert_eq!(stats.pea.scalarized, 0);
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "end-to-end split_at/split_first loop fixture builds full JIR CFG inline"
    )]
    fn pipeline_folds_split_at_split_first_guards_and_sinks_aggregate_raw_ptr_out_of_hot_loop() {
        use crate::jir::interns::Interns;
        use crate::jir::origin::CallerLocation;
        use crate::jir::repr::{
            BlockTarget, FuncBuilder, OpKind, PreAbi, Proj, RCallee, RTerm, Root, SwitchCase,
        };
        use crate::jir::semantic::{
            AbiSignature, BinaryOp, CallSemantic, CastKind, ConstTree, DefinitionId, ItemId,
            Signature, TypeId, UnaryOp,
        };
        use crate::jir::types::{
            IntFacts, IntWidth, JsFacts, LayoutFacts, PointerForm, TypeDescriptor, TypeKind,
        };
        use crate::jir::OriginId;

        const UNIT: TypeId = TypeId(0);
        const BOOL: TypeId = TypeId(1);
        const U8: TypeId = TypeId(2);
        const USIZE: TypeId = TypeId(3);
        const SLICE_U8: TypeId = TypeId(4);
        const RAW_U8: TypeId = TypeId(5);
        const RAW_SLICE_U8: TypeId = TypeId(6);
        const REF_SLICE_U8: TypeId = TypeId(7);
        const REF_U8: TypeId = TypeId(8);
        const O: OriginId = OriginId(0);

        let mut interns = Interns::new();
        let s_agg = interns.intern_str("aggregate_raw_ptr");
        let s_off = interns.intern_str("offset");
        let s_sub = interns.intern_str("unchecked_sub");
        let s_emit = interns.intern_str("emit_escaped");

        let mk_js = |int: Option<IntFacts>, peeled: TypeId, pf: Option<PointerForm>| JsFacts {
            shape: match (int, pf) {
                (Some(i), _) => crate::jir::types::JsShape::Int(i),
                (None, Some(p)) => crate::jir::types::JsShape::Pointer(p),
                (None, None) => crate::jir::types::JsShape::Plain,
            },
            ..JsFacts::plain(peeled)
        };
        let align4 = std::num::NonZeroU64::new(4).unwrap();
        let mut table = TypeTable::new();
        table.insert(TypeDescriptor {
            id: UNIT,
            name: None,
            kind: TypeKind::Tuple(Vec::new()),
            layout: LayoutFacts::zst(),
            js: mk_js(None, UNIT, None),
        });
        table.insert(TypeDescriptor {
            id: BOOL,
            name: None,
            kind: TypeKind::Bool,
            layout: LayoutFacts::sized(1, std::num::NonZeroU64::MIN),
            js: mk_js(None, BOOL, None),
        });
        table.insert(TypeDescriptor {
            id: U8,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W8,
            },
            layout: LayoutFacts::sized(1, std::num::NonZeroU64::MIN),
            js: mk_js(
                Some(IntFacts {
                    signed: false,
                    width: IntWidth::W8,
                }),
                U8,
                None,
            ),
        });
        table.insert(TypeDescriptor {
            id: USIZE,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, align4),
            js: mk_js(
                Some(IntFacts {
                    signed: false,
                    width: IntWidth::W32,
                }),
                USIZE,
                None,
            ),
        });
        table.insert(TypeDescriptor {
            id: SLICE_U8,
            name: None,
            kind: TypeKind::Slice(U8),
            layout: LayoutFacts::default(),
            js: mk_js(None, SLICE_U8, None),
        });
        table.insert(TypeDescriptor {
            id: RAW_U8,
            name: None,
            kind: TypeKind::RawPointer {
                pointee: U8,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, align4),
            js: mk_js(None, RAW_U8, Some(PointerForm::Slot)),
        });
        table.insert(TypeDescriptor {
            id: RAW_SLICE_U8,
            name: None,
            kind: TypeKind::RawPointer {
                pointee: SLICE_U8,
                mutable: false,
            },
            layout: LayoutFacts::sized(8, align4),
            js: mk_js(None, RAW_SLICE_U8, Some(PointerForm::FatSlice)),
        });
        table.insert(TypeDescriptor {
            id: REF_SLICE_U8,
            name: None,
            kind: TypeKind::Reference {
                pointee: SLICE_U8,
                mutable: false,
            },
            layout: LayoutFacts::sized(8, align4),
            js: mk_js(None, REF_SLICE_U8, Some(PointerForm::FatSlice)),
        });
        table.insert(TypeDescriptor {
            id: REF_U8,
            name: None,
            kind: TypeKind::Reference {
                pointee: U8,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, align4),
            js: mk_js(None, REF_U8, Some(PointerForm::Slot)),
        });
        interns.types = table.clone();

        // Loop mirroring `while i < bytes.len() { let (pfx, rest) = bytes.split_at(i);
        // let (&b, tail) = rest.split_first().unwrap(); if b != 34 { i += 1; continue; }
        // emit_escaped(pfx, b); bytes = tail; i = 0; }` using rustc's `aggregate_raw_ptr`.
        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 0,
                    local_hash: 55,
                },
                instantiation: 0,
            },
            Signature {
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
                arguments: vec![REF_SLICE_U8],
                result: USIZE,
            },
        );
        let entry = FuncBuilder::ENTRY;
        let init_bytes = b.param(REF_SLICE_U8, O);
        let zero = b.op(
            entry,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            USIZE,
            O,
        );
        let header = b.block();
        let bytes = b.block_param(header, REF_SLICE_U8, O);
        let idx = b.block_param(header, USIZE, O);
        b.terminate(
            entry,
            RTerm::Goto(BlockTarget {
                block: header,
                args: vec![init_bytes, zero],
            }),
        );

        let len = b.op(
            header,
            OpKind::Unary {
                op: UnaryOp::PtrMetadata,
                v: bytes,
                ty: REF_SLICE_U8,
            },
            USIZE,
            O,
        );
        let lt = b.op(
            header,
            OpKind::Binary {
                op: BinaryOp::Lt,
                l: idx,
                r: len,
                ty: USIZE,
            },
            BOOL,
            O,
        );
        let body = b.block();
        let exit = b.block();
        b.terminate(
            header,
            RTerm::Switch {
                scrut: lt,
                scrut_ty: BOOL,
                cases: vec![SwitchCase::bare(0, exit)],
                default: BlockTarget::bare(body),
            },
        );

        // `split_at` guard: `idx <= len`
        let le = b.op(
            body,
            OpKind::Binary {
                op: BinaryOp::Le,
                l: idx,
                r: len,
                ty: USIZE,
            },
            BOOL,
            O,
        );
        let split_bb = b.block();
        let panic_bb = b.block();
        b.terminate(
            body,
            RTerm::Switch {
                scrut: le,
                scrut_ty: BOOL,
                cases: vec![SwitchCase::bare(0, panic_bb)],
                default: BlockTarget::bare(split_bb),
            },
        );

        let base_ptr = b.op(
            split_bb,
            OpKind::Cast {
                kind: CastKind::PtrToPtr,
                v: bytes,
                from: REF_SLICE_U8,
                to: RAW_U8,
            },
            RAW_U8,
            O,
        );
        let pfx_raw = b.op(
            split_bb,
            OpKind::Intrinsic {
                name: s_agg,
                args: vec![base_ptr, idx],
                types: vec![RAW_SLICE_U8],
                fallback: None,
                track_caller: CallerLocation::None,
            },
            RAW_SLICE_U8,
            O,
        );
        let pfx_ref = b.op(
            split_bb,
            OpKind::BorrowView {
                root: Root::Value(pfx_raw),
                path: vec![Proj::Deref],
                mutable: false,
            },
            REF_SLICE_U8,
            O,
        );
        let off_ptr = b.op(
            split_bb,
            OpKind::Intrinsic {
                name: s_off,
                args: vec![base_ptr, idx],
                types: vec![RAW_U8],
                fallback: None,
                track_caller: CallerLocation::None,
            },
            RAW_U8,
            O,
        );
        let rem = b.op(
            split_bb,
            OpKind::Intrinsic {
                name: s_sub,
                args: vec![len, idx],
                types: vec![USIZE],
                fallback: None,
                track_caller: CallerLocation::None,
            },
            USIZE,
            O,
        );
        let rest_raw = b.op(
            split_bb,
            OpKind::Intrinsic {
                name: s_agg,
                args: vec![off_ptr, rem],
                types: vec![RAW_SLICE_U8],
                fallback: None,
                track_caller: CallerLocation::None,
            },
            RAW_SLICE_U8,
            O,
        );
        let rest_ref = b.op(
            split_bb,
            OpKind::BorrowView {
                root: Root::Value(rest_raw),
                path: vec![Proj::Deref],
                mutable: false,
            },
            REF_SLICE_U8,
            O,
        );

        // `split_first` guard: `rest.len() >= 1`
        let rest_len = b.op(
            split_bb,
            OpKind::Unary {
                op: UnaryOp::PtrMetadata,
                v: rest_ref,
                ty: REF_SLICE_U8,
            },
            USIZE,
            O,
        );
        let one = b.op(
            split_bb,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: mires_object::jir::types::IntWidth::W32,
            }),
            USIZE,
            O,
        );
        let has_first = b.op(
            split_bb,
            OpKind::Binary {
                op: BinaryOp::Ge,
                l: rest_len,
                r: one,
                ty: USIZE,
            },
            BOOL,
            O,
        );
        let first_bb = b.block();
        b.terminate(
            split_bb,
            RTerm::Switch {
                scrut: has_first,
                scrut_ty: BOOL,
                cases: vec![SwitchCase::bare(0, panic_bb)],
                default: BlockTarget::bare(first_bb),
            },
        );

        let byte_ref = b.op(
            first_bb,
            OpKind::BorrowView {
                root: Root::Value(rest_ref),
                path: vec![
                    Proj::Deref,
                    Proj::ConstantIndex {
                        offset: 0,
                        min_length: 1,
                        from_end: false,
                    },
                ],
                mutable: false,
            },
            REF_U8,
            O,
        );
        let byte = b.op(first_bb, OpKind::Deref(byte_ref), U8, O);
        let tail = b.op(
            first_bb,
            OpKind::BorrowView {
                root: Root::Value(rest_ref),
                path: vec![
                    Proj::Deref,
                    Proj::Subslice {
                        from: 1,
                        to: 0,
                        from_end: true,
                    },
                ],
                mutable: false,
            },
            REF_SLICE_U8,
            O,
        );
        let quote = b.op(
            first_bb,
            OpKind::Const(ConstTree::Scalar {
                bits: 34,
                width: IntWidth::W8,
            }),
            U8,
            O,
        );
        let is_quote = b.op(
            first_bb,
            OpKind::Binary {
                op: BinaryOp::Eq,
                l: byte,
                r: quote,
                ty: U8,
            },
            BOOL,
            O,
        );
        let hot_next = b.block();
        let cold_esc = b.block();
        b.terminate(
            first_bb,
            RTerm::Switch {
                scrut: is_quote,
                scrut_ty: BOOL,
                cases: vec![SwitchCase::bare(0, hot_next)],
                default: BlockTarget::bare(cold_esc),
            },
        );

        let next_idx = b.op(
            hot_next,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: idx,
                r: one,
                ty: USIZE,
            },
            USIZE,
            O,
        );
        b.terminate(
            hot_next,
            RTerm::Goto(BlockTarget {
                block: header,
                args: vec![bytes, next_idx],
            }),
        );

        let _ = b.op(
            cold_esc,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 0,
                            local_hash: 56,
                        },
                        instantiation: 0,
                    },
                    link_name: s_emit,
                },
                args: vec![pfx_ref, byte],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            UNIT,
            O,
        );
        let zero2 = b.op(
            cold_esc,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            USIZE,
            O,
        );
        b.terminate(
            cold_esc,
            RTerm::Goto(BlockTarget {
                block: header,
                args: vec![tail, zero2],
            }),
        );

        b.terminate(panic_bb, RTerm::Unreachable);
        b.terminate(exit, RTerm::Return(Some(len)));

        let func = b
            .finish()
            .into_verified::<PreAbi>(&table)
            .expect("fixture verifies");
        let opts = crate::opts::Opts::default().with_optimizer(crate::opts::OptimizerConfig::on());
        let mut stats = OptStats::default();
        let out = optimize_verified_with_facts_and_effects(
            func, &table, &interns, &opts, None, None, &mut stats,
        )
        .expect("pipeline ok");
        let out = out.into_inner();
        out.verify(&table).expect("post-pipeline verifies");

        // Both panic guards (`i <= len` and `rest.len() >= 1`) must be gone (zero `Unreachable`).
        assert!(
            !out.blocks
                .iter()
                .any(|blk| matches!(blk.term, RTerm::Unreachable)),
            "both split_at and split_first panic guards should be folded away"
        );
        // Every `aggregate_raw_ptr` must live ONLY in the cold escape block (alongside `emit_escaped`),
        // never in the hot loop body that executes on non-escaped bytes!
        let mut agg_blocks = Vec::new();
        for (bb, blk) in out.blocks.iter_enumerated() {
            let has_agg = blk.plain_ops.iter().any(|op| {
                matches!(
                    op.kind,
                    OpKind::Intrinsic { name, .. } if name == s_agg
                )
            });
            if has_agg {
                let has_cold_call = blk
                    .plain_ops
                    .iter()
                    .any(|op| matches!(op.kind, OpKind::Call { .. }));
                assert!(
                    has_cold_call,
                    "aggregate_raw_ptr in {bb:?} was not sunk into the cold escape block"
                );
                agg_blocks.push(bb);
            }
        }
        assert_eq!(
            agg_blocks.len(),
            1,
            "both aggregate_raw_ptr ops must be sunk into the single cold escape block"
        );
    }

    #[test]
    fn verified_target_run_step_preserves_carrier_policy_and_tracks_silent_mutations() {
        use crate::jir::interns::Interns;
        use crate::jir::repr::{Carrier, FuncBuilder, PreAbi, RTerm};
        use crate::jir::semantic::{AbiSignature, DefinitionId, ItemId, Signature, TypeId};
        use crate::jir::types::{
            IntFacts, IntWidth, JsFacts, LayoutFacts, TypeDescriptor, TypeKind,
        };
        use crate::jir::OriginId;

        const U32: TypeId = TypeId(1);
        const O: OriginId = OriginId(0);
        let mut table = TypeTable::new();
        table.insert(TypeDescriptor {
            id: U32,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                shape: crate::jir::types::JsShape::Int(IntFacts {
                    signed: false,
                    width: IntWidth::W32,
                }),
                ..JsFacts::plain(U32)
            },
        });
        let interns = Interns {
            types: table.clone(),
            ..Interns::default()
        };
        let opts = Opts::default().with_optimizer(crate::opts::OptimizerConfig::on());
        let cx = PipelineCx {
            table: &table,
            interns: &interns,
            opts: &opts,
            facts: None,
            effects: None,
            field_effects: None,
            fn_name: None,
            mode: PipelineMode::Full {
                inject_fault: false,
                dynamic_witness: false,
                max_pea_rounds: 1,
            },
        };

        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 0,
                    local_hash: 77,
                },
                instantiation: 0,
            },
            Signature {
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
                arguments: vec![U32],
                result: U32,
            },
        );
        let entry = FuncBuilder::ENTRY;
        let x = b.param(U32, O);
        b.terminate(entry, RTerm::Return(Some(x)));
        let verified = b
            .finish()
            .into_verified_with_interns::<PreAbi>(&interns)
            .expect("baseline fixture verifies");
        assert_eq!(verified.carrier_policy(), CarrierPolicy::BASELINE);

        // Read-only step leaves `dirty == false`, certifies DCE clean, and preserves policy.
        let mut state = PipelineState::default();
        let (target, (), dirty) = VerifiedTarget(verified.clone())
            .run_step(&cx, PipelineStep::Dce, &mut state, |fm| {
                let _ = fm.blocks.len();
            })
            .expect("read-only step succeeds");
        assert!(!dirty);
        assert!(!state.any_changed);
        assert!(state.clean.contains(CleanMask::DCE));
        assert_eq!(
            target.into_verified().carrier_policy(),
            CarrierPolicy::BASELINE
        );

        // Full no-op pipeline leaves `any_changed == false` and preserves `CarrierPolicy::BASELINE`.
        let mut stats = OptStats::default();
        let (noop_target, any_changed) =
            run(VerifiedTarget(verified.clone()), &cx, &mut stats).expect("noop pipeline ok");
        assert!(!any_changed);
        assert_eq!(
            noop_target.into_verified().carrier_policy(),
            CarrierPolicy::BASELINE
        );

        // Even if a buggy pass returns `false` after stamping a disallowed non-baseline carrier,
        // `VerifiedTarget::run_step` tracks the mutation via `FuncMut` and rejects carrier
        // widening rather than accepting whatever carriers appear in the mutated body.
        let mut bad_state = PipelineState::default();
        let err = VerifiedTarget(verified)
            .run_step(&cx, PipelineStep::Pea, &mut bad_state, |fm| {
                fm.value_mut(x).carrier = Carrier::NativeMap;
                false
            })
            .err()
            .expect("ordinary pipeline step must not widen CarrierPolicy implicitly");
        assert!(matches!(err, Decline::Lower(LowerDecline::Other { .. })));
    }
}
