//! The pass pipeline: which passes run, in what order, and what a failed one costs.
//!
//! Every pass is followed by [`Func::verify`]. A verify failure is a [`Decline`] — the item falls
//! back to the baseline text and the link still produces a program — and never a panic: a pass
//! that miscompiles one function must not take the build down with it.
//!
//! The order is `dce` and the escape analysis alternating to a short fixpoint, then `range`,
//! then one cleanup `dce`. Running `dce` first matters for the discriminant jump-threading: a
//! merge block split into per-variant edges *before* the escape analysis runs is what lets it
//! scalarize an enum that would otherwise escape through the merge, and a scalarized outer
//! object exposes its inner one to the next round. The `dce` after the escape analysis is the
//! original cleanup: the optimistic per-field parameters are deleted where nothing varies.
//! `range` runs late because its witnesses name blocks and values of the function it saw, and it
//! only removes `Assert` ops — it never renumbers; the trailing `dce` then sweeps the dead
//! comparisons and length reads the removed asserts leave, with witnesses of its own.
//!
//! `RCGJS_JIR_PASSES` (link-time, D5) selects a subset of the passes by name for the metamorphic
//! matrix: a comma-separated list out of
//! `constprop,inline,devirt,pea,host-args,slice-iter,range,dce`; unset runs them all. `dce` maps to
//! the deletions and the discriminant threading, `constprop` to the constant-value parameter merge;
//! the constant folds themselves are `dce`'s always-on floor (see [`dce::Options`]) — without them
//! a lane item would reference panics the producer-baked baseline folded away before its references
//! were taken, and the link would refuse it. Names no pass here consumes yet (`inline`, `devirt`)
//! are accepted and ignored.
//!
//! Every class-named rewrite records a [`Witness`], and the group ends with the independent
//! [`witness::check_all`] in debug builds and under `RCGJS_WITNESS_CHECK=1`. A failed check is a
//! `proof.witness` decline: the item falls back, the link goes on. `RCGJS_WITNESS_FAULT=1`
//! corrupts every recorded witness before the check. `RCGJS_WITNESS_FAULT=slice-iterator`
//! corrupts only the exact slice-cursor witness.

use std::sync::OnceLock;

use crate::analysis::arena::ProgramBoundsFacts;
use crate::analysis::effects::Summaries as EffectsSummaries;
use crate::jir::decline::{Decline, LowerDecline, OpClass, ProofDecline};
use crate::jir::repr::{Func, PassResult, VerifiedFunc};
use crate::jir::TypeTable;
use crate::opts::{OptimizerPass, Opts};

use super::witness::{self, Witness};
use super::{dce, partial_escape::PeaStats, range};

/// What the passes did to one function. The driver sums these for the sidecar's `passes` block.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct OptStats {
    pub host_args: super::host_args::HostArgsStats,
    /// Whether `sroa` (the partial escape analysis) changed the function.
    pub sroa_changed: bool,
    /// Whether `ast-dce` changed the function.
    pub ast_dce_changed: bool,
    /// Whether the range pass removed anything.
    pub range_changed: bool,
    /// Bounds-check asserts the range pass removed.
    pub asserts_removed: u32,
    /// Aligned slice-prefix comparisons the range pass folded.
    pub range_comparisons_folded: u32,
    /// Exact standard-library slice-adapter loops that would lower to checked cursors.
    pub slice_iterator_loops_would_lower: u32,
    /// Witnesses the passes recorded.
    pub witnesses_recorded: u32,
    /// Witnesses that failed their independent check (the item declines when any does).
    pub witnesses_failed: u32,
    /// What the escape analysis saw.
    pub pea: PeaStats,
}

/// The pass subset `RCGJS_JIR_PASSES` selects; every field true when the env is unset.
struct PassSet {
    constprop: bool,
    pea: bool,
    dce: bool,
    slice_iter: bool,
    range: bool,
    inline: bool,
    devirt: bool,
    host_args: bool,
}

impl PassSet {
    const ALL: Self = Self {
        constprop: true,
        pea: true,
        dce: true,
        slice_iter: true,
        range: true,
        inline: true,
        devirt: true,
        host_args: true,
    };
}

/// Reads `RCGJS_JIR_PASSES` once per process: the env cannot change mid-link, and reading it per
/// function would let it.
fn pass_set() -> &'static PassSet {
    static SET: OnceLock<PassSet> = OnceLock::new();
    SET.get_or_init(|| match std::env::var("RCGJS_JIR_PASSES") {
        Err(_) => PassSet::ALL,
        Ok(names) => {
            let has = |name: &str| names.split(',').any(|part| part.trim() == name);
            PassSet {
                constprop: has("constprop"),
                pea: has("pea"),
                dce: has("dce"),
                slice_iter: has("slice-iter"),
                range: has("range"),
                inline: has("inline"),
                devirt: has("devirt"),
                host_args: has("host-args"),
            }
        }
    })
}

/// O-group interprocedural pass toggle read from `RCGJS_JIR_PASSES`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum OPass {
    Inline,
    Devirt,
    Dce,
    Constprop,
    Range,
}

impl OPass {
    /// Whether this pass is selected by `RCGJS_JIR_PASSES`.
    pub fn enabled(self) -> bool {
        let passes = pass_set();
        match self {
            Self::Inline => passes.inline,
            Self::Devirt => passes.devirt,
            Self::Dce => passes.dce,
            Self::Constprop => passes.constprop,
            Self::Range => passes.range,
        }
    }
}

/// Shared immutable inputs for one per-function optimizer pipeline invocation.
struct PipelineCx<'a> {
    table: &'a TypeTable,
    interns: &'a crate::jir::interns::Interns,
    opts: &'a Opts,
    facts: Option<&'a ProgramBoundsFacts>,
    effects: Option<&'a EffectsSummaries>,
    inject_fault: bool,
    verify_steps: bool,
    max_pea_rounds: usize,
}

/// Target function threaded through [`run`]: either a step-verified [`VerifiedFunc<S>`] (zero
/// extra verify passes) or a borrowed `&mut Func` for legacy/probe callers.
enum PipelineTarget<'a, S> {
    StepVerified(Option<VerifiedFunc<S>>),
    Raw {
        func: &'a mut Func,
        verify_steps: bool,
    },
}

impl<S> PipelineTarget<'_, S> {
    fn as_func(&self) -> &Func {
        match self {
            Self::StepVerified(slot) => slot
                .as_ref()
                .expect("verified function present during pipeline"),
            Self::Raw { func, .. } => func,
        }
    }

    fn has_cells(&self) -> bool {
        !self.as_func().cells.is_empty()
    }

    fn run_step<T>(
        &mut self,
        cx: &PipelineCx<'_>,
        pass: &str,
        any_changed: &mut bool,
        mutate: impl FnOnce(&mut Func) -> PassResult<T, Decline>,
    ) -> Result<T, Decline> {
        match self {
            Self::StepVerified(slot) => {
                let func = slot.take().expect("verified function present before step");
                let mut changed = false;
                let (next, out) = func.try_pass_with_interns(
                    cx.interns,
                    observed_carriers,
                    |raw| {
                        let res = mutate(raw);
                        if matches!(res, PassResult::Changed(_)) {
                            changed = true;
                        }
                        res
                    },
                    |err| verify_decline(pass, err),
                )?;
                *any_changed |= changed;
                *slot = Some(next);
                Ok(out)
            }
            Self::Raw { func, verify_steps } => match mutate(func) {
                PassResult::Unchanged(out) => Ok(out),
                PassResult::Changed(out) => {
                    *any_changed = true;
                    if *verify_steps {
                        verified_with_interns(func, cx.interns, pass)?;
                    }
                    Ok(out)
                }
                PassResult::Abort(err) => Err(err),
            },
        }
    }

    fn into_verified(self) -> VerifiedFunc<S> {
        match self {
            Self::StepVerified(slot) => slot.expect("verified function present at end of pipeline"),
            Self::Raw { .. } => unreachable!("into_verified called on raw pipeline target"),
        }
    }
}

/// Runs the lane's optimizer over one function, in place.
///
/// Each pass runs only when `opts.applies` its name, and is verified only when it changed
/// something: an unchanged function was verified by the SSA builder already.
#[cfg_attr(
    not(test),
    allow(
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
        inject_fault: true,
        verify_steps: true,
        max_pea_rounds: 3,
    };
    let mut target = PipelineTarget::<crate::jir::repr::AnyStage>::Raw {
        func,
        verify_steps: true,
    };
    run(&mut target, &cx, stats)?;
    Ok(())
}

/// Runs the lane's optimizer over a [`VerifiedFunc<S>`] with optional whole-program
/// [`ProgramBoundsFacts`] and interprocedural [`EffectsSummaries`], preserving the verification
/// capability token with zero extra runtime `verify()` calls.
pub fn optimize_verified_with_facts_and_effects<S>(
    func: VerifiedFunc<S>,
    table: &TypeTable,
    interns: &crate::jir::interns::Interns,
    opts: &Opts,
    facts: Option<&ProgramBoundsFacts>,
    effects: Option<&EffectsSummaries>,
    stats: &mut OptStats,
) -> Result<VerifiedFunc<S>, Decline> {
    let cx = PipelineCx {
        table,
        interns,
        opts,
        facts,
        effects,
        inject_fault: true,
        verify_steps: true,
        max_pea_rounds: 3,
    };
    let mut target = PipelineTarget::StepVerified(Some(func));
    run(&mut target, &cx, stats)?;
    Ok(target.into_verified())
}

/// Runs the lane's optimizer without injecting `RCGJS_WITNESS_FAULT`, for planning and sizing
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
        inject_fault: false,
        verify_steps: true,
        max_pea_rounds: 3,
    };
    let mut target = PipelineTarget::<crate::jir::repr::AnyStage>::Raw {
        func,
        verify_steps: true,
    };
    run(&mut target, &cx, stats)?;
    Ok(())
}

/// Verified counterpart of [`optimize_for_probe`] for [`VerifiedFunc<S>`].
pub fn optimize_verified_for_probe<S>(
    func: VerifiedFunc<S>,
    table: &TypeTable,
    interns: &crate::jir::interns::Interns,
    opts: &Opts,
    stats: &mut OptStats,
) -> Result<VerifiedFunc<S>, Decline> {
    let cx = PipelineCx {
        table,
        interns,
        opts,
        facts: None,
        effects: None,
        inject_fault: false,
        verify_steps: true,
        max_pea_rounds: 3,
    };
    let mut target = PipelineTarget::StepVerified(Some(func));
    run(&mut target, &cx, stats)?;
    Ok(target.into_verified())
}

/// Lightweight optimizer for throwaway inliner byte-sizing probes (`measure_inline_item`).
///
/// The candidate has already been verified and cleaned by `inline::clean_candidate` and the probe
/// clone is immediately discarded after measuring its compact byte length (committed functions
/// always undergo full verification and witness replay in Phase C). Capping the PEA/DCE fixpoint
/// to one round and omitting redundant intermediate verifier/witness passes on the throwaway clone
/// cuts `cost.opt_probe` time substantially without affecting final codegen soundness.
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
        inject_fault: false,
        verify_steps: false,
        max_pea_rounds: 1,
    };
    let mut target = PipelineTarget::<crate::jir::repr::AnyStage>::Raw {
        func,
        verify_steps: false,
    };
    let any_changed = run(&mut target, &cx, stats)?;
    // Verify the final post-probe IR once (instead of after every sub-pass) so invalid inlined
    // candidates still decline cleanly with `CostUnavailable` before commit.
    if any_changed {
        verified(func, table, "inline-probe")?;
    }
    Ok(())
}

/// Verified counterpart of [`optimize_for_inline_probe`] for [`VerifiedFunc<S>`]: skips
/// intermediate step verification and verifies the final IR once iff any pass modified it.
pub fn optimize_verified_for_inline_probe<S>(
    func: VerifiedFunc<S>,
    table: &TypeTable,
    interns: &crate::jir::interns::Interns,
    opts: &Opts,
    stats: &mut OptStats,
) -> Result<VerifiedFunc<S>, Decline> {
    let cx = PipelineCx {
        table,
        interns,
        opts,
        facts: None,
        effects: None,
        inject_fault: false,
        verify_steps: false,
        max_pea_rounds: 1,
    };
    let (func, ()) = func.try_pass(
        table,
        observed_carriers,
        |raw| {
            let mut target = PipelineTarget::<S>::Raw {
                func: raw,
                verify_steps: false,
            };
            match run(&mut target, &cx, stats) {
                Ok(true) => PassResult::Changed(()),
                Ok(false) => PassResult::Unchanged(()),
                Err(decline) => PassResult::Abort(decline),
            }
        },
        |err| verify_decline("inline-probe", err),
    )?;
    Ok(func)
}

/// The passes themselves, over whichever function the caller is willing to have rewritten.
/// Returns `true` if any pass modified the function.
fn run<S>(
    target: &mut PipelineTarget<'_, S>,
    cx: &PipelineCx<'_>,
    stats: &mut OptStats,
) -> Result<bool, Decline> {
    let table = cx.table;
    let interns = cx.interns;
    let opts = cx.opts;
    let passes = pass_set();
    let mut witnesses: Vec<Witness> = Vec::new();
    let mut any_changed = false;
    let dce_options = dce::Options {
        no_constant_params: !passes.constprop,
        no_deletions: !passes.dce,
        pure_call: None,
    };
    let runs_dce = opts.applies(OptimizerPass::AstDce);
    if runs_dce && passes.dce && passes.host_args {
        let host_args = target.run_step(cx, "host-arguments", &mut any_changed, |func| {
            let res = super::host_args::run(func, table, interns);
            if res.would_lower > 0 {
                PassResult::Changed(res)
            } else {
                PassResult::Unchanged(res)
            }
        })?;
        stats.host_args = host_args;
        if stats.host_args.would_lower > 0 {
            stats.ast_dce_changed = true;
        }
    }

    // PEA keeps admitted native roots opaque and preserves their copies and borrows while
    // virtualizing unrelated baseline products. All active carriers are admitted.
    let runs_pea = opts.applies(OptimizerPass::Sroa) && passes.pea;

    // `dce` then the escape analysis, to a short fixpoint: the first `dce` threads the
    // variant-per-path merges the escape analysis then scalarizes, and a scalarized outer object
    // exposes its inner one to the next round (a `Some((a, b))` merge takes two). The trailing
    // `dce` of the last round is the cleanup the escape analysis counts on: its optimistic
    // per-field parameters are deleted wherever nothing varies.
    let mut dce_clean = false;
    let mut pea_clean = false;
    for _ in 0..cx.max_pea_rounds {
        let mut round = false;
        if runs_pea && target.has_cells() {
            let promoted = target.run_step(cx, "sroa", &mut any_changed, |func| {
                let changed = crate::profile::time("opt.promote_cell", || {
                    super::partial_escape::promote_cell_borrows(func, table)
                });
                if changed {
                    PassResult::Changed(true)
                } else {
                    PassResult::Unchanged(false)
                }
            })?;
            if promoted {
                stats.sroa_changed = true;
                round = true;
                dce_clean = false;
            }
        }
        if runs_dce {
            let changed = target.run_step(cx, "ast-dce", &mut any_changed, |func| {
                let changed = crate::profile::time("opt.dce", || {
                    dce::run_with(func, table, &dce_options, &mut witnesses)
                });
                if changed {
                    PassResult::Changed(true)
                } else {
                    PassResult::Unchanged(false)
                }
            })?;
            stats.ast_dce_changed |= changed;
            round |= changed;
            dce_clean = !changed;
        }
        if runs_pea {
            let (pea, changed) = target.run_step(cx, "sroa", &mut any_changed, |func| {
                let pea =
                    crate::profile::time("opt.pea", || super::partial_escape::run(func, table));
                let changed = pea.scalarized > 0
                    || (!func.cells.is_empty()
                        && crate::profile::time("opt.unbox_cells", || {
                            super::partial_escape::unbox_cells(func, table)
                        }));
                if changed {
                    PassResult::Changed((pea, true))
                } else {
                    PassResult::Unchanged((pea, false))
                }
            })?;
            stats.pea.objects += pea.objects;
            stats.pea.scalarized += pea.scalarized;
            stats.pea.escaped += pea.escaped;
            stats.pea.params_added += pea.params_added;
            if changed {
                stats.sroa_changed = true;
                round = true;
                dce_clean = false;
            }
        }
        if !round {
            pea_clean = true;
            break;
        }
    }
    if stats.sroa_changed && runs_dce && !dce_clean {
        let changed = target.run_step(cx, "ast-dce", &mut any_changed, |func| {
            if dce::run_with(func, table, &dce_options, &mut witnesses) {
                PassResult::Changed(true)
            } else {
                PassResult::Unchanged(false)
            }
        })?;
        stats.ast_dce_changed |= changed;
        if changed {
            pea_clean = false;
        }
    }

    if runs_dce
        && passes.slice_iter
        && run_slice_iter(
            target,
            cx,
            &dce_options,
            &mut witnesses,
            stats,
            &mut any_changed,
        )?
    {
        pea_clean = false;
    }

    if runs_dce {
        let forwarded = target.run_step(cx, "slice-forward", &mut any_changed, |func| {
            let forwarded = super::slice_forward::run(func, table);
            if forwarded > 0 {
                PassResult::Changed(forwarded)
            } else {
                PassResult::Unchanged(0)
            }
        })?;
        if forwarded > 0 {
            pea_clean = false;
            let dce_changed = target.run_step(cx, "ast-dce", &mut any_changed, |func| {
                if dce::run_with(func, table, &dce_options, &mut witnesses) {
                    PassResult::Changed(true)
                } else {
                    PassResult::Unchanged(false)
                }
            })?;
            stats.ast_dce_changed |= dce_changed;
        }
    }

    if runs_dce && passes.dce {
        let gvn_changed = target.run_step(cx, "gvn", &mut any_changed, |func| {
            let changed = crate::profile::time("opt.gvn", || {
                super::gvn::run_with_interns_and_effects(
                    func,
                    table,
                    Some(interns),
                    cx.effects,
                    &mut witnesses,
                )
            });
            if changed {
                PassResult::Changed(true)
            } else {
                PassResult::Unchanged(false)
            }
        })?;
        if gvn_changed {
            pea_clean = false;
            stats.ast_dce_changed = true;
            let _ = target.run_step(cx, "ast-dce", &mut any_changed, |func| {
                if dce::run_with(func, table, &dce_options, &mut witnesses) {
                    PassResult::Changed(true)
                } else {
                    PassResult::Unchanged(false)
                }
            })?;
        }
    }

    if runs_dce && passes.range {
        let range = target.run_step(cx, "range", &mut any_changed, |func| {
            let range = crate::profile::time("opt.range", || {
                range::run_with_interns_facts_and_effects(
                    func,
                    table,
                    interns,
                    cx.facts,
                    cx.effects,
                    &mut witnesses,
                )
            });
            if range.changed() {
                PassResult::Changed(range)
            } else {
                PassResult::Unchanged(range)
            }
        })?;
        if range.changed() {
            pea_clean = false;
            stats.range_changed = true;
            stats.asserts_removed += range.asserts_removed;
            stats.range_comparisons_folded += range.comparisons_folded;
        }
    }

    // The `BoundsRemoved` witnesses name blocks and values of the function as `range` left it,
    // so they are checked before the cleanup below renumbers anything.
    checked(&mut witnesses, target.as_func(), cx, stats)?;

    // The removed asserts leave their comparisons and length reads dead; this cleanup's own
    // witnesses are payload-only and get their own check.
    if stats.range_changed && runs_dce {
        let mut cleanup: Vec<Witness> = Vec::new();
        let changed = target.run_step(cx, "ast-dce", &mut any_changed, |func| {
            if dce::run_with(func, table, &dce_options, &mut cleanup) {
                PassResult::Changed(true)
            } else {
                PassResult::Unchanged(false)
            }
        })?;
        if changed {
            pea_clean = false;
            stats.ast_dce_changed = true;
        }
        checked(&mut cleanup, target.as_func(), cx, stats)?;
    }
    if runs_pea && !pea_clean && target.has_cells() {
        let promoted = target.run_step(cx, "sroa", &mut any_changed, |func| {
            if super::partial_escape::promote_cell_borrows(func, table) {
                PassResult::Changed(true)
            } else {
                PassResult::Unchanged(false)
            }
        })?;
        if promoted {
            stats.sroa_changed = true;
            if runs_dce {
                let mut cleanup: Vec<Witness> = Vec::new();
                let changed = target.run_step(cx, "ast-dce", &mut any_changed, |func| {
                    if dce::run_with(func, table, &dce_options, &mut cleanup) {
                        PassResult::Changed(true)
                    } else {
                        PassResult::Unchanged(false)
                    }
                })?;
                if changed {
                    stats.ast_dce_changed = true;
                }
                checked(&mut cleanup, target.as_func(), cx, stats)?;
            }
        }
        let unboxed = target.run_step(cx, "sroa", &mut any_changed, |func| {
            if super::partial_escape::unbox_cells(func, table) {
                PassResult::Changed(true)
            } else {
                PassResult::Unchanged(false)
            }
        })?;
        if unboxed {
            stats.sroa_changed = true;
        }
    }
    Ok(any_changed)
}

/// Runs `slice_iter` once, validates any cursor witnesses before DCE renumbers blocks,
/// and cleans up the dead adapter graph. Returns whether any loop was lowered.
fn run_slice_iter<S>(
    target: &mut PipelineTarget<'_, S>,
    cx: &PipelineCx<'_>,
    dce_options: &dce::Options,
    witnesses: &mut Vec<Witness>,
    stats: &mut OptStats,
    any_changed: &mut bool,
) -> Result<bool, Decline> {
    target.run_step(cx, "slice-iterator-cursor", any_changed, |func| {
        let lowered = super::slice_iter::run(func, cx.table);
        if lowered.is_empty() {
            return PassResult::Unchanged(false);
        }
        stats.slice_iterator_loops_would_lower += lowered.len() as u32;
        let mut slice_witnesses: Vec<Witness> = lowered.iter().map(|l| l.to_witness()).collect();
        if let Err(decline) = checked(&mut slice_witnesses, func, cx, stats) {
            return PassResult::Abort(decline);
        }
        if dce::run_with(func, cx.table, dce_options, witnesses) {
            stats.ast_dce_changed = true;
        }
        PassResult::Changed(true)
    })
}

/// Runs the independent witness checks over one batch, when they are enabled, and turns a
/// failure into the `proof.witness` decline.
fn checked(
    witnesses: &mut [Witness],
    func: &Func,
    cx: &PipelineCx<'_>,
    stats: &mut OptStats,
) -> Result<(), Decline> {
    stats.witnesses_recorded += witnesses.len() as u32;
    if !cx.verify_steps || !witness::enabled() || witnesses.is_empty() {
        return Ok(());
    }
    if cx.inject_fault {
        if let Some(target) = witness::env_witness_fault() {
            corrupt_witnesses(witnesses, target);
        }
    }
    let check_res = witness::check_all_with_effects(
        witnesses,
        func,
        cx.table,
        Some(cx.interns),
        cx.facts,
        cx.effects,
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

/// Falsifies all witnesses, or only the named witness class, for a transactional fallback test.
pub(crate) fn corrupt_witnesses(witnesses: &mut [Witness], target: &str) {
    let tokens: Vec<&str> = target
        .split(|c: char| c == ',' || c.is_whitespace())
        .filter(|tok| !tok.is_empty())
        .collect();
    let corrupt_all = tokens.iter().any(|tok| matches!(*tok, "all" | "1"));
    let corrupt_slice_iter = corrupt_all || tokens.contains(&"slice-iterator");
    if !corrupt_all && tokens.iter().all(|tok| matches!(*tok, "prune-invoke")) {
        return;
    }
    for witness in witnesses.iter_mut() {
        match witness {
            Witness::SliceCursorLoop { header, .. } => {
                if corrupt_slice_iter {
                    *header = crate::jir::repr::RBlockId(u32::MAX);
                }
            }
            Witness::ConstFold { result, .. }
                if !tokens.contains(&"slice-iterator") || corrupt_all =>
            {
                *result = !*result;
            }
            Witness::ConstArithFold { result, .. }
                if !tokens.contains(&"slice-iterator") || corrupt_all =>
            {
                result.bits ^= 1;
            }
            Witness::BranchFold { taken, .. }
                if !tokens.contains(&"slice-iterator") || corrupt_all =>
            {
                *taken = crate::jir::repr::RBlockId(u32::MAX);
            }
            Witness::BoundsRemoved { fact, .. }
                if !tokens.contains(&"slice-iterator") || corrupt_all =>
            {
                *fact = super::witness::BoundsFact::Numeric {
                    index_hi: 1,
                    length_lo: 0,
                }
            }
            Witness::AlignedPrefix { result, .. }
                if !tokens.contains(&"slice-iterator") || corrupt_all =>
            {
                *result = !*result;
            }
            _ => {}
        }
    }
}

fn verify_decline(pass: &str, err: rcgjs_object::jir::VerifyError) -> Decline {
    Decline::Lower(LowerDecline::Other {
        op: OpClass::Region,
        detail: format!("opt/{pass}: {err}"),
    })
}

/// `Func::verify` as a [`Decline`]: the item falls back rather than the build failing.
///
/// Verified under the carriers the function's values already have: a committed representation
/// plan (Phase 4) leaves non-baseline carriers behind, which its own commit verified under the
/// exact committed policy — a pass must not decline the item for carrying them. A pass cannot
/// invent a carrier (it only moves and copies `ValueDef`s), so deriving the policy from the
/// values keeps the canary while accepting the plan's work.
fn verified_with_interns(
    func: &Func,
    interns: &crate::jir::interns::Interns,
    pass: &str,
) -> Result<(), Decline> {
    crate::profile::time("opt.verify", || {
        func.verify_carriers_with_interns(interns, observed_carriers(func))
            .map_err(|err| verify_decline(pass, err))
    })
}

fn verified(func: &Func, table: &TypeTable, pass: &str) -> Result<(), Decline> {
    crate::profile::time("opt.verify", || {
        func.verify_carriers(table, observed_carriers(func))
            .map_err(|err| verify_decline(pass, err))
    })
}

/// The carriers a function's values actually use: the policy an already-committed function is
/// re-verified under after a pass or a plan rewrite.
pub fn observed_carriers(func: &Func) -> crate::jir::repr::CarrierPolicy {
    func.values
        .iter()
        .fold(crate::jir::repr::CarrierPolicy::BASELINE, |policy, def| {
            policy.with(def.carrier)
        })
}
