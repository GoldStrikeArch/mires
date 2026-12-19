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
//! `MIRES_JIR_PASSES` selects a subset of the passes by name for the metamorphic
//! matrix: a comma-separated list out of
//! `constprop,inline,devirt,pea,host-args,slice-iter,range,dce`; unset runs them all. `dce` maps to
//! the deletions and the discriminant threading, `constprop` to the constant-value parameter merge;
//! the constant folds themselves are `dce`'s always-on floor (see [`dce::Options`]) — without them
//! a lane item would reference panics the producer-baked baseline folded away before its references
//! were taken, and the link would refuse it. Names no pass here consumes yet (`inline`, `devirt`)
//! are accepted and ignored.
//!
//! Every class-named rewrite records a [`Witness`], and the group ends with the independent
//! [`witness::check_all`] in debug builds and under `MIRES_WITNESS_CHECK=1`. A failed check is a
//! `proof.witness` decline: the item falls back, the link goes on. `MIRES_WITNESS_FAULT=1`
//! corrupts every recorded witness before the check. `MIRES_WITNESS_FAULT=slice-iterator`
//! corrupts only the exact slice-cursor witness.

use crate::analysis::arena::ProgramBoundsFacts;
use crate::analysis::effects::Summaries as EffectsSummaries;
use crate::jir::decline::{Decline, LowerDecline, OpClass, ProofDecline};
use crate::jir::repr::{Func, PassResult, VerifiedFunc};
use crate::jir::TypeTable;
use crate::opts::Opts;

use super::pass_config::{JirPass, PassConfig, PassGroup};
use super::witness::{self, Witness, WitnessFaultTarget, WitnessedPass};
use super::{dce, partial_escape::PeaStats, range};

#[path = "loop_unroll.rs"]
mod loop_unroll;

/// What the passes did to one function. The driver sums these for the sidecar's `passes` block.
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
    /// Witnesses that failed their independent check (the item declines when any does).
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
    /// Full optimization pass: verifies after each mutating step, runs pure-op sinking once at the
    /// end, and validates witnesses.
    Full {
        inject_fault: bool,
        dynamic_witness: bool,
        max_pea_rounds: usize,
    },
    /// Lightweight scratch probe (`plan::abi_flat`): single PEA round, skips GVN, range, and
    /// pure-op sinking, and verifies the final IR once if modified.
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
    mode: PipelineMode,
}

/// Move-consumed target threaded through [`run`], separating verified capability tokens
/// ([`VerifiedTarget`]) from borrowed mutable functions ([`RawTarget`]) with no `Option` slot or
/// `unreachable!()` branches.
trait PipelineTarget: Sized {
    fn as_func(&self) -> &Func;

    fn has_cells(&self) -> bool {
        !self.as_func().cells.is_empty()
    }

    fn run_step<T>(
        self,
        cx: &PipelineCx<'_>,
        pass: JirPass,
        any_changed: &mut bool,
        mutate: impl FnOnce(&mut Func) -> PassResult<T, Decline>,
    ) -> Result<(Self, T), Decline>;
}

/// Step-verified [`VerifiedFunc<S>`] pipeline target (zero extra verify passes).
struct VerifiedTarget<S>(VerifiedFunc<S>);

impl<S> VerifiedTarget<S> {
    fn into_verified(self) -> VerifiedFunc<S> {
        self.0
    }
}

impl<S> PipelineTarget for VerifiedTarget<S> {
    fn as_func(&self) -> &Func {
        &self.0
    }

    fn run_step<T>(
        self,
        cx: &PipelineCx<'_>,
        pass: JirPass,
        any_changed: &mut bool,
        mutate: impl FnOnce(&mut Func) -> PassResult<T, Decline>,
    ) -> Result<(Self, T), Decline> {
        let mut changed = false;
        let (next, out) = self.0.try_pass_with_interns(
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
        Ok((Self(next), out))
    }
}

/// Borrowed `&mut Func` pipeline target for legacy and sizing-probe entry points.
struct RawTarget<'a> {
    func: &'a mut Func,
}

impl PipelineTarget for RawTarget<'_> {
    fn as_func(&self) -> &Func {
        self.func
    }

    fn run_step<T>(
        self,
        cx: &PipelineCx<'_>,
        pass: JirPass,
        any_changed: &mut bool,
        mutate: impl FnOnce(&mut Func) -> PassResult<T, Decline>,
    ) -> Result<(Self, T), Decline> {
        match mutate(self.func) {
            PassResult::Unchanged(out) => Ok((self, out)),
            PassResult::Changed(out) => {
                *any_changed = true;
                if cx.mode.verifies_steps() {
                    verified_with_interns(self.func, cx.interns, pass)?;
                }
                Ok((self, out))
            }
            PassResult::Abort(err) => Err(err),
        }
    }
}

/// Epoch-bound wrapper moving a [`PipelineTarget`] into a witness-recording scope.
///
/// The wrapped target cannot be handed to any subsequent (possibly renumbering) pass until
/// [`Self::finish_and_check`] consumes this epoch by move, checks all recorded witnesses against
/// the current function, and returns the target.
#[must_use = "witnesses must be verified via finish_and_check before running another pass"]
struct WitnessedTarget<T: PipelineTarget> {
    target: T,
    witnesses: Vec<Witness>,
}

impl<T: PipelineTarget> WitnessedTarget<T> {
    fn begin(target: T) -> Self {
        Self {
            target,
            witnesses: Vec::new(),
        }
    }

    fn run_step<Out>(
        mut self,
        cx: &PipelineCx<'_>,
        pass: JirPass,
        any_changed: &mut bool,
        mutate: impl FnOnce(&mut Func, &mut Vec<Witness>) -> PassResult<Out, Decline>,
    ) -> Result<(Self, Out), Decline> {
        let witnesses = &mut self.witnesses;
        let (target, out) = self
            .target
            .run_step(cx, pass, any_changed, |func| mutate(func, witnesses))?;
        Ok((
            Self {
                target,
                witnesses: self.witnesses,
            },
            out,
        ))
    }

    fn finish_and_check(mut self, cx: &PipelineCx<'_>, stats: &mut OptStats) -> Result<T, Decline> {
        checked(&mut self.witnesses, self.target.as_func(), cx, stats)?;
        Ok(self.target)
    }
}

/// Runs a single DCE pass inside a witness epoch and flushes its witnesses before returning.
fn run_dce_step<T: PipelineTarget>(
    target: T,
    cx: &PipelineCx<'_>,
    dce_options: &dce::Options<'_>,
    stats: &mut OptStats,
    any_changed: &mut bool,
) -> Result<(T, bool), Decline> {
    let (epoch, changed) = WitnessedTarget::begin(target).run_step(
        cx,
        JirPass::Dce,
        any_changed,
        |func, witnesses| {
            let changed = crate::profile::time("opt.dce", || {
                dce::run_with_interns(func, cx.table, cx.interns, dce_options, witnesses)
            });
            if changed {
                PassResult::Changed(true)
            } else {
                PassResult::Unchanged(false)
            }
        },
    )?;
    let target = epoch.finish_and_check(cx, stats)?;
    Ok((target, changed))
}

/// Runs typed loop-invariant code motion followed by dominator-tree GVN and cleanup DCE.
fn run_licm_and_gvn<T: PipelineTarget>(
    mut target: T,
    cx: &PipelineCx<'_>,
    dce_options: &dce::Options<'_>,
    stats: &mut OptStats,
    any_changed: &mut bool,
) -> Result<(T, bool), Decline> {
    let emit_dw = cx.mode.dynamic_witness();
    let (next, licm_changed) = target.run_step(cx, JirPass::Licm, any_changed, |func| {
        let changed = crate::profile::time("opt.licm", || {
            super::licm::run_with_dynamic_witness(
                func,
                cx.table,
                Some(cx.interns),
                cx.effects,
                emit_dw,
            )
        });
        if changed {
            PassResult::Changed(true)
        } else {
            PassResult::Unchanged(false)
        }
    })?;
    target = next;
    let (epoch, gvn_changed) = WitnessedTarget::begin(target).run_step(
        cx,
        JirPass::Gvn,
        any_changed,
        |func, witnesses| {
            let changed = crate::profile::time("opt.gvn", || {
                super::gvn::run_with_dynamic_witness(
                    func,
                    cx.table,
                    Some(cx.interns),
                    cx.effects,
                    witnesses,
                    emit_dw,
                )
            });
            if changed {
                PassResult::Changed(true)
            } else {
                PassResult::Unchanged(false)
            }
        },
    )?;
    target = epoch.finish_and_check(cx, stats)?;
    if licm_changed || gvn_changed {
        stats.ast_dce_changed = true;
    }
    if gvn_changed {
        let (next, _) = run_dce_step(target, cx, dce_options, stats, any_changed)?;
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
        mode: PipelineMode::Full {
            inject_fault: true,
            dynamic_witness: super::dynamic_witness::enabled(),
            max_pea_rounds: 3,
        },
    };
    let (_, _) = run(RawTarget { func }, &cx, stats)?;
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
        mode: PipelineMode::Full {
            inject_fault: true,
            dynamic_witness: super::dynamic_witness::enabled(),
            max_pea_rounds: 3,
        },
    };
    let (target, _) = run(VerifiedTarget(func), &cx, stats)?;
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
        mode: PipelineMode::Full {
            inject_fault: false,
            dynamic_witness: false,
            max_pea_rounds: 3,
        },
    };
    let (_, _) = run(RawTarget { func }, &cx, stats)?;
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
        mode: PipelineMode::LightProbe,
    };
    let (_, any_changed) = run(RawTarget { func }, &cx, stats)?;
    if any_changed {
        verified(func, table, JirPass::InlineProbe)?;
    }
    Ok(())
}

/// The passes themselves, over whichever target the caller supplied.
/// Returns the updated target and whether any pass modified the function.
#[expect(
    clippy::too_many_lines,
    reason = "ordered SSA pass pipeline coordinating PEA/DCE fixpoint, slice/GVN/LICM, bce-hoist, and witnessed range passes"
)]
fn run<T: PipelineTarget>(
    mut target: T,
    cx: &PipelineCx<'_>,
    stats: &mut OptStats,
) -> Result<(T, bool), Decline> {
    let table = cx.table;
    let interns = cx.interns;
    let passes = PassConfig::from_opts(cx.opts);
    let mut any_changed = false;
    let dce_options =
        dce::Options::with_policy(passes.ssa_constprop(), passes.jir_pass(JirPass::Dce), None);
    let runs_dce = passes.ast_dce();
    if passes.ssa_host_args() {
        let (next, host_args) =
            target.run_step(cx, JirPass::HostArgs, &mut any_changed, |func| {
                let res = super::host_args::run(func, table, interns);
                if res.would_lower > 0 {
                    PassResult::Changed(res)
                } else {
                    PassResult::Unchanged(res)
                }
            })?;
        target = next;
        stats.host_args = host_args;
        if stats.host_args.would_lower > 0 {
            stats.ast_dce_changed = true;
        }
    }

    // PEA keeps admitted native roots opaque and preserves their copies and borrows while
    // virtualizing unrelated baseline products. All active carriers are admitted.
    let runs_pea = passes.ssa_pea();

    // `dce` then the escape analysis, to a short fixpoint: the first `dce` threads the
    // variant-per-path merges the escape analysis then scalarizes, and a scalarized outer object
    // exposes its inner one to the next round (a `Some((a, b))` merge takes two). The trailing
    // `dce` of the last round is the cleanup the escape analysis counts on: its optimistic
    // per-field parameters are deleted wherever nothing varies.
    let mut promote_clean = false;
    let mut dce_clean = false;
    let mut pea_clean = false;
    for _ in 0..cx.mode.max_pea_rounds() {
        let mut round = false;
        if runs_pea && target.has_cells() && !promote_clean {
            let (next, promoted) = target.run_step(cx, JirPass::Pea, &mut any_changed, |func| {
                let changed = crate::profile::time("opt.promote_cell", || {
                    super::partial_escape::promote_cell_borrows(func, table)
                });
                if changed {
                    PassResult::Changed(true)
                } else {
                    PassResult::Unchanged(false)
                }
            })?;
            target = next;
            if promoted {
                stats.sroa_changed = true;
                round = true;
                promote_clean = false;
                dce_clean = false;
                pea_clean = false;
            } else {
                promote_clean = true;
            }
        }
        if runs_dce && !dce_clean {
            let (next, changed) = run_dce_step(target, cx, &dce_options, stats, &mut any_changed)?;
            target = next;
            stats.ast_dce_changed |= changed;
            if changed {
                round = true;
                promote_clean = false;
                dce_clean = false;
                pea_clean = false;
            } else {
                dce_clean = true;
            }
        }
        if runs_pea && !pea_clean {
            let (next, (pea, changed)) =
                target.run_step(cx, JirPass::Pea, &mut any_changed, |func| {
                    let pea = crate::profile::time("opt.pea", || {
                        super::partial_escape::run_with_options(
                            func,
                            table,
                            Some(interns),
                            super::partial_escape::SinkPureMode::Disabled,
                        )
                    });
                    let mut changed = pea.changed()
                        || (!func.cells.is_empty()
                            && crate::profile::time("opt.unbox_cells", || {
                                super::partial_escape::unbox_cells(func, table)
                            }));
                    if fold_native_map_slot_refs(func, table) {
                        changed = true;
                    }
                    if changed {
                        PassResult::Changed((pea, true))
                    } else {
                        PassResult::Unchanged((pea, false))
                    }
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
                promote_clean = false;
                dce_clean = false;
                pea_clean = false;
            } else {
                pea_clean = true;
            }
        }
        if !round {
            break;
        }
    }
    if stats.sroa_changed && runs_dce && !dce_clean {
        let (next, changed) = run_dce_step(target, cx, &dce_options, stats, &mut any_changed)?;
        target = next;
        stats.ast_dce_changed |= changed;
        if changed {
            pea_clean = false;
            promote_clean = false;
        }
    }

    if passes.ssa_slice_iter() {
        let (next, lowered) = run_slice_iter(target, cx, &dce_options, stats, &mut any_changed)?;
        target = next;
        if lowered {
            pea_clean = false;
            promote_clean = false;
        }
    }

    if runs_dce {
        let (next, forwarded) =
            run_slice_forward(target, cx, &dce_options, stats, &mut any_changed)?;
        target = next;
        if forwarded {
            pea_clean = false;
            promote_clean = false;
        }
    }

    if cx.mode.runs_gvn_and_range() && passes.ssa_gvn() {
        let (next, gvn_or_licm_changed) =
            run_licm_and_gvn(target, cx, &dce_options, stats, &mut any_changed)?;
        target = next;
        if gvn_or_licm_changed {
            pea_clean = false;
            promote_clean = false;
        }
    }

    if cx.mode.runs_gvn_and_range() && passes.ssa_bce_hoist() {
        let (epoch, versioned) = WitnessedTarget::begin(target).run_step(
            cx,
            JirPass::BceHoist,
            &mut any_changed,
            |func, witnesses| {
                let changed = crate::profile::time("opt.bce_hoist", || {
                    super::bce_hoist::run(func, table, witnesses)
                });
                if changed {
                    PassResult::Changed(true)
                } else {
                    PassResult::Unchanged(false)
                }
            },
        )?;
        // Verify `LoopVersioned` structural isomorphism immediately before `range` specializes
        // the fast clone by deleting bounds checks.
        target = epoch.finish_and_check(cx, stats)?;
        if versioned {
            stats.ast_dce_changed = true;
        }
    }

    if cx.mode.runs_gvn_and_range() && passes.ssa_range() {
        let mut bce_shadows = Vec::new();
        let emit_bce_shadows = cx.mode.dynamic_witness();
        let (epoch, range) = WitnessedTarget::begin(target).run_step(
            cx,
            JirPass::Range,
            &mut any_changed,
            |func, witnesses| {
                let range = crate::profile::time("opt.range", || {
                    range::run_with_dynamic_witnesses(
                        func,
                        table,
                        interns,
                        cx.facts,
                        cx.effects,
                        witnesses,
                        emit_bce_shadows.then_some(&mut bce_shadows),
                    )
                });
                if range.changed() {
                    PassResult::Changed(range)
                } else {
                    PassResult::Unchanged(range)
                }
            },
        )?;
        // `BoundsRemoved` witnesses name blocks and values of the function as `range` left it;
        // `finish_and_check` must consume `epoch` by move before shadow-check block splitting or
        // cleanup DCE can renumber `target`.
        target = epoch.finish_and_check(cx, stats)?;
        if !bce_shadows.is_empty() {
            let (next, _) = target.run_step(cx, JirPass::Range, &mut any_changed, |func| {
                let emitted = crate::profile::time("opt.dynamic_witness.bce", || {
                    super::dynamic_witness::materialize_bce_checks(
                        func,
                        table,
                        Some(interns),
                        &bce_shadows,
                    )
                });
                if emitted {
                    PassResult::Changed(true)
                } else {
                    PassResult::Unchanged(false)
                }
            })?;
            target = next;
        }
        if range.changed() {
            pea_clean = false;
            promote_clean = false;
            stats.asserts_removed += range.asserts_removed;
            stats.range_comparisons_folded += range.comparisons_folded;
        }
    }

    // The removed asserts leave their comparisons and length reads dead; this cleanup's own
    // witnesses are payload-only and get their own epoch check.
    if stats.range_changed() && runs_dce {
        let (next, changed) = run_dce_step(target, cx, &dce_options, stats, &mut any_changed)?;
        target = next;
        if changed {
            pea_clean = false;
            promote_clean = false;
            stats.ast_dce_changed = true;
        }
    }
    if matches!(cx.opts.profile, Some(crate::opts::Profile::ReleaseSpeed))
        && cx.mode.runs_gvn_and_range()
        && passes.ssa_dce()
        && passes.group_enabled(PassGroup::LoopOpt)
    {
        let (next, unrolled) = target.run_step(cx, JirPass::Licm, &mut any_changed, |func| {
            let changed = crate::profile::time("opt.loop_unroll", || loop_unroll::run(func, table));
            if changed {
                PassResult::Changed(true)
            } else {
                PassResult::Unchanged(false)
            }
        })?;
        target = next;
        if unrolled {
            stats.ast_dce_changed = true;
            pea_clean = false;
            promote_clean = false;
            if runs_dce {
                let (next, _) = run_dce_step(target, cx, &dce_options, stats, &mut any_changed)?;
                target = next;
            }
            if passes.ssa_gvn() {
                let (next, _) =
                    run_licm_and_gvn(target, cx, &dce_options, stats, &mut any_changed)?;
                target = next;
            }
        }
    }
    if runs_pea && (!pea_clean || !promote_clean) && target.has_cells() {
        target = run_post_cell_cleanup(
            target,
            cx,
            runs_dce,
            &dce_options,
            promote_clean,
            pea_clean,
            stats,
            &mut any_changed,
        )?;
    } else if runs_pea && stats.range_changed() {
        target = run_post_range_slice_forward(
            target,
            cx,
            runs_dce,
            &dce_options,
            stats,
            &mut any_changed,
        )?;
    }
    if runs_dce {
        target = run_memo_slots(target, cx, &dce_options, stats, &mut any_changed)?;
    }
    if cx.mode.dynamic_witness() {
        target = run_enum_repr_dynamic_witness(target, cx, &mut any_changed)?;
    }
    if runs_pea && cx.mode.sinks_pure_ops() {
        let (next, sunk) = target.run_step(cx, JirPass::Pea, &mut any_changed, |func| {
            let sunk = crate::profile::time("opt.sink_pure", || {
                super::partial_escape::sink_pure_ops_with_interns(func, table, Some(interns))
            });
            if sunk {
                PassResult::Changed(true)
            } else {
                PassResult::Unchanged(false)
            }
        })?;
        target = next;
        if sunk {
            stats.pea.aux_changed = true;
            stats.sroa_changed = true;
        }
    }
    Ok((target, any_changed))
}

/// Runs lightweight post-`range` slice-view forwarding on cell-free functions where branch folding
/// newly exposed `split_at` / `split_first` forwarding opportunities before `sink_pure_ops`.
fn run_post_range_slice_forward<T: PipelineTarget>(
    mut target: T,
    cx: &PipelineCx<'_>,
    runs_dce: bool,
    dce_options: &dce::Options<'_>,
    stats: &mut OptStats,
    any_changed: &mut bool,
) -> Result<T, Decline> {
    let (next, forwarded) = target.run_step(cx, JirPass::Pea, any_changed, |func| {
        let changed = crate::profile::time("opt.pea.post_range_slice", || {
            super::partial_escape::forward_slice_views_post_range(func, cx.table, Some(cx.interns))
        });
        if changed {
            PassResult::Changed(true)
        } else {
            PassResult::Unchanged(false)
        }
    })?;
    target = next;
    if forwarded {
        stats.pea.aux_changed = true;
        stats.sroa_changed = true;
        if runs_dce {
            let (next, dce_changed) = run_dce_step(target, cx, dce_options, stats, any_changed)?;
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
    any_changed: &mut bool,
) -> Result<(T, bool), Decline> {
    let emit_dw = cx.mode.dynamic_witness();
    let (next, forwarded) = target.run_step(cx, JirPass::SliceForward, any_changed, |func| {
        let forwarded = super::slice_forward::run_with_dynamic_witness(
            func,
            cx.table,
            Some(cx.interns),
            emit_dw,
        );
        if forwarded > 0 {
            PassResult::Changed(forwarded)
        } else {
            PassResult::Unchanged(0)
        }
    })?;
    target = next;
    if forwarded > 0 {
        let (next, dce_changed) = run_dce_step(target, cx, dce_options, stats, any_changed)?;
        target = next;
        stats.ast_dce_changed |= dce_changed;
        Ok((target, true))
    } else {
        Ok((target, false))
    }
}

/// Materializes `plan::enum_repr` dynamic shadow witnesses when `MIRES_DYNAMIC_WITNESS=1`.
fn run_enum_repr_dynamic_witness<T: PipelineTarget>(
    target: T,
    cx: &PipelineCx<'_>,
    any_changed: &mut bool,
) -> Result<T, Decline> {
    let (next, _) = target.run_step(cx, JirPass::Dce, any_changed, |func| {
        let emitted = crate::profile::time("opt.dynamic_witness.enum_repr", || {
            super::dynamic_witness::materialize_enum_repr_checks(func, cx.table, Some(cx.interns))
        });
        if emitted {
            PassResult::Changed(true)
        } else {
            PassResult::Unchanged(false)
        }
    })?;
    Ok(next)
}

/// Compacts dead React memo-cache slots and follows up with cleanup DCE when slots were removed.
fn run_memo_slots<T: PipelineTarget>(
    mut target: T,
    cx: &PipelineCx<'_>,
    dce_options: &dce::Options<'_>,
    stats: &mut OptStats,
    any_changed: &mut bool,
) -> Result<T, Decline> {
    let (next, memo_changed) = target.run_step(cx, JirPass::Dce, any_changed, |func| {
        let changed = crate::profile::time("opt.memo_slots", || {
            super::memo_slots::run(func, cx.table, cx.interns)
        });
        if changed {
            PassResult::Changed(true)
        } else {
            PassResult::Unchanged(false)
        }
    })?;
    target = next;
    if memo_changed {
        stats.ast_dce_changed = true;
        let (next, _) = run_dce_step(target, cx, dce_options, stats, any_changed)?;
        target = next;
    }
    Ok(target)
}

/// Runs trailing cell-borrow promotion, cleanup DCE (if promoted), and cell unboxing when late
/// passes exposed newly unboxed or promotable cells.
#[expect(
    clippy::too_many_arguments,
    reason = "post-cell cleanup threads pipeline context, cleanliness flags, and stats"
)]
fn run_post_cell_cleanup<T: PipelineTarget>(
    mut target: T,
    cx: &PipelineCx<'_>,
    runs_dce: bool,
    dce_options: &dce::Options<'_>,
    promote_clean: bool,
    mut pea_clean: bool,
    stats: &mut OptStats,
    any_changed: &mut bool,
) -> Result<T, Decline> {
    let table = cx.table;
    if !promote_clean {
        let (next, promoted) = target.run_step(cx, JirPass::Pea, any_changed, |func| {
            let changed = crate::profile::time("opt.promote_cell", || {
                super::partial_escape::promote_cell_borrows(func, table)
            });
            if changed {
                PassResult::Changed(true)
            } else {
                PassResult::Unchanged(false)
            }
        })?;
        target = next;
        if promoted {
            stats.sroa_changed = true;
            pea_clean = false;
            if runs_dce {
                let (next, changed) = run_dce_step(target, cx, dce_options, stats, any_changed)?;
                target = next;
                if changed {
                    stats.ast_dce_changed = true;
                }
            }
        }
    }
    if !pea_clean {
        let (next, unboxed) = target.run_step(cx, JirPass::Pea, any_changed, |func| {
            let changed = crate::profile::time("opt.unbox_cells", || {
                super::partial_escape::unbox_cells(func, table)
            });
            if changed {
                PassResult::Changed(true)
            } else {
                PassResult::Unchanged(false)
            }
        })?;
        target = next;
        if unboxed {
            stats.sroa_changed = true;
        }
    }
    Ok(target)
}

/// Runs `slice_iter` once, validates any cursor witnesses before DCE renumbers blocks,
/// and cleans up the dead adapter graph. Returns the target and whether any loop was lowered.
fn run_slice_iter<T: PipelineTarget>(
    target: T,
    cx: &PipelineCx<'_>,
    dce_options: &dce::Options<'_>,
    stats: &mut OptStats,
    any_changed: &mut bool,
) -> Result<(T, bool), Decline> {
    target.run_step(cx, JirPass::SliceIter, any_changed, |func| {
        let mut slice_epoch = WitnessedPass::new(func);
        let lowered =
            super::slice_iter::run_with_interns(slice_epoch.func_mut(), cx.table, Some(cx.interns));
        if lowered.is_empty() {
            return PassResult::Unchanged(false);
        }
        stats.slice_iterator_loops_would_lower += lowered.len() as u32;
        for loop_info in &lowered {
            slice_epoch.record(loop_info.to_witness());
        }
        // `func` is exclusively borrowed by `slice_epoch` until `finish_and_check` consumes it,
        // preventing cleanup DCE from renumbering blocks before `SliceCursorLoop` is verified.
        if let Err(decline) =
            slice_epoch.finish_and_check(|witnesses, func| checked(witnesses, func, cx, stats))
        {
            return PassResult::Abort(decline);
        }
        let mut dce_epoch = WitnessedPass::new(func);
        let (dce_func, dce_witnesses) = dce_epoch.split_mut();
        if dce::run_with_interns(dce_func, cx.table, cx.interns, dce_options, dce_witnesses) {
            stats.ast_dce_changed = true;
        }
        if let Err(decline) =
            dce_epoch.finish_and_check(|witnesses, func| checked(witnesses, func, cx, stats))
        {
            return PassResult::Abort(decline);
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
    if !cx.mode.checks_witnesses() || !witness::enabled() || witnesses.is_empty() {
        return Ok(());
    }
    if cx.mode.injects_fault() {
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
pub(crate) fn corrupt_witnesses(witnesses: &mut [Witness], target: WitnessFaultTarget) {
    if !target.general && !target.slice_iter {
        return;
    }
    for witness in witnesses.iter_mut() {
        match witness {
            Witness::SliceCursorLoop { header, .. } => {
                if target.slice_iter {
                    *header = crate::jir::repr::RBlockId(u32::MAX);
                }
            }
            Witness::ConstFold { result, .. } if target.general => {
                *result = !*result;
            }
            Witness::ConstArithFold { result, .. } if target.general => {
                result.bits ^= 1;
            }
            Witness::BranchFold { taken, .. } if target.general => {
                *taken = crate::jir::repr::RBlockId(u32::MAX);
            }
            Witness::BoundsRemoved { block, .. } if target.general => {
                *block = crate::jir::repr::RBlockId(u32::MAX);
            }
            Witness::AlignedPrefix { result, .. } if target.general => {
                *result = !*result;
            }
            Witness::LoopVersioned { fast_header, .. } if target.general => {
                *fast_header = crate::jir::repr::RBlockId(u32::MAX);
            }
            Witness::VtablePicGuard { slot, .. } if target.general => {
                *slot = 1;
            }
            _ => {}
        }
    }
}

fn verify_decline(pass: JirPass, err: mires_object::jir::VerifyError) -> Decline {
    Decline::Lower(LowerDecline::Other {
        op: OpClass::Region,
        detail: format!("opt/{}: {err}", pass.step_name()),
    })
}

/// `Func::verify` as a [`Decline`]: the item falls back rather than the build failing.
///
/// Verified under the carriers the function's values already have: a committed representation plan
/// leaves non-baseline carriers behind, which its own commit verified under the exact committed
/// policy — a pass must not decline the item for carrying them. A pass cannot invent a carrier (it
/// only moves and copies `ValueDef`s), so deriving the policy from the values keeps the canary
/// while accepting the plan's work.
fn verified_with_interns(
    func: &Func,
    interns: &crate::jir::interns::Interns,
    pass: JirPass,
) -> Result<(), Decline> {
    crate::profile::time("opt.verify", || {
        func.verify_carriers_with_interns(interns, observed_carriers(func))
            .map_err(|err| verify_decline(pass, err))
    })
}

fn verified(func: &Func, table: &TypeTable, pass: JirPass) -> Result<(), Decline> {
    crate::profile::time("opt.verify", || {
        func.verify_carriers(table, observed_carriers(func))
            .map_err(|err| verify_decline(pass, err))
    })
}

/// Rewrites `Deref(SlotReadRef)` -> `SlotReadVal` (for non-cloning values),
/// `StoreThrough(SlotReadRef, v)` -> `SlotWriteVal` (for in-place writable mutable slots), and
/// `StoreThrough(SlotReadRef, v)` -> `Insert { map, key, val }` (for unboxed Tier-2 `JsMap`
/// mutable slots) when no potentially rehashing map op, key-memory mutation, or opaque call
/// intervenes between `Probe`/`SlotReadRef` and its use.
#[expect(
    clippy::too_many_lines,
    reason = "single pass tracking SlotReadRef and Probe defs, barrier scans, and Deref/StoreThrough folding"
)]
fn fold_native_map_slot_refs(func: &mut Func, table: &TypeTable) -> bool {
    use mires_jir_ssa::repr::{
        NativeMapAction, NativeMapKey, NativeMapKeyKind, NativeMapMeta, NativeMapOp, OpKind, Proj,
        RBlockId, RTerm, Root, ValueId,
    };

    let has_slot_ref = func.blocks.iter().any(|b| {
        b.plain_ops.iter().any(|op| {
            matches!(
                &op.kind,
                OpKind::NativeMap(m) if matches!(m.action, NativeMapAction::SlotReadRef { .. })
            )
        })
    });
    if !has_slot_ref {
        return false;
    }

    #[derive(Clone, Copy)]
    struct SlotRefInfo {
        meta: NativeMapMeta,
        map: ValueId,
        slot: ValueId,
        mutable: bool,
        def_bb: RBlockId,
        def_idx: usize,
    }

    #[derive(Clone)]
    struct ProbeInfo {
        map: ValueId,
        key: NativeMapKey,
        def_bb: RBlockId,
        def_idx: usize,
    }

    let n_vals = func.values.len();
    let mut infos: Vec<Option<SlotRefInfo>> = vec![None; n_vals];
    let mut probes: Vec<Option<ProbeInfo>> = vec![None; n_vals];
    let mut block_has_barrier: Vec<bool> = vec![false; func.blocks.len()];
    let mut single_pred: Vec<Option<RBlockId>> = vec![None; func.blocks.len()];
    let mut multi_pred: Vec<bool> = vec![false; func.blocks.len()];

    let op_is_rehash_barrier = |kind: &OpKind| match kind {
        OpKind::NativeMap(m) => m.action.may_rehash_or_remove(),
        OpKind::Call { .. }
        | OpKind::Intrinsic { .. }
        | OpKind::Host { .. }
        | OpKind::Drop { .. } => true,
        _ => false,
    };

    for (bb_idx, block) in func.blocks.iter().enumerate() {
        let bb = RBlockId(bb_idx as u32);
        for (op_idx, op) in block.plain_ops.iter().enumerate() {
            if op_is_rehash_barrier(&op.kind) {
                block_has_barrier[bb_idx] = true;
            }
            if let (Some(res), OpKind::NativeMap(m)) = (op.result, &op.kind) {
                match &m.action {
                    NativeMapAction::SlotReadRef { map, slot, mutable } => {
                        infos[res.0 as usize] = Some(SlotRefInfo {
                            meta: m.meta,
                            map: *map,
                            slot: *slot,
                            mutable: *mutable,
                            def_bb: bb,
                            def_idx: op_idx,
                        });
                    }
                    NativeMapAction::Probe { map, key } => {
                        probes[res.0 as usize] = Some(ProbeInfo {
                            map: *map,
                            key: key.clone(),
                            def_bb: bb,
                            def_idx: op_idx,
                        });
                    }
                    _ => {}
                }
            }
        }
        if matches!(block.term, RTerm::Invoke { .. }) {
            block_has_barrier[bb_idx] = true;
        }
        block.term.for_each_target(|t| {
            let ti = t.block.0 as usize;
            if single_pred[ti].is_none() && !multi_pred[ti] {
                single_pred[ti] = Some(bb);
            } else if single_pred[ti] != Some(bb) {
                single_pred[ti] = None;
                multi_pred[ti] = true;
            }
        });
    }

    // Propagate SlotRefInfo and ProbeInfo through plain Copy/Move, reborrow `[Deref]`, and
    // single-predecessor block parameters.
    for _ in 0..4 {
        let mut prop = false;
        for block in &func.blocks {
            for op in &block.plain_ops {
                match (op.result, &op.kind) {
                    (Some(res), OpKind::Copy(src) | OpKind::Move(src)) => {
                        if infos[res.0 as usize].is_none() {
                            if let Some(info) = infos[src.0 as usize] {
                                infos[res.0 as usize] = Some(info);
                                prop = true;
                            }
                        }
                        if probes[res.0 as usize].is_none() {
                            if let Some(p) = probes[src.0 as usize].clone() {
                                probes[res.0 as usize] = Some(p);
                                prop = true;
                            }
                        }
                    }
                    (
                        Some(res),
                        OpKind::BorrowView {
                            root: Root::Value(src),
                            path,
                            mutable,
                        },
                    ) if path.as_slice() == [Proj::Deref] && infos[res.0 as usize].is_none() => {
                        if let Some(mut info) = infos[src.0 as usize] {
                            info.mutable &= *mutable;
                            infos[res.0 as usize] = Some(info);
                            prop = true;
                        }
                    }
                    _ => {}
                }
            }
            for (target, args) in block.term.edges() {
                if single_pred[target.0 as usize].is_some() {
                    for (&param, &arg) in func.blocks[target].params.iter().zip(args.iter()) {
                        if infos[param.0 as usize].is_none() {
                            if let Some(info) = infos[arg.0 as usize] {
                                infos[param.0 as usize] = Some(info);
                                prop = true;
                            }
                        }
                        if probes[param.0 as usize].is_none() {
                            if let Some(p) = probes[arg.0 as usize].clone() {
                                probes[param.0 as usize] = Some(p);
                                prop = true;
                            }
                        }
                    }
                }
            }
        }
        if !prop {
            break;
        }
    }

    let op_is_key_mem_barrier = |kind: &OpKind| -> bool {
        if op_is_rehash_barrier(kind) {
            return true;
        }
        match kind {
            OpKind::SetField { .. } | OpKind::CellStore { .. } => true,
            OpKind::StoreThrough { ptr, .. } => infos[ptr.0 as usize].is_none(),
            _ => false,
        }
    };

    let mut block_has_key_mem_barrier: Vec<bool> = vec![false; func.blocks.len()];
    for (bb_idx, block) in func.blocks.iter().enumerate() {
        if block_has_barrier[bb_idx]
            || block
                .plain_ops
                .iter()
                .any(|o| op_is_key_mem_barrier(&o.kind))
        {
            block_has_key_mem_barrier[bb_idx] = true;
        }
    }

    let path_is_free = |def_bb: RBlockId,
                        def_idx: usize,
                        use_bb: RBlockId,
                        use_idx: usize,
                        func: &Func,
                        block_barriers: &[bool],
                        is_barrier: &dyn Fn(&OpKind) -> bool|
     -> bool {
        if def_bb == use_bb {
            if use_idx <= def_idx {
                return false;
            }
            return !func.blocks[def_bb].plain_ops[def_idx + 1..use_idx]
                .iter()
                .any(|o| is_barrier(&o.kind));
        }
        if func.blocks[use_bb].plain_ops[..use_idx]
            .iter()
            .any(|o| is_barrier(&o.kind))
        {
            return false;
        }
        let mut cur = use_bb;
        for _ in 0..4 {
            let Some(pred) = single_pred[cur.0 as usize] else {
                return false;
            };
            if pred == def_bb {
                return !func.blocks[def_bb].plain_ops[def_idx + 1..]
                    .iter()
                    .any(|o| is_barrier(&o.kind))
                    && !matches!(func.blocks[def_bb].term, RTerm::Invoke { .. });
            }
            if block_barriers[pred.0 as usize] {
                return false;
            }
            cur = pred;
        }
        false
    };

    let mut rewrites: Vec<(RBlockId, usize, OpKind)> = Vec::new();
    for (bb_idx, block) in func.blocks.iter().enumerate() {
        let bb = RBlockId(bb_idx as u32);
        for (op_idx, op) in block.plain_ops.iter().enumerate() {
            match &op.kind {
                OpKind::Deref(ptr) => {
                    let Some(info) = infos[ptr.0 as usize] else {
                        continue;
                    };
                    let Some(res) = op.result else {
                        continue;
                    };
                    let res_ty = func.values[res].ty;
                    if table.needs_clone(res_ty) {
                        continue;
                    }
                    if path_is_free(
                        info.def_bb,
                        info.def_idx,
                        bb,
                        op_idx,
                        func,
                        &block_has_barrier,
                        &op_is_rehash_barrier,
                    ) {
                        rewrites.push((
                            bb,
                            op_idx,
                            OpKind::NativeMap(Box::new(NativeMapOp {
                                meta: info.meta,
                                action: NativeMapAction::SlotReadVal {
                                    map: info.map,
                                    slot: info.slot,
                                },
                            })),
                        ));
                    }
                }
                OpKind::StoreThrough { ptr, v } => {
                    let Some(info) = infos[ptr.0 as usize] else {
                        continue;
                    };
                    if !info.mutable {
                        continue;
                    }
                    let val_is_indirect = info
                        .meta
                        .val_ty
                        .and_then(|t| table.get(table.peeled(t)))
                        .is_some_and(|d| d.js.is_indirect);
                    let writable_in_place = info.meta.kind.is_tier1()
                        || (!val_is_indirect && !info.meta.unboxed_values);
                    if writable_in_place {
                        if path_is_free(
                            info.def_bb,
                            info.def_idx,
                            bb,
                            op_idx,
                            func,
                            &block_has_barrier,
                            &op_is_rehash_barrier,
                        ) {
                            rewrites.push((
                                bb,
                                op_idx,
                                OpKind::NativeMap(Box::new(NativeMapOp {
                                    meta: info.meta,
                                    action: NativeMapAction::SlotWriteVal {
                                        map: info.map,
                                        slot: info.slot,
                                        val: *v,
                                    },
                                })),
                            ));
                        }
                    } else if !info.meta.kind.is_tier1()
                        && !val_is_indirect
                        && info.meta.unboxed_values
                        && !info.meta.preserve_key
                    {
                        let Some(probe) = probes[info.slot.0 as usize].as_ref() else {
                            continue;
                        };
                        if probe.map != info.map {
                            continue;
                        }
                        let key_reads_memory = !matches!(
                            probe.key.kind,
                            NativeMapKeyKind::Direct { .. } | NativeMapKeyKind::PackedPair { .. }
                        );
                        let slot_ok = path_is_free(
                            info.def_bb,
                            info.def_idx,
                            bb,
                            op_idx,
                            func,
                            &block_has_barrier,
                            &op_is_rehash_barrier,
                        );
                        let probe_ok = if key_reads_memory {
                            path_is_free(
                                probe.def_bb,
                                probe.def_idx,
                                bb,
                                op_idx,
                                func,
                                &block_has_key_mem_barrier,
                                &op_is_key_mem_barrier,
                            )
                        } else {
                            path_is_free(
                                probe.def_bb,
                                probe.def_idx,
                                bb,
                                op_idx,
                                func,
                                &block_has_barrier,
                                &op_is_rehash_barrier,
                            )
                        };
                        if slot_ok && probe_ok {
                            rewrites.push((
                                bb,
                                op_idx,
                                OpKind::NativeMap(Box::new(NativeMapOp {
                                    meta: info.meta,
                                    action: NativeMapAction::Insert {
                                        map: info.map,
                                        key: probe.key.clone(),
                                        val: *v,
                                    },
                                })),
                            ));
                        }
                    }
                }
                _ => {}
            }
        }
    }

    if rewrites.is_empty() {
        return false;
    }
    for (bb, op_idx, kind) in rewrites {
        func.blocks[bb].plain_ops[op_idx].kind = kind;
    }
    true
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

#[cfg(test)]
mod tests {
    use super::*;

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
                int: Some(IntFacts {
                    signed: false,
                    width,
                }),
                is_indirect: false,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: U32,
                unsized_tail: None,
                enum_repr: None,
                pointer_form: None,
                byte_element: false,
                fields: Vec::new(),
            },
        });
        table.insert(TypeDescriptor {
            id: BOOL,
            name: None,
            kind: TypeKind::Bool,
            layout: LayoutFacts::sized(1, std::num::NonZeroU64::new(1).unwrap()),
            js: JsFacts {
                int: None,
                is_indirect: false,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: BOOL,
                unsized_tail: None,
                enum_repr: None,
                pointer_form: None,
                byte_element: false,
                fields: Vec::new(),
            },
        });
        let interns = Interns {
            types: table.clone(),
            ..Interns::default()
        };
        let opts = crate::opts::Opts {
            optimizer: crate::opts::OptimizerConfig::on(),
            ..crate::opts::Opts::default()
        };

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
            OpKind::Const(ConstTree::Scalar { bits: 1, bytes: 4 }),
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
            OpKind::Const(ConstTree::Scalar { bits: 7, bytes: 4 }),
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
            OpKind::Const(ConstTree::Scalar { bits: 16, bytes: 4 }),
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
                int: Some(IntFacts {
                    signed: false,
                    width,
                }),
                is_indirect: false,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: U32,
                unsized_tail: None,
                enum_repr: None,
                pointer_form: None,
                byte_element: false,
                fields: Vec::new(),
            },
        });
        table.insert(TypeDescriptor {
            id: BOOL,
            name: None,
            kind: TypeKind::Bool,
            layout: LayoutFacts::sized(1, std::num::NonZeroU64::new(1).unwrap()),
            js: JsFacts {
                int: None,
                is_indirect: false,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: BOOL,
                unsized_tail: None,
                enum_repr: None,
                pointer_form: None,
                byte_element: false,
                fields: Vec::new(),
            },
        });
        let interns = Interns {
            types: table.clone(),
            ..Interns::default()
        };
        let opts = crate::opts::Opts {
            optimizer: crate::opts::OptimizerConfig::on(),
            ..crate::opts::Opts::default()
        };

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
            OpKind::Const(ConstTree::Scalar { bits: 1, bytes: 4 }),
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
                int: Some(IntFacts {
                    signed: false,
                    width,
                }),
                is_indirect: false,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: U32,
                unsized_tail: None,
                enum_repr: None,
                pointer_form: None,
                byte_element: false,
                fields: Vec::new(),
            },
        });
        table.insert(TypeDescriptor {
            id: PAIR,
            name: None,
            kind: TypeKind::Tuple(vec![U32, U32]),
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                int: None,
                is_indirect: true,
                needs_clone: true,
                crosses_transparent_union: false,
                transparent: None,
                peeled: PAIR,
                unsized_tail: None,
                enum_repr: None,
                pointer_form: None,
                byte_element: false,
                fields: vec![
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
                ],
            },
        });
        let interns = Interns {
            types: table.clone(),
            ..Interns::default()
        };
        let opts = crate::opts::Opts {
            optimizer: crate::opts::OptimizerConfig::on(),
            ..crate::opts::Opts::default()
        };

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
            OpKind::Const(ConstTree::Scalar { bits: 99, bytes: 4 }),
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
            int,
            is_indirect: false,
            needs_clone: false,
            crosses_transparent_union: false,
            transparent: None,
            peeled,
            unsized_tail: None,
            enum_repr: None,
            pointer_form: pf,
            byte_element: false,
            fields: Vec::new(),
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
            OpKind::Const(ConstTree::Scalar { bits: 0, bytes: 4 }),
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
            OpKind::Const(ConstTree::Scalar { bits: 1, bytes: 4 }),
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
            OpKind::Const(ConstTree::Scalar { bits: 34, bytes: 1 }),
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
            OpKind::Const(ConstTree::Scalar { bits: 0, bytes: 4 }),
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
        let opts = crate::opts::Opts {
            optimizer: crate::opts::OptimizerConfig::on(),
            ..crate::opts::Opts::default()
        };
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
}
