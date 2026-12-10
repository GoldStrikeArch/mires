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
//! `RCGJS_JIR_PASSES` selects a subset of the passes by name for the metamorphic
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

use super::witness::{self, Witness, WitnessFaultTarget, WitnessedPass};
use super::{dce, partial_escape::PeaStats, range};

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

/// Canonical JIR optimizer pass identifier unifying `RCGJS_JIR_PASSES` selection, [`OPass`]
/// toggles, and step verification diagnostics.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u8)]
enum JirPass {
    Constprop = 0,
    Pea = 1,
    Dce = 2,
    SliceIter = 3,
    Range = 4,
    Inline = 5,
    Devirt = 6,
    HostArgs = 7,
    SliceForward = 8,
    Gvn = 9,
    InlineProbe = 10,
    CostProbe = 11,
}

impl JirPass {
    /// Passes selectable by `RCGJS_JIR_PASSES`.
    const ENV_SELECTABLE: [Self; 8] = [
        Self::Constprop,
        Self::Pea,
        Self::Dce,
        Self::SliceIter,
        Self::Range,
        Self::Inline,
        Self::Devirt,
        Self::HostArgs,
    ];

    const fn bit(self) -> u16 {
        1u16 << (self as u8)
    }

    const fn env_name(self) -> Option<&'static str> {
        match self {
            Self::Constprop => Some("constprop"),
            Self::Pea => Some("pea"),
            Self::Dce => Some("dce"),
            Self::SliceIter => Some("slice-iter"),
            Self::Range => Some("range"),
            Self::Inline => Some("inline"),
            Self::Devirt => Some("devirt"),
            Self::HostArgs => Some("host-args"),
            Self::SliceForward | Self::Gvn | Self::InlineProbe | Self::CostProbe => None,
        }
    }

    const fn step_name(self) -> &'static str {
        match self {
            Self::Constprop => "constprop",
            Self::Pea => "sroa",
            Self::Dce => "ast-dce",
            Self::SliceIter => "slice-iterator-cursor",
            Self::Range => "range",
            Self::Inline => "inline",
            Self::Devirt => "devirt",
            Self::HostArgs => "host-arguments",
            Self::SliceForward => "slice-forward",
            Self::Gvn => "gvn",
            Self::InlineProbe => "inline-probe",
            Self::CostProbe => "cost-probe",
        }
    }
}

/// Bitset of [`JirPass`] toggles parsed once from `RCGJS_JIR_PASSES`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct PassMask(u16);

impl PassMask {
    const ALL: Self = {
        let mut bits = 0u16;
        let mut i = 0;
        while i < JirPass::ENV_SELECTABLE.len() {
            bits |= JirPass::ENV_SELECTABLE[i].bit();
            i += 1;
        }
        Self(bits)
    };

    const fn contains(self, pass: JirPass) -> bool {
        (self.0 & pass.bit()) != 0
    }

    fn parse(names: &str) -> Self {
        let mut bits = 0u16;
        for part in names.split(',').map(str::trim) {
            for pass in JirPass::ENV_SELECTABLE {
                if pass.env_name() == Some(part) {
                    bits |= pass.bit();
                }
            }
        }
        Self(bits)
    }
}

/// Reads `RCGJS_JIR_PASSES` once per process: the env cannot change mid-link, and reading it per
/// function would let it.
fn pass_mask() -> PassMask {
    static MASK: OnceLock<PassMask> = OnceLock::new();
    *MASK.get_or_init(|| match std::env::var("RCGJS_JIR_PASSES") {
        Err(_) => PassMask::ALL,
        Ok(names) => PassMask::parse(&names),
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
    const fn as_jir_pass(self) -> JirPass {
        match self {
            Self::Inline => JirPass::Inline,
            Self::Devirt => JirPass::Devirt,
            Self::Dce => JirPass::Dce,
            Self::Constprop => JirPass::Constprop,
            Self::Range => JirPass::Range,
        }
    }

    /// Whether this pass is selected by `RCGJS_JIR_PASSES`.
    pub fn enabled(self) -> bool {
        pass_mask().contains(self.as_jir_pass())
    }
}

/// Whether an inline-sizing probe input has already undergone `inline::clean_candidate`
/// (`promote_cell_borrows` + `dce` + `unbox_cells`).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum ProbePreClean {
    /// Uncleaned IR: run the full initial `promote_cell_borrows` + `dce` prelude.
    Raw,
    /// Already verified and cleaned by `inline::clean_candidate`: skip the duplicate initial
    /// `promote_cell_borrows` + `dce` pass when `host_args` makes no changes.
    PostCleanCandidate,
}

/// Operating mode of one per-function optimizer pipeline invocation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum PipelineMode {
    /// Full optimization pass: verifies after each mutating step, runs pure-op sinking once at the
    /// end, and validates witnesses.
    Full {
        inject_fault: bool,
        max_pea_rounds: usize,
    },
    /// Physical-ABI cost-trial probe (`CostTrial`): runs GVN and range for exact allocation and
    /// size pricing, omits pure-op sinking (zero size/alloc impact), checks witnesses when
    /// enabled, and verifies the final post-probe IR once in release builds.
    CostProbe { max_pea_rounds: usize },
    /// Throwaway sizing probe: single PEA round, skips GVN, range, and pure-op sinking, and defers
    /// final verification to the caller.
    InlineProbe { pre_clean: ProbePreClean },
}

impl PipelineMode {
    const fn verifies_steps(self) -> bool {
        matches!(self, Self::Full { .. })
            || (matches!(self, Self::CostProbe { .. }) && cfg!(debug_assertions))
    }

    const fn checks_witnesses(self) -> bool {
        matches!(self, Self::Full { .. } | Self::CostProbe { .. })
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

    const fn max_pea_rounds(self) -> usize {
        match self {
            Self::Full { max_pea_rounds, .. } | Self::CostProbe { max_pea_rounds } => {
                max_pea_rounds
            }
            Self::InlineProbe { .. } => 1,
        }
    }

    const fn skips_initial_preclean(self) -> bool {
        matches!(
            self,
            Self::InlineProbe {
                pre_clean: ProbePreClean::PostCleanCandidate,
            }
        )
    }

    const fn runs_gvn_and_range(self) -> bool {
        matches!(self, Self::Full { .. } | Self::CostProbe { .. })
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
            max_pea_rounds: 3,
        },
    };
    let (target, _) = run(VerifiedTarget(func), &cx, stats)?;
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
        mode: PipelineMode::Full {
            inject_fault: false,
            max_pea_rounds: 3,
        },
    };
    let (_, _) = run(RawTarget { func }, &cx, stats)?;
    Ok(())
}

/// Verified counterpart of [`optimize_for_probe`] for [`VerifiedFunc<S>`] (`CostTrial`): runs
/// GVN and range for exact allocation/size pricing without pure-op sinking, verifying the final IR
/// once in release builds when any pass modified it.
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
        mode: PipelineMode::CostProbe { max_pea_rounds: 3 },
    };
    let (func, ()) = func.try_pass_with_interns(
        interns,
        observed_carriers,
        |raw| match run(RawTarget { func: raw }, &cx, stats) {
            Ok((_, true)) => PassResult::Changed(()),
            Ok((_, false)) => PassResult::Unchanged(()),
            Err(decline) => PassResult::Abort(decline),
        },
        |err| verify_decline(JirPass::CostProbe, err),
    )?;
    Ok(func)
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
        mode: PipelineMode::InlineProbe {
            pre_clean: ProbePreClean::Raw,
        },
    };
    let (_, any_changed) = run(RawTarget { func }, &cx, stats)?;
    // Verify the final post-probe IR once (instead of after every sub-pass) so invalid inlined
    // candidates still decline cleanly with `CostUnavailable` before commit.
    if any_changed {
        verified(func, table, JirPass::InlineProbe)?;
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
    optimize_verified_for_inline_probe_with(func, table, interns, opts, ProbePreClean::Raw, stats)
}

/// Counterpart of [`optimize_verified_for_inline_probe`] for candidates already cleaned by
/// `inline::clean_candidate`: skips the duplicate initial `promote_cell_borrows` + `dce` pass
/// when `host_args` makes no changes.
pub(crate) fn optimize_verified_for_inline_probe_precleaned<S>(
    func: VerifiedFunc<S>,
    table: &TypeTable,
    interns: &crate::jir::interns::Interns,
    opts: &Opts,
    stats: &mut OptStats,
) -> Result<VerifiedFunc<S>, Decline> {
    optimize_verified_for_inline_probe_with(
        func,
        table,
        interns,
        opts,
        ProbePreClean::PostCleanCandidate,
        stats,
    )
}

fn optimize_verified_for_inline_probe_with<S>(
    func: VerifiedFunc<S>,
    table: &TypeTable,
    interns: &crate::jir::interns::Interns,
    opts: &Opts,
    pre_clean: ProbePreClean,
    stats: &mut OptStats,
) -> Result<VerifiedFunc<S>, Decline> {
    let cx = PipelineCx {
        table,
        interns,
        opts,
        facts: None,
        effects: None,
        mode: PipelineMode::InlineProbe { pre_clean },
    };
    let (func, ()) = func.try_pass(
        table,
        observed_carriers,
        |raw| match run(RawTarget { func: raw }, &cx, stats) {
            Ok((_, true)) => PassResult::Changed(()),
            Ok((_, false)) => PassResult::Unchanged(()),
            Err(decline) => PassResult::Abort(decline),
        },
        |err| verify_decline(JirPass::InlineProbe, err),
    )?;
    Ok(func)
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
    let opts = cx.opts;
    let passes = pass_mask();
    let mut any_changed = false;
    let dce_options = dce::Options::with_policy(
        passes.contains(JirPass::Constprop),
        passes.contains(JirPass::Dce),
        None,
    );
    let runs_dce = opts.applies(OptimizerPass::AstDce);
    if runs_dce && passes.contains(JirPass::Dce) && passes.contains(JirPass::HostArgs) {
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
    let runs_pea = opts.applies(OptimizerPass::Sroa) && passes.contains(JirPass::Pea);

    // `dce` then the escape analysis, to a short fixpoint: the first `dce` threads the
    // variant-per-path merges the escape analysis then scalarizes, and a scalarized outer object
    // exposes its inner one to the next round (a `Some((a, b))` merge takes two). The trailing
    // `dce` of the last round is the cleanup the escape analysis counts on: its optimistic
    // per-field parameters are deleted wherever nothing varies.
    let mut promote_clean = false;
    let mut dce_clean = false;
    let mut pea_clean = false;
    for round_idx in 0..cx.mode.max_pea_rounds() {
        let mut round = false;
        let skip_initial_preclean =
            round_idx == 0 && cx.mode.skips_initial_preclean() && stats.host_args.would_lower == 0;
        if skip_initial_preclean {
            promote_clean = true;
            dce_clean = true;
        }
        if runs_pea && target.has_cells() && !skip_initial_preclean && !promote_clean {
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
        if runs_dce && !skip_initial_preclean && !dce_clean {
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
                    let changed = pea.changed()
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

    if runs_dce && passes.contains(JirPass::SliceIter) {
        let (next, lowered) = run_slice_iter(target, cx, &dce_options, stats, &mut any_changed)?;
        target = next;
        if lowered {
            pea_clean = false;
            promote_clean = false;
        }
    }

    if runs_dce {
        let (next, forwarded) =
            target.run_step(cx, JirPass::SliceForward, &mut any_changed, |func| {
                let forwarded = super::slice_forward::run(func, table);
                if forwarded > 0 {
                    PassResult::Changed(forwarded)
                } else {
                    PassResult::Unchanged(0)
                }
            })?;
        target = next;
        if forwarded > 0 {
            pea_clean = false;
            promote_clean = false;
            let (next, dce_changed) =
                run_dce_step(target, cx, &dce_options, stats, &mut any_changed)?;
            target = next;
            stats.ast_dce_changed |= dce_changed;
        }
    }

    if cx.mode.runs_gvn_and_range() && runs_dce && passes.contains(JirPass::Dce) {
        let (epoch, gvn_changed) = WitnessedTarget::begin(target).run_step(
            cx,
            JirPass::Gvn,
            &mut any_changed,
            |func, witnesses| {
                let changed = crate::profile::time("opt.gvn", || {
                    super::gvn::run_with_interns_and_effects(
                        func,
                        table,
                        Some(interns),
                        cx.effects,
                        witnesses,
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
        if gvn_changed {
            pea_clean = false;
            promote_clean = false;
            stats.ast_dce_changed = true;
            let (next, _) = run_dce_step(target, cx, &dce_options, stats, &mut any_changed)?;
            target = next;
        }
    }

    if cx.mode.runs_gvn_and_range() && runs_dce && passes.contains(JirPass::Range) {
        let (epoch, range) = WitnessedTarget::begin(target).run_step(
            cx,
            JirPass::Range,
            &mut any_changed,
            |func, witnesses| {
                let range = crate::profile::time("opt.range", || {
                    range::run_with_interns_facts_and_effects(
                        func, table, interns, cx.facts, cx.effects, witnesses,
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
        // `finish_and_check` must consume `epoch` by move before cleanup DCE can renumber `target`.
        target = epoch.finish_and_check(cx, stats)?;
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
    }
    if runs_pea && cx.mode.sinks_pure_ops() {
        let (next, sunk) = target.run_step(cx, JirPass::Pea, &mut any_changed, |func| {
            let sunk = crate::profile::time("opt.sink_pure", || {
                super::partial_escape::sink_pure_ops(func, table)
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
        let lowered = super::slice_iter::run(slice_epoch.func_mut(), cx.table);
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
            _ => {}
        }
    }
}

fn verify_decline(pass: JirPass, err: rcgjs_object::jir::VerifyError) -> Decline {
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
    fn precleaned_inline_probe_skips_initial_dce_while_still_running_pea() {
        use crate::jir::interns::Interns;
        use crate::jir::repr::{FuncBuilder, OpKind, PreAbi, RTerm};
        use crate::jir::semantic::{
            AbiSignature, ConstTree, DefinitionId, ItemId, Signature, TypeId,
        };
        use crate::jir::types::{IntFacts, JsFacts, LayoutFacts, TypeDescriptor, TypeKind};
        use crate::jir::OriginId;

        const I32: TypeId = TypeId(1);
        const O: OriginId = OriginId(0);
        let mut table = TypeTable::new();
        let width = rcgjs_object::jir::types::IntWidth::W32;
        table.insert(TypeDescriptor {
            id: I32,
            name: None,
            kind: TypeKind::Integer {
                signed: true,
                width,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                int: Some(IntFacts {
                    signed: true,
                    width,
                }),
                is_indirect: false,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: I32,
                unsized_tail: None,
                enum_repr: None,
                pointer_form: None,
                byte_element: false,
                fields: Vec::new(),
            },
        });
        let interns = Interns::default();
        let opts = Opts::from_link(crate::opts::LinkOpts {
            optimizer: crate::opts::OptimizerConfig::on(),
            ..crate::opts::LinkOpts::default()
        });

        // Function with a dead constant that initial DCE would sweep under `Raw`, but
        // `PostCleanCandidate` skips the redundant initial DCE step.
        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 0,
                    local_hash: 1,
                },
                instantiation: 0,
            },
            Signature {
                abi: AbiSignature::default(),
                arguments: Vec::new(),
                result: I32,
            },
        );
        let e = FuncBuilder::ENTRY;
        let _dead = b.op(
            e,
            OpKind::Const(ConstTree::Scalar { bits: 99, bytes: 4 }),
            I32,
            O,
        );
        let live = b.op(
            e,
            OpKind::Const(ConstTree::Scalar { bits: 7, bytes: 4 }),
            I32,
            O,
        );
        b.terminate(e, RTerm::Return(Some(live)));
        let func = b.finish();

        let verified_raw = func
            .clone()
            .into_verified::<PreAbi>(&table)
            .expect("verifies");
        let mut raw_stats = OptStats::default();
        let raw_out = optimize_verified_for_inline_probe(
            verified_raw,
            &table,
            &interns,
            &opts,
            &mut raw_stats,
        )
        .expect("raw probe ok");
        assert!(raw_stats.ast_dce_changed);
        assert_eq!(raw_out.blocks[e].plain_ops.len(), 1);

        let verified_pre = func.into_verified::<PreAbi>(&table).expect("verifies");
        let mut pre_stats = OptStats::default();
        let pre_out = optimize_verified_for_inline_probe_precleaned(
            verified_pre,
            &table,
            &interns,
            &opts,
            &mut pre_stats,
        )
        .expect("precleaned probe ok");
        assert!(!pre_stats.ast_dce_changed);
        assert_eq!(pre_out.blocks[e].plain_ops.len(), 2);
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
        let width = rcgjs_object::jir::types::IntWidth::W32;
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
        let opts = Opts::from_link(crate::opts::LinkOpts {
            optimizer: crate::opts::OptimizerConfig::on(),
            ..crate::opts::LinkOpts::default()
        });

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

        let probe_in = func
            .clone()
            .into_verified::<PreAbi>(&table)
            .expect("verifies");
        let mut probe_stats = OptStats::default();
        let probe_out =
            optimize_verified_for_inline_probe(probe_in, &table, &interns, &opts, &mut probe_stats)
                .expect("probe ok");
        assert_eq!(probe_stats.asserts_removed, 0);
        assert_eq!(count_asserts(&probe_out), 1);
        assert_eq!(count_adds(&probe_out), 3);

        let full_in = func
            .clone()
            .into_verified::<PreAbi>(&table)
            .expect("verifies");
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

        // `CostProbe` (`optimize_verified_for_probe`) preserves GVN and range for exact ABI cost
        // pricing.
        let cost_in = func.into_verified::<PreAbi>(&table).expect("verifies");
        let mut cost_stats = OptStats::default();
        let cost_out =
            optimize_verified_for_probe(cost_in, &table, &interns, &opts, &mut cost_stats)
                .expect("cost probe ok");
        assert_eq!(cost_stats.asserts_removed, 1);
        assert_eq!(count_asserts(&cost_out), 0);
        assert_eq!(count_adds(&cost_out), 2);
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
        let width = rcgjs_object::jir::types::IntWidth::W32;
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
        let opts = Opts::from_link(crate::opts::LinkOpts {
            optimizer: crate::opts::OptimizerConfig::on(),
            ..crate::opts::LinkOpts::default()
        });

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

        let inline_in = func
            .clone()
            .into_verified::<PreAbi>(&table)
            .expect("verifies");
        let mut inline_stats = OptStats::default();
        let inline_out = optimize_verified_for_inline_probe(
            inline_in,
            &table,
            &interns,
            &opts,
            &mut inline_stats,
        )
        .expect("inline probe ok");
        assert!(!inline_stats.sroa_changed);
        assert!(has_add(&inline_out.blocks[entry]));
        assert!(!has_add(&inline_out.blocks[cold]));

        let cost_in = func
            .clone()
            .into_verified::<PreAbi>(&table)
            .expect("verifies");
        let mut cost_stats = OptStats::default();
        let cost_out =
            optimize_verified_for_probe(cost_in, &table, &interns, &opts, &mut cost_stats)
                .expect("cost probe ok");
        assert!(!cost_stats.sroa_changed);
        assert!(has_add(&cost_out.blocks[entry]));
        assert!(!has_add(&cost_out.blocks[cold]));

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
        let width = rcgjs_object::jir::types::IntWidth::W32;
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
                        key: rcgjs_object::jir::types::FieldKey::Index(0),
                    },
                    FieldDescriptor {
                        ty: U32,
                        offset: 4,
                        key: rcgjs_object::jir::types::FieldKey::Index(1),
                    },
                ],
            },
        });
        let interns = Interns {
            types: table.clone(),
            ..Interns::default()
        };
        let opts = Opts::from_link(crate::opts::LinkOpts {
            optimizer: crate::opts::OptimizerConfig::on(),
            ..crate::opts::LinkOpts::default()
        });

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
}
