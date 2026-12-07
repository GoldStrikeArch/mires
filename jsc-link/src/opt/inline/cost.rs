//! Size-first and speed-first inlining cost model and budget tickets.

use crate::item::JsName;
use crate::jir::repr::Func;

use super::eligibility::{callee_is_inline_leaf, Criterion};
use super::{
    debug_func_filter, is_speed_tiny_exempt, InlineDecline, Site, BUDGET_FLOOR, MIN_SITE_CHARGE,
    PROGRAM_BUDGET_DENOMINATOR, SIZE_CALLER_CAP, SPEED_BUDGET_FLOOR, SPEED_CALLER_CAP,
    SPEED_COLD_DIVERGING_CALLER_CAP, SPEED_HOT_LOOP_CALLER_CAP, SPEED_LOOP_CALLEE_FOOTPRINT,
    SPEED_REPR_SOLE_CALLEE_FOOTPRINT, SPEED_REPR_SOLE_CALLER_CAP, SPEED_SMALL_SOLE_CALLER_CAP,
};

/// Inlining cost policy: compact size-first vs TurboFan speed-first.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum CostPolicy {
    SizeFirst,
    SpeedFirst,
}

impl CostPolicy {
    pub(super) const fn is_speed(self) -> bool {
        matches!(self, Self::SpeedFirst)
    }
}

/// Budget and growth-ledger evaluator for candidate inline sites.
pub(super) struct CostModel {
    pub(super) policy: CostPolicy,
    pub(super) budget: u64,
    /// Growth spent so far, signed: a site that shrinks its caller gives headroom back.
    pub(super) growth: i64,
}

pub(super) struct SiteCostInput<'a> {
    pub(super) caller: &'a JsName,
    pub(super) site: &'a Site,
    pub(super) criterion: Criterion,
    pub(super) is_sole: bool,
    pub(super) caller_recursive: bool,
    pub(super) in_loop: bool,
    pub(super) limit: u64,
    pub(super) bytes: u64,
    pub(super) after: u64,
    pub(super) callee_bytes: u64,
    pub(super) removed: u64,
    pub(super) trivial_leaf: bool,
    pub(super) iterator_step: bool,
    pub(super) repr_sole_exempt: bool,
    pub(super) cold_diverging: bool,
    pub(super) callee_func: &'a Func,
}

/// How an accepted inline affects the whole-program growth ledger and parallel-commit check.
///
/// The impossible `(charge_growth = false, used_budget_check = true)` combination is
/// unrepresentable.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum ChargeKind {
    /// Exempt from both growth-ledger accumulation and program-budget gating.
    Exempt,
    /// Accumulates into the growth ledger while bypassing the program-budget cap check.
    GrowthOnly(i64),
    /// Gated against the program-budget cap and accumulates into the growth ledger.
    BudgetChecked(i64),
}

/// Capability token issued by [`CostModel`] when a site or batch passes cost checks; must be
/// consumed by [`CostModel::commit`] when applying the inline.
#[must_use = "BudgetTicket must be committed to CostModel when accepting an inline"]
pub(super) struct BudgetTicket {
    pub(super) kind: ChargeKind,
}

impl CostModel {
    pub(super) fn new(policy: CostPolicy, program_bytes: u64) -> Self {
        let budget = match policy {
            CostPolicy::SpeedFirst => (program_bytes / 2).max(SPEED_BUDGET_FLOOR),
            CostPolicy::SizeFirst => (program_bytes / PROGRAM_BUDGET_DENOMINATOR).max(BUDGET_FLOOR),
        };
        Self {
            policy,
            budget,
            growth: 0,
        }
    }

    pub(super) const fn is_speed(&self) -> bool {
        self.policy.is_speed()
    }

    pub(super) fn caller_limit(&self, entry_bytes: u64) -> u64 {
        match self.policy {
            CostPolicy::SpeedFirst => entry_bytes.saturating_mul(2).clamp(4_096, SPEED_CALLER_CAP),
            CostPolicy::SizeFirst => entry_bytes.saturating_mul(2).min(SIZE_CALLER_CAP),
        }
    }

    pub(super) fn evaluate_site(
        &self,
        input: &SiteCostInput<'_>,
    ) -> Result<BudgetTicket, InlineDecline> {
        let speed = self.is_speed();
        if speed && input.cold_diverging && input.bytes > SPEED_COLD_DIVERGING_CALLER_CAP {
            return Err(InlineDecline::CostRejected);
        }
        let delta = input.after as i64 - input.bytes as i64;
        let net = delta.saturating_sub(input.removed.min(i64::MAX as u64) as i64);
        let tiny_accessor_slack = if matches!(input.criterion, Criterion::SmallCallee)
            && input.callee_bytes <= 36
            && net > 0
            && net <= 2
        {
            net
        } else {
            0
        };
        let trivial_leaf_slack = if !input.site.host_boundary
            && input.trivial_leaf
            && matches!(
                input.criterion,
                Criterion::SmallCallee | Criterion::SoleCaller
            )
            && net > 0
            && net <= 16
        {
            net
        } else {
            0
        };
        let charge = if speed {
            net.max(0)
        } else if net <= 0 || trivial_leaf_slack > 0 {
            0
        } else if tiny_accessor_slack > 0 {
            tiny_accessor_slack
        } else {
            net.max(MIN_SITE_CHARGE)
        };
        if debug_func_filter().is_some_and(|filter| input.caller.as_str().contains(filter)) {
            eprintln!(
                "inline {:?} <- {:?}: {:?}, before={}, after={}, callee={}, delta={delta}, removed={}, net={net}, limit={}, growth={}, charge={charge}, budget={}",
                input.caller,
                input.site.callee,
                input.criterion,
                input.bytes,
                input.after,
                input.callee_bytes,
                input.removed,
                input.limit,
                self.growth,
                self.budget,
            );
        }
        // Only loop virtualization (or <=2B tiny accessors, or <=16B trivial pure leaves) may spend
        // temporary net growth in pre-representation mode. Post-representation speed mode permits
        // bounded growth for every qualifying criterion.
        let growth_allowed = speed
            || matches!(input.criterion, Criterion::LoopVirtualizable)
            || tiny_accessor_slack > 0
            || trivial_leaf_slack > 0;
        // A small loop helper may expose enough scalar replacement to repay a modest
        // pre-cleanup growth in the later per-item pipeline. Bound both the duplicated body
        // and that temporary growth; this is the iterator-state case, not a general license
        // to spend the whole-program compression budget.
        let bounded_loop_virtualization = matches!(input.criterion, Criterion::LoopVirtualizable)
            && input.iterator_step
            && input.callee_bytes <= 560
            && input.after <= input.bytes.saturating_add(360);
        // Under speed-first mode, never let earlier cold callees starve tiny leaf helpers
        // called inside loops (e.g., `Word::add` inside SHA-512's 80-round compression loop,
        // `Range::into_iter`, `Ord::min`, `Vec::len`, `Vec::index`, `compare$closure_1`).
        let callee_is_leaf = callee_is_inline_leaf(input.callee_func);
        let speed_tiny_exempt = speed
            && is_speed_tiny_exempt(input.callee_func, input.callee_bytes, input.trivial_leaf);
        let speed_hot_loop = speed
            && input.in_loop
            && callee_is_leaf
            && input.callee_bytes <= SPEED_LOOP_CALLEE_FOOTPRINT;
        let speed_tiny_leaf = speed_tiny_exempt
            || (speed
                && callee_is_leaf
                && (input.callee_bytes <= 180
                    || ((input.callee_func.sig.abi.inline.wants_inline()
                        || input.site.has_track_caller)
                        && input.callee_bytes <= 384)));
        const SPEED_SOLE_RECURSIVE_FOOTPRINT: u64 = 1_024;
        let speed_sole_loop = speed
            && input.is_sole
            && ((input.in_loop && input.callee_bytes <= SPEED_LOOP_CALLEE_FOOTPRINT)
                || (input.caller_recursive
                    && input.callee_bytes <= SPEED_SOLE_RECURSIVE_FOOTPRINT));
        let repr_sole_exempt = speed
            && input.repr_sole_exempt
            && input.is_sole
            && input.callee_bytes <= SPEED_REPR_SOLE_CALLEE_FOOTPRINT
            && input.bytes <= SPEED_REPR_SOLE_CALLER_CAP;
        let speed_budget_free =
            speed_hot_loop || speed_tiny_leaf || speed_sole_loop || repr_sole_exempt;
        // Inlining a `#[track_caller]` callee substitutes a `{filename,line,col}` literal
        // (~70-96 B pre-hoist) before `hoist_consts` shrinks it, and inlining a sole-caller,
        // loop-virtualizable, or tiny leaf helper into a large caller may add temporary
        // local-renaming / `try/catch` scaffolding before downstream cleanup.
        // Account for that pre-cleanup slack under `ReleaseSpeed`.
        let effective_callee_bytes = if speed_sole_loop || repr_sole_exempt {
            input.callee_bytes.saturating_add(256)
        } else if speed
            && (input.site.has_track_caller
                || input.is_sole
                || speed_tiny_leaf
                || matches!(input.criterion, Criterion::LoopVirtualizable))
        {
            input.callee_bytes.saturating_add(96)
        } else {
            input.callee_bytes
        };
        let small_sole_exempt = speed
            && input.is_sole
            && input.callee_bytes <= 512
            && input.bytes <= SPEED_SMALL_SOLE_CALLER_CAP;
        let size_limit = if speed_tiny_exempt || small_sole_exempt || repr_sole_exempt {
            input
                .limit
                .max(SPEED_HOT_LOOP_CALLER_CAP)
                .max(input.bytes.saturating_add(effective_callee_bytes))
        } else if speed_budget_free {
            input.limit.max(SPEED_HOT_LOOP_CALLER_CAP)
        } else if input.is_sole && net <= 0 {
            if speed {
                input.limit.max(SPEED_CALLER_CAP)
            } else {
                input.limit.max(16_384)
            }
        } else if speed && input.is_sole && input.callee_bytes <= SPEED_LOOP_CALLEE_FOOTPRINT {
            input.limit.max(SPEED_CALLER_CAP)
        } else {
            input.limit
        };
        if input.after > size_limit
            || input.after > input.bytes.saturating_add(effective_callee_bytes)
            || (!bounded_loop_virtualization
                && !speed_budget_free
                && self.growth + charge > self.budget as i64)
            || (!growth_allowed && net > 0)
        {
            return Err(InlineDecline::CostRejected);
        }
        let kind = if bounded_loop_virtualization || speed_tiny_leaf {
            ChargeKind::Exempt
        } else if speed_budget_free {
            ChargeKind::GrowthOnly(charge)
        } else {
            ChargeKind::BudgetChecked(charge)
        };
        Ok(BudgetTicket { kind })
    }

    /// Evaluates a multi-site batch against the program budget and issues a [`BudgetTicket`] when
    /// accepted.
    pub(super) fn try_batch_ticket(
        &self,
        charge: i64,
        exempt_growth: bool,
        budget_free: bool,
    ) -> Option<BudgetTicket> {
        debug_assert!(
            !exempt_growth || budget_free,
            "growth-exempt batches must also bypass the program budget check"
        );
        if !budget_free && self.growth + charge > self.budget as i64 {
            return None;
        }
        let kind = if exempt_growth {
            ChargeKind::Exempt
        } else if budget_free {
            ChargeKind::GrowthOnly(charge)
        } else {
            ChargeKind::BudgetChecked(charge)
        };
        Some(BudgetTicket { kind })
    }

    /// Consumes a [`BudgetTicket`], charging the growth ledger and updating `peak_budget_delta`
    /// (the maximum `(growth_before - start_growth) + charge` across all `BudgetChecked` tickets)
    /// so canonical DAG commit can detect budget conflicts with exact precision.
    pub(super) fn commit_tracked(
        &mut self,
        ticket: BudgetTicket,
        start_growth: i64,
        peak_budget_delta: &mut Option<i64>,
    ) {
        match ticket.kind {
            ChargeKind::Exempt => {}
            ChargeKind::GrowthOnly(charge) => {
                self.growth += charge;
            }
            ChargeKind::BudgetChecked(charge) => {
                let peak = (self.growth - start_growth) + charge;
                *peak_budget_delta = Some(peak_budget_delta.map_or(peak, |cur| cur.max(peak)));
                self.growth += charge;
            }
        }
    }
}
