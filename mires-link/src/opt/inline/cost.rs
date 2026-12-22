//! Size-first and speed-first inlining cost model and budget tickets.

use std::sync::Arc;

use crate::item::JsName;
use crate::jir::repr::Func;

use super::eligibility::{callee_is_inline_leaf, callee_is_single_call_wrapper, Criterion};
use super::{
    is_speed_tiny_exempt, InlineDecline, Site, BUDGET_FLOOR, MIN_SITE_CHARGE,
    PROGRAM_BUDGET_DENOMINATOR, SIZE_CALLER_CAP, SPEED_BUDGET_FLOOR, SPEED_CALLER_CAP,
    SPEED_COLD_DIVERGING_CALLER_CAP, SPEED_HOT_LOOP_CALLER_CAP, SPEED_LOOP_CALLEE_FOOTPRINT,
    SPEED_MULTI_RET_LOOP_FOOTPRINT, SPEED_MULTI_RET_WRAPPER_FOOTPRINT,
    SPEED_REPR_SOLE_CALLEE_FOOTPRINT, SPEED_REPR_SOLE_CALLER_CAP, SPEED_SMALL_SOLE_CALLER_CAP,
};

/// Whether `callee` contains multiple natural loops (`>= 2` loop headers, covering both sibling
/// and nested loops). Single-loop helpers and 0-loop leaves return `false`.
pub(super) fn callee_is_multi_loop(callee: &Func) -> bool {
    if callee.blocks.len() < 2 {
        return false;
    }
    let cfg = crate::opt::cfg::Cfg::of(callee);
    let mut loop_headers = 0usize;
    for &header in &cfg.doms.rpo {
        if cfg
            .reachable_preds(header)
            .any(|pred| cfg.doms.dominates(header, pred))
        {
            loop_headers += 1;
            if loop_headers >= 2 {
                return true;
            }
        }
    }
    false
}

/// Whether a callee qualifies for the speed-first hot-loop exemption (standard leaf up to
/// `SPEED_LOOP_CALLEE_FOOTPRINT`, or a multi-return spill-avoiding leaf/wrapper).
pub(super) fn is_speed_hot_loop_callee(
    callee_func: &Func,
    callee_bytes: u64,
    callee_has_multi_ret: bool,
    conditional_in_loop: bool,
) -> bool {
    if conditional_in_loop && callee_is_multi_loop(callee_func) {
        return false;
    }
    let callee_is_leaf = callee_is_inline_leaf(callee_func);
    (callee_is_leaf && callee_bytes <= SPEED_LOOP_CALLEE_FOOTPRINT)
        || (callee_has_multi_ret
            && ((callee_is_leaf && callee_bytes <= SPEED_MULTI_RET_LOOP_FOOTPRINT)
                || (callee_is_single_call_wrapper(callee_func)
                    && callee_bytes <= SPEED_MULTI_RET_WRAPPER_FOOTPRINT)))
}

/// Non-looping, non-recursive caller growth cap under `ReleaseSpeed`, keeping straight-line cold
/// functions within V8 TurboFan's fast tier-up size range (~4.5 KiB) while preserving loop-nested,
/// recursive, `repr_sole_exempt`, shrinking, and tiny-delta (`<= 128 B`) inlines.
pub(super) const SPEED_NON_LOOP_GROWTH_CAP: u64 = 4_608;
pub(super) const SPEED_NON_LOOP_TINY_DELTA: i64 = 128;

const SPEED_SOLE_RECURSIVE_FOOTPRINT: u64 = 1_024;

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
    /// Per-run `MIRES_O_DEBUG_FUNC` filter captured once in [`CostModel::new`].
    pub(super) debug_func_filter: Option<Arc<str>>,
}

/// Compact bitflags capturing call-site, caller, and callee properties shared across
/// [`SiteCapQuery`], [`SpeedExemptQuery`], [`SiteCostInput`], and worker batch summaries.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(super) struct SiteFlags(u16);

impl SiteFlags {
    pub(super) const IS_SOLE: u16 = 1 << 0;
    pub(super) const CALLER_RECURSIVE: u16 = 1 << 1;
    pub(super) const IN_LOOP: u16 = 1 << 2;
    pub(super) const CONDITIONAL_IN_LOOP: u16 = 1 << 3;
    pub(super) const HAS_TRACK_CALLER: u16 = 1 << 4;
    pub(super) const TRIVIAL_LEAF: u16 = 1 << 5;
    pub(super) const ITERATOR_STEP: u16 = 1 << 6;
    pub(super) const REPR_SOLE_EXEMPT: u16 = 1 << 7;
    pub(super) const COLD_DIVERGING: u16 = 1 << 8;
    pub(super) const CALLEE_HAS_MULTI_RET: u16 = 1 << 9;

    #[inline]
    pub(super) const fn has(self, flag: u16) -> bool {
        (self.0 & flag) != 0
    }

    #[inline]
    pub(super) const fn with_if(self, flag: u16, cond: bool) -> Self {
        if cond {
            Self(self.0 | flag)
        } else {
            Self(self.0 & !flag)
        }
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn set(&mut self, flag: u16, cond: bool) {
        *self = self.with_if(flag, cond);
    }
}

pub(super) struct SiteCostInput<'a> {
    pub(super) caller: &'a JsName,
    pub(super) site: &'a Site,
    pub(super) criterion: Criterion,
    pub(super) flags: SiteFlags,
    pub(super) limit: u64,
    pub(super) bytes: u64,
    pub(super) after: u64,
    pub(super) callee_bytes: u64,
    pub(super) removed: u64,
    pub(super) callee_func: &'a Func,
}

pub(super) struct SpeedExemptQuery<'a> {
    pub(super) callee_func: &'a Func,
    pub(super) callee_bytes: u64,
    pub(super) caller_bytes: u64,
    pub(super) flags: SiteFlags,
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(super) struct SpeedExemptFacts(u8);

impl SpeedExemptFacts {
    pub(super) const SPEED_TINY_EXEMPT: u8 = 1 << 0;
    pub(super) const SPEED_TINY_LEAF: u8 = 1 << 1;
    pub(super) const SPEED_SOLE_LOOP: u8 = 1 << 2;
    pub(super) const REPR_SOLE_EXEMPT: u8 = 1 << 3;
    pub(super) const SPEED_BUDGET_FREE: u8 = 1 << 4;

    #[inline]
    pub(super) const fn has(self, flag: u8) -> bool {
        (self.0 & flag) != 0
    }

    #[inline]
    const fn with_if(self, flag: u8, cond: bool) -> Self {
        if cond {
            Self(self.0 | flag)
        } else {
            self
        }
    }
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
            debug_func_filter: crate::env::read_knob(crate::env::EnvKnob::ODebugFunc)
                .map(Arc::<str>::from),
        }
    }

    pub(super) const fn is_speed(&self) -> bool {
        self.policy.is_speed()
    }

    /// True under `SpeedFirst` once `growth` has strictly exceeded `budget` (e.g. via
    /// `GrowthOnly` hot-loop inlines), guaranteeing every non-exempt `charge >= 0` site will fail
    /// the program-budget gate regardless of post-clean byte count.
    pub(super) const fn speed_budget_exceeded(&self) -> bool {
        self.is_speed() && self.growth > self.budget as i64
    }

    pub(super) fn speed_exempt_facts(&self, q: &SpeedExemptQuery<'_>) -> SpeedExemptFacts {
        if !self.is_speed() {
            return SpeedExemptFacts::default();
        }
        let f = q.flags;
        let in_loop = f.has(SiteFlags::IN_LOOP);
        let conditional_in_loop = f.has(SiteFlags::CONDITIONAL_IN_LOOP);
        let is_sole = f.has(SiteFlags::IS_SOLE);
        let callee_is_leaf = callee_is_inline_leaf(q.callee_func);
        let cold_branch_multi_loop =
            in_loop && conditional_in_loop && callee_is_multi_loop(q.callee_func);
        let speed_tiny_exempt = is_speed_tiny_exempt(
            q.callee_func,
            q.callee_bytes,
            f.has(SiteFlags::TRIVIAL_LEAF),
        );
        let speed_hot_loop = in_loop
            && !cold_branch_multi_loop
            && is_speed_hot_loop_callee(
                q.callee_func,
                q.callee_bytes,
                f.has(SiteFlags::CALLEE_HAS_MULTI_RET),
                conditional_in_loop,
            );
        let speed_tiny_leaf = speed_tiny_exempt
            || (callee_is_leaf
                && (q.callee_bytes <= 180
                    || ((q.callee_func.sig.abi.inline.wants_inline()
                        || f.has(SiteFlags::HAS_TRACK_CALLER))
                        && q.callee_bytes <= 384)));
        let speed_sole_loop = is_sole
            && ((in_loop
                && !cold_branch_multi_loop
                && q.callee_bytes <= SPEED_LOOP_CALLEE_FOOTPRINT)
                || (f.has(SiteFlags::CALLER_RECURSIVE)
                    && q.callee_bytes <= SPEED_SOLE_RECURSIVE_FOOTPRINT));
        let repr_sole_exempt = f.has(SiteFlags::REPR_SOLE_EXEMPT)
            && is_sole
            && q.callee_bytes <= SPEED_REPR_SOLE_CALLEE_FOOTPRINT
            && q.caller_bytes <= SPEED_REPR_SOLE_CALLER_CAP;
        let speed_budget_free =
            speed_hot_loop || speed_tiny_leaf || speed_sole_loop || repr_sole_exempt;
        SpeedExemptFacts::default()
            .with_if(SpeedExemptFacts::SPEED_TINY_EXEMPT, speed_tiny_exempt)
            .with_if(SpeedExemptFacts::SPEED_TINY_LEAF, speed_tiny_leaf)
            .with_if(SpeedExemptFacts::SPEED_SOLE_LOOP, speed_sole_loop)
            .with_if(SpeedExemptFacts::REPR_SOLE_EXEMPT, repr_sole_exempt)
            .with_if(SpeedExemptFacts::SPEED_BUDGET_FREE, speed_budget_free)
    }

    pub(super) fn caller_limit(&self, entry_bytes: u64) -> u64 {
        match self.policy {
            CostPolicy::SpeedFirst => entry_bytes.saturating_mul(2).clamp(4_096, SPEED_CALLER_CAP),
            CostPolicy::SizeFirst => entry_bytes.saturating_mul(2).min(SIZE_CALLER_CAP),
        }
    }

    /// Caller size ceiling for net-non-growing (`net <= 0`) shrinking inlines.
    ///
    /// Matches `SizeFirst`'s `SIZE_CALLER_CAP` so single-pass `SpeedFirst` (ThinLTO) can shrink
    /// large callers in `(SPEED_CALLER_CAP..=SIZE_CALLER_CAP]` via sole-caller and
    /// `after <= before` helpers without relaxing `SPEED_CALLER_CAP` for growing inlines.
    pub(super) fn shrink_caller_limit(base_limit: u64, current_bytes: u64, is_sole: bool) -> u64 {
        let size_mode_limit = current_bytes.saturating_mul(2).min(SIZE_CALLER_CAP);
        if is_sole {
            base_limit.max(SPEED_CALLER_CAP).max(size_mode_limit)
        } else {
            base_limit.max(size_mode_limit)
        }
    }

    pub(super) fn evaluate_site(
        &self,
        input: &SiteCostInput<'_>,
    ) -> Result<BudgetTicket, InlineDecline> {
        let speed = self.is_speed();
        let f = input.flags;
        let is_sole = f.has(SiteFlags::IS_SOLE);
        let caller_recursive = f.has(SiteFlags::CALLER_RECURSIVE);
        let in_loop = f.has(SiteFlags::IN_LOOP);
        let conditional_in_loop = f.has(SiteFlags::CONDITIONAL_IN_LOOP);
        let trivial_leaf = f.has(SiteFlags::TRIVIAL_LEAF);
        if speed
            && f.has(SiteFlags::COLD_DIVERGING)
            && input.bytes > SPEED_COLD_DIVERGING_CALLER_CAP
        {
            return Err(InlineDecline::CostRejected);
        }
        let delta = input.after as i64 - input.bytes as i64;
        let net = delta.saturating_sub(input.removed.min(i64::MAX as u64) as i64);
        if speed
            && in_loop
            && conditional_in_loop
            && callee_is_multi_loop(input.callee_func)
            && input.callee_bytes > SPEED_LOOP_CALLEE_FOOTPRINT
        {
            return Err(InlineDecline::CostRejected);
        }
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
            && trivial_leaf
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
        if self
            .debug_func_filter
            .as_deref()
            .is_some_and(|filter| input.caller.as_str().contains(filter))
        {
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
            && f.has(SiteFlags::ITERATOR_STEP)
            && input.callee_bytes <= 560
            && input.after <= input.bytes.saturating_add(360);
        // Under speed-first mode, never let earlier cold callees starve tiny leaf helpers
        // called inside loops (e.g., `Word::add` inside SHA-512's 80-round compression loop,
        // `Range::into_iter`, `Ord::min`, `Vec::len`, `Vec::index`, `compare$closure_1`).
        let facts = self.speed_exempt_facts(&SpeedExemptQuery {
            callee_func: input.callee_func,
            callee_bytes: input.callee_bytes,
            caller_bytes: input.bytes,
            flags: f.with_if(SiteFlags::HAS_TRACK_CALLER, input.site.has_track_caller),
        });
        let speed_tiny_exempt = facts.has(SpeedExemptFacts::SPEED_TINY_EXEMPT);
        let speed_tiny_leaf = facts.has(SpeedExemptFacts::SPEED_TINY_LEAF);
        let speed_sole_loop = facts.has(SpeedExemptFacts::SPEED_SOLE_LOOP);
        let repr_sole_exempt = facts.has(SpeedExemptFacts::REPR_SOLE_EXEMPT);
        let speed_budget_free = facts.has(SpeedExemptFacts::SPEED_BUDGET_FREE);
        // Inlining a `#[track_caller]` callee substitutes a `{filename,line,col}` literal
        // (~70-96 B pre-hoist) before `hoist_consts` shrinks it, and inlining a sole-caller,
        // loop-virtualizable, or tiny leaf helper into a large caller may add temporary
        // local-renaming / `try/catch` scaffolding before downstream cleanup.
        // Account for that pre-cleanup slack under `ReleaseSpeed`.
        let effective_callee_bytes = if speed_sole_loop || repr_sole_exempt {
            input.callee_bytes.saturating_add(256)
        } else if speed
            && (input.site.has_track_caller
                || is_sole
                || speed_tiny_leaf
                || matches!(input.criterion, Criterion::LoopVirtualizable))
        {
            input.callee_bytes.saturating_add(96)
        } else {
            input.callee_bytes
        };

        let cold_branch_multi_loop =
            in_loop && conditional_in_loop && callee_is_multi_loop(input.callee_func);
        let small_sole_exempt = speed
            && is_sole
            && !cold_branch_multi_loop
            && (in_loop
                || caller_recursive
                || delta <= SPEED_NON_LOOP_TINY_DELTA
                || input.after <= SPEED_NON_LOOP_GROWTH_CAP)
            && input.callee_bytes <= 512
            && input.bytes <= SPEED_SMALL_SOLE_CALLER_CAP;
        let small_inline_always_sole_shrink = is_sole
            && net <= 0
            && input.callee_func.sig.abi.inline.is_always()
            && delta <= 512
            && input.after <= SPEED_CALLER_CAP;
        let non_loop_growth_capped = speed
            && !in_loop
            && !caller_recursive
            && !repr_sole_exempt
            && !small_inline_always_sole_shrink
            && delta > SPEED_NON_LOOP_TINY_DELTA
            && input.after > SPEED_NON_LOOP_GROWTH_CAP;
        let shrink_cap = if speed && net <= 0 && (is_sole || input.after <= input.bytes) {
            Self::shrink_caller_limit(input.limit, input.bytes, is_sole)
        } else {
            0
        };
        let size_limit = if speed_tiny_exempt || small_sole_exempt || repr_sole_exempt {
            input
                .limit
                .max(SPEED_HOT_LOOP_CALLER_CAP)
                .max(input.bytes.saturating_add(effective_callee_bytes))
        } else if speed_budget_free {
            input.limit.max(SPEED_HOT_LOOP_CALLER_CAP).max(shrink_cap)
        } else if net <= 0 && (is_sole || input.after <= input.bytes) {
            if speed {
                shrink_cap
            } else if trivial_leaf && input.after <= input.bytes {
                input.limit.max(input.bytes)
            } else if is_sole {
                input.limit.max(16_384)
            } else {
                input.limit
            }
        } else if speed
            && is_sole
            && !cold_branch_multi_loop
            && input.callee_bytes <= SPEED_LOOP_CALLEE_FOOTPRINT
        {
            input.limit.max(SPEED_CALLER_CAP)
        } else {
            input.limit
        };
        if non_loop_growth_capped
            || input.after > size_limit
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::jir::origin::OriginId;
    use crate::jir::repr::{FuncBuilder, RBlockId, RTerm};
    use crate::jir::semantic::{AbiSignature, DefinitionId, InlineHint, ItemId, Signature, TypeId};

    fn dummy_leaf_func() -> Func {
        let ty = TypeId(1);
        let item = ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 901,
            },
            instantiation: 0,
        };
        let sig = Signature {
            abi: AbiSignature {
                parameters: 1,
                spread: None,
                caller_location: false,
                inline: InlineHint::None,
            },
            arguments: vec![ty],
            result: ty,
        };
        let mut b = FuncBuilder::new(item, sig);
        let p = b.param(ty, OriginId(0));
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(p)));
        b.finish()
    }

    #[test]
    fn speed_non_looping_caller_caps_non_tiny_growth_while_preserving_loops_and_tiny_deltas() {
        let callee_func = dummy_leaf_func();
        let caller = JsName::new("run_once".to_owned());
        let site = Site {
            block: RBlockId(0),
            op: 0,
            callee: JsName::new("cold_branch".to_owned()),
            has_track_caller: false,
            host_boundary: false,
        };
        let speed_cost = CostModel::new(CostPolicy::SpeedFirst, 100_000);
        let size_cost = CostModel::new(CostPolicy::SizeFirst, 100_000);

        let mk = |cost: &CostModel,
                  bytes: u64,
                  after: u64,
                  callee_bytes: u64,
                  in_loop: bool,
                  caller_recursive: bool,
                  repr_sole_exempt: bool| SiteCostInput {
            caller: &caller,
            site: &site,
            criterion: Criterion::SoleCaller,
            flags: SiteFlags::default()
                .with_if(SiteFlags::IS_SOLE, true)
                .with_if(SiteFlags::CALLER_RECURSIVE, caller_recursive)
                .with_if(SiteFlags::IN_LOOP, in_loop)
                .with_if(SiteFlags::REPR_SOLE_EXEMPT, repr_sole_exempt),
            limit: cost.caller_limit(bytes),
            bytes,
            after,
            callee_bytes,
            removed: callee_bytes,
            callee_func: &callee_func,
        };

        // 1. Non-looping caller at 4,025 B rejects +600 B cold-branch bloat (4,625 B > 4,608 B),
        //    even when `is_sole && callee_bytes <= 512` (would otherwise hit `small_sole_exempt`).
        assert_eq!(
            speed_cost
                .evaluate_site(&mk(&speed_cost, 4_025, 4_625, 512, false, false, false))
                .err(),
            Some(InlineDecline::CostRejected)
        );
        // 2. Non-looping caller still allows tiny-delta (<= 128 B) and size-shrinking (delta <= 0)
        //    inlines above 4,608 B.
        assert!(speed_cost
            .evaluate_site(&mk(&speed_cost, 4_600, 4_728, 300, false, false, false))
            .is_ok());
        assert!(speed_cost
            .evaluate_site(&mk(&speed_cost, 5_000, 4_950, 300, false, false, false))
            .is_ok());
        // 3. Non-looping caller staying <= 4,608 B still accepts SpeedFirst growth.
        assert!(speed_cost
            .evaluate_site(&mk(&speed_cost, 3_800, 4_300, 500, false, false, false))
            .is_ok());
        // 4. Loop-nested site, recursive caller, and `repr_sole_exempt` stay fully aggressive.
        assert!(speed_cost
            .evaluate_site(&mk(&speed_cost, 4_025, 4_625, 600, true, false, false))
            .is_ok());
        assert!(speed_cost
            .evaluate_site(&mk(&speed_cost, 4_025, 4_625, 600, false, true, false))
            .is_ok());
        assert!(speed_cost
            .evaluate_site(&mk(&speed_cost, 60_000, 60_600, 600, false, false, true))
            .is_ok());
        // 5. SizeFirst is unaffected for net <= 0 sole-caller compression.
        assert!(size_cost
            .evaluate_site(&mk(&size_cost, 4_025, 4_600, 600, false, false, false))
            .is_ok());
    }

    fn func_with_natural_loops(loop_count: usize) -> Func {
        use crate::jir::repr::{BlockTarget, SwitchCase};
        let ty = TypeId(1);
        let item = ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 910 + loop_count as u64,
            },
            instantiation: 0,
        };
        let sig = Signature {
            abi: AbiSignature {
                parameters: 1,
                spread: None,
                caller_location: false,
                inline: InlineHint::None,
            },
            arguments: vec![ty],
            result: ty,
        };
        let mut b = FuncBuilder::new(item, sig);
        let p = b.param(ty, OriginId(0));
        let mut cur = FuncBuilder::ENTRY;
        for _ in 0..loop_count {
            let hdr = b.block();
            let body = b.block();
            let next = b.block();
            b.terminate(cur, RTerm::Goto(BlockTarget::bare(hdr)));
            b.terminate(
                hdr,
                RTerm::Switch {
                    scrut: p,
                    scrut_ty: ty,
                    cases: vec![SwitchCase::bare(0, next)],
                    default: BlockTarget::bare(body),
                },
            );
            b.terminate(body, RTerm::Goto(BlockTarget::bare(hdr)));
            cur = next;
        }
        b.terminate(cur, RTerm::Return(Some(p)));
        b.finish()
    }

    #[test]
    fn cold_branch_multi_loop_callee_loses_speed_loop_exemptions_only_in_conditional_loop_branch() {
        use super::super::sites::is_conditional_loop_block;
        use crate::jir::repr::{BlockTarget, SwitchCase};

        let zero_loop = dummy_leaf_func();
        let one_loop = func_with_natural_loops(1);
        let two_loop = func_with_natural_loops(2);
        assert!(!callee_is_multi_loop(&zero_loop));
        assert!(!callee_is_multi_loop(&one_loop));
        assert!(callee_is_multi_loop(&two_loop));

        // Build an outer loop with an unconditional body block and a conditional branch block.
        let ty = TypeId(1);
        let caller_item = ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 920,
            },
            instantiation: 0,
        };
        let sig = Signature {
            abi: AbiSignature {
                parameters: 1,
                spread: None,
                caller_location: false,
                inline: InlineHint::None,
            },
            arguments: vec![ty],
            result: ty,
        };
        let mut cb = FuncBuilder::new(caller_item, sig);
        let p = cb.param(ty, OriginId(0));
        let hdr = cb.block();
        let uncond_body = cb.block();
        let cold_branch = cb.block();
        let latch = cb.block();
        let exit = cb.block();
        cb.terminate(FuncBuilder::ENTRY, RTerm::Goto(BlockTarget::bare(hdr)));
        cb.terminate(
            hdr,
            RTerm::Switch {
                scrut: p,
                scrut_ty: ty,
                cases: vec![SwitchCase::bare(0, exit)],
                default: BlockTarget::bare(uncond_body),
            },
        );
        cb.terminate(
            uncond_body,
            RTerm::Switch {
                scrut: p,
                scrut_ty: ty,
                cases: vec![SwitchCase::bare(1, cold_branch)],
                default: BlockTarget::bare(latch),
            },
        );
        cb.terminate(cold_branch, RTerm::Goto(BlockTarget::bare(latch)));
        cb.terminate(latch, RTerm::Goto(BlockTarget::bare(hdr)));
        cb.terminate(exit, RTerm::Return(Some(p)));
        let caller_func = cb.finish();

        assert!(!is_conditional_loop_block(&caller_func, FuncBuilder::ENTRY));
        assert!(!is_conditional_loop_block(&caller_func, hdr));
        assert!(!is_conditional_loop_block(&caller_func, uncond_body));
        assert!(is_conditional_loop_block(&caller_func, cold_branch));
        assert!(!is_conditional_loop_block(&caller_func, latch));
        assert!(!is_conditional_loop_block(&caller_func, exit));

        let speed_cost = CostModel::new(CostPolicy::SpeedFirst, 100_000);
        let query = |callee_func: &Func, conditional_in_loop: bool| {
            speed_cost.speed_exempt_facts(&SpeedExemptQuery {
                callee_func,
                callee_bytes: 500,
                caller_bytes: 17_000,
                flags: SiteFlags::default()
                    .with_if(SiteFlags::IS_SOLE, true)
                    .with_if(SiteFlags::IN_LOOP, true)
                    .with_if(SiteFlags::CONDITIONAL_IN_LOOP, conditional_in_loop),
            })
        };

        // Multi-loop callee in conditional branch loses `speed_sole_loop` and `speed_budget_free`.
        let cold_multi = query(&two_loop, true);
        assert!(!cold_multi.has(SpeedExemptFacts::SPEED_SOLE_LOOP));
        assert!(!cold_multi.has(SpeedExemptFacts::SPEED_BUDGET_FREE));
        assert!(!is_speed_hot_loop_callee(&two_loop, 500, false, true));

        // Same multi-loop callee in unconditional loop body keeps full exemptions.
        let hot_multi = query(&two_loop, false);
        assert!(hot_multi.has(SpeedExemptFacts::SPEED_SOLE_LOOP));
        assert!(hot_multi.has(SpeedExemptFacts::SPEED_BUDGET_FREE));
        assert!(is_speed_hot_loop_callee(&two_loop, 500, false, false));

        // Single-loop and leaf helpers in a conditional branch keep full exemptions.
        for simple in [&zero_loop, &one_loop] {
            let facts = query(simple, true);
            assert!(facts.has(SpeedExemptFacts::SPEED_SOLE_LOOP));
            assert!(facts.has(SpeedExemptFacts::SPEED_BUDGET_FREE));
            assert!(is_speed_hot_loop_callee(simple, 500, false, true));
        }

        // `evaluate_site` rejects growing a caller past `SPEED_CALLER_CAP` for a conditional-branch
        // multi-loop sole callee (`small_sole_exempt` suppressed too), while accepting unconditional.
        let caller_name = JsName::new("dflt_like".to_owned());
        let site = Site {
            block: cold_branch,
            op: 0,
            callee: JsName::new("huff_multi_loop".to_owned()),
            has_track_caller: false,
            host_boundary: false,
        };
        let mk_input = |conditional_in_loop: bool| SiteCostInput {
            caller: &caller_name,
            site: &site,
            criterion: Criterion::SoleCaller,
            flags: SiteFlags::default()
                .with_if(SiteFlags::IS_SOLE, true)
                .with_if(SiteFlags::IN_LOOP, true)
                .with_if(SiteFlags::CONDITIONAL_IN_LOOP, conditional_in_loop),
            limit: speed_cost.caller_limit(17_000),
            bytes: 17_000,
            after: 17_500,
            callee_bytes: 500,
            removed: 0,
            callee_func: &two_loop,
        };
        assert_eq!(
            speed_cost.evaluate_site(&mk_input(true)).err(),
            Some(InlineDecline::CostRejected)
        );
        assert!(speed_cost.evaluate_site(&mk_input(false)).is_ok());
    }
}
