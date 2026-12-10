//! Aggregates that are built only to be taken apart again.
//!
//! A value in this model is a JavaScript object or array, so a Rust value that is copied, or
//! handed to an operation that reads it field by field, costs an allocation. Where the source of
//! such a copy is a literal the emitter *just* built, the aggregate never has to exist: the copy
//! of a fresh literal is that literal, and an operation that reads a fresh literal's elements in
//! order can read the element expressions instead.
//!
//! A local the emitter fills with a literal and then only ever reads one field of at a time is the
//! same story spread over a function: `split_locals` gives each field a local of its own, and the
//! object is never built.
//!
//! The rewrites are exact by construction rather than by analysis. A literal is a fresh value that
//! nothing else can hold, so copying it is unobservable; substituting an argument for a parameter
//! each of whose uses is one indexed read, visited in the order JavaScript evaluates them,
//! evaluates every element exactly once in the order the array literal would have; and one local
//! per field holds the same values under the same conditions as the object it replaces. On the JIR
//! path, a direct alias of a dominating SSA definition can read that stable compiler slot directly.
//!
//! The pass runs on the item's finished declaration, like [`crate::optimizer`], and only when
//! optimization is enabled.

mod alias;
mod analyze;
mod box_sink;
mod pod_slot;
mod rewrite;

#[cfg(test)]
mod tests;

use std::ops::ControlFlow;

use crate::jsast::{
    self, try_walk_expr, try_walk_stmt, ArgOrElem, ArrowBody, AssignTarget, Expr, Stmt, TryVisit,
};
use rcgjs_object::opts::{EcmaTarget, OptimizerMode};

use self::alias::{
    forward_stable_aliases_in_place, rewrite_stmt_tracked, AliasPassOutcome, FreshAllocations,
};
use self::analyze::{TryCatchOpaqueCache, MAX_ARRAY_LEN};
use self::box_sink::sink_boxed_array_inits_in_place;
use self::pod_slot::{is_single_slot_array_init, scalarize_pod_init_slots_in_place};
use self::rewrite::{split_locals_in_place, SplitOutcome};

/// Runs the finished-AST rewrite for a JIR-lowered declaration with explicit speed-priority loop
/// allocation policy, reporting whether any iterative SROA round modified the AST.
///
/// JIR structuring can expose a product one layer at a time: splitting an iterator wrapper makes
/// its inner iterator a new local aggregate. The linker peels up to eight layers and forwards
/// compiler-local aliases whose source value is never replaced.
///
/// When `speed_priority` is `true` (`release-speed`), any round that strictly lowers `in_loop`
/// allocation count is accepted as long as compact size stays within `+512` bytes of the current
/// best, so eliminating one hot-loop allocation still wins even while other loop allocations
/// remain.
pub fn optimize_jir_for_speed_tracked(
    decl: Stmt,
    mode: OptimizerMode,
    target: EcmaTarget,
    speed_priority: bool,
) -> (Stmt, bool) {
    optimize_jir_with_mode(decl, mode, target, speed_priority, SroaMode::Full)
}

/// Fast single-round SROA variant for throwaway cost-pricing probes (`!final_lowering`): skips
/// expensive copy-component compact-size probes (`alias_compact_cost`) and runs at most one peel
/// round, while final emission still runs all 8 full rounds.
pub fn optimize_jir_for_probe_tracked(
    decl: Stmt,
    mode: OptimizerMode,
    target: EcmaTarget,
    speed_priority: bool,
) -> (Stmt, bool) {
    optimize_jir_with_mode(decl, mode, target, speed_priority, SroaMode::Probe)
}

/// Ultra-lightweight single-round SROA variant for throwaway inline-sizing probes: skips AST
/// snapshotting, `sroa_cost` pretty-printing, copy-component pricing, and boxed-array init
/// sinking, accepting single-round splits directly (capped at 4 lanes unless `speed_priority`).
pub fn optimize_jir_for_inline_probe_tracked(
    decl: Stmt,
    mode: OptimizerMode,
    target: EcmaTarget,
    speed_priority: bool,
) -> (Stmt, bool) {
    optimize_jir_with_mode(decl, mode, target, speed_priority, SroaMode::InlineProbe)
}

const INLINE_PROBE_MAX_SPLIT_LANES: usize = 4;

/// Execution policy for iterative JIR-AST SROA rounds.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum SroaMode {
    /// Final emission: peel up to 8 layers, price copy-component forwarding, and keep peeling
    /// past rejected intermediate rounds so deeper layers can still win.
    Full,
    /// Single-round cost-pricing probe: skip copy-component pricing, accept non-splitting
    /// simplifications directly, and stop on first rejection.
    Probe,
    /// Single-round inline-sizing probe: skip snapshotting, `sroa_cost` comparisons, and
    /// size-neutral boxed-array sinking; accept bounded single-round splits directly.
    InlineProbe,
}

impl SroaMode {
    const fn max_rounds(self) -> usize {
        match self {
            Self::Full => 8,
            Self::Probe | Self::InlineProbe => 1,
        }
    }

    const fn allow_copy_components(self) -> bool {
        matches!(self, Self::Full)
    }

    const fn accept_without_split_directly(self) -> bool {
        matches!(self, Self::Probe)
    }

    const fn accept_round_directly(self) -> bool {
        matches!(self, Self::InlineProbe)
    }

    const fn stop_on_reject(self) -> bool {
        matches!(self, Self::Probe | Self::InlineProbe)
    }

    const fn run_box_sink(self) -> bool {
        matches!(self, Self::Full | Self::Probe)
    }

    const fn max_split_lanes(self, speed_priority: bool) -> Option<usize> {
        match self {
            Self::InlineProbe if !speed_priority => Some(INLINE_PROBE_MAX_SPLIT_LANES),
            Self::Full | Self::Probe | Self::InlineProbe => None,
        }
    }
}

/// Lazy pre-round AST snapshot slot passed into the sub-passes of one SROA round.
///
/// Replaces `Option<&mut Option<Stmt>>`: avoids cloning the function declaration when no sub-pass
/// mutates it, and captures at most once before the first mutating sub-pass in a round.
pub(super) enum SnapshotSink {
    /// An earlier best AST is already saved in [`BestState::SavedBest`]; no snapshot is needed.
    Skip,
    /// `rewritten` is currently the best AST; capture a clone before the first mutation.
    Pending,
    /// Pre-round AST already captured by an earlier sub-pass in this round.
    Captured(Stmt),
}

impl SnapshotSink {
    pub(super) fn capture_fn(&mut self, name: &str, params: &[String], body: &[Stmt]) {
        if matches!(self, Self::Pending) {
            *self = Self::Captured(Stmt::FunctionDecl {
                name: name.to_owned(),
                params: params.to_vec(),
                body: body.to_vec(),
            });
        }
    }
}

/// Algebraic state of the best AST and cost baseline observed across iterative SROA rounds.
///
/// Makes uninitialized baselines, missing saved snapshots, and contradictory `best_is_rewritten`
/// flags unrepresentable.
enum BestState {
    /// No cost baseline has been measured yet; `rewritten` is the current best.
    Initial,
    /// `rewritten` itself is currently the best candidate with measured costs.
    CurrentBest { start: SroaCost, best: SroaCost },
    /// `rewritten` is the current best after a directly-accepted pure alias round; its cost is
    /// measured lazily from the pre-round snapshot only if a later round needs cost comparison.
    CurrentBestUnpriced { start: SroaCost },
    /// An earlier snapshot `decl` remains strictly better than the speculative `rewritten`.
    SavedBest {
        start: SroaCost,
        best: SroaCost,
        decl: Stmt,
    },
}

impl BestState {
    fn snapshot_sink(&self) -> SnapshotSink {
        match self {
            Self::Initial | Self::CurrentBest { .. } | Self::CurrentBestUnpriced { .. } => {
                SnapshotSink::Pending
            }
            Self::SavedBest { .. } => SnapshotSink::Skip,
        }
    }

    fn finish(self, rewritten: Stmt) -> Stmt {
        match self {
            Self::Initial | Self::CurrentBest { .. } | Self::CurrentBestUnpriced { .. } => {
                rewritten
            }
            Self::SavedBest { decl, .. } => decl,
        }
    }
}

fn is_better_sroa_cost(
    next: SroaCost,
    cur_best: SroaCost,
    start: SroaCost,
    speed_priority: bool,
) -> bool {
    if speed_priority {
        (next.in_loop < cur_best.in_loop && next.compact <= cur_best.compact.saturating_add(512))
            || (next.in_loop <= cur_best.in_loop && next.compact < cur_best.compact)
    } else {
        next.compact < cur_best.compact
            || (next.in_loop == 0
                && start.in_loop > 0
                && next.compact <= start.compact.saturating_add(256)
                && cur_best.in_loop > 0)
    }
}

pub(super) fn is_fixed_path(mut expr: &Expr) -> bool {
    loop {
        match expr {
            Expr::Ident(_) => return true,
            Expr::Member(object, _) => expr = object,
            _ => return false,
        }
    }
}

#[inline]
fn is_literal_rewrite_call(callee: &Expr, args: &[ArgOrElem]) -> bool {
    if args.is_empty() {
        matches!(
            callee,
            Expr::Member(receiver, name)
                if name == "slice" && matches!(receiver.as_ref(), Expr::Array(_))
        )
    } else if matches!(args, [ArgOrElem::Value(Expr::Array(_))]) {
        matches!(
            callee,
            Expr::Arrow(params, ArrowBody::Expr(_)) if params.len() == 1
        )
    } else {
        false
    }
}

#[inline]
pub(super) fn is_split_literal_rhs(expr: &Expr) -> bool {
    match expr {
        Expr::Object(_) => true,
        Expr::Array(elems) => {
            !elems.is_empty()
                && elems.len() <= MAX_ARRAY_LEN
                && !elems.iter().any(ArgOrElem::is_spread)
        }
        _ => false,
    }
}

#[inline]
fn is_pod_init_slot_call(callee: &Expr) -> bool {
    matches!(
        callee,
        Expr::Member(ns, method)
            if method == "pod_init_slot" && matches!(ns.as_ref(), Expr::Ident(rt) if rt == "__rt")
    )
}

fn stmt_has_literal_rewrite_candidate(stmt: &Stmt) -> bool {
    struct Scan;
    impl TryVisit for Scan {
        type Break = ();
        fn visit_expr(&mut self, expr: &Expr) -> ControlFlow<()> {
            if let Expr::Call(callee, args) = expr {
                if is_literal_rewrite_call(callee, args) {
                    return ControlFlow::Break(());
                }
            }
            try_walk_expr(self, expr)
        }
    }
    Scan.visit_stmt(stmt).is_break()
}

/// Exact zero-allocation structural pre-scan for all SROA sub-passes on a `Stmt::FunctionDecl`.
#[derive(Clone, Copy, Debug, Default)]
struct SroaPresence {
    has_uninit_local: bool,
    has_empty_array_init: bool,
    has_single_slot_array_init: bool,
    has_pod_init_slot: bool,
    has_try_catch: bool,
    has_literal_rewrite_cand: bool,
    has_alias_cand: bool,
    has_split_literal_assign: bool,
}

impl SroaPresence {
    fn scan_fn(params: &[String], body: &[Stmt]) -> Self {
        let mut p = Self::default();
        for stmt in body {
            match stmt {
                Stmt::Let(_, None) => p.has_uninit_local = true,
                Stmt::Let(n, Some(init)) => {
                    if !params.contains(n) {
                        if matches!(init, Expr::Array(xs) if xs.is_empty()) {
                            p.has_empty_array_init = true;
                            p.has_single_slot_array_init = true;
                        } else if is_single_slot_array_init(init) {
                            p.has_single_slot_array_init = true;
                        }
                    }
                }
                Stmt::Lets(decls) => {
                    for (n, init) in decls {
                        match init {
                            None => p.has_uninit_local = true,
                            Some(init) if !params.contains(n) => {
                                if matches!(init, Expr::Array(xs) if xs.is_empty()) {
                                    p.has_empty_array_init = true;
                                    p.has_single_slot_array_init = true;
                                } else if is_single_slot_array_init(init) {
                                    p.has_single_slot_array_init = true;
                                }
                            }
                            _ => {}
                        }
                    }
                }
                _ => {}
            }
        }

        struct Scan<'a>(&'a mut SroaPresence);

        impl Scan<'_> {
            #[inline]
            fn all_known(&self) -> bool {
                let p = &*self.0;
                p.has_try_catch
                    && p.has_literal_rewrite_cand
                    && (!p.has_uninit_local
                        || (p.has_alias_cand
                            && p.has_split_literal_assign
                            && (!p.has_single_slot_array_init || p.has_pod_init_slot)))
            }
        }

        impl TryVisit for Scan<'_> {
            type Break = ();

            fn visit_stmt(&mut self, stmt: &Stmt) -> ControlFlow<()> {
                match stmt {
                    Stmt::TryCatch { .. } => {
                        self.0.has_try_catch = true;
                        if self.all_known() {
                            return ControlFlow::Break(());
                        }
                    }
                    Stmt::Let(_, Some(init)) | Stmt::Const(_, init)
                        if self.0.has_uninit_local
                            && !self.0.has_alias_cand
                            && is_fixed_path(init) =>
                    {
                        self.0.has_alias_cand = true;
                        if self.all_known() {
                            return ControlFlow::Break(());
                        }
                    }
                    Stmt::Lets(decls)
                        if self.0.has_uninit_local
                            && !self.0.has_alias_cand
                            && decls
                                .iter()
                                .any(|(_, init)| init.as_ref().is_some_and(is_fixed_path)) =>
                    {
                        self.0.has_alias_cand = true;
                        if self.all_known() {
                            return ControlFlow::Break(());
                        }
                    }
                    _ => {}
                }
                try_walk_stmt(self, stmt)
            }

            fn visit_expr(&mut self, expr: &Expr) -> ControlFlow<()> {
                match expr {
                    Expr::Assign(AssignTarget::Ident(_), rhs) if self.0.has_uninit_local => {
                        if !self.0.has_alias_cand && is_fixed_path(rhs) {
                            self.0.has_alias_cand = true;
                        }
                        if !self.0.has_split_literal_assign && is_split_literal_rhs(rhs) {
                            self.0.has_split_literal_assign = true;
                        }
                        if self.all_known() {
                            return ControlFlow::Break(());
                        }
                    }
                    Expr::Call(callee, args) => {
                        if !self.0.has_literal_rewrite_cand && is_literal_rewrite_call(callee, args)
                        {
                            self.0.has_literal_rewrite_cand = true;
                        }
                        if self.0.has_uninit_local
                            && self.0.has_single_slot_array_init
                            && !self.0.has_pod_init_slot
                            && is_pod_init_slot_call(callee)
                        {
                            self.0.has_pod_init_slot = true;
                        }
                        if self.all_known() {
                            return ControlFlow::Break(());
                        }
                    }
                    _ => {}
                }
                try_walk_expr(self, expr)
            }
        }

        let _ = Scan(&mut p).visit_stmts(body);
        p
    }

    #[cfg(test)]
    const fn has_any_candidate(self) -> bool {
        self.has_literal_rewrite_cand
            || self.has_empty_array_init
            || (self.has_uninit_local
                && (self.has_alias_cand
                    || self.has_split_literal_assign
                    || (self.has_single_slot_array_init && self.has_pod_init_slot)))
    }
}

#[cfg(test)]
fn has_sroa_candidates(body: &[Stmt]) -> bool {
    SroaPresence::scan_fn(&[], body).has_any_candidate()
}

fn optimize_jir_with_mode(
    decl: Stmt,
    mode: OptimizerMode,
    target: EcmaTarget,
    speed_priority: bool,
    sroa_mode: SroaMode,
) -> (Stmt, bool) {
    if mode == OptimizerMode::Off {
        return (decl, false);
    }

    let presence = match &decl {
        Stmt::FunctionDecl { params, body, .. } => SroaPresence::scan_fn(params, body),
        other => {
            if !stmt_has_literal_rewrite_candidate(other) {
                return (decl, false);
            }
            return (rewrite_stmt_tracked(decl).0, false);
        }
    };

    let mut may_pod = presence.has_uninit_local
        && presence.has_single_slot_array_init
        && presence.has_pod_init_slot;
    let mut may_alias = presence.has_uninit_local && presence.has_alias_cand;
    let mut may_split = presence.has_uninit_local && presence.has_split_literal_assign;
    let mut may_box_sink = sroa_mode.run_box_sink() && presence.has_empty_array_init;

    if !presence.has_literal_rewrite_cand && !may_pod && !may_alias && !may_split && !may_box_sink {
        return (decl, false);
    }

    let (mut rewritten, lit_changed) = if presence.has_literal_rewrite_cand {
        rewrite_stmt_tracked(decl)
    } else {
        (decl, false)
    };
    if lit_changed {
        if presence.has_uninit_local {
            may_alias = true;
            may_split = true;
            if presence.has_pod_init_slot {
                may_pod = true;
            }
        }
        if sroa_mode.run_box_sink() {
            may_box_sink = true;
        }
    }

    let mut try_cache = TryCatchOpaqueCache::from_has_try_catch(presence.has_try_catch);
    let mut best = BestState::Initial;
    let mut cur_in_loop: Option<u64> = None;
    let mut any_accepted = false;
    let max_split_lanes = sroa_mode.max_split_lanes(speed_priority);
    if may_pod || may_alias || may_split {
        let mut consecutive_rejects = 0u8;
        for _ in 0..sroa_mode.max_rounds() {
            if !may_pod && !may_alias && !may_split {
                break;
            }
            let guaranteed_direct_accept = sroa_mode.accept_round_directly()
                || (!may_pod && !may_split && !matches!(best, BestState::SavedBest { .. }));
            let mut snapshot = if guaranteed_direct_accept {
                SnapshotSink::Skip
            } else {
                best.snapshot_sink()
            };
            let pod_changed = if may_pod {
                scalarize_pod_init_slots_in_place(&mut rewritten, &mut try_cache, &mut snapshot)
            } else {
                false
            };
            if pod_changed {
                try_cache.invalidate();
                may_alias = true;
                may_split = true;
            }
            let alias_outcome = if may_alias {
                forward_stable_aliases_in_place(
                    &mut rewritten,
                    sroa_mode.allow_copy_components(),
                    &mut try_cache,
                    &mut snapshot,
                )
            } else {
                AliasPassOutcome::UNCHANGED
            };
            let alias_changed = alias_outcome.changed;
            if alias_changed {
                try_cache.invalidate();
            }
            let split_outcome = if !may_split || alias_outcome.known_no_split {
                SplitOutcome::UNCHANGED
            } else {
                let outcome = split_locals_in_place(
                    &mut rewritten,
                    true,
                    max_split_lanes,
                    &mut try_cache,
                    &mut snapshot,
                );
                if outcome.changed {
                    try_cache.invalidate();
                }
                outcome
            };
            let split_changed = split_outcome.changed;
            if !pod_changed && !alias_changed && !split_changed {
                break;
            }
            // Narrow next-round triggers based on what actually changed this round.
            may_pod = pod_changed || (may_pod && alias_changed);
            may_split = if split_changed {
                split_outcome.may_split_again
            } else {
                pod_changed || (may_split && alias_outcome.may_retrigger)
            };
            may_alias = split_changed || pod_changed || alias_outcome.may_retrigger;

            // In inline-probe mode accept bounded single-round rewrites directly without snapshotting
            // or two full JS pretty-prints (`sroa_cost`). In cost-trial probe mode without
            // `split_locals`, `pod_init_slot` and direct alias forwarding strictly simplify/shrink.
            if sroa_mode.accept_round_directly()
                || (sroa_mode.accept_without_split_directly() && !split_changed)
            {
                any_accepted = true;
                break;
            }
            let alias_only = !pod_changed && !split_changed;
            // Pure alias forwarding (`!pod_changed && !split_changed`) on an already-accepted AST
            // only drops single-write ident aliases or copy components that already passed analytic
            // compact-length pricing; accept directly without two full-AST `sroa_cost` scans.
            if alias_only && !matches!(best, BestState::SavedBest { .. }) {
                any_accepted = true;
                consecutive_rejects = 0;
                best = match best {
                    BestState::Initial => BestState::Initial,
                    BestState::CurrentBest { start, .. }
                    | BestState::CurrentBestUnpriced { start } => {
                        BestState::CurrentBestUnpriced { start }
                    }
                    BestState::SavedBest { .. } => unreachable!("excluded above"),
                };
                continue;
            }
            let (start_cost, cur_best_cost, saved_decl) = match (best, snapshot) {
                (BestState::Initial, SnapshotSink::Captured(prev)) => {
                    let prev_in_loop = FreshAllocations::of(&prev).in_loop;
                    cur_in_loop = Some(prev_in_loop);
                    let cost = SroaCost {
                        compact: sroa_compact_len_ref(&prev, target),
                        in_loop: prev_in_loop,
                    };
                    (cost, cost, prev)
                }
                (BestState::CurrentBest { start, best }, SnapshotSink::Captured(prev)) => {
                    (start, best, prev)
                }
                (BestState::CurrentBestUnpriced { start }, SnapshotSink::Captured(prev)) => {
                    let prev_in_loop =
                        cur_in_loop.unwrap_or_else(|| FreshAllocations::of(&prev).in_loop);
                    cur_in_loop = Some(prev_in_loop);
                    let cost = SroaCost {
                        compact: sroa_compact_len_ref(&prev, target),
                        in_loop: prev_in_loop,
                    };
                    (start, cost, prev)
                }
                (BestState::SavedBest { start, best, decl }, _) => (start, best, decl),
                (state, _) => {
                    best = state;
                    break;
                }
            };
            // Pure alias forwarding never adds or removes allocation expressions or loops.
            let next_in_loop = if alias_only {
                cur_in_loop.unwrap_or_else(|| FreshAllocations::of(&rewritten).in_loop)
            } else {
                FreshAllocations::of(&rewritten).in_loop
            };
            cur_in_loop = Some(next_in_loop);
            let next_cost = SroaCost {
                compact: sroa_compact_len_ref(&rewritten, target),
                in_loop: next_in_loop,
            };
            if is_better_sroa_cost(next_cost, cur_best_cost, start_cost, speed_priority) {
                best = BestState::CurrentBest {
                    start: start_cost,
                    best: next_cost,
                };
                any_accepted = true;
                consecutive_rejects = 0;
            } else {
                best = BestState::SavedBest {
                    start: start_cost,
                    best: cur_best_cost,
                    decl: saved_decl,
                };
                consecutive_rejects += 1;
                if sroa_mode.stop_on_reject()
                    || consecutive_rejects >= 2
                    || (!alias_changed && next_cost.in_loop >= cur_best_cost.in_loop)
                {
                    break;
                }
            }
        }
    }
    let rolled_back = matches!(best, BestState::SavedBest { .. });
    let mut result = best.finish(rewritten);
    if rolled_back {
        try_cache.invalidate();
    }
    if may_box_sink {
        sink_boxed_array_inits_in_place(&mut result, &mut try_cache);
    }
    // Conservative: `rewrite_stmt` or `sink_boxed_array_inits_in_place` may have rewritten
    // fresh-literal copies even when no iterative round accepted; report `true` unless the pass
    // ran zero rounds of local splitting AND we only skip post-SROA cleanup when we know neither
    // `rewrite_stmt` nor rounds touched anything. Track `any_accepted` cleanly by returning `true`
    // only when `any_accepted` (note: `rewrite_stmt` only collapses fresh-literal copies/field
    // reads and never introduces new uninit slot/offset temporaries that `run_post_sroa_passes`
    // matches).
    (result, any_accepted)
}

/// Compact size and hot allocation sites for one hypothetical split round.
///
/// The extended JIR splitter can exchange one object literal for several lane writes. Doing that
/// everywhere is a wire-size regression even though each local transformation scalarizes. The
/// normal decision therefore keeps the smallest compact round. Completing an allocation-free
/// loop may spend at most 256 local bytes; partial loop scalarization gets no such exception.
#[derive(Clone, Copy)]
struct SroaCost {
    compact: u64,
    in_loop: u64,
}

fn sroa_compact_len_owned(mut decl: Stmt, target: EcmaTarget) -> u64 {
    crate::minify::shorten_locals_for_measurement(&mut decl);
    jsast::decl_compact_len(&decl, target) as u64
}

fn sroa_compact_len_ref(decl: &Stmt, target: EcmaTarget) -> u64 {
    if let Some(delta) = crate::minify::shorten_locals_len_delta(decl, target) {
        let raw_len = jsast::decl_compact_len(decl, target) as isize;
        return (raw_len + delta).max(0) as u64;
    }
    sroa_compact_len_owned(decl.clone(), target)
}

#[cfg(test)]
mod fast_path_tests {
    use super::*;
    use crate::jsast::BinOp;

    #[test]
    fn analytic_alias_cost_deep_chain_and_fast_exit_preserve_semantics() {
        // 1. Function with uninit locals + closures + `new Uint8Array` but NO object/array local
        //    allocs and NO alias candidates exits fast without running rounds.
        let no_cand_body = vec![
            Stmt::Lets(vec![("x".to_owned(), None), ("buf".to_owned(), None)]),
            jsast::assign_stmt(
                AssignTarget::ident("buf"),
                jsast::new(jsast::id("Uint8Array"), vec![jsast::num(8.0)]),
            ),
            jsast::assign_stmt(
                AssignTarget::ident("x"),
                jsast::binary(BinOp::Add, jsast::id("p"), jsast::num(1.0)),
            ),
            Stmt::Return(Some(jsast::arrow(vec!["k".to_owned()], jsast::id("k")))),
        ];
        let presence = SroaPresence::scan_fn(&[], &no_cand_body);
        assert!(
            !presence.has_any_candidate(),
            "scalar/TypedArray/closure function without object/array local alloc or alias should exit fast: {presence:?}"
        );

        // 2. Deep 120-node alias chain resolves in O(A) and produces identical output.
        let mut decls = Vec::new();
        let mut stmts = Vec::new();
        for i in 0..120usize {
            let name = format!("v{i}");
            decls.push((name.clone(), None));
            let rhs = if i == 0 {
                jsast::id("input")
            } else {
                jsast::id(format!("v{}", i - 1))
            };
            stmts.push(jsast::assign_stmt(AssignTarget::ident(name), rhs));
        }
        let mut chain_body = vec![Stmt::Lets(decls)];
        chain_body.extend(stmts);
        chain_body.push(Stmt::Return(Some(jsast::id("v119"))));
        let chain_decl = Stmt::FunctionDecl {
            name: "deep_chain".to_owned(),
            params: vec!["input".to_owned()],
            body: chain_body,
        };
        let (opt_chain, changed) = optimize_jir_for_speed_tracked(
            chain_decl,
            OptimizerMode::On,
            EcmaTarget::Es2018,
            false,
        );
        assert!(changed);
        let printed = opt_chain.to_string();
        assert!(printed.contains("return input;"), "{printed}");
        assert!(!printed.contains("v50 ="), "{printed}");

        // 3. Analytic copy-component saving rejects property-snapshot expansion when reads
        //    outweigh dropped assigns, while accepting profitable bare-anchor cycles.
        let mut body = vec![
            Stmt::Lets(vec![
                ("obj".to_owned(), None),
                ("snap".to_owned(), None),
                ("c1".to_owned(), None),
                ("c2".to_owned(), None),
            ]),
            jsast::assign_stmt(
                AssignTarget::ident("obj"),
                jsast::object(vec![("very_long_property_name".to_owned(), jsast::id("a"))]),
            ),
            jsast::assign_stmt(
                AssignTarget::ident("snap"),
                jsast::member(jsast::id("obj"), "very_long_property_name"),
            ),
            jsast::assign_stmt(AssignTarget::ident("c1"), jsast::id("snap")),
            jsast::assign_stmt(AssignTarget::ident("c2"), jsast::id("c1")),
            jsast::assign_stmt(AssignTarget::ident("c1"), jsast::id("c2")),
            jsast::assign_stmt(AssignTarget::ident("c2"), jsast::id("c1")),
            jsast::assign_stmt(AssignTarget::ident("c1"), jsast::id("c2")),
            jsast::assign_stmt(AssignTarget::ident("c2"), jsast::id("c1")),
            jsast::assign_stmt(AssignTarget::ident("c1"), jsast::id("c2")),
            jsast::assign_stmt(AssignTarget::ident("c2"), jsast::id("c1")),
            jsast::assign_stmt(AssignTarget::ident("c1"), jsast::id("c2")),
        ];
        // Many reads of `c1` / `c2` make substituting `obj.very_long_property_name` grow compact size.
        let mut sum = jsast::id("c1");
        for _ in 0..8 {
            sum = jsast::binary(BinOp::Add, sum, jsast::id("c2"));
        }
        body.push(Stmt::Return(Some(sum)));
        let prop_cycle_decl = Stmt::FunctionDecl {
            name: "prop_cycle".to_owned(),
            params: vec!["a".to_owned()],
            body,
        };
        let forwarded_only = super::alias::forward_stable_aliases(prop_cycle_decl);
        let prop_printed = forwarded_only.to_string();
        assert!(
            prop_printed.contains("c2 = c1;"),
            "analytic cost must reject property-expanding copy component:\n{prop_printed}"
        );
    }

    #[test]
    fn literal_rewrite_prescan_requires_exact_slice_or_array_iife_redex() {
        // Calling an ordinary function with an array literal is NOT a literal-rewrite candidate.
        let ordinary_call = vec![Stmt::Return(Some(jsast::call(
            jsast::id("consume"),
            vec![jsast::array(vec![jsast::id("a"), jsast::id("b")])],
        )))];
        let ordinary_presence = SroaPresence::scan_fn(&[], &ordinary_call);
        assert!(!ordinary_presence.has_literal_rewrite_cand);
        assert!(!ordinary_presence.has_any_candidate());

        // Named array `.slice()` is NOT a literal-rewrite candidate.
        let named_slice = vec![Stmt::Return(Some(jsast::method_call(
            jsast::id("xs"),
            "slice",
            vec![],
        )))];
        assert!(!SroaPresence::scan_fn(&[], &named_slice).has_literal_rewrite_cand);

        // Fresh array `.slice()` IS a literal-rewrite candidate.
        let fresh_slice = vec![Stmt::Return(Some(jsast::method_call(
            jsast::array(vec![jsast::id("a")]),
            "slice",
            vec![],
        )))];
        assert!(SroaPresence::scan_fn(&[], &fresh_slice).has_literal_rewrite_cand);

        // Single-param expression-arrow IIFE on an array literal IS a literal-rewrite candidate.
        let array_iife = vec![Stmt::Return(Some(jsast::call(
            jsast::arrow(
                vec!["$b".to_owned()],
                jsast::index(jsast::id("$b"), jsast::num(0.0)),
            ),
            vec![jsast::array(vec![jsast::id("a")])],
        )))];
        assert!(SroaPresence::scan_fn(&[], &array_iife).has_literal_rewrite_cand);
    }
}
