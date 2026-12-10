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

use std::collections::BTreeSet;
use std::ops::ControlFlow;

use crate::jsast::{
    self, try_walk_expr, walk_expr, walk_stmt, ArgOrElem, ArrowBody, AssignTarget, Expr, Stmt,
    TryVisit, Visit,
};
use rcgjs_object::opts::{EcmaTarget, OptimizerMode};

use self::alias::{
    forward_stable_aliases_in_place, rewrite_stmt, AliasPassOutcome, FreshAllocations,
};
use self::analyze::{TryCatchOpaqueCache, MAX_ARRAY_LEN};
use self::box_sink::sink_boxed_array_inits_in_place;
use self::pod_slot::scalarize_pod_init_slots_in_place;
use self::rewrite::split_locals_in_place;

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

fn is_fixed_path(mut expr: &Expr) -> bool {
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
    } else if let [ArgOrElem::Value(Expr::Array(_))] = args {
        matches!(
            callee,
            Expr::Arrow(params, ArrowBody::Expr(_)) if params.len() == 1
        )
    } else {
        false
    }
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

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
struct SroaPresence {
    has_uninit_local: bool,
    has_literal_rewrite: bool,
    has_pod_slot: bool,
    has_alias_candidate: bool,
    has_split_candidate: bool,
    has_box_sink: bool,
}

impl SroaPresence {
    const fn has_round_work(self) -> bool {
        self.has_uninit_local
            && (self.has_pod_slot
                || self.has_alias_candidate
                || self.has_split_candidate
                || self.has_literal_rewrite)
    }

    const fn any(self) -> bool {
        self.has_literal_rewrite || self.has_box_sink || self.has_round_work()
    }
}

fn is_single_slot_array_decl_init(expr: &Expr) -> bool {
    match expr {
        Expr::Array(elems) => {
            elems.is_empty() || matches!(elems.as_slice(), [ArgOrElem::Value(Expr::Undefined)])
        }
        Expr::New(callee, args) => {
            matches!(callee.as_ref(), Expr::Ident(name) if name == "Array")
                && matches!(args.as_slice(), [ArgOrElem::Value(Expr::Num(n))] if *n == 1.0)
        }
        _ => false,
    }
}

fn is_splittable_rhs(expr: &Expr) -> bool {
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

/// Fast single-pass presence scan classifying which SROA sub-passes (`rewrite_stmt`,
/// `scalarize_pod_init_slots_in_place`, `forward_stable_aliases_in_place`,
/// `split_locals_in_place`, `sink_boxed_array_inits_in_place`) can possibly rewrite `body`.
fn scan_sroa_candidates(body: &[Stmt]) -> SroaPresence {
    let mut uninit_locals: BTreeSet<&str> = BTreeSet::new();
    let mut has_empty_array_decl = false;
    let mut has_single_slot_array_decl = false;
    for stmt in body {
        match stmt {
            Stmt::Let(name, None) => {
                uninit_locals.insert(name.as_str());
            }
            Stmt::Let(_, Some(init)) => {
                if matches!(init, Expr::Array(xs) if xs.is_empty()) {
                    has_empty_array_decl = true;
                }
                if is_single_slot_array_decl_init(init) {
                    has_single_slot_array_decl = true;
                }
            }
            Stmt::Lets(decls) => {
                for (name, init) in decls {
                    match init {
                        None => {
                            uninit_locals.insert(name.as_str());
                        }
                        Some(init) => {
                            if matches!(init, Expr::Array(xs) if xs.is_empty()) {
                                has_empty_array_decl = true;
                            }
                            if is_single_slot_array_decl_init(init) {
                                has_single_slot_array_decl = true;
                            }
                        }
                    }
                }
            }
            _ => {}
        }
    }

    let has_uninit_local = !uninit_locals.is_empty();
    let check_pod_slot = has_uninit_local && has_single_slot_array_decl;

    struct Scan<'a> {
        uninit_locals: &'a BTreeSet<&'a str>,
        check_pod_slot: bool,
        has_literal_rewrite: bool,
        has_pod_slot: bool,
        has_alias_candidate: bool,
        has_split_candidate: bool,
    }

    impl Scan<'_> {
        fn all_found(&self) -> bool {
            self.has_literal_rewrite
                && (!self.check_pod_slot || self.has_pod_slot)
                && (self.uninit_locals.is_empty()
                    || (self.has_alias_candidate && self.has_split_candidate))
        }
    }

    impl Visit for Scan<'_> {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            if self.all_found() {
                return;
            }
            if !self.uninit_locals.is_empty() && !self.has_alias_candidate {
                match stmt {
                    Stmt::Let(name, Some(init)) | Stmt::Const(name, init)
                        if self.uninit_locals.contains(name.as_str()) && is_fixed_path(init) =>
                    {
                        self.has_alias_candidate = true;
                    }
                    Stmt::Lets(decls) => {
                        for (name, init) in decls {
                            if self.uninit_locals.contains(name.as_str())
                                && init.as_ref().is_some_and(is_fixed_path)
                            {
                                self.has_alias_candidate = true;
                                break;
                            }
                        }
                    }
                    _ => {}
                }
            }
            walk_stmt(self, stmt);
        }

        fn visit_expr(&mut self, expr: &Expr) {
            if self.all_found() {
                return;
            }
            match expr {
                Expr::Call(callee, args) => {
                    if !self.has_literal_rewrite && is_literal_rewrite_call(callee, args) {
                        self.has_literal_rewrite = true;
                    }
                    if self.check_pod_slot && !self.has_pod_slot {
                        if let Expr::Member(ns, method) = callee.as_ref() {
                            if method == "pod_init_slot"
                                && matches!(ns.as_ref(), Expr::Ident(rt) if rt == "__rt")
                            {
                                self.has_pod_slot = true;
                            }
                        }
                    }
                }
                Expr::Assign(AssignTarget::Ident(name), rhs)
                    if self.uninit_locals.contains(name.as_str()) =>
                {
                    if !self.has_split_candidate && is_splittable_rhs(rhs) {
                        self.has_split_candidate = true;
                    }
                    if !self.has_alias_candidate && is_fixed_path(rhs) {
                        self.has_alias_candidate = true;
                    }
                }
                _ => {}
            }
            walk_expr(self, expr);
        }
    }

    let mut scan = Scan {
        uninit_locals: &uninit_locals,
        check_pod_slot,
        has_literal_rewrite: false,
        has_pod_slot: false,
        has_alias_candidate: false,
        has_split_candidate: false,
    };
    scan.visit_stmts(body);

    SroaPresence {
        has_uninit_local,
        has_literal_rewrite: scan.has_literal_rewrite,
        has_pod_slot: scan.has_pod_slot,
        has_alias_candidate: scan.has_alias_candidate,
        has_split_candidate: scan.has_split_candidate,
        has_box_sink: has_empty_array_decl,
    }
}

#[cfg(test)]
fn has_sroa_candidates(body: &[Stmt]) -> bool {
    scan_sroa_candidates(body).any()
}

fn decl_sroa_presence(decl: &Stmt) -> SroaPresence {
    match decl {
        Stmt::FunctionDecl { body, .. } => scan_sroa_candidates(body),
        other => SroaPresence {
            has_literal_rewrite: stmt_has_literal_rewrite_candidate(other),
            ..SroaPresence::default()
        },
    }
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
    let presence = decl_sroa_presence(&decl);
    if !presence.any() {
        return (decl, false);
    }

    let mut rewritten = if presence.has_literal_rewrite {
        rewrite_stmt(decl)
    } else {
        decl
    };
    let mut try_cache = TryCatchOpaqueCache::for_decl(&rewritten);
    let mut best = BestState::Initial;
    let mut any_accepted = false;
    let max_split_lanes = sroa_mode.max_split_lanes(speed_priority);
    if presence.has_round_work() {
        let mut try_pod_slot = presence.has_pod_slot;
        let mut try_alias =
            presence.has_alias_candidate || presence.has_literal_rewrite || presence.has_pod_slot;
        let mut try_split =
            presence.has_split_candidate || presence.has_literal_rewrite || presence.has_pod_slot;
        let mut consecutive_rejects = 0u8;
        for _ in 0..sroa_mode.max_rounds() {
            let guaranteed_direct_accept = sroa_mode.accept_round_directly()
                || (!try_pod_slot && !try_split && !matches!(best, BestState::SavedBest { .. }));
            let mut snapshot = if guaranteed_direct_accept {
                SnapshotSink::Skip
            } else {
                best.snapshot_sink()
            };
            let pod_changed = if try_pod_slot {
                let changed = scalarize_pod_init_slots_in_place(
                    &mut rewritten,
                    &mut try_cache,
                    &mut snapshot,
                );
                if changed {
                    try_cache.invalidate();
                }
                changed
            } else {
                false
            };
            let alias_outcome = if try_alias || pod_changed {
                let outcome = forward_stable_aliases_in_place(
                    &mut rewritten,
                    sroa_mode.allow_copy_components(),
                    &mut try_cache,
                    &mut snapshot,
                );
                if outcome.changed {
                    try_cache.invalidate();
                }
                outcome
            } else {
                AliasPassOutcome {
                    changed: false,
                    used_copy_components: false,
                    known_no_split: !try_split,
                    precomputed_shapes: None,
                }
            };
            let alias_changed = alias_outcome.changed;
            let split_changed = if alias_outcome.known_no_split || (!try_split && !pod_changed) {
                false
            } else {
                let changed = split_locals_in_place(
                    &mut rewritten,
                    true,
                    max_split_lanes,
                    alias_outcome.precomputed_shapes,
                    &mut try_cache,
                    &mut snapshot,
                );
                if changed {
                    try_cache.invalidate();
                }
                changed
            };
            if !pod_changed && !alias_changed && !split_changed {
                break;
            }
            // In inline-probe mode accept bounded single-round rewrites directly without snapshotting
            // or two full JS pretty-prints (`sroa_cost`). In cost-trial probe mode without
            // `split_locals`, `pod_init_slot` and direct alias forwarding strictly simplify/shrink.
            if sroa_mode.accept_round_directly()
                || (sroa_mode.accept_without_split_directly() && !split_changed)
            {
                any_accepted = true;
                break;
            }
            // Pure alias forwarding (`!pod_changed && !split_changed`) on an already-accepted AST
            // only drops single-write ident aliases or copy components that already passed analytic
            // compact-length pricing; accept directly without two full-AST `sroa_cost` scans.
            if !pod_changed && !split_changed && !matches!(best, BestState::SavedBest { .. }) {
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
                if !alias_outcome.used_copy_components && !try_pod_slot && max_split_lanes.is_none()
                {
                    break;
                }
                try_pod_slot = false;
                try_alias = alias_outcome.used_copy_components;
                continue;
            }
            let (start_cost, cur_best_cost, saved_decl) = match (best, snapshot) {
                (BestState::Initial, SnapshotSink::Captured(prev)) => {
                    let cost = sroa_cost(&prev, target);
                    (cost, cost, prev)
                }
                (BestState::CurrentBest { start, best }, SnapshotSink::Captured(prev)) => {
                    (start, best, prev)
                }
                (BestState::CurrentBestUnpriced { start }, SnapshotSink::Captured(prev)) => {
                    let cost = sroa_cost(&prev, target);
                    (start, cost, prev)
                }
                (BestState::SavedBest { start, best, decl }, _) => (start, best, decl),
                (state, _) => {
                    best = state;
                    break;
                }
            };
            let next_cost = sroa_cost(&rewritten, target);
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
            // If only direct single-write aliases fired (no pod_slot, no split_locals, no
            // copy-component expansion) and `split_locals` just ran unbounded and found no
            // splittable shapes, another round cannot expose new aliases or splits.
            if !pod_changed
                && !split_changed
                && !alias_outcome.used_copy_components
                && !try_pod_slot
                && max_split_lanes.is_none()
            {
                break;
            }
            try_pod_slot &= pod_changed || split_changed;
            try_alias = pod_changed || split_changed || alias_outcome.used_copy_components;
            try_split = try_split && (pod_changed || split_changed || alias_changed);
        }
    }
    let rolled_back = matches!(best, BestState::SavedBest { .. });
    let mut result = best.finish(rewritten);
    if rolled_back {
        try_cache.invalidate();
    }
    if sroa_mode.run_box_sink() && presence.has_box_sink {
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

pub(super) fn sroa_compact_len_ref(decl: &Stmt, target: EcmaTarget) -> u64 {
    if let Some(delta) = crate::minify::shorten_locals_len_delta(decl, target) {
        let raw_len = jsast::decl_compact_len(decl, target) as isize;
        return (raw_len + delta).max(0) as u64;
    }
    sroa_compact_len_owned(decl.clone(), target)
}

fn sroa_cost(decl: &Stmt, target: EcmaTarget) -> SroaCost {
    SroaCost {
        compact: sroa_compact_len_ref(decl, target),
        in_loop: FreshAllocations::of(decl).in_loop,
    }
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
        let presence = scan_sroa_candidates(&no_cand_body);
        assert!(
            !presence.any(),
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
        assert!(!scan_sroa_candidates(&ordinary_call).has_literal_rewrite);
        assert!(!scan_sroa_candidates(&ordinary_call).any());

        // Named array `.slice()` is NOT a literal-rewrite candidate.
        let named_slice = vec![Stmt::Return(Some(jsast::method_call(
            jsast::id("xs"),
            "slice",
            vec![],
        )))];
        assert!(!scan_sroa_candidates(&named_slice).has_literal_rewrite);

        // Fresh array `.slice()` IS a literal-rewrite candidate.
        let fresh_slice = vec![Stmt::Return(Some(jsast::method_call(
            jsast::array(vec![jsast::id("a")]),
            "slice",
            vec![],
        )))];
        assert!(scan_sroa_candidates(&fresh_slice).has_literal_rewrite);

        // Single-param expression-arrow IIFE on an array literal IS a literal-rewrite candidate.
        let array_iife = vec![Stmt::Return(Some(jsast::call(
            jsast::arrow(
                vec!["$b".to_owned()],
                jsast::index(jsast::id("$b"), jsast::num(0.0)),
            ),
            vec![jsast::array(vec![jsast::id("a")])],
        )))];
        assert!(scan_sroa_candidates(&array_iife).has_literal_rewrite);
    }
}
