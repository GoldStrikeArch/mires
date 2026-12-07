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

use crate::jsast::{self, Stmt};
use rcgjs_object::opts::{EcmaTarget, OptimizerMode, StrRepr};

use self::alias::{forward_stable_aliases_in_place, rewrite_stmt, FreshAllocations};
use self::analyze::TryCatchOpaqueCache;
use self::box_sink::sink_boxed_array_inits_in_place;
use self::pod_slot::scalarize_pod_init_slots_in_place;
use self::rewrite::split_locals_in_place;

pub struct Analysis {
    pub decl: Stmt,
    pub changed: bool,
}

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
    str_repr: StrRepr,
    speed_priority: bool,
) -> (Stmt, bool) {
    optimize_jir_with_mode(decl, mode, target, str_repr, speed_priority, SroaMode::Full)
}

/// Fast single-round SROA variant for throwaway cost-pricing probes (`!final_lowering`): skips
/// expensive copy-component compact-size probes (`alias_compact_cost`) and runs at most one peel
/// round, while final emission still runs all 8 full rounds.
pub fn optimize_jir_for_probe_tracked(
    decl: Stmt,
    mode: OptimizerMode,
    target: EcmaTarget,
    str_repr: StrRepr,
    speed_priority: bool,
) -> (Stmt, bool) {
    optimize_jir_with_mode(
        decl,
        mode,
        target,
        str_repr,
        speed_priority,
        SroaMode::Probe,
    )
}

/// Execution policy for iterative JIR-AST SROA rounds.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum SroaMode {
    /// Final emission: peel up to 8 layers, price copy-component forwarding, and keep peeling
    /// past rejected intermediate rounds so deeper layers can still win.
    Full,
    /// Single-round cost-pricing probe: skip copy-component pricing, accept non-splitting
    /// simplifications directly, and stop on first rejection.
    Probe,
}

impl SroaMode {
    const fn max_rounds(self) -> usize {
        match self {
            Self::Full => 8,
            Self::Probe => 1,
        }
    }

    const fn allow_copy_components(self) -> bool {
        matches!(self, Self::Full)
    }

    const fn accept_without_split_directly(self) -> bool {
        matches!(self, Self::Probe)
    }

    const fn stop_on_reject(self) -> bool {
        matches!(self, Self::Probe)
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
    /// No iterative round has mutated `rewritten` yet; costs have not been measured.
    Initial,
    /// `rewritten` itself is currently the best candidate.
    CurrentBest { start: SroaCost, best: SroaCost },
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
            Self::Initial | Self::CurrentBest { .. } => SnapshotSink::Pending,
            Self::SavedBest { .. } => SnapshotSink::Skip,
        }
    }

    fn finish(self, rewritten: Stmt) -> Stmt {
        match self {
            Self::Initial | Self::CurrentBest { .. } => rewritten,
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

fn optimize_jir_with_mode(
    decl: Stmt,
    mode: OptimizerMode,
    target: EcmaTarget,
    str_repr: StrRepr,
    speed_priority: bool,
    sroa_mode: SroaMode,
) -> (Stmt, bool) {
    if mode == OptimizerMode::Off {
        return (decl, false);
    }

    let mut rewritten = rewrite_stmt(decl);
    let mut try_cache = TryCatchOpaqueCache::for_decl(&rewritten);
    let mut best = BestState::Initial;
    let mut any_accepted = false;
    for _ in 0..sroa_mode.max_rounds() {
        let mut snapshot = best.snapshot_sink();
        let pod_changed =
            scalarize_pod_init_slots_in_place(&mut rewritten, &mut try_cache, &mut snapshot);
        if pod_changed {
            try_cache.invalidate();
        }
        let alias_outcome = forward_stable_aliases_in_place(
            &mut rewritten,
            target,
            str_repr,
            sroa_mode.allow_copy_components(),
            &mut try_cache,
            &mut snapshot,
        );
        let alias_changed = alias_outcome.changed;
        if alias_changed {
            try_cache.invalidate();
        }
        let split_changed = if alias_outcome.known_no_split {
            false
        } else {
            let changed =
                split_locals_in_place(&mut rewritten, true, &mut try_cache, &mut snapshot);
            if changed {
                try_cache.invalidate();
            }
            changed
        };
        if !pod_changed && !alias_changed && !split_changed {
            break;
        }
        // In single-round probe mode without `split_locals`, `pod_init_slot` and direct alias
        // forwarding strictly simplify/shrink without risk of splitting bloat; skip two full JS
        // pretty-prints (`sroa_cost`) and accept directly.
        if sroa_mode.accept_without_split_directly() && !split_changed {
            any_accepted = true;
            break;
        }
        let (start_cost, cur_best_cost, saved_decl) = match (best, snapshot) {
            (BestState::Initial, SnapshotSink::Captured(prev)) => {
                let cost = sroa_cost(&prev, target, str_repr);
                (cost, cost, prev)
            }
            (BestState::CurrentBest { start, best }, SnapshotSink::Captured(prev)) => {
                (start, best, prev)
            }
            (BestState::SavedBest { start, best, decl }, _) => (start, best, decl),
            (state, _) => {
                best = state;
                break;
            }
        };
        let next_cost = sroa_cost(&rewritten, target, str_repr);
        if is_better_sroa_cost(next_cost, cur_best_cost, start_cost, speed_priority) {
            best = BestState::CurrentBest {
                start: start_cost,
                best: next_cost,
            };
            any_accepted = true;
        } else {
            best = BestState::SavedBest {
                start: start_cost,
                best: cur_best_cost,
                decl: saved_decl,
            };
            if sroa_mode.stop_on_reject() {
                break;
            }
        }
    }
    let rolled_back = matches!(best, BestState::SavedBest { .. });
    let mut result = best.finish(rewritten);
    if rolled_back {
        try_cache.invalidate();
    }
    sink_boxed_array_inits_in_place(&mut result, &mut try_cache);
    // Conservative: `rewrite_stmt` or `sink_boxed_array_inits_in_place` may have rewritten
    // fresh-literal copies even when no iterative round accepted; report `true` unless the pass
    // ran zero rounds of local splitting AND we only skip post-SROA cleanup when we know neither
    // `rewrite_stmt` nor rounds touched anything. Track `any_accepted` cleanly by returning `true`
    // only when `any_accepted` (note: `rewrite_stmt` only collapses fresh-literal copies/field
    // reads and never introduces new uninit slot/offset temporaries that `run_post_sroa_passes`
    // matches).
    (result, any_accepted)
}

/// Runs the finished-AST rewrite for a JIR-lowered declaration using default release printing
/// policy (`EcmaTarget::Es2018`, `StrRepr::Bytes`).
pub fn analyze_jir(decl: Stmt, mode: OptimizerMode) -> Analysis {
    let (decl, changed) =
        optimize_jir_for_speed_tracked(decl, mode, EcmaTarget::Es2018, StrRepr::Bytes, false);
    Analysis { decl, changed }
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

fn sroa_compact_len_owned(mut decl: Stmt, target: EcmaTarget, str_repr: StrRepr) -> u64 {
    crate::minify::shorten_locals_for_measurement(&mut decl);
    jsast::decl_compact_len_with_str_repr(&decl, target, str_repr) as u64
}

pub(super) fn sroa_compact_len_consumed(decl: Stmt, target: EcmaTarget, str_repr: StrRepr) -> u64 {
    if let Some(delta) = crate::minify::shorten_locals_len_delta(&decl, target) {
        let raw_len = jsast::decl_compact_len_with_str_repr(&decl, target, str_repr) as isize;
        return (raw_len + delta).max(0) as u64;
    }
    sroa_compact_len_owned(decl, target, str_repr)
}

pub(super) fn sroa_compact_len_ref(decl: &Stmt, target: EcmaTarget, str_repr: StrRepr) -> u64 {
    if let Some(delta) = crate::minify::shorten_locals_len_delta(decl, target) {
        let raw_len = jsast::decl_compact_len_with_str_repr(decl, target, str_repr) as isize;
        return (raw_len + delta).max(0) as u64;
    }
    sroa_compact_len_owned(decl.clone(), target, str_repr)
}

fn sroa_cost(decl: &Stmt, target: EcmaTarget, str_repr: StrRepr) -> SroaCost {
    SroaCost {
        compact: sroa_compact_len_ref(decl, target, str_repr),
        in_loop: FreshAllocations::of(decl).in_loop,
    }
}
