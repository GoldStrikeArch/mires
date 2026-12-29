//! Size-first and speed-first inlining cost model and budget tickets.

use std::cell::Cell;
use std::sync::Arc;

use crate::item::JsName;
use crate::jir::repr::Func;

use super::eligibility::{
    callee_cold_block_hot_bytes, callee_has_entry_early_exit, callee_has_fast_exit_closure_path,
    callee_has_loop, callee_is_inline_leaf, callee_is_single_call_wrapper,
    callee_is_tiny_for_recursive_caller, callee_is_tiny_sole_mutual_helper, callee_total_ops,
    cold_diverging_blocks, is_pure_inline_lowered_std_op, Criterion,
};
use super::{
    is_speed_tiny_exempt, InlineDecline, Site, BUDGET_FLOOR, MIN_SITE_CHARGE,
    PROGRAM_BUDGET_DENOMINATOR, SIZE_CALLER_CAP, SPEED_BUDGET_FLOOR, SPEED_CALLER_CAP,
    SPEED_CONST_BOUND_SINGLE_LOOP_CALLER_CAP, SPEED_CONST_BOUND_SINGLE_LOOP_MAX_BYTES,
    SPEED_EARLY_EXIT_MULTI_LOOP_MAX_BYTES, SPEED_EARLY_EXIT_SINGLE_LOOP_CALLER_CAP,
    SPEED_EARLY_EXIT_SINGLE_LOOP_MAX_BYTES, SPEED_FAST_EXIT_CLOSURE_HELPER_FOOTPRINT,
    SPEED_FLAT_MUTATOR_FOOTPRINT, SPEED_HOT_LOOP_CALLER_CAP, SPEED_HOT_LOOP_CLOSURE_CALLER_CAP,
    SPEED_HOT_LOOP_CLOSURE_FOOTPRINT, SPEED_IN_LOOP_TINY_REF_LEAF_FOOTPRINT,
    SPEED_LOOP_ACYCLIC_HELPER_FOOTPRINT, SPEED_LOOP_AGG_CTOR_MAX_BYTES,
    SPEED_LOOP_CALLEE_FOOTPRINT, SPEED_MULTI_RET_LOOP_FOOTPRINT, SPEED_MULTI_RET_WRAPPER_FOOTPRINT,
    SPEED_RECURSIVE_CALLEE_CAP, SPEED_RECURSIVE_CALLER_CAP,
    SPEED_RECURSIVE_COMPACT_LOOP_LEAF_FOOTPRINT, SPEED_RECURSIVE_HINT_CALLEE_CAP,
    SPEED_RECURSIVE_LOOP_CALLER_CAP, SPEED_REPR_SOLE_CALLEE_FOOTPRINT, SPEED_REPR_SOLE_CALLER_CAP,
    SPEED_SINGLE_LOOP_CLOSURE_CALLER_CAP, SPEED_SINGLE_LOOP_CLOSURE_HELPER_FOOTPRINT,
    SPEED_SINGLE_LOOP_LEAF_IN_LOOP_FOOTPRINT, SPEED_SMALL_IN_LOOP_LEAF_FOOTPRINT,
    SPEED_SMALL_SOLE_CALLER_CAP, SPEED_SOLE_CLOSURE_HELPER_FOOTPRINT,
    SPEED_SOLE_CLOSURE_RECURSIVE_CALLER_CAP, SPEED_SOLE_ITER_CALLER_CAP,
    SPEED_SOLE_ITER_MULTI_LOOP_MAX_BYTES, SPEED_SOLE_ITER_MULTI_LOOP_MAX_LOOPS,
    SPEED_SOLE_ITER_MULTI_LOOP_MAX_OPS, SPEED_SOLE_WRAPPER_CALLER_CAP,
    SPEED_TINY_REF_LEAF_CALLER_CAP,
};

/// Whether `callee_func` is a compact single-loop inline leaf (`1` natural loop,
/// `callee_is_inline_leaf`, `<= SPEED_RECURSIVE_COMPACT_LOOP_LEAF_FOOTPRINT`).
pub(super) fn is_compact_single_loop_leaf(callee_func: &Func, callee_bytes: u64) -> bool {
    callee_bytes <= SPEED_RECURSIVE_COMPACT_LOOP_LEAF_FOOTPRINT
        && callee_is_inline_leaf(callee_func)
        && callee_loop_shape(callee_func).0 == 1
}

/// Whether `callee_func` is a compact single-loop `#[inline]` helper taking a closure parameter
/// (or already specialized into a compact single-loop inline leaf) called from a compact
/// non-recursive caller (`<= SPEED_SINGLE_LOOP_CLOSURE_CALLER_CAP`) outside a cold fallback site.
pub(super) fn is_speed_single_loop_closure_helper(
    flags: SiteFlags,
    callee_func: &Func,
    callee_bytes: u64,
    caller_bytes: u64,
) -> bool {
    !flags.has(SiteFlags::CALLER_RECURSIVE)
        && !flags.has(SiteFlags::COLD_FALLBACK_SITE)
        && callee_func.sig.abi.inline.wants_inline()
        && callee_bytes <= SPEED_SINGLE_LOOP_CLOSURE_HELPER_FOOTPRINT
        && caller_bytes <= SPEED_SINGLE_LOOP_CLOSURE_CALLER_CAP
        && callee_loop_shape(callee_func).0 == 1
        && (flags.has(SiteFlags::CALLEE_TAKES_CLOSURE) || callee_is_inline_leaf(callee_func))
}

/// Whether a site is a tiny (`<= SPEED_IN_LOOP_TINY_REF_LEAF_FOOTPRINT`), `#[inline]` acyclic
/// leaf called inside a loop with ref/slot arguments, allowed to inline past `SPEED_CALLER_CAP`
/// up to [`SPEED_TINY_REF_LEAF_CALLER_CAP`].
pub(super) fn is_speed_in_loop_tiny_ref_leaf(
    flags: SiteFlags,
    callee_func: &Func,
    callee_bytes: u64,
    caller_bytes: u64,
) -> bool {
    flags.has(SiteFlags::IN_LOOP)
        && !flags.has(SiteFlags::CALLER_RECURSIVE)
        && flags.has(SiteFlags::CALLEE_HAS_REF_PARAM)
        && callee_bytes <= SPEED_IN_LOOP_TINY_REF_LEAF_FOOTPRINT
        && caller_bytes <= SPEED_TINY_REF_LEAF_CALLER_CAP
        && callee_func.sig.abi.inline.wants_inline()
        && !callee_has_loop(callee_func)
        && callee_is_inline_leaf(callee_func)
}

/// Caller size ceiling for a non-tiny inline into a recursive / mutual-SCC caller under
/// `ReleaseSpeed`: non-loop sites stay strictly bounded by `SPEED_RECURSIVE_CALLER_CAP`, while
/// loop-nested small acyclic callees (`<= SPEED_LOOP_ACYCLIC_HELPER_FOOTPRINT`) and compact
/// single-loop leaves (`<= SPEED_RECURSIVE_COMPACT_LOOP_LEAF_FOOTPRINT`) receive
/// `SPEED_RECURSIVE_LOOP_CALLER_CAP`.
pub(super) fn speed_recursive_caller_cap(
    in_loop: bool,
    callee_func: &Func,
    callee_bytes: u64,
) -> u64 {
    let hot_bytes = callee_cold_block_hot_bytes(callee_func, callee_bytes);
    if in_loop
        && ((!callee_has_loop(callee_func) && hot_bytes <= SPEED_LOOP_ACYCLIC_HELPER_FOOTPRINT)
            || is_compact_single_loop_leaf(callee_func, hot_bytes))
    {
        SPEED_RECURSIVE_LOOP_CALLER_CAP
    } else {
        SPEED_RECURSIVE_CALLER_CAP
    }
}

/// Counts natural loop headers in `callee` and computes the maximum natural loop nesting depth.
pub(super) fn callee_loop_shape(callee: &Func) -> (usize, usize) {
    let n = callee.blocks.len();
    if n < 2 {
        return (0, 0);
    }
    // Fast O(B) pre-check before constructing `Cfg`: a natural loop header is either block 0
    // with `in_deg >= 1` or a non-entry block with `in_deg >= 2` (entry edge + backedge).
    let mut in_deg = vec![0u8; n];
    let mut potential_headers = 0usize;
    for block in &callee.blocks {
        block.term.for_each_succ(|succ| {
            let idx = succ.0 as usize;
            if idx < n {
                let d = &mut in_deg[idx];
                if *d < 2 {
                    *d += 1;
                    if (idx == 0 && *d == 1) || (idx != 0 && *d == 2) {
                        potential_headers += 1;
                    }
                }
            }
        });
    }
    if potential_headers == 0 {
        return (0, 0);
    }
    let cfg = crate::opt::cfg::Cfg::of(callee);
    let mut headers: Vec<crate::jir::repr::RBlockId> = Vec::new();
    for &header in &cfg.doms.rpo {
        let idx = header.0 as usize;
        if (idx == 0 && in_deg[0] == 0) || (idx != 0 && in_deg[idx] < 2) {
            continue;
        }
        if cfg
            .reachable_preds(header)
            .any(|pred| cfg.doms.dominates(header, pred))
        {
            headers.push(header);
        }
    }
    if headers.len() < 2 {
        return (headers.len(), usize::from(!headers.is_empty()));
    }
    let mut loop_bodies: Vec<std::collections::BTreeSet<crate::jir::repr::RBlockId>> =
        Vec::with_capacity(headers.len());
    for &header in &headers {
        let mut body = std::collections::BTreeSet::new();
        body.insert(header);
        let mut work: Vec<crate::jir::repr::RBlockId> = cfg
            .reachable_preds(header)
            .filter(|&p| cfg.doms.dominates(header, p) && p != header)
            .collect();
        while let Some(b) = work.pop() {
            if body.insert(b) {
                for pred in cfg.reachable_preds(b) {
                    if !body.contains(&pred) {
                        work.push(pred);
                    }
                }
            }
        }
        loop_bodies.push(body);
    }
    let mut max_depth = 1usize;
    for &h in &headers {
        let depth = loop_bodies.iter().filter(|body| body.contains(&h)).count();
        max_depth = max_depth.max(depth);
    }
    (headers.len(), max_depth)
}

#[inline]
fn shape_is_heavy_multi_loop(
    callee: &Func,
    callee_bytes: u64,
    loop_count: usize,
    max_depth: usize,
) -> bool {
    if loop_count < 2 {
        return false;
    }
    let total_ops: usize = callee.blocks.iter().map(|b| b.op_count()).sum();
    total_ops > SPEED_MULTI_LOOP_IN_LOOP_MAX_OPS
        || callee_bytes > SPEED_MULTI_LOOP_IN_LOOP_MAX_BYTES
        || ((loop_count >= 3 || max_depth >= 3)
            && (callee_bytes > SPEED_DEEP_MULTI_LOOP_IN_LOOP_MAX_BYTES
                || total_ops > SPEED_DEEP_MULTI_LOOP_IN_LOOP_MAX_OPS))
}

/// Whether `callee` contains multiple natural loops (`>= 2` loop headers, covering both sibling
/// and nested loops). Single-loop helpers and 0-loop leaves return `false`.
pub(super) fn callee_is_multi_loop(callee: &Func) -> bool {
    callee_loop_shape(callee).0 >= 2
}

/// Maximum SSA op count for a multi-loop (`>= 2` natural loops) callee to remain eligible for
/// inlining into an enclosing loop body.
pub(super) const SPEED_MULTI_LOOP_IN_LOOP_MAX_OPS: usize = 250;
/// Maximum JS byte footprint for a 2-loop callee to remain eligible for inlining into an
/// enclosing loop body.
pub(super) const SPEED_MULTI_LOOP_IN_LOOP_MAX_BYTES: u64 = 1_024;
/// Tighter JS byte footprint ceiling for callees with `>= 3` natural loops or nesting depth `>= 3`.
pub(super) const SPEED_DEEP_MULTI_LOOP_IN_LOOP_MAX_BYTES: u64 = 640;
/// Tighter SSA op ceiling for callees with `>= 3` natural loops or nesting depth `>= 3`.
pub(super) const SPEED_DEEP_MULTI_LOOP_IN_LOOP_MAX_OPS: usize = 120;

/// Whether `callee` is a heavy multi-loop body (`>= 2` natural loops above the op/byte budget, or
/// `>= 3` loops / nesting depth `>= 3` above the deep-loop threshold) that should not be inlined
/// into ANY enclosing loop body (conditional or unconditional) to prevent multi-KiB loop-in-loop
/// bloat and V8 OSR deopts.
pub(super) fn callee_is_heavy_multi_loop(callee: &Func, callee_bytes: u64) -> bool {
    let (loop_count, max_depth) = callee_loop_shape(callee);
    shape_is_heavy_multi_loop(callee, callee_bytes, loop_count, max_depth)
}

/// Whether `block` inside `caller` is a cold/fallback site: not the entry block, and `caller` has
/// at least one normal `RTerm::Return(_)` path from entry that bypasses `block` (e.g. a fast-path
/// early return or `if slow_cond { ... }` guard). Bounds-check / panic-guarded calls (whose bypass
/// only reaches `RTerm::Unreachable`) and entry-block forwarding wrappers return `false`.
pub(super) fn is_cold_fallback_site(caller: &Func, block: crate::jir::repr::RBlockId) -> bool {
    use crate::jir::repr::{RBlockId, RTerm};
    if block == RBlockId(0) || caller.blocks.len() < 3 {
        return false;
    }
    let mut visited = vec![false; caller.blocks.len()];
    let mut work = vec![RBlockId(0)];
    visited[0] = true;
    while let Some(cur) = work.pop() {
        let term = &caller.blocks[cur].term;
        if matches!(term, RTerm::Return(_)) {
            return true;
        }
        term.for_each_target(|t| {
            let next = t.block;
            if next != block && !visited[next.0 as usize] {
                visited[next.0 as usize] = true;
                work.push(next);
            }
        });
    }
    false
}

/// Whether `callee` is a small non-recursive 2-loop callee (`<= 896 B`) with a loop-free,
/// call-free early-exit path from `ENTRY` to `Return`, eligible at conditional loop sites under
/// `ReleaseSpeed`.
pub(super) fn is_small_early_exit_multi_loop(callee: &Func, callee_bytes: u64) -> bool {
    if callee_bytes > SPEED_EARLY_EXIT_MULTI_LOOP_MAX_BYTES
        || callee_is_heavy_multi_loop(callee, callee_bytes)
    {
        return false;
    }
    let (loops, depth) = callee_loop_shape(callee);
    loops == 2 && depth <= 2 && callee_has_entry_early_exit(callee)
}

/// Whether `callee` at a conditional loop site should lose hot-loop exemptions as a multi-loop
/// cold branch (allows compact `<= 896 B` entry-early-exit 2-loop callees).
pub(super) fn is_blocked_conditional_multi_loop(
    callee: &Func,
    callee_bytes: u64,
    conditional_in_loop: bool,
) -> bool {
    conditional_in_loop
        && callee_is_multi_loop(callee)
        && !is_small_early_exit_multi_loop(callee, callee_bytes)
}

/// Site-aware conditional multi-loop check: preserves [`is_speed_sole_multi_loop_iter_callee`]
/// sole-caller `&mut Struct` iterator helpers (`<= 2` loops, depth `<= 2`) inside conditional
/// in-loop branches.
pub(super) fn is_blocked_conditional_multi_loop_for_site(
    flags: SiteFlags,
    callee: &Func,
    callee_bytes: u64,
    caller_bytes: u64,
) -> bool {
    is_blocked_conditional_multi_loop(
        callee,
        callee_bytes,
        flags.has(SiteFlags::CONDITIONAL_IN_LOOP),
    ) && !is_speed_sole_multi_loop_iter_callee(flags, callee, callee_bytes, caller_bytes)
}

/// Whether a shared (`!IS_SOLE`), non-closure, non-`#[inline(always)]` looping callee that is
/// NOT an inline leaf (contains hot/in-loop calls) exceeds [`SPEED_MULTI_LOOP_IN_LOOP_MAX_BYTES`]
/// at an in-loop site. Rejecting these prevents doubling callers with medium/large multi-block
/// loop state machines (e.g. `Searcher::next_reject` / `next_reject_back`) while preserving
/// compact single-loop inline leaves, sole-caller helpers, closures, and `<= 1_024 B` helpers.
pub(super) fn is_heavy_non_leaf_in_loop_callee(
    flags: SiteFlags,
    callee: &Func,
    callee_bytes: u64,
) -> bool {
    flags.has(SiteFlags::IN_LOOP)
        && !flags.has(SiteFlags::IS_SOLE)
        && !flags.has(SiteFlags::CALLEE_IS_CLOSURE)
        && !callee.sig.abi.inline.is_always()
        && callee_bytes > SPEED_MULTI_LOOP_IN_LOOP_MAX_BYTES
        && callee_has_loop(callee)
        && !callee_is_inline_leaf(callee)
}

/// Whether `callee` is a sole-caller or tiny-fanout (`<= 2` callers) non-recursive iterator-style
/// callee (`1..=3` loops, `<= 2048 B`, `<= 320` ops, taking `&mut Struct` or by-value indirect
/// `Struct` iterator state) whose caller + callee stays within [`SPEED_SOLE_ITER_CALLER_CAP`],
/// unlocking PEA scalarization of the iterator state under `ReleaseSpeed`.
///
/// - Single-loop (`loops == 1`) callees require `IN_LOOP || IS_SOLE` so a non-sole 1-loop helper
///   at a non-loop site cannot bloat a small caller past `SPEED_MULTI_LOOP_IN_LOOP_MAX_BYTES`.
/// - Conditional in-loop sites require `IS_SOLE && !COLD_FALLBACK_SITE` and `loops <= 2, depth <= 2`.
/// - Heavy non-leaf looping helpers at shared in-loop sites fail closed via
///   [`is_heavy_non_leaf_in_loop_callee`].
pub(super) fn is_speed_sole_multi_loop_iter_callee(
    flags: SiteFlags,
    callee: &Func,
    callee_bytes: u64,
    caller_bytes: u64,
) -> bool {
    if flags.has(SiteFlags::CALLER_RECURSIVE)
        || flags.has(SiteFlags::COLD_DIVERGING)
        || !flags.has(SiteFlags::CALLEE_MUT_STRUCT_PARAM)
        || is_heavy_non_leaf_in_loop_callee(flags, callee, callee_bytes)
        || callee_bytes > SPEED_SOLE_ITER_MULTI_LOOP_MAX_BYTES
        || caller_bytes.saturating_add(callee_bytes) > SPEED_SOLE_ITER_CALLER_CAP
    {
        return false;
    }
    let cond_in_loop = flags.has(SiteFlags::CONDITIONAL_IN_LOOP);
    if cond_in_loop {
        if !flags.has(SiteFlags::IS_SOLE) || flags.has(SiteFlags::COLD_FALLBACK_SITE) {
            return false;
        }
    } else if !(flags.has(SiteFlags::IS_SOLE) || flags.has(SiteFlags::TINY_FANOUT)) {
        return false;
    }
    let (loops, depth) = callee_loop_shape(callee);
    if loops == 1 && !(flags.has(SiteFlags::IN_LOOP) || flags.has(SiteFlags::IS_SOLE)) {
        return false;
    }
    if cond_in_loop && (loops > 2 || depth > 2) {
        return false;
    }
    (1..=SPEED_SOLE_ITER_MULTI_LOOP_MAX_LOOPS).contains(&loops)
        && depth <= SPEED_SOLE_ITER_MULTI_LOOP_MAX_LOOPS
        && callee_total_ops(callee) <= SPEED_SOLE_ITER_MULTI_LOOP_MAX_OPS
}

/// Maximum hot-path JS byte footprint for a compact acyclic `&T`/`&mut T` leaf helper
/// (`CALLEE_HAS_REF_PARAM`, `<= 16` blocks, `<= 80` ops, 0 loops, `callee_is_inline_leaf`)
/// called inside a loop, protecting per-iteration ref/slot accessors (e.g. `node_size(&Node)`,
/// `content(&Node)`) from being stranded out-of-line by `SPEED_RECURSIVE_LOOP_CALLER_CAP` when
/// multi-arm SSA PIC or outer inlining inflates a recursive caller's probe size (still strictly
/// bounded by `SPEED_HOT_LOOP_CALLER_CAP`).
const SPEED_SMALL_IN_LOOP_REF_LEAF_FOOTPRINT: u64 = 768;
const SPEED_SMALL_IN_LOOP_REF_LEAF_MAX_BLOCKS: usize = 16;
const SPEED_SMALL_IN_LOOP_REF_LEAF_MAX_OPS: usize = 80;

/// Whether `callee_func` executes zero returning non-inline-std calls: every `OpKind::Call`
/// outside [`is_pure_inline_lowered_std_op`] sits strictly inside a diverging block
/// (`RTerm::Unreachable` or [`cold_diverging_blocks`], e.g. `panic_bounds_check`), excluding
/// slow-branch helpers and PIC closures that invoke real returning functions.
fn callee_has_no_returning_calls(callee_func: &Func) -> bool {
    use crate::jir::repr::{OpKind, RTerm};
    use crate::jir::semantic::CallSemantic;

    let is_real_call = |op: &crate::jir::repr::Op| {
        matches!(op.kind, OpKind::Call { .. })
            && !matches!(
                op.kind,
                OpKind::Call {
                    semantic: CallSemantic::Standard(std_op),
                    ..
                } if is_pure_inline_lowered_std_op(std_op)
            )
    };
    let any_non_unreach_call = callee_func
        .blocks
        .iter()
        .any(|b| !matches!(b.term, RTerm::Unreachable) && b.all_ops().any(is_real_call));
    if !any_non_unreach_call {
        return true;
    }
    let cfg = crate::opt::cfg::Cfg::of(callee_func);
    let looping = mires_object::index_vec::IndexVec::from(cfg.looping_blocks());
    let cold_div = cold_diverging_blocks(callee_func, &looping);
    callee_func
        .blocks
        .iter_enumerated()
        .all(|(bid, b)| cold_div[bid] || !b.all_ops().any(is_real_call))
}

/// Whether `callee_func` is a small call-free acyclic leaf (`<= SPEED_SMALL_IN_LOOP_LEAF_FOOTPRINT`,
/// or a compact `&T`/`&mut T` call-free acyclic leaf within
/// [`SPEED_SMALL_IN_LOOP_REF_LEAF_FOOTPRINT`], [`SPEED_SMALL_IN_LOOP_REF_LEAF_MAX_BLOCKS`], and
/// [`SPEED_SMALL_IN_LOOP_REF_LEAF_MAX_OPS`]) called inside a loop, protected from being stranded
/// out-of-line by recursive caller-size caps after multi-arm SSA PIC or outer inlining.
pub(super) fn is_speed_small_in_loop_leaf(
    flags: SiteFlags,
    callee_func: &Func,
    callee_bytes: u64,
) -> bool {
    if !flags.has(SiteFlags::IN_LOOP)
        || flags.has(SiteFlags::COLD_DIVERGING)
        || callee_has_loop(callee_func)
        || !callee_is_inline_leaf(callee_func)
    {
        return false;
    }
    let hot_bytes = callee_cold_block_hot_bytes(callee_func, callee_bytes);
    hot_bytes <= SPEED_SMALL_IN_LOOP_LEAF_FOOTPRINT
        || (flags.has(SiteFlags::CALLEE_HAS_REF_PARAM)
            && hot_bytes <= SPEED_SMALL_IN_LOOP_REF_LEAF_FOOTPRINT
            && callee_func.blocks.len() <= SPEED_SMALL_IN_LOOP_REF_LEAF_MAX_BLOCKS
            && callee_total_ops(callee_func) <= SPEED_SMALL_IN_LOOP_REF_LEAF_MAX_OPS
            && callee_has_no_returning_calls(callee_func))
}

/// Whether `callee` is a compact, loop-free, low-fanout aggregate constructor (`<= 768 B`) whose
/// returned PEA-eligible aggregate is consumed by a loop in a non-recursive caller (`<= 16 KiB`),
/// unlocking PEA, dead-field DCE, and GVN across the constructor boundary under `ReleaseSpeed`.
pub(super) fn is_speed_loop_consumed_agg_ctor(
    flags: SiteFlags,
    callee: &Func,
    callee_bytes: u64,
    caller_bytes: u64,
) -> bool {
    !flags.has(SiteFlags::CALLER_RECURSIVE)
        && !flags.has(SiteFlags::COLD_DIVERGING)
        && !flags.has(SiteFlags::COLD_FALLBACK_SITE)
        && flags.has(SiteFlags::LOOP_CONSUMED_AGG_CTOR)
        && !callee_has_loop(callee)
        && callee_bytes <= SPEED_LOOP_AGG_CTOR_MAX_BYTES
        && caller_bytes <= SPEED_CALLER_CAP
}

/// Maximum total JS byte footprint for a pure, call-free, 0-loop acyclic leaf with a fast entry
/// early-exit path bypassing a cold multi-way switch table (`cases.len() >= 4`, e.g. ASCII
/// fast-path character classification with a cold Unicode lookup switch).
const SPEED_COLD_SWITCH_LEAF_MAX_BYTES: u64 = 640;
/// Maximum estimated hot-path byte footprint (discounting blocks dominated by a cold non-entry
/// multi-way switch) for [`callee_cold_switch_fast_exit_hot_bytes`].
const SPEED_COLD_SWITCH_LEAF_MAX_HOT_BYTES: u64 = 256;

/// Estimates the hot-path byte footprint of a pure, call-free, invoke-free, 0-loop acyclic leaf
/// (`<= SPEED_COLD_SWITCH_LEAF_MAX_BYTES`) that has a short entry early-exit path (`<= 6` blocks)
/// to `RTerm::Return(_)` bypassing one or more cold non-entry multi-way `RTerm::Switch` blocks
/// (`cases.len() >= 4`, e.g., ASCII fast-path checks guarding a Unicode table `switch (c >>> 8)`).
///
/// Returns `Some(hot_bytes)` iff the discounted hot path stays within
/// [`SPEED_COLD_SWITCH_LEAF_MAX_HOT_BYTES`]; returns `None` for any callee containing calls,
/// invokes, throws, loops, an entry multi-way switch, or lacking a fast switch-free return path.
pub(super) fn callee_cold_switch_fast_exit_hot_bytes(
    callee: &Func,
    callee_bytes: u64,
) -> Option<u64> {
    use crate::jir::repr::{OpKind, RBlockId, RTerm};
    use crate::jir::semantic::DropGlue;

    if callee_bytes == 0
        || callee_bytes > SPEED_COLD_SWITCH_LEAF_MAX_BYTES
        || callee.blocks.len() < 3
        || callee_has_loop(callee)
    {
        return None;
    }

    let mut cold_switches: Vec<RBlockId> = Vec::new();
    for (bid, block) in callee.blocks.iter_enumerated() {
        for op in &block.plain_ops {
            match &op.kind {
                OpKind::Call { .. }
                | OpKind::Host { .. }
                | OpKind::Drop {
                    glue: DropGlue::Direct(_) | DropGlue::Dynamic,
                    ..
                } => return None,
                _ => {}
            }
        }
        match &block.term {
            RTerm::Invoke { .. } | RTerm::Throw(_) => return None,
            RTerm::Switch { cases, .. } if cases.len() >= 4 => {
                if bid == RBlockId(0) {
                    return None;
                }
                cold_switches.push(bid);
            }
            _ => {}
        }
    }
    if cold_switches.is_empty() {
        return None;
    }

    // Verify a compact entry early-exit path (`<= 6` blocks) reaches `Return(_)` without
    // passing through any cold multi-way switch block.
    let mut visited = vec![false; callee.blocks.len()];
    let mut work: Vec<(RBlockId, u8)> = vec![(RBlockId(0), 1)];
    visited[0] = true;
    let mut has_fast_exit = false;
    while let Some((cur, depth)) = work.pop() {
        if cold_switches.contains(&cur) {
            continue;
        }
        let block = &callee.blocks[cur];
        if matches!(block.term, RTerm::Return(_)) {
            has_fast_exit = true;
            break;
        }
        if depth >= 6 {
            continue;
        }
        for succ in block.term.successors() {
            let idx = succ.0 as usize;
            if idx < visited.len() && !visited[idx] && !cold_switches.contains(&succ) {
                visited[idx] = true;
                work.push((succ, depth + 1));
            }
        }
    }
    if !has_fast_exit {
        return None;
    }

    // Discount blocks dominated by any cold multi-way switch (the switch dispatcher itself and
    // its dedicated arms, leaving any shared fast-path `Return` merge block counted as hot).
    let cfg = crate::opt::cfg::Cfg::of(callee);
    let mut hot_weight = 0u64;
    let mut cold_weight = 0u64;
    for (bid, block) in callee.blocks.iter_enumerated() {
        if !cfg.doms.is_reachable(bid) {
            continue;
        }
        let switch_extra = match &block.term {
            RTerm::Switch { cases, .. } => cases.len() as u64,
            _ => 0,
        };
        let w = (block.op_count() as u64)
            .saturating_add(1)
            .saturating_add(switch_extra);
        let dominated_by_cold_switch = cold_switches
            .iter()
            .any(|&sw| cfg.doms.is_reachable(sw) && cfg.doms.dominates(sw, bid));
        if dominated_by_cold_switch {
            cold_weight = cold_weight.saturating_add(w);
        } else {
            hot_weight = hot_weight.saturating_add(w);
        }
    }
    if hot_weight == 0 || cold_weight == 0 {
        return None;
    }
    let total = hot_weight.saturating_add(cold_weight);
    let hot_bytes = callee_bytes
        .saturating_mul(hot_weight)
        .checked_div(total)
        .unwrap_or(callee_bytes)
        .max(callee_bytes / 4);
    (hot_bytes <= SPEED_COLD_SWITCH_LEAF_MAX_HOT_BYTES).then_some(hot_bytes)
}

/// Whether `callee` is a pure call-free acyclic leaf with a fast entry early-exit path bypassing
/// a cold multi-way lookup switch (e.g. ASCII fast-path character classifiers with a cold Unicode
/// switch table), eligible for budget-free speed-first inlining into loops, compact callers,
/// recursive loop callers, and parent wrappers of sole closures.
pub(super) fn is_speed_cold_switch_fast_exit_leaf(
    flags: SiteFlags,
    callee: &Func,
    callee_bytes: u64,
    caller_bytes: u64,
) -> bool {
    if flags.has(SiteFlags::COLD_DIVERGING)
        || callee_cold_switch_fast_exit_hot_bytes(callee, callee_bytes).is_none()
    {
        return false;
    }
    let in_loop = flags.has(SiteFlags::IN_LOOP);
    let allow_cold_site = in_loop
        || !flags.has(SiteFlags::COLD_FALLBACK_SITE)
        || (flags.has(SiteFlags::IS_SOLE) && flags.has(SiteFlags::CALLEE_IS_CLOSURE));
    if !allow_cold_site {
        return false;
    }
    if flags.has(SiteFlags::CALLER_RECURSIVE) {
        let cap = if in_loop {
            SPEED_RECURSIVE_LOOP_CALLER_CAP
        } else {
            SPEED_RECURSIVE_CALLER_CAP
        };
        caller_bytes <= cap
    } else if in_loop {
        caller_bytes <= SPEED_HOT_LOOP_CALLER_CAP
    } else {
        caller_bytes <= SPEED_NON_LOOP_GROWTH_CAP
    }
}

/// Whether `callee` is a compact 0-loop acyclic inline leaf (`<= 512 B` hot footprint) with a
/// loop-free, call-free entry early-exit fast path (e.g. an ASCII fast-path character classifier
/// with a cold Unicode branch, or a fast-`Ok` / cold-`Err(format!(...))` validator) called from a
/// compact non-recursive caller (`<= SPEED_EARLY_EXIT_SINGLE_LOOP_CALLER_CAP`) outside cold sites.
pub(super) fn is_speed_early_exit_acyclic_leaf(
    flags: SiteFlags,
    callee: &Func,
    callee_bytes: u64,
    caller_bytes: u64,
) -> bool {
    let hot_bytes = callee_cold_block_hot_bytes(callee, callee_bytes);
    !flags.has(SiteFlags::CALLER_RECURSIVE)
        && !flags.has(SiteFlags::COLD_DIVERGING)
        && !flags.has(SiteFlags::COLD_FALLBACK_SITE)
        && hot_bytes <= 512
        && caller_bytes <= SPEED_EARLY_EXIT_SINGLE_LOOP_CALLER_CAP
        && !callee_has_loop(callee)
        && callee_is_inline_leaf(callee)
        && callee_has_entry_early_exit(callee)
}

/// Whether `callee` is a compact single-loop inline leaf (`<= SPEED_EARLY_EXIT_SINGLE_LOOP_MAX_BYTES`,
/// `1` natural loop) with a loop-free, call-free entry early-exit path called from a compact
/// non-recursive caller (`<= 2_048 B`) outside a cold fallback or diverging block under `ReleaseSpeed`.
pub(super) fn is_speed_early_exit_single_loop_leaf(
    flags: SiteFlags,
    callee: &Func,
    callee_bytes: u64,
    caller_bytes: u64,
) -> bool {
    !flags.has(SiteFlags::CALLER_RECURSIVE)
        && !flags.has(SiteFlags::COLD_DIVERGING)
        && !flags.has(SiteFlags::COLD_FALLBACK_SITE)
        && callee_bytes <= SPEED_EARLY_EXIT_SINGLE_LOOP_MAX_BYTES
        && caller_bytes <= SPEED_EARLY_EXIT_SINGLE_LOOP_CALLER_CAP
        && callee_is_inline_leaf(callee)
        && callee_loop_shape(callee).0 == 1
        && callee_has_entry_early_exit(callee)
}

/// Whether `callee` is a compact single-loop inline leaf (`<= SPEED_CONST_BOUND_SINGLE_LOOP_MAX_BYTES`,
/// `callee_loop_shape == (1, 1)`) invoked with a small constant integer argument (`0..=4`) from a
/// non-recursive caller (`<= SPEED_CONST_BOUND_SINGLE_LOOP_CALLER_CAP`) outside a cold fallback or
/// diverging block under `ReleaseSpeed`, exposing zero-trip folding and small-array scalarization.
pub(super) fn is_speed_const_arg_single_loop_leaf(
    flags: SiteFlags,
    callee: &Func,
    callee_bytes: u64,
    caller_bytes: u64,
) -> bool {
    !flags.has(SiteFlags::CALLER_RECURSIVE)
        && !flags.has(SiteFlags::COLD_DIVERGING)
        && !flags.has(SiteFlags::COLD_FALLBACK_SITE)
        && flags.has(SiteFlags::SMALL_CONST_INT_ARG)
        && callee_bytes <= SPEED_CONST_BOUND_SINGLE_LOOP_MAX_BYTES
        && caller_bytes <= SPEED_CONST_BOUND_SINGLE_LOOP_CALLER_CAP
        && callee_is_inline_leaf(callee)
        && callee_loop_shape(callee) == (1, 1)
}

/// Recursive-caller size ceiling for a fast-exit closure-taking helper under `ReleaseSpeed`:
/// sole-caller wrappers eliminate their standalone declaration (~zero net program growth) and
/// receive [`SPEED_SOLE_CLOSURE_RECURSIVE_CALLER_CAP`], while shared helpers stay bounded by
/// [`SPEED_RECURSIVE_LOOP_CALLER_CAP`].
#[inline]
pub(super) const fn speed_fast_exit_closure_recursive_cap(is_sole: bool) -> u64 {
    if is_sole {
        SPEED_SOLE_CLOSURE_RECURSIVE_CALLER_CAP
    } else {
        SPEED_RECURSIVE_LOOP_CALLER_CAP
    }
}

/// Site-aware heavy multi-loop check: rejects heavy multi-loop bodies at loop sites (except for
/// bounded sole-caller/tiny-fanout `&mut Struct` iterator callees qualifying for
/// [`is_speed_sole_multi_loop_iter_callee`]) as well as shared heavy non-leaf looping callees
/// via [`is_heavy_non_leaf_in_loop_callee`].
pub(super) fn callee_is_heavy_multi_loop_for_site(
    flags: SiteFlags,
    callee: &Func,
    callee_bytes: u64,
    caller_bytes: u64,
) -> bool {
    is_heavy_non_leaf_in_loop_callee(flags, callee, callee_bytes)
        || (callee_is_heavy_multi_loop(callee, callee_bytes)
            && !is_speed_sole_multi_loop_iter_callee(flags, callee, callee_bytes, caller_bytes))
}

/// Whether `callee` is a compact acyclic closure-taking helper with a fast-exit branch whose
/// inlining eliminates per-call closure-capture tuple allocation under `ReleaseSpeed`.
pub(super) fn is_speed_fast_exit_closure_helper(
    flags: SiteFlags,
    callee: &Func,
    callee_bytes: u64,
    caller_bytes: u64,
) -> bool {
    if flags.has(SiteFlags::COLD_DIVERGING)
        || flags.has(SiteFlags::COLD_FALLBACK_SITE)
        || !flags.has(SiteFlags::CALLEE_TAKES_CLOSURE)
        || callee_has_loop(callee)
        || !callee_has_fast_exit_closure_path(callee)
    {
        return false;
    }
    let caller_recursive = flags.has(SiteFlags::CALLER_RECURSIVE);
    if flags.has(SiteFlags::IS_SOLE) {
        let cap = if caller_recursive {
            speed_fast_exit_closure_recursive_cap(true)
        } else {
            SPEED_CALLER_CAP
        };
        callee_bytes <= SPEED_SOLE_CLOSURE_HELPER_FOOTPRINT && caller_bytes <= cap
    } else {
        let cap = if caller_recursive {
            speed_fast_exit_closure_recursive_cap(false)
        } else {
            SPEED_NON_LOOP_GROWTH_CAP
        };
        callee_bytes <= SPEED_FAST_EXIT_CLOSURE_HELPER_FOOTPRINT && caller_bytes <= cap
    }
}

/// Whether a callee qualifies for the speed-first hot-loop exemption (standard leaf up to
/// `SPEED_LOOP_CALLEE_FOOTPRINT`, or a multi-return spill-avoiding leaf/wrapper).
pub(super) fn is_speed_hot_loop_callee(
    callee_func: &Func,
    callee_bytes: u64,
    callee_has_multi_ret: bool,
    conditional_in_loop: bool,
) -> bool {
    let (loop_count, max_depth) = callee_loop_shape(callee_func);
    if shape_is_heavy_multi_loop(callee_func, callee_bytes, loop_count, max_depth)
        || (conditional_in_loop
            && loop_count >= 2
            && !(callee_bytes <= SPEED_EARLY_EXIT_MULTI_LOOP_MAX_BYTES
                && loop_count == 2
                && max_depth <= 2
                && callee_has_entry_early_exit(callee_func)))
    {
        return false;
    }
    let hot_bytes = callee_cold_block_hot_bytes(callee_func, callee_bytes);
    let callee_is_leaf = callee_is_inline_leaf(callee_func);
    (callee_is_leaf
        && (hot_bytes <= SPEED_LOOP_CALLEE_FOOTPRINT
            || (hot_bytes <= SPEED_SINGLE_LOOP_LEAF_IN_LOOP_FOOTPRINT
                && (loop_count, max_depth) == (1, 1))))
        || (callee_has_multi_ret
            && ((callee_is_leaf && hot_bytes <= SPEED_MULTI_RET_LOOP_FOOTPRINT)
                || (callee_is_single_call_wrapper(callee_func)
                    && hot_bytes <= SPEED_MULTI_RET_WRAPPER_FOOTPRINT)))
}

/// Maximum caller JS byte size treated as a small hot helper for V8 TurboFan's
/// `--max-inlined-bytecode-size` (~460 B) cliff protection.
pub(super) const SPEED_V8_SMALL_CALLER_BYTES: u64 = 280;
/// Post-inline byte ceiling keeping small hot helpers below V8 TurboFan's ~460 B inlining cliff
/// when evaluating cold/fallback sole-caller or conditional multi-loop sites.
pub(super) const SPEED_V8_HOT_HELPER_CLIFF: u64 = 420;
/// Minimum caller growth delta required before V8 hot-helper cliff protection rejects a cold site.
pub(super) const SPEED_V8_CLIFF_MIN_DELTA: i64 = 140;

/// Non-looping, non-recursive caller growth cap under `ReleaseSpeed`, keeping straight-line cold
/// functions within V8 TurboFan's fast tier-up size range (~4.5 KiB) while preserving loop-nested,
/// recursive, `repr_sole_exempt`, shrinking, tiny-delta (`<= 128 B`), and compact `#[inline(always)]`
/// acyclic helper inlines.
pub(super) const SPEED_NON_LOOP_GROWTH_CAP: u64 = 4_608;
pub(super) const SPEED_NON_LOOP_TINY_DELTA: i64 = 128;
/// Maximum footprint for a compact acyclic `#[inline(always)]` helper allowed past
/// `SPEED_NON_LOOP_GROWTH_CAP` up to `SPEED_CALLER_CAP` when its per-site growth stays within
/// `SPEED_NON_LOOP_INLINE_ALWAYS_DELTA`.
pub(super) const SPEED_NON_LOOP_INLINE_ALWAYS_FOOTPRINT: u64 = 512;
/// Per-site byte-growth cap for compact acyclic `#[inline(always)]` helpers past
/// `SPEED_NON_LOOP_GROWTH_CAP`.
pub(super) const SPEED_NON_LOOP_INLINE_ALWAYS_DELTA: i64 = 256;

/// Whether `callee_func` is a compact acyclic `#[inline(always)]` helper eligible for bounded
/// non-loop expansion past `SPEED_NON_LOOP_GROWTH_CAP` (e.g., host-object constructors / thin
/// builder wrappers).
pub(super) fn is_compact_inline_always_non_loop_helper(
    callee_func: &Func,
    callee_bytes: u64,
) -> bool {
    callee_func.sig.abi.inline.is_always()
        && !callee_has_loop(callee_func)
        && callee_bytes <= SPEED_NON_LOOP_INLINE_ALWAYS_FOOTPRINT
}

/// Whether `callee_func` is a straight-line acyclic `#[inline(always)]` single-`HostPayload::Extern`
/// forwarding wrapper (`<= SPEED_NON_LOOP_INLINE_ALWAYS_FOOTPRINT` bytes, `<= 16` blocks, `<= 64`
/// ops, no invokes or branches — e.g. `Object.assign(target, source)` whose ThinLTO unsimplified
/// probe includes thin marker/codec wrappers before post-inline collapse).
///
/// Allowing these wrappers past `SPEED_NON_LOOP_GROWTH_CAP` up to `SPEED_CALLER_CAP` (bounded by
/// `delta <= SPEED_NON_LOOP_INLINE_ALWAYS_FOOTPRINT`) unlocks downstream host-object literal
/// fusion without opening regular non-extern callees past `SPEED_NON_LOOP_INLINE_ALWAYS_DELTA`.
pub(super) fn is_straight_line_host_extern_inline_always_wrapper(
    callee_func: &Func,
    callee_bytes: u64,
) -> bool {
    use crate::jir::repr::{OpKind, RBlockId, RTerm};
    use crate::jir::semantic::{CallSemantic, HostPayload};

    if !callee_func.sig.abi.inline.is_always()
        || callee_bytes > SPEED_NON_LOOP_INLINE_ALWAYS_FOOTPRINT
        || callee_func.blocks.is_empty()
        || callee_func.blocks.len() > 16
        || callee_func.has_invoke()
    {
        return false;
    }
    let mut visited = vec![false; callee_func.blocks.len()];
    let mut cur = RBlockId(0);
    let mut extern_host_ops = 0usize;
    let mut total_ops = 0usize;
    loop {
        let idx = cur.0 as usize;
        if idx >= visited.len() || visited[idx] {
            return false;
        }
        visited[idx] = true;
        let block = &callee_func.blocks[cur];
        total_ops += block.plain_ops.len();
        if total_ops > 64 {
            return false;
        }
        for op in &block.plain_ops {
            if matches!(
                op.kind,
                OpKind::Call {
                    semantic: CallSemantic::Host(HostPayload::Extern(_)),
                    ..
                } | OpKind::Host {
                    payload: HostPayload::Extern(_),
                    ..
                }
            ) {
                extern_host_ops += 1;
            }
        }
        match &block.term {
            RTerm::Goto(target) => cur = target.block,
            RTerm::Return(_) => break,
            _ => return false,
        }
    }
    extern_host_ops == 1
}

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
    /// Initial `growth` when this `CostModel` instance was constructed (worker baseline).
    pub(super) start_growth: i64,
    /// Minimum `(growth_before - start_growth) + charge` (or `growth_before - start_growth` for
    /// `speed_budget_exceeded() == true`) across all program-budget rejections in this instance.
    min_rejected_budget_delta: Cell<Option<i64>>,
    /// Maximum `growth_before - start_growth` observed when `speed_budget_exceeded()` returned
    /// `false` under `SpeedFirst`.
    max_speed_ok_delta: Cell<Option<i64>>,
    /// Per-run `MIRES_O_DEBUG_FUNC` filter captured once in [`CostModel::new`].
    pub(super) debug_func_filter: Option<Arc<str>>,
}

/// Compact bitflags capturing call-site, caller, and callee properties shared across
/// [`SiteCapQuery`], [`SpeedExemptQuery`], [`SiteCostInput`], and worker batch summaries.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(super) struct SiteFlags(u32);

impl SiteFlags {
    pub(super) const IS_SOLE: u32 = 1 << 0;
    pub(super) const CALLER_RECURSIVE: u32 = 1 << 1;
    pub(super) const IN_LOOP: u32 = 1 << 2;
    pub(super) const CONDITIONAL_IN_LOOP: u32 = 1 << 3;
    pub(super) const HAS_TRACK_CALLER: u32 = 1 << 4;
    pub(super) const TRIVIAL_LEAF: u32 = 1 << 5;
    pub(super) const ITERATOR_STEP: u32 = 1 << 6;
    pub(super) const REPR_SOLE_EXEMPT: u32 = 1 << 7;
    pub(super) const COLD_DIVERGING: u32 = 1 << 8;
    pub(super) const CALLEE_HAS_MULTI_RET: u32 = 1 << 9;
    pub(super) const FLAT_MUTATOR: u32 = 1 << 10;
    pub(super) const CALLEE_IS_CLOSURE: u32 = 1 << 11;
    pub(super) const CALLEE_TAKES_CLOSURE: u32 = 1 << 12;
    pub(super) const COLD_FALLBACK_SITE: u32 = 1 << 13;
    pub(super) const CALLEE_HAS_REF_PARAM: u32 = 1 << 14;
    pub(super) const CALLEE_MUT_STRUCT_PARAM: u32 = 1 << 15;
    pub(super) const TINY_FANOUT: u32 = 1 << 16;
    pub(super) const LOOP_CONSUMED_AGG_CTOR: u32 = 1 << 17;
    pub(super) const SMALL_CONST_INT_ARG: u32 = 1 << 18;

    #[inline]
    pub(super) const fn has(self, flag: u32) -> bool {
        (self.0 & flag) != 0
    }

    #[inline]
    pub(super) const fn with_if(self, flag: u32, cond: bool) -> Self {
        if cond {
            Self(self.0 | flag)
        } else {
            Self(self.0 & !flag)
        }
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn set(&mut self, flag: u32, cond: bool) {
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

/// Detailed reason a candidate site failed [`CostModel::evaluate_site_detailed`], separating
/// caller-local cap rejections from whole-program growth-budget rejections.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum SiteReject {
    LocalCap(InlineDecline),
    ProgramBudget { decline: InlineDecline, charge: i64 },
}

impl SiteReject {
    #[inline]
    pub(super) const fn decline(self) -> InlineDecline {
        match self {
            Self::LocalCap(decline) | Self::ProgramBudget { decline, .. } => decline,
        }
    }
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
            start_growth: 0,
            min_rejected_budget_delta: Cell::new(None),
            max_speed_ok_delta: Cell::new(None),
            debug_func_filter: crate::env::read_knob(crate::env::EnvKnob::ODebugFunc)
                .map(Arc::<str>::from),
        }
    }

    pub(super) fn for_worker(
        policy: CostPolicy,
        budget: u64,
        start_growth: i64,
        debug_func_filter: Option<Arc<str>>,
    ) -> Self {
        Self {
            policy,
            budget,
            growth: start_growth,
            start_growth,
            min_rejected_budget_delta: Cell::new(None),
            max_speed_ok_delta: Cell::new(None),
            debug_func_filter,
        }
    }

    #[inline]
    fn record_rejected_budget_delta(&self, delta: i64) {
        let next = match self.min_rejected_budget_delta.get() {
            Some(cur) => cur.min(delta),
            None => delta,
        };
        self.min_rejected_budget_delta.set(Some(next));
    }

    #[inline]
    pub(super) fn min_rejected_budget_delta(&self) -> Option<i64> {
        self.min_rejected_budget_delta.get()
    }

    #[inline]
    pub(super) fn max_speed_ok_delta(&self) -> Option<i64> {
        self.max_speed_ok_delta.get()
    }

    pub(super) const fn is_speed(&self) -> bool {
        self.policy.is_speed()
    }

    /// True under `SpeedFirst` once `growth` has strictly exceeded `budget` (e.g. via
    /// `GrowthOnly` hot-loop inlines), guaranteeing every non-exempt `charge >= 0` site will fail
    /// the program-budget gate regardless of post-clean byte count.
    pub(super) fn speed_budget_exceeded(&self) -> bool {
        if !self.is_speed() {
            return false;
        }
        let delta = self.growth - self.start_growth;
        if self.growth > self.budget as i64 {
            self.record_rejected_budget_delta(delta);
            true
        } else {
            let next = match self.max_speed_ok_delta.get() {
                Some(cur) => cur.max(delta),
                None => delta,
            };
            self.max_speed_ok_delta.set(Some(next));
            false
        }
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
        let sole_multi_loop_iter =
            is_speed_sole_multi_loop_iter_callee(f, q.callee_func, q.callee_bytes, q.caller_bytes);
        let loop_consumed_agg_ctor =
            is_speed_loop_consumed_agg_ctor(f, q.callee_func, q.callee_bytes, q.caller_bytes);
        let early_exit_single_loop_leaf =
            is_speed_early_exit_single_loop_leaf(f, q.callee_func, q.callee_bytes, q.caller_bytes);
        let early_exit_acyclic_leaf =
            is_speed_early_exit_acyclic_leaf(f, q.callee_func, q.callee_bytes, q.caller_bytes);
        let cold_switch_fast_exit_leaf =
            is_speed_cold_switch_fast_exit_leaf(f, q.callee_func, q.callee_bytes, q.caller_bytes);
        let hot_callee_bytes = callee_cold_block_hot_bytes(q.callee_func, q.callee_bytes);
        let const_arg_single_loop_leaf =
            is_speed_const_arg_single_loop_leaf(f, q.callee_func, q.callee_bytes, q.caller_bytes);
        let fast_exit_closure_helper =
            is_speed_fast_exit_closure_helper(f, q.callee_func, q.callee_bytes, q.caller_bytes);
        let cold_branch_multi_loop = in_loop
            && (callee_is_heavy_multi_loop_for_site(
                f,
                q.callee_func,
                q.callee_bytes,
                q.caller_bytes,
            ) || is_blocked_conditional_multi_loop_for_site(
                f,
                q.callee_func,
                q.callee_bytes,
                q.caller_bytes,
            ));
        let speed_tiny_exempt = is_speed_tiny_exempt(
            q.callee_func,
            q.callee_bytes,
            f.has(SiteFlags::TRIVIAL_LEAF),
        );
        let caller_recursive = f.has(SiteFlags::CALLER_RECURSIVE);
        let tiny_for_recursive = speed_tiny_exempt
            || is_speed_small_in_loop_leaf(f, q.callee_func, q.callee_bytes)
            || callee_is_tiny_for_recursive_caller(q.callee_func)
            || (is_sole && callee_is_tiny_sole_mutual_helper(q.callee_func));
        let flat_mutator_exempt =
            f.has(SiteFlags::FLAT_MUTATOR) && q.callee_bytes <= SPEED_FLAT_MUTATOR_FOOTPRINT;
        let speed_hot_loop = in_loop
            && !cold_branch_multi_loop
            && (sole_multi_loop_iter
                || is_speed_hot_loop_callee(
                    q.callee_func,
                    q.callee_bytes,
                    f.has(SiteFlags::CALLEE_HAS_MULTI_RET),
                    conditional_in_loop,
                ));
        let speed_tiny_leaf = speed_tiny_exempt
            || (callee_is_leaf
                && (hot_callee_bytes <= 180
                    || ((q.callee_func.sig.abi.inline.wants_inline()
                        || f.has(SiteFlags::HAS_TRACK_CALLER))
                        && hot_callee_bytes <= 384)));
        let rec_caller_cap = if fast_exit_closure_helper {
            speed_fast_exit_closure_recursive_cap(is_sole)
        } else {
            speed_recursive_caller_cap(in_loop, q.callee_func, q.callee_bytes)
        };
        let loop_acyclic_helper = in_loop
            && !cold_branch_multi_loop
            && !callee_has_loop(q.callee_func)
            && hot_callee_bytes <= SPEED_LOOP_ACYCLIC_HELPER_FOOTPRINT;
        let compact_single_loop_leaf = in_loop
            && !cold_branch_multi_loop
            && is_compact_single_loop_leaf(q.callee_func, hot_callee_bytes);
        let speed_sole_loop = (is_sole
            && ((in_loop
                && !cold_branch_multi_loop
                && (q.callee_bytes <= SPEED_LOOP_CALLEE_FOOTPRINT || loop_acyclic_helper))
                || (caller_recursive
                    && (loop_acyclic_helper
                        || compact_single_loop_leaf
                        || q.callee_bytes <= SPEED_SOLE_RECURSIVE_FOOTPRINT)
                    && (tiny_for_recursive || q.caller_bytes <= rec_caller_cap))))
            || sole_multi_loop_iter;
        let speed_recursive_loop_helper = caller_recursive
            && (loop_acyclic_helper || compact_single_loop_leaf)
            && (tiny_for_recursive || q.caller_bytes <= rec_caller_cap);
        let hot_loop_closure_helper = loop_acyclic_helper && f.has(SiteFlags::CALLEE_TAKES_CLOSURE);
        let single_loop_closure_helper =
            is_speed_single_loop_closure_helper(f, q.callee_func, q.callee_bytes, q.caller_bytes);
        let repr_sole_exempt = f.has(SiteFlags::REPR_SOLE_EXEMPT)
            && is_sole
            && q.callee_bytes <= SPEED_REPR_SOLE_CALLEE_FOOTPRINT
            && q.caller_bytes <= SPEED_REPR_SOLE_CALLER_CAP;
        let speed_budget_free = speed_hot_loop
            || speed_tiny_leaf
            || speed_sole_loop
            || speed_recursive_loop_helper
            || hot_loop_closure_helper
            || single_loop_closure_helper
            || fast_exit_closure_helper
            || loop_consumed_agg_ctor
            || early_exit_single_loop_leaf
            || early_exit_acyclic_leaf
            || cold_switch_fast_exit_leaf
            || const_arg_single_loop_leaf
            || repr_sole_exempt
            || flat_mutator_exempt;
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

    /// Whether a cold/fallback sole-caller or conditional multi-loop inline would push a small
    /// hot helper (`<= SPEED_V8_SMALL_CALLER_BYTES`) past V8 TurboFan's ~460 B inlining cliff.
    pub(super) fn v8_hot_helper_cliff_capped(
        &self,
        flags: SiteFlags,
        callee_func: &Func,
        exempt: bool,
        caller_bytes: u64,
        after: u64,
    ) -> bool {
        let delta = after as i64 - caller_bytes as i64;
        self.is_speed()
            && !flags.has(SiteFlags::IN_LOOP)
            && !flags.has(SiteFlags::CALLER_RECURSIVE)
            && !exempt
            && !callee_func.sig.abi.inline.is_always()
            && caller_bytes <= SPEED_V8_SMALL_CALLER_BYTES
            && after > SPEED_V8_HOT_HELPER_CLIFF
            && delta > SPEED_V8_CLIFF_MIN_DELTA
            && flags.has(SiteFlags::COLD_FALLBACK_SITE)
            && (flags.has(SiteFlags::IS_SOLE) || callee_is_multi_loop(callee_func))
    }

    fn effective_callee_bytes(
        &self,
        input: &SiteCostInput<'_>,
        facts: SpeedExemptFacts,
        flat_mutator_exempt: bool,
        hot_loop_closure: bool,
        hot_loop_closure_helper: bool,
    ) -> u64 {
        let speed_sole_loop = facts.has(SpeedExemptFacts::SPEED_SOLE_LOOP);
        let repr_sole_exempt = facts.has(SpeedExemptFacts::REPR_SOLE_EXEMPT);
        let speed_tiny_leaf = facts.has(SpeedExemptFacts::SPEED_TINY_LEAF);
        if speed_sole_loop || repr_sole_exempt || hot_loop_closure || hot_loop_closure_helper {
            input.callee_bytes.saturating_add(256)
        } else if self.is_speed()
            && (input.site.has_track_caller
                || input.flags.has(SiteFlags::IS_SOLE)
                || speed_tiny_leaf
                || flat_mutator_exempt
                || matches!(input.criterion, Criterion::LoopVirtualizable))
        {
            input.callee_bytes.saturating_add(96)
        } else {
            input.callee_bytes
        }
    }

    #[cfg(test)]
    pub(super) fn evaluate_site(
        &self,
        input: &SiteCostInput<'_>,
    ) -> Result<BudgetTicket, InlineDecline> {
        self.evaluate_site_detailed(input)
            .map_err(SiteReject::decline)
    }

    #[expect(
        clippy::too_many_lines,
        reason = "keeps all speed/size inline site gates and decline reasons in one coherent decision table"
    )]
    pub(super) fn evaluate_site_detailed(
        &self,
        input: &SiteCostInput<'_>,
    ) -> Result<BudgetTicket, SiteReject> {
        let speed = self.is_speed();
        let f = input.flags;
        let is_sole = f.has(SiteFlags::IS_SOLE);
        let caller_recursive = f.has(SiteFlags::CALLER_RECURSIVE);
        let in_loop = f.has(SiteFlags::IN_LOOP);
        let trivial_leaf = f.has(SiteFlags::TRIVIAL_LEAF);
        if speed && f.has(SiteFlags::COLD_DIVERGING) {
            return Err(SiteReject::LocalCap(InlineDecline::CostRejected));
        }
        let delta = input.after as i64 - input.bytes as i64;
        let net = delta.saturating_sub(input.removed.min(i64::MAX as u64) as i64);
        let sole_multi_loop_iter = speed
            && is_speed_sole_multi_loop_iter_callee(
                f,
                input.callee_func,
                input.callee_bytes,
                input.bytes,
            );
        let loop_consumed_agg_ctor = speed
            && is_speed_loop_consumed_agg_ctor(
                f,
                input.callee_func,
                input.callee_bytes,
                input.bytes,
            );
        let early_exit_single_loop_leaf = speed
            && is_speed_early_exit_single_loop_leaf(
                f,
                input.callee_func,
                input.callee_bytes,
                input.bytes,
            );
        let early_exit_acyclic_leaf = speed
            && is_speed_early_exit_acyclic_leaf(
                f,
                input.callee_func,
                input.callee_bytes,
                input.bytes,
            );
        let cold_switch_fast_exit_leaf = speed
            && is_speed_cold_switch_fast_exit_leaf(
                f,
                input.callee_func,
                input.callee_bytes,
                input.bytes,
            );
        let const_arg_single_loop_leaf = speed
            && is_speed_const_arg_single_loop_leaf(
                f,
                input.callee_func,
                input.callee_bytes,
                input.bytes,
            );
        let fast_exit_closure_helper = speed
            && is_speed_fast_exit_closure_helper(
                f,
                input.callee_func,
                input.callee_bytes,
                input.bytes,
            );
        let tiny_for_recursive = speed
            && caller_recursive
            && (is_speed_tiny_exempt(input.callee_func, input.callee_bytes, trivial_leaf)
                || is_speed_small_in_loop_leaf(f, input.callee_func, input.callee_bytes)
                || (in_loop && cold_switch_fast_exit_leaf)
                || callee_is_tiny_for_recursive_caller(input.callee_func)
                || (is_sole && callee_is_tiny_sole_mutual_helper(input.callee_func)));
        let rec_caller_cap = if fast_exit_closure_helper {
            speed_fast_exit_closure_recursive_cap(is_sole)
        } else {
            speed_recursive_caller_cap(in_loop, input.callee_func, input.callee_bytes)
        };
        if speed && caller_recursive && !tiny_for_recursive && delta > 0 {
            let max_rec_callee = if fast_exit_closure_helper && is_sole {
                SPEED_SOLE_CLOSURE_HELPER_FOOTPRINT
            } else if input.callee_func.sig.abi.inline.wants_inline()
                || (is_sole && f.has(SiteFlags::CALLEE_IS_CLOSURE))
                || fast_exit_closure_helper
            {
                SPEED_RECURSIVE_HINT_CALLEE_CAP
            } else {
                SPEED_RECURSIVE_CALLEE_CAP
            };
            if input.after > rec_caller_cap || (!in_loop && input.callee_bytes > max_rec_callee) {
                return Err(SiteReject::LocalCap(InlineDecline::CostRejected));
            }
        }
        let heavy_multi_loop_for_site = speed
            && in_loop
            && callee_is_heavy_multi_loop_for_site(
                f,
                input.callee_func,
                input.callee_bytes,
                input.bytes,
            );
        let blocked_cond_multi_loop_for_site = speed
            && in_loop
            && is_blocked_conditional_multi_loop_for_site(
                f,
                input.callee_func,
                input.callee_bytes,
                input.bytes,
            );
        if heavy_multi_loop_for_site
            || (blocked_cond_multi_loop_for_site
                && input.callee_bytes > SPEED_LOOP_CALLEE_FOOTPRINT)
        {
            return Err(SiteReject::LocalCap(InlineDecline::CostRejected));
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
        let repr_sole_exempt = facts.has(SpeedExemptFacts::REPR_SOLE_EXEMPT);
        let speed_budget_free = facts.has(SpeedExemptFacts::SPEED_BUDGET_FREE);
        let flat_mutator_exempt = speed
            && f.has(SiteFlags::FLAT_MUTATOR)
            && input.callee_bytes <= SPEED_FLAT_MUTATOR_FOOTPRINT
            && input.bytes <= SPEED_SMALL_SOLE_CALLER_CAP;
        let cold_branch_multi_loop =
            in_loop && (heavy_multi_loop_for_site || blocked_cond_multi_loop_for_site);
        if self.v8_hot_helper_cliff_capped(
            f,
            input.callee_func,
            speed_tiny_exempt
                || repr_sole_exempt
                || flat_mutator_exempt
                || (cold_switch_fast_exit_leaf && is_sole && f.has(SiteFlags::CALLEE_IS_CLOSURE)),
            input.bytes,
            input.after,
        ) {
            return Err(SiteReject::LocalCap(InlineDecline::CostRejected));
        }
        let hot_loop_closure = speed
            && in_loop
            && !caller_recursive
            && !cold_branch_multi_loop
            && f.has(SiteFlags::CALLEE_IS_CLOSURE)
            && input.callee_bytes <= SPEED_HOT_LOOP_CLOSURE_FOOTPRINT;
        let hot_loop_closure_helper = speed
            && in_loop
            && !caller_recursive
            && !cold_branch_multi_loop
            && !callee_has_loop(input.callee_func)
            && f.has(SiteFlags::CALLEE_TAKES_CLOSURE)
            && input.callee_bytes <= SPEED_LOOP_ACYCLIC_HELPER_FOOTPRINT;
        let single_loop_closure_helper = speed
            && is_speed_single_loop_closure_helper(
                f.with_if(SiteFlags::CALLER_RECURSIVE, caller_recursive),
                input.callee_func,
                input.callee_bytes,
                input.bytes,
            );
        let effective_callee_bytes = self.effective_callee_bytes(
            input,
            facts,
            flat_mutator_exempt
                || early_exit_single_loop_leaf
                || early_exit_acyclic_leaf
                || cold_switch_fast_exit_leaf
                || const_arg_single_loop_leaf,
            hot_loop_closure,
            hot_loop_closure_helper
                || single_loop_closure_helper
                || fast_exit_closure_helper
                || loop_consumed_agg_ctor,
        );

        let small_sole_exempt = speed
            && is_sole
            && !cold_branch_multi_loop
            && (in_loop
                || (caller_recursive && (tiny_for_recursive || input.after <= rec_caller_cap))
                || delta <= SPEED_NON_LOOP_TINY_DELTA
                || input.after <= SPEED_NON_LOOP_GROWTH_CAP)
            && input.callee_bytes <= 512
            && input.bytes <= SPEED_SMALL_SOLE_CALLER_CAP;
        let small_inline_always_sole_shrink = is_sole
            && net <= 0
            && input.callee_func.sig.abi.inline.is_always()
            && delta <= 512
            && input.after <= SPEED_CALLER_CAP;
        let compact_inline_always =
            (is_compact_inline_always_non_loop_helper(input.callee_func, input.callee_bytes)
                && delta <= SPEED_NON_LOOP_INLINE_ALWAYS_DELTA
                && input.after <= SPEED_CALLER_CAP)
                || (is_straight_line_host_extern_inline_always_wrapper(
                    input.callee_func,
                    input.callee_bytes,
                ) && delta <= SPEED_NON_LOOP_INLINE_ALWAYS_FOOTPRINT as i64
                    && input.after <= SPEED_CALLER_CAP);
        let sole_wrapper_collapse = is_sole
            && net <= 0
            && input.bytes <= SPEED_SOLE_WRAPPER_CALLER_CAP
            && input.after <= SPEED_CALLER_CAP;
        let non_loop_growth_capped = speed
            && !in_loop
            && !caller_recursive
            && !speed_tiny_exempt
            && !repr_sole_exempt
            && !flat_mutator_exempt
            && !small_inline_always_sole_shrink
            && !compact_inline_always
            && !sole_wrapper_collapse
            && !sole_multi_loop_iter
            && !loop_consumed_agg_ctor
            && !cold_switch_fast_exit_leaf
            && !const_arg_single_loop_leaf
            && !(fast_exit_closure_helper && is_sole)
            && delta > SPEED_NON_LOOP_TINY_DELTA
            && input.after > SPEED_NON_LOOP_GROWTH_CAP;
        let shrink_cap = if speed && net <= 0 && (is_sole || input.after <= input.bytes) {
            Self::shrink_caller_limit(input.limit, input.bytes, is_sole)
        } else {
            0
        };
        let tiny_ref_loop_leaf = speed
            && is_speed_in_loop_tiny_ref_leaf(
                f,
                input.callee_func,
                input.callee_bytes,
                input.bytes,
            );
        let size_limit =
            if speed_tiny_exempt || small_sole_exempt || repr_sole_exempt || flat_mutator_exempt {
                input
                    .limit
                    .max(SPEED_HOT_LOOP_CALLER_CAP)
                    .max(input.bytes.saturating_add(effective_callee_bytes))
            } else if sole_multi_loop_iter {
                input.limit.max(SPEED_SOLE_ITER_CALLER_CAP)
            } else if loop_consumed_agg_ctor {
                input.limit.max(SPEED_CALLER_CAP).max(shrink_cap)
            } else if const_arg_single_loop_leaf {
                input
                    .limit
                    .max(SPEED_CONST_BOUND_SINGLE_LOOP_CALLER_CAP)
                    .max(shrink_cap)
            } else if tiny_ref_loop_leaf {
                input
                    .limit
                    .max(SPEED_TINY_REF_LEAF_CALLER_CAP)
                    .max(shrink_cap)
            } else if hot_loop_closure {
                input.limit.max(SPEED_HOT_LOOP_CLOSURE_CALLER_CAP)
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
                && (input.callee_bytes <= SPEED_LOOP_CALLEE_FOOTPRINT
                    || (in_loop
                        && !callee_has_loop(input.callee_func)
                        && input.callee_bytes <= SPEED_LOOP_ACYCLIC_HELPER_FOOTPRINT))
            {
                input.limit.max(SPEED_CALLER_CAP)
            } else {
                input.limit
            };
        if non_loop_growth_capped
            || input.after > size_limit
            || input.after > input.bytes.saturating_add(effective_callee_bytes)
            || (!growth_allowed && net > 0)
        {
            return Err(SiteReject::LocalCap(InlineDecline::CostRejected));
        }
        if !bounded_loop_virtualization
            && !speed_budget_free
            && self.growth + charge > self.budget as i64
        {
            self.record_rejected_budget_delta((self.growth - self.start_growth) + charge);
            return Err(SiteReject::ProgramBudget {
                decline: InlineDecline::CostRejected,
                charge,
            });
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
            self.record_rejected_budget_delta((self.growth - self.start_growth) + charge);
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
                debug_assert!(charge >= 0, "CostModel growth charges must be non-negative");
                self.growth += charge;
            }
            ChargeKind::BudgetChecked(charge) => {
                debug_assert!(charge >= 0, "CostModel growth charges must be non-negative");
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

    #[test]
    fn heavy_multi_loop_rejected_in_unconditional_loop_and_v8_hot_helper_cliff_protected() {
        use crate::jir::repr::{BlockTarget, OpKind, SwitchCase};
        use mires_jir_ssa::repr::{
            NativeMapAction, NativeMapKey, NativeMapMeta, NativeMapOp, NativeMapStorage,
        };

        let speed_cost = CostModel::new(CostPolicy::SpeedFirst, 100_000);
        let five_loop = func_with_natural_loops(5);
        assert!(callee_is_heavy_multi_loop(&five_loop, 800));
        assert!(!is_speed_hot_loop_callee(&five_loop, 800, false, false));

        // 1. Heavy 5-loop callee is rejected even at an UNCONDITIONAL loop site!
        let caller_name = JsName::new("outer_loop".to_owned());
        let site = Site {
            block: RBlockId(1),
            op: 0,
            callee: JsName::new("propagate_five_loops".to_owned()),
            has_track_caller: false,
            host_boundary: false,
        };
        let heavy_uncond = SiteCostInput {
            caller: &caller_name,
            site: &site,
            criterion: Criterion::LoopVirtualizable,
            flags: SiteFlags::default()
                .with_if(SiteFlags::IS_SOLE, true)
                .with_if(SiteFlags::IN_LOOP, true)
                .with_if(SiteFlags::CONDITIONAL_IN_LOOP, false),
            limit: speed_cost.caller_limit(1_000),
            bytes: 1_000,
            after: 1_800,
            callee_bytes: 800,
            removed: 800,
            callee_func: &five_loop,
        };
        assert_eq!(
            speed_cost.evaluate_site(&heavy_uncond).err(),
            Some(InlineDecline::CostRejected)
        );

        // 2. `is_cold_fallback_site` detects early-return cold fallback vs bounds-check/entry.
        let ty = TypeId(1);
        let mk_sig = || Signature {
            abi: AbiSignature {
                parameters: 1,
                spread: None,
                caller_location: false,
                inline: InlineHint::None,
            },
            arguments: vec![ty],
            result: ty,
        };
        // Early-return caller: entry -> fast_ret (Return) | cold_blk (Return).
        let mut eb = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 930,
                },
                instantiation: 0,
            },
            mk_sig(),
        );
        let p = eb.param(ty, OriginId(0));
        let fast_ret = eb.block();
        let cold_blk = eb.block();
        eb.terminate(
            FuncBuilder::ENTRY,
            RTerm::Switch {
                scrut: p,
                scrut_ty: ty,
                cases: vec![SwitchCase::bare(0, fast_ret)],
                default: BlockTarget::bare(cold_blk),
            },
        );
        eb.terminate(fast_ret, RTerm::Return(Some(p)));
        eb.terminate(cold_blk, RTerm::Return(Some(p)));
        let early_ret_caller = eb.finish();
        assert!(!is_cold_fallback_site(
            &early_ret_caller,
            FuncBuilder::ENTRY
        ));
        assert!(is_cold_fallback_site(&early_ret_caller, cold_blk));

        // Bounds-checked caller: entry -> panic_blk (Unreachable) | ok_blk (Return).
        let mut bb = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 931,
                },
                instantiation: 0,
            },
            mk_sig(),
        );
        let p = bb.param(ty, OriginId(0));
        let panic_blk = bb.block();
        let ok_blk = bb.block();
        bb.terminate(
            FuncBuilder::ENTRY,
            RTerm::Switch {
                scrut: p,
                scrut_ty: ty,
                cases: vec![SwitchCase::bare(0, panic_blk)],
                default: BlockTarget::bare(ok_blk),
            },
        );
        bb.terminate(panic_blk, RTerm::Unreachable);
        bb.terminate(ok_blk, RTerm::Return(Some(p)));
        let bounds_caller = bb.finish();
        assert!(!is_cold_fallback_site(&bounds_caller, ok_blk));

        // 3. V8 460 B hot-helper cliff rejects bloating a 220 B helper to 520 B via cold fallback.
        let large_cold_sole = dummy_leaf_func();
        let hot_helper_cold = SiteCostInput {
            caller: &caller_name,
            site: &site,
            criterion: Criterion::SoleCaller,
            flags: SiteFlags::default()
                .with_if(SiteFlags::IS_SOLE, true)
                .with_if(SiteFlags::COLD_FALLBACK_SITE, true),
            limit: speed_cost.caller_limit(220),
            bytes: 220,
            after: 520,
            callee_bytes: 340,
            removed: 340,
            callee_func: &large_cold_sole,
        };
        assert_eq!(
            speed_cost.evaluate_site(&hot_helper_cold).err(),
            Some(InlineDecline::CostRejected)
        );
        // Same site without `COLD_FALLBACK_SITE` (e.g. forwarding wrapper) is still accepted.
        let hot_helper_fwd = SiteCostInput {
            flags: SiteFlags::default().with_if(SiteFlags::IS_SOLE, true),
            ..hot_helper_cold
        };
        assert!(speed_cost.evaluate_site(&hot_helper_fwd).is_ok());

        // 4. Tiny `<= 4`-block `OpKind::NativeMap` leaf remains tiny-exempt up to 512 B!
        let mut nb = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 932,
                },
                instantiation: 0,
            },
            mk_sig(),
        );
        let mp = nb.param(ty, OriginId(0));
        let b1 = nb.block();
        let b2 = nb.block();
        let b3 = nb.block();
        let has_val = nb.op(
            FuncBuilder::ENTRY,
            OpKind::NativeMap(Box::new(NativeMapOp {
                meta: NativeMapMeta {
                    map_ty: ty,
                    key_ty: ty,
                    storage: NativeMapStorage::JsSet,
                    checks_hash_capacity: false,
                },
                action: NativeMapAction::Has {
                    map: mp,
                    key: NativeMapKey::Direct {
                        val: mp,
                        is_bool: false,
                    },
                },
            })),
            ty,
            OriginId(0),
        );
        nb.terminate(
            FuncBuilder::ENTRY,
            RTerm::Switch {
                scrut: has_val,
                scrut_ty: ty,
                cases: vec![SwitchCase::bare(1, b1)],
                default: BlockTarget::bare(b2),
            },
        );
        nb.terminate(b1, RTerm::Goto(BlockTarget::bare(b3)));
        nb.terminate(b2, RTerm::Goto(BlockTarget::bare(b3)));
        nb.terminate(b3, RTerm::Return(Some(has_val)));
        let native_map_leaf = nb.finish();
        assert!(is_speed_tiny_exempt(&native_map_leaf, 360, false));
        let hot_helper_nmap = SiteCostInput {
            callee_func: &native_map_leaf,
            callee_bytes: 360,
            ..hot_helper_cold
        };
        assert!(speed_cost.evaluate_site(&hot_helper_nmap).is_ok());
    }

    #[test]
    fn compact_single_loop_leaf_inlines_into_recursive_loop_and_tiny_ref_leaf_passes_speed_cap() {
        use crate::jir::repr::{BlockTarget, SwitchCase};

        let speed_cost = CostModel::new(CostPolicy::SpeedFirst, 100_000);
        let one_loop_leaf = func_with_natural_loops(1);
        let two_loop_leaf = func_with_natural_loops(2);
        let caller_name = JsName::new("diff_element".to_owned());
        let site = Site {
            block: RBlockId(1),
            op: 0,
            callee: JsName::new("slice_iter_find".to_owned()),
            has_track_caller: false,
            host_boundary: false,
        };

        // 1. Compact single-loop leaf (<= 512 B) inside a recursive-SCC caller's loop gets
        //    `SPEED_RECURSIVE_LOOP_CALLER_CAP` (8_192 B) instead of `4_096 B`.
        assert_eq!(
            speed_recursive_caller_cap(true, &one_loop_leaf, 250),
            SPEED_RECURSIVE_LOOP_CALLER_CAP
        );
        // Oversized (> 512 B), multi-loop, or non-loop sites stay at `SPEED_RECURSIVE_CALLER_CAP`.
        assert_eq!(
            speed_recursive_caller_cap(true, &one_loop_leaf, 600),
            SPEED_RECURSIVE_CALLER_CAP
        );
        assert_eq!(
            speed_recursive_caller_cap(true, &two_loop_leaf, 250),
            SPEED_RECURSIVE_CALLER_CAP
        );
        assert_eq!(
            speed_recursive_caller_cap(false, &one_loop_leaf, 250),
            SPEED_RECURSIVE_CALLER_CAP
        );

        let rec_loop_ok = SiteCostInput {
            caller: &caller_name,
            site: &site,
            criterion: Criterion::LoopVirtualizable,
            flags: SiteFlags::default()
                .with_if(SiteFlags::CALLER_RECURSIVE, true)
                .with_if(SiteFlags::IN_LOOP, true),
            limit: speed_cost.caller_limit(5_200),
            bytes: 5_200,
            after: 5_450,
            callee_bytes: 250,
            removed: 0,
            callee_func: &one_loop_leaf,
        };
        assert!(speed_cost.evaluate_site(&rec_loop_ok).is_ok());

        let rec_loop_too_big = SiteCostInput {
            callee_bytes: 600,
            after: 5_800,
            ..rec_loop_ok
        };
        assert_eq!(
            speed_cost.evaluate_site(&rec_loop_too_big).err(),
            Some(InlineDecline::CostRejected)
        );

        // 2. Late tiny `#[inline]` leaf (136 B <= 160 B, > 120 B, > 2 blocks so not
        //    `is_speed_tiny_exempt`) with ref/slot params in a loop inlines past
        //    `SPEED_HOT_LOOP_CALLER_CAP` (18_432 B) up to `SPEED_TINY_REF_LEAF_CALLER_CAP`.
        let ty = TypeId(1);
        let mk_tiny_inline_leaf = |hint: InlineHint| {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: 1,
                        local_hash: 990,
                    },
                    instantiation: 0,
                },
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        spread: None,
                        caller_location: false,
                        inline: hint,
                    },
                    arguments: vec![ty],
                    result: ty,
                },
            );
            let p = b.param(ty, OriginId(0));
            let b1 = b.block();
            let b2 = b.block();
            let b3 = b.block();
            b.terminate(
                FuncBuilder::ENTRY,
                RTerm::Switch {
                    scrut: p,
                    scrut_ty: ty,
                    cases: vec![SwitchCase::bare(0, b1)],
                    default: BlockTarget::bare(b2),
                },
            );
            b.terminate(b1, RTerm::Goto(BlockTarget::bare(b3)));
            b.terminate(b2, RTerm::Goto(BlockTarget::bare(b3)));
            b.terminate(b3, RTerm::Return(Some(p)));
            b.finish()
        };
        let inline_leaf = mk_tiny_inline_leaf(InlineHint::Hint);
        let plain_leaf = mk_tiny_inline_leaf(InlineHint::None);
        assert!(!is_speed_tiny_exempt(&inline_leaf, 136, false));

        let late_ref_ok = SiteCostInput {
            caller: &caller_name,
            site: &site,
            criterion: Criterion::InlineHint,
            flags: SiteFlags::default()
                .with_if(SiteFlags::IN_LOOP, true)
                .with_if(SiteFlags::CALLEE_HAS_REF_PARAM, true),
            limit: speed_cost.caller_limit(19_000),
            bytes: 19_000,
            after: 19_136,
            callee_bytes: 136,
            removed: 0,
            callee_func: &inline_leaf,
        };
        assert!(speed_cost.evaluate_site(&late_ref_ok).is_ok());

        // Without ref/slot param, without `#[inline]`, > 160 B, or past hard ceiling must reject.
        assert_eq!(
            speed_cost
                .evaluate_site(&SiteCostInput {
                    flags: SiteFlags::default().with_if(SiteFlags::IN_LOOP, true),
                    ..late_ref_ok
                })
                .err(),
            Some(InlineDecline::CostRejected)
        );
        assert_eq!(
            speed_cost
                .evaluate_site(&SiteCostInput {
                    callee_func: &plain_leaf,
                    ..late_ref_ok
                })
                .err(),
            Some(InlineDecline::CostRejected)
        );
        assert_eq!(
            speed_cost
                .evaluate_site(&SiteCostInput {
                    callee_bytes: 170,
                    after: 19_170,
                    ..late_ref_ok
                })
                .err(),
            Some(InlineDecline::CostRejected)
        );
        assert_eq!(
            speed_cost
                .evaluate_site(&SiteCostInput {
                    bytes: SPEED_TINY_REF_LEAF_CALLER_CAP,
                    after: SPEED_TINY_REF_LEAF_CALLER_CAP + 136,
                    ..late_ref_ok
                })
                .err(),
            Some(InlineDecline::CostRejected)
        );
    }

    #[test]
    fn single_loop_closure_helper_and_boxref_host_marker_rules() {
        use super::super::eligibility::independent_host;
        use mires_object::jir::interns::Interns;
        use mires_object::jir::semantic::HostPayload;

        let mut one_loop_inline = func_with_natural_loops(1);
        one_loop_inline.sig.abi.inline = InlineHint::Hint;
        let mut two_loop_inline = func_with_natural_loops(2);
        two_loop_inline.sig.abi.inline = InlineHint::Hint;
        let caller_name = JsName::new("lower_bound".to_owned());
        let site = Site {
            block: RBlockId(0),
            op: 0,
            callee: JsName::new("slice_binary_search_by".to_owned()),
            has_track_caller: false,
            host_boundary: false,
        };

        // 1. Single-loop `#[inline]` closure-taking helper (950 B) into a compact non-recursive
        //    caller (220 B, `in_loop = false`, non-sole) succeeds even if program budget is spent.
        let mut spent_cost = CostModel::new(CostPolicy::SpeedFirst, 10_000);
        spent_cost.growth = spent_cost.budget as i64 + 1_000;
        let ok_site = SiteCostInput {
            caller: &caller_name,
            site: &site,
            criterion: Criterion::InlineHint,
            flags: SiteFlags::default().with_if(SiteFlags::CALLEE_TAKES_CLOSURE, true),
            limit: spent_cost.caller_limit(220),
            bytes: 220,
            after: 1_250,
            callee_bytes: 950,
            removed: 0,
            callee_func: &one_loop_inline,
        };
        assert!(spent_cost.evaluate_site(&ok_site).is_ok());

        // Rejects recursive caller, multi-loop callee, oversized caller (> 2048), or cold fallback.
        assert!(!is_speed_single_loop_closure_helper(
            SiteFlags::default()
                .with_if(SiteFlags::CALLEE_TAKES_CLOSURE, true)
                .with_if(SiteFlags::CALLER_RECURSIVE, true),
            &one_loop_inline,
            950,
            220,
        ));
        assert!(!is_speed_single_loop_closure_helper(
            SiteFlags::default().with_if(SiteFlags::CALLEE_TAKES_CLOSURE, true),
            &two_loop_inline,
            950,
            220,
        ));
        assert!(!is_speed_single_loop_closure_helper(
            SiteFlags::default().with_if(SiteFlags::CALLEE_TAKES_CLOSURE, true),
            &one_loop_inline,
            950,
            SPEED_SINGLE_LOOP_CLOSURE_CALLER_CAP + 1,
        ));
        assert!(!is_speed_single_loop_closure_helper(
            SiteFlags::default()
                .with_if(SiteFlags::CALLEE_TAKES_CLOSURE, true)
                .with_if(SiteFlags::COLD_FALLBACK_SITE, true),
            &one_loop_inline,
            950,
            220,
        ));

        // 2. `mires.host.boxref` / `mires.host.boxmut` with empty helpers are `independent_host`
        //    under `speed = true` only, and fail closed with non-empty helpers or `speed = false`.
        let mut interns = Interns::new();
        let def = DefinitionId {
            crate_id: 1,
            local_hash: 999,
        };
        let helper_sym = interns.intern_str("helper_fn");
        for marker in ["mires.host.boxref", "mires.host.boxmut"] {
            let section = interns.intern_str(marker);
            let empty_payload = HostPayload::Marker {
                section,
                def,
                helpers: Vec::new(),
            };
            assert!(independent_host(&empty_payload, &interns, true));
            assert!(!independent_host(&empty_payload, &interns, false));
            let non_empty_payload = HostPayload::Marker {
                section,
                def,
                helpers: vec![(
                    helper_sym,
                    mires_object::jir::semantic::DirectItemRef {
                        item: ItemId {
                            definition: def,
                            instantiation: 0,
                        },
                        link_name: helper_sym,
                    },
                )],
            };
            assert!(!independent_host(&non_empty_payload, &interns, true));
        }
    }

    #[test]
    fn speed_sole_multi_loop_iter_rule() {
        let one_loop = func_with_natural_loops(1);
        let three_loop = func_with_natural_loops(3);
        let four_loop = func_with_natural_loops(4);
        assert!(callee_is_heavy_multi_loop(&three_loop, 1_594));
        let mut spent_speed = CostModel::new(CostPolicy::SpeedFirst, 10_000);
        spent_speed.growth = spent_speed.budget as i64 + 1_000;
        let caller_name = JsName::new("blocker_of".to_owned());
        let site = Site {
            block: RBlockId(1),
            op: 0,
            callee: JsName::new("flatten_next".to_owned()),
            has_track_caller: false,
            host_boundary: false,
        };
        let iter_flags = SiteFlags::default()
            .with_if(SiteFlags::IS_SOLE, true)
            .with_if(SiteFlags::IN_LOOP, true)
            .with_if(SiteFlags::CALLEE_MUT_STRUCT_PARAM, true)
            .with_if(SiteFlags::TINY_FANOUT, true);
        assert!(is_speed_sole_multi_loop_iter_callee(
            iter_flags, &one_loop, 1_594, 1_821
        ));
        assert!(is_speed_sole_multi_loop_iter_callee(
            iter_flags,
            &three_loop,
            1_594,
            1_821
        ));
        assert!(!is_speed_sole_multi_loop_iter_callee(
            iter_flags,
            &dummy_leaf_func(),
            1_594,
            1_821
        ));
        assert!(!callee_is_heavy_multi_loop_for_site(
            iter_flags,
            &three_loop,
            1_594,
            1_821
        ));
        let iter_site = SiteCostInput {
            caller: &caller_name,
            site: &site,
            criterion: Criterion::LoopVirtualizable,
            flags: iter_flags,
            limit: spent_speed.caller_limit(1_821),
            bytes: 1_821,
            after: 3_400,
            callee_bytes: 1_594,
            removed: 1_594,
            callee_func: &three_loop,
        };
        assert!(spent_speed.evaluate_site(&iter_site).is_ok());

        // Tiny fanout (`<= 2` callers, not sole) also qualifies within the caller+callee cap.
        let tiny_fanout_site = SiteCostInput {
            flags: iter_flags.with_if(SiteFlags::IS_SOLE, false),
            removed: 0,
            ..iter_site
        };
        assert!(spent_speed.evaluate_site(&tiny_fanout_site).is_ok());

        // Fail closed: missing `&mut Struct`, wide fanout, 4 loops, conditional loop, or > 8 KiB.
        assert_eq!(
            spent_speed
                .evaluate_site(&SiteCostInput {
                    flags: iter_flags.with_if(SiteFlags::CALLEE_MUT_STRUCT_PARAM, false),
                    ..iter_site
                })
                .err(),
            Some(InlineDecline::CostRejected)
        );
        assert_eq!(
            spent_speed
                .evaluate_site(&SiteCostInput {
                    flags: iter_flags
                        .with_if(SiteFlags::IS_SOLE, false)
                        .with_if(SiteFlags::TINY_FANOUT, false),
                    removed: 0,
                    ..iter_site
                })
                .err(),
            Some(InlineDecline::CostRejected)
        );
        assert_eq!(
            spent_speed
                .evaluate_site(&SiteCostInput {
                    callee_func: &four_loop,
                    ..iter_site
                })
                .err(),
            Some(InlineDecline::CostRejected)
        );
        assert_eq!(
            spent_speed
                .evaluate_site(&SiteCostInput {
                    flags: iter_flags.with_if(SiteFlags::CONDITIONAL_IN_LOOP, true),
                    ..iter_site
                })
                .err(),
            Some(InlineDecline::CostRejected)
        );
        assert_eq!(
            spent_speed
                .evaluate_site(&SiteCostInput {
                    bytes: 7_000,
                    after: 8_594,
                    ..iter_site
                })
                .err(),
            Some(InlineDecline::CostRejected)
        );

        // Wave 5 P0 fix (a): non-sole 1-loop helper at a non-loop call site (`TINY_FANOUT` only,
        // `!IS_SOLE && !IN_LOOP`, e.g. `append` called by `common`) MUST NOT qualify so it cannot
        // bloat a small caller past `SPEED_MULTI_LOOP_IN_LOOP_MAX_BYTES`.
        let non_sole_non_loop_one_loop = SiteFlags::default()
            .with_if(SiteFlags::TINY_FANOUT, true)
            .with_if(SiteFlags::CALLEE_MUT_STRUCT_PARAM, true);
        assert!(!is_speed_sole_multi_loop_iter_callee(
            non_sole_non_loop_one_loop,
            &one_loop,
            703,
            670,
        ));
        // Sole-caller 1-loop helper at a non-loop call site still qualifies.
        assert!(is_speed_sole_multi_loop_iter_callee(
            non_sole_non_loop_one_loop.with_if(SiteFlags::IS_SOLE, true),
            &one_loop,
            703,
            670,
        ));
        // Non-sole 1-loop helper INSIDE a loop (`IN_LOOP && TINY_FANOUT`) still qualifies.
        assert!(is_speed_sole_multi_loop_iter_callee(
            non_sole_non_loop_one_loop.with_if(SiteFlags::IN_LOOP, true),
            &one_loop,
            703,
            670,
        ));

        // Wave 5 P0 fix (b): sole-caller `&mut Struct` helper with `<= 2` loops & depth `<= 2`
        // under `CONDITIONAL_IN_LOOP` (and `!COLD_FALLBACK_SITE && !COLD_DIVERGING`) qualifies
        // and bypasses `is_blocked_conditional_multi_loop_for_site`, while 3-loop / non-sole /
        // cold-fallback / cold-diverging fail closed.
        let two_loop = func_with_natural_loops(2);
        let cond_sole_flags = iter_flags.with_if(SiteFlags::CONDITIONAL_IN_LOOP, true);
        assert!(is_speed_sole_multi_loop_iter_callee(
            cond_sole_flags,
            &two_loop,
            1_400,
            1_800,
        ));
        assert!(!is_blocked_conditional_multi_loop_for_site(
            cond_sole_flags,
            &two_loop,
            1_400,
            1_800,
        ));
        assert!(spent_speed
            .evaluate_site(&SiteCostInput {
                flags: cond_sole_flags,
                callee_func: &two_loop,
                callee_bytes: 1_400,
                bytes: 1_800,
                after: 3_000,
                removed: 1_400,
                ..iter_site
            })
            .is_ok());
        assert!(!is_speed_sole_multi_loop_iter_callee(
            cond_sole_flags.with_if(SiteFlags::IS_SOLE, false),
            &two_loop,
            1_400,
            1_800,
        ));
        assert!(!is_speed_sole_multi_loop_iter_callee(
            cond_sole_flags.with_if(SiteFlags::COLD_FALLBACK_SITE, true),
            &two_loop,
            1_400,
            1_800,
        ));
        assert!(!is_speed_sole_multi_loop_iter_callee(
            cond_sole_flags.with_if(SiteFlags::COLD_DIVERGING, true),
            &two_loop,
            1_400,
            1_800,
        ));
    }

    #[test]
    fn wave5_compact_single_loop_leaf_tiny_inline_always_wrapper_and_small_in_loop_leaf() {
        use crate::jir::repr::{OpKind, RCallee};
        use crate::jir::semantic::{CallSemantic, HostPayload};

        let ty = TypeId(1);
        let speed_cost = CostModel::new(CostPolicy::SpeedFirst, 10_000);
        let caller = JsName::new("hot_caller".to_owned());
        let site = Site {
            block: RBlockId(1),
            op: 0,
            callee: JsName::new("helper".to_owned()),
            has_track_caller: false,
            host_boundary: false,
        };

        // 1. Compact (1, 1) single-loop inline leaf up to 2_048 B qualifies as hot-loop callee;
        //    > 2_048 B or 2-loop > 1_280 B fails closed.
        let one_loop = func_with_natural_loops(1);
        let two_loop = func_with_natural_loops(2);
        assert!(is_speed_hot_loop_callee(&one_loop, 1_453, false, false));
        assert!(is_speed_hot_loop_callee(&one_loop, 2_048, false, false));
        assert!(!is_speed_hot_loop_callee(&one_loop, 2_049, false, false));
        assert!(!is_speed_hot_loop_callee(&two_loop, 1_453, false, false));

        // 2. Tiny 1-2 op #[inline(always)] wrapper (<= 96 B, e.g. Object.assign spread wrapper)
        //    is speed_tiny_exempt and bypasses SPEED_CALLER_CAP / SPEED_HOT_LOOP_CALLER_CAP.
        let mk_wrapper = |hint: InlineHint, extra_calls: usize| {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: 1,
                        local_hash: 995,
                    },
                    instantiation: 0,
                },
                Signature {
                    abi: AbiSignature {
                        parameters: 2,
                        spread: None,
                        caller_location: false,
                        inline: hint,
                    },
                    arguments: vec![ty, ty],
                    result: ty,
                },
            );
            let a = b.param(ty, OriginId(0));
            let p_b = b.param(ty, OriginId(0));
            for _ in 0..=extra_calls {
                b.op(
                    FuncBuilder::ENTRY,
                    OpKind::Call {
                        callee: RCallee::Runtime {
                            member: crate::jir::StrId(1),
                            sysroot: false,
                        },
                        args: vec![p_b, a],
                        track_caller: crate::jir::origin::CallerLocation::None,
                        semantic: CallSemantic::Host(HostPayload::Block(crate::jir::BytesId(2))),
                    },
                    ty,
                    OriginId(0),
                );
            }
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(p_b)));
            b.finish()
        };
        let always_spread = mk_wrapper(InlineHint::Always, 0);
        let hint_spread = mk_wrapper(InlineHint::Hint, 0);
        let two_call_always = mk_wrapper(InlineHint::Always, 1);
        assert!(is_speed_tiny_exempt(&always_spread, 64, false));
        assert!(!is_speed_tiny_exempt(&always_spread, 100, false));
        assert!(!is_speed_tiny_exempt(&hint_spread, 64, false));
        assert!(!is_speed_tiny_exempt(&two_call_always, 64, false));
        assert!(speed_cost
            .evaluate_site(&SiteCostInput {
                caller: &caller,
                site: &site,
                criterion: Criterion::InlineHint,
                flags: SiteFlags::default(),
                limit: speed_cost.caller_limit(19_000),
                bytes: 19_000,
                after: 19_064,
                callee_bytes: 64,
                removed: 0,
                callee_func: &always_spread,
            })
            .is_ok());

        // 3. Small call-free in-loop acyclic leaf (<= 256 B, e.g. 4-block `is_match`) stays
        //    eligible inside recursive callers past SPEED_RECURSIVE_LOOP_CALLER_CAP (8_192 B),
        //    while > 256 B or looping fails closed.
        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 996,
                },
                instantiation: 0,
            },
            Signature {
                abi: AbiSignature {
                    parameters: 1,
                    spread: None,
                    caller_location: false,
                    inline: InlineHint::None,
                },
                arguments: vec![ty],
                result: ty,
            },
        );
        let p = b.param(ty, OriginId(0));
        let b1 = b.block();
        let b2 = b.block();
        let b3 = b.block();
        b.terminate(
            FuncBuilder::ENTRY,
            RTerm::Switch {
                scrut: p,
                scrut_ty: ty,
                cases: vec![crate::jir::repr::SwitchCase::bare(0, b1)],
                default: crate::jir::repr::BlockTarget::bare(b2),
            },
        );
        b.terminate(b1, RTerm::Goto(crate::jir::repr::BlockTarget::bare(b3)));
        b.terminate(b2, RTerm::Goto(crate::jir::repr::BlockTarget::bare(b3)));
        b.terminate(b3, RTerm::Return(Some(p)));
        let small_leaf = b.finish();

        let rec_in_loop = SiteFlags::default()
            .with_if(SiteFlags::CALLER_RECURSIVE, true)
            .with_if(SiteFlags::IN_LOOP, true);
        assert!(speed_cost
            .evaluate_site(&SiteCostInput {
                caller: &caller,
                site: &site,
                criterion: Criterion::LoopVirtualizable,
                flags: rec_in_loop,
                limit: speed_cost.caller_limit(9_500),
                bytes: 9_500,
                after: 9_720,
                callee_bytes: 220,
                removed: 0,
                callee_func: &small_leaf,
            })
            .is_ok());
        assert_eq!(
            speed_cost
                .evaluate_site(&SiteCostInput {
                    caller: &caller,
                    site: &site,
                    criterion: Criterion::LoopVirtualizable,
                    flags: rec_in_loop,
                    limit: speed_cost.caller_limit(9_500),
                    bytes: 9_500,
                    after: 9_800,
                    callee_bytes: 300,
                    removed: 0,
                    callee_func: &small_leaf,
                })
                .err(),
            Some(InlineDecline::CostRejected)
        );
    }

    #[test]
    fn speed_small_early_exit_multi_loop_rule() {
        use crate::jir::repr::{BlockTarget, SwitchCase};

        let ty = TypeId(1);
        let sig = Signature {
            abi: AbiSignature {
                parameters: 2,
                spread: None,
                caller_location: false,
                inline: InlineHint::None,
            },
            arguments: vec![ty, ty],
            result: ty,
        };
        let mut eb = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 995,
                },
                instantiation: 0,
            },
            sig,
        );
        let ep = eb.param(ty, OriginId(0));
        let _ep2 = eb.param(ty, OriginId(0));
        let fast_ret = eb.block();
        let h1 = eb.block();
        let b1 = eb.block();
        let h2 = eb.block();
        let b2 = eb.block();
        let slow_ret = eb.block();
        eb.terminate(
            FuncBuilder::ENTRY,
            RTerm::Switch {
                scrut: ep,
                scrut_ty: ty,
                cases: vec![SwitchCase::bare(0, fast_ret)],
                default: BlockTarget::bare(h1),
            },
        );
        eb.terminate(fast_ret, RTerm::Return(Some(ep)));
        eb.terminate(
            h1,
            RTerm::Switch {
                scrut: ep,
                scrut_ty: ty,
                cases: vec![SwitchCase::bare(1, slow_ret)],
                default: BlockTarget::bare(b1),
            },
        );
        eb.terminate(b1, RTerm::Goto(BlockTarget::bare(h2)));
        eb.terminate(
            h2,
            RTerm::Switch {
                scrut: ep,
                scrut_ty: ty,
                cases: vec![SwitchCase::bare(2, h1)],
                default: BlockTarget::bare(b2),
            },
        );
        eb.terminate(b2, RTerm::Goto(BlockTarget::bare(h2)));
        eb.terminate(slow_ret, RTerm::Return(Some(ep)));
        let early_exit_2loop = eb.finish();

        assert!(is_small_early_exit_multi_loop(&early_exit_2loop, 411));
        assert!(is_small_early_exit_multi_loop(&early_exit_2loop, 658));
        assert!(is_small_early_exit_multi_loop(&early_exit_2loop, 896));
        assert!(!is_blocked_conditional_multi_loop(
            &early_exit_2loop,
            658,
            true
        ));
        assert!(is_speed_hot_loop_callee(
            &early_exit_2loop,
            658,
            false,
            true
        ));
        let speed_cost = CostModel::new(CostPolicy::SpeedFirst, 10_000);
        let facts_658 = speed_cost.speed_exempt_facts(&SpeedExemptQuery {
            callee_func: &early_exit_2loop,
            callee_bytes: 658,
            caller_bytes: 2_000,
            flags: SiteFlags::default()
                .with_if(SiteFlags::IN_LOOP, true)
                .with_if(SiteFlags::CONDITIONAL_IN_LOOP, true),
        });
        assert!(facts_658.has(SpeedExemptFacts::SPEED_BUDGET_FREE));

        assert!(!is_small_early_exit_multi_loop(&early_exit_2loop, 920));
        assert!(is_blocked_conditional_multi_loop(
            &early_exit_2loop,
            920,
            true
        ));
        assert!(!is_speed_hot_loop_callee(
            &early_exit_2loop,
            920,
            false,
            true
        ));
        let plain_two_loop = func_with_natural_loops(2);
        assert!(!is_small_early_exit_multi_loop(&plain_two_loop, 411));
        assert!(is_blocked_conditional_multi_loop(
            &plain_two_loop,
            411,
            true
        ));
    }

    #[test]
    fn speed_fast_exit_closure_helper_rule() {
        use crate::jir::repr::{BlockTarget, OpKind, RCallee, SwitchCase};
        use crate::jir::semantic::{CallSemantic, DirectItemRef};

        let ty = TypeId(1);
        let mk_sig = || Signature {
            abi: AbiSignature {
                parameters: 2,
                spread: None,
                caller_location: false,
                inline: InlineHint::None,
            },
            arguments: vec![ty, ty],
            result: ty,
        };
        let mk_closure_helper = |fast_calls: usize| {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: 1,
                        local_hash: 996 + fast_calls as u64,
                    },
                    instantiation: 0,
                },
                mk_sig(),
            );
            let p0 = b.param(ty, OriginId(0));
            let p1 = b.param(ty, OriginId(0));
            let fast_bb = b.block();
            let slow_bb = b.block();
            b.terminate(
                FuncBuilder::ENTRY,
                RTerm::Switch {
                    scrut: p0,
                    scrut_ty: ty,
                    cases: vec![SwitchCase::bare(0, fast_bb)],
                    default: BlockTarget::bare(slow_bb),
                },
            );
            let dummy_ref = DirectItemRef {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id: 1,
                        local_hash: 777,
                    },
                    instantiation: 0,
                },
                link_name: crate::jir::interns::StrId(0),
            };
            let mut fast_res = p1;
            for _ in 0..fast_calls {
                fast_res = b.op(
                    fast_bb,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: dummy_ref.item,
                            link_name: dummy_ref.link_name,
                        },
                        args: vec![fast_res],
                        track_caller: crate::jir::origin::CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                    ty,
                    OriginId(0),
                );
            }
            b.terminate(fast_bb, RTerm::Return(Some(fast_res)));
            // Populate > SPEED_RECURSIVE_TINY_OPS (25) ops on the slow branch so the fixture
            // represents a real non-tiny closure helper and exercises `rec_caller_cap`.
            for _ in 0..26 {
                let _ = b.op(
                    slow_bb,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: dummy_ref.item,
                            link_name: dummy_ref.link_name,
                        },
                        args: vec![p1],
                        track_caller: crate::jir::origin::CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                    ty,
                    OriginId(0),
                );
            }
            b.terminate(slow_bb, RTerm::Return(Some(p0)));
            b.finish()
        };
        let zero_call_fast = mk_closure_helper(0);
        let one_call_fast = mk_closure_helper(1);
        let two_call_slow = mk_closure_helper(2);

        let mut spent_speed = CostModel::new(CostPolicy::SpeedFirst, 10_000);
        spent_speed.growth = spent_speed.budget as i64 + 1_000;
        let caller_name = JsName::new("parser_step".to_owned());
        let site = Site {
            block: RBlockId(1),
            op: 0,
            callee: JsName::new("helper".to_owned()),
            has_track_caller: false,
            host_boundary: false,
        };

        let rec_sole_closure_flags = SiteFlags::default()
            .with_if(SiteFlags::IS_SOLE, true)
            .with_if(SiteFlags::CALLER_RECURSIVE, true)
            .with_if(SiteFlags::CALLEE_TAKES_CLOSURE, true);
        assert!(is_speed_fast_exit_closure_helper(
            rec_sole_closure_flags,
            &one_call_fast,
            2_338,
            8_170
        ));
        assert!(spent_speed
            .evaluate_site(&SiteCostInput {
                caller: &caller_name,
                site: &site,
                criterion: Criterion::InlineHint,
                flags: rec_sole_closure_flags,
                limit: spent_speed.caller_limit(8_170),
                bytes: 8_170,
                after: 10_508,
                callee_bytes: 2_338,
                removed: 2_338,
                callee_func: &one_call_fast,
            })
            .is_ok());

        // Fail closed: sole closure helper > 2_560 B or recursive caller > 12_288 B rejects.
        assert!(!is_speed_fast_exit_closure_helper(
            rec_sole_closure_flags,
            &one_call_fast,
            SPEED_SOLE_CLOSURE_HELPER_FOOTPRINT + 1,
            8_170
        ));
        assert_eq!(
            spent_speed
                .evaluate_site(&SiteCostInput {
                    caller: &caller_name,
                    site: &site,
                    criterion: Criterion::InlineHint,
                    flags: rec_sole_closure_flags,
                    limit: spent_speed.caller_limit(10_500),
                    bytes: 10_500,
                    after: SPEED_SOLE_CLOSURE_RECURSIVE_CALLER_CAP + 1,
                    callee_bytes: 2_338,
                    removed: 2_338,
                    callee_func: &one_call_fast,
                })
                .err(),
            Some(InlineDecline::CostRejected)
        );

        let shared_closure_flags = SiteFlags::default()
            .with_if(SiteFlags::CALLER_RECURSIVE, true)
            .with_if(SiteFlags::CALLEE_TAKES_CLOSURE, true);
        assert!(is_speed_fast_exit_closure_helper(
            shared_closure_flags,
            &zero_call_fast,
            900,
            3_200
        ));
        assert!(!is_speed_fast_exit_closure_helper(
            shared_closure_flags,
            &zero_call_fast,
            900,
            SPEED_RECURSIVE_LOOP_CALLER_CAP + 1
        ));
        assert!(spent_speed
            .evaluate_site(&SiteCostInput {
                caller: &caller_name,
                site: &site,
                criterion: Criterion::InlineHint,
                flags: shared_closure_flags,
                limit: spent_speed.caller_limit(3_200),
                bytes: 3_200,
                after: 4_100,
                callee_bytes: 900,
                removed: 0,
                callee_func: &zero_call_fast,
            })
            .is_ok());

        // Prologue block jumping to a branching detached-state fast-exit closure call qualifies;
        // a straight-line non-branching wrapper still fails closed.
        let mut prologue_b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 999,
                },
                instantiation: 0,
            },
            mk_sig(),
        );
        let pp0 = prologue_b.param(ty, OriginId(0));
        let pp1 = prologue_b.param(ty, OriginId(0));
        let check_bb = prologue_b.block();
        let fast_bb = prologue_b.block();
        let slow_bb = prologue_b.block();
        prologue_b.terminate(FuncBuilder::ENTRY, RTerm::Goto(BlockTarget::bare(check_bb)));
        prologue_b.terminate(
            check_bb,
            RTerm::Switch {
                scrut: pp0,
                scrut_ty: ty,
                cases: vec![SwitchCase::bare(0, fast_bb)],
                default: BlockTarget::bare(slow_bb),
            },
        );
        let fcall = prologue_b.op(
            fast_bb,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 1,
                            local_hash: 777,
                        },
                        instantiation: 0,
                    },
                    link_name: crate::jir::interns::StrId(0),
                },
                args: vec![pp1],
                track_caller: crate::jir::origin::CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            ty,
            OriginId(0),
        );
        prologue_b.terminate(fast_bb, RTerm::Return(Some(fcall)));
        prologue_b.terminate(slow_bb, RTerm::Return(Some(pp0)));
        let prologue_helper = prologue_b.finish();
        assert!(callee_has_fast_exit_closure_path(&prologue_helper));
        assert!(!callee_has_fast_exit_closure_path(&dummy_leaf_func()));

        assert!(!is_speed_fast_exit_closure_helper(
            rec_sole_closure_flags,
            &two_call_slow,
            900,
            2_000
        ));
        assert!(!is_speed_fast_exit_closure_helper(
            shared_closure_flags.with_if(SiteFlags::CALLEE_TAKES_CLOSURE, false),
            &zero_call_fast,
            900,
            2_000
        ));
        assert!(!is_speed_fast_exit_closure_helper(
            shared_closure_flags,
            &zero_call_fast,
            1_500,
            2_000
        ));
        assert!(!is_speed_fast_exit_closure_helper(
            shared_closure_flags.with_if(SiteFlags::COLD_FALLBACK_SITE, true),
            &zero_call_fast,
            900,
            2_000
        ));
    }

    #[test]
    fn speed_loop_consumed_agg_ctor_and_early_exit_single_loop_leaf_rules() {
        use crate::jir::repr::{BlockTarget, SwitchCase};

        let mut spent_speed = CostModel::new(CostPolicy::SpeedFirst, 10_000);
        spent_speed.growth = spent_speed.budget as i64 + 1_000;
        let caller_name = JsName::new("blocker_of".to_owned());
        let site = Site {
            block: RBlockId(0),
            op: 0,
            callee: JsName::new("overlaps".to_owned()),
            has_track_caller: false,
            host_boundary: false,
        };
        let acyclic_ctor = dummy_leaf_func();
        let looping_ctor = func_with_natural_loops(1);

        // 1. Loop-consumed aggregate constructor (437 B, non-loop, 2 callers) bypasses
        //    `SPEED_NON_LOOP_GROWTH_CAP` (4_608 B) up to `SPEED_CALLER_CAP` as `GrowthOnly`.
        let ctor_flags = SiteFlags::default().with_if(SiteFlags::LOOP_CONSUMED_AGG_CTOR, true);
        let ctor_site = SiteCostInput {
            caller: &caller_name,
            site: &site,
            criterion: Criterion::InlineHint,
            flags: ctor_flags,
            limit: spent_speed.caller_limit(5_200),
            bytes: 5_200,
            after: 5_680,
            callee_bytes: 437,
            removed: 0,
            callee_func: &acyclic_ctor,
        };
        let ticket = spent_speed.evaluate_site(&ctor_site).expect(
            "loop-consumed aggregate constructor must inline past SPEED_NON_LOOP_GROWTH_CAP",
        );
        assert!(matches!(ticket.kind, ChargeKind::GrowthOnly(_)));

        // Fail closed: missing flag, looping callee, > 768 B, recursive caller, cold fallback, or > SPEED_CALLER_CAP.
        assert_eq!(
            spent_speed
                .evaluate_site(&SiteCostInput {
                    flags: SiteFlags::default(),
                    ..ctor_site
                })
                .err(),
            Some(InlineDecline::CostRejected)
        );
        assert_eq!(
            spent_speed
                .evaluate_site(&SiteCostInput {
                    callee_func: &looping_ctor,
                    ..ctor_site
                })
                .err(),
            Some(InlineDecline::CostRejected)
        );
        assert_eq!(
            spent_speed
                .evaluate_site(&SiteCostInput {
                    callee_bytes: SPEED_LOOP_AGG_CTOR_MAX_BYTES + 1,
                    after: 5_200 + SPEED_LOOP_AGG_CTOR_MAX_BYTES + 1,
                    ..ctor_site
                })
                .err(),
            Some(InlineDecline::CostRejected)
        );
        assert_eq!(
            spent_speed
                .evaluate_site(&SiteCostInput {
                    flags: ctor_flags.with_if(SiteFlags::CALLER_RECURSIVE, true),
                    ..ctor_site
                })
                .err(),
            Some(InlineDecline::CostRejected)
        );
        assert_eq!(
            spent_speed
                .evaluate_site(&SiteCostInput {
                    flags: ctor_flags.with_if(SiteFlags::COLD_FALLBACK_SITE, true),
                    ..ctor_site
                })
                .err(),
            Some(InlineDecline::CostRejected)
        );
        assert_eq!(
            spent_speed
                .evaluate_site(&SiteCostInput {
                    bytes: SPEED_CALLER_CAP,
                    after: SPEED_CALLER_CAP + 437,
                    ..ctor_site
                })
                .err(),
            Some(InlineDecline::CostRejected)
        );

        // 2. Compact single-loop inline leaf with call-free entry early exit (e.g. `utf16_offset`)
        //    inlines into compact non-recursive callers (<= 2_048 B) even when budget is spent.
        let ty = TypeId(1);
        let sig = Signature {
            abi: AbiSignature {
                parameters: 2,
                spread: None,
                caller_location: false,
                inline: InlineHint::None,
            },
            arguments: vec![ty, ty],
            result: ty,
        };
        let mut ub = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 998,
                },
                instantiation: 0,
            },
            sig,
        );
        let p0 = ub.param(ty, OriginId(0));
        let p1 = ub.param(ty, OriginId(0));
        let fast_ret = ub.block();
        let hdr = ub.block();
        let body = ub.block();
        let slow_ret = ub.block();
        ub.terminate(
            FuncBuilder::ENTRY,
            RTerm::Switch {
                scrut: p0,
                scrut_ty: ty,
                cases: vec![SwitchCase::bare(0, fast_ret)],
                default: BlockTarget::bare(hdr),
            },
        );
        ub.terminate(fast_ret, RTerm::Return(Some(p1)));
        ub.terminate(
            hdr,
            RTerm::Switch {
                scrut: p0,
                scrut_ty: ty,
                cases: vec![SwitchCase::bare(1, slow_ret)],
                default: BlockTarget::bare(body),
            },
        );
        ub.terminate(body, RTerm::Goto(BlockTarget::bare(hdr)));
        ub.terminate(slow_ret, RTerm::Return(Some(p1)));
        let early_exit_1loop = ub.finish();

        let leaf_site = SiteCostInput {
            caller: &caller_name,
            site: &site,
            criterion: Criterion::InlineHint,
            flags: SiteFlags::default(),
            limit: spent_speed.caller_limit(600),
            bytes: 600,
            after: 1_050,
            callee_bytes: 420,
            removed: 0,
            callee_func: &early_exit_1loop,
        };
        assert!(spent_speed.evaluate_site(&leaf_site).is_ok());

        // Fail closed: no entry early exit, > 512 B, caller > 2_048 B, recursive caller, or 2 loops.
        assert_eq!(
            spent_speed
                .evaluate_site(&SiteCostInput {
                    callee_func: &looping_ctor,
                    ..leaf_site
                })
                .err(),
            Some(InlineDecline::CostRejected)
        );
        assert_eq!(
            spent_speed
                .evaluate_site(&SiteCostInput {
                    callee_bytes: SPEED_EARLY_EXIT_SINGLE_LOOP_MAX_BYTES + 1,
                    after: 600 + SPEED_EARLY_EXIT_SINGLE_LOOP_MAX_BYTES + 1,
                    ..leaf_site
                })
                .err(),
            Some(InlineDecline::CostRejected)
        );
        assert_eq!(
            spent_speed
                .evaluate_site(&SiteCostInput {
                    bytes: SPEED_EARLY_EXIT_SINGLE_LOOP_CALLER_CAP + 1,
                    after: SPEED_EARLY_EXIT_SINGLE_LOOP_CALLER_CAP + 421,
                    ..leaf_site
                })
                .err(),
            Some(InlineDecline::CostRejected)
        );
        assert_eq!(
            spent_speed
                .evaluate_site(&SiteCostInput {
                    flags: SiteFlags::default().with_if(SiteFlags::CALLER_RECURSIVE, true),
                    ..leaf_site
                })
                .err(),
            Some(InlineDecline::CostRejected)
        );
    }

    #[test]
    fn wave6_tiny_inline_always_extern_chain_and_heavy_non_leaf_in_loop_guard() {
        use crate::jir::repr::{BlockTarget, OpKind, RCallee, SwitchCase};
        use crate::jir::semantic::{CallSemantic, HostPayload};

        let ty = TypeId(1);
        let speed_cost = CostModel::new(CostPolicy::SpeedFirst, 10_000);
        let caller = JsName::new("component_render".to_owned());
        let site = Site {
            block: RBlockId(1),
            op: 0,
            callee: JsName::new("apply_spread".to_owned()),
            has_track_caller: false,
            host_boundary: false,
        };

        // 1. Straight-line Goto-chained #[inline(always)] HostPayload::Extern wrapper with
        //    zero-cost HostPayload::Marker blocks (294 B probe) qualifies as speed_tiny_exempt;
        //    > 384 B or non-extern call > 96 B fails closed.
        let mk_extern_chain = |use_extern: bool, add_branch: bool| {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: 1,
                        local_hash: 996,
                    },
                    instantiation: 0,
                },
                Signature {
                    abi: AbiSignature {
                        parameters: 2,
                        spread: None,
                        caller_location: false,
                        inline: InlineHint::Always,
                    },
                    arguments: vec![ty, ty],
                    result: ty,
                },
            );
            let a = b.param(ty, OriginId(0));
            let p_b = b.param(ty, OriginId(0));
            let bb1 = b.block();
            let bb2 = b.block();
            b.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Runtime {
                        member: crate::jir::StrId(1),
                        sysroot: false,
                    },
                    args: vec![p_b],
                    track_caller: crate::jir::origin::CallerLocation::None,
                    semantic: CallSemantic::Host(HostPayload::Marker {
                        section: crate::jir::StrId(2),
                        def: DefinitionId {
                            crate_id: 1,
                            local_hash: 997,
                        },
                        helpers: Vec::new(),
                    }),
                },
                ty,
                OriginId(0),
            );
            if add_branch {
                b.terminate(
                    FuncBuilder::ENTRY,
                    RTerm::Switch {
                        scrut: a,
                        scrut_ty: ty,
                        cases: vec![SwitchCase::bare(0, bb1)],
                        default: BlockTarget::bare(bb2),
                    },
                );
            } else {
                b.terminate(FuncBuilder::ENTRY, RTerm::Goto(BlockTarget::bare(bb1)));
            }
            let payload = if use_extern {
                HostPayload::Extern(crate::jir::BytesId(3))
            } else {
                HostPayload::Block(crate::jir::BytesId(3))
            };
            b.op(
                bb1,
                OpKind::Call {
                    callee: RCallee::Runtime {
                        member: crate::jir::StrId(4),
                        sysroot: false,
                    },
                    args: vec![p_b, a],
                    track_caller: crate::jir::origin::CallerLocation::None,
                    semantic: CallSemantic::Host(payload),
                },
                ty,
                OriginId(0),
            );
            b.terminate(bb1, RTerm::Goto(BlockTarget::bare(bb2)));
            b.terminate(bb2, RTerm::Return(Some(p_b)));
            b.finish()
        };
        let extern_chain = mk_extern_chain(true, false);
        let block_chain = mk_extern_chain(false, false);
        let branch_chain = mk_extern_chain(true, true);
        assert!(is_speed_tiny_exempt(&extern_chain, 294, false));
        assert!(!is_speed_tiny_exempt(&extern_chain, 385, false));
        assert!(!is_speed_tiny_exempt(&block_chain, 294, false));
        assert!(!is_speed_tiny_exempt(&branch_chain, 294, false));
        assert!(speed_cost
            .evaluate_site(&SiteCostInput {
                caller: &caller,
                site: &site,
                criterion: Criterion::InlineHint,
                flags: SiteFlags::default(),
                limit: speed_cost.caller_limit(6_000),
                bytes: 6_000,
                after: 6_220,
                callee_bytes: 294,
                removed: 0,
                callee_func: &extern_chain,
            })
            .is_ok());

        // 2. Shared non-leaf looping callee > 1_024 B (e.g. Searcher::next_reject calling an
        //    in-loop helper) must fail closed at IN_LOOP sites, while sole-caller or leaf or
        //    <= 1_024 B callees remain eligible.
        let non_leaf_loop = {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: 1,
                        local_hash: 998,
                    },
                    instantiation: 0,
                },
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        spread: None,
                        caller_location: false,
                        inline: InlineHint::Hint,
                    },
                    arguments: vec![ty],
                    result: ty,
                },
            );
            let p = b.param(ty, OriginId(0));
            let bb_hdr = b.block();
            let bb_exit = b.block();
            b.terminate(FuncBuilder::ENTRY, RTerm::Goto(BlockTarget::bare(bb_hdr)));
            b.op(
                bb_hdr,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 1,
                                local_hash: 999,
                            },
                            instantiation: 0,
                        },
                        link_name: crate::jir::StrId(5),
                    },
                    args: vec![p],
                    track_caller: crate::jir::origin::CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                ty,
                OriginId(0),
            );
            b.terminate(
                bb_hdr,
                RTerm::Switch {
                    scrut: p,
                    scrut_ty: ty,
                    cases: vec![SwitchCase::bare(0, bb_exit)],
                    default: BlockTarget::bare(bb_hdr),
                },
            );
            b.terminate(bb_exit, RTerm::Return(Some(p)));
            b.finish()
        };
        let shared_in_loop = SiteFlags::default()
            .with_if(SiteFlags::IN_LOOP, true)
            .with_if(SiteFlags::TINY_FANOUT, true)
            .with_if(SiteFlags::CALLEE_MUT_STRUCT_PARAM, true);
        assert!(is_heavy_non_leaf_in_loop_callee(
            shared_in_loop,
            &non_leaf_loop,
            1_545
        ));
        assert!(!is_speed_sole_multi_loop_iter_callee(
            shared_in_loop,
            &non_leaf_loop,
            1_545,
            3_573
        ));
        assert_eq!(
            speed_cost
                .evaluate_site(&SiteCostInput {
                    caller: &caller,
                    site: &site,
                    criterion: Criterion::LoopVirtualizable,
                    flags: shared_in_loop,
                    limit: speed_cost.caller_limit(3_573),
                    bytes: 3_573,
                    after: 4_908,
                    callee_bytes: 1_545,
                    removed: 0,
                    callee_func: &non_leaf_loop,
                })
                .err(),
            Some(InlineDecline::CostRejected)
        );
        // Compact <= 1_024 B or sole-caller still allowed.
        assert!(!is_heavy_non_leaf_in_loop_callee(
            shared_in_loop,
            &non_leaf_loop,
            1_024
        ));
        assert!(!is_heavy_non_leaf_in_loop_callee(
            shared_in_loop.with_if(SiteFlags::IS_SOLE, true),
            &non_leaf_loop,
            1_545
        ));
    }

    #[test]
    fn speed_const_arg_single_loop_leaf_admits_small_bound_and_fails_closed() {
        let mut spent_speed = CostModel::new(CostPolicy::SpeedFirst, 10_000);
        spent_speed.growth = spent_speed.budget as i64 + 1_000;
        let caller = JsName::new("use_memo".to_owned());
        let site = Site {
            block: RBlockId(0),
            op: 0,
            callee: JsName::new("equal_same_length".to_owned()),
            has_track_caller: false,
            host_boundary: false,
        };
        let one_loop_leaf = func_with_natural_loops(1);
        let two_loop_leaf = func_with_natural_loops(2);
        let const_flags = SiteFlags::default().with_if(SiteFlags::SMALL_CONST_INT_ARG, true);

        // Positive: 1-loop inline leaf (`equal_same_length`, 1_100 B) called with small const int
        // into a 4_800 B non-recursive caller (`> SPEED_NON_LOOP_GROWTH_CAP`) inlines cleanly.
        let input = SiteCostInput {
            caller: &caller,
            site: &site,
            criterion: Criterion::InlineHint,
            flags: const_flags,
            limit: spent_speed.caller_limit(4_800),
            bytes: 4_800,
            after: 5_900,
            callee_bytes: 1_100,
            removed: 0,
            callee_func: &one_loop_leaf,
        };
        let ticket = spent_speed
            .evaluate_site(&input)
            .expect("small const-bound single-loop leaf must inline into use_memo-sized caller");
        assert!(matches!(ticket.kind, ChargeKind::GrowthOnly(_)));

        // Fail closed: dynamic arg (no SMALL_CONST_INT_ARG), 2 loops, recursive caller,
        // cold fallback, oversized callee, or oversized caller.
        assert_eq!(
            spent_speed
                .evaluate_site(&SiteCostInput {
                    flags: SiteFlags::default(),
                    ..input
                })
                .err(),
            Some(InlineDecline::CostRejected)
        );
        assert_eq!(
            spent_speed
                .evaluate_site(&SiteCostInput {
                    callee_func: &two_loop_leaf,
                    ..input
                })
                .err(),
            Some(InlineDecline::CostRejected)
        );
        assert_eq!(
            spent_speed
                .evaluate_site(&SiteCostInput {
                    flags: const_flags.with_if(SiteFlags::CALLER_RECURSIVE, true),
                    ..input
                })
                .err(),
            Some(InlineDecline::CostRejected)
        );
        assert_eq!(
            spent_speed
                .evaluate_site(&SiteCostInput {
                    callee_bytes: SPEED_CONST_BOUND_SINGLE_LOOP_MAX_BYTES + 1,
                    after: 4_800 + SPEED_CONST_BOUND_SINGLE_LOOP_MAX_BYTES + 1,
                    ..input
                })
                .err(),
            Some(InlineDecline::CostRejected)
        );
        assert_eq!(
            spent_speed
                .evaluate_site(&SiteCostInput {
                    bytes: SPEED_CONST_BOUND_SINGLE_LOOP_CALLER_CAP + 1,
                    after: SPEED_CONST_BOUND_SINGLE_LOOP_CALLER_CAP + 1_101,
                    ..input
                })
                .err(),
            Some(InlineDecline::CostRejected)
        );
    }

    #[test]
    fn wave8_straight_line_host_extern_inline_always_wrapper_passes_non_loop_cap_and_fails_closed()
    {
        use crate::jir::interns::{BytesId, StrId};
        use crate::jir::origin::CallerLocation;
        use crate::jir::repr::{BlockTarget, OpKind, RCallee};
        use crate::jir::semantic::{CallSemantic, HostPayload};

        let ty = TypeId(1);
        let mk_item = |h: u64| ItemId {
            definition: DefinitionId {
                crate_id: 7,
                local_hash: h,
            },
            instantiation: 0,
        };
        let mk_wrapper = |hint: InlineHint,
                          extern_calls: usize,
                          branching: bool,
                          with_ordinary_helper: bool|
         -> Func {
            let sig = Signature {
                abi: AbiSignature {
                    parameters: 2,
                    spread: None,
                    caller_location: false,
                    inline: hint,
                },
                arguments: vec![ty, ty],
                result: ty,
            };
            let mut b = FuncBuilder::new(mk_item(1), sig);
            let e = FuncBuilder::ENTRY;
            let p0 = b.param(ty, OriginId(0));
            let p1 = b.param(ty, OriginId(0));
            let mut cur_val = p0;
            if with_ordinary_helper {
                cur_val = b.op(
                    e,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: mk_item(2),
                            link_name: StrId(1),
                        },
                        args: vec![cur_val],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                    ty,
                    OriginId(0),
                );
            }
            for i in 0..extern_calls {
                let _ = b.op(
                    e,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: mk_item(10 + i as u64),
                            link_name: StrId(2),
                        },
                        args: vec![p1, cur_val],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Host(HostPayload::Extern(BytesId(1))),
                    },
                    ty,
                    OriginId(0),
                );
            }
            if branching {
                let b_then = b.block();
                let b_else = b.block();
                b.terminate(
                    e,
                    RTerm::Switch {
                        scrut: p0,
                        scrut_ty: ty,
                        cases: vec![crate::jir::repr::SwitchCase {
                            value: 0,
                            target: BlockTarget::bare(b_then),
                        }],
                        default: BlockTarget::bare(b_else),
                    },
                );
                b.terminate(b_then, RTerm::Return(Some(p1)));
                b.terminate(b_else, RTerm::Return(Some(p0)));
            } else {
                let b_ret = b.block();
                b.terminate(e, RTerm::Goto(BlockTarget::bare(b_ret)));
                b.terminate(b_ret, RTerm::Return(Some(p1)));
            }
            b.finish()
        };

        // Positive: straight-line #[inline(always)] single-HostPayload::Extern wrapper (even with
        // an un-inlined codec helper call, ThinLTO probe 490 B, delta 332 B) passes non-loop cap
        // in a 4_753 B caller (`after = 5_085 > SPEED_NON_LOOP_GROWTH_CAP`).
        let extern_wrapper = mk_wrapper(InlineHint::Always, 1, false, true);
        assert!(is_straight_line_host_extern_inline_always_wrapper(
            &extern_wrapper,
            490
        ));
        let speed_cost = CostModel::new(CostPolicy::SpeedFirst, 200_000);
        let caller = JsName::new("CommandItem".to_owned());
        let site = Site {
            block: RBlockId(0),
            op: 0,
            callee: JsName::new("apply_spread".to_owned()),
            has_track_caller: false,
            host_boundary: false,
        };
        let base_input = SiteCostInput {
            caller: &caller,
            site: &site,
            criterion: Criterion::InlineHint,
            flags: SiteFlags::default(),
            limit: speed_cost.caller_limit(4_753),
            bytes: 4_753,
            after: 5_085,
            callee_bytes: 490,
            removed: 0,
            callee_func: &extern_wrapper,
        };
        assert!(
            speed_cost.evaluate_site(&base_input).is_ok(),
            "straight-line #[inline(always)] single-HostPayload::Extern wrapper (490 B, delta 332 B) must inline past SPEED_NON_LOOP_GROWTH_CAP"
        );

        // Negatives (fail closed):
        // 1. Regular non-extern #[inline(always)] helper with delta=332 (> 256) stays rejected.
        let non_extern_always = mk_wrapper(InlineHint::Always, 0, false, true);
        assert!(!is_straight_line_host_extern_inline_always_wrapper(
            &non_extern_always,
            490
        ));
        assert_eq!(
            speed_cost
                .evaluate_site(&SiteCostInput {
                    callee_func: &non_extern_always,
                    ..base_input
                })
                .err(),
            Some(InlineDecline::CostRejected)
        );
        // 2. InlineHint::Hint (not Always) fails closed.
        let hint_wrapper = mk_wrapper(InlineHint::Hint, 1, false, true);
        assert!(!is_straight_line_host_extern_inline_always_wrapper(
            &hint_wrapper,
            490
        ));
        assert_eq!(
            speed_cost
                .evaluate_site(&SiteCostInput {
                    callee_func: &hint_wrapper,
                    ..base_input
                })
                .err(),
            Some(InlineDecline::CostRejected)
        );
        // 3. Branching callee fails closed.
        let branch_wrapper = mk_wrapper(InlineHint::Always, 1, true, false);
        assert!(!is_straight_line_host_extern_inline_always_wrapper(
            &branch_wrapper,
            490
        ));
        assert_eq!(
            speed_cost
                .evaluate_site(&SiteCostInput {
                    callee_func: &branch_wrapper,
                    ..base_input
                })
                .err(),
            Some(InlineDecline::CostRejected)
        );
        // 4. Two HostPayload::Extern calls fail closed.
        let two_extern = mk_wrapper(InlineHint::Always, 2, false, false);
        assert!(!is_straight_line_host_extern_inline_always_wrapper(
            &two_extern,
            490
        ));
        assert_eq!(
            speed_cost
                .evaluate_site(&SiteCostInput {
                    callee_func: &two_extern,
                    ..base_input
                })
                .err(),
            Some(InlineDecline::CostRejected)
        );
        // 5. Callee exceeding SPEED_NON_LOOP_INLINE_ALWAYS_FOOTPRINT (513 B) fails closed.
        assert!(!is_straight_line_host_extern_inline_always_wrapper(
            &extern_wrapper,
            SPEED_NON_LOOP_INLINE_ALWAYS_FOOTPRINT + 1
        ));
        assert_eq!(
            speed_cost
                .evaluate_site(&SiteCostInput {
                    callee_bytes: SPEED_NON_LOOP_INLINE_ALWAYS_FOOTPRINT + 1,
                    ..base_input
                })
                .err(),
            Some(InlineDecline::CostRejected)
        );
    }

    #[test]
    fn wave9a_cold_block_discount_and_early_exit_acyclic_leaf_fail_closed() {
        use crate::jir::interns::StrId;
        use crate::jir::origin::CallerLocation;
        use crate::jir::repr::{BlockTarget, OpKind, RCallee, SwitchCase};
        use crate::jir::semantic::{CallSemantic, StandardOperation};

        let ty = TypeId(1);
        let mk_item = |h: u64| ItemId {
            definition: DefinitionId {
                crate_id: 9,
                local_hash: h,
            },
            instantiation: 0,
        };
        let mk_validator = |hash: u64, with_cold_fmt: bool| -> Func {
            let mut b = FuncBuilder::new(
                mk_item(hash),
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        spread: None,
                        caller_location: false,
                        inline: InlineHint::None,
                    },
                    arguments: vec![ty],
                    result: ty,
                },
            );
            let p = b.param(ty, OriginId(0));
            let bb_ok = b.block();
            let bb_err0 = b.block();
            let bb_err1 = b.block();
            b.terminate(
                FuncBuilder::ENTRY,
                RTerm::Switch {
                    scrut: p,
                    scrut_ty: ty,
                    cases: vec![SwitchCase::bare(0, bb_ok)],
                    default: BlockTarget::bare(bb_err0),
                },
            );
            let ok_v = b.op(
                bb_ok,
                OpKind::Aggregate {
                    ty,
                    variant: 0,
                    active_field: None,
                    fields: vec![p],
                },
                ty,
                OriginId(0),
            );
            b.terminate(bb_ok, RTerm::Return(Some(ok_v)));

            let mut cur = p;
            for _ in 0..8 {
                cur = b.op(bb_err0, OpKind::Copy(cur), ty, OriginId(0));
            }
            if with_cold_fmt {
                cur = b.op(
                    bb_err0,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: mk_item(500),
                            link_name: StrId(0),
                        },
                        args: vec![cur],
                        semantic: CallSemantic::Standard(StandardOperation::FormatArgsToString),
                        track_caller: CallerLocation::None,
                    },
                    ty,
                    OriginId(0),
                );
            }
            b.terminate(bb_err0, RTerm::Goto(BlockTarget::bare(bb_err1)));
            let err_v = b.op(
                bb_err1,
                OpKind::Aggregate {
                    ty,
                    variant: 1,
                    active_field: None,
                    fields: vec![cur],
                },
                ty,
                OriginId(0),
            );
            b.terminate(bb_err1, RTerm::Return(Some(err_v)));
            b.finish()
        };

        let cold_fmt_validator = mk_validator(601, true);
        let plain_validator = mk_validator(602, false);

        // Cold Err(format!) validator at 750 B discounts below 320 B and qualifies as both
        // small-in-loop leaf and early-exit acyclic leaf (budget-free under SpeedFirst).
        assert!(
            callee_cold_block_hot_bytes(&cold_fmt_validator, 750) <= 320,
            "cold Err(format!) blocks must discount 750 B callee below 320 B"
        );
        assert!(is_speed_small_in_loop_leaf(
            SiteFlags::default().with_if(SiteFlags::IN_LOOP, true),
            &cold_fmt_validator,
            750
        ));
        assert!(!is_speed_small_in_loop_leaf(
            SiteFlags::default().with_if(SiteFlags::IN_LOOP, true),
            &plain_validator,
            750
        ));
        assert!(is_speed_early_exit_acyclic_leaf(
            SiteFlags::default(),
            &cold_fmt_validator,
            750,
            1_500
        ));
        assert!(!is_speed_early_exit_acyclic_leaf(
            SiteFlags::default(),
            &plain_validator,
            750,
            1_500
        ));

        let mut spent_speed = CostModel::new(CostPolicy::SpeedFirst, 0);
        spent_speed.growth = spent_speed.budget as i64 + 1;
        let caller = JsName::new("replace_range".to_owned());
        let site = Site {
            block: RBlockId(0),
            op: 0,
            callee: JsName::new("check_content".to_owned()),
            has_track_caller: false,
            host_boundary: false,
        };
        let input = SiteCostInput {
            caller: &caller,
            site: &site,
            criterion: Criterion::SmallCallee,
            flags: SiteFlags::default(),
            limit: spent_speed.caller_limit(1_500),
            bytes: 1_500,
            after: 2_250,
            callee_bytes: 750,
            removed: 0,
            callee_func: &cold_fmt_validator,
        };
        assert!(
            spent_speed.evaluate_site(&input).is_ok(),
            "discounted cold-Err(format!) early-exit acyclic leaf must inline budget-free under SpeedFirst"
        );

        // Fail-closed negatives:
        assert_eq!(
            spent_speed
                .evaluate_site(&SiteCostInput {
                    callee_func: &plain_validator,
                    ..input
                })
                .err(),
            Some(InlineDecline::CostRejected),
            "undiscounted 750 B non-fmt callee must fail closed when budget is spent"
        );
        assert!(!is_speed_early_exit_acyclic_leaf(
            SiteFlags::default().with_if(SiteFlags::CALLER_RECURSIVE, true),
            &cold_fmt_validator,
            750,
            1_500
        ));
        assert!(!is_speed_early_exit_acyclic_leaf(
            SiteFlags::default().with_if(SiteFlags::COLD_FALLBACK_SITE, true),
            &cold_fmt_validator,
            750,
            1_500
        ));
        assert!(!is_speed_early_exit_acyclic_leaf(
            SiteFlags::default().with_if(SiteFlags::COLD_DIVERGING, true),
            &cold_fmt_validator,
            750,
            1_500
        ));
        assert!(!is_speed_early_exit_acyclic_leaf(
            SiteFlags::default(),
            &cold_fmt_validator,
            750,
            SPEED_EARLY_EXIT_SINGLE_LOOP_CALLER_CAP + 1
        ));
    }

    #[test]
    fn wave9b_cold_switch_fast_exit_acyclic_leaf_inlines_and_fails_closed() {
        use crate::jir::origin::CallerLocation;
        use crate::jir::repr::{BlockTarget, OpKind, RCallee, SwitchCase};
        use crate::jir::semantic::CallSemantic;

        let ty = TypeId(1);
        let mk_item = |local_hash: u64| ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash,
            },
            instantiation: 0,
        };

        // Pure call-free 0-loop ASCII-fast-path + cold 6-way Unicode switch leaf (~440..480 B).
        let mk_char_classifier = |hash: u64, with_call: bool, entry_switch: bool| -> Func {
            let mut b = FuncBuilder::new(
                mk_item(hash),
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        spread: None,
                        caller_location: false,
                        inline: InlineHint::None,
                    },
                    arguments: vec![ty],
                    result: ty,
                },
            );
            let p = b.param(ty, OriginId(0));
            let bb_ascii_range = b.block();
            let bb_ascii_limit = b.block();
            let bb_ret_true = b.block();
            let bb_ret_false = b.block();
            let bb_unicode_sw = b.block();
            let mut sw_arms = Vec::new();
            for _ in 0..6 {
                sw_arms.push(b.block());
            }
            let bb_sw_def = b.block();

            if entry_switch {
                b.terminate(
                    FuncBuilder::ENTRY,
                    RTerm::Switch {
                        scrut: p,
                        scrut_ty: ty,
                        cases: sw_arms
                            .iter()
                            .enumerate()
                            .map(|(i, &blk)| SwitchCase::bare(i as u128, blk))
                            .collect(),
                        default: BlockTarget::bare(bb_ret_false),
                    },
                );
                b.terminate(bb_ascii_range, RTerm::Unreachable);
                b.terminate(bb_ascii_limit, RTerm::Unreachable);
                b.terminate(bb_ret_true, RTerm::Return(Some(p)));
                b.terminate(bb_unicode_sw, RTerm::Unreachable);
                b.terminate(bb_sw_def, RTerm::Return(Some(p)));
            } else {
                // Multi-branch ASCII early exit: entry -> bb_ascii_range -> bb_ascii_limit -> Return.
                b.terminate(
                    FuncBuilder::ENTRY,
                    RTerm::Switch {
                        scrut: p,
                        scrut_ty: ty,
                        cases: vec![SwitchCase::bare(32, bb_ret_true)],
                        default: BlockTarget::bare(bb_ascii_range),
                    },
                );
                b.terminate(
                    bb_ascii_range,
                    RTerm::Switch {
                        scrut: p,
                        scrut_ty: ty,
                        cases: vec![SwitchCase::bare(1, bb_ret_true)],
                        default: BlockTarget::bare(bb_ascii_limit),
                    },
                );
                b.terminate(
                    bb_ascii_limit,
                    RTerm::Switch {
                        scrut: p,
                        scrut_ty: ty,
                        cases: vec![SwitchCase::bare(1, bb_ret_false)],
                        default: BlockTarget::bare(bb_unicode_sw),
                    },
                );
                b.terminate(bb_ret_true, RTerm::Return(Some(p)));
                b.terminate(
                    bb_unicode_sw,
                    RTerm::Switch {
                        scrut: p,
                        scrut_ty: ty,
                        cases: sw_arms
                            .iter()
                            .enumerate()
                            .map(|(i, &blk)| SwitchCase::bare(i as u128, blk))
                            .collect(),
                        default: BlockTarget::bare(bb_sw_def),
                    },
                );
                b.terminate(bb_sw_def, RTerm::Return(Some(p)));
            }
            b.terminate(bb_ret_false, RTerm::Return(Some(p)));
            for (idx, &arm) in sw_arms.iter().enumerate() {
                let mut cur = p;
                for _ in 0..3 {
                    cur = b.op(arm, OpKind::Copy(cur), ty, OriginId(0));
                }
                if with_call && idx == 0 {
                    cur = b.op(
                        arm,
                        OpKind::Call {
                            callee: RCallee::Direct {
                                item: mk_item(999),
                                link_name: crate::jir::StrId(0),
                            },
                            args: vec![cur],
                            track_caller: CallerLocation::None,
                            semantic: CallSemantic::Ordinary,
                        },
                        ty,
                        OriginId(0),
                    );
                }
                b.terminate(arm, RTerm::Return(Some(cur)));
            }
            b.finish()
        };

        let pure_classifier = mk_char_classifier(620, false, false);
        let calling_classifier = mk_char_classifier(621, true, false);
        let entry_sw_classifier = mk_char_classifier(622, false, true);

        // 1. Hot-path discount succeeds for 440..480 B pure cold-switch leaf, fails closed on
        //    calls, entry multi-way switches, and oversized (> 640 B) callees.
        let hot = callee_cold_switch_fast_exit_hot_bytes(&pure_classifier, 480)
            .expect("pure cold-switch ASCII-fast-exit leaf must discount");
        assert!(hot <= SPEED_COLD_SWITCH_LEAF_MAX_HOT_BYTES);
        assert!(callee_cold_switch_fast_exit_hot_bytes(&calling_classifier, 480).is_none());
        assert!(callee_cold_switch_fast_exit_hot_bytes(&entry_sw_classifier, 480).is_none());
        assert!(callee_cold_switch_fast_exit_hot_bytes(&pure_classifier, 641).is_none());

        let mut spent_speed = CostModel::new(CostPolicy::SpeedFirst, 0);
        spent_speed.growth = spent_speed.budget as i64 + 1;
        let site = Site {
            block: RBlockId(1),
            op: 0,
            callee: JsName::new("is_space".to_owned()),
            has_track_caller: false,
            host_boundary: false,
        };

        // 2. Sole-closure parent wrapper (`is_break` ~180 B calling `is_break$closure_0` 480 B on
        //    a COLD_FALLBACK_SITE) collapses cleanly without hitting the V8 cliff rejection.
        let is_break_caller = JsName::new("is_break".to_owned());
        assert!(spent_speed
            .evaluate_site(&SiteCostInput {
                caller: &is_break_caller,
                site: &site,
                criterion: Criterion::SoleCaller,
                flags: SiteFlags::default()
                    .with_if(SiteFlags::IS_SOLE, true)
                    .with_if(SiteFlags::CALLEE_IS_CLOSURE, true)
                    .with_if(SiteFlags::COLD_FALLBACK_SITE, true),
                limit: spent_speed.caller_limit(180),
                bytes: 180,
                after: 640,
                callee_bytes: 480,
                removed: 480,
                callee_func: &pure_classifier,
            })
            .is_ok());

        // 3. Shared `is_space` (440 B) inlines into BOTH:
        //    (a) a 3,200 B non-recursive caller (`use_value$closure_1`, > 2,048 B cap, +12 B probe overhead),
        //    (b) a 5,000 B recursive loop caller (`rate`, IN_LOOP + COLD_FALLBACK_SITE from entry early-return).
        let use_val_caller = JsName::new("use_value_closure".to_owned());
        assert!(spent_speed
            .evaluate_site(&SiteCostInput {
                caller: &use_val_caller,
                site: &site,
                criterion: Criterion::SmallCallee,
                flags: SiteFlags::default(),
                limit: spent_speed.caller_limit(3_200),
                bytes: 3_200,
                after: 3_652,
                callee_bytes: 440,
                removed: 0,
                callee_func: &pure_classifier,
            })
            .is_ok());

        let rate_caller = JsName::new("rate".to_owned());
        assert!(spent_speed
            .evaluate_site(&SiteCostInput {
                caller: &rate_caller,
                site: &site,
                criterion: Criterion::SmallCallee,
                flags: SiteFlags::default()
                    .with_if(SiteFlags::CALLER_RECURSIVE, true)
                    .with_if(SiteFlags::IN_LOOP, true)
                    .with_if(SiteFlags::COLD_FALLBACK_SITE, true),
                limit: spent_speed.caller_limit(5_000),
                bytes: 5_000,
                after: 5_460,
                callee_bytes: 440,
                removed: 0,
                callee_func: &pure_classifier,
            })
            .is_ok());

        // 4. Fail-closed negatives:
        //    - Non-loop shared cold-fallback site MUST reject.
        assert_eq!(
            spent_speed
                .evaluate_site(&SiteCostInput {
                    caller: &use_val_caller,
                    site: &site,
                    criterion: Criterion::SmallCallee,
                    flags: SiteFlags::default().with_if(SiteFlags::COLD_FALLBACK_SITE, true),
                    limit: spent_speed.caller_limit(1_000),
                    bytes: 1_000,
                    after: 1_440,
                    callee_bytes: 440,
                    removed: 0,
                    callee_func: &pure_classifier,
                })
                .err(),
            Some(InlineDecline::CostRejected)
        );
        //    - Non-loop caller above SPEED_NON_LOOP_GROWTH_CAP (4,608 B) MUST reject.
        assert_eq!(
            spent_speed
                .evaluate_site(&SiteCostInput {
                    caller: &use_val_caller,
                    site: &site,
                    criterion: Criterion::SmallCallee,
                    flags: SiteFlags::default(),
                    limit: spent_speed.caller_limit(SPEED_NON_LOOP_GROWTH_CAP + 100),
                    bytes: SPEED_NON_LOOP_GROWTH_CAP + 100,
                    after: SPEED_NON_LOOP_GROWTH_CAP + 540,
                    callee_bytes: 440,
                    removed: 0,
                    callee_func: &pure_classifier,
                })
                .err(),
            Some(InlineDecline::CostRejected)
        );
        //    - Calling (non-pure) classifier MUST reject when budget is spent.
        assert_eq!(
            spent_speed
                .evaluate_site(&SiteCostInput {
                    caller: &use_val_caller,
                    site: &site,
                    criterion: Criterion::SmallCallee,
                    flags: SiteFlags::default(),
                    limit: spent_speed.caller_limit(3_200),
                    bytes: 3_200,
                    after: 3_640,
                    callee_bytes: 440,
                    removed: 0,
                    callee_func: &calling_classifier,
                })
                .err(),
            Some(InlineDecline::CostRejected)
        );
    }

    #[test]
    fn wave9c_compact_in_loop_ref_leaf_bypasses_recursive_cap_and_fails_closed() {
        use crate::jir::origin::CallerLocation;
        use crate::jir::repr::{BlockTarget, OpKind, RCallee, SwitchCase};
        use crate::jir::semantic::CallSemantic;

        let ty = TypeId(1);
        let mk_item = |h: u64| ItemId {
            definition: DefinitionId {
                crate_id: 9,
                local_hash: h,
            },
            instantiation: 0,
        };
        let mk_accessor = |hash: u64, extra_ops: usize, with_hot_call: bool| -> Func {
            let mut b = FuncBuilder::new(
                mk_item(hash),
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        spread: None,
                        caller_location: false,
                        inline: InlineHint::None,
                    },
                    arguments: vec![ty],
                    result: ty,
                },
            );
            let p = b.param(ty, OriginId(0));
            let b_fast = b.block();
            let b_slow = b.block();
            let b_panic = b.block();
            let b_leaf = b.block();
            let b_inner = b.block();
            let b_join = b.block();
            b.terminate(
                FuncBuilder::ENTRY,
                RTerm::Switch {
                    scrut: p,
                    scrut_ty: ty,
                    cases: vec![SwitchCase::bare(0, b_fast)],
                    default: BlockTarget::bare(b_slow),
                },
            );
            b.terminate(b_fast, RTerm::Goto(BlockTarget::bare(b_join)));
            let mut cur = p;
            for _ in 0..extra_ops {
                cur = b.op(b_slow, OpKind::Copy(cur), ty, OriginId(0));
            }
            if with_hot_call {
                cur = b.op(
                    b_slow,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: mk_item(888),
                            link_name: crate::jir::StrId(0),
                        },
                        args: vec![cur],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                    ty,
                    OriginId(0),
                );
            }
            b.terminate(
                b_slow,
                RTerm::Switch {
                    scrut: cur,
                    scrut_ty: ty,
                    cases: vec![SwitchCase::bare(0, b_panic), SwitchCase::bare(1, b_leaf)],
                    default: BlockTarget::bare(b_inner),
                },
            );
            b.effect(
                b_panic,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: mk_item(999),
                        link_name: crate::jir::StrId(1),
                    },
                    args: vec![cur],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                OriginId(0),
            );
            b.terminate(b_panic, RTerm::Unreachable);
            b.terminate(b_leaf, RTerm::Goto(BlockTarget::bare(b_join)));
            b.terminate(b_inner, RTerm::Goto(BlockTarget::bare(b_join)));
            b.terminate(b_join, RTerm::Return(Some(p)));
            b.finish()
        };

        let compact_ref_leaf = mk_accessor(701, 16, false);
        let bloated_ops_leaf = mk_accessor(702, SPEED_SMALL_IN_LOOP_REF_LEAF_MAX_OPS + 1, false);
        let non_leaf_callee = mk_accessor(703, 4, true);
        let looping_callee = func_with_natural_loops(1);

        let speed_cost = CostModel::new(CostPolicy::SpeedFirst, 200_000);
        let caller = JsName::new("recursive_pic_walker".to_owned());
        let site = Site {
            block: RBlockId(1),
            op: 0,
            callee: JsName::new("node_size_like".to_owned()),
            has_track_caller: false,
            host_boundary: false,
        };
        let rec_loop_ref_flags = SiteFlags::default()
            .with_if(SiteFlags::CALLER_RECURSIVE, true)
            .with_if(SiteFlags::IN_LOOP, true)
            .with_if(SiteFlags::CALLEE_HAS_REF_PARAM, true);

        // Positive: compact 7-block `&self` acyclic leaf (520 B) inlines into a 10,500 B
        // PIC-expanded recursive caller's loop (past SPEED_RECURSIVE_LOOP_CALLER_CAP = 8,192 B,
        // still within SPEED_HOT_LOOP_CALLER_CAP = 18,432 B).
        assert!(is_speed_small_in_loop_leaf(
            rec_loop_ref_flags,
            &compact_ref_leaf,
            520
        ));
        let base_input = SiteCostInput {
            caller: &caller,
            site: &site,
            criterion: Criterion::LoopVirtualizable,
            flags: rec_loop_ref_flags,
            limit: speed_cost.caller_limit(10_500),
            bytes: 10_500,
            after: 11_020,
            callee_bytes: 520,
            removed: 0,
            callee_func: &compact_ref_leaf,
        };
        assert!(speed_cost.evaluate_site(&base_input).is_ok());

        // Negatives (fail closed):
        // 1. Missing CALLEE_HAS_REF_PARAM stays blocked past 256 B.
        assert!(!is_speed_small_in_loop_leaf(
            rec_loop_ref_flags.with_if(SiteFlags::CALLEE_HAS_REF_PARAM, false),
            &compact_ref_leaf,
            520
        ));
        assert_eq!(
            speed_cost
                .evaluate_site(&SiteCostInput {
                    flags: rec_loop_ref_flags.with_if(SiteFlags::CALLEE_HAS_REF_PARAM, false),
                    ..base_input
                })
                .err(),
            Some(InlineDecline::CostRejected)
        );
        // 2. Non-loop site stays blocked by SPEED_RECURSIVE_CALLER_CAP.
        assert!(!is_speed_small_in_loop_leaf(
            rec_loop_ref_flags.with_if(SiteFlags::IN_LOOP, false),
            &compact_ref_leaf,
            520
        ));
        // 3. Hot bytes exceeding SPEED_SMALL_IN_LOOP_REF_LEAF_FOOTPRINT (768 B) fail closed.
        assert!(!is_speed_small_in_loop_leaf(
            rec_loop_ref_flags,
            &compact_ref_leaf,
            1_024
        ));
        // 4. Op count > SPEED_SMALL_IN_LOOP_REF_LEAF_MAX_OPS fails closed.
        assert!(!is_speed_small_in_loop_leaf(
            rec_loop_ref_flags,
            &bloated_ops_leaf,
            520
        ));
        // 5. Non-leaf callee (hot call) and looping callee fail closed.
        assert!(!is_speed_small_in_loop_leaf(
            rec_loop_ref_flags,
            &non_leaf_callee,
            520
        ));
        assert!(!is_speed_small_in_loop_leaf(
            rec_loop_ref_flags,
            &looping_callee,
            520
        ));
        // 6. Oversized recursive caller past SPEED_HOT_LOOP_CALLER_CAP (18,432 B) STILL fails closed.
        assert_eq!(
            speed_cost
                .evaluate_site(&SiteCostInput {
                    limit: speed_cost.caller_limit(SPEED_HOT_LOOP_CALLER_CAP),
                    bytes: SPEED_HOT_LOOP_CALLER_CAP,
                    after: SPEED_HOT_LOOP_CALLER_CAP + 520,
                    ..base_input
                })
                .err(),
            Some(InlineDecline::CostRejected)
        );
    }
}
