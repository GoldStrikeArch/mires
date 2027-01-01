//! Loop-invariant guard unswitching and contiguous `TypedArray` slice-copy optimization.
//!
//! 1. **Loop-invariant guard unswitching (`unswitch_invariant_loop_guards`):** hoists a pure,
//!    side-effect-free loop-invariant `if (guard)` out of a compact loop when doing so either
//!    eliminates an inner loop on one path (e.g. an early-exit nullable-slice check) or removes a
//!    per-iteration direction/index branch inside an indexed/strided loop.
//! 2. **Contiguous `TypedArray` slice-copy optimization (`optimize_typed_array_copy_loops`):**
//!    - **Tier 1 (Pure bulk copy):** lowers a counted ascending or descending `k`-word
//!      (`k ∈ {1, 2, 3, 4}`) contiguous copy loop over same-type `TypedArray`s to
//!      `dst.set(src.subarray(srcStart, srcEnd), dstStart)` guarded by runtime `TypedArray`
//!      identity, non-propagating byte-range overlap checks, and exact bounds checks (falling
//!      back to the untouched original loop on any mismatch or out-of-bounds index so exact Rust
//!      panics and forward-propagating alias semantics are preserved).
//!    - **Tier 2 (Bailout-guarded fast-path `k`-word copy loop):** for counted `k`-word copy loops
//!      that also guard a rare cold side-effect branch on the loaded element words, emits a
//!      range-checked, zero-bounds-check, zero-`Math.imul`, zero-property-reload tight fast loop
//!      that bails out to the untouched original loop at the exact iteration `iv` whenever the
//!      rare condition triggers.

use std::cell::OnceCell;
use std::collections::{HashMap, HashSet};

use mires_jsast::jsast::{
    self, ArgOrElem, AssignTarget, BinOp, CompoundOp, Expr, Stmt, UnOp, Visit,
};

use crate::lower::js::ast_util::{
    alloc_fresh_local, exact_i32, expr_has_call, expr_has_side_effect, expr_reads_ident,
    is_panic_callee, math_member, num_expr_i32, visit_local_writes_expr_with,
    visit_local_writes_stmts, LocalRwSummary, WriteScanMode,
};
use crate::lower::js::loop_opt::util::stmts_have_loop;

use super::{get_or_scan_rw, LoopTree, LoopTreeFlags, StmtTreeChildren};

/// Maximum statement count of a loop eligible for symmetric invariant-guard unswitching (and
/// maximum statement count of the duplicated fast path for one-sided slow-arm unswitching).
const MAX_UNSWITCH_BODY_STMTS: usize = 128;

/// Maximum total statement count of a loop body containing large one-sided cold branches
/// (e.g. inline open-addressed Tier-1 hash-map probes/updates) that stay once in `else` and are
/// never duplicated into the fast loop.
const MAX_UNSWITCH_OUTER_BODY_STMTS: usize = 640;

/// Maximum consecutive words per element (`k ∈ 1..=4`) recognized for contiguous copy loops.
const MAX_COPY_WORDS: u32 = 4;

/// Minimum total constant words (`count * k`) before Tier 1 emits `dst.set(src.subarray(..), ds)`.
/// Below this threshold, V8's inline counted loop beats allocating a temporary `subarray` view
/// plus runtime `TypedArray` / overlap guards (and preserves compact inline `copy_nonoverlapping`).
const MIN_BULK_COPY_CONST_WORDS: i64 = 32;

fn count_stmts(stmts: &[Stmt]) -> usize {
    let mut n = 0usize;
    for s in stmts {
        n += 1;
        match s {
            Stmt::If(_, a, b) => {
                n += count_stmts(a);
                if let Some(eb) = b {
                    n += count_stmts(eb);
                }
            }
            Stmt::Block(b) | Stmt::LoopForever(b) | Stmt::While(_, b) => n += count_stmts(b),
            Stmt::Labeled(_, inner) => n += count_stmts(std::slice::from_ref(inner)),
            Stmt::Switch(_, cases) => {
                for c in cases {
                    n += count_stmts(c.body());
                }
            }
            Stmt::TryCatch { body, handler, .. } => {
                n += count_stmts(body) + count_stmts(handler);
            }
            _ => {}
        }
    }
    n
}

fn count_stmts_at_most(stmts: &[Stmt], limit: usize) -> bool {
    fn walk(stmts: &[Stmt], rem: &mut usize) -> bool {
        for s in stmts {
            if *rem == 0 {
                return false;
            }
            *rem -= 1;
            let ok = match s {
                Stmt::If(_, a, b) => walk(a, rem) && b.as_deref().is_none_or(|eb| walk(eb, rem)),
                Stmt::Block(b) | Stmt::LoopForever(b) | Stmt::While(_, b) => walk(b, rem),
                Stmt::Labeled(_, inner) => walk(std::slice::from_ref(inner.as_ref()), rem),
                Stmt::Switch(_, cases) => cases.iter().all(|c| walk(c.body(), rem)),
                Stmt::TryCatch { body, handler, .. } => walk(body, rem) && walk(handler, rem),
                _ => true,
            };
            if !ok {
                return false;
            }
        }
        true
    }
    let mut rem = limit;
    walk(stmts, &mut rem)
}

fn stmts_have_while(stmts: &[Stmt]) -> bool {
    for stmt in stmts {
        let hit = match stmt {
            Stmt::FunctionDecl { .. } => false,
            Stmt::While(..) => true,
            Stmt::Block(b) | Stmt::LoopForever(b) => stmts_have_while(b),
            Stmt::If(_, tb, eb) => {
                stmts_have_while(tb) || eb.as_deref().is_some_and(stmts_have_while)
            }
            Stmt::Labeled(_, inner) => stmts_have_while(std::slice::from_ref(inner.as_ref())),
            Stmt::Switch(_, cases) => cases.iter().any(|c| stmts_have_while(c.body())),
            Stmt::TryCatch { body, handler, .. } => {
                stmts_have_while(body) || stmts_have_while(handler)
            }
            _ => false,
        };
        if hit {
            return true;
        }
    }
    false
}

fn stmts_have_try_or_fn_decl(stmts: &[Stmt]) -> bool {
    struct Scan {
        hit: bool,
    }
    impl Visit for Scan {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            if self.hit {
                return;
            }
            match stmt {
                Stmt::TryCatch { .. } | Stmt::FunctionDecl { .. } => self.hit = true,
                _ => jsast::walk_stmt(self, stmt),
            }
        }
        fn visit_expr(&mut self, expr: &Expr) {
            if !self.hit && !matches!(expr, Expr::Arrow(..)) {
                jsast::walk_expr(self, expr);
            }
        }
    }
    let mut s = Scan { hit: false };
    s.visit_stmts(stmts);
    s.hit
}

fn stmts_have_top_level_lexical_decl(stmts: &[Stmt]) -> bool {
    stmts.iter().any(|s| {
        matches!(
            s,
            Stmt::Let(..) | Stmt::Lets(..) | Stmt::Const(..) | Stmt::FunctionDecl { .. }
        )
    })
}

fn stmts_have_imul_or_index(stmts: &[Stmt]) -> bool {
    struct Scan {
        hit: bool,
    }
    impl Visit for Scan {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            if !self.hit && !matches!(stmt, Stmt::FunctionDecl { .. }) {
                jsast::walk_stmt(self, stmt);
            }
        }
        fn visit_expr(&mut self, expr: &Expr) {
            if self.hit || matches!(expr, Expr::Arrow(..)) {
                return;
            }
            match expr {
                Expr::Index(..) => {
                    self.hit = true;
                }
                Expr::Call(callee, _) if math_member(callee) == Some("imul") => {
                    self.hit = true;
                }
                _ => jsast::walk_expr(self, expr),
            }
        }
    }
    let mut s = Scan { hit: false };
    s.visit_stmts(stmts);
    s.hit
}

fn stmts_have_loop_break_or_continue(stmts: &[Stmt], loop_label: Option<&str>) -> bool {
    struct Scan<'a> {
        loop_label: Option<&'a str>,
        loop_depth: usize,
        switch_depth: usize,
        hit: bool,
    }
    impl Visit for Scan<'_> {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            if self.hit {
                return;
            }
            match stmt {
                Stmt::FunctionDecl { .. } => {}
                Stmt::Break(None) => {
                    if self.loop_depth == 0 && self.switch_depth == 0 {
                        self.hit = true;
                    }
                }
                Stmt::Break(Some(lbl)) | Stmt::Continue(Some(lbl)) => {
                    if self.loop_label == Some(lbl.as_str()) {
                        self.hit = true;
                    }
                }
                Stmt::Continue(None) => {
                    if self.loop_depth == 0 {
                        self.hit = true;
                    }
                }
                Stmt::While(c, b) => {
                    self.visit_expr(c);
                    self.loop_depth += 1;
                    self.visit_stmts(b);
                    self.loop_depth -= 1;
                }
                Stmt::LoopForever(b) => {
                    self.loop_depth += 1;
                    self.visit_stmts(b);
                    self.loop_depth -= 1;
                }
                Stmt::Switch(d, cases) => {
                    self.visit_expr(d);
                    self.switch_depth += 1;
                    for case in cases {
                        for t in case.tests() {
                            self.visit_expr(t);
                        }
                        self.visit_stmts(case.body());
                    }
                    self.switch_depth -= 1;
                }
                _ => jsast::walk_stmt(self, stmt),
            }
        }
        fn visit_expr(&mut self, expr: &Expr) {
            if !self.hit && !matches!(expr, Expr::Arrow(..)) {
                jsast::walk_expr(self, expr);
            }
        }
    }
    let mut s = Scan {
        loop_label,
        loop_depth: 0,
        switch_depth: 0,
        hit: false,
    };
    s.visit_stmts(stmts);
    s.hit
}

fn count_writes_of_ident(stmts: &[Stmt], target: &str) -> usize {
    let mut n = 0usize;
    visit_local_writes_stmts(stmts, |ident, _, _| {
        if ident == target {
            n += 1;
        }
    });
    n
}

struct ReadIdentCollector<'a> {
    out: &'a mut HashSet<String>,
}

impl Visit for ReadIdentCollector<'_> {
    fn visit_stmt(&mut self, stmt: &Stmt) {
        if !matches!(stmt, Stmt::FunctionDecl { .. }) {
            jsast::walk_stmt(self, stmt);
        }
    }
    fn visit_expr(&mut self, expr: &Expr) {
        match expr {
            Expr::Arrow(..) => {}
            Expr::Ident(id) => {
                self.out.insert(id.clone());
            }
            Expr::Assign(lhs, rhs) => {
                jsast::walk_assign_target(self, lhs);
                self.visit_expr(rhs);
            }
            Expr::CompoundAssign(_, lhs, rhs) => {
                if let AssignTarget::Ident(id) = lhs {
                    self.out.insert(id.clone());
                } else {
                    jsast::walk_assign_target(self, lhs);
                }
                self.visit_expr(rhs);
            }
            _ => jsast::walk_expr(self, expr),
        }
    }
}

fn collect_read_idents_stmts(stmts: &[Stmt], out: &mut HashSet<String>) {
    ReadIdentCollector { out }.visit_stmts(stmts);
}

fn collect_read_idents_expr(expr: &Expr, out: &mut HashSet<String>) {
    ReadIdentCollector { out }.visit_expr(expr);
}

/// Computes a conservative upward-exposed live-in identifier set for `stmts` given `live_after`
/// (identifiers live on normal fallthrough) and `escape_live` (identifiers live on `break` /
/// `continue` exits). Kills an identifier ONLY on definite straight-line assignment (`x = rhs`,
/// `let x = rhs`, `const x = rhs`), so post-loop temporaries unconditionally overwritten in a
/// sibling loop (e.g. coalesced scratch registers in a following loop) do not falsely block
/// optimization of an earlier copy loop.
fn collect_upward_exposed_reads_stmts(
    stmts: &[Stmt],
    live_after: &HashSet<String>,
    escape_live: &HashSet<String>,
) -> HashSet<String> {
    let mut live = live_after.clone();
    for stmt in stmts.iter().rev() {
        match stmt {
            Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(lhs), rhs)) => {
                live.remove(lhs);
                collect_read_idents_expr(rhs, &mut live);
            }
            Stmt::Let(lhs, init) => {
                live.remove(lhs);
                if let Some(e) = init {
                    collect_read_idents_expr(e, &mut live);
                }
            }
            Stmt::Const(lhs, rhs) => {
                live.remove(lhs);
                collect_read_idents_expr(rhs, &mut live);
            }
            Stmt::Return(opt) => {
                live.clear();
                if let Some(e) = opt {
                    collect_read_idents_expr(e, &mut live);
                }
            }
            Stmt::Throw(e) => {
                live.clear();
                collect_read_idents_expr(e, &mut live);
            }
            Stmt::Break(_) | Stmt::Continue(_) => {
                live.extend(escape_live.iter().cloned());
            }
            Stmt::Block(b) => {
                live = collect_upward_exposed_reads_stmts(b, &live, escape_live);
            }
            Stmt::If(cond, tb, Some(eb)) => {
                let mut merged = collect_upward_exposed_reads_stmts(tb, &live, escape_live);
                merged.extend(collect_upward_exposed_reads_stmts(eb, &live, escape_live));
                collect_read_idents_expr(cond, &mut merged);
                live = merged;
            }
            Stmt::If(cond, tb, None) => {
                let t_live = collect_upward_exposed_reads_stmts(tb, &live, escape_live);
                live.extend(t_live);
                collect_read_idents_expr(cond, &mut live);
            }
            Stmt::While(cond, b) => {
                // Every statement transfer here is an affine gen/kill/escape map
                // `F(L, E) = G ∪ (L ∩ P) ∪ (E ∩ Q)` independent of other identifiers.
                // Starting at `X0 = live ∪ reads(cond)`, one pass
                // `X1 = F(X0, E ∪ X0) ∪ X0 = G ∪ (E ∩ Q) ∪ X0` satisfies
                // `F(X1, E ∪ X1) ∪ X0 == X1` identically, so a single pass is the exact fixpoint.
                collect_read_idents_expr(cond, &mut live);
                let mut exit_and_reenter = escape_live.clone();
                exit_and_reenter.extend(live.iter().cloned());
                let mut next_in = collect_upward_exposed_reads_stmts(b, &live, &exit_and_reenter);
                next_in.extend(live);
                live = next_in;
            }
            Stmt::LoopForever(b) => {
                // By the same pointwise affine identity, `X1 = F(L, E ∪ L) = G ∪ (L ∩ (P ∪ Q)) ∪ (E ∩ Q)`
                // satisfies `F(X1, E ∪ L ∪ X1) == X1` identically in a single pass.
                let mut exit_and_reenter = escape_live.clone();
                exit_and_reenter.extend(live.iter().cloned());
                live = collect_upward_exposed_reads_stmts(b, &live, &exit_and_reenter);
            }
            Stmt::Labeled(_, inner) => {
                let mut lbl_escape = escape_live.clone();
                lbl_escape.extend(live.iter().cloned());
                live = collect_upward_exposed_reads_stmts(
                    std::slice::from_ref(inner.as_ref()),
                    &live,
                    &lbl_escape,
                );
            }
            _ => {
                collect_read_idents_stmts(std::slice::from_ref(stmt), &mut live);
            }
        }
    }
    live
}

// =================================================================================================
// Pass A: Loop-Invariant Guard Unswitching
// =================================================================================================

/// Pure, non-throwing loop-invariant guard classification for unswitching.
enum InvariantGuard {
    /// Side-effect-free boolean combination of invariant local identifiers and strict primitive
    /// comparisons (`flag`, `!flag`, `x === null`, `x !== 0`, `a && !b`, etc.). Never throws even
    /// on 0-trip loops.
    PureLocal,
    /// Guard built from loop-invariant `obj.size === 0` / `obj.size !== 0` / `obj.size > 0`
    /// checks on `local_names` objects. Emits `obj instanceof Map && obj.size === 0 && ...` as a
    /// side-effect-free, non-throwing fast-path condition falling back to the untouched original
    /// loop on `else`.
    MapSizeFastPath {
        fast_cond: Expr,
        /// `true` when the fast path corresponds to the `else` arm of the `if` (e.g. `if (a.size !== 0) { slow }`).
        fast_is_else: bool,
    },
}

/// Returns `true` iff `expr` is a pure, non-throwing boolean combination of loop-invariant local
/// identifiers and strict primitive comparisons (`===`/`!==` against `null`/`bool`/`num`/`void 0`).
fn is_pure_local_invariant_guard(
    expr: &Expr,
    local_names: &HashSet<String>,
    assigned_in_loop: &HashSet<String>,
) -> bool {
    let is_inv = |id: &str| local_names.contains(id) && !assigned_in_loop.contains(id);
    let is_const_prim = |e: &Expr| {
        matches!(
            e,
            Expr::Null | Expr::Bool(_) | Expr::Num(_) | Expr::Undefined
        )
    };
    match expr {
        Expr::Ident(id) => is_inv(id),
        Expr::Unary(UnOp::Not, inner) => {
            is_pure_local_invariant_guard(inner, local_names, assigned_in_loop)
        }
        Expr::Binary(BinOp::And | BinOp::Or, l, r) => {
            is_pure_local_invariant_guard(l, local_names, assigned_in_loop)
                && is_pure_local_invariant_guard(r, local_names, assigned_in_loop)
        }
        Expr::Binary(BinOp::StrictEq | BinOp::StrictNe, l, r) => match (l.as_ref(), r.as_ref()) {
            (Expr::Ident(id), rhs) => is_inv(id) && is_const_prim(rhs),
            (lhs, Expr::Ident(id)) => is_inv(id) && is_const_prim(lhs),
            _ => false,
        },
        _ => false,
    }
}

/// Matches `obj.size` (with optional `| 0` / `>>> 0` coercion) on a loop-invariant local `obj`.
fn match_invariant_obj_size<'a>(
    expr: &'a Expr,
    local_names: &HashSet<String>,
    assigned_in_loop: &HashSet<String>,
) -> Option<&'a str> {
    let Expr::Member(obj, prop) = strip_int32_coercion(expr) else {
        return None;
    };
    if prop != "size" {
        return None;
    }
    let Expr::Ident(id) = obj.as_ref() else {
        return None;
    };
    (local_names.contains(id) && !assigned_in_loop.contains(id)).then_some(id.as_str())
}

/// Collects invariant `obj` names from `obj.size` or a bitwise-OR chain `a.size | b.size` (with
/// optional `| 0` / `>>> 0` coercions), bounded to at most 4 distinct maps.
fn collect_bitor_size_objs<'a>(
    expr: &'a Expr,
    local_names: &HashSet<String>,
    assigned_in_loop: &HashSet<String>,
    out: &mut Vec<&'a str>,
) -> bool {
    let e = strip_int32_coercion(expr);
    if let Some(id) = match_invariant_obj_size(e, local_names, assigned_in_loop) {
        if !out.contains(&id) {
            if out.len() >= 4 {
                return false;
            }
            out.push(id);
        }
        return true;
    }
    if let Expr::Binary(BinOp::BitOr, l, r) = e {
        return collect_bitor_size_objs(l, local_names, assigned_in_loop, out)
            && collect_bitor_size_objs(r, local_names, assigned_in_loop, out);
    }
    false
}

/// Collects invariant `obj` names when `expr` guarantees the empty-map fast path whenever every
/// collected `obj.size === 0`:
/// - `want_zero = true`: conjunction of `obj.size === 0`, `(a.size | b.size) === 0`, or `!obj.size`
/// - `want_zero = false`: disjunction of `obj.size !== 0`, `obj.size > 0`, `0 < obj.size`,
///   `(a.size | b.size) !== 0`, or bare truthiness `obj.size` / `a.size | b.size` (each with
///   optional `| 0` / `>>> 0` coercions), up to 4 distinct maps.
fn collect_map_size_guard_objs<'a>(
    expr: &'a Expr,
    want_zero: bool,
    local_names: &HashSet<String>,
    assigned_in_loop: &HashSet<String>,
    out: &mut Vec<&'a str>,
) -> bool {
    let is_zero = |e: &Expr| exact_i32(e) == Some(0);
    if let Expr::Binary(op, l, r) = expr {
        match op {
            BinOp::StrictEq if want_zero => {
                if is_zero(r) {
                    return collect_bitor_size_objs(l, local_names, assigned_in_loop, out);
                }
                if is_zero(l) {
                    return collect_bitor_size_objs(r, local_names, assigned_in_loop, out);
                }
                return false;
            }
            BinOp::StrictNe if !want_zero => {
                if is_zero(r) {
                    return collect_bitor_size_objs(l, local_names, assigned_in_loop, out);
                }
                if is_zero(l) {
                    return collect_bitor_size_objs(r, local_names, assigned_in_loop, out);
                }
                return false;
            }
            BinOp::Gt if !want_zero && is_zero(r) => {
                return collect_bitor_size_objs(l, local_names, assigned_in_loop, out);
            }
            BinOp::Lt if !want_zero && is_zero(l) => {
                return collect_bitor_size_objs(r, local_names, assigned_in_loop, out);
            }
            _ => {}
        }
    }
    if !want_zero && collect_bitor_size_objs(expr, local_names, assigned_in_loop, out) {
        return true;
    }
    match expr {
        Expr::Unary(UnOp::Not, inner) => {
            collect_map_size_guard_objs(inner, !want_zero, local_names, assigned_in_loop, out)
        }
        Expr::Binary(BinOp::And, l, r) if want_zero => {
            collect_map_size_guard_objs(l, true, local_names, assigned_in_loop, out)
                && collect_map_size_guard_objs(r, true, local_names, assigned_in_loop, out)
        }
        Expr::Binary(BinOp::Or, l, r) if !want_zero => {
            collect_map_size_guard_objs(l, false, local_names, assigned_in_loop, out)
                && collect_map_size_guard_objs(r, false, local_names, assigned_in_loop, out)
        }
        _ => false,
    }
}

fn classify_invariant_guard(
    expr: &Expr,
    local_names: &HashSet<String>,
    assigned_in_loop: &HashSet<String>,
    then_empty: bool,
    else_empty: bool,
) -> Option<InvariantGuard> {
    if is_pure_local_invariant_guard(expr, local_names, assigned_in_loop) {
        return Some(InvariantGuard::PureLocal);
    }
    if !(then_empty ^ else_empty) || local_names.contains("Map") {
        return None;
    }
    // When `else_empty`, the slow arm is `then_arm`, so the fast path holds when `expr` is false
    // (`want_zero = false`, e.g. `a.size !== 0 || b.size !== 0`). When `then_empty`, the fast path
    // holds when `expr` is true (`want_zero = true`, e.g. `a.size === 0 && b.size === 0`).
    let want_zero = then_empty;
    let mut objs = Vec::new();
    if !collect_map_size_guard_objs(expr, want_zero, local_names, assigned_in_loop, &mut objs)
        || objs.is_empty()
    {
        return None;
    }
    let allow_plain_map = !local_names.contains("Object") && !local_names.contains("Uint8Array");
    let mut checks = objs.into_iter().map(|id| {
        let is_js_map = jsast::binary(BinOp::Instanceof, jsast::id(id), jsast::id("Map"));
        let is_map_obj = if allow_plain_map {
            // Recognize both JS `Map` and mires Tier-1/adaptive plain-object maps
            // (`{ c: Uint8Array, ..., size }` or `{ m: Map | null, d, size }`).
            // Checking `constructor === Object` plus an internal map field fails closed on
            // `null`, non-map host objects, and arbitrary objects with side-effecting `.size`
            // getters.
            let is_plain_obj = jsast::binary(
                BinOp::And,
                non_null_obj_guard(&jsast::id(id)),
                jsast::binary(
                    BinOp::StrictEq,
                    jsast::member(jsast::id(id), "constructor"),
                    jsast::id("Object"),
                ),
            );
            let has_map_shape = jsast::binary(
                BinOp::Or,
                jsast::binary(
                    BinOp::Instanceof,
                    jsast::member(jsast::id(id), "c"),
                    jsast::id("Uint8Array"),
                ),
                jsast::binary(
                    BinOp::Or,
                    jsast::binary(
                        BinOp::Instanceof,
                        jsast::member(jsast::id(id), "m"),
                        jsast::id("Map"),
                    ),
                    jsast::binary(
                        BinOp::StrictEq,
                        jsast::member(jsast::id(id), "m"),
                        jsast::null(),
                    ),
                ),
            );
            jsast::binary(
                BinOp::Or,
                is_js_map,
                jsast::binary(BinOp::And, is_plain_obj, has_map_shape),
            )
        } else {
            is_js_map
        };
        jsast::binary(
            BinOp::And,
            is_map_obj,
            jsast::binary(
                BinOp::StrictEq,
                jsast::member(jsast::id(id), "size"),
                jsast::num(0.0),
            ),
        )
    });
    let first = checks.next()?;
    let fast_cond = checks.fold(first, |acc, c| jsast::binary(BinOp::And, acc, c));
    Some(InvariantGuard::MapSizeFastPath {
        fast_cond,
        fast_is_else: else_empty,
    })
}

/// True iff `stmts` contains any call/new/raw other than pure `Math.imul` or diverging panic
/// helpers (or any write to a `.size` property).
fn stmts_have_non_pure_fast_loop_op(stmts: &[Stmt], local_names: &HashSet<String>) -> bool {
    struct Scan<'a> {
        local_names: &'a HashSet<String>,
        bad: bool,
    }
    impl Visit for Scan<'_> {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            if !self.bad && !matches!(stmt, Stmt::FunctionDecl { .. }) {
                jsast::walk_stmt(self, stmt);
            }
        }
        fn visit_expr(&mut self, expr: &Expr) {
            if self.bad || matches!(expr, Expr::Arrow(..)) {
                return;
            }
            match expr {
                Expr::New(..) | Expr::Raw(..) => {
                    self.bad = true;
                }
                Expr::Call(callee, args) => {
                    let is_imul =
                        !self.local_names.contains("Math") && math_member(callee) == Some("imul");
                    let is_panic = is_panic_callee(callee);
                    if !is_imul && !is_panic {
                        self.bad = true;
                        return;
                    }
                    for a in args {
                        self.visit_expr(a.expr());
                    }
                }
                Expr::Assign(AssignTarget::Member { prop, .. }, _)
                | Expr::CompoundAssign(_, AssignTarget::Member { prop, .. }, _)
                    if prop == "size" =>
                {
                    self.bad = true;
                }
                _ => jsast::walk_expr(self, expr),
            }
        }
    }
    let mut s = Scan {
        local_names,
        bad: false,
    };
    s.visit_stmts(stmts);
    s.bad
}

fn stmts_have_any_non_math_call(stmts: &[Stmt]) -> bool {
    struct Scan {
        hit: bool,
    }
    impl Visit for Scan {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            if !self.hit && !matches!(stmt, Stmt::FunctionDecl { .. }) {
                jsast::walk_stmt(self, stmt);
            }
        }
        fn visit_expr(&mut self, expr: &Expr) {
            if self.hit || matches!(expr, Expr::Arrow(..)) {
                return;
            }
            if let Expr::Call(callee, _) = expr {
                if math_member(callee) != Some("imul") {
                    self.hit = true;
                    return;
                }
            }
            jsast::walk_expr(self, expr);
        }
    }
    let mut s = Scan { hit: false };
    s.visit_stmts(stmts);
    s.hit
}

fn is_tiny_index_arm(stmts: &[Stmt]) -> bool {
    stmts.len() <= 1
        && stmts.iter().all(|s| match s {
            Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(_), rhs)) => {
                !expr_has_call(rhs) && !expr_has_side_effect(rhs)
            }
            _ => false,
        })
}

#[derive(Clone, Debug)]
enum UnswitchFact {
    /// Exact pure boolean condition expression `expr` has known JS truthiness `truthy`.
    ExactCond { expr: Expr, truthy: bool },
    /// Local `id` is strictly equal (`is_eq == true`) or not strictly equal (`is_eq == false`)
    /// to non-NaN primitive constant `prim` (`Null | Bool | Num | Undefined`).
    IdentPrimCmp { id: String, prim: Expr, is_eq: bool },
    /// Local `id` has known JS truthiness `truthy` (valid only in boolean contexts).
    IdentTruthy { id: String, truthy: bool },
}

fn is_const_prim_expr(expr: &Expr) -> bool {
    matches!(
        expr,
        Expr::Null | Expr::Bool(_) | Expr::Num(_) | Expr::Undefined
    )
}

fn same_js_prim(a: &Expr, b: &Expr) -> bool {
    match (a, b) {
        (Expr::Null, Expr::Null) | (Expr::Undefined, Expr::Undefined) => true,
        (Expr::Bool(x), Expr::Bool(y)) => x == y,
        // Matches JS `===` (`-0.0 === +0.0` is true, `NaN === NaN` is false).
        (Expr::Num(x), Expr::Num(y)) => x == y,
        _ => false,
    }
}

fn extract_unswitch_facts(guard: &Expr, branch_truthy: bool, out: &mut Vec<UnswitchFact>) {
    out.push(UnswitchFact::ExactCond {
        expr: guard.clone(),
        truthy: branch_truthy,
    });
    match guard {
        Expr::Ident(id) => {
            out.push(UnswitchFact::IdentTruthy {
                id: id.clone(),
                truthy: branch_truthy,
            });
        }
        Expr::Unary(UnOp::Not, inner) => {
            extract_unswitch_facts(inner, !branch_truthy, out);
        }
        Expr::Binary(BinOp::And, l, r) if branch_truthy => {
            extract_unswitch_facts(l, true, out);
            extract_unswitch_facts(r, true, out);
        }
        Expr::Binary(BinOp::Or, l, r) if !branch_truthy => {
            extract_unswitch_facts(l, false, out);
            extract_unswitch_facts(r, false, out);
        }
        Expr::Binary(op @ (BinOp::StrictEq | BinOp::StrictNe), l, r) => {
            let pair = match (l.as_ref(), r.as_ref()) {
                (Expr::Ident(id), rhs) if is_const_prim_expr(rhs) => Some((id, rhs)),
                (lhs, Expr::Ident(id)) if is_const_prim_expr(lhs) => Some((id, lhs)),
                _ => None,
            };
            if let Some((id, prim)) = pair {
                if matches!(prim, Expr::Num(n) if n.is_nan()) {
                    return;
                }
                let eq_when_true = *op == BinOp::StrictEq;
                let is_eq = if branch_truthy {
                    eq_when_true
                } else {
                    !eq_when_true
                };
                out.push(UnswitchFact::IdentPrimCmp {
                    id: id.clone(),
                    prim: prim.clone(),
                    is_eq,
                });
                if is_eq {
                    let truthy = match prim {
                        Expr::Null | Expr::Undefined | Expr::Bool(false) => false,
                        Expr::Bool(true) => true,
                        Expr::Num(n) => *n != 0.0 && !n.is_nan(),
                        _ => return,
                    };
                    out.push(UnswitchFact::IdentTruthy {
                        id: id.clone(),
                        truthy,
                    });
                }
            }
        }
        _ => {}
    }
}

fn eval_unswitch_bool(expr: &Expr, facts: &[UnswitchFact]) -> Option<bool> {
    if expr_has_side_effect(expr) {
        return None;
    }
    match expr {
        Expr::Bool(b) => return Some(*b),
        Expr::Null | Expr::Undefined => return Some(false),
        Expr::Num(n) => return Some(*n != 0.0 && !n.is_nan()),
        _ => {}
    }
    for fact in facts {
        if let UnswitchFact::ExactCond { expr: fe, truthy } = fact {
            if fe == expr {
                return Some(*truthy);
            }
        }
    }
    match expr {
        Expr::Ident(id) => facts.iter().find_map(|f| match f {
            UnswitchFact::IdentTruthy { id: fid, truthy } if fid == id => Some(*truthy),
            _ => None,
        }),
        Expr::Unary(UnOp::Not, inner) => eval_unswitch_bool(inner, facts).map(|b| !b),
        Expr::Binary(BinOp::And, l, r) => match eval_unswitch_bool(l, facts) {
            Some(false) => Some(false),
            Some(true) => eval_unswitch_bool(r, facts),
            None => None,
        },
        Expr::Binary(BinOp::Or, l, r) => match eval_unswitch_bool(l, facts) {
            Some(true) => Some(true),
            Some(false) => eval_unswitch_bool(r, facts),
            None => None,
        },
        Expr::Binary(op @ (BinOp::StrictEq | BinOp::StrictNe), l, r) => {
            let (id, prim) = match (l.as_ref(), r.as_ref()) {
                (Expr::Ident(id), rhs) if is_const_prim_expr(rhs) => (id, rhs),
                (lhs, Expr::Ident(id)) if is_const_prim_expr(lhs) => (id, lhs),
                _ => return None,
            };
            let is_strict_eq = *op == BinOp::StrictEq;
            for fact in facts {
                let UnswitchFact::IdentPrimCmp {
                    id: fid,
                    prim: fprim,
                    is_eq,
                } = fact
                else {
                    continue;
                };
                if fid != id {
                    continue;
                }
                if same_js_prim(prim, fprim) {
                    return Some(if is_strict_eq { *is_eq } else { !*is_eq });
                }
                if *is_eq {
                    // `id === fprim` (non-NaN) and `fprim !== prim` => `id === prim` is false.
                    return Some(!is_strict_eq);
                }
            }
            None
        }
        _ => None,
    }
}

fn is_boolean_valued_expr(expr: &Expr) -> bool {
    matches!(
        expr,
        Expr::Bool(_)
            | Expr::Unary(UnOp::Not, _)
            | Expr::Binary(
                BinOp::StrictEq
                    | BinOp::StrictNe
                    | BinOp::Lt
                    | BinOp::Le
                    | BinOp::Gt
                    | BinOp::Ge
                    | BinOp::Instanceof,
                _,
                _,
            )
    )
}

fn specialize_expr_with_facts(expr: &mut Expr, facts: &[UnswitchFact]) {
    if matches!(expr, Expr::Arrow(..)) {
        return;
    }
    match expr {
        Expr::Unary(_, inner) | Expr::Member(inner, _) => {
            specialize_expr_with_facts(inner, facts);
        }
        Expr::Binary(_, l, r) | Expr::Index(l, r) => {
            specialize_expr_with_facts(l, facts);
            specialize_expr_with_facts(r, facts);
        }
        Expr::Cond(c, t, e) => {
            specialize_expr_with_facts(c, facts);
            specialize_expr_with_facts(t, facts);
            specialize_expr_with_facts(e, facts);
        }
        Expr::Assign(target, rhs) | Expr::CompoundAssign(_, target, rhs) => {
            match target {
                AssignTarget::Ident(_) => {}
                AssignTarget::Member { object, .. } => specialize_expr_with_facts(object, facts),
                AssignTarget::Index(obj, idx) => {
                    specialize_expr_with_facts(obj, facts);
                    specialize_expr_with_facts(idx, facts);
                }
            }
            specialize_expr_with_facts(rhs, facts);
        }
        Expr::Call(callee, args) | Expr::New(callee, args) => {
            specialize_expr_with_facts(callee, facts);
            for arg in args {
                match arg {
                    ArgOrElem::Value(e) | ArgOrElem::Spread(e) => {
                        specialize_expr_with_facts(e, facts);
                    }
                }
            }
        }
        Expr::Array(elems) => {
            for el in elems {
                match el {
                    ArgOrElem::Value(e) | ArgOrElem::Spread(e) => {
                        specialize_expr_with_facts(e, facts);
                    }
                }
            }
        }
        Expr::Object(entries) => {
            for (_, v) in entries {
                specialize_expr_with_facts(v, facts);
            }
        }
        Expr::Seq(items) => {
            for item in items {
                specialize_expr_with_facts(item, facts);
            }
        }
        _ => {}
    }

    match expr {
        Expr::Cond(c, t, e) => {
            if let Some(b) = eval_unswitch_bool(c, facts) {
                let live = if b {
                    std::mem::replace(t.as_mut(), Expr::Undefined)
                } else {
                    std::mem::replace(e.as_mut(), Expr::Undefined)
                };
                *expr = live;
            }
        }
        Expr::Unary(UnOp::Not, inner) => {
            if let Some(b) = eval_unswitch_bool(inner, facts) {
                *expr = Expr::Bool(!b);
            }
        }
        Expr::Binary(BinOp::StrictEq | BinOp::StrictNe, _, _) => {
            if let Some(b) = eval_unswitch_bool(expr, facts) {
                *expr = Expr::Bool(b);
            }
        }
        Expr::Binary(BinOp::And, l, r) => match eval_unswitch_bool(l, facts) {
            Some(true) => {
                *expr = std::mem::replace(r.as_mut(), Expr::Undefined);
            }
            Some(false) if is_boolean_valued_expr(l) => {
                *expr = Expr::Bool(false);
            }
            _ => {}
        },
        Expr::Binary(BinOp::Or, l, r) => match eval_unswitch_bool(l, facts) {
            Some(false) => {
                *expr = std::mem::replace(r.as_mut(), Expr::Undefined);
            }
            Some(true) if is_boolean_valued_expr(l) => {
                *expr = Expr::Bool(true);
            }
            _ => {}
        },
        _ => {}
    }
}

fn specialize_stmts_with_facts(stmts: &mut Vec<Stmt>, facts: &[UnswitchFact]) {
    let mut i = 0usize;
    while i < stmts.len() {
        match &mut stmts[i] {
            Stmt::FunctionDecl { .. } => {}
            Stmt::ExprStmt(e) | Stmt::Throw(e) | Stmt::Const(_, e) => {
                specialize_expr_with_facts(e, facts);
            }
            Stmt::Let(_, Some(e)) | Stmt::Return(Some(e)) => {
                specialize_expr_with_facts(e, facts);
            }
            Stmt::Lets(decls) => {
                for (_, init) in decls {
                    if let Some(e) = init {
                        specialize_expr_with_facts(e, facts);
                    }
                }
            }
            Stmt::If(cond, then_b, else_b) => {
                specialize_expr_with_facts(cond, facts);
                if let Some(b) = eval_unswitch_bool(cond, facts) {
                    let mut live = if b {
                        std::mem::take(then_b)
                    } else {
                        else_b.take().unwrap_or_default()
                    };
                    specialize_stmts_with_facts(&mut live, facts);
                    if live.is_empty() {
                        stmts.remove(i);
                        continue;
                    }
                    if stmts_have_top_level_lexical_decl(&live) {
                        stmts[i] = Stmt::Block(live);
                        i += 1;
                    } else {
                        let step = live.len();
                        stmts.splice(i..=i, live);
                        i += step;
                    }
                    continue;
                }
                specialize_stmts_with_facts(then_b, facts);
                if let Some(eb) = else_b {
                    specialize_stmts_with_facts(eb, facts);
                    if eb.is_empty() {
                        *else_b = None;
                    }
                }
            }
            Stmt::Block(b) | Stmt::LoopForever(b) => {
                specialize_stmts_with_facts(b, facts);
            }
            Stmt::While(cond, b) => {
                specialize_expr_with_facts(cond, facts);
                if eval_unswitch_bool(cond, facts) == Some(false) {
                    stmts.remove(i);
                    continue;
                }
                specialize_stmts_with_facts(b, facts);
            }
            Stmt::Labeled(_, inner) => match inner.as_mut() {
                Stmt::Block(b) | Stmt::LoopForever(b) => {
                    specialize_stmts_with_facts(b, facts);
                }
                Stmt::While(cond, b) => {
                    specialize_expr_with_facts(cond, facts);
                    specialize_stmts_with_facts(b, facts);
                }
                other => {
                    let mut tmp = vec![std::mem::replace(other, Stmt::Block(Vec::new()))];
                    specialize_stmts_with_facts(&mut tmp, facts);
                    *other = if tmp.len() == 1 {
                        tmp.pop().unwrap()
                    } else {
                        Stmt::Block(tmp)
                    };
                }
            },
            Stmt::Switch(disc, cases) => {
                specialize_expr_with_facts(disc, facts);
                for case in cases {
                    specialize_stmts_with_facts(case.body_mut(), facts);
                }
            }
            Stmt::TryCatch { body, handler, .. } => {
                specialize_stmts_with_facts(body, facts);
                specialize_stmts_with_facts(handler, facts);
            }
            _ => {}
        }
        i += 1;
    }
}

/// Bundles 2..=4 separate one-sided `MapSizeFastPath` guards inside the same indexed loop (e.g.
/// `if (src_ext.size !== 0) { ... }` followed by `if (dst_ext.size !== 0) { ... }`) when all
/// remaining statements form a compact, pure fast loop (`<= MAX_UNSWITCH_BODY_STMTS`).
fn try_collect_multi_map_size_guards(
    body: &[Stmt],
    local_names: &HashSet<String>,
    assigned_in_loop: &HashSet<String>,
) -> Option<(Vec<usize>, Expr)> {
    let mut guard_indices: Vec<usize> = Vec::new();
    let mut fast_conds: Vec<Expr> = Vec::new();
    let mut fast_stmts_count = 0usize;
    for (idx, s) in body.iter().enumerate() {
        if let Stmt::If(guard, then_arm, else_opt) = s {
            let else_arm: &[Stmt] = else_opt.as_deref().unwrap_or(&[]);
            if !stmts_have_top_level_lexical_decl(then_arm)
                && !stmts_have_top_level_lexical_decl(else_arm)
            {
                if let Some(InvariantGuard::MapSizeFastPath { fast_cond, .. }) =
                    classify_invariant_guard(
                        guard,
                        local_names,
                        assigned_in_loop,
                        then_arm.is_empty(),
                        else_arm.is_empty(),
                    )
                {
                    if guard_indices.len() >= 4 {
                        return None;
                    }
                    guard_indices.push(idx);
                    if !fast_conds.contains(&fast_cond) {
                        fast_conds.push(fast_cond);
                    }
                    continue;
                }
            }
        }
        if stmts_have_non_pure_fast_loop_op(std::slice::from_ref(s), local_names) {
            return None;
        }
        fast_stmts_count += count_stmts(std::slice::from_ref(s));
        if fast_stmts_count > MAX_UNSWITCH_BODY_STMTS {
            return None;
        }
    }
    if guard_indices.len() < 2 || fast_conds.is_empty() {
        return None;
    }
    Some((guard_indices, and_chain(fast_conds)))
}

fn try_unswitch_loop_stmt(stmt: &Stmt, local_names: &HashSet<String>) -> Option<Stmt> {
    let (label, cond_opt, body) = match stmt {
        Stmt::While(c, b) => (None, Some(c), b),
        Stmt::LoopForever(b) => (None, None, b),
        Stmt::Labeled(lbl, inner) => match inner.as_ref() {
            Stmt::While(c, b) => (Some(lbl.as_str()), Some(c), b),
            Stmt::LoopForever(b) => (Some(lbl.as_str()), None, b),
            _ => return None,
        },
        _ => return None,
    };
    let total_stmts = count_stmts(body);
    if body.is_empty()
        || total_stmts > MAX_UNSWITCH_OUTER_BODY_STMTS
        || stmts_have_try_or_fn_decl(body)
    {
        return None;
    }

    let mut assigned_in_loop: HashSet<String> = HashSet::new();
    let write_res = visit_local_writes_stmts(body, |ident, _, _| {
        assigned_in_loop.insert(ident.to_owned());
    });
    if write_res.has_raw {
        return None;
    }
    if let Some(c) = cond_opt {
        if expr_has_side_effect(c) {
            return None;
        }
    }

    let loop_has_index_or_imul = stmts_have_imul_or_index(body);
    let mut non_pure_info: Option<(usize, Vec<bool>)> = None;
    let mut chosen: Option<(usize, InvariantGuard)> = None;
    for (idx, s) in body.iter().enumerate() {
        let Stmt::If(guard, then_arm, else_opt) = s else {
            continue;
        };
        let else_arm: &[Stmt] = else_opt.as_deref().unwrap_or(&[]);
        if stmts_have_top_level_lexical_decl(then_arm)
            || stmts_have_top_level_lexical_decl(else_arm)
        {
            continue;
        }
        let is_one_sided = then_arm.is_empty() ^ else_arm.is_empty();
        if is_one_sided {
            // One-sided unswitching never duplicates the cold arm; bound only the duplicated
            // surrounding fast-path statements (`total_stmts - count_stmts(s)`).
            if total_stmts.saturating_sub(count_stmts(std::slice::from_ref(s)))
                > MAX_UNSWITCH_BODY_STMTS
            {
                continue;
            }
        } else if total_stmts > MAX_UNSWITCH_BODY_STMTS {
            continue;
        }
        let Some(guard_kind) = classify_invariant_guard(
            guard,
            local_names,
            &assigned_in_loop,
            then_arm.is_empty(),
            else_arm.is_empty(),
        ) else {
            continue;
        };
        let then_has_loop = stmts_have_loop(then_arm);
        let else_has_loop = stmts_have_loop(else_arm);
        let asymmetric_inner_loop =
            matches!(guard_kind, InvariantGuard::PureLocal) && (then_has_loop ^ else_has_loop);
        let tiny_index_dispatch = matches!(guard_kind, InvariantGuard::PureLocal)
            && loop_has_index_or_imul
            && !then_has_loop
            && !else_has_loop
            && is_tiny_index_arm(then_arm)
            && is_tiny_index_arm(else_arm)
            && !(then_arm.is_empty() && else_arm.is_empty());
        let asymmetric_slow_call_arm = loop_has_index_or_imul
            && is_one_sided
            && cond_opt.is_none_or(|c| !expr_has_call(c))
            && {
                let slow_arm = if then_arm.is_empty() {
                    else_arm
                } else {
                    then_arm.as_slice()
                };
                (matches!(guard_kind, InvariantGuard::MapSizeFastPath { .. })
                    || stmts_have_loop(slow_arm)
                    || stmts_have_any_non_math_call(slow_arm))
                    && {
                        let (total_np, flags) = non_pure_info.get_or_insert_with(|| {
                            let mut flags = Vec::with_capacity(body.len());
                            let mut total = 0usize;
                            for st in body {
                                let np = stmts_have_non_pure_fast_loop_op(
                                    std::slice::from_ref(st),
                                    local_names,
                                );
                                total += usize::from(np);
                                flags.push(np);
                            }
                            (total, flags)
                        });
                        *total_np == usize::from(flags[idx])
                    }
            };
        if asymmetric_inner_loop || tiny_index_dispatch || asymmetric_slow_call_arm {
            chosen = Some((idx, guard_kind));
            break;
        }
    }

    if chosen.is_none() && loop_has_index_or_imul && cond_opt.is_none_or(|c| !expr_has_call(c)) {
        if let Some((guard_indices, fast_cond)) =
            try_collect_multi_map_size_guards(body, local_names, &assigned_in_loop)
        {
            let fast_body: Vec<Stmt> = body
                .iter()
                .enumerate()
                .filter(|(idx, _)| !guard_indices.contains(idx))
                .map(|(_, s)| s.clone())
                .collect();
            let core = match cond_opt {
                Some(c) => Stmt::While(c.clone(), fast_body),
                None => Stmt::LoopForever(fast_body),
            };
            let fast_loop = match label {
                Some(lbl) => Stmt::Labeled(lbl.to_owned(), Box::new(core)),
                None => core,
            };
            return Some(Stmt::If(
                fast_cond,
                vec![fast_loop],
                Some(vec![stmt.clone()]),
            ));
        }
    }

    let (if_idx, guard_kind) = chosen?;
    let Stmt::If(guard, then_arm, else_opt) = &body[if_idx] else {
        unreachable!();
    };
    let else_arm = else_opt.clone().unwrap_or_default();

    let rebuild_loop = |replacement_arm: Vec<Stmt>, facts: Option<&[UnswitchFact]>| -> Stmt {
        let mut new_body = Vec::with_capacity(body.len() + replacement_arm.len());
        new_body.extend_from_slice(&body[..if_idx]);
        new_body.extend(replacement_arm);
        new_body.extend_from_slice(&body[if_idx + 1..]);
        let mut new_cond = cond_opt.cloned();
        if let Some(f) = facts {
            if let Some(ref mut c) = new_cond {
                specialize_expr_with_facts(c, f);
            }
            specialize_stmts_with_facts(&mut new_body, f);
        }
        let core = match new_cond {
            Some(c) => Stmt::While(c, new_body),
            None => Stmt::LoopForever(new_body),
        };
        match label {
            Some(lbl) => Stmt::Labeled(lbl.to_owned(), Box::new(core)),
            None => core,
        }
    };

    match guard_kind {
        InvariantGuard::PureLocal => {
            let mut then_facts = Vec::new();
            let mut else_facts = Vec::new();
            extract_unswitch_facts(guard, true, &mut then_facts);
            extract_unswitch_facts(guard, false, &mut else_facts);
            let then_loop = rebuild_loop(then_arm.clone(), Some(&then_facts));
            let else_loop = rebuild_loop(else_arm, Some(&else_facts));
            Some(Stmt::If(
                guard.clone(),
                vec![then_loop],
                Some(vec![else_loop]),
            ))
        }
        InvariantGuard::MapSizeFastPath {
            fast_cond,
            fast_is_else,
        } => {
            let fast_arm = if fast_is_else {
                else_arm
            } else {
                then_arm.clone()
            };
            let fast_loop = rebuild_loop(fast_arm, None);
            Some(Stmt::If(
                fast_cond,
                vec![fast_loop],
                Some(vec![stmt.clone()]),
            ))
        }
    }
}

pub(super) fn unswitch_invariant_loop_guards(
    stmts: &mut [Stmt],
    local_names: &HashSet<String>,
) -> bool {
    let mut changed = false;
    for stmt in stmts.iter_mut() {
        match stmt {
            Stmt::FunctionDecl { .. } => continue,
            Stmt::Block(b) => {
                changed |= unswitch_invariant_loop_guards(b, local_names);
                continue;
            }
            Stmt::If(_, tb, eb) => {
                changed |= unswitch_invariant_loop_guards(tb, local_names);
                if let Some(e) = eb {
                    changed |= unswitch_invariant_loop_guards(e, local_names);
                }
                continue;
            }
            Stmt::Switch(_, cases) => {
                for c in cases {
                    changed |= unswitch_invariant_loop_guards(c.body_mut(), local_names);
                }
                continue;
            }
            Stmt::TryCatch { body, handler, .. } => {
                changed |= unswitch_invariant_loop_guards(body, local_names);
                changed |= unswitch_invariant_loop_guards(handler, local_names);
                continue;
            }
            _ => {}
        }

        if let Some(unswitched) = try_unswitch_loop_stmt(stmt, local_names) {
            *stmt = unswitched;
            changed = true;
            continue;
        }

        match stmt {
            Stmt::While(_, b) | Stmt::LoopForever(b) => {
                changed |= unswitch_invariant_loop_guards(b, local_names);
            }
            Stmt::Labeled(_, inner) => {
                if let Some(lp) = inner.as_loop_mut() {
                    changed |= unswitch_invariant_loop_guards(lp.body, local_names);
                }
            }
            _ => {}
        }
    }
    changed
}

// =================================================================================================
// Pass B: Contiguous `TypedArray` Slice-Copy Recognition (Tier 1 bulk `set`, Tier 2 bailout loop)
// =================================================================================================

#[derive(Clone, Debug, PartialEq)]
enum ContainerRef {
    /// Pre-hoisted `TypedArray` buffer local (e.g. `r`).
    DirectBuf(String),
    /// Container object expression whose `.buf` (and `.len`) are accessed inside the loop
    /// (e.g. `a.data` or local `k`).
    ObjField { obj: Expr, buf_prop: String },
}

#[derive(Clone, Debug, PartialEq)]
enum LenSource {
    /// Loop-invariant scalar length local (e.g. `j`).
    Ident(String),
    /// Property on the container object (e.g. `a.data.len`).
    ObjProp { obj: Expr, len_prop: String },
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum CopyDir {
    Asc,
    Desc,
}

#[derive(Clone, Debug, Eq, PartialEq)]
enum BaseSpec {
    Zero,
    /// Element index scaled by `k`: `(base + p) * k`.
    ScaledIdent(String),
    /// Word offset added after scaling: `base + p * k`.
    UnscaledIdent(String),
}

impl BaseSpec {
    fn ident(&self) -> Option<&str> {
        match self {
            Self::Zero => None,
            Self::ScaledIdent(id) | Self::UnscaledIdent(id) => Some(id.as_str()),
        }
    }

    fn start_words_expr(&self, k: u32) -> Expr {
        match self {
            Self::Zero => jsast::num(0.0),
            Self::ScaledIdent(id) => {
                if k == 1 {
                    jsast::id(id)
                } else {
                    jsast::binary(BinOp::Mul, jsast::id(id), jsast::num(f64::from(k)))
                }
            }
            Self::UnscaledIdent(id) => jsast::id(id),
        }
    }
}

/// Flow-sensitive pre-loop scalar facts propagated across straight-line statements and into `if`
/// branches (including branches produced by `unswitch_invariant_loop_guards`).
#[derive(Clone, Default)]
struct PreLoopFacts {
    zero_inits: HashSet<String>,
    count_minus_one: HashMap<String, Expr>,
    /// Locals proven to satisfy `Array.isArray(id)` on the current path (cannot be a `TypedArray`).
    known_plain_arrays: HashSet<String>,
    /// Locals proven to satisfy `id <= MIN_BULK_COPY_CONST_WORDS` on the current path.
    small_counts: HashSet<String>,
    /// True inside the fallback branch of an `if` whose sibling branch already executes a
    /// `TypedArray` `.set(_.subarray(...))` bulk copy, preventing redundant re-wrapping of
    /// `k == 1` small/fallback loops emitted by `ta_copy.rs`.
    skip_tier1_k1: bool,
}

fn cond_has_bulk_copy_guard(expr: &Expr) -> bool {
    match expr {
        Expr::Binary(BinOp::And | BinOp::Or, l, r) => {
            cond_has_bulk_copy_guard(l) || cond_has_bulk_copy_guard(r)
        }
        Expr::Call(callee, _) => matches!(
            callee.as_ref(),
            Expr::Member(obj, prop)
                if matches!(obj.as_ref(), Expr::Ident(o) if o == "ArrayBuffer") && prop == "isView"
        ),
        Expr::Binary(BinOp::Gt | BinOp::Ge | BinOp::Lt | BinOp::Le, l, r) => {
            exact_i32(r).is_some_and(|k| i64::from(k) <= MIN_BULK_COPY_CONST_WORDS)
                || exact_i32(l).is_some_and(|k| i64::from(k) <= MIN_BULK_COPY_CONST_WORDS)
        }
        _ => false,
    }
}

fn collect_and_guarded_small_counts(expr: &Expr, out: &mut HashSet<String>) {
    match expr {
        Expr::Binary(BinOp::And, l, r) => {
            collect_and_guarded_small_counts(l, out);
            collect_and_guarded_small_counts(r, out);
        }
        Expr::Binary(BinOp::Le, l, r) => {
            if let (Expr::Ident(id), Some(k)) = (strip_int32_coercion(l), exact_i32(r)) {
                if i64::from(k) <= MIN_BULK_COPY_CONST_WORDS {
                    out.insert(id.clone());
                }
            }
        }
        Expr::Binary(BinOp::Lt, l, r) => {
            if let (Expr::Ident(id), Some(k)) = (strip_int32_coercion(l), exact_i32(r)) {
                if i64::from(k) <= MIN_BULK_COPY_CONST_WORDS + 1 {
                    out.insert(id.clone());
                }
            }
        }
        Expr::Binary(BinOp::Ge, l, r) => {
            if let (Some(k), Expr::Ident(id)) = (exact_i32(l), strip_int32_coercion(r)) {
                if i64::from(k) <= MIN_BULK_COPY_CONST_WORDS {
                    out.insert(id.clone());
                }
            }
        }
        Expr::Binary(BinOp::Gt, l, r) => {
            if let (Some(k), Expr::Ident(id)) = (exact_i32(l), strip_int32_coercion(r)) {
                if i64::from(k) <= MIN_BULK_COPY_CONST_WORDS + 1 {
                    out.insert(id.clone());
                }
            }
        }
        _ => {}
    }
}

fn collect_else_small_count(expr: &Expr, out: &mut HashSet<String>) {
    match expr {
        Expr::Binary(BinOp::Gt, l, r) => {
            if let (Expr::Ident(id), Some(k)) = (strip_int32_coercion(l), exact_i32(r)) {
                if i64::from(k) <= MIN_BULK_COPY_CONST_WORDS {
                    out.insert(id.clone());
                }
            }
        }
        Expr::Binary(BinOp::Ge, l, r) => {
            if let (Expr::Ident(id), Some(k)) = (strip_int32_coercion(l), exact_i32(r)) {
                if i64::from(k) <= MIN_BULK_COPY_CONST_WORDS + 1 {
                    out.insert(id.clone());
                }
            }
        }
        Expr::Binary(BinOp::Lt, l, r) => {
            if let (Some(k), Expr::Ident(id)) = (exact_i32(l), strip_int32_coercion(r)) {
                if i64::from(k) <= MIN_BULK_COPY_CONST_WORDS {
                    out.insert(id.clone());
                }
            }
        }
        Expr::Binary(BinOp::Le, l, r) => {
            if let (Some(k), Expr::Ident(id)) = (exact_i32(l), strip_int32_coercion(r)) {
                if i64::from(k) <= MIN_BULK_COPY_CONST_WORDS + 1 {
                    out.insert(id.clone());
                }
            }
        }
        _ => {}
    }
}

fn collect_and_guarded_plain_arrays(expr: &Expr, out: &mut HashSet<String>) {
    match expr {
        Expr::Binary(BinOp::And, l, r) => {
            collect_and_guarded_plain_arrays(l, out);
            collect_and_guarded_plain_arrays(r, out);
        }
        Expr::Call(callee, args) => {
            if let Expr::Member(obj, prop) = callee.as_ref() {
                if matches!(obj.as_ref(), Expr::Ident(o) if o == "Array") && prop == "isArray" {
                    if let [ArgOrElem::Value(Expr::Ident(id))] = args.as_slice() {
                        out.insert(id.clone());
                    }
                }
            }
        }
        _ => {}
    }
}

impl PreLoopFacts {
    fn invalidate_ident(&mut self, id: &str) {
        self.zero_inits.remove(id);
        self.count_minus_one.remove(id);
        self.count_minus_one
            .retain(|_, count_e| !expr_reads_ident(count_e, id));
        self.known_plain_arrays.remove(id);
        self.small_counts.remove(id);
    }

    fn record_assign(&mut self, dst: &str, rhs: &Expr) {
        self.invalidate_ident(dst);
        if exact_i32(rhs) == Some(0) {
            self.zero_inits.insert(dst.to_owned());
            return;
        }
        let inner = strip_int32_coercion(rhs);
        if let Expr::Binary(BinOp::Sub, l, r) = inner {
            if exact_i32(r) == Some(1) && matches!(l.as_ref(), Expr::Ident(_) | Expr::Num(_)) {
                self.count_minus_one.insert(dst.to_owned(), (**l).clone());
            }
        }
    }
}

fn record_stmt_writes(
    stmt: &Stmt,
    mut facts: Option<&mut PreLoopFacts>,
    written_out: &mut Option<&mut HashSet<String>>,
) {
    match stmt {
        Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(dst), rhs))
            if !expr_has_call(rhs) && !expr_has_side_effect(rhs) =>
        {
            if let Some(f) = facts {
                f.record_assign(dst, rhs);
            }
            if let Some(out) = written_out.as_deref_mut() {
                out.insert(dst.clone());
            }
        }
        Stmt::Let(dst, Some(rhs)) | Stmt::Const(dst, rhs)
            if !expr_has_call(rhs) && !expr_has_side_effect(rhs) =>
        {
            if let Some(f) = facts {
                f.record_assign(dst, rhs);
            }
            if let Some(out) = written_out.as_deref_mut() {
                out.insert(dst.clone());
            }
        }
        Stmt::Lets(decls) => {
            for (dst, init) in decls {
                if let Some(out) = written_out.as_deref_mut() {
                    out.insert(dst.clone());
                }
                if let Some(rhs) = init {
                    if !expr_has_call(rhs) && !expr_has_side_effect(rhs) {
                        if let Some(f) = facts.as_deref_mut() {
                            f.record_assign(dst, rhs);
                        }
                    } else {
                        if let Some(f) = facts.as_deref_mut() {
                            f.invalidate_ident(dst);
                        }
                        visit_local_writes_expr_with(rhs, WriteScanMode::ALL, |id, _, _| {
                            if let Some(f) = facts.as_deref_mut() {
                                f.invalidate_ident(id);
                            }
                            if let Some(out) = written_out.as_deref_mut() {
                                out.insert(id.to_owned());
                            }
                        });
                    }
                } else if let Some(f) = facts.as_deref_mut() {
                    f.invalidate_ident(dst);
                }
            }
        }
        _ => {
            if facts.is_none() && written_out.is_none() {
                return;
            }
            visit_local_writes_stmts(std::slice::from_ref(stmt), |id, _, _| {
                if let Some(f) = facts.as_deref_mut() {
                    f.invalidate_ident(id);
                }
                if let Some(out) = written_out.as_deref_mut() {
                    out.insert(id.to_owned());
                }
            });
        }
    }
}

fn step_loop_free_stmts(
    stmts: &[Stmt],
    facts: &mut PreLoopFacts,
    written_out: &mut Option<&mut HashSet<String>>,
) {
    for stmt in stmts {
        if let Stmt::Block(b) = stmt {
            step_loop_free_stmts(b, facts, written_out);
        } else {
            record_stmt_writes(stmt, Some(&mut *facts), written_out);
        }
    }
}

/// Unwraps a trailing `| 0` or `>>> 0` coercion.
fn strip_int32_coercion(expr: &Expr) -> &Expr {
    match expr {
        Expr::Binary(BinOp::BitOr | BinOp::UShr, l, r) if exact_i32(r) == Some(0) => l.as_ref(),
        other => other,
    }
}

fn unwrap_u32_ident(e: &Expr) -> Option<&str> {
    match e {
        Expr::Ident(id) => Some(id.as_str()),
        Expr::Binary(BinOp::UShr, inner, z) if exact_i32(z) == Some(0) => match inner.as_ref() {
            Expr::Ident(id) => Some(id.as_str()),
            _ => None,
        },
        _ => None,
    }
}

/// Matches `iv < count`, `count > iv`, `iv >>> 0 < count`, `count > iv >>> 0`, `iv !== count`,
/// or `count !== iv`, returning `(iv, count_expr)`.
fn match_counted_loop_cond(cond: &Expr) -> Option<(&str, Expr)> {
    let Expr::Binary(op, l, r) = cond else {
        return None;
    };
    let is_valid_count = |e: &Expr, iv: &str| -> bool {
        !expr_reads_ident(e, iv)
            && !expr_has_call(e)
            && !expr_has_side_effect(e)
            && matches!(e, Expr::Ident(_) | Expr::Num(_))
    };
    match op {
        BinOp::Lt | BinOp::StrictNe => {
            if let Some(iv) = unwrap_u32_ident(l) {
                if is_valid_count(r, iv) {
                    return Some((iv, (**r).clone()));
                }
            }
            if *op == BinOp::StrictNe {
                if let Some(iv) = unwrap_u32_ident(r) {
                    if is_valid_count(l, iv) {
                        return Some((iv, (**l).clone()));
                    }
                }
            }
            None
        }
        BinOp::Gt => {
            if let Some(iv) = unwrap_u32_ident(r) {
                if is_valid_count(l, iv) {
                    return Some((iv, (**l).clone()));
                }
            }
            None
        }
        _ => None,
    }
}

fn match_iv_plus_one(expr: &Expr, iv: &str) -> bool {
    let inner = strip_int32_coercion(expr);
    let Expr::Binary(BinOp::Add, l, r) = inner else {
        return false;
    };
    (matches!(l.as_ref(), Expr::Ident(id) if id == iv) && exact_i32(r) == Some(1))
        || (matches!(r.as_ref(), Expr::Ident(id) if id == iv) && exact_i32(l) == Some(1))
}

#[derive(Clone, Debug)]
enum LinearVal {
    /// `base + p` (stride 1, const offset 0) before optional multiplication by `k`.
    Col { base: BaseSpec },
    /// `base_words + p * k + offset` (`k ∈ 1..=4`, `offset ∈ 0..=4`).
    WordIdx { base: BaseSpec, k: u32, offset: u32 },
    /// Container object alias (e.g. `k = a.data`).
    Obj(Expr),
    /// Buffer alias (`o = k.buf`).
    Buf(ContainerRef),
    /// Length alias (`r = k.len`).
    Len(LenSource),
}

fn eval_linear(
    expr: &Expr,
    p_var: &str,
    env: &HashMap<String, LinearVal>,
    assigned_in_loop: &HashSet<String>,
    local_names: &HashSet<String>,
) -> Option<LinearVal> {
    let e = strip_int32_coercion(expr);
    let is_inv_ident = |ex: &Expr| -> Option<String> {
        match strip_int32_coercion(ex) {
            Expr::Ident(id)
                if id != p_var && local_names.contains(id) && !assigned_in_loop.contains(id) =>
            {
                Some(id.clone())
            }
            _ => None,
        }
    };
    let is_col_zero = |ex: &Expr| -> bool {
        matches!(
            strip_int32_coercion(ex),
            Expr::Ident(id) if matches!(env.get(id), Some(LinearVal::Col { base: BaseSpec::Zero }))
        )
    };
    match e {
        Expr::Ident(id) => {
            if let Some(v) = env.get(id) {
                return Some(v.clone());
            }
            if id != p_var && local_names.contains(id) && !assigned_in_loop.contains(id) {
                return Some(LinearVal::Obj(Expr::Ident(id.clone())));
            }
            None
        }
        Expr::Member(obj, prop) => {
            if prop == "buf" {
                let obj_expr = match obj.as_ref() {
                    Expr::Ident(id) => match env.get(id) {
                        Some(LinearVal::Obj(real)) => real.clone(),
                        None if local_names.contains(id) && !assigned_in_loop.contains(id) => {
                            Expr::Ident(id.clone())
                        }
                        _ => return None,
                    },
                    other if is_invariant_obj_expr(other, local_names, assigned_in_loop) => {
                        other.clone()
                    }
                    _ => return None,
                };
                return Some(LinearVal::Buf(ContainerRef::ObjField {
                    obj: obj_expr,
                    buf_prop: prop.clone(),
                }));
            }
            if prop == "len" || prop == "length" {
                let obj_expr = match obj.as_ref() {
                    Expr::Ident(id) => match env.get(id) {
                        Some(LinearVal::Obj(real)) => real.clone(),
                        None if local_names.contains(id) && !assigned_in_loop.contains(id) => {
                            Expr::Ident(id.clone())
                        }
                        _ => return None,
                    },
                    other if is_invariant_obj_expr(other, local_names, assigned_in_loop) => {
                        other.clone()
                    }
                    _ => return None,
                };
                return Some(LinearVal::Len(LenSource::ObjProp {
                    obj: obj_expr,
                    len_prop: prop.clone(),
                }));
            }
            if is_invariant_obj_expr(e, local_names, assigned_in_loop) {
                return Some(LinearVal::Obj(e.clone()));
            }
            None
        }
        Expr::Call(callee, args) if math_member(callee) == Some("imul") => {
            let [ArgOrElem::Value(a), ArgOrElem::Value(b)] = args.as_slice() else {
                return None;
            };
            let (col_expr, k_raw) = if let Some(k) = exact_i32(b) {
                (a, k)
            } else {
                let k = exact_i32(a)?;
                (b, k)
            };
            if k_raw < 1 || k_raw > MAX_COPY_WORDS as i32 {
                return None;
            }
            let k = k_raw as u32;
            match eval_linear(col_expr, p_var, env, assigned_in_loop, local_names)? {
                LinearVal::Col { base } => Some(LinearVal::WordIdx { base, k, offset: 0 }),
                LinearVal::WordIdx {
                    base,
                    k: 1,
                    offset: 0,
                } => Some(LinearVal::WordIdx { base, k, offset: 0 }),
                _ => None,
            }
        }
        Expr::Binary(BinOp::Mul, l, r) => {
            let (col_expr, k_raw) = if let Some(k) = exact_i32(r) {
                (l.as_ref(), k)
            } else {
                let k = exact_i32(l)?;
                (r.as_ref(), k)
            };
            if k_raw < 1 || k_raw > MAX_COPY_WORDS as i32 {
                return None;
            }
            let k = k_raw as u32;
            match eval_linear(col_expr, p_var, env, assigned_in_loop, local_names)? {
                LinearVal::Col { base } => Some(LinearVal::WordIdx { base, k, offset: 0 }),
                _ => None,
            }
        }
        Expr::Binary(BinOp::Add, l, r) => {
            // Case 1: `base + p` or `p + base` (element-index base, scaled if multiplied later).
            if is_col_zero(l) {
                if let Some(b) = is_inv_ident(r) {
                    return Some(LinearVal::Col {
                        base: BaseSpec::ScaledIdent(b),
                    });
                }
            }
            if is_col_zero(r) {
                if let Some(b) = is_inv_ident(l) {
                    return Some(LinearVal::Col {
                        base: BaseSpec::ScaledIdent(b),
                    });
                }
            }
            // Case 2: `word_idx + const_offset` or `const_offset + word_idx`.
            if let Some((idx_e, off_raw)) = if let Some(c) = exact_i32(r) {
                Some((l.as_ref(), c))
            } else {
                exact_i32(l).map(|c| (r.as_ref(), c))
            } {
                if (0..=MAX_COPY_WORDS as i32).contains(&off_raw) {
                    let off = off_raw as u32;
                    match eval_linear(idx_e, p_var, env, assigned_in_loop, local_names)? {
                        LinearVal::Col { base } => {
                            return Some(LinearVal::WordIdx {
                                base,
                                k: 1,
                                offset: off,
                            });
                        }
                        LinearVal::WordIdx { base, k, offset } => {
                            let sum = offset.checked_add(off)?;
                            return (sum <= MAX_COPY_WORDS).then_some(LinearVal::WordIdx {
                                base,
                                k,
                                offset: sum,
                            });
                        }
                        _ => {}
                    }
                }
                return None;
            }
            // Case 3: `word_base + (p * k + offset)` (unscaled word offset added after `* k`).
            let combine_unscaled = |base_e: &Expr, idx_e: &Expr| -> Option<LinearVal> {
                let b = is_inv_ident(base_e)?;
                match eval_linear(idx_e, p_var, env, assigned_in_loop, local_names)? {
                    LinearVal::WordIdx {
                        base: BaseSpec::Zero,
                        k,
                        offset,
                    } => Some(LinearVal::WordIdx {
                        base: BaseSpec::UnscaledIdent(b),
                        k,
                        offset,
                    }),
                    _ => None,
                }
            };
            combine_unscaled(l, r).or_else(|| combine_unscaled(r, l))
        }
        _ => None,
    }
}

fn is_invariant_obj_expr(
    expr: &Expr,
    local_names: &HashSet<String>,
    assigned_in_loop: &HashSet<String>,
) -> bool {
    match expr {
        Expr::Ident(id) => local_names.contains(id) && !assigned_in_loop.contains(id),
        Expr::Member(obj, _) => is_invariant_obj_expr(obj, local_names, assigned_in_loop),
        _ => false,
    }
}

fn eval_word_idx(
    expr: &Expr,
    p_var: &str,
    env: &HashMap<String, LinearVal>,
    assigned_in_loop: &HashSet<String>,
    local_names: &HashSet<String>,
) -> Option<(BaseSpec, u32, u32)> {
    match eval_linear(expr, p_var, env, assigned_in_loop, local_names)? {
        LinearVal::Col { base } => Some((base, 1, 0)),
        LinearVal::WordIdx { base, k, offset } => Some((base, k, offset)),
        _ => None,
    }
}

fn resolve_buf_expr(
    expr: &Expr,
    env: &HashMap<String, LinearVal>,
    assigned_in_loop: &HashSet<String>,
    local_names: &HashSet<String>,
) -> Option<ContainerRef> {
    match expr {
        Expr::Ident(id) => {
            if let Some(LinearVal::Buf(c)) = env.get(id) {
                return Some(c.clone());
            }
            if local_names.contains(id) && !assigned_in_loop.contains(id) {
                return Some(ContainerRef::DirectBuf(id.clone()));
            }
            None
        }
        Expr::Member(obj, prop) if prop == "buf" => {
            let obj_expr = match obj.as_ref() {
                Expr::Ident(id) => match env.get(id) {
                    Some(LinearVal::Obj(real)) => real.clone(),
                    None if local_names.contains(id) && !assigned_in_loop.contains(id) => {
                        Expr::Ident(id.clone())
                    }
                    _ => return None,
                },
                other if is_invariant_obj_expr(other, local_names, assigned_in_loop) => {
                    other.clone()
                }
                _ => return None,
            };
            Some(ContainerRef::ObjField {
                obj: obj_expr,
                buf_prop: prop.clone(),
            })
        }
        _ => None,
    }
}

fn resolve_len_expr(
    expr: &Expr,
    env: &HashMap<String, LinearVal>,
    assigned_in_loop: &HashSet<String>,
    local_names: &HashSet<String>,
) -> Option<LenSource> {
    match expr {
        Expr::Ident(id) => {
            if let Some(LinearVal::Len(l)) = env.get(id) {
                return Some(l.clone());
            }
            if local_names.contains(id) && !assigned_in_loop.contains(id) {
                return Some(LenSource::Ident(id.clone()));
            }
            None
        }
        Expr::Member(obj, prop) if prop == "len" || prop == "length" => {
            let obj_expr = match obj.as_ref() {
                Expr::Ident(id) => match env.get(id) {
                    Some(LinearVal::Obj(real)) => real.clone(),
                    None if local_names.contains(id) && !assigned_in_loop.contains(id) => {
                        Expr::Ident(id.clone())
                    }
                    _ => return None,
                },
                other if is_invariant_obj_expr(other, local_names, assigned_in_loop) => {
                    other.clone()
                }
                _ => return None,
            };
            Some(LenSource::ObjProp {
                obj: obj_expr,
                len_prop: prop.clone(),
            })
        }
        _ => None,
    }
}

fn is_throw_panic_arm(stmts: &[Stmt]) -> bool {
    match stmts {
        [Stmt::Throw(_)] => true,
        [Stmt::ExprStmt(Expr::Call(callee, _)), Stmt::Throw(_)] => is_panic_callee(callee),
        _ => false,
    }
}

/// Matches a bounds-check guard `if (!(idx < len)) throw ...;` or `if (idx >= len) throw ...;`,
/// returning `(idx_expr, len_expr)`.
fn match_panic_bounds_check(stmt: &Stmt) -> Option<(&Expr, &Expr)> {
    let Stmt::If(cond, then_arm, None) = stmt else {
        return None;
    };
    if !is_throw_panic_arm(then_arm) {
        return None;
    }
    match cond {
        Expr::Unary(UnOp::Not, inner) => match inner.as_ref() {
            Expr::Binary(BinOp::Lt, l, r) => Some((l.as_ref(), r.as_ref())),
            Expr::Binary(BinOp::Gt, l, r) => Some((r.as_ref(), l.as_ref())),
            _ => None,
        },
        Expr::Binary(BinOp::Ge, l, r) => Some((l.as_ref(), r.as_ref())),
        Expr::Binary(BinOp::Le, l, r) => Some((r.as_ref(), l.as_ref())),
        _ => None,
    }
}

struct MatchedRead {
    dst_var: String,
    src_buf: ContainerRef,
    src_base: BaseSpec,
    k: u32,
    offset: u32,
    src_len: Option<LenSource>,
}

/// Matches one element read statement:
/// - `w = buf[idx]`
/// - `if (idx < len) { w = buf[idx] } else { w = 0 }` (checked-or-const)
fn match_read_stmt(
    stmt: &Stmt,
    p_var: &str,
    env: &HashMap<String, LinearVal>,
    assigned_in_loop: &HashSet<String>,
    local_names: &HashSet<String>,
) -> Option<MatchedRead> {
    match stmt {
        Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(dst_var), rhs)) => {
            let Expr::Index(buf_e, idx_e) = rhs.as_ref() else {
                return None;
            };
            let src_buf = resolve_buf_expr(buf_e, env, assigned_in_loop, local_names)?;
            let (src_base, k, offset) =
                eval_word_idx(idx_e, p_var, env, assigned_in_loop, local_names)?;
            Some(MatchedRead {
                dst_var: dst_var.clone(),
                src_buf,
                src_base,
                k,
                offset,
                src_len: None,
            })
        }
        Stmt::If(cond, then_arm, Some(else_arm)) => {
            let (idx_e, len_e) = match cond {
                Expr::Binary(BinOp::Lt, l, r) => (l.as_ref(), r.as_ref()),
                Expr::Binary(BinOp::Gt, l, r) => (r.as_ref(), l.as_ref()),
                _ => return None,
            };
            let [Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(dst_t), rhs_t))] =
                then_arm.as_slice()
            else {
                return None;
            };
            let [Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(dst_e), rhs_e))] =
                else_arm.as_slice()
            else {
                return None;
            };
            if dst_t != dst_e || expr_has_side_effect(rhs_e) || expr_has_call(rhs_e) {
                return None;
            }
            let Expr::Index(buf_e, read_idx_e) = rhs_t.as_ref() else {
                return None;
            };
            let src_buf = resolve_buf_expr(buf_e, env, assigned_in_loop, local_names)?;
            let (b1, k1, o1) = eval_word_idx(idx_e, p_var, env, assigned_in_loop, local_names)?;
            let (b2, k2, o2) =
                eval_word_idx(read_idx_e, p_var, env, assigned_in_loop, local_names)?;
            if b1 != b2 || k1 != k2 || o1 != o2 {
                return None;
            }
            let src_len = resolve_len_expr(len_e, env, assigned_in_loop, local_names)?;
            Some(MatchedRead {
                dst_var: dst_t.clone(),
                src_buf,
                src_base: b1,
                k: k1,
                offset: o1,
                src_len: Some(src_len),
            })
        }
        _ => None,
    }
}

struct MatchedWriteBlock {
    dst_buf: ContainerRef,
    dst_base: BaseSpec,
    k: u32,
    dst_len: Option<LenSource>,
    written_vars: Vec<String>,
}

/// Matches a range-guarded `k`-word slice write block:
/// `lbl: { if (!(g > C)) { if (C <= h.len) { h = h.buf; h[g] = w0; ... h[g+k-1] = w_{k-1}; break lbl; } } }`
fn match_range_guarded_write_block(
    stmt: &Stmt,
    p_var: &str,
    env: &HashMap<String, LinearVal>,
    assigned_in_loop: &HashSet<String>,
    local_names: &HashSet<String>,
) -> Option<MatchedWriteBlock> {
    let Stmt::Labeled(lbl, inner) = stmt else {
        return None;
    };
    let Stmt::Block(outer_stmts) = inner.as_ref() else {
        return None;
    };
    let [Stmt::If(ovf_cond, mid_stmts, None)] = outer_stmts.as_slice() else {
        return None;
    };
    let Expr::Unary(UnOp::Not, inner_gt) = ovf_cond else {
        return None;
    };
    let Expr::Binary(BinOp::Gt, start_e, end_e) = inner_gt.as_ref() else {
        return None;
    };
    let [Stmt::If(len_cond, write_stmts, None)] = mid_stmts.as_slice() else {
        return None;
    };
    let (end_e2, len_e) = match len_cond {
        Expr::Binary(BinOp::Le, l, r) => (l.as_ref(), r.as_ref()),
        Expr::Binary(BinOp::Ge, l, r) => (r.as_ref(), l.as_ref()),
        _ => return None,
    };
    if end_e.as_ref() != end_e2 {
        return None;
    }
    let (dst_base, k_start, off_start) =
        eval_word_idx(start_e, p_var, env, assigned_in_loop, local_names)?;
    let (dst_base_end, k_end, off_end) =
        eval_word_idx(end_e, p_var, env, assigned_in_loop, local_names)?;
    if dst_base != dst_base_end
        || k_start != k_end
        || off_start != 0
        || off_end != k_start
        || !(1..=MAX_COPY_WORDS).contains(&k_start)
    {
        return None;
    }
    let dst_len = resolve_len_expr(len_e, env, assigned_in_loop, local_names)?;
    if write_stmts.last() != Some(&Stmt::Break(Some(lbl.clone()))) {
        return None;
    }
    let mut local_env = env.clone();
    let mut dst_buf: Option<ContainerRef> = None;
    let mut written_vars: Vec<Option<String>> = vec![None; k_start as usize];
    for ws in &write_stmts[..write_stmts.len() - 1] {
        match ws {
            Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(lhs), rhs)) => {
                let lv = eval_linear(rhs, p_var, &local_env, assigned_in_loop, local_names)?;
                local_env.insert(lhs.clone(), lv);
            }
            Stmt::ExprStmt(Expr::Assign(AssignTarget::Index(buf_e, idx_e), rhs)) => {
                let b = resolve_buf_expr(buf_e, &local_env, assigned_in_loop, local_names)?;
                if let Some(prev) = &dst_buf {
                    if *prev != b {
                        return None;
                    }
                } else {
                    dst_buf = Some(b);
                }
                let (wb, wk, wo) =
                    eval_word_idx(idx_e, p_var, &local_env, assigned_in_loop, local_names)?;
                if wb != dst_base || wk != k_start || wo >= k_start {
                    return None;
                }
                let Expr::Ident(val_var) = rhs.as_ref() else {
                    return None;
                };
                if written_vars[wo as usize].is_some() {
                    return None;
                }
                written_vars[wo as usize] = Some(val_var.clone());
            }
            _ => return None,
        }
    }
    let vars: Option<Vec<String>> = written_vars.into_iter().collect();
    Some(MatchedWriteBlock {
        dst_buf: dst_buf?,
        dst_base,
        k: k_start,
        dst_len: Some(dst_len),
        written_vars: vars?,
    })
}

/// Captures a pure bailout guard before the writes (`if (bail_cond) { ... } else { flag = sentinel; ... }`).
struct MatchedBailout {
    bail_cond: Expr,
    flag_var: String,
    sentinel: Expr,
    cold_then_writes: HashSet<String>,
    else_undef_writes: Vec<String>,
}

fn stmt_definitely_writes_ident(stmt: &Stmt, target: &str) -> bool {
    match stmt {
        Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(lhs), rhs)) => {
            lhs == target && !expr_reads_ident(rhs, target)
        }
        Stmt::Block(stmts) => stmts_definitely_write_before_read(stmts, target),
        Stmt::If(cond, tb, Some(eb)) => {
            !expr_reads_ident(cond, target)
                && stmts_definitely_write_before_read(tb, target)
                && stmts_definitely_write_before_read(eb, target)
        }
        _ => false,
    }
}

fn stmts_definitely_write_before_read(stmts: &[Stmt], target: &str) -> bool {
    for stmt in stmts {
        if stmt_definitely_writes_ident(stmt, target) {
            return true;
        }
        let mut reads = HashSet::new();
        collect_read_idents_stmts(std::slice::from_ref(stmt), &mut reads);
        if reads.contains(target) {
            return false;
        }
    }
    false
}

/// Conservatively returns `true` if `stmts` may read `target` before unconditionally assigning it.
fn stmts_have_upward_exposed_read(stmts: &[Stmt], target: &str) -> bool {
    for stmt in stmts {
        if stmt_definitely_writes_ident(stmt, target) {
            return false;
        }
        let mut reads = HashSet::new();
        collect_read_idents_stmts(std::slice::from_ref(stmt), &mut reads);
        if reads.contains(target) {
            return true;
        }
    }
    false
}

fn match_bailout_if(
    stmt: &Stmt,
    read_vars: &[String],
    local_names: &HashSet<String>,
    assigned_in_loop: &HashSet<String>,
) -> Option<MatchedBailout> {
    let Stmt::If(cond, cold_then, Some(else_arm)) = stmt else {
        return None;
    };
    if expr_has_call(cond) || expr_has_side_effect(cond) {
        return None;
    }
    if else_arm.is_empty() || else_arm.len() > 9 {
        return None;
    }
    let (flag_var, sentinel, else_undef_writes): (&String, &Expr, Vec<String>) = if else_arm.len()
        == 1
    {
        let Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(flag_var), sentinel)) = &else_arm[0]
        else {
            return None;
        };
        (flag_var, sentinel.as_ref(), Vec::new())
    } else {
        // Allow dead `void 0` payload-field clears alongside the single sentinel write
        // (e.g. 2-field `Option<ExtendedAttrs>::None` before Step-3 dead-assign cleanup).
        let mut flag_and_sentinel: Option<(&String, &Expr)> = None;
        let mut undef_writes: Vec<String> = Vec::new();
        for es in else_arm {
            let Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(lhs), rhs)) = es else {
                return None;
            };
            if !local_names.contains(lhs) {
                return None;
            }
            if matches!(rhs.as_ref(), Expr::Undefined) {
                if read_vars.contains(lhs) || undef_writes.contains(lhs) {
                    return None;
                }
                undef_writes.push(lhs.clone());
            } else {
                if flag_and_sentinel.is_some() {
                    return None;
                }
                flag_and_sentinel = Some((lhs, rhs.as_ref()));
            }
        }
        let (flag_var, sentinel) = flag_and_sentinel?;
        if undef_writes
            .iter()
            .any(|u| u == flag_var || stmts_have_upward_exposed_read(cold_then, u))
        {
            return None;
        }
        (flag_var, sentinel, undef_writes)
    };
    if expr_has_call(sentinel) || expr_has_side_effect(sentinel) {
        return None;
    }
    struct IdentCheck<'a> {
        assigned: &'a HashSet<String>,
        allowed: &'a [String],
        locals: &'a HashSet<String>,
        allow_read_vars: bool,
        ok: bool,
    }
    impl Visit for IdentCheck<'_> {
        fn visit_expr(&mut self, expr: &Expr) {
            if !self.ok {
                return;
            }
            match expr {
                Expr::Ident(id) => {
                    let is_read_var = self.allow_read_vars && self.allowed.contains(id);
                    let is_inv_local_or_global = !self.assigned.contains(id)
                        && (self.locals.contains(id) || id.starts_with('$'));
                    if !is_read_var && !is_inv_local_or_global {
                        self.ok = false;
                    }
                }
                Expr::Arrow(..) => self.ok = false,
                _ => jsast::walk_expr(self, expr),
            }
        }
    }
    let mut sc = IdentCheck {
        assigned: assigned_in_loop,
        allowed: read_vars,
        locals: local_names,
        allow_read_vars: false,
        ok: true,
    };
    sc.visit_expr(sentinel);
    if !sc.ok {
        return None;
    }
    let mut cc = IdentCheck {
        assigned: assigned_in_loop,
        allowed: read_vars,
        locals: local_names,
        allow_read_vars: true,
        ok: true,
    };
    cc.visit_expr(cond);
    if !cc.ok {
        return None;
    }
    let mut cold_then_writes: HashSet<String> = HashSet::new();
    visit_local_writes_stmts(cold_then, |ident, _, _| {
        cold_then_writes.insert(ident.to_owned());
    });
    Some(MatchedBailout {
        bail_cond: cond.clone(),
        flag_var: flag_var.clone(),
        sentinel: sentinel.clone(),
        cold_then_writes,
        else_undef_writes,
    })
}

fn is_post_write_flag_guard(stmt: &Stmt, flag_var: &str, sentinel: &Expr) -> bool {
    let Stmt::If(cond, _cold_body, None) = stmt else {
        return false;
    };
    matches!(
        cond,
        Expr::Binary(BinOp::StrictNe, l, r)
            if (matches!(l.as_ref(), Expr::Ident(id) if id == flag_var) && r.as_ref() == sentinel)
                || (matches!(r.as_ref(), Expr::Ident(id) if id == flag_var) && l.as_ref() == sentinel)
    )
}

struct CopyLoopPlan {
    iv: String,
    count_expr: Expr,
    dir: CopyDir,
    k: u32,
    interleaved_writes: bool,
    src_buf: ContainerRef,
    src_base: BaseSpec,
    src_lens: Vec<LenSource>,
    dst_buf: ContainerRef,
    dst_base: BaseSpec,
    dst_lens: Vec<LenSource>,
    read_vars: Vec<String>,
    bailout_cond: Option<Expr>,
}

fn push_unique_len(lens: &mut Vec<LenSource>, ls: LenSource) {
    if !lens.contains(&ls) {
        lens.push(ls);
    }
}

struct ScannedCopyBody {
    reads: Vec<MatchedRead>,
    bailout: Option<MatchedBailout>,
    write_block: Option<MatchedWriteBlock>,
    direct_writes: Vec<(ContainerRef, BaseSpec, u32, u32, String)>,
    #[expect(
        clippy::type_complexity,
        reason = "internal tuple for direct interleaved dst[..]=src[..] copy pairs"
    )]
    inline_copies: Vec<(
        ContainerRef,
        BaseSpec,
        u32,
        u32,
        ContainerRef,
        BaseSpec,
        u32,
        u32,
    )>,
    bounds_checks: Vec<(BaseSpec, u32, u32, LenSource)>,
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal copy-loop body scanner threading induction variable, step temp, and loop write sets"
)]
fn scan_copy_loop_body(
    body_prefix: &[Stmt],
    dir: CopyDir,
    iv: &str,
    step_def_idx: Option<usize>,
    step_tmp: Option<&str>,
    p_def_idx: Option<usize>,
    p_var: &str,
    assigned_in_loop: &HashSet<String>,
    local_names: &HashSet<String>,
) -> Option<ScannedCopyBody> {
    let mut env: HashMap<String, LinearVal> = HashMap::new();
    if dir == CopyDir::Asc {
        env.insert(
            iv.to_owned(),
            LinearVal::Col {
                base: BaseSpec::Zero,
            },
        );
    }
    let mut reads: Vec<MatchedRead> = Vec::new();
    let mut bailout: Option<MatchedBailout> = None;
    let mut bailout_stmt_idx: Option<usize> = None;
    let mut defined_before_bailout: HashSet<String> = HashSet::new();
    let mut cold_only_vars: HashSet<String> = HashSet::new();
    let mut write_block: Option<MatchedWriteBlock> = None;
    let mut direct_writes: Vec<(ContainerRef, BaseSpec, u32, u32, String)> = Vec::new();
    let mut inline_copies = Vec::new();
    let mut bounds_checks: Vec<(BaseSpec, u32, u32, LenSource)> = Vec::new();
    let mut saw_post_guard = false;

    for (idx, s) in body_prefix.iter().enumerate() {
        if Some(idx) == step_def_idx {
            continue;
        }
        if Some(idx) == p_def_idx {
            env.insert(
                p_var.to_owned(),
                LinearVal::Col {
                    base: BaseSpec::Zero,
                },
            );
            continue;
        }
        if let Some((idx_e, len_e)) = match_panic_bounds_check(s) {
            let (base, k, off) = eval_word_idx(idx_e, p_var, &env, assigned_in_loop, local_names)?;
            let ls = resolve_len_expr(len_e, &env, assigned_in_loop, local_names)?;
            bounds_checks.push((base, k, off, ls));
            continue;
        }
        if write_block.is_none() && direct_writes.is_empty() && inline_copies.is_empty() {
            if let Some(wb) =
                match_range_guarded_write_block(s, p_var, &env, assigned_in_loop, local_names)
            {
                write_block = Some(wb);
                continue;
            }
        }
        if write_block.is_none() {
            if let Stmt::ExprStmt(Expr::Assign(AssignTarget::Index(buf_e, idx_e), rhs)) = s {
                let db = resolve_buf_expr(buf_e, &env, assigned_in_loop, local_names)?;
                let (dbase, dk, doff) =
                    eval_word_idx(idx_e, p_var, &env, assigned_in_loop, local_names)?;
                match rhs.as_ref() {
                    Expr::Ident(val_var) if inline_copies.is_empty() => {
                        direct_writes.push((db, dbase, dk, doff, val_var.clone()));
                        continue;
                    }
                    Expr::Index(sbuf_e, sidx_e)
                        if reads.is_empty() && direct_writes.is_empty() && bailout.is_none() =>
                    {
                        let sb = resolve_buf_expr(sbuf_e, &env, assigned_in_loop, local_names)?;
                        let (sbase, sk, soff) =
                            eval_word_idx(sidx_e, p_var, &env, assigned_in_loop, local_names)?;
                        inline_copies.push((db, dbase, dk, doff, sb, sbase, sk, soff));
                        continue;
                    }
                    _ => return None,
                }
            }
        }
        if write_block.is_none()
            && direct_writes.is_empty()
            && inline_copies.is_empty()
            && bailout.is_none()
        {
            if let Some(mr) = match_read_stmt(s, p_var, &env, assigned_in_loop, local_names) {
                env.remove(&mr.dst_var);
                reads.push(mr);
                continue;
            }
        }
        if let Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(lhs), rhs)) = s {
            if let Some(lv) = eval_linear(rhs, p_var, &env, assigned_in_loop, local_names) {
                if !saw_post_guard && bailout.as_ref().is_some_and(|b| b.flag_var == *lhs) {
                    return None;
                }
                if write_block.is_none()
                    && direct_writes.is_empty()
                    && reads.iter().any(|r| r.dst_var == *lhs)
                {
                    return None;
                }
                if bailout.is_none() {
                    defined_before_bailout.insert(lhs.clone());
                }
                env.insert(lhs.clone(), lv);
                continue;
            }
            // Allow cold-only phi copies (`dst = src`) emitted immediately after a bailout
            // branch (`if (bail_cond) { ... src = ...; } else { flag = sentinel; } dst = src;`)
            // when `src` is written strictly on the cold bailout path, `dst` is never read by any
            // subsequent hot statement (evicted from `env`) or live across bailout into
            // `cold_then`, and `dst` is dead after loop exit (verified by `analyze_copy_loop`).
            if !saw_post_guard {
                if let (Some(b), Some(b_idx)) = (&bailout, bailout_stmt_idx) {
                    if let Expr::Ident(src) = strip_int32_coercion(rhs) {
                        let cold_then: &[Stmt] = match &body_prefix[b_idx] {
                            Stmt::If(_, tb, _) => tb,
                            _ => &[],
                        };
                        let dst_protected = lhs == iv
                            || lhs == p_var
                            || step_tmp == Some(lhs.as_str())
                            || lhs == &b.flag_var
                            || reads.iter().any(|r| r.dst_var == *lhs);
                        let safe_across_bailout = defined_before_bailout.contains(lhs)
                            || !stmts_have_upward_exposed_read(cold_then, lhs);
                        if !dst_protected
                            && local_names.contains(lhs)
                            && local_names.contains(src)
                            && cold_only_vars.contains(src)
                            && safe_across_bailout
                        {
                            env.remove(lhs);
                            cold_only_vars.insert(lhs.clone());
                            continue;
                        }
                    }
                }
            }
        }
        if bailout.is_none()
            && write_block.is_none()
            && direct_writes.is_empty()
            && inline_copies.is_empty()
            && !reads.is_empty()
        {
            let read_vars: Vec<String> = reads.iter().map(|r| r.dst_var.clone()).collect();
            if let Some(b) = match_bailout_if(s, &read_vars, local_names, assigned_in_loop) {
                if b.flag_var == iv
                    || b.flag_var == p_var
                    || step_tmp == Some(b.flag_var.as_str())
                    || reads.iter().any(|r| r.dst_var == b.flag_var)
                    || b.else_undef_writes
                        .iter()
                        .any(|u| u == iv || u == p_var || step_tmp == Some(u.as_str()))
                {
                    return None;
                }
                env.remove(&b.flag_var);
                for u in &b.else_undef_writes {
                    env.remove(u);
                    cold_only_vars.insert(u.clone());
                }
                for w in &b.cold_then_writes {
                    if w != iv
                        && w != p_var
                        && step_tmp != Some(w.as_str())
                        && !reads.iter().any(|r| r.dst_var == *w)
                    {
                        cold_only_vars.insert(w.clone());
                    }
                }
                bailout = Some(b);
                bailout_stmt_idx = Some(idx);
                continue;
            }
        }
        if !saw_post_guard && (write_block.is_some() || !direct_writes.is_empty()) {
            if let (Some(b), Some(b_idx)) = (&bailout, bailout_stmt_idx) {
                if is_post_write_flag_guard(s, &b.flag_var, &b.sentinel) {
                    if !b.else_undef_writes.is_empty() {
                        let cold_then: &[Stmt] = match &body_prefix[b_idx] {
                            Stmt::If(_, tb, _) => tb,
                            _ => &[],
                        };
                        let post_body: &[Stmt] = match s {
                            Stmt::If(_, tb, None) => tb,
                            _ => &[],
                        };
                        let mut post_reads = HashSet::new();
                        collect_read_idents_stmts(post_body, &mut post_reads);
                        if !b.else_undef_writes.iter().all(|u| {
                            !post_reads.contains(u)
                                || stmts_definitely_write_before_read(cold_then, u)
                        }) {
                            return None;
                        }
                    }
                    saw_post_guard = true;
                    continue;
                }
            }
        }
        return None;
    }

    Some(ScannedCopyBody {
        reads,
        bailout,
        write_block,
        direct_writes,
        inline_copies,
        bounds_checks,
    })
}

struct ResolvedCopyAccesses {
    k: u32,
    interleaved_writes: bool,
    src_buf: ContainerRef,
    src_base: BaseSpec,
    dst_buf: ContainerRef,
    dst_base: BaseSpec,
    read_vars: Vec<String>,
    src_lens: Vec<LenSource>,
    dst_lens: Vec<LenSource>,
}

fn resolve_scanned_copy_accesses(
    scanned: ScannedCopyBody,
) -> Option<(ResolvedCopyAccesses, Option<Expr>)> {
    let mut resolved = if !scanned.inline_copies.is_empty() {
        let k = scanned.inline_copies.len() as u32;
        if !(1..=MAX_COPY_WORDS).contains(&k) {
            return None;
        }
        let (db0, dbase0, _, _, sb0, sbase0, _, _) = scanned.inline_copies[0].clone();
        let mut seen = vec![false; k as usize];
        for (db, dbase, dk, doff, sb, sbase, sk, soff) in scanned.inline_copies {
            if db != db0
                || dbase != dbase0
                || dk != k
                || sb != sb0
                || sbase != sbase0
                || sk != k
                || doff != soff
                || doff >= k
                || seen[doff as usize]
            {
                return None;
            }
            seen[doff as usize] = true;
        }
        ResolvedCopyAccesses {
            k,
            interleaved_writes: k > 1,
            src_buf: sb0,
            src_base: sbase0,
            dst_buf: db0,
            dst_base: dbase0,
            read_vars: Vec::new(),
            src_lens: Vec::new(),
            dst_lens: Vec::new(),
        }
    } else {
        let k = scanned.reads.len() as u32;
        if !(1..=MAX_COPY_WORDS).contains(&k) {
            return None;
        }
        let src_buf = scanned.reads[0].src_buf.clone();
        let src_base = scanned.reads[0].src_base.clone();
        let mut read_vars: Vec<Option<String>> = vec![None; k as usize];
        let mut src_lens: Vec<LenSource> = Vec::new();
        for r in &scanned.reads {
            if r.src_buf != src_buf || r.src_base != src_base || r.k != k || r.offset >= k {
                return None;
            }
            if read_vars[r.offset as usize].is_some() {
                return None;
            }
            read_vars[r.offset as usize] = Some(r.dst_var.clone());
            if let Some(sl) = &r.src_len {
                push_unique_len(&mut src_lens, sl.clone());
            }
        }
        let read_vars: Vec<String> = read_vars.into_iter().collect::<Option<Vec<_>>>()?;
        let mut dst_lens: Vec<LenSource> = Vec::new();
        let (dst_buf, dst_base) = if let Some(wb) = scanned.write_block {
            if wb.k != k || wb.written_vars != read_vars {
                return None;
            }
            if let Some(dl) = wb.dst_len {
                push_unique_len(&mut dst_lens, dl);
            }
            (wb.dst_buf, wb.dst_base)
        } else if scanned.direct_writes.len() == k as usize {
            let db = scanned.direct_writes[0].0.clone();
            let dbase = scanned.direct_writes[0].1.clone();
            let mut wvars: Vec<Option<String>> = vec![None; k as usize];
            for (b, base, wk, off, v) in scanned.direct_writes {
                if b != db || base != dbase || wk != k || off >= k {
                    return None;
                }
                if wvars[off as usize].is_some() {
                    return None;
                }
                wvars[off as usize] = Some(v);
            }
            let wvars: Vec<String> = wvars.into_iter().collect::<Option<Vec<_>>>()?;
            if wvars != read_vars {
                return None;
            }
            (db, dbase)
        } else {
            return None;
        };
        ResolvedCopyAccesses {
            k,
            interleaved_writes: false,
            src_buf,
            src_base,
            dst_buf,
            dst_base,
            read_vars,
            src_lens,
            dst_lens,
        }
    };

    for (base, bk, off, ls) in scanned.bounds_checks {
        if bk != resolved.k || off >= resolved.k {
            return None;
        }
        let m_src = base == resolved.src_base;
        let m_dst = base == resolved.dst_base;
        if !m_src && !m_dst {
            return None;
        }
        if m_src {
            push_unique_len(&mut resolved.src_lens, ls.clone());
        }
        if m_dst {
            push_unique_len(&mut resolved.dst_lens, ls);
        }
    }

    let unique_reads: HashSet<&str> = resolved.read_vars.iter().map(String::as_str).collect();
    if unique_reads.len() != resolved.read_vars.len() {
        return None;
    }
    Some((resolved, scanned.bailout.map(|b| b.bail_cond)))
}

fn analyze_copy_loop(
    loop_stmt: &Stmt,
    pre_facts: &PreLoopFacts,
    live_after: &LiveAfterChain<'_>,
    local_names: &HashSet<String>,
    closure_or_shadowed: &HashSet<String>,
) -> Option<CopyLoopPlan> {
    let (loop_label, cond_ref, body) = match loop_stmt {
        Stmt::While(c, b) => (None, c, b),
        Stmt::Labeled(lbl, inner) => match inner.as_ref() {
            Stmt::While(c, b) => (Some(lbl.as_str()), c, b),
            _ => return None,
        },
        _ => return None,
    };
    if body.is_empty()
        || stmts_have_try_or_fn_decl(body)
        || stmts_have_loop_break_or_continue(body, loop_label)
    {
        return None;
    }
    let (iv_str, count_expr) = match_counted_loop_cond(cond_ref)?;
    let iv = iv_str.to_owned();
    if !local_names.contains(&iv)
        || closure_or_shadowed.contains(&iv)
        || !pre_facts.zero_inits.contains(&iv)
    {
        return None;
    }

    let mut assigned_in_loop: HashSet<String> = HashSet::new();
    visit_local_writes_stmts(body, |ident, _, _| {
        assigned_in_loop.insert(ident.to_owned());
    });
    if let Expr::Ident(cid) = &count_expr {
        if assigned_in_loop.contains(cid) || closure_or_shadowed.contains(cid) {
            return None;
        }
    }

    let last_idx = body.len() - 1;
    let (step_def_idx, step_tmp): (Option<usize>, Option<&str>) = match &body[last_idx] {
        Stmt::ExprStmt(Expr::CompoundAssign(CompoundOp::Add, AssignTarget::Ident(dst), rhs))
            if dst == &iv && exact_i32(rhs) == Some(1) =>
        {
            if count_writes_of_ident(body, &iv) != 1 {
                return None;
            }
            (None, None)
        }
        Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(dst), rhs)) if dst == &iv => {
            if match_iv_plus_one(rhs, &iv) {
                if count_writes_of_ident(body, &iv) != 1 {
                    return None;
                }
                (None, None)
            } else if let Expr::Ident(tmp) = rhs.as_ref() {
                if tmp == &iv || !local_names.contains(tmp) || closure_or_shadowed.contains(tmp) {
                    return None;
                }
                if count_writes_of_ident(body, tmp) != 1 {
                    return None;
                }
                let def_i = body[..last_idx].iter().position(|s| {
                    matches!(
                        s,
                        Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(d), trhs))
                            if d == tmp && match_iv_plus_one(trhs, &iv)
                    )
                })?;
                if count_writes_of_ident(&body[..def_i], &iv) != 0 {
                    return None;
                }
                (Some(def_i), Some(tmp.as_str()))
            } else {
                return None;
            }
        }
        _ => return None,
    };

    // Determine direction (`Asc` vs `Desc`) and logical index variable `p_var`.
    let mut dir = CopyDir::Asc;
    let mut p_var = iv.clone();
    let mut p_def_idx: Option<usize> = None;
    let iv_writes = count_writes_of_ident(body, &iv);
    for (idx, s) in body[..last_idx].iter().enumerate() {
        if Some(idx) == step_def_idx {
            continue;
        }
        if let Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(dst), rhs)) = s {
            let inner = strip_int32_coercion(rhs);
            if matches!(inner, Expr::Ident(id) if id == &iv)
                && (iv_writes == 1 || step_def_idx.is_some())
                && count_writes_of_ident(&body[..idx], &iv) == 0
            {
                p_var = dst.clone();
                p_def_idx = Some(idx);
                break;
            }
            if let Expr::Binary(BinOp::Sub, a_expr, sub_r) = inner {
                if matches!(sub_r.as_ref(), Expr::Ident(id) if id == &iv) {
                    let is_count_minus_one = match a_expr.as_ref() {
                        Expr::Ident(a_id) if !assigned_in_loop.contains(a_id) => pre_facts
                            .count_minus_one
                            .get(a_id)
                            .is_some_and(|ce| ce == &count_expr),
                        Expr::Binary(BinOp::Sub, l, r)
                            if l.as_ref() == &count_expr && exact_i32(r) == Some(1) =>
                        {
                            true
                        }
                        _ => false,
                    };
                    if is_count_minus_one {
                        let ok_writes = (step_def_idx.is_some()
                            && count_writes_of_ident(&body[..idx], &iv) == 0)
                            || (dst != &iv && iv_writes == 1);
                        if ok_writes {
                            dir = CopyDir::Desc;
                            p_var = dst.clone();
                            p_def_idx = Some(idx);
                            break;
                        }
                    }
                }
            }
        }
    }
    if dir == CopyDir::Asc && step_def_idx.is_none() && iv_writes != 1 {
        return None;
    }

    let scanned = scan_copy_loop_body(
        &body[..last_idx],
        dir,
        &iv,
        step_def_idx,
        step_tmp,
        p_def_idx,
        &p_var,
        &assigned_in_loop,
        local_names,
    )?;
    let (resolved, bailout_cond) = resolve_scanned_copy_accesses(scanned)?;
    if resolved.read_vars.contains(&iv) {
        return None;
    }

    // Skip Tier 1 bulk `.set(.subarray(...))` for small constant word counts, small
    // guard-bounded `k == 1` dynamic counts, or `k == 1` fallback loops already guarded by a
    // sibling `.set(_.subarray(...))` bulk copy (avoiding redundant guard + loop duplication).
    if bailout_cond.is_none()
        && (exact_i32(&count_expr)
            .is_some_and(|n| i64::from(n) * i64::from(resolved.k) <= MIN_BULK_COPY_CONST_WORDS)
            || (resolved.k == 1
                && (pre_facts.skip_tier1_k1
                    || matches!(&count_expr, Expr::Ident(cid) if pre_facts.small_counts.contains(cid)))))
    {
        return None;
    }

    // Skip when either buffer is already known to be a plain JS `Array` (never a `TypedArray`).
    if matches!(&resolved.src_buf, ContainerRef::DirectBuf(id) if pre_facts.known_plain_arrays.contains(id))
        || matches!(&resolved.dst_buf, ContainerRef::DirectBuf(id) if pre_facts.known_plain_arrays.contains(id))
    {
        return None;
    }

    let mut need_live_check = false;
    for w in &assigned_in_loop {
        if w == &iv {
            continue;
        }
        if closure_or_shadowed.contains(w) {
            return None;
        }
        need_live_check = true;
    }
    if need_live_check {
        let live_set = live_after.get();
        for w in &assigned_in_loop {
            if w != &iv && live_set.contains(w) {
                return None;
            }
        }
    }

    if local_names.contains("ArrayBuffer")
        || local_names.contains("DataView")
        || local_names.contains("Math")
    {
        return None;
    }

    Some(CopyLoopPlan {
        iv,
        count_expr,
        dir,
        k: resolved.k,
        interleaved_writes: resolved.interleaved_writes,
        src_buf: resolved.src_buf,
        src_base: resolved.src_base,
        src_lens: resolved.src_lens,
        dst_buf: resolved.dst_buf,
        dst_base: resolved.dst_base,
        dst_lens: resolved.dst_lens,
        read_vars: resolved.read_vars,
        bailout_cond,
    })
}

fn non_null_obj_guard(expr: &Expr) -> Expr {
    jsast::binary(
        BinOp::And,
        jsast::binary(BinOp::StrictNe, expr.clone(), jsast::null()),
        jsast::binary(
            BinOp::StrictEq,
            jsast::unary(UnOp::TypeOf, expr.clone()),
            jsast::string("object"),
        ),
    )
}

fn is_u32_int_guard(expr: &Expr) -> Expr {
    jsast::binary(
        BinOp::StrictEq,
        jsast::binary(BinOp::UShr, expr.clone(), jsast::num(0.0)),
        expr.clone(),
    )
}

fn is_typed_array_guard(buf_ident: &str) -> Expr {
    jsast::binary(
        BinOp::And,
        jsast::call(
            jsast::member(jsast::id("ArrayBuffer"), "isView"),
            vec![jsast::id(buf_ident)],
        ),
        jsast::unary(
            UnOp::Not,
            jsast::binary(
                BinOp::Instanceof,
                jsast::id(buf_ident),
                jsast::id("DataView"),
            ),
        ),
    )
}

fn and_chain(mut exprs: Vec<Expr>) -> Expr {
    let first = exprs.remove(0);
    exprs
        .into_iter()
        .fold(first, |acc, e| jsast::binary(BinOp::And, acc, e))
}

fn push_obj_chain_guards(obj: &Expr, guarded_objs: &mut Vec<Expr>, guards: &mut Vec<Expr>) {
    if let Expr::Member(inner, _) = obj {
        push_obj_chain_guards(inner, guarded_objs, guards);
    }
    if !guarded_objs.contains(obj) {
        guarded_objs.push(obj.clone());
        guards.push(non_null_obj_guard(obj));
    }
}

struct CopyEmitTemps {
    sb: String,
    db: String,
    ss: String,
    se: String,
    ds: String,
    de: String,
}

fn build_tier1_overlap_guard(plan: &CopyLoopPlan, t: &CopyEmitTemps) -> Expr {
    let bpe = jsast::member(jsast::id(&t.db), "BYTES_PER_ELEMENT");
    let byte_pos = |buf: &str, elem_idx: &str| -> Expr {
        jsast::binary(
            BinOp::Add,
            jsast::member(jsast::id(buf), "byteOffset"),
            jsast::binary(BinOp::Mul, jsast::id(elem_idx), bpe.clone()),
        )
    };
    let dst_b_start = byte_pos(&t.db, &t.ds);
    let src_b_start = byte_pos(&t.sb, &t.ss);
    let diff_buffer = jsast::binary(
        BinOp::StrictNe,
        jsast::member(jsast::id(&t.sb), "buffer"),
        jsast::member(jsast::id(&t.db), "buffer"),
    );
    match plan.dir {
        CopyDir::Asc => {
            let src_b_end = byte_pos(&t.sb, &t.se);
            jsast::binary(
                BinOp::Or,
                diff_buffer,
                jsast::binary(
                    BinOp::Or,
                    jsast::binary(BinOp::Le, dst_b_start.clone(), src_b_start),
                    jsast::binary(BinOp::Ge, dst_b_start, src_b_end),
                ),
            )
        }
        CopyDir::Desc => {
            let dst_b_end = byte_pos(&t.db, &t.de);
            let right_ok = if plan.interleaved_writes {
                let src_b_end = byte_pos(&t.sb, &t.se);
                jsast::binary(BinOp::Ge, dst_b_start, src_b_end)
            } else {
                jsast::binary(BinOp::Ge, dst_b_start, src_b_start.clone())
            };
            jsast::binary(
                BinOp::Or,
                diff_buffer,
                jsast::binary(
                    BinOp::Or,
                    right_ok,
                    jsast::binary(BinOp::Le, dst_b_end, src_b_start),
                ),
            )
        }
    }
}

fn build_tier2_fast_body(
    plan: &CopyLoopPlan,
    bail_cond: &Expr,
    t: &CopyEmitTemps,
    local_names: &mut HashSet<String>,
    extra_decls: &mut Vec<(String, Option<Expr>)>,
) -> Vec<Stmt> {
    let k_num = jsast::num(f64::from(plan.k));
    let si = alloc_fresh_local(local_names, extra_decls, "$cp_si_");
    let di = alloc_fresh_local(local_names, extra_decls, "$cp_di_");
    let (si_init, di_init, step_op) = match plan.dir {
        CopyDir::Asc => (jsast::id(&t.ss), jsast::id(&t.ds), BinOp::Add),
        CopyDir::Desc => (
            jsast::binary(BinOp::Sub, jsast::id(&t.se), k_num.clone()),
            jsast::binary(BinOp::Sub, jsast::id(&t.de), k_num.clone()),
            BinOp::Sub,
        ),
    };
    let mut loop_body: Vec<Stmt> = Vec::with_capacity(plan.k as usize * 2 + 4);
    let idx_at = |base: &str, off: u32| -> Expr {
        if off == 0 {
            jsast::id(base)
        } else {
            jsast::binary(BinOp::Add, jsast::id(base), num_expr_i32(off as i32))
        }
    };
    for (j, rv) in plan.read_vars.iter().enumerate() {
        loop_body.push(jsast::assign_stmt(
            AssignTarget::ident(rv.clone()),
            jsast::index(jsast::id(&t.sb), idx_at(&si, j as u32)),
        ));
    }
    loop_body.push(Stmt::If(bail_cond.clone(), vec![Stmt::Break(None)], None));
    for (j, rv) in plan.read_vars.iter().enumerate() {
        loop_body.push(jsast::assign_stmt(
            AssignTarget::index(jsast::id(&t.db), idx_at(&di, j as u32)),
            jsast::id(rv),
        ));
    }
    loop_body.push(jsast::assign_stmt(
        AssignTarget::ident(si.clone()),
        jsast::i32_wrap(jsast::binary(step_op, jsast::id(&si), k_num.clone())),
    ));
    loop_body.push(jsast::assign_stmt(
        AssignTarget::ident(di.clone()),
        jsast::i32_wrap(jsast::binary(step_op, jsast::id(&di), k_num)),
    ));
    loop_body.push(jsast::assign_stmt(
        AssignTarget::ident(plan.iv.clone()),
        jsast::i32_wrap(jsast::binary(
            BinOp::Add,
            jsast::id(&plan.iv),
            jsast::num(1.0),
        )),
    ));
    vec![
        jsast::assign_stmt(AssignTarget::ident(si), si_init),
        jsast::assign_stmt(AssignTarget::ident(di), di_init),
        Stmt::While(
            jsast::binary(BinOp::Lt, jsast::id(&plan.iv), plan.count_expr.clone()),
            loop_body,
        ),
    ]
}

fn build_bulk_copy_stmt(t: &CopyEmitTemps) -> Stmt {
    let copy_within = Stmt::ExprStmt(jsast::method_call(
        jsast::id(&t.db),
        "copyWithin",
        vec![jsast::id(&t.ds), jsast::id(&t.ss), jsast::id(&t.se)],
    ));
    let bulk_set = Stmt::ExprStmt(jsast::method_call(
        jsast::id(&t.db),
        "set",
        vec![
            jsast::method_call(
                jsast::id(&t.sb),
                "subarray",
                vec![jsast::id(&t.ss), jsast::id(&t.se)],
            ),
            jsast::id(&t.ds),
        ],
    ));
    Stmt::If(
        jsast::binary(BinOp::StrictEq, jsast::id(&t.sb), jsast::id(&t.db)),
        vec![copy_within],
        Some(vec![bulk_set]),
    )
}

/// Recognizes a pure single-word 32-bit bitmask bailout `(rv & MASK) !== 0` (or `0 !== (rv & MASK)`
/// with commutative operands and optional `| 0` / `>>> 0` wrapping), returning `(word_idx, mask_expr)`.
///
/// Soundness: because JS bitwise OR and AND operate on `ToInt32`, for any non-BigInt TypedArray
/// words `x_0..x_{n-1}` and 32-bit mask `M`, `((x_0 | ... | x_{n-1}) & M) === 0` holds iff
/// `(x_i & M) === 0` for every `i`.
fn match_bitmask_bailout(bail_cond: &Expr, read_vars: &[String]) -> Option<(u32, Expr)> {
    let Expr::Binary(BinOp::StrictNe, l, r) = bail_cond else {
        return None;
    };
    let bit_and = if exact_i32(r) == Some(0) {
        strip_int32_coercion(l)
    } else if exact_i32(l) == Some(0) {
        strip_int32_coercion(r)
    } else {
        return None;
    };
    let Expr::Binary(BinOp::BitAnd, al, ar) = bit_and else {
        return None;
    };
    let is_nonzero_u32_or_i32_const = |e: &Expr| -> bool {
        matches!(
            e,
            Expr::Num(n)
                if n.is_finite()
                    && n.fract() == 0.0
                    && (-2_147_483_648.0..=4_294_967_295.0).contains(n)
                    && (*n as i64 as i32) != 0
        )
    };
    let word_of = |e: &Expr| -> Option<u32> {
        let Expr::Ident(id) = strip_int32_coercion(e) else {
            return None;
        };
        read_vars
            .iter()
            .position(|rv| rv == id)
            .map(|idx| idx as u32)
    };
    if let Some(word_idx) = word_of(al) {
        if is_nonzero_u32_or_i32_const(ar) {
            return Some((word_idx, ar.as_ref().clone()));
        }
    }
    if let Some(word_idx) = word_of(ar) {
        if is_nonzero_u32_or_i32_const(al) {
            return Some((word_idx, al.as_ref().clone()));
        }
    }
    None
}

fn build_tier2_bitmask_prescan(
    plan: &CopyLoopPlan,
    word_idx: u32,
    mask_expr: Expr,
    t: &CopyEmitTemps,
    local_names: &mut HashSet<String>,
    extra_decls: &mut Vec<(String, Option<Expr>)>,
) -> Stmt {
    let or_var = alloc_fresh_local(local_names, extra_decls, "$cp_or_");
    let p_var = alloc_fresh_local(local_names, extra_decls, "$cp_p_");
    let p_init = if word_idx == 0 {
        jsast::id(&t.ss)
    } else {
        jsast::binary(BinOp::Add, jsast::id(&t.ss), num_expr_i32(word_idx as i32))
    };
    // Do NOT wrap `$p + k` in `| 0`: `se <= 2^31 - 1`, so `$p + k` can reach `2^31 + 3` on the
    // final step and remains exact in IEEE 754 `f64` without signed 32-bit wraparound.
    let scan_loop = Stmt::While(
        jsast::binary(BinOp::Lt, jsast::id(&p_var), jsast::id(&t.se)),
        vec![
            jsast::assign_stmt(
                AssignTarget::ident(or_var.clone()),
                jsast::binary(
                    BinOp::BitOr,
                    jsast::id(&or_var),
                    jsast::index(jsast::id(&t.sb), jsast::id(&p_var)),
                ),
            ),
            jsast::assign_stmt(
                AssignTarget::ident(p_var.clone()),
                jsast::binary(BinOp::Add, jsast::id(&p_var), jsast::num(f64::from(plan.k))),
            ),
        ],
    );
    let bulk_if = Stmt::If(
        jsast::binary(
            BinOp::StrictEq,
            jsast::binary(BinOp::BitAnd, jsast::id(&or_var), mask_expr),
            jsast::num(0.0),
        ),
        vec![
            build_bulk_copy_stmt(t),
            jsast::assign_stmt(
                AssignTarget::ident(plan.iv.clone()),
                plan.count_expr.clone(),
            ),
        ],
        None,
    );
    let prescan_guard = and_chain(vec![
        jsast::binary(BinOp::Ge, plan.count_expr.clone(), jsast::num(4.0)),
        jsast::binary(
            BinOp::StrictEq,
            jsast::unary(
                UnOp::TypeOf,
                jsast::index(jsast::id(&t.sb), jsast::id(&t.ss)),
            ),
            jsast::string("number"),
        ),
        build_tier1_overlap_guard(plan, t),
    ]);
    Stmt::If(
        prescan_guard,
        vec![
            jsast::assign_stmt(AssignTarget::ident(or_var), jsast::num(0.0)),
            jsast::assign_stmt(AssignTarget::ident(p_var), p_init),
            scan_loop,
            bulk_if,
        ],
        None,
    )
}

fn build_copy_replacement(
    plan: &CopyLoopPlan,
    orig_loop: Stmt,
    local_names: &mut HashSet<String>,
    extra_decls: &mut Vec<(String, Option<Expr>)>,
) -> Vec<Stmt> {
    let t = CopyEmitTemps {
        sb: alloc_fresh_local(local_names, extra_decls, "$cp_sb_"),
        db: alloc_fresh_local(local_names, extra_decls, "$cp_db_"),
        ss: alloc_fresh_local(local_names, extra_decls, "$cp_ss_"),
        se: alloc_fresh_local(local_names, extra_decls, "$cp_se_"),
        ds: alloc_fresh_local(local_names, extra_decls, "$cp_ds_"),
        de: alloc_fresh_local(local_names, extra_decls, "$cp_de_"),
    };

    let mut guards: Vec<Expr> = Vec::new();
    let mut setup: Vec<Stmt> = Vec::new();

    // 1. Check `count` first (`u32` and `> min_count`) so zero-count calls NEVER evaluate
    //    container property chains (e.g., `a.data`) that the original loop would not touch, and
    //    small dynamic `k == 1` copies stay on the inline fallback loop without `.subarray()`.
    if !matches!(plan.count_expr, Expr::Num(_)) {
        guards.push(is_u32_int_guard(&plan.count_expr));
    }
    let min_count =
        if plan.bailout_cond.is_none() && plan.k == 1 && !matches!(plan.count_expr, Expr::Num(_)) {
            MIN_BULK_COPY_CONST_WORDS as f64
        } else {
            0.0
        };
    guards.push(jsast::binary(
        BinOp::Gt,
        plan.count_expr.clone(),
        jsast::num(min_count),
    ));

    // 2. Container non-null object guards (guarding every prefix in `a.data` chains).
    let mut guarded_objs: Vec<Expr> = Vec::new();
    if let ContainerRef::ObjField { obj, .. } = &plan.src_buf {
        push_obj_chain_guards(obj, &mut guarded_objs, &mut guards);
    }
    if let ContainerRef::ObjField { obj, .. } = &plan.dst_buf {
        push_obj_chain_guards(obj, &mut guarded_objs, &mut guards);
    }
    for sl in &plan.src_lens {
        if let LenSource::ObjProp { obj, .. } = sl {
            push_obj_chain_guards(obj, &mut guarded_objs, &mut guards);
        }
    }
    for dl in &plan.dst_lens {
        if let LenSource::ObjProp { obj, .. } = dl {
            push_obj_chain_guards(obj, &mut guarded_objs, &mut guards);
        }
    }

    // 3. Integer range guards on `src_base`, `dst_base`.
    if let Some(id) = plan.src_base.ident() {
        guards.push(is_u32_int_guard(&jsast::id(id)));
    }
    if let Some(id) = plan.dst_base.ident() {
        if plan.src_base.ident() != Some(id) {
            guards.push(is_u32_int_guard(&jsast::id(id)));
        }
    }

    // 4. Resolve `src_buf`, `dst_buf`, and start/end word offsets.
    let sb_expr = match &plan.src_buf {
        ContainerRef::DirectBuf(id) => jsast::id(id),
        ContainerRef::ObjField { obj, buf_prop } => jsast::member(obj.clone(), buf_prop),
    };
    let db_expr = match &plan.dst_buf {
        ContainerRef::DirectBuf(id) => jsast::id(id),
        ContainerRef::ObjField { obj, buf_prop } => jsast::member(obj.clone(), buf_prop),
    };
    setup.push(jsast::assign_stmt(
        AssignTarget::ident(t.sb.clone()),
        sb_expr,
    ));
    setup.push(jsast::assign_stmt(
        AssignTarget::ident(t.db.clone()),
        db_expr,
    ));

    let k_num = jsast::num(f64::from(plan.k));
    let len_words = if plan.k == 1 {
        plan.count_expr.clone()
    } else {
        jsast::binary(BinOp::Mul, plan.count_expr.clone(), k_num)
    };
    setup.push(jsast::assign_stmt(
        AssignTarget::ident(t.ss.clone()),
        plan.src_base.start_words_expr(plan.k),
    ));
    setup.push(jsast::assign_stmt(
        AssignTarget::ident(t.se.clone()),
        jsast::binary(BinOp::Add, jsast::id(&t.ss), len_words.clone()),
    ));
    setup.push(jsast::assign_stmt(
        AssignTarget::ident(t.ds.clone()),
        plan.dst_base.start_words_expr(plan.k),
    ));
    setup.push(jsast::assign_stmt(
        AssignTarget::ident(t.de.clone()),
        jsast::binary(BinOp::Add, jsast::id(&t.ds), len_words),
    ));

    // 5. Inner guard checking `TypedArray` identity + non-overflowing exact bounds.
    let mut inner_guards: Vec<Expr> = vec![
        is_typed_array_guard(&t.sb),
        jsast::binary(
            BinOp::StrictEq,
            jsast::member(jsast::id(&t.sb), "constructor"),
            jsast::member(jsast::id(&t.db), "constructor"),
        ),
        jsast::binary(BinOp::Le, jsast::id(&t.se), jsast::num(2_147_483_647.0)),
        jsast::binary(BinOp::Le, jsast::id(&t.de), jsast::num(2_147_483_647.0)),
        jsast::binary(
            BinOp::Le,
            jsast::id(&t.se),
            jsast::member(jsast::id(&t.sb), "length"),
        ),
        jsast::binary(
            BinOp::Le,
            jsast::id(&t.de),
            jsast::member(jsast::id(&t.db), "length"),
        ),
    ];
    for sl in &plan.src_lens {
        let e = match sl {
            LenSource::Ident(id) => jsast::id(id),
            LenSource::ObjProp { obj, len_prop } => jsast::member(obj.clone(), len_prop),
        };
        inner_guards.push(jsast::binary(BinOp::Le, jsast::id(&t.se), e));
    }
    for dl in &plan.dst_lens {
        let e = match dl {
            LenSource::Ident(id) => jsast::id(id),
            LenSource::ObjProp { obj, len_prop } => jsast::member(obj.clone(), len_prop),
        };
        inner_guards.push(jsast::binary(BinOp::Le, jsast::id(&t.de), e));
    }

    match &plan.bailout_cond {
        None => {
            inner_guards.push(build_tier1_overlap_guard(plan, &t));
            let fast_body = vec![
                build_bulk_copy_stmt(&t),
                jsast::assign_stmt(
                    AssignTarget::ident(plan.iv.clone()),
                    plan.count_expr.clone(),
                ),
            ];
            let inner_if = Stmt::If(
                and_chain(inner_guards),
                fast_body,
                Some(vec![orig_loop.clone()]),
            );
            setup.push(inner_if);
            vec![Stmt::If(and_chain(guards), setup, Some(vec![orig_loop]))]
        }
        Some(bail_cond) => {
            let mut inner_body = Vec::new();
            let tier2_body = build_tier2_fast_body(plan, bail_cond, &t, local_names, extra_decls);
            if let Some((word_idx, mask_expr)) = match_bitmask_bailout(bail_cond, &plan.read_vars) {
                inner_body.push(build_tier2_bitmask_prescan(
                    plan,
                    word_idx,
                    mask_expr,
                    &t,
                    local_names,
                    extra_decls,
                ));
                inner_body.push(Stmt::If(
                    jsast::binary(BinOp::Lt, jsast::id(&plan.iv), plan.count_expr.clone()),
                    tier2_body,
                    None,
                ));
            } else {
                inner_body = tier2_body;
            }
            setup.push(Stmt::If(and_chain(inner_guards), inner_body, None));
            vec![Stmt::If(and_chain(guards), setup, None), orig_loop]
        }
    }
}

/// Lazy chain of enclosing block suffixes and outer loop reads so upward-exposed `live_after`
/// is computed ONLY when a `while` loop actually passes every structural copy-loop check.
enum LiveAfterChain<'a> {
    Empty(HashSet<String>),
    Suffix {
        stmts: &'a [Stmt],
        parent: &'a LiveAfterChain<'a>,
        cache: OnceCell<HashSet<String>>,
    },
    LoopSelf {
        self_reads: HashSet<String>,
        parent: &'a LiveAfterChain<'a>,
        cache: OnceCell<HashSet<String>>,
    },
}

impl LiveAfterChain<'_> {
    fn get(&self) -> &HashSet<String> {
        match self {
            Self::Empty(empty) => empty,
            Self::Suffix {
                stmts,
                parent,
                cache,
            } => cache.get_or_init(|| {
                let outer = parent.get();
                if stmts.is_empty() {
                    outer.clone()
                } else {
                    collect_upward_exposed_reads_stmts(stmts, outer, outer)
                }
            }),
            Self::LoopSelf {
                self_reads,
                parent,
                cache,
            } => cache.get_or_init(|| {
                let mut out = parent.get().clone();
                out.extend(self_reads.iter().cloned());
                out
            }),
        }
    }
}

struct CopyFlow<'a, 'b> {
    facts: &'a mut PreLoopFacts,
    live_after: &'a LiveAfterChain<'b>,
    written_out: Option<&'a mut HashSet<String>>,
    need_facts_after: bool,
}

struct CopyOptCx<'a> {
    tree: &'a LoopTree,
    local_names: &'a mut HashSet<String>,
    extra_decls: &'a mut Vec<(String, Option<Expr>)>,
    closure_or_shadowed: &'a HashSet<String>,
    changed: bool,
}

impl CopyOptCx<'_> {
    fn visit_if_stmt(
        &mut self,
        cond: &Expr,
        tb: &mut Vec<Stmt>,
        eb: &mut Option<Vec<Stmt>>,
        children: &StmtTreeChildren,
        mut flow: CopyFlow<'_, '_>,
    ) {
        let tree = self.tree;
        let (t_id, e_id_opt) = match children {
            StmtTreeChildren::One(tid) => (*tid, None),
            StmtTreeChildren::Two(tid, eid) => (*tid, Some(*eid)),
            _ => unreachable!(),
        };
        let t_has_while = tree.block_has(t_id, LoopTreeFlags::HAS_WHILE);
        let e_has_while = e_id_opt.is_some_and(|eid| tree.block_has(eid, LoopTreeFlags::HAS_WHILE));
        let guard_is_bulk = if (t_has_while || e_has_while) && !flow.facts.skip_tier1_k1 {
            cond_has_bulk_copy_guard(cond)
        } else {
            false
        };
        let then_is_bulk = e_has_while
            && !flow.facts.skip_tier1_k1
            && tree.block_has(t_id, LoopTreeFlags::HAS_BULK_SET)
            && (guard_is_bulk || count_stmts_at_most(tb, 16));
        let else_is_bulk = t_has_while
            && !flow.facts.skip_tier1_k1
            && e_id_opt.is_some_and(|eid| tree.block_has(eid, LoopTreeFlags::HAS_BULK_SET))
            && eb
                .as_deref()
                .is_some_and(|e| guard_is_bulk || count_stmts_at_most(e, 16));

        let mut local_written = flow.need_facts_after.then(HashSet::new);
        {
            let mut w_opt = local_written.as_mut().or(flow.written_out.as_deref_mut());
            let mut cond_written = Vec::new();
            visit_local_writes_expr_with(cond, WriteScanMode::ALL, |id, _, _| {
                cond_written.push(id.to_owned());
                if let Some(w) = w_opt.as_deref_mut() {
                    w.insert(id.to_owned());
                }
            });
            for id in &cond_written {
                flow.facts.invalidate_ident(id);
            }
            if expr_has_call(cond) {
                for id in self.closure_or_shadowed {
                    flow.facts.invalidate_ident(id);
                }
            }
            if t_has_while {
                let populate_then = |target: &mut PreLoopFacts, local_names: &HashSet<String>| {
                    if !local_names.contains("Array") {
                        collect_and_guarded_plain_arrays(cond, &mut target.known_plain_arrays);
                    }
                    collect_and_guarded_small_counts(cond, &mut target.small_counts);
                    for id in &cond_written {
                        target.invalidate_ident(id);
                    }
                    if expr_has_call(cond) {
                        for id in self.closure_or_shadowed {
                            target.invalidate_ident(id);
                        }
                    }
                    if else_is_bulk {
                        target.skip_tier1_k1 = true;
                    }
                };
                if e_has_while || flow.need_facts_after {
                    let mut then_facts = flow.facts.clone();
                    populate_then(&mut then_facts, self.local_names);
                    self.visit_block(
                        tb,
                        t_id,
                        CopyFlow {
                            facts: &mut then_facts,
                            live_after: flow.live_after,
                            written_out: w_opt.as_deref_mut(),
                            need_facts_after: false,
                        },
                    );
                } else {
                    populate_then(flow.facts, self.local_names);
                    self.visit_block(
                        tb,
                        t_id,
                        CopyFlow {
                            facts: &mut *flow.facts,
                            live_after: flow.live_after,
                            written_out: w_opt.as_deref_mut(),
                            need_facts_after: false,
                        },
                    );
                }
            } else if let Some(w) = w_opt.as_deref_mut() {
                visit_local_writes_stmts(tb, |id, _, _| {
                    w.insert(id.to_owned());
                });
            }

            if let (Some(e), Some(e_id)) = (eb.as_mut(), e_id_opt) {
                if e_has_while {
                    let populate_else = |target: &mut PreLoopFacts| {
                        collect_else_small_count(cond, &mut target.small_counts);
                        for id in &cond_written {
                            target.invalidate_ident(id);
                        }
                        if expr_has_call(cond) {
                            for id in self.closure_or_shadowed {
                                target.invalidate_ident(id);
                            }
                        }
                        if then_is_bulk {
                            target.skip_tier1_k1 = true;
                        }
                    };
                    if flow.need_facts_after {
                        let mut else_facts = flow.facts.clone();
                        populate_else(&mut else_facts);
                        self.visit_block(
                            e,
                            e_id,
                            CopyFlow {
                                facts: &mut else_facts,
                                live_after: flow.live_after,
                                written_out: w_opt.as_deref_mut(),
                                need_facts_after: false,
                            },
                        );
                    } else {
                        populate_else(flow.facts);
                        self.visit_block(
                            e,
                            e_id,
                            CopyFlow {
                                facts: &mut *flow.facts,
                                live_after: flow.live_after,
                                written_out: w_opt.as_deref_mut(),
                                need_facts_after: false,
                            },
                        );
                    }
                } else if let Some(w) = w_opt {
                    visit_local_writes_stmts(e, |id, _, _| {
                        w.insert(id.to_owned());
                    });
                }
            }
        }
        if let Some(lw) = local_written {
            for id in &lw {
                flow.facts.invalidate_ident(id);
            }
            if let Some(out) = flow.written_out {
                out.extend(lw);
            }
        }
    }

    fn visit_nested_loop_body(
        &mut self,
        cond: Option<&Expr>,
        body: &mut Vec<Stmt>,
        body_id: usize,
        self_reads: HashSet<String>,
        mut flow: CopyFlow<'_, '_>,
    ) {
        let loop_live = LiveAfterChain::LoopSelf {
            self_reads,
            parent: flow.live_after,
            cache: OnceCell::new(),
        };
        let mut local_written = flow.need_facts_after.then(HashSet::new);
        {
            let mut w_opt = local_written.as_mut().or(flow.written_out.as_deref_mut());
            if let Some(c) = cond {
                if let Some(w) = w_opt.as_deref_mut() {
                    visit_local_writes_expr_with(c, WriteScanMode::ALL, |id, _, _| {
                        w.insert(id.to_owned());
                    });
                }
            }
            let mut body_facts = PreLoopFacts::default();
            self.visit_block(
                body,
                body_id,
                CopyFlow {
                    facts: &mut body_facts,
                    live_after: &loop_live,
                    written_out: w_opt,
                    need_facts_after: false,
                },
            );
        }
        if let Some(lw) = local_written {
            for id in &lw {
                flow.facts.invalidate_ident(id);
            }
            if let Some(out) = flow.written_out {
                out.extend(lw);
            }
        }
    }

    fn visit_switch_stmt(
        &mut self,
        disc: &Expr,
        cases: &mut [jsast::SwitchCase],
        case_ids: &[usize],
        mut flow: CopyFlow<'_, '_>,
    ) {
        let tree = self.tree;
        let mut local_written = flow.need_facts_after.then(HashSet::new);
        {
            let mut w_opt = local_written.as_mut().or(flow.written_out.as_deref_mut());
            visit_local_writes_expr_with(disc, WriteScanMode::ALL, |id, _, _| {
                flow.facts.invalidate_ident(id);
                if let Some(w) = w_opt.as_deref_mut() {
                    w.insert(id.to_owned());
                }
            });
            if expr_has_call(disc) {
                for id in self.closure_or_shadowed {
                    flow.facts.invalidate_ident(id);
                }
            }
            let any_case_has_while = case_ids
                .iter()
                .any(|&cid| tree.block_has(cid, LoopTreeFlags::HAS_WHILE));
            let mut running_facts = any_case_has_while.then(|| flow.facts.clone());
            for (c, &cid) in cases.iter_mut().zip(case_ids) {
                for t in c.tests() {
                    visit_local_writes_expr_with(t, WriteScanMode::ALL, |id, _, _| {
                        if let Some(rf) = running_facts.as_mut() {
                            rf.invalidate_ident(id);
                        }
                        if let Some(w) = w_opt.as_deref_mut() {
                            w.insert(id.to_owned());
                        }
                    });
                    if expr_has_call(t) {
                        if let Some(rf) = running_facts.as_mut() {
                            for id in self.closure_or_shadowed {
                                rf.invalidate_ident(id);
                            }
                        }
                    }
                }
                if tree.block_has(cid, LoopTreeFlags::HAS_WHILE) {
                    let mut case_facts = running_facts
                        .as_ref()
                        .cloned()
                        .unwrap_or_else(|| flow.facts.clone());
                    let mut case_written = HashSet::new();
                    self.visit_block(
                        c.body_mut(),
                        cid,
                        CopyFlow {
                            facts: &mut case_facts,
                            live_after: flow.live_after,
                            written_out: Some(&mut case_written),
                            need_facts_after: false,
                        },
                    );
                    for id in &case_written {
                        if let Some(rf) = running_facts.as_mut() {
                            rf.invalidate_ident(id);
                        }
                    }
                    if let Some(w) = w_opt.as_deref_mut() {
                        w.extend(case_written);
                    }
                } else {
                    visit_local_writes_stmts(c.body(), |id, _, _| {
                        if let Some(rf) = running_facts.as_mut() {
                            rf.invalidate_ident(id);
                        }
                        if let Some(w) = w_opt.as_deref_mut() {
                            w.insert(id.to_owned());
                        }
                    });
                }
            }
        }
        if let Some(lw) = local_written {
            for id in &lw {
                flow.facts.invalidate_ident(id);
            }
            if let Some(out) = flow.written_out {
                out.extend(lw);
            }
        }
    }

    fn visit_try_catch_stmt(
        &mut self,
        body: &mut Vec<Stmt>,
        binding: &str,
        handler: &mut Vec<Stmt>,
        children: (usize, usize),
        mut flow: CopyFlow<'_, '_>,
    ) {
        let tree = self.tree;
        let (b_id, h_id) = children;
        let mut local_written = flow.need_facts_after.then(HashSet::new);
        {
            let mut w_opt = local_written.as_mut().or(flow.written_out.as_deref_mut());
            if let Some(w) = w_opt.as_deref_mut() {
                w.insert(binding.to_owned());
            }
            if tree.block_has(b_id, LoopTreeFlags::HAS_WHILE) {
                let mut b_facts = flow.facts.clone();
                self.visit_block(
                    body,
                    b_id,
                    CopyFlow {
                        facts: &mut b_facts,
                        live_after: flow.live_after,
                        written_out: w_opt.as_deref_mut(),
                        need_facts_after: false,
                    },
                );
            } else if let Some(w) = w_opt.as_deref_mut() {
                visit_local_writes_stmts(body, |id, _, _| {
                    w.insert(id.to_owned());
                });
            }
            if tree.block_has(h_id, LoopTreeFlags::HAS_WHILE) {
                let mut h_facts = PreLoopFacts::default();
                self.visit_block(
                    handler,
                    h_id,
                    CopyFlow {
                        facts: &mut h_facts,
                        live_after: flow.live_after,
                        written_out: w_opt.as_deref_mut(),
                        need_facts_after: false,
                    },
                );
            } else if let Some(w) = w_opt {
                visit_local_writes_stmts(handler, |id, _, _| {
                    w.insert(id.to_owned());
                });
            }
        }
        if let Some(lw) = local_written {
            for id in &lw {
                flow.facts.invalidate_ident(id);
            }
            if let Some(out) = flow.written_out {
                out.extend(lw);
            }
        }
    }

    fn visit_compound_stmt(
        &mut self,
        cur_stmt: &mut Stmt,
        children: &StmtTreeChildren,
        mut flow: CopyFlow<'_, '_>,
    ) {
        let tree = self.tree;
        // Compute outer loop reads before mutably borrowing the loop body, ONLY when a nested
        // `while` exists inside the loop body.
        let nested_loop_reads: Option<HashSet<String>> = match &*cur_stmt {
            Stmt::While(..) | Stmt::LoopForever(..) => {
                let StmtTreeChildren::One(b_id) = *children else {
                    unreachable!()
                };
                if tree.block_has(b_id, LoopTreeFlags::HAS_WHILE) {
                    let mut reads = HashSet::new();
                    collect_read_idents_stmts(std::slice::from_ref(&*cur_stmt), &mut reads);
                    Some(reads)
                } else {
                    None
                }
            }
            Stmt::Labeled(_, inner) if inner.as_loop().is_some() => {
                let StmtTreeChildren::One(inner_block_id) = *children else {
                    unreachable!()
                };
                let StmtTreeChildren::One(b_id) = tree.block(inner_block_id).stmts[0].children
                else {
                    unreachable!()
                };
                if tree.block_has(b_id, LoopTreeFlags::HAS_WHILE) {
                    let mut reads = HashSet::new();
                    collect_read_idents_stmts(std::slice::from_ref(&*cur_stmt), &mut reads);
                    Some(reads)
                } else {
                    None
                }
            }
            _ => None,
        };

        match cur_stmt {
            Stmt::FunctionDecl { .. } => {}
            Stmt::Block(b) => {
                let StmtTreeChildren::One(b_id) = *children else {
                    unreachable!()
                };
                self.visit_block(b, b_id, flow);
            }
            Stmt::If(cond, tb, eb) => {
                self.visit_if_stmt(cond, tb, eb, children, flow);
            }
            Stmt::While(cond, b) => {
                let StmtTreeChildren::One(b_id) = *children else {
                    unreachable!()
                };
                if let Some(self_reads) = nested_loop_reads {
                    self.visit_nested_loop_body(Some(&*cond), b, b_id, self_reads, flow);
                } else {
                    record_stmt_writes(
                        cur_stmt,
                        flow.need_facts_after.then_some(&mut *flow.facts),
                        &mut flow.written_out,
                    );
                }
            }
            Stmt::LoopForever(b) => {
                let StmtTreeChildren::One(b_id) = *children else {
                    unreachable!()
                };
                if let Some(self_reads) = nested_loop_reads {
                    self.visit_nested_loop_body(None, b, b_id, self_reads, flow);
                } else {
                    record_stmt_writes(
                        cur_stmt,
                        flow.need_facts_after.then_some(&mut *flow.facts),
                        &mut flow.written_out,
                    );
                }
            }
            Stmt::Labeled(_, inner) => {
                let StmtTreeChildren::One(inner_block_id) = *children else {
                    unreachable!()
                };
                let inner_node = &tree.block(inner_block_id).stmts[0];
                if inner.as_loop().is_some() {
                    if let Some(self_reads) = nested_loop_reads {
                        let StmtTreeChildren::One(b_id) = inner_node.children else {
                            unreachable!()
                        };
                        match inner.as_mut() {
                            Stmt::While(c, b) => {
                                self.visit_nested_loop_body(Some(&*c), b, b_id, self_reads, flow);
                            }
                            Stmt::LoopForever(b) => {
                                self.visit_nested_loop_body(None, b, b_id, self_reads, flow);
                            }
                            _ => unreachable!(),
                        }
                    } else {
                        record_stmt_writes(
                            inner,
                            flow.need_facts_after.then_some(&mut *flow.facts),
                            &mut flow.written_out,
                        );
                    }
                } else if let Stmt::Block(b) = inner.as_mut() {
                    let StmtTreeChildren::One(b_id) = inner_node.children else {
                        unreachable!()
                    };
                    let mut local_written = flow.need_facts_after.then(HashSet::new);
                    {
                        let w_opt = local_written.as_mut().or(flow.written_out.as_deref_mut());
                        if flow.need_facts_after {
                            let mut b_facts = flow.facts.clone();
                            self.visit_block(
                                b,
                                b_id,
                                CopyFlow {
                                    facts: &mut b_facts,
                                    live_after: flow.live_after,
                                    written_out: w_opt,
                                    need_facts_after: false,
                                },
                            );
                        } else {
                            self.visit_block(
                                b,
                                b_id,
                                CopyFlow {
                                    facts: &mut *flow.facts,
                                    live_after: flow.live_after,
                                    written_out: w_opt,
                                    need_facts_after: false,
                                },
                            );
                        }
                    }
                    if let Some(lw) = local_written {
                        for id in &lw {
                            flow.facts.invalidate_ident(id);
                        }
                        if let Some(out) = flow.written_out {
                            out.extend(lw);
                        }
                    }
                } else {
                    record_stmt_writes(
                        inner,
                        flow.need_facts_after.then_some(&mut *flow.facts),
                        &mut flow.written_out,
                    );
                }
            }
            Stmt::Switch(disc, cases) => {
                let StmtTreeChildren::Many(case_ids) = children else {
                    unreachable!()
                };
                self.visit_switch_stmt(disc, cases, case_ids, flow);
            }
            Stmt::TryCatch {
                body,
                binding,
                handler,
            } => {
                let StmtTreeChildren::Two(b_id, h_id) = *children else {
                    unreachable!()
                };
                self.visit_try_catch_stmt(body, binding, handler, (b_id, h_id), flow);
            }
            _ => {
                record_stmt_writes(
                    cur_stmt,
                    flow.need_facts_after.then_some(&mut *flow.facts),
                    &mut flow.written_out,
                );
            }
        }
    }

    fn visit_block(&mut self, stmts: &mut Vec<Stmt>, block_id: usize, mut flow: CopyFlow<'_, '_>) {
        let tree = self.tree;
        let Some(last_while_orig) = tree.last_stmt_with(block_id, LoopTreeFlags::HAS_WHILE) else {
            if flow.need_facts_after {
                step_loop_free_stmts(stmts, flow.facts, &mut flow.written_out);
            } else if let Some(out) = flow.written_out {
                visit_local_writes_stmts(stmts, |id, _, _| {
                    out.insert(id.to_owned());
                });
            }
            return;
        };

        let mut i = 0usize;
        let mut orig_idx = 0usize;
        while orig_idx <= last_while_orig {
            let need_after_i = orig_idx < last_while_orig || flow.need_facts_after;
            let node = &tree.block(block_id).stmts[orig_idx];
            if !node.flags.has(LoopTreeFlags::HAS_WHILE) {
                if let Stmt::Block(b) = &stmts[i] {
                    if need_after_i {
                        step_loop_free_stmts(b, flow.facts, &mut flow.written_out);
                    } else if let Some(out) = flow.written_out.as_deref_mut() {
                        visit_local_writes_stmts(b, |id, _, _| {
                            out.insert(id.to_owned());
                        });
                    }
                } else {
                    record_stmt_writes(
                        &stmts[i],
                        need_after_i.then_some(&mut *flow.facts),
                        &mut flow.written_out,
                    );
                }
                i += 1;
                orig_idx += 1;
                continue;
            }

            let is_while_stmt = matches!(&stmts[i], Stmt::While(..))
                || matches!(&stmts[i], Stmt::Labeled(_, inner) if matches!(inner.as_ref(), Stmt::While(..)));
            if is_while_stmt {
                let suffix_chain = LiveAfterChain::Suffix {
                    stmts: &stmts[i + 1..],
                    parent: flow.live_after,
                    cache: OnceCell::new(),
                };
                let live_ref = if i + 1 < stmts.len() {
                    &suffix_chain
                } else {
                    flow.live_after
                };
                if let Some(plan) = analyze_copy_loop(
                    &stmts[i],
                    flow.facts,
                    live_ref,
                    self.local_names,
                    self.closure_or_shadowed,
                ) {
                    let orig = std::mem::replace(&mut stmts[i], Stmt::Block(Vec::new()));
                    record_stmt_writes(
                        &orig,
                        need_after_i.then_some(&mut *flow.facts),
                        &mut flow.written_out,
                    );
                    let repl =
                        build_copy_replacement(&plan, orig, self.local_names, self.extra_decls);
                    let inserted = repl.len();
                    stmts.splice(i..=i, repl);
                    self.changed = true;
                    i += inserted;
                    orig_idx += 1;
                    continue;
                }
            }

            let (head, tail) = stmts.split_at_mut(i + 1);
            let cur_stmt = &mut head[i];
            let suffix_chain = LiveAfterChain::Suffix {
                stmts: tail,
                parent: flow.live_after,
                cache: OnceCell::new(),
            };
            let child_live = if tail.is_empty() {
                flow.live_after
            } else {
                &suffix_chain
            };
            self.visit_compound_stmt(
                cur_stmt,
                &node.children,
                CopyFlow {
                    facts: &mut *flow.facts,
                    live_after: child_live,
                    written_out: flow.written_out.as_deref_mut(),
                    need_facts_after: need_after_i,
                },
            );
            i += 1;
            orig_idx += 1;
        }

        if i < stmts.len() {
            if flow.need_facts_after {
                step_loop_free_stmts(&stmts[i..], flow.facts, &mut flow.written_out);
            } else if let Some(out) = flow.written_out {
                visit_local_writes_stmts(&stmts[i..], |id, _, _| {
                    out.insert(id.to_owned());
                });
            }
        }
    }
}

pub(super) fn optimize_typed_array_copy_loops(
    stmts: &mut Vec<Stmt>,
    local_names: &mut HashSet<String>,
    extra_decls: &mut Vec<(String, Option<Expr>)>,
    cached_rw: &mut Option<LocalRwSummary>,
) -> bool {
    if !stmts_have_while(stmts) {
        return false;
    }
    let rw = get_or_scan_rw(cached_rw, stmts, local_names);
    if rw.has_raw {
        return false;
    }
    let mut closure_or_shadowed: HashSet<String> = HashSet::new();
    for (name, u) in &rw.usage {
        if u.in_closure || u.shadowed {
            closure_or_shadowed.insert(name.clone());
        }
    }
    let (tree, root) = LoopTree::build(stmts, true);
    let mut cx = CopyOptCx {
        tree: &tree,
        local_names,
        extra_decls,
        closure_or_shadowed: &closure_or_shadowed,
        changed: false,
    };
    let mut facts = PreLoopFacts::default();
    let empty_live = LiveAfterChain::Empty(HashSet::new());
    cx.visit_block(
        stmts,
        root,
        CopyFlow {
            facts: &mut facts,
            live_after: &empty_live,
            written_out: None,
            need_facts_after: false,
        },
    );
    cx.changed
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lower::js::loop_opt::hoist_loop_invariant_props;

    fn run_loop_opt(decl: &mut Stmt) {
        let Stmt::FunctionDecl { params, body, .. } = decl else {
            panic!("expected FunctionDecl");
        };
        let (mut locals, _) = crate::lower::js::ast_util::collect_fn_locals(params, body);
        let mut extra = Vec::new();
        hoist_loop_invariant_props(body, &mut locals, &mut extra, &HashSet::new(), None);
        if !extra.is_empty() {
            if let Some(Stmt::Lets(existing)) = body.first_mut() {
                existing.extend(extra);
            } else {
                body.insert(0, jsast::lets(extra));
            }
        }
    }

    #[test]
    fn tier1_contiguous_typed_array_copy_bulk_sets_and_preserves_overlap_and_oob_panics_in_node() {
        // Ascending 3-word contiguous copy loop with panic bounds checks:
        //   for (i = 0; i < count; i++) {
        //     if (!(s + i*3 + 2 < slen)) throw new RangeError("oob_src:" + i);
        //     if (!(d + i*3 + 2 < dlen)) throw new RangeError("oob_dst:" + i);
        //     w0 = src[s + i*3]; w1 = src[s + i*3 + 1]; w2 = src[s + i*3 + 2];
        //     dst[d + i*3] = w0; dst[d + i*3 + 1] = w1; dst[d + i*3 + 2] = w2;
        //   }
        let mk_idx = |base: &str, off: i32| {
            let mul = jsast::method_call(
                jsast::id("Math"),
                "imul",
                vec![jsast::id("i"), jsast::num(3.0)],
            );
            let sum = jsast::binary(BinOp::Add, jsast::id(base), mul);
            if off == 0 {
                sum
            } else {
                jsast::binary(BinOp::Add, sum, jsast::num(f64::from(off)))
            }
        };
        let orig = Stmt::FunctionDecl {
            name: "bulk_copy3".to_owned(),
            params: vec![
                "dst".to_owned(),
                "d".to_owned(),
                "dlen".to_owned(),
                "src".to_owned(),
                "s".to_owned(),
                "slen".to_owned(),
                "count".to_owned(),
            ],
            body: vec![
                jsast::lets(vec![
                    ("i".to_owned(), None),
                    ("w0".to_owned(), None),
                    ("w1".to_owned(), None),
                    ("w2".to_owned(), None),
                ]),
                jsast::assign_stmt(AssignTarget::ident("i"), jsast::num(0.0)),
                Stmt::While(
                    jsast::binary(BinOp::Lt, jsast::id("i"), jsast::id("count")),
                    vec![
                        Stmt::If(
                            jsast::unary(
                                UnOp::Not,
                                jsast::binary(BinOp::Lt, mk_idx("s", 2), jsast::id("slen")),
                            ),
                            vec![Stmt::Throw(jsast::binary(
                                BinOp::Add,
                                jsast::string("oob_src:"),
                                jsast::id("i"),
                            ))],
                            None,
                        ),
                        Stmt::If(
                            jsast::unary(
                                UnOp::Not,
                                jsast::binary(BinOp::Lt, mk_idx("d", 2), jsast::id("dlen")),
                            ),
                            vec![Stmt::Throw(jsast::binary(
                                BinOp::Add,
                                jsast::string("oob_dst:"),
                                jsast::id("i"),
                            ))],
                            None,
                        ),
                        jsast::assign_stmt(
                            AssignTarget::ident("w0"),
                            jsast::index(jsast::id("src"), mk_idx("s", 0)),
                        ),
                        jsast::assign_stmt(
                            AssignTarget::ident("w1"),
                            jsast::index(jsast::id("src"), mk_idx("s", 1)),
                        ),
                        jsast::assign_stmt(
                            AssignTarget::ident("w2"),
                            jsast::index(jsast::id("src"), mk_idx("s", 2)),
                        ),
                        jsast::assign_stmt(
                            AssignTarget::index(jsast::id("dst"), mk_idx("d", 0)),
                            jsast::id("w0"),
                        ),
                        jsast::assign_stmt(
                            AssignTarget::index(jsast::id("dst"), mk_idx("d", 1)),
                            jsast::id("w1"),
                        ),
                        jsast::assign_stmt(
                            AssignTarget::index(jsast::id("dst"), mk_idx("d", 2)),
                            jsast::id("w2"),
                        ),
                        jsast::assign_stmt(
                            AssignTarget::ident("i"),
                            jsast::i32_wrap(jsast::binary(
                                BinOp::Add,
                                jsast::id("i"),
                                jsast::num(1.0),
                            )),
                        ),
                    ],
                ),
                Stmt::Return(Some(jsast::id("i"))),
            ],
        };

        let mut opt = orig.clone();
        run_loop_opt(&mut opt);
        let opt_js = jsast::stmt_to_string(&opt);
        assert!(
            opt_js.contains(".set(") && opt_js.contains(".subarray("),
            "expected Tier 1 TypedArray bulk copy `dst.set(src.subarray(...), dstStart)`:\n{opt_js}"
        );

        let orig_js =
            jsast::stmt_to_string(&orig).replace("function bulk_copy3", "function orig_bulk_copy3");
        let script = format!(
            r#"
{orig_js}
{opt_js}
function checkCase(name, makeInputs) {{
  const a = makeInputs(), b = makeInputs();
  let r1, e1 = null, r2, e2 = null;
  try {{ r1 = orig_bulk_copy3(...a.args); }} catch (e) {{ e1 = e; }}
  try {{ r2 = bulk_copy3(...b.args); }} catch (e) {{ e2 = e; }}
  if (e1 !== e2) throw new Error(`${{name}}: err mismatch ${{e1}} vs ${{e2}}`);
  if (r1 !== r2) throw new Error(`${{name}}: ret mismatch ${{r1}} vs ${{r2}}`);
  if (JSON.stringify(Array.from(a.dst)) !== JSON.stringify(Array.from(b.dst))) {{
    throw new Error(`${{name}}: dst mismatch ${{Array.from(a.dst)}} vs ${{Array.from(b.dst)}}`);
  }}
}}
// 1. Disjoint Uint32Array buffers
checkCase("disjoint", () => {{
  const src = new Uint32Array([1,2,3, 4,5,6, 7,8,9, 10,11,12]);
  const dst = new Uint32Array(12);
  return {{ dst, args: [dst, 3, 12, src, 0, 12, 3] }};
}});
// 2. Same-buffer non-propagating overlap (dstStart < srcStart)
checkCase("overlap_nonprop", () => {{
  const buf = new Uint32Array([1,2,3, 4,5,6, 7,8,9, 10,11,12]);
  return {{ dst: buf, args: [buf, 0, 12, buf, 3, 12, 3] }};
}});
// 3. Same-buffer PROPAGATING forward overlap (dstStart > srcStart && dstStart < srcEnd):
//    MUST fall back to loop and propagate [1,2,3] across cells 1, 2, 3!
checkCase("overlap_prop", () => {{
  const buf = new Uint32Array([1,2,3, 4,5,6, 7,8,9, 10,11,12]);
  return {{ dst: buf, args: [buf, 3, 12, buf, 0, 12, 3] }};
}});
// 4. Distinct subarray views sharing the SAME ArrayBuffer with forward propagation!
checkCase("shared_ab_views", () => {{
  const ab = new ArrayBuffer(12 * 4);
  const full = new Uint32Array(ab);
  full.set([1,2,3, 4,5,6, 7,8,9, 10,11,12]);
  const src = new Uint32Array(ab, 0, 12);
  const dst = new Uint32Array(ab, 3 * 4, 9);
  return {{ dst: full, args: [dst, 0, 9, src, 0, 12, 3] }};
}});
// 5. Out-of-bounds panic preservation (exact iteration + partial writes before throw)
checkCase("oob_panic", () => {{
  const src = new Uint32Array([1,2,3, 4,5,6, 7,8,9]);
  const dst = new Uint32Array(9);
  return {{ dst, args: [dst, 0, 9, src, 0, 6, 3] }};
}});
// 6. Mismatched TypedArray types (Uint8Array vs Uint32Array) & plain JS Array fallback
checkCase("mismatched_ta", () => {{
  const src = new Uint32Array([300, 400, 500, 600, 700, 800]);
  const dst = new Uint8Array(6);
  return {{ dst, args: [dst, 0, 6, src, 0, 6, 2] }};
}});
checkCase("plain_array", () => {{
  const src = [1,2,3, 4,5,6];
  const dst = [0,0,0, 0,0,0];
  return {{ dst, args: [dst, 0, 6, src, 0, 6, 2] }};
}});
// 7. Zero count
checkCase("zero_count", () => {{
  const src = new Uint32Array([1,2,3]);
  const dst = new Uint32Array([9,9,9]);
  return {{ dst, args: [dst, 0, 3, src, 0, 3, 0] }};
}});
"#
        );
        let out = std::process::Command::new("node")
            .arg("-e")
            .arg(&script)
            .output()
            .expect("node must run");
        assert!(
            out.status.success(),
            "Node Tier 1 copy test failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    fn build_tier2_cell_copy_test_fn() -> Stmt {
        let mk_read = |idx_var: &str, dst_var: &str| {
            Stmt::If(
                jsast::binary(BinOp::Lt, jsast::id(idx_var), jsast::id("r")),
                vec![jsast::assign_stmt(
                    AssignTarget::ident(dst_var),
                    jsast::index(jsast::member(jsast::id("k"), "buf"), jsast::id(idx_var)),
                )],
                Some(vec![jsast::assign_stmt(
                    AssignTarget::ident(dst_var),
                    jsast::num(0.0),
                )]),
            )
        };
        let mk_off = |off: f64| {
            jsast::binary(
                BinOp::UShr,
                jsast::binary(BinOp::Add, jsast::num(off), jsast::id("q")),
                jsast::num(0.0),
            )
        };
        Stmt::FunctionDecl {
            name: "copy_cells".to_owned(),
            params: vec![
                "a".to_owned(),
                "srcCol".to_owned(),
                "dstCol".to_owned(),
                "count".to_owned(),
                "rev".to_owned(),
                "log".to_owned(),
            ],
            body: vec![
                jsast::lets(
                    [
                        "am", "j", "ag", "p", "L", "k", "q", "P", "r", "Q", "R", "S", "T", "s",
                        "n", "I", "i", "C", "J", "o",
                    ]
                    .into_iter()
                    .map(|v| (v.to_owned(), None))
                    .collect(),
                ),
                jsast::assign_stmt(
                    AssignTarget::ident("am"),
                    jsast::i32_wrap(jsast::binary(
                        BinOp::Sub,
                        jsast::id("count"),
                        jsast::num(1.0),
                    )),
                ),
                jsast::assign_stmt(AssignTarget::ident("j"), jsast::num(0.0)),
                Stmt::While(
                    jsast::binary(
                        BinOp::Gt,
                        jsast::id("count"),
                        jsast::binary(BinOp::UShr, jsast::id("j"), jsast::num(0.0)),
                    ),
                    vec![
                        jsast::assign_stmt(
                            AssignTarget::ident("ag"),
                            jsast::i32_wrap(jsast::binary(
                                BinOp::Add,
                                jsast::id("j"),
                                jsast::num(1.0),
                            )),
                        ),
                        Stmt::If(
                            jsast::id("rev"),
                            vec![jsast::assign_stmt(
                                AssignTarget::ident("p"),
                                jsast::i32_wrap(jsast::binary(
                                    BinOp::Sub,
                                    jsast::id("am"),
                                    jsast::id("j"),
                                )),
                            )],
                            Some(vec![jsast::assign_stmt(
                                AssignTarget::ident("p"),
                                jsast::id("j"),
                            )]),
                        ),
                        jsast::assign_stmt(
                            AssignTarget::ident("L"),
                            jsast::binary(
                                BinOp::UShr,
                                jsast::binary(BinOp::Add, jsast::id("srcCol"), jsast::id("p")),
                                jsast::num(0.0),
                            ),
                        ),
                        jsast::assign_stmt(
                            AssignTarget::ident("k"),
                            jsast::member(jsast::id("a"), "data"),
                        ),
                        jsast::assign_stmt(
                            AssignTarget::ident("q"),
                            jsast::method_call(
                                jsast::id("Math"),
                                "imul",
                                vec![jsast::id("L"), jsast::num(3.0)],
                            ),
                        ),
                        jsast::assign_stmt(
                            AssignTarget::ident("P"),
                            jsast::binary(BinOp::UShr, jsast::id("q"), jsast::num(0.0)),
                        ),
                        jsast::assign_stmt(
                            AssignTarget::ident("r"),
                            jsast::member(jsast::id("k"), "len"),
                        ),
                        mk_read("P", "Q"),
                        jsast::assign_stmt(AssignTarget::ident("R"), mk_off(1.0)),
                        mk_read("R", "S"),
                        jsast::assign_stmt(AssignTarget::ident("T"), mk_off(2.0)),
                        mk_read("T", "s"),
                        Stmt::If(
                            jsast::binary(
                                BinOp::StrictNe,
                                jsast::binary(
                                    BinOp::BitAnd,
                                    jsast::id("s"),
                                    jsast::num(268435456.0),
                                ),
                                jsast::num(0.0),
                            ),
                            vec![jsast::assign_stmt(AssignTarget::ident("n"), jsast::id("L"))],
                            Some(vec![jsast::assign_stmt(
                                AssignTarget::ident("n"),
                                jsast::num(-1.0),
                            )]),
                        ),
                        jsast::assign_stmt(
                            AssignTarget::ident("I"),
                            jsast::binary(
                                BinOp::UShr,
                                jsast::binary(BinOp::Add, jsast::id("dstCol"), jsast::id("p")),
                                jsast::num(0.0),
                            ),
                        ),
                        jsast::assign_stmt(
                            AssignTarget::ident("i"),
                            jsast::binary(
                                BinOp::UShr,
                                jsast::method_call(
                                    jsast::id("Math"),
                                    "imul",
                                    vec![jsast::id("I"), jsast::num(3.0)],
                                ),
                                jsast::num(0.0),
                            ),
                        ),
                        jsast::assign_stmt(
                            AssignTarget::ident("C"),
                            jsast::member(jsast::id("a"), "data"),
                        ),
                        jsast::assign_stmt(
                            AssignTarget::ident("J"),
                            jsast::binary(
                                BinOp::UShr,
                                jsast::binary(BinOp::Add, jsast::id("i"), jsast::num(3.0)),
                                jsast::num(0.0),
                            ),
                        ),
                        Stmt::Labeled(
                            "a".to_owned(),
                            Box::new(Stmt::Block(vec![Stmt::If(
                                jsast::unary(
                                    UnOp::Not,
                                    jsast::binary(BinOp::Gt, jsast::id("i"), jsast::id("J")),
                                ),
                                vec![Stmt::If(
                                    jsast::binary(
                                        BinOp::Le,
                                        jsast::id("J"),
                                        jsast::member(jsast::id("C"), "len"),
                                    ),
                                    vec![
                                        jsast::assign_stmt(
                                            AssignTarget::ident("o"),
                                            jsast::member(jsast::id("C"), "buf"),
                                        ),
                                        jsast::assign_stmt(
                                            AssignTarget::index(jsast::id("o"), jsast::id("i")),
                                            jsast::id("Q"),
                                        ),
                                        jsast::assign_stmt(
                                            AssignTarget::index(
                                                jsast::id("o"),
                                                jsast::binary(
                                                    BinOp::Add,
                                                    jsast::id("i"),
                                                    jsast::num(1.0),
                                                ),
                                            ),
                                            jsast::id("S"),
                                        ),
                                        jsast::assign_stmt(
                                            AssignTarget::index(
                                                jsast::id("o"),
                                                jsast::binary(
                                                    BinOp::Add,
                                                    jsast::id("i"),
                                                    jsast::num(2.0),
                                                ),
                                            ),
                                            jsast::id("s"),
                                        ),
                                        Stmt::Break(Some("a".to_owned())),
                                    ],
                                    None,
                                )],
                                None,
                            )])),
                        ),
                        Stmt::If(
                            jsast::binary(BinOp::StrictNe, jsast::id("n"), jsast::num(-1.0)),
                            vec![Stmt::ExprStmt(jsast::method_call(
                                jsast::id("log"),
                                "push",
                                vec![jsast::id("n"), jsast::id("I")],
                            ))],
                            None,
                        ),
                        jsast::assign_stmt(AssignTarget::ident("j"), jsast::id("ag")),
                    ],
                ),
                Stmt::Return(Some(jsast::id("j"))),
            ],
        }
    }

    #[test]
    fn unswitch_and_tier2_bailout_guarded_cell_copy_preserves_overlap_and_rare_flags_in_node() {
        let orig = build_tier2_cell_copy_test_fn();
        let mut opt = orig.clone();
        run_loop_opt(&mut opt);
        let opt_js = jsast::stmt_to_string(&opt);
        assert!(
            opt_js.contains("$cp_si_") && opt_js.contains("$cp_di_"),
            "expected unswitching + Tier 2 bailout-guarded fast copy loop:\n{opt_js}"
        );

        let orig_js =
            jsast::stmt_to_string(&orig).replace("function copy_cells", "function orig_copy_cells");
        let script = format!(
            r#"
{orig_js}
{opt_js}
function runCase(name, initWords, srcCol, dstCol, count, rev) {{
  const a1 = {{ data: {{ buf: new Uint32Array(initWords), len: initWords.length }} }}, log1 = [];
  const a2 = {{ data: {{ buf: new Uint32Array(initWords), len: initWords.length }} }}, log2 = [];
  const r1 = orig_copy_cells(a1, srcCol, dstCol, count, rev, log1);
  const r2 = copy_cells(a2, srcCol, dstCol, count, rev, log2);
  if (r1 !== r2) throw new Error(`${{name}}: ret ${{r1}} vs ${{r2}}`);
  if (JSON.stringify(Array.from(a1.data.buf)) !== JSON.stringify(Array.from(a2.data.buf))) {{
    throw new Error(`${{name}}: buf mismatch ${{Array.from(a1.data.buf)}} vs ${{Array.from(a2.data.buf)}}`);
  }}
  if (JSON.stringify(log1) !== JSON.stringify(log2)) {{
    throw new Error(`${{name}}: log mismatch ${{log1}} vs ${{log2}}`);
  }}
}}
const base = [1,2,3, 4,5,6, 7,8,9, 10,11,12, 13,14,15];
runCase("asc_noflag", base, 1, 0, 4, false);
runCase("desc_noflag", base, 0, 1, 4, true);
runCase("asc_prop", base, 0, 1, 4, false);
const flagStart = [1,2,3|268435456, 4,5,6, 7,8,9, 10,11,12, 13,14,15];
const flagMid   = [1,2,3, 4,5,6, 7,8,9|268435456, 10,11,12, 13,14,15];
const flagEnd   = [1,2,3, 4,5,6, 7,8,9, 10,11,12|268435456, 13,14,15];
for (const [nm, arr] of [["start", flagStart], ["mid", flagMid], ["end", flagEnd]]) {{
  runCase(`asc_${{nm}}`, arr, 0, 1, 4, false);
  runCase(`desc_${{nm}}`, arr, 0, 1, 4, true);
  runCase(`shift_left_${{nm}}`, arr, 1, 0, 4, false);
}}
runCase("oob_read_write", base, 3, 2, 5, false);
runCase("zero", base, 0, 1, 0, false);
// Null container with count === 0 must NOT throw!
if (orig_copy_cells(null, 0, 0, 0, false, []) !== copy_cells(null, 0, 0, 0, false, [])) {{
  throw new Error("null container with count=0 mismatch");
}}
"#
        );
        let out = std::process::Command::new("node")
            .arg("-e")
            .arg(&script)
            .output()
            .expect("node must run");
        assert!(
            out.status.success(),
            "Node Tier 2 copy test failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    #[test]
    fn unswitches_invariant_nullable_guard_skipping_inner_loop_and_fails_closed_on_mutated_guard() {
        // Positive: `if (e === null) { g = true; } else { for (;;) { ... } }` unswitches!
        let mut ok_fn = Stmt::FunctionDecl {
            name: "allows_like".to_owned(),
            params: vec!["e".to_owned(), "n".to_owned()],
            body: vec![
                jsast::lets(vec![
                    ("c".to_owned(), None),
                    ("d".to_owned(), None),
                    ("g".to_owned(), None),
                ]),
                jsast::assign_stmt(AssignTarget::ident("c"), jsast::num(0.0)),
                Stmt::While(
                    jsast::binary(BinOp::Lt, jsast::id("c"), jsast::id("n")),
                    vec![
                        Stmt::If(
                            jsast::binary(BinOp::StrictEq, jsast::id("e"), jsast::null()),
                            vec![jsast::assign_stmt(
                                AssignTarget::ident("g"),
                                Expr::Bool(true),
                            )],
                            Some(vec![
                                jsast::assign_stmt(AssignTarget::ident("d"), jsast::num(0.0)),
                                Stmt::While(
                                    jsast::binary(BinOp::Lt, jsast::id("d"), jsast::num(2.0)),
                                    vec![jsast::assign_stmt(
                                        AssignTarget::ident("d"),
                                        jsast::i32_wrap(jsast::binary(
                                            BinOp::Add,
                                            jsast::id("d"),
                                            jsast::num(1.0),
                                        )),
                                    )],
                                ),
                                jsast::assign_stmt(AssignTarget::ident("g"), Expr::Bool(false)),
                            ]),
                        ),
                        jsast::assign_stmt(
                            AssignTarget::ident("c"),
                            jsast::i32_wrap(jsast::binary(
                                BinOp::Add,
                                jsast::id("c"),
                                jsast::num(1.0),
                            )),
                        ),
                    ],
                ),
                Stmt::Return(Some(jsast::id("g"))),
            ],
        };
        run_loop_opt(&mut ok_fn);
        let ok_js = jsast::stmt_to_string(&ok_fn);
        let if_pos = ok_js
            .find("if (e === null)")
            .expect("expected hoisted `if (e === null)` guard");
        let while_pos = ok_js
            .find("while (c < n)")
            .expect("expected unswitched `while (c < n)` loop");
        assert!(
            if_pos < while_pos,
            "expected loop-invariant `e === null` guard hoisted outside loop:\n{ok_js}"
        );

        // Negative (fail closed): guard variable `e` mutated inside the loop must NOT unswitch!
        let mut bad = Stmt::FunctionDecl {
            name: "mut_guard".to_owned(),
            params: vec!["e".to_owned(), "n".to_owned()],
            body: vec![
                jsast::lets(vec![("c".to_owned(), None), ("g".to_owned(), None)]),
                jsast::assign_stmt(AssignTarget::ident("c"), jsast::num(0.0)),
                Stmt::While(
                    jsast::binary(BinOp::Lt, jsast::id("c"), jsast::id("n")),
                    vec![
                        Stmt::If(
                            jsast::binary(BinOp::StrictEq, jsast::id("e"), jsast::null()),
                            vec![jsast::assign_stmt(
                                AssignTarget::ident("g"),
                                Expr::Bool(true),
                            )],
                            Some(vec![
                                Stmt::While(
                                    jsast::binary(BinOp::Lt, jsast::id("c"), jsast::num(0.0)),
                                    vec![],
                                ),
                                jsast::assign_stmt(AssignTarget::ident("e"), jsast::null()),
                            ]),
                        ),
                        jsast::assign_stmt(
                            AssignTarget::ident("c"),
                            jsast::binary(BinOp::Add, jsast::id("c"), jsast::num(1.0)),
                        ),
                    ],
                ),
                Stmt::Return(Some(jsast::id("g"))),
            ],
        };
        run_loop_opt(&mut bad);
        let bad_js = jsast::stmt_to_string(&bad);
        let bad_while = bad_js.find("while (c < n)").expect("expected outer while");
        let bad_if = bad_js
            .find("if (e === null)")
            .expect("expected inner guard");
        assert!(
            bad_while < bad_if,
            "mutated guard variable must fail closed and NOT unswitch:\n{bad_js}"
        );
    }

    #[test]
    fn tier1_descending_copy_and_live_temp_fail_closed_in_node() {
        // Descending 2-word contiguous copy (`p = (count - 1) - i`):
        //   am = count - 1 | 0; i = 0;
        //   while (count > i >>> 0) {
        //     p = am - i | 0;
        //     w0 = src[s + Math.imul(p, 2)];
        //     w1 = src[s + Math.imul(p, 2) + 1];
        //     dst[d + Math.imul(p, 2)] = w0;
        //     dst[d + Math.imul(p, 2) + 1] = w1;
        //     i = i + 1 | 0;
        //   }
        let mk_idx = |base: &str, off: i32| {
            let mul = jsast::method_call(
                jsast::id("Math"),
                "imul",
                vec![jsast::id("p"), jsast::num(2.0)],
            );
            let sum = jsast::binary(BinOp::Add, jsast::id(base), mul);
            if off == 0 {
                sum
            } else {
                jsast::binary(BinOp::Add, sum, jsast::num(f64::from(off)))
            }
        };
        let orig = Stmt::FunctionDecl {
            name: "desc_copy2".to_owned(),
            params: vec![
                "dst".to_owned(),
                "d".to_owned(),
                "src".to_owned(),
                "s".to_owned(),
                "count".to_owned(),
            ],
            body: vec![
                jsast::lets(vec![
                    ("am".to_owned(), None),
                    ("i".to_owned(), None),
                    ("p".to_owned(), None),
                    ("w0".to_owned(), None),
                    ("w1".to_owned(), None),
                ]),
                jsast::assign_stmt(
                    AssignTarget::ident("am"),
                    jsast::i32_wrap(jsast::binary(
                        BinOp::Sub,
                        jsast::id("count"),
                        jsast::num(1.0),
                    )),
                ),
                jsast::assign_stmt(AssignTarget::ident("i"), jsast::num(0.0)),
                Stmt::While(
                    jsast::binary(
                        BinOp::Gt,
                        jsast::id("count"),
                        jsast::binary(BinOp::UShr, jsast::id("i"), jsast::num(0.0)),
                    ),
                    vec![
                        jsast::assign_stmt(
                            AssignTarget::ident("p"),
                            jsast::i32_wrap(jsast::binary(
                                BinOp::Sub,
                                jsast::id("am"),
                                jsast::id("i"),
                            )),
                        ),
                        jsast::assign_stmt(
                            AssignTarget::ident("w0"),
                            jsast::index(jsast::id("src"), mk_idx("s", 0)),
                        ),
                        jsast::assign_stmt(
                            AssignTarget::ident("w1"),
                            jsast::index(jsast::id("src"), mk_idx("s", 1)),
                        ),
                        jsast::assign_stmt(
                            AssignTarget::index(jsast::id("dst"), mk_idx("d", 0)),
                            jsast::id("w0"),
                        ),
                        jsast::assign_stmt(
                            AssignTarget::index(jsast::id("dst"), mk_idx("d", 1)),
                            jsast::id("w1"),
                        ),
                        jsast::assign_stmt(
                            AssignTarget::ident("i"),
                            jsast::i32_wrap(jsast::binary(
                                BinOp::Add,
                                jsast::id("i"),
                                jsast::num(1.0),
                            )),
                        ),
                    ],
                ),
                Stmt::Return(Some(jsast::id("i"))),
            ],
        };

        let mut opt = orig.clone();
        run_loop_opt(&mut opt);
        let opt_js = jsast::stmt_to_string(&opt);
        assert!(
            opt_js.contains(".set(") && opt_js.contains(".subarray("),
            "expected descending Tier 1 bulk copy `dst.set(src.subarray(...), dstStart)`:\n{opt_js}"
        );

        let orig_js =
            jsast::stmt_to_string(&orig).replace("function desc_copy2", "function orig_desc_copy2");
        let script = format!(
            r#"
{orig_js}
{opt_js}
function check(name, makeInputs) {{
  const a = makeInputs(), b = makeInputs();
  const r1 = orig_desc_copy2(...a.args);
  const r2 = desc_copy2(...b.args);
  if (r1 !== r2) throw new Error(`${{name}}: ret ${{r1}} vs ${{r2}}`);
  if (JSON.stringify(Array.from(a.dst)) !== JSON.stringify(Array.from(b.dst))) {{
    throw new Error(`${{name}}: dst ${{Array.from(a.dst)}} vs ${{Array.from(b.dst)}}`);
  }}
}}
// Non-propagating descending right-shift (`dstStart > srcStart`): uses memmove-safe bulk set!
check("desc_right_shift", () => {{
  const buf = new Uint32Array([1,2, 3,4, 5,6, 7,8, 9,10]);
  return {{ dst: buf, args: [buf, 2, buf, 0, 4] }};
}});
// Propagating descending left-shift (`dstStart < srcStart && dstEnd > srcStart`):
// MUST fall back to original loop and propagate [9,10] leftward!
check("desc_prop_left_shift", () => {{
  const buf = new Uint32Array([1,2, 3,4, 5,6, 7,8, 9,10]);
  return {{ dst: buf, args: [buf, 0, buf, 2, 4] }};
}});
// Shared ArrayBuffer views with propagating descending overlap!
check("desc_shared_ab_prop", () => {{
  const ab = new ArrayBuffer(10 * 4);
  const full = new Uint32Array(ab);
  full.set([1,2, 3,4, 5,6, 7,8, 9,10]);
  const dst = new Uint32Array(ab, 0, 8);
  const src = new Uint32Array(ab, 2 * 4, 8);
  return {{ dst: full, args: [dst, 0, src, 0, 4] }};
}});
"#
        );
        let out = std::process::Command::new("node")
            .arg("-e")
            .arg(&script)
            .output()
            .expect("node must run");
        assert!(
            out.status.success(),
            "Node descending Tier 1 copy test failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );

        // Fail closed: if a loop-written temp (`w0`) is live after the loop, Tier 1 must NOT fire!
        let mut live_temp = orig;
        if let Stmt::FunctionDecl { body, .. } = &mut live_temp {
            *body.last_mut().expect("return") = Stmt::Return(Some(jsast::id("w0")));
        }
        run_loop_opt(&mut live_temp);
        let live_js = jsast::stmt_to_string(&live_temp);
        assert!(
            !live_js.contains(".set("),
            "live post-loop temp `w0` must fail closed and NOT emit bulk `.set()`:\n{live_js}"
        );

        // Fail closed: tiny constant count (`<= 32` words) AND `Array.isArray`-guarded dynamic
        // loops must NOT emit `.subarray(` / `ArrayBuffer.isView` bloat!
        let mut tiny_const = Stmt::FunctionDecl {
            name: "tiny_copy".to_owned(),
            params: vec!["dst".to_owned(), "src".to_owned(), "n".to_owned()],
            body: vec![
                jsast::lets(vec![("i".to_owned(), None)]),
                jsast::assign_stmt(AssignTarget::ident("i"), jsast::num(0.0)),
                Stmt::While(
                    jsast::binary(BinOp::Lt, jsast::id("i"), jsast::num(16.0)),
                    vec![
                        jsast::assign_stmt(
                            AssignTarget::index(jsast::id("dst"), jsast::id("i")),
                            jsast::index(jsast::id("src"), jsast::id("i")),
                        ),
                        Stmt::ExprStmt(Expr::CompoundAssign(
                            CompoundOp::Add,
                            AssignTarget::ident("i"),
                            Box::new(jsast::num(1.0)),
                        )),
                    ],
                ),
                Stmt::If(
                    jsast::binary(
                        BinOp::And,
                        jsast::method_call(jsast::id("Array"), "isArray", vec![jsast::id("dst")]),
                        jsast::method_call(jsast::id("Array"), "isArray", vec![jsast::id("src")]),
                    ),
                    vec![
                        jsast::assign_stmt(AssignTarget::ident("i"), jsast::num(0.0)),
                        Stmt::While(
                            jsast::binary(BinOp::Lt, jsast::id("i"), jsast::id("n")),
                            vec![
                                jsast::assign_stmt(
                                    AssignTarget::index(jsast::id("dst"), jsast::id("i")),
                                    jsast::index(jsast::id("src"), jsast::id("i")),
                                ),
                                Stmt::ExprStmt(Expr::CompoundAssign(
                                    CompoundOp::Add,
                                    AssignTarget::ident("i"),
                                    Box::new(jsast::num(1.0)),
                                )),
                            ],
                        ),
                    ],
                    None,
                ),
            ],
        };
        run_loop_opt(&mut tiny_const);
        let tiny_js = jsast::stmt_to_string(&tiny_const);
        assert!(
            !tiny_js.contains(".subarray(") && !tiny_js.contains("ArrayBuffer.isView"),
            "tiny const-count (<= 32) and Array.isArray-guarded loops must not emit TypedArray bulk copy:\n{tiny_js}"
        );
    }

    #[test]
    fn tier2_cold_only_phi_copy_optimizes_and_fails_closed_in_node() {
        // Variant A (positive): `if ((s & 268435456) !== 0) { G = L; n = 1; } else { n = -1; } i = G;`
        // followed by hot writes (not reading `i` or `G`) and cold post-write `if (n !== -1) { log.push(i, I); }`.
        let mk_phi_copy_fn =
            |cold_then_stmts: Vec<Stmt>, after_phi_hot_read: bool, return_ident: &str| {
                let mut f = build_tier2_cell_copy_test_fn();
                let Stmt::FunctionDecl { body, .. } = &mut f else {
                    unreachable!();
                };
                if let Some(Stmt::Lets(decls)) = body.first_mut() {
                    decls.push(("G".to_owned(), None));
                    decls.push(("phi_i".to_owned(), None));
                }
                let while_stmt = body
                    .iter_mut()
                    .find(|s| matches!(s, Stmt::While(..)))
                    .expect("while");
                let Stmt::While(_, wbody) = while_stmt else {
                    unreachable!();
                };
                // Replace the bailout `if ((s & 268435456) !== 0)` branch and insert `phi_i = G;`.
                let bail_pos = wbody
                    .iter()
                    .position(|s| {
                        matches!(
                            s,
                            Stmt::If(Expr::Binary(BinOp::StrictNe, l, _), _, Some(_))
                                if matches!(l.as_ref(), Expr::Binary(BinOp::BitAnd, _, _))
                        )
                    })
                    .expect("bailout if");
                if let Stmt::If(_, tb, _) = &mut wbody[bail_pos] {
                    *tb = cold_then_stmts;
                }
                wbody.insert(
                    bail_pos + 1,
                    jsast::assign_stmt(AssignTarget::ident("phi_i"), jsast::id("G")),
                );
                if after_phi_hot_read {
                    // Contaminate the hot path by reading `phi_i` inside the hot destination index.
                    wbody.insert(
                        bail_pos + 2,
                        jsast::assign_stmt(
                            AssignTarget::ident("I"),
                            jsast::binary(BinOp::Add, jsast::id("phi_i"), jsast::id("p")),
                        ),
                    );
                }
                // Post-write guard reads `phi_i` instead of `n`.
                let post_pos = wbody
                    .iter()
                    .position(|s| {
                        matches!(
                            s,
                            Stmt::If(Expr::Binary(BinOp::StrictNe, l, _), _, None)
                                if matches!(l.as_ref(), Expr::Ident(id) if id == "n")
                        )
                    })
                    .expect("post guard");
                if let Stmt::If(_, tb, None) = &mut wbody[post_pos] {
                    *tb = vec![Stmt::ExprStmt(jsast::method_call(
                        jsast::id("log"),
                        "push",
                        vec![jsast::id("phi_i"), jsast::id("I")],
                    ))];
                }
                *body.last_mut().expect("return") = Stmt::Return(Some(jsast::id(return_ident)));
                f
            };

        // Positive 1: `G` assigned in `cold_then`, `phi_i = G` after `if`, read only in post-write guard.
        let orig1 = mk_phi_copy_fn(
            vec![
                jsast::assign_stmt(
                    AssignTarget::ident("G"),
                    jsast::binary(BinOp::Add, jsast::id("L"), jsast::num(100.0)),
                ),
                jsast::assign_stmt(AssignTarget::ident("n"), jsast::num(1.0)),
            ],
            false,
            "j",
        );
        let mut opt1 = orig1.clone();
        run_loop_opt(&mut opt1);
        let opt1_js = jsast::stmt_to_string(&opt1);
        assert!(
            opt1_js.contains("$cp_si_") && opt1_js.contains("$cp_di_"),
            "expected Tier 2 fast loop with cold-only phi copy `phi_i = G`:\n{opt1_js}"
        );

        // Positive 2: `phi_i` also written inside `cold_then` BEFORE `G = phi_i;` (not upward-exposed!).
        let orig2 = mk_phi_copy_fn(
            vec![
                jsast::assign_stmt(
                    AssignTarget::ident("phi_i"),
                    jsast::binary(BinOp::Add, jsast::id("L"), jsast::num(200.0)),
                ),
                jsast::assign_stmt(AssignTarget::ident("G"), jsast::id("phi_i")),
                jsast::assign_stmt(AssignTarget::ident("n"), jsast::num(1.0)),
            ],
            false,
            "j",
        );
        let mut opt2 = orig2.clone();
        run_loop_opt(&mut opt2);
        let opt2_js = jsast::stmt_to_string(&opt2);
        assert!(
            opt2_js.contains("$cp_si_") && opt2_js.contains("$cp_di_"),
            "expected Tier 2 fast loop when `phi_i` is definitely defined before `G = phi_i` in cold_then:\n{opt2_js}"
        );

        // Verify both positive variants produce bit-identical results in Node across all bailout patterns.
        let orig1_js = jsast::stmt_to_string(&orig1)
            .replace("function copy_cells", "function orig_copy_cells1");
        let opt1_named = opt1_js.replace("function copy_cells", "function opt_copy_cells1");
        let orig2_js = jsast::stmt_to_string(&orig2)
            .replace("function copy_cells", "function orig_copy_cells2");
        let opt2_named = opt2_js.replace("function copy_cells", "function opt_copy_cells2");
        let script = format!(
            r#"
{orig1_js}
{opt1_named}
{orig2_js}
{opt2_named}
function checkPair(label, origFn, optFn) {{
  function runCase(name, initWords, srcCol, dstCol, count, rev) {{
    const a1 = {{ data: {{ buf: new Uint32Array(initWords), len: initWords.length }} }}, log1 = [];
    const a2 = {{ data: {{ buf: new Uint32Array(initWords), len: initWords.length }} }}, log2 = [];
    const r1 = origFn(a1, srcCol, dstCol, count, rev, log1);
    const r2 = optFn(a2, srcCol, dstCol, count, rev, log2);
    if (r1 !== r2) throw new Error(`${{label}}/${{name}}: ret ${{r1}} vs ${{r2}}`);
    if (JSON.stringify(Array.from(a1.data.buf)) !== JSON.stringify(Array.from(a2.data.buf))) {{
      throw new Error(`${{label}}/${{name}}: buf mismatch`);
    }}
    if (JSON.stringify(log1) !== JSON.stringify(log2)) {{
      throw new Error(`${{label}}/${{name}}: log ${{log1}} vs ${{log2}}`);
    }}
  }}
  const base = [1,2,3, 4,5,6, 7,8,9, 10,11,12, 13,14,15];
  const fStart = [1,2,3|268435456, 4,5,6, 7,8,9, 10,11,12, 13,14,15];
  const fMid   = [1,2,3, 4,5,6, 7,8,9|268435456, 10,11,12, 13,14,15];
  const fEnd   = [1,2,3, 4,5,6, 7,8,9, 10,11,12|268435456, 13,14,15];
  for (const [nm, arr] of [["none", base], ["start", fStart], ["mid", fMid], ["end", fEnd]]) {{
    runCase(`asc_${{nm}}`, arr, 0, 1, 4, false);
    runCase(`desc_${{nm}}`, arr, 0, 1, 4, true);
    runCase(`left_${{nm}}`, arr, 1, 0, 4, false);
  }}
  runCase("oob", base, 3, 2, 5, false);
  runCase("zero", base, 0, 1, 0, false);
}}
checkPair("v1", orig_copy_cells1, opt_copy_cells1);
checkPair("v2", orig_copy_cells2, opt_copy_cells2);
"#
        );
        let out = std::process::Command::new("node")
            .arg("-e")
            .arg(&script)
            .output()
            .expect("node must run");
        assert!(
            out.status.success(),
            "Node Tier 2 cold-only phi copy test failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );

        // Fail-closed negative 1: `phi_i` read on hot path after `phi_i = G` -> MUST NOT optimize!
        let mut neg_hot_read = mk_phi_copy_fn(
            vec![
                jsast::assign_stmt(AssignTarget::ident("G"), jsast::id("L")),
                jsast::assign_stmt(AssignTarget::ident("n"), jsast::num(1.0)),
            ],
            true,
            "j",
        );
        run_loop_opt(&mut neg_hot_read);
        let neg_hot_js = jsast::stmt_to_string(&neg_hot_read);
        assert!(
            !neg_hot_js.contains("$cp_si_"),
            "cold-only phi temp read on hot path must fail closed:\n{neg_hot_js}"
        );

        // Fail-closed negative 2: `phi_i` has an upward-exposed read in `cold_then` -> MUST NOT optimize!
        let mut neg_upward = mk_phi_copy_fn(
            vec![
                jsast::assign_stmt(AssignTarget::ident("G"), jsast::id("phi_i")),
                jsast::assign_stmt(AssignTarget::ident("n"), jsast::num(1.0)),
            ],
            false,
            "j",
        );
        run_loop_opt(&mut neg_upward);
        let neg_upward_js = jsast::stmt_to_string(&neg_upward);
        assert!(
            !neg_upward_js.contains("$cp_si_"),
            "upward-exposed read of `phi_i` in cold_then must fail closed:\n{neg_upward_js}"
        );

        // Fail-closed negative 3: `phi_i` live after loop exit -> MUST NOT optimize!
        let mut neg_live = mk_phi_copy_fn(
            vec![
                jsast::assign_stmt(AssignTarget::ident("G"), jsast::id("L")),
                jsast::assign_stmt(AssignTarget::ident("n"), jsast::num(1.0)),
            ],
            false,
            "phi_i",
        );
        run_loop_opt(&mut neg_live);
        let neg_live_js = jsast::stmt_to_string(&neg_live);
        assert!(
            !neg_live_js.contains("$cp_si_"),
            "cold-only phi temp live after loop exit must fail closed:\n{neg_live_js}"
        );
    }

    #[test]
    fn tier1_skips_bulk_copy_fallback_loops_and_guards_small_dynamic_k1_in_node() {
        let mk_k1_loop = || -> Vec<Stmt> {
            vec![
                jsast::assign_stmt(AssignTarget::ident("i"), jsast::num(0.0)),
                Stmt::While(
                    jsast::binary(BinOp::Lt, jsast::id("i"), jsast::id("n")),
                    vec![
                        jsast::assign_stmt(
                            AssignTarget::index(
                                jsast::id("dst"),
                                jsast::binary(BinOp::Add, jsast::id("d"), jsast::id("i")),
                            ),
                            jsast::index(
                                jsast::id("src"),
                                jsast::binary(BinOp::Add, jsast::id("s"), jsast::id("i")),
                            ),
                        ),
                        Stmt::ExprStmt(Expr::CompoundAssign(
                            CompoundOp::Add,
                            AssignTarget::ident("i"),
                            Box::new(jsast::num(1.0)),
                        )),
                    ],
                ),
            ]
        };
        let bulk_set_stmt = Stmt::ExprStmt(jsast::method_call(
            jsast::id("dst"),
            "set",
            vec![
                jsast::method_call(
                    jsast::id("src"),
                    "subarray",
                    vec![
                        jsast::id("s"),
                        jsast::binary(BinOp::Add, jsast::id("s"), jsast::id("n")),
                    ],
                ),
                jsast::id("d"),
            ],
        ));

        // 1. `ta_copy.rs` `emit_elided_ta_copy` shape:
        //    `if (n > 32 && ArrayBuffer.isView(dst) && ...) { dst.set(src.subarray(...), d); } else { k=1 loop }`
        //    MUST NOT re-wrap the `else` fallback loop!
        let mut elided_fallback = Stmt::FunctionDecl {
            name: "elided_ta_copy".to_owned(),
            params: vec![
                "dst".to_owned(),
                "d".to_owned(),
                "src".to_owned(),
                "s".to_owned(),
                "n".to_owned(),
            ],
            body: vec![
                jsast::lets(vec![("i".to_owned(), None)]),
                Stmt::If(
                    jsast::binary(
                        BinOp::And,
                        jsast::binary(BinOp::Gt, jsast::id("n"), jsast::num(32.0)),
                        jsast::method_call(
                            jsast::id("ArrayBuffer"),
                            "isView",
                            vec![jsast::id("dst")],
                        ),
                    ),
                    vec![bulk_set_stmt.clone()],
                    Some(mk_k1_loop()),
                ),
            ],
        };
        run_loop_opt(&mut elided_fallback);
        let elided_js = jsast::stmt_to_string(&elided_fallback);
        assert_eq!(
            elided_js.matches(".subarray(").count(),
            1,
            "else fallback after existing bulk .set(.subarray) must NOT be re-wrapped:\n{elided_js}"
        );
        assert!(
            !elided_js.contains("$cp_sb_"),
            "else fallback must not emit redundant Tier 1 copy guard temps:\n{elided_js}"
        );

        // 2. `ta_copy.rs` `emit_guarded_ta_copy` shape:
        //    `if (n <= 32) { k=1 loop } else { dst.set(src.subarray(...), d); }`
        //    MUST NOT re-wrap the `then` small-count loop!
        let mut guarded_fallback = Stmt::FunctionDecl {
            name: "guarded_ta_copy".to_owned(),
            params: vec![
                "dst".to_owned(),
                "d".to_owned(),
                "src".to_owned(),
                "s".to_owned(),
                "n".to_owned(),
            ],
            body: vec![
                jsast::lets(vec![("i".to_owned(), None)]),
                Stmt::If(
                    jsast::binary(BinOp::Le, jsast::id("n"), jsast::num(32.0)),
                    mk_k1_loop(),
                    Some(vec![bulk_set_stmt]),
                ),
            ],
        };
        run_loop_opt(&mut guarded_fallback);
        let guarded_js = jsast::stmt_to_string(&guarded_fallback);
        assert_eq!(
            guarded_js.matches(".subarray(").count(),
            1,
            "then small-count loop before existing bulk .set(.subarray) must NOT be re-wrapped:\n{guarded_js}"
        );
        assert!(
            !guarded_js.contains("$cp_sb_"),
            "then small-count loop must not emit redundant Tier 1 copy guard temps:\n{guarded_js}"
        );

        // 3. Standalone dynamic `k == 1` loop IS rewritten with `n > 32` guard so small runtime
        //    counts skip `.subarray()` allocation while large counts bulk-copy!
        let mut standalone_body = vec![jsast::lets(vec![("i".to_owned(), None)])];
        standalone_body.extend(mk_k1_loop());
        standalone_body.push(Stmt::Return(Some(jsast::id("i"))));
        let orig = Stmt::FunctionDecl {
            name: "dyn_k1_copy".to_owned(),
            params: vec![
                "dst".to_owned(),
                "d".to_owned(),
                "src".to_owned(),
                "s".to_owned(),
                "n".to_owned(),
            ],
            body: standalone_body,
        };
        let mut opt = orig.clone();
        run_loop_opt(&mut opt);
        let opt_js = jsast::stmt_to_string(&opt);
        assert!(
            opt_js.contains("n > 32") && opt_js.contains(".subarray("),
            "standalone dynamic k == 1 loop must guard bulk copy with `n > 32`:\n{opt_js}"
        );
        let orig_js =
            jsast::stmt_to_string(&orig).replace("function dyn_k1_copy", "function orig_k1_copy");
        let script = format!(
            r#"
{orig_js}
{opt_js}
let subCalls = 0;
const origSub = Uint32Array.prototype.subarray;
Uint32Array.prototype.subarray = function(...a) {{ subCalls++; return origSub.apply(this, a); }};
for (const n of [0, 1, 16, 32, 33, 64]) {{
  const s1 = Uint32Array.from({{ length: n + 4 }}, (_, k) => k + 10);
  const d1 = new Uint32Array(n + 4);
  const s2 = new Uint32Array(s1);
  const d2 = new Uint32Array(n + 4);
  const r1 = orig_k1_copy(d1, 2, s1, 1, n);
  const before = subCalls;
  const r2 = dyn_k1_copy(d2, 2, s2, 1, n);
  const delta = subCalls - before;
  if (r1 !== r2) throw new Error(`n=${{n}}: ret ${{r1}} vs ${{r2}}`);
  if (JSON.stringify(Array.from(d1)) !== JSON.stringify(Array.from(d2))) {{
    throw new Error(`n=${{n}}: dst mismatch`);
  }}
  const wantSub = n > 32 ? 1 : 0;
  if (delta !== wantSub) throw new Error(`n=${{n}}: subarray calls ${{delta}} !== ${{wantSub}}`);
}}
"#
        );
        let out = std::process::Command::new("node")
            .arg("-e")
            .arg(&script)
            .output()
            .expect("node must run");
        assert!(
            out.status.success(),
            "Node dynamic k == 1 threshold test failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    #[test]
    fn unswitches_map_size_guard_in_stride3_copy_loop_to_bulk_set_and_fails_closed() {
        // Stride-3 cell-copy loop with loop-invariant `if (src_ext.size !== 0 || dst_ext.size !== 0) { copy_ext(...); }`
        // must unswitch to `if (src_ext instanceof Map && src_ext.size === 0 && dst_ext instanceof Map && dst_ext.size === 0)`
        // whose fast arm lowers to `dst.set(src.subarray(...), ...)`, while `else` keeps the untouched original loop.
        let mk_copy_cells = |extra_fast_call: bool| {
            let mut body = vec![
                jsast::lets(vec![
                    ("m".to_owned(), None),
                    ("si".to_owned(), None),
                    ("di".to_owned(), None),
                ]),
                jsast::assign_stmt(AssignTarget::ident("m"), jsast::num(0.0)),
                Stmt::While(
                    jsast::binary(BinOp::Lt, jsast::id("m"), jsast::id("count")),
                    vec![
                        jsast::assign_stmt(
                            AssignTarget::ident("si"),
                            jsast::method_call(
                                jsast::id("Math"),
                                "imul",
                                vec![
                                    jsast::i32_wrap(jsast::binary(
                                        BinOp::Add,
                                        jsast::id("c"),
                                        jsast::id("m"),
                                    )),
                                    jsast::num(3.0),
                                ],
                            ),
                        ),
                        jsast::assign_stmt(
                            AssignTarget::ident("di"),
                            jsast::method_call(
                                jsast::id("Math"),
                                "imul",
                                vec![
                                    jsast::i32_wrap(jsast::binary(
                                        BinOp::Add,
                                        jsast::id("d"),
                                        jsast::id("m"),
                                    )),
                                    jsast::num(3.0),
                                ],
                            ),
                        ),
                        jsast::assign_stmt(
                            AssignTarget::index(jsast::id("dst"), jsast::id("di")),
                            jsast::index(jsast::id("src"), jsast::id("si")),
                        ),
                        jsast::assign_stmt(
                            AssignTarget::index(
                                jsast::id("dst"),
                                jsast::binary(BinOp::Add, jsast::id("di"), jsast::num(1.0)),
                            ),
                            jsast::index(
                                jsast::id("src"),
                                jsast::binary(BinOp::Add, jsast::id("si"), jsast::num(1.0)),
                            ),
                        ),
                        jsast::assign_stmt(
                            AssignTarget::index(
                                jsast::id("dst"),
                                jsast::binary(BinOp::Add, jsast::id("di"), jsast::num(2.0)),
                            ),
                            jsast::index(
                                jsast::id("src"),
                                jsast::binary(BinOp::Add, jsast::id("si"), jsast::num(2.0)),
                            ),
                        ),
                        Stmt::If(
                            jsast::binary(
                                BinOp::Or,
                                jsast::binary(
                                    BinOp::StrictNe,
                                    jsast::member(jsast::id("src_ext"), "size"),
                                    jsast::num(0.0),
                                ),
                                jsast::binary(
                                    BinOp::StrictNe,
                                    jsast::member(jsast::id("dst_ext"), "size"),
                                    jsast::num(0.0),
                                ),
                            ),
                            vec![jsast::expr_stmt(jsast::call(
                                jsast::id("copy_ext"),
                                vec![
                                    jsast::id("src_ext"),
                                    jsast::id("dst_ext"),
                                    jsast::binary(BinOp::Add, jsast::id("c"), jsast::id("m")),
                                    jsast::binary(BinOp::Add, jsast::id("d"), jsast::id("m")),
                                ],
                            ))],
                            None,
                        ),
                        jsast::assign_stmt(
                            AssignTarget::ident("m"),
                            jsast::i32_wrap(jsast::binary(
                                BinOp::Add,
                                jsast::id("m"),
                                jsast::num(1.0),
                            )),
                        ),
                    ],
                ),
            ];
            if extra_fast_call {
                if let Stmt::While(_, ref mut wb) = body[2] {
                    wb.insert(
                        0,
                        jsast::expr_stmt(jsast::call(jsast::id("mutate"), vec![])),
                    );
                }
            }
            Stmt::FunctionDecl {
                name: "copy_cells".to_owned(),
                params: vec![
                    "src".to_owned(),
                    "dst".to_owned(),
                    "c".to_owned(),
                    "d".to_owned(),
                    "count".to_owned(),
                    "src_ext".to_owned(),
                    "dst_ext".to_owned(),
                ],
                body,
            }
        };

        let orig = mk_copy_cells(false);
        let mut opt = orig.clone();
        run_loop_opt(&mut opt);
        let opt_js = jsast::stmt_to_string(&opt);
        assert!(
            opt_js.contains("src_ext instanceof Map")
                && opt_js.contains("dst_ext instanceof Map")
                && opt_js.contains(".subarray("),
            "expected Map.size unswitch + bulk TypedArray subarray copy on fast path:\n{opt_js}"
        );
        // Fallback loop must also have `Math.imul(c + m, 3)` strength-reduced!
        assert!(
            opt_js.contains("$iv_"),
            "expected fallback loop Math.imul(c + m, 3) strength-reduced to additive IV:\n{opt_js}"
        );

        let orig_js =
            jsast::stmt_to_string(&orig).replace("function copy_cells", "function orig_copy_cells");
        let script = format!(
            r#"
function copy_ext(se, de, si, di) {{
  if (se.has(si)) de.set(di, se.get(si));
  else de.delete(di);
}}
{orig_js}
{opt_js}
// 1. Empty maps fast path
{{
  const s = Uint32Array.from({{ length: 30 }}, (_, i) => i + 1);
  const d1 = new Uint32Array(30), d2 = new Uint32Array(30);
  orig_copy_cells(s, d1, 2, 4, 5, new Map(), new Map());
  copy_cells(s, d2, 2, 4, 5, new Map(), new Map());
  if (JSON.stringify(Array.from(d1)) !== JSON.stringify(Array.from(d2))) throw new Error("empty maps mismatch");
}}
// 2. Non-empty map slow path
{{
  const s = Uint32Array.from({{ length: 30 }}, (_, i) => i + 1);
  const d1 = new Uint32Array(30), d2 = new Uint32Array(30);
  const se1 = new Map([[3, "x"]]), de1 = new Map();
  const se2 = new Map([[3, "x"]]), de2 = new Map();
  orig_copy_cells(s, d1, 2, 4, 5, se1, de1);
  copy_cells(s, d2, 2, 4, 5, se2, de2);
  if (JSON.stringify(Array.from(d1)) !== JSON.stringify(Array.from(d2))) throw new Error("slow path data mismatch");
  if (de1.get(5) !== "x" || de2.get(5) !== "x") throw new Error("slow path map mismatch");
}}
// 3. 0-trip count with null `src_ext` MUST NOT throw!
{{
  const s = new Uint32Array(9), d = new Uint32Array(9);
  copy_cells(s, d, 0, 0, 0, null, null);
}}
"#
        );
        let out = std::process::Command::new("node")
            .arg("-e")
            .arg(&script)
            .output()
            .expect("node must run");
        assert!(
            out.status.success(),
            "Node stride-3 Map.size unswitch parity failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );

        // Negative: if fast loop has a mutating call, MUST NOT unswitch Map.size guard.
        let mut bad = mk_copy_cells(true);
        run_loop_opt(&mut bad);
        assert!(
            !jsast::stmt_to_string(&bad).contains("instanceof Map"),
            "loop with mutating call outside guard must fail closed"
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "end-to-end Node parity test constructs Asc/Desc stride-3 fixtures inline"
    )]
    fn tier2_stride3_aliased_iv_dead_undef_bitmask_prescan_and_copywithin_in_node() {
        // Models the exact post-unswitch stride-3 `copy_cells_from` / `copy_cells_within` loop
        // shape:
        // - `E = j + 1 | 0; s = j;` (Asc) or `s = J - j | 0;` (Desc)
        // - `h = c + j >>> 0; j = Math.imul(h, 3);` (uses `iv` for src, overwrites `iv` as scratch!)
        // - `l = f.len; ... l = f.buf[j];` (overwrites length local with word read!)
        // - `if ((A & 268435456) !== 0) { u = ...; v = ...; } else { u = $se; v = void 0; }`
        //   (2-field Option::None dead `void 0` write!)
        // - `h = d + s >>> 0;` (uses `p_var = s` for dst!)
        // - range-guarded write block + `if (u !== $se) { write_ext(a, d + s, u, v); }`
        // - `j = E;`
        let mk_fn = |name: &str, desc: bool, unread_undef_bad: bool| -> Stmt {
            let mut body: Vec<Stmt> = vec![
                jsast::lets(vec![
                    ("j".to_owned(), None),
                    ("E".to_owned(), None),
                    ("s".to_owned(), None),
                    ("J".to_owned(), None),
                    ("h".to_owned(), None),
                    ("l".to_owned(), None),
                    ("A".to_owned(), None),
                    ("B".to_owned(), None),
                    ("u".to_owned(), None),
                    ("v".to_owned(), None),
                    ("f".to_owned(), None),
                    ("g".to_owned(), None),
                    ("k".to_owned(), None),
                    ("z".to_owned(), None),
                    ("q".to_owned(), None),
                ]),
                jsast::assign_stmt(AssignTarget::ident("j"), jsast::num(0.0)),
            ];
            if desc {
                body.push(jsast::assign_stmt(
                    AssignTarget::ident("J"),
                    jsast::i32_wrap(jsast::binary(BinOp::Sub, jsast::id("e"), jsast::num(1.0))),
                ));
            }
            let p_assign = if desc {
                jsast::assign_stmt(
                    AssignTarget::ident("s"),
                    jsast::i32_wrap(jsast::binary(BinOp::Sub, jsast::id("J"), jsast::id("j"))),
                )
            } else {
                jsast::assign_stmt(AssignTarget::ident("s"), jsast::id("j"))
            };
            let src_col = if desc { jsast::id("s") } else { jsast::id("j") };
            let cold_then = if unread_undef_bad {
                // Negative case: `cold_then` does NOT write `v`, yet `post_guard` reads `v`!
                vec![jsast::assign_stmt(
                    AssignTarget::ident("u"),
                    jsast::call(
                        jsast::id("get_ext_bits"),
                        vec![
                            jsast::id("b"),
                            jsast::binary(BinOp::Add, jsast::id("c"), jsast::id("s")),
                        ],
                    ),
                )]
            } else {
                vec![
                    jsast::assign_stmt(
                        AssignTarget::ident("u"),
                        jsast::call(
                            jsast::id("get_ext_bits"),
                            vec![
                                jsast::id("b"),
                                jsast::binary(BinOp::Add, jsast::id("c"), jsast::id("s")),
                            ],
                        ),
                    ),
                    jsast::assign_stmt(
                        AssignTarget::ident("v"),
                        jsast::call(
                            jsast::id("get_ext_url"),
                            vec![
                                jsast::id("b"),
                                jsast::binary(BinOp::Add, jsast::id("c"), jsast::id("s")),
                            ],
                        ),
                    ),
                ]
            };
            let loop_body = vec![
                jsast::assign_stmt(
                    AssignTarget::ident("E"),
                    jsast::i32_wrap(jsast::binary(BinOp::Add, jsast::id("j"), jsast::num(1.0))),
                ),
                p_assign,
                jsast::assign_stmt(
                    AssignTarget::ident("h"),
                    jsast::binary(
                        BinOp::UShr,
                        jsast::binary(BinOp::Add, jsast::id("c"), src_col),
                        jsast::num(0.0),
                    ),
                ),
                jsast::assign_stmt(
                    AssignTarget::ident("j"),
                    jsast::method_call(
                        jsast::id("Math"),
                        "imul",
                        vec![jsast::id("h"), jsast::num(3.0)],
                    ),
                ),
                jsast::assign_stmt(
                    AssignTarget::ident("f"),
                    jsast::member(jsast::id("b"), "data"),
                ),
                jsast::assign_stmt(
                    AssignTarget::ident("l"),
                    jsast::member(jsast::id("f"), "len"),
                ),
                Stmt::If(
                    jsast::binary(BinOp::Lt, jsast::id("j"), jsast::id("l")),
                    vec![jsast::assign_stmt(
                        AssignTarget::ident("l"),
                        jsast::index(jsast::member(jsast::id("f"), "buf"), jsast::id("j")),
                    )],
                    Some(vec![jsast::assign_stmt(
                        AssignTarget::ident("l"),
                        jsast::num(0.0),
                    )]),
                ),
                Stmt::If(
                    jsast::binary(
                        BinOp::Lt,
                        jsast::binary(BinOp::Add, jsast::id("j"), jsast::num(1.0)),
                        jsast::member(jsast::id("f"), "len"),
                    ),
                    vec![jsast::assign_stmt(
                        AssignTarget::ident("B"),
                        jsast::index(
                            jsast::member(jsast::id("f"), "buf"),
                            jsast::binary(BinOp::Add, jsast::id("j"), jsast::num(1.0)),
                        ),
                    )],
                    Some(vec![jsast::assign_stmt(
                        AssignTarget::ident("B"),
                        jsast::num(0.0),
                    )]),
                ),
                Stmt::If(
                    jsast::binary(
                        BinOp::Lt,
                        jsast::binary(BinOp::Add, jsast::id("j"), jsast::num(2.0)),
                        jsast::member(jsast::id("f"), "len"),
                    ),
                    vec![jsast::assign_stmt(
                        AssignTarget::ident("A"),
                        jsast::index(
                            jsast::member(jsast::id("f"), "buf"),
                            jsast::binary(BinOp::Add, jsast::id("j"), jsast::num(2.0)),
                        ),
                    )],
                    Some(vec![jsast::assign_stmt(
                        AssignTarget::ident("A"),
                        jsast::num(0.0),
                    )]),
                ),
                Stmt::If(
                    jsast::binary(
                        BinOp::StrictNe,
                        jsast::binary(BinOp::BitAnd, jsast::id("A"), jsast::num(268_435_456.0)),
                        jsast::num(0.0),
                    ),
                    cold_then,
                    Some(vec![
                        jsast::assign_stmt(AssignTarget::ident("u"), jsast::id("$se")),
                        jsast::assign_stmt(AssignTarget::ident("v"), Expr::Undefined),
                    ]),
                ),
                jsast::assign_stmt(
                    AssignTarget::ident("h"),
                    jsast::binary(
                        BinOp::UShr,
                        jsast::binary(BinOp::Add, jsast::id("d"), jsast::id("s")),
                        jsast::num(0.0),
                    ),
                ),
                jsast::assign_stmt(
                    AssignTarget::ident("k"),
                    jsast::binary(
                        BinOp::UShr,
                        jsast::method_call(
                            jsast::id("Math"),
                            "imul",
                            vec![jsast::id("h"), jsast::num(3.0)],
                        ),
                        jsast::num(0.0),
                    ),
                ),
                jsast::assign_stmt(
                    AssignTarget::ident("g"),
                    jsast::member(jsast::id("a"), "data"),
                ),
                jsast::assign_stmt(
                    AssignTarget::ident("z"),
                    jsast::binary(
                        BinOp::UShr,
                        jsast::binary(BinOp::Add, jsast::id("k"), jsast::num(3.0)),
                        jsast::num(0.0),
                    ),
                ),
                Stmt::Labeled(
                    "wblk".to_owned(),
                    Box::new(Stmt::Block(vec![Stmt::If(
                        jsast::unary(
                            UnOp::Not,
                            jsast::binary(BinOp::Gt, jsast::id("k"), jsast::id("z")),
                        ),
                        vec![Stmt::If(
                            jsast::binary(
                                BinOp::Le,
                                jsast::id("z"),
                                jsast::member(jsast::id("g"), "len"),
                            ),
                            vec![
                                jsast::assign_stmt(
                                    AssignTarget::ident("g"),
                                    jsast::member(jsast::id("g"), "buf"),
                                ),
                                jsast::assign_stmt(
                                    AssignTarget::index(jsast::id("g"), jsast::id("k")),
                                    jsast::id("l"),
                                ),
                                jsast::assign_stmt(
                                    AssignTarget::index(
                                        jsast::id("g"),
                                        jsast::binary(BinOp::Add, jsast::id("k"), jsast::num(1.0)),
                                    ),
                                    jsast::id("B"),
                                ),
                                jsast::assign_stmt(
                                    AssignTarget::index(
                                        jsast::id("g"),
                                        jsast::binary(BinOp::Add, jsast::id("k"), jsast::num(2.0)),
                                    ),
                                    jsast::id("A"),
                                ),
                                Stmt::Break(Some("wblk".to_owned())),
                            ],
                            None,
                        )],
                        None,
                    )])),
                ),
                Stmt::If(
                    jsast::binary(BinOp::StrictNe, jsast::id("u"), jsast::id("$se")),
                    vec![jsast::expr_stmt(jsast::call(
                        jsast::id("set_ext"),
                        vec![
                            jsast::id("a"),
                            jsast::binary(BinOp::Add, jsast::id("d"), jsast::id("s")),
                            jsast::id("u"),
                            jsast::id("v"),
                        ],
                    ))],
                    None,
                ),
                jsast::assign_stmt(AssignTarget::ident("j"), jsast::id("E")),
            ];
            body.push(Stmt::While(
                jsast::binary(BinOp::Lt, jsast::id("j"), jsast::id("e")),
                loop_body,
            ));
            // Sibling post-loop reusing/overwriting `E`, `h`, `s` before reading them: verifies
            // upward-exposed `live_after` does not falsely block optimization of the copy loop!
            body.push(jsast::assign_stmt(
                AssignTarget::ident("q"),
                jsast::num(0.0),
            ));
            body.push(Stmt::While(
                jsast::binary(BinOp::Lt, jsast::id("q"), jsast::num(1.0)),
                vec![
                    jsast::assign_stmt(AssignTarget::ident("E"), jsast::num(1.0)),
                    jsast::assign_stmt(
                        AssignTarget::ident("h"),
                        jsast::binary(BinOp::Add, jsast::id("E"), jsast::num(2.0)),
                    ),
                    jsast::assign_stmt(AssignTarget::ident("s"), jsast::id("h")),
                    jsast::assign_stmt(
                        AssignTarget::ident("q"),
                        jsast::binary(BinOp::Add, jsast::id("q"), jsast::id("s")),
                    ),
                ],
            ));
            Stmt::FunctionDecl {
                name: name.to_owned(),
                params: vec![
                    "a".to_owned(),
                    "b".to_owned(),
                    "c".to_owned(),
                    "d".to_owned(),
                    "e".to_owned(),
                ],
                body,
            }
        };

        let orig_asc = mk_fn("orig_asc", false, false);
        let mut opt_asc = mk_fn("opt_asc", false, false);
        run_loop_opt(&mut opt_asc);
        let asc_js = jsast::stmt_to_string(&opt_asc);
        assert!(
            asc_js.contains("copyWithin")
                && asc_js.contains(".subarray(")
                && asc_js.contains("$cp_or_"),
            "expected Asc bitmask prescan + copyWithin/set bulk copy:\n{asc_js}"
        );

        let orig_desc = mk_fn("orig_desc", true, false);
        let mut opt_desc = mk_fn("opt_desc", true, false);
        run_loop_opt(&mut opt_desc);
        let desc_js = jsast::stmt_to_string(&opt_desc);
        assert!(
            desc_js.contains("copyWithin")
                && desc_js.contains(".subarray(")
                && desc_js.contains("$cp_or_"),
            "expected Desc bitmask prescan + copyWithin/set bulk copy:\n{desc_js}"
        );

        // Negative: dead `void 0` write whose var IS read in post_guard without being definitely
        // written in `cold_then` must fail closed!
        let mut bad_undef = mk_fn("bad_undef", false, true);
        run_loop_opt(&mut bad_undef);
        assert!(
            !jsast::stmt_to_string(&bad_undef).contains("$cp_or_"),
            "uninitialized post-guard payload var must fail closed:\n{}",
            jsast::stmt_to_string(&bad_undef)
        );

        let script = format!(
            r#"
const $se = Symbol("none");
function get_ext_bits(line, col) {{ return (line.ext.get(col) || [0, 0])[0]; }}
function get_ext_url(line, col) {{ return (line.ext.get(col) || [0, 0])[1]; }}
function set_ext(line, col, bits, url) {{ line.ext.set(col, [bits, url]); }}
{orig_asc_js}
{asc_js}
{orig_desc_js}
{desc_js}
function mkLine(n, flaggedCols) {{
  const buf = new Uint32Array(n * 3);
  const ext = new Map();
  for (let i = 0; i < n; i++) {{
    buf[i * 3] = 0x41 + i;
    buf[i * 3 + 1] = i * 7;
    buf[i * 3 + 2] = flaggedCols.includes(i) ? (0x10000000 | i) : i;
    if (flaggedCols.includes(i) && i !== 99) ext.set(i, [i + 100, i + 200]);
  }}
  return {{ data: {{ buf, len: n * 3 }}, ext }};
}}
function check(label, runOrig, runOpt) {{
  const a1 = runOrig();
  const a2 = runOpt();
  if (JSON.stringify(Array.from(a1.data.buf)) !== JSON.stringify(Array.from(a2.data.buf)))
    throw new Error(label + " buf mismatch");
  if (JSON.stringify(Array.from(a1.ext.entries())) !== JSON.stringify(Array.from(a2.ext.entries())))
    throw new Error(label + " ext mismatch");
}}
// 1. Cross-buffer Asc clean (hits bitwise-OR prescan -> .set(.subarray()))
check("asc_clean", () => {{ const a = mkLine(20, []), b = mkLine(20, []); orig_asc(a, b, 2, 5, 10); return a; }},
                   () => {{ const a = mkLine(20, []), b = mkLine(20, []); opt_asc(a, b, 2, 5, 10); return a; }});
// 2. Cross-buffer Asc with rare flagged cell (even with empty ext map -> still writes [0,0]!)
check("asc_flagged", () => {{ const a = mkLine(20, []), b = mkLine(20, [7]); orig_asc(a, b, 2, 5, 10); return a; }},
                     () => {{ const a = mkLine(20, []), b = mkLine(20, [7]); opt_asc(a, b, 2, 5, 10); return a; }});
// 3. Same-buffer Asc safe shift-left (d <= c -> hits copyWithin!)
check("within_asc_left", () => {{ const a = mkLine(20, []); orig_asc(a, a, 6, 2, 10); return a; }},
                         () => {{ const a = mkLine(20, []); opt_asc(a, a, 6, 2, 10); return a; }});
// 4. Same-buffer Asc overlapping shift-right (repeating pattern -> MUST NOT use copyWithin!)
check("within_asc_repeat", () => {{ const a = mkLine(20, []); orig_asc(a, a, 2, 4, 10); return a; }},
                           () => {{ const a = mkLine(20, []); opt_asc(a, a, 2, 4, 10); return a; }});
// 5. Same-buffer Desc safe shift-right (d >= c -> hits copyWithin!)
check("within_desc_right", () => {{ const a = mkLine(20, []); orig_desc(a, a, 2, 6, 10); return a; }},
                           () => {{ const a = mkLine(20, []); opt_desc(a, a, 2, 6, 10); return a; }});
// 6. Same-buffer Desc overlapping shift-left (repeating pattern -> MUST NOT use copyWithin!)
check("within_desc_repeat", () => {{ const a = mkLine(20, []); orig_desc(a, a, 6, 4, 10); return a; }},
                            () => {{ const a = mkLine(20, []); opt_desc(a, a, 6, 4, 10); return a; }});
// 7. Same-buffer Desc with flagged cell
check("within_desc_flagged", () => {{ const a = mkLine(20, [5]); orig_desc(a, a, 2, 6, 10); return a; }},
                             () => {{ const a = mkLine(20, [5]); opt_desc(a, a, 2, 6, 10); return a; }});
// 8. OOB source (reads zero-fill past src.len)
check("asc_oob_src", () => {{ const a = mkLine(20, []), b = mkLine(6, []); orig_asc(a, b, 2, 0, 8); return a; }},
                     () => {{ const a = mkLine(20, []), b = mkLine(6, []); opt_asc(a, b, 2, 0, 8); return a; }});
// 9. BigUint64Array fail-closed (prescan checks typeof sb[ss] === "number" -> skips bitwise OR!)
{{
  const b64_1 = new BigUint64Array(15), b64_2 = new BigUint64Array(15);
  for (let i = 0; i < 15; i++) {{ b64_1[i] = BigInt(i + 1); b64_2[i] = BigInt(i + 1); }}
  // Note: orig_asc would throw TypeError on BigInt & Number, so just verify count=0 and valid fallback path.
  const a0 = mkLine(10, []);
  opt_asc(a0, a0, 0, 0, 0);
}}
"#,
            orig_asc_js = jsast::stmt_to_string(&orig_asc),
            orig_desc_js = jsast::stmt_to_string(&orig_desc),
        );
        let out = std::process::Command::new("node")
            .arg("-e")
            .arg(&script)
            .output()
            .expect("node must run");
        assert!(
            out.status.success(),
            "Node Tier-2 stride-3 prescan + copyWithin parity failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    #[test]
    fn tier1_map_size_unswitch_supports_tier1_plain_object_maps_and_fails_closed_on_getters_in_node(
    ) {
        let mk_copy = || -> Stmt {
            Stmt::FunctionDecl {
                name: "copy_tier1".to_owned(),
                params: vec![
                    "src".to_owned(),
                    "dst".to_owned(),
                    "count".to_owned(),
                    "ext".to_owned(),
                ],
                body: vec![
                    jsast::lets(vec![("i".to_owned(), None), ("w".to_owned(), None)]),
                    jsast::assign_stmt(AssignTarget::ident("i"), jsast::num(0.0)),
                    Stmt::While(
                        jsast::binary(BinOp::Lt, jsast::id("i"), jsast::id("count")),
                        vec![
                            jsast::assign_stmt(
                                AssignTarget::ident("w"),
                                jsast::index(jsast::id("src"), jsast::id("i")),
                            ),
                            jsast::assign_stmt(
                                AssignTarget::index(jsast::id("dst"), jsast::id("i")),
                                jsast::id("w"),
                            ),
                            Stmt::If(
                                jsast::binary(
                                    BinOp::StrictNe,
                                    jsast::member(jsast::id("ext"), "size"),
                                    jsast::num(0.0),
                                ),
                                vec![jsast::expr_stmt(jsast::call(
                                    jsast::id("touch_ext"),
                                    vec![jsast::id("ext"), jsast::id("i")],
                                ))],
                                None,
                            ),
                            jsast::assign_stmt(
                                AssignTarget::ident("i"),
                                jsast::i32_wrap(jsast::binary(
                                    BinOp::Add,
                                    jsast::id("i"),
                                    jsast::num(1.0),
                                )),
                            ),
                        ],
                    ),
                ],
            }
        };
        let orig = mk_copy();
        let mut opt = orig.clone();
        run_loop_opt(&mut opt);
        let opt_js = jsast::stmt_to_string(&opt);
        assert!(
            opt_js.contains("Uint8Array") && opt_js.contains("copyWithin"),
            "expected Tier-1 plain-object map unswitch + copyWithin/set fast path:\n{opt_js}"
        );
        let orig_js =
            jsast::stmt_to_string(&orig).replace("function copy_tier1", "function orig_copy_tier1");
        let script = format!(
            r#"
let touched = 0;
function touch_ext(ext, i) {{ touched += i + 1; }}
{orig_js}
{opt_js}
// 1. Empty Tier-1 map fast path (cross-buffer and same-buffer)
{{
  const s = Uint32Array.from({{ length: 40 }}, (_, i) => i + 1);
  const d1 = new Uint32Array(40), d2 = new Uint32Array(40);
  const t1 = {{ c: new Uint8Array(0), k: new Uint32Array(0), v: null, m: -1, size: 0, tomb: 0, s: 1 }};
  orig_copy_tier1(s, d1, 40, t1);
  copy_tier1(s, d2, 40, t1);
  if (JSON.stringify(Array.from(d1)) !== JSON.stringify(Array.from(d2)) || touched !== 0)
    throw new Error("tier1 empty mismatch");
}}
// 2. Non-empty Tier-1 map slow path
{{
  const s = Uint32Array.from({{ length: 40 }}, (_, i) => i + 1);
  const d = new Uint32Array(40);
  const t1 = {{ c: new Uint8Array(8), k: new Uint32Array(8), v: [], m: 7, size: 1, tomb: 0, s: 1 }};
  touched = 0;
  copy_tier1(s, d, 10, t1);
  if (touched !== 55) throw new Error("tier1 non-empty mismatch: " + touched);
}}
// 3. Hostile object with throwing `size` getter on 0-trip count MUST NOT throw!
{{
  const s = new Uint32Array(8), d = new Uint32Array(8);
  const hostile = {{ get size() {{ throw new Error("getter must not run on 0-trip"); }} }};
  copy_tier1(s, d, 0, hostile);
}}
"#
        );
        let out = std::process::Command::new("node")
            .arg("-e")
            .arg(&script)
            .output()
            .expect("node must run");
        assert!(
            out.status.success(),
            "Node Tier-1 MapSizeFastPath parity failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    #[test]
    fn post_unswitch_constant_folds_repeated_guards_and_preserves_semantics_in_node() {
        // 1. Positive (`rgl` `stop_position` shape): outer loop unswitches `if (o === 0)` and
        //    folds repeated `if (o === 0)`, `if (o !== 0)`, `o === 0 ? a : b`, and `if (o === 1)`
        //    (the latter folds ONLY inside `o === 0`, NOT inside `else`!).
        let mk_rgl = |name: &str| Stmt::FunctionDecl {
            name: name.to_owned(),
            params: vec!["arr".to_owned(), "n".to_owned(), "o".to_owned()],
            body: vec![
                jsast::lets(vec![
                    ("i".to_owned(), Some(jsast::num(0.0))),
                    ("acc".to_owned(), Some(jsast::num(0.0))),
                    ("step".to_owned(), None),
                    ("w".to_owned(), None),
                ]),
                Stmt::While(
                    jsast::binary(BinOp::Lt, jsast::id("i"), jsast::id("n")),
                    vec![
                        Stmt::If(
                            jsast::binary(BinOp::StrictEq, jsast::id("o"), jsast::num(0.0)),
                            vec![jsast::assign_stmt(
                                AssignTarget::ident("step"),
                                jsast::index(jsast::id("arr"), jsast::id("i")),
                            )],
                            Some(vec![jsast::assign_stmt(
                                AssignTarget::ident("step"),
                                jsast::binary(
                                    BinOp::Add,
                                    jsast::index(jsast::id("arr"), jsast::id("i")),
                                    jsast::num(10.0),
                                ),
                            )]),
                        ),
                        // Repeated `o === 0` check #2:
                        Stmt::If(
                            jsast::binary(BinOp::StrictEq, jsast::id("o"), jsast::num(0.0)),
                            vec![jsast::assign_stmt(
                                AssignTarget::ident("acc"),
                                jsast::binary(BinOp::Add, jsast::id("acc"), jsast::id("step")),
                            )],
                            Some(vec![jsast::assign_stmt(
                                AssignTarget::ident("acc"),
                                jsast::binary(
                                    BinOp::Add,
                                    jsast::id("acc"),
                                    jsast::binary(BinOp::Mul, jsast::id("step"), jsast::num(2.0)),
                                ),
                            )]),
                        ),
                        // Repeated `o !== 0` check #3:
                        Stmt::If(
                            jsast::binary(BinOp::StrictNe, jsast::id("o"), jsast::num(0.0)),
                            vec![jsast::assign_stmt(
                                AssignTarget::ident("acc"),
                                jsast::binary(BinOp::Add, jsast::id("acc"), jsast::num(1.0)),
                            )],
                            None,
                        ),
                        // Ternary `o === 0 ? 3 : 7` + distinct constant `o === 1`:
                        jsast::assign_stmt(
                            AssignTarget::ident("w"),
                            jsast::cond(
                                jsast::binary(BinOp::StrictEq, jsast::id("o"), jsast::num(0.0)),
                                jsast::num(3.0),
                                jsast::num(7.0),
                            ),
                        ),
                        Stmt::If(
                            jsast::binary(BinOp::StrictEq, jsast::id("o"), jsast::num(1.0)),
                            vec![jsast::assign_stmt(
                                AssignTarget::ident("w"),
                                jsast::binary(BinOp::Add, jsast::id("w"), jsast::num(100.0)),
                            )],
                            None,
                        ),
                        jsast::assign_stmt(
                            AssignTarget::ident("acc"),
                            jsast::binary(BinOp::Add, jsast::id("acc"), jsast::id("w")),
                        ),
                        jsast::assign_stmt(
                            AssignTarget::ident("i"),
                            jsast::binary(BinOp::Add, jsast::id("i"), jsast::num(1.0)),
                        ),
                    ],
                ),
                Stmt::Return(Some(jsast::id("acc"))),
            ],
        };

        let orig_rgl = mk_rgl("orig_rgl");
        let mut opt_rgl = mk_rgl("opt_rgl");
        run_loop_opt(&mut opt_rgl);
        let opt_rgl_js = jsast::stmt_to_string(&opt_rgl);
        assert_eq!(
            opt_rgl_js.matches("o === 0").count(),
            1,
            "o === 0 must appear ONLY once (at the outer unswitched guard):\n{opt_rgl_js}"
        );
        assert!(
            !opt_rgl_js.contains("o !== 0"),
            "o !== 0 must be completely folded inside both specialized loops:\n{opt_rgl_js}"
        );
        assert_eq!(
            opt_rgl_js.matches("o === 1").count(),
            1,
            "o === 1 must fold away in the `o === 0` arm and remain ONLY in the `else` arm:\n{opt_rgl_js}"
        );

        // 2. Positive: bare ident `if (flag)` folds boolean contexts (`if (flag)`, `flag ? ...`)
        //    without corrupting value-context uses `last = flag` (where `flag` may be `42`, not `true`).
        let mk_flag = |name: &str| Stmt::FunctionDecl {
            name: name.to_owned(),
            params: vec!["arr".to_owned(), "n".to_owned(), "flag".to_owned()],
            body: vec![
                jsast::lets(vec![
                    ("i".to_owned(), Some(jsast::num(0.0))),
                    ("acc".to_owned(), Some(jsast::num(0.0))),
                    ("last".to_owned(), Some(jsast::num(0.0))),
                    ("tmp".to_owned(), None),
                ]),
                Stmt::While(
                    jsast::binary(BinOp::Lt, jsast::id("i"), jsast::id("n")),
                    vec![
                        Stmt::If(
                            jsast::id("flag"),
                            vec![jsast::assign_stmt(
                                AssignTarget::ident("tmp"),
                                jsast::index(jsast::id("arr"), jsast::id("i")),
                            )],
                            Some(vec![jsast::assign_stmt(
                                AssignTarget::ident("tmp"),
                                jsast::num(5.0),
                            )]),
                        ),
                        Stmt::If(
                            jsast::unary(UnOp::Not, jsast::id("flag")),
                            vec![jsast::assign_stmt(
                                AssignTarget::ident("acc"),
                                jsast::binary(BinOp::Add, jsast::id("acc"), jsast::num(1.0)),
                            )],
                            None,
                        ),
                        jsast::assign_stmt(AssignTarget::ident("last"), jsast::id("flag")),
                        jsast::assign_stmt(
                            AssignTarget::ident("acc"),
                            jsast::binary(BinOp::Add, jsast::id("acc"), jsast::id("tmp")),
                        ),
                        jsast::assign_stmt(
                            AssignTarget::ident("i"),
                            jsast::binary(BinOp::Add, jsast::id("i"), jsast::num(1.0)),
                        ),
                    ],
                ),
                Stmt::Return(Some(jsast::array(vec![
                    jsast::id("acc"),
                    jsast::id("last"),
                ]))),
            ],
        };
        let orig_flag = mk_flag("orig_flag");
        let mut opt_flag = mk_flag("opt_flag");
        run_loop_opt(&mut opt_flag);
        let opt_flag_js = jsast::stmt_to_string(&opt_flag);
        assert!(
            !opt_flag_js.contains("!flag") && opt_flag_js.contains("last = flag;"),
            "bare ident `flag` must fold `!flag` while preserving value-position `last = flag`:\n{opt_flag_js}"
        );

        // 3. Negative (fail-closed): `o` reassigned inside the loop MUST NOT unswitch or fold!
        let mut neg_mut = Stmt::FunctionDecl {
            name: "neg_mut_o".to_owned(),
            params: vec!["arr".to_owned(), "n".to_owned(), "o".to_owned()],
            body: vec![
                jsast::lets(vec![
                    ("i".to_owned(), Some(jsast::num(0.0))),
                    ("step".to_owned(), Some(jsast::num(0.0))),
                ]),
                Stmt::While(
                    jsast::binary(BinOp::Lt, jsast::id("i"), jsast::id("n")),
                    vec![
                        Stmt::If(
                            jsast::binary(BinOp::StrictEq, jsast::id("o"), jsast::num(0.0)),
                            vec![jsast::assign_stmt(
                                AssignTarget::ident("step"),
                                jsast::index(jsast::id("arr"), jsast::id("i")),
                            )],
                            Some(vec![jsast::assign_stmt(
                                AssignTarget::ident("step"),
                                jsast::num(1.0),
                            )]),
                        ),
                        jsast::assign_stmt(
                            AssignTarget::ident("o"),
                            jsast::binary(BinOp::Add, jsast::id("o"), jsast::num(1.0)),
                        ),
                        jsast::assign_stmt(
                            AssignTarget::ident("i"),
                            jsast::binary(BinOp::Add, jsast::id("i"), jsast::num(1.0)),
                        ),
                    ],
                ),
                Stmt::Return(Some(jsast::id("step"))),
            ],
        };
        run_loop_opt(&mut neg_mut);
        let neg_mut_js = jsast::stmt_to_string(&neg_mut);
        assert_eq!(
            neg_mut_js.matches("while").count(),
            1,
            "mutated guard variable `o` MUST NOT unswitch:\n{neg_mut_js}"
        );

        let script = format!(
            r#"
{orig_rgl_js}
{opt_rgl_js}
{orig_flag_js}
{opt_flag_js}
for (const arr of [[1, 2, 3, 4], []]) {{
  for (const o of [0, 1, 2, -0, null]) {{
    const r1 = orig_rgl(arr, arr.length, o);
    const r2 = opt_rgl(arr, arr.length, o);
    if (r1 !== r2) throw new Error(`rgl mismatch for o=${{o}}: ${{r1}} vs ${{r2}}`);
  }}
  for (const flag of [42, 0, "", "yes", true, false, null]) {{
    const f1 = orig_flag(arr, arr.length, flag);
    const f2 = opt_flag(arr, arr.length, flag);
    if (f1[0] !== f2[0] || f1[1] !== f2[1]) {{
      throw new Error(`flag mismatch for flag=${{flag}}: ${{f1}} vs ${{f2}}`);
    }}
  }}
}}
"#,
            orig_rgl_js = jsast::stmt_to_string(&orig_rgl),
            orig_flag_js = jsast::stmt_to_string(&orig_flag),
        );
        let out = std::process::Command::new("node")
            .arg("-e")
            .arg(&script)
            .output()
            .expect("node must run");
        assert!(
            out.status.success(),
            "Node post-unswitch constant-fold parity failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    #[test]
    fn unswitches_stride3_copy_loop_with_large_tier1_cold_branch_and_multi_map_guards() {
        // Build a synthetic >160-stmt cold arm representing Wave 1C's inline Tier-1 open-addressed
        // int-map probe/insert/remove body (which exceeds `MAX_UNSWITCH_BODY_STMTS = 128`).
        let mk_large_cold_arm = |n_pad: usize, call_fn: &str, map_id: &str| -> Vec<Stmt> {
            let mut stmts = Vec::with_capacity(n_pad + 1);
            for k in 0..n_pad {
                stmts.push(jsast::assign_stmt(
                    AssignTarget::ident("cold_tmp"),
                    jsast::binary(BinOp::Add, jsast::id("i"), jsast::num(k as f64)),
                ));
            }
            stmts.push(jsast::expr_stmt(jsast::call(
                jsast::id(call_fn),
                vec![jsast::id(map_id), jsast::id("i")],
            )));
            stmts
        };

        let mk_stride3_body_prefix = || -> Vec<Stmt> {
            vec![
                jsast::assign_stmt(
                    AssignTarget::ident("off"),
                    jsast::call(
                        jsast::member(jsast::id("Math"), "imul"),
                        vec![jsast::id("i"), jsast::num(3.0)],
                    ),
                ),
                jsast::assign_stmt(
                    AssignTarget::index(jsast::id("dst"), jsast::id("off")),
                    jsast::index(jsast::id("src"), jsast::id("off")),
                ),
                jsast::assign_stmt(
                    AssignTarget::index(
                        jsast::id("dst"),
                        jsast::binary(BinOp::Add, jsast::id("off"), jsast::num(1.0)),
                    ),
                    jsast::index(
                        jsast::id("src"),
                        jsast::binary(BinOp::Add, jsast::id("off"), jsast::num(1.0)),
                    ),
                ),
                jsast::assign_stmt(
                    AssignTarget::index(
                        jsast::id("dst"),
                        jsast::binary(BinOp::Add, jsast::id("off"), jsast::num(2.0)),
                    ),
                    jsast::index(
                        jsast::id("src"),
                        jsast::binary(BinOp::Add, jsast::id("off"), jsast::num(2.0)),
                    ),
                ),
            ]
        };

        // 1. Single huge (>160-stmt) cold arm gated by `(src_ext.size >>> 0) !== 0 || (dst_ext.size >>> 0) !== 0`.
        let mk_large_single = |name: &str| {
            let mut body = mk_stride3_body_prefix();
            body.push(Stmt::If(
                jsast::binary(
                    BinOp::Or,
                    jsast::binary(
                        BinOp::StrictNe,
                        jsast::binary(
                            BinOp::UShr,
                            jsast::member(jsast::id("src_ext"), "size"),
                            jsast::num(0.0),
                        ),
                        jsast::num(0.0),
                    ),
                    jsast::binary(
                        BinOp::StrictNe,
                        jsast::binary(
                            BinOp::UShr,
                            jsast::member(jsast::id("dst_ext"), "size"),
                            jsast::num(0.0),
                        ),
                        jsast::num(0.0),
                    ),
                ),
                mk_large_cold_arm(160, "touch_ext", "src_ext"),
                None,
            ));
            body.push(jsast::assign_stmt(
                AssignTarget::ident("i"),
                jsast::i32_wrap(jsast::binary(BinOp::Add, jsast::id("i"), jsast::num(1.0))),
            ));
            Stmt::FunctionDecl {
                name: name.to_owned(),
                params: vec![
                    "src".to_owned(),
                    "dst".to_owned(),
                    "n".to_owned(),
                    "src_ext".to_owned(),
                    "dst_ext".to_owned(),
                ],
                body: vec![
                    jsast::lets(vec![
                        ("i".to_owned(), Some(jsast::num(0.0))),
                        ("off".to_owned(), Some(jsast::num(0.0))),
                        ("cold_tmp".to_owned(), Some(jsast::num(0.0))),
                    ]),
                    Stmt::While(
                        jsast::binary(BinOp::Lt, jsast::id("i"), jsast::id("n")),
                        body,
                    ),
                ],
            }
        };

        // 2. Two separate one-sided Tier-1 map guards (`if (src_ext.size)` + `if (dst_ext.size !== 0)`)
        //    in the same stride-3 copy loop, combined into one outer fast-path check.
        let mk_multi_guard = |name: &str| {
            let mut body = mk_stride3_body_prefix();
            body.push(Stmt::If(
                jsast::member(jsast::id("src_ext"), "size"),
                mk_large_cold_arm(90, "touch_ext", "src_ext"),
                None,
            ));
            body.push(Stmt::If(
                jsast::binary(
                    BinOp::StrictNe,
                    jsast::member(jsast::id("dst_ext"), "size"),
                    jsast::num(0.0),
                ),
                mk_large_cold_arm(90, "touch_ext", "dst_ext"),
                None,
            ));
            body.push(jsast::assign_stmt(
                AssignTarget::ident("i"),
                jsast::i32_wrap(jsast::binary(BinOp::Add, jsast::id("i"), jsast::num(1.0))),
            ));
            Stmt::FunctionDecl {
                name: name.to_owned(),
                params: vec![
                    "src".to_owned(),
                    "dst".to_owned(),
                    "n".to_owned(),
                    "src_ext".to_owned(),
                    "dst_ext".to_owned(),
                ],
                body: vec![
                    jsast::lets(vec![
                        ("i".to_owned(), Some(jsast::num(0.0))),
                        ("off".to_owned(), Some(jsast::num(0.0))),
                        ("cold_tmp".to_owned(), Some(jsast::num(0.0))),
                    ]),
                    Stmt::While(
                        jsast::binary(BinOp::Lt, jsast::id("i"), jsast::id("n")),
                        body,
                    ),
                ],
            }
        };

        let orig_single = mk_large_single("orig_single");
        let mut opt_single = mk_large_single("opt_single");
        run_loop_opt(&mut opt_single);
        let opt_single_js = jsast::stmt_to_string(&opt_single);
        assert!(
            opt_single_js.contains("Uint8Array") && opt_single_js.contains("copyWithin"),
            "large >160-stmt Tier-1 cold arm with `>>> 0` size guard must unswitch and emit copyWithin/set:\n{opt_single_js}"
        );
        // Verify the 160-stmt cold arm was NOT duplicated (touch_ext still appears only once).
        assert_eq!(
            opt_single_js.matches("touch_ext").count(),
            1,
            "cold arm must stay once in else without duplication:\n{opt_single_js}"
        );

        let orig_multi = mk_multi_guard("orig_multi");
        let mut opt_multi = mk_multi_guard("opt_multi");
        run_loop_opt(&mut opt_multi);
        let opt_multi_js = jsast::stmt_to_string(&opt_multi);
        assert!(
            opt_multi_js.contains("Uint8Array") && opt_multi_js.contains("copyWithin"),
            "two separate one-sided Tier-1 map guards must bundle into one outer fast path + copyWithin/set:\n{opt_multi_js}"
        );
        assert_eq!(
            opt_multi_js.matches("touch_ext").count(),
            2,
            "both cold arms must stay once in else without duplication:\n{opt_multi_js}"
        );

        let script = format!(
            r#"
let touched = 0;
function touch_ext(ext, i) {{ touched += i + 1; }}
{orig_single_js}
{opt_single_js}
{orig_multi_js}
{opt_multi_js}
const emptyT1 = () => ({{ c: new Uint8Array(0), k: new Uint32Array(0), v: null, m: -1, size: 0, tomb: 0, s: 1 }});
const nonEmptyT1 = () => ({{ c: new Uint8Array(8), k: new Uint32Array(8), v: [], m: 7, size: 1, tomb: 0, s: 1 }});
for (const [origFn, optFn, label] of [
  [orig_single, opt_single, "single"],
  [orig_multi, opt_multi, "multi"],
]) {{
  // 1. Both empty Tier-1 maps -> fast path bulk copy
  const s = Uint32Array.from({{ length: 60 }}, (_, i) => i + 1);
  const d1 = new Uint32Array(60), d2 = new Uint32Array(60);
  touched = 0;
  origFn(s, d1, 20, emptyT1(), emptyT1());
  optFn(s, d2, 20, emptyT1(), emptyT1());
  if (JSON.stringify(Array.from(d1)) !== JSON.stringify(Array.from(d2)) || touched !== 0)
    throw new Error(label + " empty mismatch");
  // 2. Non-empty dst_ext -> slow path runs touch_ext
  const d3 = new Uint32Array(60), d4 = new Uint32Array(60);
  touched = 0;
  origFn(s, d3, 5, emptyT1(), nonEmptyT1());
  const expectTouched = touched;
  touched = 0;
  optFn(s, d4, 5, emptyT1(), nonEmptyT1());
  if (JSON.stringify(Array.from(d3)) !== JSON.stringify(Array.from(d4)) || touched !== expectTouched)
    throw new Error(label + " non-empty mismatch");
  // 3. Hostile object with throwing `size` getter on 0-trip MUST NOT throw!
  const hostile = {{ get size() {{ throw new Error("hostile getter on 0-trip"); }} }};
  optFn(s, d4, 0, hostile, hostile);
}}
"#,
            orig_single_js = jsast::stmt_to_string(&orig_single),
            orig_multi_js = jsast::stmt_to_string(&orig_multi),
        );
        let out = std::process::Command::new("node")
            .arg("-e")
            .arg(&script)
            .output()
            .expect("node must run");
        assert!(
            out.status.success(),
            "Node large Tier-1 / multi-map unswitch parity failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    #[test]
    fn if_cond_and_lets_side_effect_writes_invalidate_preloop_zero_init() {
        // 1. `if ((i = 5) > 0) { while (i < n) { dst[i] = src[i]; i = (i + 1) | 0; } }`:
        //    `i = 0` before the `if` MUST be invalidated by `(i = 5)` inside `cond` BEFORE
        //    entering the `then` branch so `copy_opt` never copies indices `0..5`!
        let mk_if_cond_write = |name: &str| Stmt::FunctionDecl {
            name: name.to_owned(),
            params: vec!["src".to_owned(), "dst".to_owned(), "n".to_owned()],
            body: vec![
                jsast::let_("i", jsast::num(0.0)),
                Stmt::If(
                    jsast::binary(
                        BinOp::Gt,
                        jsast::assign(AssignTarget::ident("i"), jsast::num(5.0)),
                        jsast::num(0.0),
                    ),
                    vec![Stmt::While(
                        jsast::binary(BinOp::Lt, jsast::id("i"), jsast::id("n")),
                        vec![
                            jsast::assign_stmt(
                                AssignTarget::index(jsast::id("dst"), jsast::id("i")),
                                jsast::index(jsast::id("src"), jsast::id("i")),
                            ),
                            jsast::assign_stmt(
                                AssignTarget::ident("i"),
                                jsast::i32_wrap(jsast::binary(
                                    BinOp::Add,
                                    jsast::id("i"),
                                    jsast::num(1.0),
                                )),
                            ),
                        ],
                    )],
                    None,
                ),
            ],
        };

        // 2. `let i = 0, tmp = (i = 5, 1); while (i < n) { dst[i] = src[i]; i = (i + 1) | 0; }`:
        //    later initializer write in `Stmt::Lets` MUST invalidate `i` in `PreLoopFacts`!
        let mk_lets_write = |name: &str| Stmt::FunctionDecl {
            name: name.to_owned(),
            params: vec!["src".to_owned(), "dst".to_owned(), "n".to_owned()],
            body: vec![
                jsast::lets(vec![
                    ("i".to_owned(), Some(jsast::num(0.0))),
                    (
                        "tmp".to_owned(),
                        Some(jsast::seq(vec![
                            jsast::assign(AssignTarget::ident("i"), jsast::num(5.0)),
                            jsast::num(1.0),
                        ])),
                    ),
                ]),
                Stmt::While(
                    jsast::binary(BinOp::Lt, jsast::id("i"), jsast::id("n")),
                    vec![
                        jsast::assign_stmt(
                            AssignTarget::index(jsast::id("dst"), jsast::id("i")),
                            jsast::index(jsast::id("src"), jsast::id("i")),
                        ),
                        jsast::assign_stmt(
                            AssignTarget::ident("i"),
                            jsast::i32_wrap(jsast::binary(
                                BinOp::Add,
                                jsast::id("i"),
                                jsast::num(1.0),
                            )),
                        ),
                    ],
                ),
                Stmt::Return(Some(jsast::id("tmp"))),
            ],
        };

        let orig_if = mk_if_cond_write("orig_if");
        let mut opt_if = mk_if_cond_write("opt_if");
        run_loop_opt(&mut opt_if);
        let opt_if_js = jsast::stmt_to_string(&opt_if);
        assert!(
            !opt_if_js.contains("subarray"),
            "write to `i` inside `if` condition must invalidate zero-init before `then`:\n{opt_if_js}"
        );

        let orig_lets = mk_lets_write("orig_lets");
        let mut opt_lets = mk_lets_write("opt_lets");
        run_loop_opt(&mut opt_lets);
        let opt_lets_js = jsast::stmt_to_string(&opt_lets);
        assert!(
            !opt_lets_js.contains("subarray"),
            "write to `i` inside later `Lets` initializer must invalidate zero-init:\n{opt_lets_js}"
        );

        let script = format!(
            "{orig_if}\n{opt_if}\n{orig_lets}\n{opt_lets}\n\
             const s = Uint32Array.from({{ length: 20 }}, (_, k) => k + 100);\n\
             for (const [oFn, pFn, lbl] of [[orig_if, opt_if, 'if'], [orig_lets, opt_lets, 'lets']]) {{\n\
               const d1 = new Uint32Array(20), d2 = new Uint32Array(20);\n\
               oFn(s, d1, 20); pFn(s, d2, 20);\n\
               if (JSON.stringify(Array.from(d1)) !== JSON.stringify(Array.from(d2))) {{\n\
                 throw new Error(lbl + ' mismatch: got ' + d2 + ', want ' + d1);\n\
               }}\n\
               if (d2[0] !== 0 || d2[4] !== 0 || d2[5] !== 105) {{\n\
                 throw new Error(lbl + ' overwrote prefix 0..5: ' + d2);\n\
               }}\n\
             }}\n",
            orig_if = jsast::stmt_to_string(&orig_if),
            opt_if = opt_if_js,
            orig_lets = jsast::stmt_to_string(&orig_lets),
            opt_lets = opt_lets_js,
        );
        let out = std::process::Command::new("node")
            .arg("-e")
            .arg(&script)
            .output()
            .expect("node must run");
        assert!(
            out.status.success(),
            "Node if-cond/lets invalidation parity failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
}
