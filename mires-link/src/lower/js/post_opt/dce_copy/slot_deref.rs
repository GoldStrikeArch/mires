//! Local slot-offset deref fusion and cold `{ $b, $o }` slot allocation sinking.
//!
//! Two JS-AST post-passes that eliminate temporary `{ $b, $o }` slot allocations left behind by
//! pointer-offset lowering or cold-branch escapes:
//!
//! 1. [`fuse_local_slot_offset_derefs`]: when a non-escaping local `v` is bound to a zero-guarded
//!    slot offset `u === 0 ? base : { $b: buf, $o: off + u }` (optionally wrapped in
//!    `(u = delta_init, ...)`), or a plain 2-field slot `{ $b: buf, $o: off }`, and every use of
//!    `v` in its live range is a direct slot read `v.$b[v.$o]` or slot write `v.$b[v.$o] = rhs`,
//!    rewrites each use directly to `buf[off + delta]` / `buf[off]` and removes the `{ $b, $o }`
//!    allocation.
//! 2. [`sink_cold_slot_allocs`]: when a non-escaping local `d` is bound to `{ $b: buf, $o: off }`,
//!    used only via `d.$b[d.$o]` in straight-line code and one arm of a following `if`, and
//!    escapes ONLY inside the other arm of that `if`, rewrites the non-escaping derefs to
//!    `buf[off]` and sinks `d = { $b: buf, $o: off }` into the single escaping arm.

use std::collections::{BTreeMap, HashMap, HashSet};

use mires_jsast::jsast::{
    self, ArgOrElem, AssignTarget, BinOp, Expr, Stmt, TryVisit, UnOp, Visit, VisitMut,
};
use mires_jsast::ptr;

use super::super::super::ast_util::{
    any_local_expr_in_stmts, expr_has_call, expr_has_side_effect, scan_local_rw_usage,
    visit_local_blocks_mut, visit_local_writes_expr_with, visit_local_writes_stmts, LocalRwSummary,
    LocalWrite, WriteScanMode,
};

// =============================================================================================
// Shared AST inspection helpers
// =============================================================================================

/// Collects every non-closure identifier read inside `expr`.
fn collect_read_idents_expr(expr: &Expr, out: &mut HashSet<String>) {
    struct Reader<'a> {
        out: &'a mut HashSet<String>,
    }
    impl Visit for Reader<'_> {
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
                Expr::Assign(AssignTarget::Ident(_), rhs) => {
                    self.visit_expr(rhs);
                }
                _ => jsast::walk_expr(self, expr),
            }
        }
    }
    Reader { out }.visit_expr(expr);
}

/// True iff `expr` reads any object property or computed index (so a call or heap store could
/// change its value, or a nullish base could throw `TypeError`).
fn expr_reads_heap(expr: &Expr) -> bool {
    struct HeapReadFinder;
    impl TryVisit for HeapReadFinder {
        type Break = ();
        fn visit_stmt(&mut self, stmt: &Stmt) -> std::ops::ControlFlow<()> {
            if matches!(stmt, Stmt::FunctionDecl { .. }) {
                return std::ops::ControlFlow::Continue(());
            }
            jsast::try_walk_stmt(self, stmt)
        }
        fn visit_expr(&mut self, expr: &Expr) -> std::ops::ControlFlow<()> {
            match expr {
                Expr::Arrow(..) => std::ops::ControlFlow::Continue(()),
                Expr::Member(..)
                | Expr::Index(..)
                | Expr::Call(..)
                | Expr::New(..)
                | Expr::Raw(..) => std::ops::ControlFlow::Break(()),
                _ => jsast::try_walk_expr(self, expr),
            }
        }
    }
    HeapReadFinder.visit_expr(expr).is_break()
}

/// True iff `expr` reads a heap property or computed index that could be mutated by a call or heap
/// write (ignoring read-only `$b`/`$o`/`$l` accesses on proven immutable non-escaping local
/// slot/slice literals).
fn expr_reads_mutable_heap(expr: &Expr, immutable_slot_bases: &HashSet<String>) -> bool {
    struct MutableHeapReadFinder<'a> {
        immutable_slot_bases: &'a HashSet<String>,
    }
    impl TryVisit for MutableHeapReadFinder<'_> {
        type Break = ();
        fn visit_stmt(&mut self, stmt: &Stmt) -> std::ops::ControlFlow<()> {
            if matches!(stmt, Stmt::FunctionDecl { .. }) {
                return std::ops::ControlFlow::Continue(());
            }
            jsast::try_walk_stmt(self, stmt)
        }
        fn visit_expr(&mut self, expr: &Expr) -> std::ops::ControlFlow<()> {
            match expr {
                Expr::Arrow(..) => std::ops::ControlFlow::Continue(()),
                Expr::Member(obj, prop)
                    if (prop == ptr::BUF || prop == ptr::OFF || prop == ptr::LEN)
                        && matches!(obj.as_ref(), Expr::Ident(id) if self.immutable_slot_bases.contains(id)) =>
                {
                    std::ops::ControlFlow::Continue(())
                }
                Expr::Member(..)
                | Expr::Index(..)
                | Expr::Call(..)
                | Expr::New(..)
                | Expr::Raw(..) => std::ops::ControlFlow::Break(()),
                _ => jsast::try_walk_expr(self, expr),
            }
        }
    }
    MutableHeapReadFinder {
        immutable_slot_bases,
    }
    .visit_expr(expr)
    .is_break()
}

/// True iff `expr` is a strict 2- or 3-field slot/slice object literal (`{ $b, $o [, $l] }`).
fn is_slot_or_slice_literal(expr: &Expr) -> bool {
    let Expr::Object(entries) = expr else {
        return false;
    };
    if entries.len() != 2 && entries.len() != 3 {
        return false;
    }
    let mut has_b = false;
    let mut has_o = false;
    let mut has_l = false;
    for (k, _) in entries {
        if k == ptr::BUF && !has_b {
            has_b = true;
        } else if k == ptr::OFF && !has_o {
            has_o = true;
        } else if k == ptr::LEN && !has_l {
            has_l = true;
        } else {
            return false;
        }
    }
    has_b && has_o && (entries.len() == 2 || has_l)
}

/// Returns `Some(base_id)` if `expr` is a zero-guarded slot offset `u === 0 ? base_id : { ... }`
/// (optionally wrapped in `(u = init, ...)`).
fn match_zero_guard_then_ident(expr: &Expr) -> Option<(&str, &Expr, &Expr, Option<&Expr>)> {
    let (prefix_init, core) = match expr {
        Expr::Seq(items) if items.len() == 2 => {
            let Expr::Assign(AssignTarget::Ident(_), init) = &items[0] else {
                return None;
            };
            (Some(init.as_ref()), &items[1])
        }
        other => (None, other),
    };
    let Expr::Cond(cond, then_e, else_e) = core else {
        return None;
    };
    let is_zero_guard = matches!(
        cond.as_ref(),
        Expr::Binary(BinOp::StrictEq, l, r)
            if matches!(l.as_ref(), Expr::Num(n) if *n == 0.0)
                || matches!(r.as_ref(), Expr::Num(n) if *n == 0.0)
    );
    if !is_zero_guard || !matches!(else_e.as_ref(), Expr::Object(_)) {
        return None;
    }
    let Expr::Ident(base_id) = then_e.as_ref() else {
        return None;
    };
    Some((
        base_id.as_str(),
        cond.as_ref(),
        else_e.as_ref(),
        prefix_init,
    ))
}

/// Collects single-write local slot/slice object literals (`e = { $b: ..., $o: ... [, $l: ...] }`)
/// that never escape to calls, returns, heap stores, or property writes (including transitively
/// through zero-guarded offsets `d = c === 0 ? e : { ... }`), along with the subset whose `$o`
/// initializer is literally `0`.
///
/// For any `e` in the returned set, `e.$b`, `e.$o`, and `e.$l` are guaranteed immutable across
/// intervening calls and heap writes.
fn collect_immutable_slot_bases(
    body: &[Stmt],
    local_names: &HashSet<String>,
    rw: &LocalRwSummary,
) -> (HashSet<String>, HashSet<String>) {
    struct Scan<'a> {
        local_names: &'a HashSet<String>,
        rw: &'a LocalRwSummary,
        candidates: HashSet<String>,
        zero_off_cands: HashSet<String>,
        escaped: HashSet<String>,
        /// Dependency edges `base -> target` from `target = (u === 0 ? base : { ... })`:
        /// if `target` escapes, `base` also escapes.
        zero_guard_edges: Vec<(String, String)>,
    }
    impl Scan<'_> {
        fn check_def(&mut self, lhs: &str, rhs: &Expr) {
            if self.local_names.contains(lhs)
                && self
                    .rw
                    .usage
                    .get(lhs)
                    .is_some_and(|u| u.writes == 1 && !u.in_closure && !u.shadowed)
                && is_slot_or_slice_literal(rhs)
            {
                let mut rhs_reads = HashSet::new();
                collect_read_idents_expr(rhs, &mut rhs_reads);
                if !rhs_reads.contains(lhs) {
                    self.candidates.insert(lhs.to_owned());
                    if let Expr::Object(entries) = rhs {
                        if entries
                            .iter()
                            .any(|(k, v)| k == ptr::OFF && matches!(v, Expr::Num(n) if *n == 0.0))
                        {
                            self.zero_off_cands.insert(lhs.to_owned());
                        }
                    }
                }
            }
        }

        fn visit_assigned_rhs(&mut self, target: &str, rhs: &Expr) {
            self.check_def(target, rhs);
            let target_local_ok = self.local_names.contains(target)
                && self
                    .rw
                    .usage
                    .get(target)
                    .is_some_and(|u| !u.in_closure && !u.shadowed);
            if target_local_ok {
                if let Some((base_id, cond, else_e, prefix_init)) = match_zero_guard_then_ident(rhs)
                {
                    self.zero_guard_edges
                        .push((base_id.to_owned(), target.to_owned()));
                    if let Some(init) = prefix_init {
                        self.visit_expr(init);
                    }
                    self.visit_expr(cond);
                    self.visit_expr(else_e);
                    return;
                }
            }
            self.visit_expr(rhs);
        }
    }
    impl Visit for Scan<'_> {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            match stmt {
                Stmt::FunctionDecl { .. } => {}
                Stmt::Let(n, Some(rhs)) | Stmt::Const(n, rhs) => {
                    self.visit_assigned_rhs(n, rhs);
                }
                Stmt::Lets(decls) => {
                    for (n, init) in decls {
                        if let Some(rhs) = init {
                            self.visit_assigned_rhs(n, rhs);
                        }
                    }
                }
                _ => jsast::walk_stmt(self, stmt),
            }
        }
        fn visit_expr(&mut self, expr: &Expr) {
            match expr {
                Expr::Arrow(..) => {}
                Expr::Member(obj, prop)
                    if (prop == ptr::BUF || prop == ptr::OFF || prop == ptr::LEN)
                        && matches!(obj.as_ref(), Expr::Ident(_)) => {}
                Expr::Assign(AssignTarget::Ident(lhs), rhs) => {
                    self.visit_assigned_rhs(lhs, rhs);
                }
                Expr::Ident(id) => {
                    self.escaped.insert(id.clone());
                }
                _ => jsast::walk_expr(self, expr),
            }
        }
    }

    let mut scan = Scan {
        local_names,
        rw,
        candidates: HashSet::new(),
        zero_off_cands: HashSet::new(),
        escaped: HashSet::new(),
        zero_guard_edges: Vec::new(),
    };
    scan.visit_stmts(body);

    if scan.candidates.is_empty() {
        return (HashSet::new(), HashSet::new());
    }

    // Propagate escapes backward across zero-guard edges until fixpoint.
    loop {
        let mut changed = false;
        for (base, target) in &scan.zero_guard_edges {
            if scan.escaped.contains(target) && scan.escaped.insert(base.clone()) {
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    let immut: HashSet<String> = scan
        .candidates
        .into_iter()
        .filter(|c| !scan.escaped.contains(c))
        .collect();
    let zero_off: HashSet<String> = scan
        .zero_off_cands
        .into_iter()
        .filter(|c| immut.contains(c))
        .collect();
    (immut, zero_off)
}

/// Collects local identifiers whose every write in `body` is a guaranteed non-`-0.0` JS number
/// (finite non-`-0.0` numeric literal, bitwise/numeric op, or add/sub/cond/copy over proven-number
/// locals), so `0 + u` soundly simplifies to `u`.
///
/// Collects all direct local write RHSs in a single AST pass and iterates the 6-round fixpoint on
/// the compact per-local map instead of re-walking the AST each round.
fn collect_proven_number_locals(
    body: &[Stmt],
    local_names: &HashSet<String>,
    rw: &LocalRwSummary,
) -> HashSet<String> {
    struct DirectWriteScan<'a> {
        local_names: &'a HashSet<String>,
        decl_count: HashMap<&'a str, usize>,
        writes_by_local: HashMap<&'a str, Vec<&'a Expr>>,
        bad: HashSet<&'a str>,
    }

    impl<'a> DirectWriteScan<'a> {
        fn scan_stmts(&mut self, stmts: &'a [Stmt]) {
            for stmt in stmts {
                self.scan_stmt(stmt);
            }
        }

        fn scan_stmt(&mut self, stmt: &'a Stmt) {
            match stmt {
                Stmt::Let(name, None) => {
                    if let Some(key) = self.local_names.get(name.as_str()).map(String::as_str) {
                        *self.decl_count.entry(key).or_default() += 1;
                    }
                }
                Stmt::Let(name, Some(rhs)) | Stmt::Const(name, rhs) => {
                    if let Some(key) = self.local_names.get(name.as_str()).map(String::as_str) {
                        *self.decl_count.entry(key).or_default() += 1;
                        self.writes_by_local.entry(key).or_default().push(rhs);
                    }
                    self.scan_expr(rhs);
                }
                Stmt::Lets(decls) => {
                    for (name, init) in decls {
                        if let Some(key) = self.local_names.get(name.as_str()).map(String::as_str) {
                            *self.decl_count.entry(key).or_default() += 1;
                            if let Some(rhs) = init {
                                self.writes_by_local.entry(key).or_default().push(rhs);
                            }
                        }
                        if let Some(rhs) = init {
                            self.scan_expr(rhs);
                        }
                    }
                }
                Stmt::ExprStmt(e) | Stmt::Throw(e) => self.scan_expr(e),
                Stmt::Return(Some(e)) => self.scan_expr(e),
                Stmt::Return(None)
                | Stmt::Break(_)
                | Stmt::Continue(_)
                | Stmt::Import { .. }
                | Stmt::Comment(_)
                | Stmt::Loc(_) => {}
                Stmt::If(c, t, e) => {
                    self.scan_expr(c);
                    self.scan_stmts(t);
                    if let Some(eb) = e {
                        self.scan_stmts(eb);
                    }
                }
                Stmt::While(c, b) => {
                    self.scan_expr(c);
                    self.scan_stmts(b);
                }
                Stmt::LoopForever(b) | Stmt::Block(b) => self.scan_stmts(b),
                Stmt::Labeled(_, inner) => self.scan_stmt(inner),
                Stmt::Switch(disc, cases) => {
                    self.scan_expr(disc);
                    for case in cases {
                        for t in case.tests() {
                            self.scan_expr(t);
                        }
                        self.scan_stmts(case.body());
                    }
                }
                Stmt::TryCatch {
                    body,
                    binding,
                    handler,
                } => {
                    if let Some(key) = self.local_names.get(binding.as_str()).map(String::as_str) {
                        self.bad.insert(key);
                    }
                    self.scan_stmts(body);
                    self.scan_stmts(handler);
                }
                Stmt::FunctionDecl { name, .. } => {
                    if let Some(key) = self.local_names.get(name.as_str()).map(String::as_str) {
                        self.bad.insert(key);
                    }
                }
            }
        }

        fn scan_target(&mut self, lhs: &'a AssignTarget) {
            match lhs {
                AssignTarget::Ident(_) => {}
                AssignTarget::Member { object: obj, .. } => self.scan_expr(obj),
                AssignTarget::Index(arr, idx) => {
                    self.scan_expr(arr);
                    self.scan_expr(idx);
                }
            }
        }

        fn scan_expr(&mut self, expr: &'a Expr) {
            match expr {
                Expr::Arrow(..)
                | Expr::Ident(_)
                | Expr::Num(_)
                | Expr::BigInt(_)
                | Expr::Str(_)
                | Expr::Bool(_)
                | Expr::Null
                | Expr::Undefined
                | Expr::Raw(_) => {}
                Expr::Member(obj, _) | Expr::Unary(_, obj) => self.scan_expr(obj),
                Expr::Index(a, b) | Expr::Binary(_, a, b) => {
                    self.scan_expr(a);
                    self.scan_expr(b);
                }
                Expr::Cond(c, t, e) => {
                    self.scan_expr(c);
                    self.scan_expr(t);
                    self.scan_expr(e);
                }
                Expr::Call(callee, args) | Expr::New(callee, args) => {
                    self.scan_expr(callee);
                    for a in args {
                        self.scan_expr(a.expr());
                    }
                }
                Expr::Array(items) => {
                    for it in items {
                        self.scan_expr(it.expr());
                    }
                }
                Expr::Object(entries) => {
                    for (_, v) in entries {
                        self.scan_expr(v);
                    }
                }
                Expr::Seq(items) => {
                    for it in items {
                        self.scan_expr(it);
                    }
                }
                Expr::Assign(lhs, rhs) => {
                    if let AssignTarget::Ident(name) = lhs {
                        if let Some(key) = self.local_names.get(name.as_str()).map(String::as_str) {
                            self.writes_by_local.entry(key).or_default().push(rhs);
                        }
                    } else {
                        self.scan_target(lhs);
                    }
                    self.scan_expr(rhs);
                }
                Expr::CompoundAssign(_, lhs, rhs) => {
                    if let AssignTarget::Ident(name) = lhs {
                        if let Some(key) = self.local_names.get(name.as_str()).map(String::as_str) {
                            self.bad.insert(key);
                        }
                    } else {
                        self.scan_target(lhs);
                    }
                    self.scan_expr(rhs);
                }
            }
        }
    }

    let mut scan = DirectWriteScan {
        local_names,
        decl_count: HashMap::new(),
        writes_by_local: HashMap::new(),
        bad: HashSet::new(),
    };
    scan.scan_stmts(body);

    let mut pending: Vec<(&str, Vec<&Expr>)> = scan
        .writes_by_local
        .into_iter()
        .filter(|(name, _)| {
            !scan.bad.contains(name)
                && scan.decl_count.get(name).copied() == Some(1)
                && rw
                    .usage
                    .get(*name)
                    .is_some_and(|u| !u.in_closure && !u.shadowed && u.writes > 0)
        })
        .collect();

    let mut proven: HashSet<String> = HashSet::new();
    if pending.is_empty() {
        return proven;
    }

    for _ in 0..6 {
        let mut newly_proven: Vec<&str> = Vec::new();
        pending.retain(|(name, writes)| {
            let ok = writes.iter().all(|rhs| {
                matches!(rhs, Expr::Ident(other) if other == name)
                    || is_definitely_number_expr_with_locals(rhs, &proven)
            });
            if ok {
                newly_proven.push(*name);
                false
            } else {
                true
            }
        });
        if newly_proven.is_empty() {
            break;
        }
        for name in newly_proven {
            proven.insert(name.to_owned());
        }
        if pending.is_empty() {
            break;
        }
    }
    proven
}

fn is_definitely_number_expr_with_locals(expr: &Expr, num_locals: &HashSet<String>) -> bool {
    match expr {
        Expr::Ident(id) => num_locals.contains(id),
        Expr::Binary(BinOp::Add | BinOp::Sub, l, r) => {
            is_definitely_number_expr_with_locals(l, num_locals)
                && is_definitely_number_expr_with_locals(r, num_locals)
        }
        Expr::Cond(_, t, e) => {
            is_definitely_number_expr_with_locals(t, num_locals)
                && is_definitely_number_expr_with_locals(e, num_locals)
        }
        Expr::Seq(items) => items
            .last()
            .is_some_and(|last| is_definitely_number_expr_with_locals(last, num_locals)),
        other => is_definitely_number_expr(other),
    }
}

/// True iff `expr` is syntactically guaranteed to evaluate to a non-`-0.0` JS number (never a
/// string or `-0.0`).
fn is_definitely_number_expr(expr: &Expr) -> bool {
    match expr {
        Expr::Num(n) => n.is_finite() && !(*n == 0.0 && n.is_sign_negative()),
        Expr::Unary(UnOp::Neg, inner) => {
            matches!(inner.as_ref(), Expr::Num(n) if n.is_finite() && *n > 0.0)
        }
        Expr::Unary(UnOp::BitNot, _) => true,
        Expr::Binary(
            BinOp::BitOr | BinOp::BitAnd | BinOp::BitXor | BinOp::Shl | BinOp::Shr | BinOp::UShr,
            _,
            _,
        ) => true,
        Expr::Binary(BinOp::Sub, l, r) => {
            is_definitely_number_expr(l) && is_definitely_number_expr(r)
        }
        Expr::Seq(items) => items.last().is_some_and(is_definitely_number_expr),
        _ => false,
    }
}

/// True iff any statement in `stmts` (outside nested functions) may mutate heap properties or
/// invoke arbitrary code (calls, `new`, property/index writes, `delete`, `raw`).
fn stmts_have_heap_write_or_call(stmts: &[Stmt]) -> bool {
    struct MutFinder;
    impl TryVisit for MutFinder {
        type Break = ();
        fn visit_stmt(&mut self, stmt: &Stmt) -> std::ops::ControlFlow<()> {
            if matches!(stmt, Stmt::FunctionDecl { .. }) {
                return std::ops::ControlFlow::Continue(());
            }
            jsast::try_walk_stmt(self, stmt)
        }
        fn visit_expr(&mut self, expr: &Expr) -> std::ops::ControlFlow<()> {
            match expr {
                Expr::Arrow(..) => std::ops::ControlFlow::Continue(()),
                Expr::Call(..)
                | Expr::New(..)
                | Expr::Raw(..)
                | Expr::Assign(AssignTarget::Member { .. } | AssignTarget::Index(..), _)
                | Expr::CompoundAssign(
                    _,
                    AssignTarget::Member { .. } | AssignTarget::Index(..),
                    _,
                ) => std::ops::ControlFlow::Break(()),
                _ => jsast::try_walk_expr(self, expr),
            }
        }
    }
    MutFinder.visit_stmts(stmts).is_break()
}

fn expr_has_heap_write_or_call(expr: &Expr) -> bool {
    struct MutFinder;
    impl TryVisit for MutFinder {
        type Break = ();
        fn visit_stmt(&mut self, stmt: &Stmt) -> std::ops::ControlFlow<()> {
            if matches!(stmt, Stmt::FunctionDecl { .. }) {
                return std::ops::ControlFlow::Continue(());
            }
            jsast::try_walk_stmt(self, stmt)
        }
        fn visit_expr(&mut self, expr: &Expr) -> std::ops::ControlFlow<()> {
            match expr {
                Expr::Arrow(..) => std::ops::ControlFlow::Continue(()),
                Expr::Call(..)
                | Expr::New(..)
                | Expr::Raw(..)
                | Expr::Assign(AssignTarget::Member { .. } | AssignTarget::Index(..), _)
                | Expr::CompoundAssign(
                    _,
                    AssignTarget::Member { .. } | AssignTarget::Index(..),
                    _,
                ) => std::ops::ControlFlow::Break(()),
                _ => jsast::try_walk_expr(self, expr),
            }
        }
    }
    MutFinder.visit_expr(expr).is_break()
}

/// True iff `stmts` contains any control-flow exit (`return`, `throw`, `break`, `continue`) or
/// `try/catch` outside nested functions.
fn stmts_have_early_exit(stmts: &[Stmt]) -> bool {
    struct ExitFinder;
    impl TryVisit for ExitFinder {
        type Break = ();
        fn visit_stmt(&mut self, stmt: &Stmt) -> std::ops::ControlFlow<()> {
            match stmt {
                Stmt::FunctionDecl { .. } => std::ops::ControlFlow::Continue(()),
                Stmt::Return(_)
                | Stmt::Throw(_)
                | Stmt::Break(_)
                | Stmt::Continue(_)
                | Stmt::TryCatch { .. } => std::ops::ControlFlow::Break(()),
                _ => jsast::try_walk_stmt(self, stmt),
            }
        }
        fn visit_expr(&mut self, expr: &Expr) -> std::ops::ControlFlow<()> {
            if matches!(expr, Expr::Arrow(..)) {
                return std::ops::ControlFlow::Continue(());
            }
            jsast::try_walk_expr(self, expr)
        }
    }
    ExitFinder.visit_stmts(stmts).is_break()
}

fn body_has_try_catch(body: &[Stmt]) -> bool {
    struct TryFinder;
    impl TryVisit for TryFinder {
        type Break = ();
        fn visit_stmt(&mut self, stmt: &Stmt) -> std::ops::ControlFlow<()> {
            match stmt {
                Stmt::FunctionDecl { .. } => std::ops::ControlFlow::Continue(()),
                Stmt::TryCatch { .. } => std::ops::ControlFlow::Break(()),
                _ => jsast::try_walk_stmt(self, stmt),
            }
        }
        fn visit_expr(&mut self, expr: &Expr) -> std::ops::ControlFlow<()> {
            if matches!(expr, Expr::Arrow(..)) {
                return std::ops::ControlFlow::Continue(());
            }
            jsast::try_walk_expr(self, expr)
        }
    }
    TryFinder.visit_stmts(body).is_break()
}

/// Collects locals that may hold a string-keyed `$o` slot (assigned `{ ..., $o: "..." }`) so
/// zero-offset guard elision fails closed on string field slots (`"f" + 0 === "f0"`).
fn collect_string_off_slot_locals(body: &[Stmt]) -> HashSet<String> {
    struct Finder {
        bad: HashSet<String>,
    }
    impl Finder {
        fn check_assign(&mut self, name: &str, rhs: &Expr) {
            if let Expr::Object(entries) = rhs {
                let has_str_off = entries
                    .iter()
                    .any(|(k, v)| k == ptr::OFF && matches!(v, Expr::Str(_)));
                if has_str_off {
                    self.bad.insert(name.to_owned());
                }
            }
        }
    }
    impl Visit for Finder {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            match stmt {
                Stmt::FunctionDecl { .. } => {}
                Stmt::Let(n, Some(rhs)) | Stmt::Const(n, rhs) => {
                    self.check_assign(n, rhs);
                    self.visit_expr(rhs);
                }
                Stmt::Lets(decls) => {
                    for (n, init) in decls {
                        if let Some(rhs) = init {
                            self.check_assign(n, rhs);
                            self.visit_expr(rhs);
                        }
                    }
                }
                _ => jsast::walk_stmt(self, stmt),
            }
        }
        fn visit_expr(&mut self, expr: &Expr) {
            match expr {
                Expr::Arrow(..) => {}
                Expr::Assign(AssignTarget::Ident(n), rhs) => {
                    self.check_assign(n, rhs);
                    self.visit_expr(rhs);
                }
                _ => jsast::walk_expr(self, expr),
            }
        }
    }
    let mut f = Finder {
        bad: HashSet::new(),
    };
    f.visit_stmts(body);
    f.bad
}

/// Function-wide single-write hoisted slot component map (`ident -> (base_ident, prop_name)`) for
/// LICM-hoisted `Y = s.$b; Z = s.$o;`, restricted to bases whose `$b`/`$o` are never mutated or
/// escaped to calls anywhere in the function (or proven immutable slice descriptors).
fn collect_immutable_hoisted_slot_aliases(
    body: &[Stmt],
    local_names: &HashSet<String>,
    rw: &LocalRwSummary,
    immutable_slices: &HashSet<String>,
) -> HashMap<String, (String, &'static str)> {
    // First find bases that are safe (non-escaping, never mutated on `$b`/`$o`, writes <= 1).
    struct BaseEscapeScan {
        unsafe_bases: HashSet<String>,
    }
    impl Visit for BaseEscapeScan {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            if !matches!(stmt, Stmt::FunctionDecl { .. }) {
                jsast::walk_stmt(self, stmt);
            }
        }
        fn visit_expr(&mut self, expr: &Expr) {
            match expr {
                Expr::Arrow(..) => {}
                Expr::Member(obj, prop)
                    if prop == ptr::BUF || prop == ptr::OFF || prop == ptr::LEN =>
                {
                    if !matches!(obj.as_ref(), Expr::Ident(_)) {
                        self.visit_expr(obj);
                    }
                }
                Expr::Cond(c, t, e) => {
                    self.visit_expr(c);
                    // Allow `u === 0 ? base : { $b: ..., $o: ... }` without marking `base` escaped.
                    let is_zero_guard = matches!(
                        c.as_ref(),
                        Expr::Binary(BinOp::StrictEq, l, r)
                            if matches!(l.as_ref(), Expr::Num(n) if *n == 0.0)
                                || matches!(r.as_ref(), Expr::Num(n) if *n == 0.0)
                    );
                    if !(is_zero_guard
                        && matches!(t.as_ref(), Expr::Ident(_))
                        && matches!(e.as_ref(), Expr::Object(_)))
                    {
                        self.visit_expr(t);
                    }
                    self.visit_expr(e);
                }
                Expr::Assign(AssignTarget::Ident(_), rhs) => {
                    self.visit_expr(rhs);
                }
                Expr::Ident(id) => {
                    self.unsafe_bases.insert(id.clone());
                }
                _ => jsast::walk_expr(self, expr),
            }
        }
    }
    let mut esc = BaseEscapeScan {
        unsafe_bases: HashSet::new(),
    };
    esc.visit_stmts(body);

    struct AliasScan<'a> {
        local_names: &'a HashSet<String>,
        rw: &'a LocalRwSummary,
        unsafe_bases: &'a HashSet<String>,
        immutable_slices: &'a HashSet<String>,
        out: HashMap<String, (String, &'static str)>,
    }
    impl AliasScan<'_> {
        fn record(&mut self, lhs: &str, rhs: &Expr) {
            if !self.local_names.contains(lhs) {
                return;
            }
            let Some(u) = self.rw.usage.get(lhs) else {
                return;
            };
            if u.writes != 1 || u.in_closure || u.shadowed {
                return;
            }
            if let Expr::Member(obj, prop) = rhs {
                let tag: &'static str = if prop == ptr::BUF {
                    ptr::BUF
                } else if prop == ptr::OFF {
                    ptr::OFF
                } else {
                    return;
                };
                if let Expr::Ident(base) = obj.as_ref() {
                    let is_immut_slice = self.immutable_slices.contains(base);
                    if !is_immut_slice && self.unsafe_bases.contains(base) {
                        return;
                    }
                    let base_ok = self
                        .rw
                        .usage
                        .get(base)
                        .is_none_or(|bu| bu.writes <= 1 && !bu.in_closure && !bu.shadowed);
                    if base_ok {
                        self.out.insert(lhs.to_owned(), (base.clone(), tag));
                    }
                }
            }
        }
    }
    impl Visit for AliasScan<'_> {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            match stmt {
                Stmt::FunctionDecl { .. } => {}
                Stmt::Let(n, Some(rhs)) | Stmt::Const(n, rhs) => {
                    self.record(n, rhs);
                    self.visit_expr(rhs);
                }
                Stmt::Lets(decls) => {
                    for (n, init) in decls {
                        if let Some(rhs) = init {
                            self.record(n, rhs);
                            self.visit_expr(rhs);
                        }
                    }
                }
                _ => jsast::walk_stmt(self, stmt),
            }
        }
        fn visit_expr(&mut self, expr: &Expr) {
            match expr {
                Expr::Arrow(..) => {}
                Expr::Assign(AssignTarget::Ident(n), rhs) => {
                    self.record(n, rhs);
                    self.visit_expr(rhs);
                }
                _ => jsast::walk_expr(self, expr),
            }
        }
    }
    let mut scan = AliasScan {
        local_names,
        rw,
        unsafe_bases: &esc.unsafe_bases,
        immutable_slices,
        out: HashMap::new(),
    };
    scan.visit_stmts(body);
    scan.out
}

/// Matches a strict 2-field plain slot object literal `{ $b: buf, $o: off }`.
fn match_plain_2field_slot(expr: &Expr) -> Option<(&Expr, &Expr)> {
    let Expr::Object(entries) = expr else {
        return None;
    };
    if entries.len() != 2 {
        return None;
    }
    let mut buf = None;
    let mut off = None;
    for (k, v) in entries {
        if k == ptr::BUF {
            buf = Some(v);
        } else if k == ptr::OFF {
            off = Some(v);
        } else {
            return None;
        }
    }
    Some((buf?, off?))
}

/// Checks whether `v.$b[v.$o]` matches `target_var`.
fn is_slot_deref_parts(obj: &Expr, idx: &Expr, var: &str) -> bool {
    matches!(
        (obj, idx),
        (Expr::Member(b_obj, b_prop), Expr::Member(o_obj, o_prop))
            if b_prop == ptr::BUF
                && o_prop == ptr::OFF
                && matches!(b_obj.as_ref(), Expr::Ident(id) if id == var)
                && matches!(o_obj.as_ref(), Expr::Ident(id) if id == var)
    )
}

/// Counts `var.$b[var.$o]` derefs (reads and write targets) inside `stmt`/`expr`, failing if `var`
/// appears in ANY other position (escape, partial field access, or unexpected write).
#[derive(Default)]
struct SlotUseScan {
    deref_reads: usize,
    deref_writes: usize,
    escaped: bool,
    ident_writes: usize,
}

impl SlotUseScan {
    fn total_ident_reads(&self) -> usize {
        // Each `v.$b[v.$o]` contains 2 `Expr::Ident(v)` reads (`v.$b` and `v.$o`).
        (self.deref_reads + self.deref_writes) * 2
    }

    fn total_derefs(&self) -> usize {
        self.deref_reads + self.deref_writes
    }

    fn scan_expr(&mut self, expr: &Expr, var: &str) {
        if self.escaped {
            return;
        }
        match expr {
            Expr::Arrow(..) => {}
            Expr::Index(obj, idx) if is_slot_deref_parts(obj, idx, var) => {
                self.deref_reads += 1;
            }
            Expr::Assign(AssignTarget::Index(obj, idx), rhs)
                if is_slot_deref_parts(obj, idx, var) =>
            {
                self.deref_writes += 1;
                self.scan_expr(rhs, var);
            }
            Expr::CompoundAssign(_, AssignTarget::Index(obj, idx), rhs)
                if is_slot_deref_parts(obj, idx, var) =>
            {
                self.deref_writes += 1;
                self.scan_expr(rhs, var);
            }
            Expr::Assign(AssignTarget::Ident(id), rhs) if id == var => {
                self.ident_writes += 1;
                self.scan_expr(rhs, var);
            }
            Expr::CompoundAssign(_, AssignTarget::Ident(id), rhs) if id == var => {
                self.escaped = true;
                self.scan_expr(rhs, var);
            }
            Expr::Ident(id) if id == var => {
                self.escaped = true;
            }
            _ => {
                // Recurse into children manually using Visit adapter.
                struct Child<'a> {
                    scan: &'a mut SlotUseScan,
                    var: &'a str,
                }
                impl Visit for Child<'_> {
                    fn visit_stmt(&mut self, stmt: &Stmt) {
                        self.scan.scan_stmt(stmt, self.var);
                    }
                    fn visit_expr(&mut self, expr: &Expr) {
                        self.scan.scan_expr(expr, self.var);
                    }
                }
                let mut child = Child { scan: self, var };
                jsast::walk_expr(&mut child, expr);
            }
        }
    }

    fn scan_stmt(&mut self, stmt: &Stmt, var: &str) {
        if self.escaped {
            return;
        }
        if matches!(stmt, Stmt::FunctionDecl { .. }) {
            return;
        }
        struct Child<'a> {
            scan: &'a mut SlotUseScan,
            var: &'a str,
        }
        impl Visit for Child<'_> {
            fn visit_stmt(&mut self, stmt: &Stmt) {
                self.scan.scan_stmt(stmt, self.var);
            }
            fn visit_expr(&mut self, expr: &Expr) {
                self.scan.scan_expr(expr, self.var);
            }
        }
        let mut child = Child { scan: self, var };
        jsast::walk_stmt(&mut child, stmt);
    }
}

/// Rewrites every `var.$b[var.$o]` read and `var.$b[var.$o] = rhs` / `op= rhs` write target inside
/// `stmt` / `expr` to `buf[off]`.
struct SlotDerefRewriter<'a> {
    var: &'a str,
    buf: &'a Expr,
    off: &'a Expr,
    rewrote: usize,
}

impl VisitMut for SlotDerefRewriter<'_> {
    fn visit_stmt_mut(&mut self, stmt: &mut Stmt) {
        if !matches!(stmt, Stmt::FunctionDecl { .. }) {
            jsast::walk_stmt_mut(self, stmt);
        }
    }

    fn visit_expr_mut(&mut self, expr: &mut Expr) {
        if matches!(expr, Expr::Arrow(..)) {
            return;
        }
        match expr {
            Expr::Index(obj, idx) if is_slot_deref_parts(obj, idx, self.var) => {
                if let (Expr::Array(items), Expr::Num(n)) = (self.buf, self.off) {
                    if *n == 0.0 && items.len() == 1 {
                        if let Some(sole) = items[0].as_value() {
                            *expr = sole.clone();
                            self.rewrote += 1;
                            return;
                        }
                    }
                }
                *expr = jsast::index(self.buf.clone(), self.off.clone());
                self.rewrote += 1;
                return;
            }
            Expr::Assign(AssignTarget::Index(obj, idx), rhs)
                if is_slot_deref_parts(obj, idx, self.var) =>
            {
                let rhs_owned = std::mem::replace(rhs.as_mut(), Expr::Undefined);
                let mut rhs_rewritten = rhs_owned;
                self.visit_expr_mut(&mut rhs_rewritten);
                *expr = jsast::assign(
                    AssignTarget::index(self.buf.clone(), self.off.clone()),
                    rhs_rewritten,
                );
                self.rewrote += 1;
                return;
            }
            Expr::CompoundAssign(op, AssignTarget::Index(obj, idx), rhs)
                if is_slot_deref_parts(obj, idx, self.var) =>
            {
                let op = *op;
                let mut rhs_rewritten = std::mem::replace(rhs.as_mut(), Expr::Undefined);
                self.visit_expr_mut(&mut rhs_rewritten);
                *expr = Expr::CompoundAssign(
                    op,
                    AssignTarget::index(self.buf.clone(), self.off.clone()),
                    Box::new(rhs_rewritten),
                );
                self.rewrote += 1;
                return;
            }
            _ => {}
        }
        jsast::walk_expr_mut(self, expr);
    }
}

fn rewrite_slot_derefs_stmt(stmt: &mut Stmt, var: &str, buf: &Expr, off: &Expr) -> usize {
    let mut rw = SlotDerefRewriter {
        var,
        buf,
        off,
        rewrote: 0,
    };
    rw.visit_stmt_mut(stmt);
    rw.rewrote
}

fn rewrite_slot_derefs_expr(expr: &mut Expr, var: &str, buf: &Expr, off: &Expr) -> usize {
    let mut rw = SlotDerefRewriter {
        var,
        buf,
        off,
        rewrote: 0,
    };
    rw.visit_expr_mut(expr);
    rw.rewrote
}

// =============================================================================================
// Pass 1: Fuse local slot-offset & zero-guarded slot-offset derefs
// =============================================================================================

struct MatchedSlotDef {
    /// Optional leading `u = delta_init` assignment inside `Expr::Seq([u = delta_init, cond])`.
    delta_bind: Option<(String, Expr)>,
    buf: Expr,
    /// Base offset expression (before `+ delta` when `delta` is `Some`).
    base_off: Expr,
    /// True when `base_off` is proven equal to `0` (immutable zero-offset slice base).
    base_off_is_zero: bool,
    /// Optional offset delta expression (`Some(u)` or `Some(d)` for `u === 0 ? base : { $b, $o: off + u }`).
    delta: Option<Expr>,
}

impl MatchedSlotDef {
    fn simplify_zero_base_off(
        &mut self,
        zero_off_bases: &HashSet<String>,
        hoisted_aliases: &HashMap<String, (String, &'static str)>,
    ) {
        let is_zero_off = match &self.base_off {
            Expr::Num(n) if *n == 0.0 => true,
            Expr::Member(obj, prop) if prop == ptr::OFF => {
                matches!(obj.as_ref(), Expr::Ident(base) if zero_off_bases.contains(base))
            }
            Expr::Ident(alias) => hoisted_aliases
                .get(alias)
                .is_some_and(|(base, prop)| *prop == ptr::OFF && zero_off_bases.contains(base)),
            _ => false,
        };
        if is_zero_off {
            self.base_off_is_zero = true;
            if self.delta.is_none() {
                self.base_off = Expr::Num(0.0);
            }
        }
    }

    fn total_off(&self, inline_delta: Option<&Expr>, num_locals: &HashSet<String>) -> Expr {
        match (&self.delta, inline_delta) {
            (None, _) => self.base_off.clone(),
            (Some(_), Some(inlined)) => {
                if self.base_off_is_zero
                    && is_definitely_number_expr_with_locals(inlined, num_locals)
                {
                    inlined.clone()
                } else {
                    add_off_expr(&self.base_off, inlined, num_locals)
                }
            }
            (Some(d), None) => {
                if self.base_off_is_zero && is_definitely_number_expr_with_locals(d, num_locals) {
                    d.clone()
                } else {
                    add_off_expr(&self.base_off, d, num_locals)
                }
            }
        }
    }
}

fn add_off_expr(base_off: &Expr, delta: &Expr, num_locals: &HashSet<String>) -> Expr {
    if matches!(base_off, Expr::Num(n) if *n == 0.0)
        && is_definitely_number_expr_with_locals(delta, num_locals)
    {
        delta.clone()
    } else if matches!(delta, Expr::Num(n) if *n == 0.0)
        && is_definitely_number_expr_with_locals(base_off, num_locals)
    {
        base_off.clone()
    } else {
        jsast::binary(BinOp::Add, base_off.clone(), delta.clone())
    }
}

/// Checks whether `(buf, base_off)` matches `(base.$b, base.$o)` either directly or through
/// single-write immutable LICM-hoisted aliases (`Y = base.$b; Z = base.$o`).
fn buf_off_match_base(
    buf: &Expr,
    base_off: &Expr,
    base: &Expr,
    hoisted_aliases: &HashMap<String, (String, &'static str)>,
) -> bool {
    let direct_buf = matches!(buf, Expr::Member(o, p) if p == ptr::BUF && o.as_ref() == base);
    let direct_off = matches!(base_off, Expr::Member(o, p) if p == ptr::OFF && o.as_ref() == base);
    if direct_buf && direct_off {
        return true;
    }
    let Expr::Ident(base_id) = base else {
        return false;
    };
    let buf_ok = direct_buf
        || matches!(
            buf,
            Expr::Ident(y)
                if hoisted_aliases
                    .get(y)
                    .is_some_and(|(b, p)| b == base_id && *p == ptr::BUF)
        );
    let off_ok = direct_off
        || matches!(
            base_off,
            Expr::Ident(z)
                if hoisted_aliases
                    .get(z)
                    .is_some_and(|(b, p)| b == base_id && *p == ptr::OFF)
        );
    buf_ok && off_ok
}

/// Matches:
/// - `(u = delta_init, u === 0 ? base : { $b: buf, $o: off + u })`
/// - `d === 0 ? base : { $b: buf, $o: off + d }`
/// - `{ $b: buf, $o: off }`
fn match_slot_def_rhs(
    rhs: &Expr,
    v: &str,
    local_names: &HashSet<String>,
    rw: &LocalRwSummary,
    string_off_locals: &HashSet<String>,
    hoisted_aliases: &HashMap<String, (String, &'static str)>,
) -> Option<MatchedSlotDef> {
    let (delta_bind, core) = match rhs {
        Expr::Seq(items) if items.len() == 2 => {
            let Expr::Assign(AssignTarget::Ident(u), init) = &items[0] else {
                return None;
            };
            if u == v || !local_names.contains(u) {
                return None;
            }
            if rw
                .usage
                .get(u)
                .is_none_or(|info| info.in_closure || info.shadowed)
            {
                return None;
            }
            (Some((u.clone(), init.as_ref().clone())), &items[1])
        }
        other => (None, other),
    };

    match core {
        Expr::Cond(cond, then_e, else_e) => {
            let Expr::Binary(BinOp::StrictEq, lhs, rhs_c) = cond.as_ref() else {
                return None;
            };
            let delta = if matches!(rhs_c.as_ref(), Expr::Num(n) if *n == 0.0) {
                lhs.as_ref()
            } else if matches!(lhs.as_ref(), Expr::Num(n) if *n == 0.0) {
                rhs_c.as_ref()
            } else {
                return None;
            };
            if let Some((ref u, _)) = delta_bind {
                if !matches!(delta, Expr::Ident(id) if id == u) {
                    return None;
                }
            }
            if expr_has_side_effect(delta) {
                return None;
            }
            let (buf, off_sum) = match_plain_2field_slot(else_e)?;
            let Expr::Binary(BinOp::Add, add_l, add_r) = off_sum else {
                return None;
            };
            let base_off = if add_r.as_ref() == delta {
                add_l.as_ref()
            } else if add_l.as_ref() == delta {
                add_r.as_ref()
            } else {
                return None;
            };
            if expr_has_side_effect(buf) || expr_has_side_effect(base_off) {
                return None;
            }
            if matches!(base_off, Expr::Str(_)) {
                return None;
            }
            if let Expr::Ident(base_id) = then_e.as_ref() {
                if base_id == v || string_off_locals.contains(base_id) {
                    return None;
                }
            }
            if !buf_off_match_base(buf, base_off, then_e, hoisted_aliases) {
                return None;
            }
            Some(MatchedSlotDef {
                delta_bind,
                buf: buf.clone(),
                base_off: base_off.clone(),
                base_off_is_zero: false,
                delta: Some(delta.clone()),
            })
        }
        Expr::Object(_) if delta_bind.is_none() => {
            let (buf, off) = match_plain_2field_slot(core)?;
            if expr_has_side_effect(buf) || expr_has_side_effect(off) {
                return None;
            }
            Some(MatchedSlotDef {
                delta_bind: None,
                buf: buf.clone(),
                base_off: off.clone(),
                base_off_is_zero: false,
                delta: None,
            })
        }
        _ => None,
    }
}

/// Checks whether `stmts` (between def and last use) writes any identifier in `deps`.
fn stmts_write_any(stmts: &[Stmt], deps: &HashSet<String>) -> bool {
    let mut hit = false;
    let res = visit_local_writes_stmts(stmts, |name, _, _| {
        if deps.contains(name) {
            hit = true;
        }
    });
    hit || res.has_raw
}

/// Checks whether any write inside `expr` writes an identifier in `deps`.
fn expr_writes_any(expr: &Expr, deps: &HashSet<String>) -> bool {
    let mut hit = false;
    let res = visit_local_writes_expr_with(expr, WriteScanMode::ALL, |name, _, _| {
        if deps.contains(name) {
            hit = true;
        }
    });
    hit || res.has_raw
}

/// True iff `expr` contains any `var.$b[var.$o]` deref (read or write target).
fn expr_has_deref(expr: &Expr, var: &str) -> bool {
    let mut scan = SlotUseScan::default();
    scan.scan_expr(expr, var);
    scan.total_derefs() > 0
}

/// Checks whether evaluating `expr` can execute a heap write or call BEFORE a `var.$b[var.$o]`
/// deref inside `expr`.
fn expr_has_heap_effect_before_deref(expr: &Expr, var: &str) -> bool {
    if !expr_has_heap_write_or_call(expr) || !expr_has_deref(expr, var) {
        return false;
    }
    match expr {
        // `v.$b[v.$o] = rhs`: target `v.$b` and `v.$o` evaluate before `rhs`.
        Expr::Assign(AssignTarget::Index(obj, idx), rhs) if is_slot_deref_parts(obj, idx, var) => {
            expr_has_heap_effect_before_deref(rhs, var)
        }
        // `obj[idx] = rhs`: JS evaluates `obj`, then `idx`, then `rhs`, writing `obj[idx]` last.
        Expr::Assign(AssignTarget::Index(obj, idx), rhs) => {
            if expr_has_heap_effect_before_deref(obj, var) {
                return true;
            }
            let obj_eff = expr_has_heap_write_or_call(obj);
            if obj_eff && expr_has_deref(idx, var) {
                return true;
            }
            if expr_has_heap_effect_before_deref(idx, var) {
                return true;
            }
            let idx_eff = obj_eff || expr_has_heap_write_or_call(idx);
            if idx_eff && expr_has_deref(rhs, var) {
                return true;
            }
            expr_has_heap_effect_before_deref(rhs, var)
        }
        // `obj.prop = rhs`: JS evaluates `obj`, then `rhs`, writing `obj.prop` last.
        Expr::Assign(AssignTarget::Member { object, .. }, rhs) => {
            if expr_has_heap_effect_before_deref(object, var) {
                return true;
            }
            if expr_has_heap_write_or_call(object) && expr_has_deref(rhs, var) {
                return true;
            }
            expr_has_heap_effect_before_deref(rhs, var)
        }
        Expr::Assign(AssignTarget::Ident(_), rhs) => expr_has_heap_effect_before_deref(rhs, var),
        Expr::Member(inner, _) | Expr::Unary(_, inner) => {
            expr_has_heap_effect_before_deref(inner, var)
        }
        Expr::Index(obj, idx) => {
            if expr_has_heap_effect_before_deref(obj, var) {
                return true;
            }
            if expr_has_heap_write_or_call(obj) && expr_has_deref(idx, var) {
                return true;
            }
            expr_has_heap_effect_before_deref(idx, var)
        }
        Expr::Binary(_, lhs, rhs) => {
            if expr_has_heap_effect_before_deref(lhs, var) {
                return true;
            }
            if expr_has_heap_write_or_call(lhs) && expr_has_deref(rhs, var) {
                return true;
            }
            expr_has_heap_effect_before_deref(rhs, var)
        }
        Expr::Call(callee, args) => {
            if expr_has_heap_write_or_call(callee) {
                return true;
            }
            let mut seen_effect = false;
            for arg in args {
                let ArgOrElem::Value(ae) = arg else {
                    return true;
                };
                if expr_has_deref(ae, var)
                    && (seen_effect || expr_has_heap_effect_before_deref(ae, var))
                {
                    return true;
                }
                if expr_has_heap_write_or_call(ae) {
                    seen_effect = true;
                }
            }
            false
        }
        _ => true,
    }
}

/// Scans `stmts` sequentially starting with `seen_effect`, returning `Ok(after_effect)` iff NO
/// `var.$b[var.$o]` deref can execute after a heap write or call. Handles `Stmt::If` branches
/// precisely (sibling arms are mutually exclusive) and fails closed on loops/switches/try.
fn check_stmts_heap_effect_before_deref(
    stmts: &[Stmt],
    var: &str,
    mut seen_effect: bool,
) -> Result<bool, ()> {
    for stmt in stmts {
        match stmt {
            Stmt::ExprStmt(expr) => {
                if seen_effect {
                    if expr_has_deref(expr, var) {
                        return Err(());
                    }
                } else if expr_has_heap_effect_before_deref(expr, var) {
                    return Err(());
                }
                if expr_has_heap_write_or_call(expr) {
                    seen_effect = true;
                }
            }
            Stmt::If(cond, then_stmts, else_stmts) => {
                if seen_effect {
                    if expr_has_deref(cond, var) {
                        return Err(());
                    }
                } else if expr_has_heap_effect_before_deref(cond, var) {
                    return Err(());
                }
                let cond_effect = seen_effect || expr_has_heap_write_or_call(cond);
                let then_after =
                    check_stmts_heap_effect_before_deref(then_stmts, var, cond_effect)?;
                let else_after = match else_stmts {
                    Some(es) => check_stmts_heap_effect_before_deref(es, var, cond_effect)?,
                    None => cond_effect,
                };
                seen_effect = then_after || else_after;
            }
            Stmt::Return(Some(expr)) | Stmt::Throw(expr) => {
                if seen_effect {
                    if expr_has_deref(expr, var) {
                        return Err(());
                    }
                } else if expr_has_heap_effect_before_deref(expr, var) {
                    return Err(());
                }
                return Ok(seen_effect);
            }
            Stmt::Return(None) | Stmt::Break(_) | Stmt::Continue(_) => {
                return Ok(seen_effect);
            }
            Stmt::Loc(_) | Stmt::Comment(_) => {}
            other => {
                let mut scan = SlotUseScan::default();
                scan.scan_stmt(other, var);
                if scan.total_derefs() > 0 {
                    return Err(());
                }
                if stmts_have_heap_write_or_call(std::slice::from_ref(other)) {
                    seen_effect = true;
                }
            }
        }
    }
    Ok(seen_effect)
}

/// Checks whether evaluating `stmts` (with `last_is_self_kill` indicating the final statement is
/// `var = rhs`) can execute a heap write or call BEFORE any `var.$b[var.$o]` deref.
fn range_has_heap_effect_before_deref(
    mid: &[Stmt],
    last_stmt: &Stmt,
    var: &str,
    last_is_self_kill: bool,
) -> bool {
    let Ok(after_mid) = check_stmts_heap_effect_before_deref(mid, var, false) else {
        return true;
    };
    if last_is_self_kill {
        let Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(_), rhs)) = last_stmt else {
            return true;
        };
        if after_mid {
            expr_has_deref(rhs, var)
        } else {
            expr_has_heap_effect_before_deref(rhs, var)
        }
    } else {
        check_stmts_heap_effect_before_deref(std::slice::from_ref(last_stmt), var, after_mid)
            .is_err()
    }
}

/// True iff `stmts` can execute a `break` targeting the enclosing loop (with optional
/// `outer_label`). Unlabeled `break` inside nested loops/switches does not target the outer loop;
/// labeled `break` matching `outer_label` does.
fn stmts_can_break_outer(stmts: &[Stmt], outer_label: Option<&str>) -> bool {
    fn walk(stmts: &[Stmt], outer_label: Option<&str>, nested_breakable: bool) -> bool {
        for stmt in stmts {
            match stmt {
                Stmt::FunctionDecl { .. } => {}
                Stmt::Break(None) => {
                    if !nested_breakable {
                        return true;
                    }
                }
                Stmt::Break(Some(lbl)) => {
                    if outer_label.is_some_and(|o| o == lbl) {
                        return true;
                    }
                }
                Stmt::If(_, then_s, else_s) => {
                    if walk(then_s, outer_label, nested_breakable)
                        || else_s
                            .as_deref()
                            .is_some_and(|es| walk(es, outer_label, nested_breakable))
                    {
                        return true;
                    }
                }
                Stmt::Block(inner) => {
                    if walk(inner, outer_label, nested_breakable) {
                        return true;
                    }
                }
                Stmt::Labeled(_, inner) => {
                    if walk(
                        std::slice::from_ref(inner.as_ref()),
                        outer_label,
                        nested_breakable,
                    ) {
                        return true;
                    }
                }
                Stmt::LoopForever(inner) | Stmt::While(_, inner) => {
                    if outer_label.is_some() && walk(inner, outer_label, true) {
                        return true;
                    }
                }
                Stmt::Switch(_, cases) => {
                    if outer_label.is_some() {
                        for case in cases {
                            if walk(case.body(), outer_label, true) {
                                return true;
                            }
                        }
                    }
                }
                Stmt::TryCatch { body, handler, .. }
                    if walk(body, outer_label, nested_breakable)
                        || walk(handler, outer_label, nested_breakable) =>
                {
                    return true;
                }
                _ => {}
            }
        }
        false
    }
    walk(stmts, outer_label, false)
}

/// Checks whether `stmt` is guaranteed to evaluate `var.$b[var.$o]` unconditionally on entry
/// (so throwing on a nullish `buf`/`off` happens at the exact same control-flow point).
fn stmt_unconditionally_derefs(stmt: &Stmt, var: &str) -> bool {
    let expr = match stmt {
        Stmt::ExprStmt(e) | Stmt::Return(Some(e)) => e,
        Stmt::If(cond, _, _) => cond,
        _ => return false,
    };
    expr_unconditionally_derefs(expr, var)
}

fn expr_unconditionally_derefs(expr: &Expr, var: &str) -> bool {
    match expr {
        Expr::Index(obj, idx) if is_slot_deref_parts(obj, idx, var) => true,
        Expr::Member(inner, _) | Expr::Unary(_, inner) => expr_unconditionally_derefs(inner, var),
        Expr::Index(obj, idx) => {
            expr_unconditionally_derefs(obj, var) || expr_unconditionally_derefs(idx, var)
        }
        Expr::Assign(AssignTarget::Index(obj, idx), _) if is_slot_deref_parts(obj, idx, var) => {
            true
        }
        Expr::Assign(AssignTarget::Ident(_), rhs) => expr_unconditionally_derefs(rhs, var),
        Expr::Assign(AssignTarget::Member { object, .. }, rhs) => {
            expr_unconditionally_derefs(object, var) || expr_unconditionally_derefs(rhs, var)
        }
        Expr::Assign(AssignTarget::Index(obj, idx), rhs) => {
            expr_unconditionally_derefs(obj, var)
                || expr_unconditionally_derefs(idx, var)
                || expr_unconditionally_derefs(rhs, var)
        }
        Expr::Binary(op, lhs, rhs) => {
            expr_unconditionally_derefs(lhs, var)
                || (!matches!(op, BinOp::And | BinOp::Or) && expr_unconditionally_derefs(rhs, var))
        }
        Expr::Call(callee, args) => {
            expr_unconditionally_derefs(callee, var)
                || args.iter().any(|a| match a {
                    ArgOrElem::Value(e) | ArgOrElem::Spread(e) => {
                        expr_unconditionally_derefs(e, var)
                    }
                })
        }
        _ => false,
    }
}

struct SlotFuseCtx<'a> {
    local_names: &'a HashSet<String>,
    rw: LocalRwSummary,
    has_try: bool,
    string_off_locals: HashSet<String>,
    hoisted_aliases: HashMap<String, (String, &'static str)>,
    immutable_slot_bases: HashSet<String>,
    zero_off_bases: HashSet<String>,
    proven_num_locals: HashSet<String>,
}

/// Marks any slot base in `watch_bases` that escapes (anything other than reading
/// `base.$b`/`base.$o`/`base.$l` or appearing in `u === 0 ? base : { ... }`) or is written in
/// `stmt`, recording `stmt_idx` as its last bad index when visited in reverse block order.
fn mark_slot_base_escapes_or_writes_in_stmt(
    stmt: &Stmt,
    stmt_idx: usize,
    watch_bases: &HashMap<&str, usize>,
    last_bad: &mut [Option<usize>],
    remaining: &mut usize,
) {
    struct Scan<'a> {
        stmt_idx: usize,
        watch_bases: &'a HashMap<&'a str, usize>,
        last_bad: &'a mut [Option<usize>],
        remaining: &'a mut usize,
    }
    impl Scan<'_> {
        #[inline]
        fn mark_bad(&mut self, id: &str) {
            if let Some(&idx) = self.watch_bases.get(id) {
                if self.last_bad[idx].is_none() {
                    self.last_bad[idx] = Some(self.stmt_idx);
                    *self.remaining -= 1;
                }
            }
        }
    }
    impl Visit for Scan<'_> {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            if *self.remaining != 0 && !matches!(stmt, Stmt::FunctionDecl { .. }) {
                jsast::walk_stmt(self, stmt);
            }
        }
        fn visit_expr(&mut self, expr: &Expr) {
            if *self.remaining == 0 {
                return;
            }
            match expr {
                Expr::Arrow(..) => {}
                Expr::Member(obj, prop)
                    if (prop == ptr::BUF || prop == ptr::OFF || prop == ptr::LEN)
                        && matches!(obj.as_ref(), Expr::Ident(_)) => {}
                Expr::Cond(c, t, e) => {
                    self.visit_expr(c);
                    let is_zero_guard = matches!(
                        c.as_ref(),
                        Expr::Binary(BinOp::StrictEq, l, r)
                            if matches!(l.as_ref(), Expr::Num(n) if *n == 0.0)
                                || matches!(r.as_ref(), Expr::Num(n) if *n == 0.0)
                    );
                    if !(is_zero_guard
                        && matches!(t.as_ref(), Expr::Ident(_))
                        && matches!(e.as_ref(), Expr::Object(_)))
                    {
                        self.visit_expr(t);
                    }
                    self.visit_expr(e);
                }
                Expr::Assign(AssignTarget::Ident(id), rhs)
                | Expr::CompoundAssign(_, AssignTarget::Ident(id), rhs) => {
                    self.mark_bad(id);
                    self.visit_expr(rhs);
                }
                Expr::Ident(id) => {
                    self.mark_bad(id);
                }
                _ => jsast::walk_expr(self, expr),
            }
        }
    }
    Scan {
        stmt_idx,
        watch_bases,
        last_bad,
        remaining,
    }
    .visit_stmt(stmt);
}

fn walk_slot_fuse_blocks_mut(stmts: &mut Vec<Stmt>, ctx: &mut SlotFuseCtx<'_>) -> bool {
    let mut changed = fuse_local_slot_offset_derefs_in_block(stmts, ctx);
    let len = stmts.len();

    // Pre-scan candidate block-scoped hoisted aliases `T = b.$b; U = b.$o;` and determine via a
    // single O(S) backward suffix scan over `stmts` which candidates have zero writes to `T` and
    // zero escapes/writes to `b` in `stmts[i + 1..]`.
    struct AliasCand {
        stmt_idx: usize,
        lhs: String,
        base: String,
        tag: &'static str,
    }
    let mut alias_cands: Vec<AliasCand> = Vec::new();
    if len >= 2 {
        for (i, stmt) in stmts[..len - 1].iter().enumerate() {
            let assign = match stmt {
                Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(lhs), rhs)) => {
                    Some((lhs.as_str(), rhs.as_ref()))
                }
                Stmt::Let(lhs, Some(rhs)) | Stmt::Const(lhs, rhs) => Some((lhs.as_str(), rhs)),
                _ => None,
            };
            if let Some((lhs, Expr::Member(obj, prop))) = assign {
                let tag: Option<&'static str> = if prop == ptr::BUF {
                    Some(ptr::BUF)
                } else if prop == ptr::OFF {
                    Some(ptr::OFF)
                } else {
                    None
                };
                if let (Some(tag), Expr::Ident(base)) = (tag, obj.as_ref()) {
                    if ctx.local_names.contains(lhs)
                        && !ctx.hoisted_aliases.contains_key(lhs)
                        && ctx
                            .rw
                            .usage
                            .get(lhs)
                            .is_some_and(|u| !u.in_closure && !u.shadowed)
                        && ctx
                            .rw
                            .usage
                            .get(base)
                            .is_none_or(|bu| !bu.in_closure && !bu.shadowed)
                    {
                        alias_cands.push(AliasCand {
                            stmt_idx: i,
                            lhs: lhs.to_owned(),
                            base: base.clone(),
                            tag,
                        });
                    }
                }
            }
        }
    }

    let mut approved_aliases: Vec<(usize, String, String, &'static str)> = Vec::new();
    if !alias_cands.is_empty() {
        let mut watch_writes: HashMap<&str, usize> = HashMap::new();
        let mut watch_bases: HashMap<&str, usize> = HashMap::new();
        for c in &alias_cands {
            let next_w = watch_writes.len();
            watch_writes.entry(c.lhs.as_str()).or_insert(next_w);
            let next_b = watch_bases.len();
            watch_bases.entry(c.base.as_str()).or_insert(next_b);
        }
        let mut last_write: Vec<Option<usize>> = vec![None; watch_writes.len()];
        let mut last_base_bad: Vec<Option<usize>> = vec![None; watch_bases.len()];
        let mut rem_writes = last_write.len();
        let mut rem_bases = last_base_bad.len();
        let mut last_raw: Option<usize> = None;

        let min_i = alias_cands[0].stmt_idx;
        for j in (min_i + 1..len).rev() {
            if rem_writes > 0 || last_raw.is_none() {
                let res =
                    visit_local_writes_stmts(std::slice::from_ref(&stmts[j]), |name, _, _| {
                        if let Some(&idx) = watch_writes.get(name) {
                            if last_write[idx].is_none() {
                                last_write[idx] = Some(j);
                                rem_writes -= 1;
                            }
                        }
                    });
                if res.has_raw && last_raw.is_none() {
                    last_raw = Some(j);
                    rem_writes = 0;
                }
            }
            if rem_bases > 0 {
                mark_slot_base_escapes_or_writes_in_stmt(
                    &stmts[j],
                    j,
                    &watch_bases,
                    &mut last_base_bad,
                    &mut rem_bases,
                );
            }
            if rem_writes == 0 && rem_bases == 0 && last_raw.is_some() {
                break;
            }
        }

        for c in &alias_cands {
            let raw_after = last_raw.is_some_and(|r| r > c.stmt_idx);
            let lhs_written_after =
                last_write[watch_writes[c.lhs.as_str()]].is_some_and(|w| w > c.stmt_idx);
            let base_bad_after =
                last_base_bad[watch_bases[c.base.as_str()]].is_some_and(|b| b > c.stmt_idx);
            if !raw_after && !lhs_written_after && !base_bad_after {
                approved_aliases.push((c.stmt_idx, c.lhs.clone(), c.base.clone(), c.tag));
            }
        }
    }

    let mut added_local_aliases: Vec<(String, Option<(String, &'static str)>)> = Vec::new();
    let mut alias_cursor = 0usize;
    for (i, stmt) in stmts.iter_mut().enumerate() {
        if alias_cursor < approved_aliases.len() && approved_aliases[alias_cursor].0 == i {
            let (_, lhs, base, tag) = &approved_aliases[alias_cursor];
            alias_cursor += 1;
            if !ctx.hoisted_aliases.contains_key(lhs.as_str()) {
                let prev = ctx
                    .hoisted_aliases
                    .insert(lhs.clone(), (base.clone(), *tag));
                added_local_aliases.push((lhs.clone(), prev));
            }
        }
        match stmt {
            Stmt::FunctionDecl { .. } => {}
            Stmt::Block(inner) | Stmt::While(_, inner) | Stmt::LoopForever(inner) => {
                changed |= walk_slot_fuse_blocks_mut(inner, ctx);
            }
            Stmt::If(_, then_b, else_b) => {
                changed |= walk_slot_fuse_blocks_mut(then_b, ctx);
                if let Some(eb) = else_b {
                    changed |= walk_slot_fuse_blocks_mut(eb, ctx);
                }
            }
            Stmt::Labeled(_, inner) => {
                let mut tmp = vec![std::mem::replace(inner.as_mut(), Stmt::Block(Vec::new()))];
                changed |= walk_slot_fuse_blocks_mut(&mut tmp, ctx);
                **inner = tmp.pop().unwrap_or_else(|| Stmt::Block(Vec::new()));
            }
            Stmt::Switch(_, cases) => {
                for c in cases {
                    changed |= walk_slot_fuse_blocks_mut(c.body_mut(), ctx);
                }
            }
            Stmt::TryCatch { body, handler, .. } => {
                changed |= walk_slot_fuse_blocks_mut(body, ctx);
                changed |= walk_slot_fuse_blocks_mut(handler, ctx);
            }
            _ => {}
        }
    }
    for (k, prev) in added_local_aliases.into_iter().rev() {
        match prev {
            Some(old) => {
                ctx.hoisted_aliases.insert(k, old);
            }
            None => {
                ctx.hoisted_aliases.remove(&k);
            }
        }
    }
    changed
}

/// Fuses local zero-guarded slot offsets (`v = (u = ..., u === 0 ? base : { $b: B, $o: O + u })`)
/// and plain 2-field slot literals (`v = { $b: B, $o: O }`) directly into their `v.$b[v.$o]`
/// reads and writes, eliminating temporary slot object allocations.
#[cfg(test)]
pub(in super::super) fn fuse_local_slot_offset_derefs(
    body: &mut Vec<Stmt>,
    local_names: &HashSet<String>,
) -> bool {
    let empty = HashSet::new();
    fuse_local_slot_offset_derefs_with_slices(body, local_names, &empty)
}

/// Slice-facts-aware entry point for [`fuse_local_slot_offset_derefs`].
pub(in super::super) fn fuse_local_slot_offset_derefs_with_slices(
    body: &mut Vec<Stmt>,
    local_names: &HashSet<String>,
    immutable_slices: &HashSet<String>,
) -> bool {
    let has_slot_obj = any_local_expr_in_stmts(body, |e| match_plain_2field_slot(e).is_some());
    if !has_slot_obj {
        return false;
    }

    let mut any_changed = false;
    // Fixed-point loop (bounded to 3 passes) so eliminating an inner slot offset can expose
    // dead outer slots or adjacent offsets cleanly.
    for _ in 0..3 {
        let rw = scan_local_rw_usage(body, Some(local_names));
        if rw.has_raw {
            break;
        }
        let has_try = body_has_try_catch(body);
        let string_off_locals = collect_string_off_slot_locals(body);
        let hoisted_aliases =
            collect_immutable_hoisted_slot_aliases(body, local_names, &rw, immutable_slices);
        let (immutable_slot_bases, zero_off_bases) =
            collect_immutable_slot_bases(body, local_names, &rw);
        let proven_num_locals = collect_proven_number_locals(body, local_names, &rw);
        let mut ctx = SlotFuseCtx {
            local_names,
            rw,
            has_try,
            string_off_locals,
            hoisted_aliases,
            immutable_slot_bases,
            zero_off_bases,
            proven_num_locals,
        };

        let pass_changed = walk_slot_fuse_blocks_mut(body, &mut ctx);

        if !pass_changed {
            break;
        }
        any_changed = true;
    }

    any_changed
}

fn fuse_local_slot_offset_derefs_in_block(block: &mut Vec<Stmt>, ctx: &SlotFuseCtx<'_>) -> bool {
    let local_names = ctx.local_names;
    let rw = &ctx.rw;
    let has_try = ctx.has_try;
    let string_off_locals = &ctx.string_off_locals;
    let hoisted_aliases = &ctx.hoisted_aliases;
    let immutable_slot_bases = &ctx.immutable_slot_bases;
    let zero_off_bases = &ctx.zero_off_bases;
    let proven_num_locals = &ctx.proven_num_locals;

    let mut pass_changed = false;
    // First, fuse single-def slot offsets defined inside a `for (;;)` loop whose remaining
    // derefs occur inside the loop and immediately after the loop exits via `break`.
    if !has_try && fuse_post_loop_slot_offset_derefs_in_block(block, ctx) {
        pass_changed = true;
    }

    let mut idx = 0usize;
    while idx < block.len() {
        let Some((v, mut matched)) = (match &block[idx] {
            Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(v), rhs))
                if local_names.contains(v)
                    && rw
                        .usage
                        .get(v)
                        .is_some_and(|u| u.reads >= 2 && !u.in_closure && !u.shadowed) =>
            {
                match_slot_def_rhs(rhs, v, local_names, rw, string_off_locals, hoisted_aliases)
                    .map(|m| (v.clone(), m))
            }
            _ => None,
        }) else {
            idx += 1;
            continue;
        };
        matched.simplify_zero_base_off(zero_off_bases, hoisted_aliases);

        let v_usage = &rw.usage[&v];
        let single_def_fn = v_usage.writes == 1;

        // Walk forward from `idx + 1` to determine the live range of this definition of `v`.
        let mut total_scan = SlotUseScan::default();
        let mut last_use_idx: Option<usize> = None;
        let mut killed_at: Option<usize> = None;
        let mut first_use_unconditional = false;
        let mut seen_control_before_use = false;

        for (j, stmt) in block.iter().enumerate().skip(idx + 1) {
            // Check for direct unconditional redefinition `v = rhs;`.
            if let Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(lhs), rhs)) = stmt {
                if lhs == &v {
                    let mut rhs_scan = SlotUseScan::default();
                    rhs_scan.scan_expr(rhs, &v);
                    if rhs_scan.escaped || rhs_scan.ident_writes > 0 {
                        total_scan.escaped = true;
                        break;
                    }
                    if rhs_scan.total_derefs() > 0 {
                        if last_use_idx.is_none()
                            && !seen_control_before_use
                            && expr_unconditionally_derefs(rhs, &v)
                        {
                            first_use_unconditional = true;
                        }
                        total_scan.deref_reads += rhs_scan.deref_reads;
                        total_scan.deref_writes += rhs_scan.deref_writes;
                        last_use_idx = Some(j);
                    }
                    killed_at = Some(j);
                    break;
                }
            }

            let mut stmt_scan = SlotUseScan::default();
            stmt_scan.scan_stmt(stmt, &v);
            if stmt_scan.escaped || stmt_scan.ident_writes > 0 {
                total_scan.escaped = true;
                break;
            }
            if stmt_scan.total_derefs() > 0 {
                if last_use_idx.is_none()
                    && !seen_control_before_use
                    && stmt_unconditionally_derefs(stmt, &v)
                {
                    first_use_unconditional = true;
                }
                total_scan.deref_reads += stmt_scan.deref_reads;
                total_scan.deref_writes += stmt_scan.deref_writes;
                last_use_idx = Some(j);
            }
            if !matches!(stmt, Stmt::ExprStmt(_)) || stmt_has_call_or_throw(stmt) {
                seen_control_before_use = true;
            }
        }

        let Some(last_use) = last_use_idx else {
            idx += 1;
            continue;
        };
        if total_scan.escaped || total_scan.total_derefs() == 0 {
            idx += 1;
            continue;
        }

        // Prove `v` has zero live reads outside `block[idx + 1 ..= last_use]`.
        let dead_after_range = if single_def_fn && total_scan.total_ident_reads() == v_usage.reads {
            true
        } else if let Some(kill_j) = killed_at {
            !has_try && !stmts_have_early_exit(&block[idx + 1..kill_j])
        } else {
            false
        };
        if !dead_after_range {
            idx += 1;
            continue;
        }

        // Exception preservation: if `buf` or `base_off` reads heap properties (could
        // throw TypeError on nullish base), require an unconditional first deref.
        let needs_uncond = expr_reads_heap(&matched.buf) || expr_reads_heap(&matched.base_off);
        if needs_uncond && !first_use_unconditional {
            idx += 1;
            continue;
        }

        // Decide whether to inline `delta_init` directly or preserve `u = delta_init;`.
        let inline_delta_init = if let Some((ref u, ref init)) = matched.delta_bind {
            let u_only_in_def = rw.usage.get(u).is_some_and(|uu| {
                // `u` is read twice in `u === 0 ? base : { $b, $o: off + u }`.
                uu.writes == 1 && uu.reads == 2
            });
            if total_scan.total_derefs() == 1 && u_only_in_def && !expr_has_side_effect(init) {
                let mut init_deps = HashSet::new();
                collect_read_idents_expr(init, &mut init_deps);
                let init_reads_heap = expr_reads_heap(init);
                let init_reads_mut_heap = expr_reads_mutable_heap(init, immutable_slot_bases);
                let mid = &block[idx + 1..last_use];
                let last_stmt = &block[last_use];
                let init_written = stmts_write_any(mid, &init_deps)
                    || stmt_writes_deps_before_deref(
                        last_stmt,
                        &v,
                        &init_deps,
                        killed_at == Some(last_use),
                    );
                let init_heap_clobbered = init_reads_mut_heap
                    && range_has_heap_effect_before_deref(
                        mid,
                        last_stmt,
                        &v,
                        killed_at == Some(last_use),
                    );
                let init_throw_ok = !init_reads_heap || first_use_unconditional;
                if !init_written && !init_heap_clobbered && init_throw_ok {
                    Some(init.clone())
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        };

        // Check dependencies of `buf`, `base_off`, and `delta` are unmodified across
        // `block[idx + 1 ..= last_use]`.
        let mut deps = HashSet::new();
        collect_read_idents_expr(&matched.buf, &mut deps);
        collect_read_idents_expr(&matched.base_off, &mut deps);
        if let Some(ref inlined) = inline_delta_init {
            collect_read_idents_expr(inlined, &mut deps);
        } else if let Some(ref d) = matched.delta {
            collect_read_idents_expr(d, &mut deps);
        }

        // Ensure no ident in `deps` is shadowed anywhere in the function.
        if deps
            .iter()
            .any(|d| rw.usage.get(d).is_some_and(|du| du.shadowed))
        {
            idx += 1;
            continue;
        }

        let mid = &block[idx + 1..last_use];
        let last_stmt = &block[last_use];
        if stmts_write_any(mid, &deps)
            || stmt_writes_deps_before_deref(last_stmt, &v, &deps, killed_at == Some(last_use))
        {
            idx += 1;
            continue;
        }

        let reads_mut_heap = expr_reads_mutable_heap(&matched.buf, immutable_slot_bases)
            || expr_reads_mutable_heap(&matched.base_off, immutable_slot_bases)
            || inline_delta_init
                .as_ref()
                .is_some_and(|e| expr_reads_mutable_heap(e, immutable_slot_bases))
            || (inline_delta_init.is_none()
                && matched
                    .delta
                    .as_ref()
                    .is_some_and(|e| expr_reads_mutable_heap(e, immutable_slot_bases)));
        if reads_mut_heap
            && range_has_heap_effect_before_deref(mid, last_stmt, &v, killed_at == Some(last_use))
        {
            idx += 1;
            continue;
        }

        // If `v` is killed at `last_use` (`v = ... v.$b[v.$o] ...`), rewrite only the RHS
        // of `block[last_use]`; otherwise rewrite `block[idx + 1 ..= last_use]`.
        let total_off = matched.total_off(inline_delta_init.as_ref(), proven_num_locals);
        let mut rewrote_count = 0usize;
        for stmt in &mut block[idx + 1..last_use] {
            rewrote_count += rewrite_slot_derefs_stmt(stmt, &v, &matched.buf, &total_off);
        }
        if killed_at == Some(last_use) {
            if let Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(_), rhs)) = &mut block[last_use]
            {
                rewrote_count += rewrite_slot_derefs_expr(rhs, &v, &matched.buf, &total_off);
            }
        } else {
            rewrote_count +=
                rewrite_slot_derefs_stmt(&mut block[last_use], &v, &matched.buf, &total_off);
        }
        debug_assert_eq!(rewrote_count, total_scan.total_derefs());

        // Replace or delete `block[idx]`.
        if inline_delta_init.is_none() {
            if let Some((u, init)) = matched.delta_bind {
                block[idx] = Stmt::ExprStmt(jsast::assign(AssignTarget::ident(u), init));
                idx += 1;
            } else {
                block.remove(idx);
            }
        } else {
            block.remove(idx);
        }
        pass_changed = true;
    }

    pass_changed
}

fn stmt_has_call_or_throw(stmt: &Stmt) -> bool {
    match stmt {
        Stmt::ExprStmt(e) => expr_has_call(e),
        _ => true,
    }
}

/// Fuses single-write slot-offset locals defined inside a `for (;;)` loop whose remaining uses are
/// strictly `v.$b[v.$o]` inside the loop body and in the immediately following sibling statements
/// after the loop exits via `break`.
fn fuse_post_loop_slot_offset_derefs_in_block(block: &mut [Stmt], ctx: &SlotFuseCtx<'_>) -> bool {
    let local_names = ctx.local_names;
    let rw = &ctx.rw;
    let string_off_locals = &ctx.string_off_locals;
    let hoisted_aliases = &ctx.hoisted_aliases;
    let immutable_slot_bases = &ctx.immutable_slot_bases;
    let zero_off_bases = &ctx.zero_off_bases;
    let proven_num_locals = &ctx.proven_num_locals;
    let mut any_changed = false;
    for k in 0..block.len() {
        if k + 1 >= block.len() {
            break;
        }
        let outer_label: Option<String> = match &block[k] {
            Stmt::LoopForever(_) => None,
            Stmt::Labeled(lbl, inner) if matches!(inner.as_ref(), Stmt::LoopForever(_)) => {
                Some(lbl.clone())
            }
            _ => continue,
        };
        let loop_len = match &block[k] {
            Stmt::LoopForever(body) => body.len(),
            Stmt::Labeled(_, inner) => match inner.as_ref() {
                Stmt::LoopForever(body) => body.len(),
                _ => continue,
            },
            _ => continue,
        };
        if loop_len == 0 {
            continue;
        }

        let mut idx = 0usize;
        while idx < {
            match &block[k] {
                Stmt::LoopForever(body) => body.len(),
                Stmt::Labeled(_, inner) => match inner.as_ref() {
                    Stmt::LoopForever(body) => body.len(),
                    _ => 0,
                },
                _ => 0,
            }
        } {
            let (head, tail) = block.split_at_mut(k + 1);
            let loop_body = match &mut head[k] {
                Stmt::LoopForever(body) => body,
                Stmt::Labeled(_, inner) => match inner.as_mut() {
                    Stmt::LoopForever(body) => body,
                    _ => break,
                },
                _ => break,
            };

            let Some((v, mut matched)) = (match &loop_body[idx] {
                Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(v), rhs))
                    if local_names.contains(v)
                        && rw.usage.get(v).is_some_and(|u| {
                            u.writes == 1 && u.reads >= 2 && !u.in_closure && !u.shadowed
                        }) =>
                {
                    match_slot_def_rhs(rhs, v, local_names, rw, string_off_locals, hoisted_aliases)
                        .map(|m| (v.clone(), m))
                }
                _ => None,
            }) else {
                idx += 1;
                continue;
            };
            matched.simplify_zero_base_off(zero_off_bases, hoisted_aliases);

            // No read of `v` or `break` exiting this loop may precede the definition at `idx`.
            if count_ident_reads_stmts(&loop_body[..idx], &v) > 0
                || stmts_can_break_outer(&loop_body[..idx], outer_label.as_deref())
            {
                idx += 1;
                continue;
            }

            let mut deps = HashSet::new();
            collect_read_idents_expr(&matched.buf, &mut deps);
            collect_read_idents_expr(&matched.base_off, &mut deps);
            if let Some(ref d) = matched.delta {
                collect_read_idents_expr(d, &mut deps);
            }
            if deps.contains(&v)
                || deps
                    .iter()
                    .any(|d| rw.usage.get(d).is_some_and(|du| du.shadowed))
            {
                idx += 1;
                continue;
            }

            let needs_uncond = expr_reads_heap(&matched.buf) || expr_reads_heap(&matched.base_off);
            let reads_mut_heap = expr_reads_mutable_heap(&matched.buf, immutable_slot_bases)
                || expr_reads_mutable_heap(&matched.base_off, immutable_slot_bases)
                || matched
                    .delta
                    .as_ref()
                    .is_some_and(|d| expr_reads_mutable_heap(d, immutable_slot_bases));

            // Validate all statements after `idx` in `loop_body`.
            let mut loop_scan = SlotUseScan::default();
            let mut first_use_unconditional = false;
            let mut seen_control_before_use = false;
            let mut seen_deps_write = false;
            let mut seen_heap_effect = false;
            let mut break_had_heap_effect = false;
            let mut loop_ok = true;

            for stmt in &loop_body[idx + 1..] {
                let mut stmt_scan = SlotUseScan::default();
                stmt_scan.scan_stmt(stmt, &v);
                if stmt_scan.escaped || stmt_scan.ident_writes > 0 {
                    loop_ok = false;
                    break;
                }
                let has_deref = stmt_scan.total_derefs() > 0;
                let can_break =
                    stmts_can_break_outer(std::slice::from_ref(stmt), outer_label.as_deref());
                let writes_deps = stmts_write_any(std::slice::from_ref(stmt), &deps);

                if seen_deps_write && (has_deref || can_break) {
                    loop_ok = false;
                    break;
                }
                if can_break && writes_deps {
                    loop_ok = false;
                    break;
                }
                if has_deref && stmt_writes_deps_before_deref(stmt, &v, &deps, false) {
                    loop_ok = false;
                    break;
                }
                if reads_mut_heap {
                    match check_stmts_heap_effect_before_deref(
                        std::slice::from_ref(stmt),
                        &v,
                        seen_heap_effect,
                    ) {
                        Ok(next_eff) => {
                            if can_break
                                && (seen_heap_effect
                                    || stmts_have_heap_write_or_call(std::slice::from_ref(stmt)))
                            {
                                break_had_heap_effect = true;
                            }
                            seen_heap_effect = next_eff;
                        }
                        Err(()) => {
                            loop_ok = false;
                            break;
                        }
                    }
                }

                if has_deref {
                    if loop_scan.total_derefs() == 0
                        && !seen_control_before_use
                        && stmt_unconditionally_derefs(stmt, &v)
                    {
                        first_use_unconditional = true;
                    }
                    loop_scan.deref_reads += stmt_scan.deref_reads;
                    loop_scan.deref_writes += stmt_scan.deref_writes;
                }
                if !matches!(stmt, Stmt::ExprStmt(_)) || stmt_has_call_or_throw(stmt) {
                    seen_control_before_use = true;
                }
                if writes_deps {
                    seen_deps_write = true;
                }
            }
            if !loop_ok || (needs_uncond && !first_use_unconditional) {
                idx += 1;
                continue;
            }

            // Scan post-loop sibling statements `tail` (`block[k + 1 ..]`).
            let mut post_scan = SlotUseScan::default();
            let mut post_last_use: Option<usize> = None;
            let mut post_ok = true;
            for (j, stmt) in tail.iter().enumerate() {
                let mut stmt_scan = SlotUseScan::default();
                stmt_scan.scan_stmt(stmt, &v);
                if stmt_scan.escaped || stmt_scan.ident_writes > 0 {
                    post_ok = false;
                    break;
                }
                if stmt_scan.total_derefs() > 0 {
                    post_scan.deref_reads += stmt_scan.deref_reads;
                    post_scan.deref_writes += stmt_scan.deref_writes;
                    post_last_use = Some(j);
                }
            }
            let Some(post_last) = post_last_use.filter(|_| post_ok) else {
                idx += 1;
                continue;
            };
            if loop_scan.total_ident_reads() + post_scan.total_ident_reads() != rw.usage[&v].reads {
                idx += 1;
                continue;
            }

            let post_mid = &tail[..post_last];
            let post_final = &tail[post_last];
            if stmts_write_any(post_mid, &deps)
                || stmt_writes_deps_before_deref(post_final, &v, &deps, false)
            {
                idx += 1;
                continue;
            }
            if reads_mut_heap
                && (break_had_heap_effect
                    || range_has_heap_effect_before_deref(post_mid, post_final, &v, false))
            {
                idx += 1;
                continue;
            }

            // Rewrite all derefs inside `loop_body[idx + 1 ..]` and `tail[..=post_last]`.
            let total_off = matched.total_off(None, proven_num_locals);
            let mut rewrote = 0usize;
            for stmt in &mut loop_body[idx + 1..] {
                rewrote += rewrite_slot_derefs_stmt(stmt, &v, &matched.buf, &total_off);
            }
            for stmt in &mut tail[..=post_last] {
                rewrote += rewrite_slot_derefs_stmt(stmt, &v, &matched.buf, &total_off);
            }
            debug_assert_eq!(rewrote, loop_scan.total_derefs() + post_scan.total_derefs());

            if let Some((u, init)) = matched.delta_bind {
                loop_body[idx] = Stmt::ExprStmt(jsast::assign(AssignTarget::ident(u), init));
                idx += 1;
            } else {
                loop_body.remove(idx);
            }
            any_changed = true;
        }
    }
    any_changed
}

/// Checks whether evaluating `stmts` can write any ident in `deps` BEFORE or DURING any
/// `var.$b[var.$o]` deref inside `stmts`. Returns `Ok(dep_written_after)` when safe (never
/// writing a dep before a deref), or `Err(())` when a dep write could precede/interfere with a
/// deref.
fn check_stmts_deps_write_before_deref(
    stmts: &[Stmt],
    var: &str,
    deps: &HashSet<String>,
    mut seen_write: bool,
) -> Result<bool, ()> {
    for stmt in stmts {
        match stmt {
            Stmt::FunctionDecl { .. } | Stmt::Loc(_) | Stmt::Comment(_) => {}
            Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(lhs), rhs)) => {
                // JS evaluates `rhs` completely before writing `lhs`.
                if seen_write {
                    if expr_has_deref(rhs, var) {
                        return Err(());
                    }
                } else if expr_writes_any(rhs, deps) && expr_has_deref(rhs, var) {
                    return Err(());
                }
                if deps.contains(lhs) || expr_writes_any(rhs, deps) {
                    seen_write = true;
                }
            }
            Stmt::ExprStmt(expr) => {
                if seen_write {
                    if expr_has_deref(expr, var) {
                        return Err(());
                    }
                } else if expr_writes_any(expr, deps) && expr_has_deref(expr, var) {
                    return Err(());
                }
                if expr_writes_any(expr, deps) {
                    seen_write = true;
                }
            }
            Stmt::If(cond, then_stmts, else_stmts) => {
                if seen_write {
                    if expr_has_deref(cond, var) {
                        return Err(());
                    }
                } else if expr_writes_any(cond, deps) && expr_has_deref(cond, var) {
                    return Err(());
                }
                let cond_written = seen_write || expr_writes_any(cond, deps);
                let then_after =
                    check_stmts_deps_write_before_deref(then_stmts, var, deps, cond_written)?;
                let else_after = match else_stmts {
                    Some(es) => check_stmts_deps_write_before_deref(es, var, deps, cond_written)?,
                    None => cond_written,
                };
                seen_write = then_after || else_after;
            }
            Stmt::Block(inner) => {
                seen_write = check_stmts_deps_write_before_deref(inner, var, deps, seen_write)?;
            }
            Stmt::Labeled(_, inner) => {
                seen_write = check_stmts_deps_write_before_deref(
                    std::slice::from_ref(inner.as_ref()),
                    var,
                    deps,
                    seen_write,
                )?;
            }
            Stmt::Return(Some(expr)) | Stmt::Throw(expr) => {
                if seen_write {
                    if expr_has_deref(expr, var) {
                        return Err(());
                    }
                } else if expr_writes_any(expr, deps) && expr_has_deref(expr, var) {
                    return Err(());
                }
                return Ok(false);
            }
            Stmt::Return(None) | Stmt::Break(_) | Stmt::Continue(_) => {
                return Ok(false);
            }
            other => {
                let mut scan = SlotUseScan::default();
                scan.scan_stmt(other, var);
                let writes = stmts_write_any(std::slice::from_ref(other), deps);
                if scan.total_derefs() > 0 && (seen_write || writes) {
                    return Err(());
                }
                if writes {
                    seen_write = true;
                }
            }
        }
    }
    Ok(seen_write)
}

/// Checks whether `stmt` writes any ident in `deps` BEFORE or DURING any `var.$b[var.$o]` deref.
/// Allows trailing dep updates (such as loop-index `u = p; continue;` after the last deref inside
/// a branch arm) as well as plain `x = rhs;` where `rhs` does not write `deps`.
fn stmt_writes_deps_before_deref(
    stmt: &Stmt,
    var: &str,
    deps: &HashSet<String>,
    last_is_self_kill: bool,
) -> bool {
    if last_is_self_kill {
        let Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(_), rhs)) = stmt else {
            return true;
        };
        return expr_writes_any(rhs, deps);
    }
    check_stmts_deps_write_before_deref(std::slice::from_ref(stmt), var, deps, false).is_err()
}

// =============================================================================================
// Pass 1b: Fuse nullable read-only field-ref slots (`null` or `{ $b: non_null_obj, $o: "prop" }`)
// =============================================================================================

/// Matches `x === null` / `null === x` (returning `Some((x, true))`) or `x !== null` /
/// `null !== x` (returning `Some((x, false))`).
fn match_ident_null_cmp(expr: &Expr) -> Option<(&str, bool)> {
    let Expr::Binary(op @ (BinOp::StrictEq | BinOp::StrictNe), l, r) = expr else {
        return None;
    };
    let is_eq = *op == BinOp::StrictEq;
    match (l.as_ref(), r.as_ref()) {
        (Expr::Ident(id), Expr::Null) | (Expr::Null, Expr::Ident(id)) => Some((id.as_str(), is_eq)),
        _ => None,
    }
}

struct NullableSlotWriteAudit<'a> {
    local_names: &'a HashSet<String>,
    rw: &'a LocalRwSummary,
    total_decls: &'a HashMap<String, usize>,
    disqualified: HashSet<String>,
    prop_by_var: BTreeMap<String, String>,
    seen_writes: HashMap<String, usize>,
    guards: Vec<(String, Option<Expr>)>,
}

impl NullableSlotWriteAudit<'_> {
    fn is_candidate_local(&self, name: &str) -> bool {
        self.local_names.contains(name)
            && !self.disqualified.contains(name)
            && self.total_decls.get(name).copied() == Some(1)
            && self
                .rw
                .usage
                .get(name)
                .is_some_and(|u| u.writes >= 1 && u.reads >= 2 && !u.in_closure && !u.shadowed)
    }

    fn prove_non_null_replacement(&self, obj: &Expr, var: &str) -> Option<Expr> {
        if matches!(obj, Expr::Object(_) | Expr::Array(_) | Expr::New(..)) {
            return Some(obj.clone());
        }
        for (guard_id, guard_rhs) in self.guards.iter().rev() {
            if guard_id == var {
                continue;
            }
            if matches!(obj, Expr::Ident(id) if id == guard_id) {
                return Some(Expr::Ident(guard_id.clone()));
            }
            if guard_rhs.as_ref().is_some_and(|prev| prev == obj) {
                return Some(Expr::Ident(guard_id.clone()));
            }
        }
        None
    }

    fn check_assign(&mut self, name: &str, rhs: &Expr) {
        if !self.local_names.contains(name) {
            return;
        }
        *self.seen_writes.entry(name.to_owned()).or_default() += 1;
        if !self.is_candidate_local(name) {
            self.disqualified.insert(name.to_owned());
            return;
        }
        if matches!(rhs, Expr::Null) {
            return;
        }
        let Some((obj, Expr::Str(prop))) = match_plain_2field_slot(rhs) else {
            self.disqualified.insert(name.to_owned());
            return;
        };
        if prop == "__proto__" || expr_has_side_effect(obj) {
            self.disqualified.insert(name.to_owned());
            return;
        }
        if self.prove_non_null_replacement(obj, name).is_none() {
            self.disqualified.insert(name.to_owned());
            return;
        }
        match self.prop_by_var.get(name) {
            Some(existing) if existing != prop => {
                self.disqualified.insert(name.to_owned());
            }
            Some(_) => {}
            None => {
                self.prop_by_var.insert(name.to_owned(), prop.clone());
            }
        }
    }

    fn invalidate_guards_for_stmt(&mut self, stmt: &Stmt) {
        if self.guards.is_empty() {
            return;
        }
        let mut written = HashSet::new();
        let res = visit_local_writes_stmts(std::slice::from_ref(stmt), |name, _, _| {
            written.insert(name.to_owned());
        });
        let heap_eff = stmts_have_heap_write_or_call(std::slice::from_ref(stmt)) || res.has_raw;
        self.guards.retain_mut(|(guard_id, guard_rhs)| {
            if written.contains(guard_id) {
                return false;
            }
            if let Some(prev) = guard_rhs {
                let mut deps = HashSet::new();
                collect_read_idents_expr(prev, &mut deps);
                if (heap_eff && expr_reads_heap(prev)) || deps.iter().any(|d| written.contains(d)) {
                    *guard_rhs = None;
                }
            }
            true
        });
    }

    fn walk_stmts(&mut self, stmts: &[Stmt]) {
        let saved_guards = self.guards.clone();
        let mut last_assign: Option<(String, Expr)> = None;
        for stmt in stmts {
            match stmt {
                Stmt::FunctionDecl { .. } => {}
                Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(name), rhs)) => {
                    self.check_assign(name, rhs);
                    self.invalidate_guards_for_stmt(stmt);
                    let record = !expr_has_side_effect(rhs)
                        && self.local_names.contains(name)
                        && self
                            .rw
                            .usage
                            .get(name)
                            .is_some_and(|u| !u.in_closure && !u.shadowed);
                    last_assign = record.then(|| (name.clone(), rhs.as_ref().clone()));
                }
                Stmt::Let(name, Some(rhs)) | Stmt::Const(name, rhs) => {
                    self.check_assign(name, rhs);
                    self.invalidate_guards_for_stmt(stmt);
                    let record = !expr_has_side_effect(rhs)
                        && self.local_names.contains(name)
                        && self
                            .rw
                            .usage
                            .get(name)
                            .is_some_and(|u| !u.in_closure && !u.shadowed);
                    last_assign = record.then(|| (name.clone(), rhs.clone()));
                }
                Stmt::If(cond, then_b, else_b) => {
                    let null_cmp = match_ident_null_cmp(cond);
                    let prev_rhs = null_cmp.and_then(|(gid, _)| {
                        last_assign
                            .as_ref()
                            .filter(|(ln, _)| ln == gid)
                            .map(|(_, e)| e.clone())
                    });
                    let pushed_then = match null_cmp {
                        Some((gid, false)) => {
                            self.guards.push((gid.to_owned(), prev_rhs.clone()));
                            true
                        }
                        _ => false,
                    };
                    self.walk_stmts(then_b);
                    if pushed_then {
                        self.guards.pop();
                    }
                    if let Some(es) = else_b {
                        let pushed_else = match null_cmp {
                            Some((gid, true)) => {
                                self.guards.push((gid.to_owned(), prev_rhs));
                                true
                            }
                            _ => false,
                        };
                        self.walk_stmts(es);
                        if pushed_else {
                            self.guards.pop();
                        }
                    }
                    self.invalidate_guards_for_stmt(stmt);
                    last_assign = None;
                }
                Stmt::Block(inner) => {
                    self.walk_stmts(inner);
                    self.invalidate_guards_for_stmt(stmt);
                    last_assign = None;
                }
                Stmt::Labeled(_, inner) => {
                    self.walk_stmts(std::slice::from_ref(inner.as_ref()));
                    self.invalidate_guards_for_stmt(stmt);
                    last_assign = None;
                }
                Stmt::While(_, inner) | Stmt::LoopForever(inner) => {
                    let outer = std::mem::take(&mut self.guards);
                    self.walk_stmts(inner);
                    self.guards = outer;
                    self.invalidate_guards_for_stmt(stmt);
                    last_assign = None;
                }
                Stmt::Switch(_, cases) => {
                    for case in cases {
                        self.walk_stmts(case.body());
                    }
                    self.invalidate_guards_for_stmt(stmt);
                    last_assign = None;
                }
                Stmt::TryCatch {
                    body: tb,
                    handler: hb,
                    ..
                } => {
                    let outer = std::mem::take(&mut self.guards);
                    self.walk_stmts(tb);
                    self.walk_stmts(hb);
                    self.guards = outer;
                    self.invalidate_guards_for_stmt(stmt);
                    last_assign = None;
                }
                _ => {
                    self.invalidate_guards_for_stmt(stmt);
                    last_assign = None;
                }
            }
        }
        self.guards = saved_guards;
    }
}

struct NullableSlotReadAudit<'a> {
    cands: &'a mut BTreeMap<String, String>,
    deref_counts: HashMap<String, usize>,
}

impl Visit for NullableSlotReadAudit<'_> {
    fn visit_stmt(&mut self, stmt: &Stmt) {
        if !matches!(stmt, Stmt::FunctionDecl { .. }) {
            jsast::walk_stmt(self, stmt);
        }
    }

    fn visit_expr(&mut self, expr: &Expr) {
        match expr {
            Expr::Arrow(..) => {}
            Expr::Index(obj, idx) => {
                if let (Expr::Member(b_obj, b_prop), Expr::Member(o_obj, o_prop)) =
                    (obj.as_ref(), idx.as_ref())
                {
                    if b_prop == ptr::BUF && o_prop == ptr::OFF {
                        if let (Expr::Ident(b_id), Expr::Ident(o_id)) =
                            (b_obj.as_ref(), o_obj.as_ref())
                        {
                            if b_id == o_id && self.cands.contains_key(b_id) {
                                *self.deref_counts.entry(b_id.clone()).or_default() += 1;
                                return;
                            }
                        }
                    }
                }
                self.visit_expr(obj);
                self.visit_expr(idx);
            }
            Expr::Binary(BinOp::StrictEq | BinOp::StrictNe, l, r) => {
                if let (Expr::Ident(id), Expr::Null) | (Expr::Null, Expr::Ident(id)) =
                    (l.as_ref(), r.as_ref())
                {
                    if self.cands.contains_key(id) {
                        return;
                    }
                }
                self.visit_expr(l);
                self.visit_expr(r);
            }
            Expr::Assign(AssignTarget::Ident(_), rhs) => {
                self.visit_expr(rhs);
            }
            Expr::Ident(id) => {
                self.cands.remove(id);
            }
            _ => jsast::walk_expr(self, expr),
        }
    }
}

struct NullableFieldRewriter<'a> {
    cands: &'a BTreeMap<String, String>,
    local_names: &'a HashSet<String>,
    rw: &'a LocalRwSummary,
    guards: Vec<(String, Option<Expr>)>,
    changed: bool,
}

impl NullableFieldRewriter<'_> {
    fn prove_non_null_replacement(&self, obj: &Expr, var: &str) -> Option<Expr> {
        if matches!(obj, Expr::Object(_) | Expr::Array(_) | Expr::New(..)) {
            return Some(obj.clone());
        }
        for (guard_id, guard_rhs) in self.guards.iter().rev() {
            if guard_id == var {
                continue;
            }
            if matches!(obj, Expr::Ident(id) if id == guard_id) {
                return Some(Expr::Ident(guard_id.clone()));
            }
            if guard_rhs.as_ref().is_some_and(|prev| prev == obj) {
                return Some(Expr::Ident(guard_id.clone()));
            }
        }
        None
    }

    fn rewrite_derefs_expr(&mut self, expr: &mut Expr) {
        struct DerefRw<'a> {
            cands: &'a BTreeMap<String, String>,
            changed: bool,
        }
        impl VisitMut for DerefRw<'_> {
            fn visit_stmt_mut(&mut self, stmt: &mut Stmt) {
                if !matches!(stmt, Stmt::FunctionDecl { .. }) {
                    jsast::walk_stmt_mut(self, stmt);
                }
            }
            fn visit_expr_mut(&mut self, expr: &mut Expr) {
                if matches!(expr, Expr::Arrow(..)) {
                    return;
                }
                if let Expr::Index(obj, idx) = expr {
                    if let (Expr::Member(b_obj, b_prop), Expr::Member(o_obj, o_prop)) =
                        (obj.as_ref(), idx.as_ref())
                    {
                        if b_prop == ptr::BUF && o_prop == ptr::OFF {
                            if let (Expr::Ident(b_id), Expr::Ident(o_id)) =
                                (b_obj.as_ref(), o_obj.as_ref())
                            {
                                if b_id == o_id {
                                    if let Some(prop) = self.cands.get(b_id) {
                                        *expr = jsast::index(
                                            jsast::id(b_id),
                                            jsast::string(prop.as_str()),
                                        );
                                        self.changed = true;
                                        return;
                                    }
                                }
                            }
                        }
                    }
                }
                jsast::walk_expr_mut(self, expr);
            }
        }
        let mut rw = DerefRw {
            cands: self.cands,
            changed: false,
        };
        rw.visit_expr_mut(expr);
        self.changed |= rw.changed;
    }

    fn invalidate_guards_for_stmt(&mut self, stmt: &Stmt) {
        if self.guards.is_empty() {
            return;
        }
        let mut written = HashSet::new();
        let res = visit_local_writes_stmts(std::slice::from_ref(stmt), |name, _, _| {
            written.insert(name.to_owned());
        });
        let heap_eff = stmts_have_heap_write_or_call(std::slice::from_ref(stmt)) || res.has_raw;
        self.guards.retain_mut(|(guard_id, guard_rhs)| {
            if written.contains(guard_id) {
                return false;
            }
            if let Some(prev) = guard_rhs {
                let mut deps = HashSet::new();
                collect_read_idents_expr(prev, &mut deps);
                if (heap_eff && expr_reads_heap(prev)) || deps.iter().any(|d| written.contains(d)) {
                    *guard_rhs = None;
                }
            }
            true
        });
    }

    fn rewrite_stmts(&mut self, stmts: &mut [Stmt]) {
        let saved_guards = self.guards.clone();
        let mut last_assign: Option<(String, Expr)> = None;
        for stmt in stmts.iter_mut() {
            match stmt {
                Stmt::FunctionDecl { .. } => {}
                Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(name), rhs)) => {
                    self.rewrite_derefs_expr(rhs);
                    if self.cands.contains_key(name.as_str()) {
                        if let Some((obj, Expr::Str(_))) = match_plain_2field_slot(rhs) {
                            if let Some(rep) = self.prove_non_null_replacement(obj, name) {
                                *rhs.as_mut() = rep;
                                self.changed = true;
                            }
                        }
                    }
                    let record = !expr_has_side_effect(rhs)
                        && self.local_names.contains(name)
                        && self
                            .rw
                            .usage
                            .get(name)
                            .is_some_and(|u| !u.in_closure && !u.shadowed);
                    let next_last = record.then(|| (name.clone(), rhs.as_ref().clone()));
                    self.invalidate_guards_for_stmt(stmt);
                    last_assign = next_last;
                }
                Stmt::Let(name, Some(rhs)) | Stmt::Const(name, rhs) => {
                    self.rewrite_derefs_expr(rhs);
                    if self.cands.contains_key(name.as_str()) {
                        if let Some((obj, Expr::Str(_))) = match_plain_2field_slot(rhs) {
                            if let Some(rep) = self.prove_non_null_replacement(obj, name) {
                                *rhs = rep;
                                self.changed = true;
                            }
                        }
                    }
                    let record = !expr_has_side_effect(rhs)
                        && self.local_names.contains(name)
                        && self
                            .rw
                            .usage
                            .get(name)
                            .is_some_and(|u| !u.in_closure && !u.shadowed);
                    let next_last = record.then(|| (name.clone(), rhs.clone()));
                    self.invalidate_guards_for_stmt(stmt);
                    last_assign = next_last;
                }
                Stmt::If(cond, then_b, else_b) => {
                    self.rewrite_derefs_expr(cond);
                    let null_cmp =
                        match_ident_null_cmp(cond).map(|(gid, is_eq)| (gid.to_owned(), is_eq));
                    let prev_rhs = null_cmp.as_ref().and_then(|(gid, _)| {
                        last_assign
                            .as_ref()
                            .filter(|(ln, _)| ln == gid)
                            .map(|(_, e)| e.clone())
                    });
                    let pushed_then = match &null_cmp {
                        Some((gid, false)) => {
                            self.guards.push((gid.clone(), prev_rhs.clone()));
                            true
                        }
                        _ => false,
                    };
                    self.rewrite_stmts(then_b);
                    if pushed_then {
                        self.guards.pop();
                    }
                    if let Some(es) = else_b {
                        let pushed_else = match &null_cmp {
                            Some((gid, true)) => {
                                self.guards.push((gid.clone(), prev_rhs));
                                true
                            }
                            _ => false,
                        };
                        self.rewrite_stmts(es);
                        if pushed_else {
                            self.guards.pop();
                        }
                    }
                    self.invalidate_guards_for_stmt(stmt);
                    last_assign = None;
                }
                Stmt::Block(inner) => {
                    self.rewrite_stmts(inner);
                    self.invalidate_guards_for_stmt(stmt);
                    last_assign = None;
                }
                Stmt::Labeled(_, inner) => {
                    self.rewrite_stmts(std::slice::from_mut(inner.as_mut()));
                    self.invalidate_guards_for_stmt(stmt);
                    last_assign = None;
                }
                Stmt::While(cond, inner) => {
                    self.rewrite_derefs_expr(cond);
                    let outer = std::mem::take(&mut self.guards);
                    self.rewrite_stmts(inner);
                    self.guards = outer;
                    self.invalidate_guards_for_stmt(stmt);
                    last_assign = None;
                }
                Stmt::LoopForever(inner) => {
                    let outer = std::mem::take(&mut self.guards);
                    self.rewrite_stmts(inner);
                    self.guards = outer;
                    self.invalidate_guards_for_stmt(stmt);
                    last_assign = None;
                }
                Stmt::Switch(disc, cases) => {
                    self.rewrite_derefs_expr(disc);
                    for case in cases {
                        self.rewrite_stmts(case.body_mut());
                    }
                    self.invalidate_guards_for_stmt(stmt);
                    last_assign = None;
                }
                Stmt::TryCatch {
                    body: tb,
                    handler: hb,
                    ..
                } => {
                    let outer = std::mem::take(&mut self.guards);
                    self.rewrite_stmts(tb);
                    self.rewrite_stmts(hb);
                    self.guards = outer;
                    self.invalidate_guards_for_stmt(stmt);
                    last_assign = None;
                }
                Stmt::ExprStmt(e) | Stmt::Return(Some(e)) | Stmt::Throw(e) => {
                    self.rewrite_derefs_expr(e);
                    self.invalidate_guards_for_stmt(stmt);
                    last_assign = None;
                }
                Stmt::Lets(decls) => {
                    for (_, init) in decls {
                        if let Some(e) = init {
                            self.rewrite_derefs_expr(e);
                        }
                    }
                    self.invalidate_guards_for_stmt(stmt);
                    last_assign = None;
                }
                _ => {
                    self.invalidate_guards_for_stmt(stmt);
                    last_assign = None;
                }
            }
        }
        self.guards = saved_guards;
    }
}

/// When a local `v` is ONLY ever assigned `null` or `{ $b: obj, $o: "prop" }` (all sharing the
/// exact same non-`__proto__` string literal `"prop"`, with `obj` provably non-null at every
/// non-null assignment site) and ONLY ever read via `v === null` / `v !== null` and read-only
/// `v.$b[v.$o]`, rewrites `v = { $b: obj, $o: "prop" }` to `v = obj` (or `v = guard_ident` when
/// `guard_ident = obj` was just checked non-null) and `v.$b[v.$o]` to `v["prop"]`.
pub(in super::super) fn fuse_nullable_field_ref_slots(
    body: &mut [Stmt],
    local_names: &HashSet<String>,
) -> bool {
    let has_str_field_slot = any_local_expr_in_stmts(body, |e| {
        match_plain_2field_slot(e)
            .is_some_and(|(_, off)| matches!(off, Expr::Str(p) if p != "__proto__"))
    });
    if !has_str_field_slot {
        return false;
    }

    let rw = scan_local_rw_usage(body, Some(local_names));
    if rw.has_raw {
        return false;
    }

    let mut total_decls: HashMap<String, usize> = HashMap::new();
    let mut non_stmt_write: HashSet<String> = HashSet::new();
    visit_local_writes_stmts(body, |name, kind, ctx| {
        if !ctx.scope.is_direct() {
            return;
        }
        match kind {
            LocalWrite::LetUninit | LocalWrite::LetInit(_) | LocalWrite::ConstInit(_) => {
                *total_decls.entry(name.to_owned()).or_default() += 1;
            }
            LocalWrite::CompoundAssign | LocalWrite::CatchBinding | LocalWrite::FunctionDecl => {
                non_stmt_write.insert(name.to_owned());
            }
            LocalWrite::Assign(_) => {}
        }
    });

    let mut write_audit = NullableSlotWriteAudit {
        local_names,
        rw: &rw,
        total_decls: &total_decls,
        disqualified: non_stmt_write,
        prop_by_var: BTreeMap::new(),
        seen_writes: HashMap::new(),
        guards: Vec::new(),
    };
    write_audit.walk_stmts(body);

    let mut cands: BTreeMap<String, String> = write_audit
        .prop_by_var
        .into_iter()
        .filter(|(name, _)| {
            !write_audit.disqualified.contains(name)
                && write_audit.seen_writes.get(name).copied()
                    == rw.usage.get(name).map(|u| u.writes)
        })
        .collect();
    if cands.is_empty() {
        return false;
    }

    let mut read_audit = NullableSlotReadAudit {
        cands: &mut cands,
        deref_counts: HashMap::new(),
    };
    read_audit.visit_stmts(body);
    let deref_counts = read_audit.deref_counts;
    cands.retain(|name, _| deref_counts.get(name).copied().unwrap_or(0) > 0);
    if cands.is_empty() {
        return false;
    }

    let mut rewriter = NullableFieldRewriter {
        cands: &cands,
        local_names,
        rw: &rw,
        guards: Vec::new(),
        changed: false,
    };
    rewriter.rewrite_stmts(body);
    rewriter.changed
}

// =============================================================================================
// Pass 2: Sink cold `{ $b, $o }` slot allocations into the single escaping `if` arm
// =============================================================================================

/// Sinks a plain 2-field slot allocation `d = { $b: buf, $o: off };` past straight-line
/// non-escaping `d.$b[d.$o]` derefs into the single escaping arm of a following `if (cond) { ... }
/// else { ... }`, rewriting all non-escaping derefs (before the `if`, in `cond`, and in the cold
/// arm) directly to `buf[off]`.
pub(in super::super) fn sink_cold_slot_allocs(
    body: &mut Vec<Stmt>,
    local_names: &HashSet<String>,
) -> bool {
    let has_slot_obj = any_local_expr_in_stmts(body, |e| match_plain_2field_slot(e).is_some());
    if !has_slot_obj {
        return false;
    }
    let rw = scan_local_rw_usage(body, Some(local_names));
    if rw.has_raw {
        return false;
    }

    let mut changed = false;
    visit_local_blocks_mut(body, false, |block| {
        let mut idx = 0usize;
        while idx < block.len() {
            let Some((d, buf, off)) = (match &block[idx] {
                Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(d), rhs))
                    if local_names.contains(d)
                        && rw.usage.get(d).is_some_and(|u| {
                            u.writes == 1 && u.reads > 0 && !u.in_closure && !u.shadowed
                        }) =>
                {
                    match_plain_2field_slot(rhs).and_then(|(b, o)| {
                        (!expr_has_side_effect(b) && !expr_has_side_effect(o))
                            .then(|| (d.clone(), b.clone(), o.clone()))
                    })
                }
                _ => None,
            }) else {
                idx += 1;
                continue;
            };

            let mut deps = HashSet::new();
            collect_read_idents_expr(&buf, &mut deps);
            collect_read_idents_expr(&off, &mut deps);
            if deps.contains(&d)
                || deps
                    .iter()
                    .any(|dep| rw.usage.get(dep).is_some_and(|du| du.shadowed))
            {
                idx += 1;
                continue;
            }
            let reads_heap = expr_reads_heap(&buf) || expr_reads_heap(&off);

            // Scan straight-line statements `block[idx + 1 ..]` until the target `Stmt::If`.
            let mut if_idx = None;
            let mut pre_deref_reads = 0usize;
            let mut pre_uncond_deref = false;
            let mut ok = true;
            let scan_limit = block.len().min(idx + 8);
            for (j, stmt) in block.iter().enumerate().take(scan_limit).skip(idx + 1) {
                match stmt {
                    Stmt::If(..) => {
                        if_idx = Some(j);
                        break;
                    }
                    Stmt::ExprStmt(e) => {
                        let mut scan = SlotUseScan::default();
                        scan.scan_expr(e, &d);
                        if scan.escaped || scan.ident_writes > 0 {
                            ok = false;
                            break;
                        }
                        if scan.total_derefs() > 0 && expr_unconditionally_derefs(e, &d) {
                            pre_uncond_deref = true;
                        }
                        pre_deref_reads += scan.total_ident_reads();
                        if expr_writes_any(e, &deps)
                            || (reads_heap && expr_has_heap_write_or_call(e))
                        {
                            ok = false;
                            break;
                        }
                    }
                    _ => {
                        ok = false;
                        break;
                    }
                }
            }
            let Some(if_pos) = if_idx.filter(|_| ok) else {
                idx += 1;
                continue;
            };
            if reads_heap && !pre_uncond_deref {
                idx += 1;
                continue;
            }

            let Stmt::If(cond, then_stmts, else_stmts) = &block[if_pos] else {
                idx += 1;
                continue;
            };

            // Condition must not escape `d` or mutate `deps` / heap.
            let mut cond_scan = SlotUseScan::default();
            cond_scan.scan_expr(cond, &d);
            if cond_scan.escaped
                || cond_scan.ident_writes > 0
                || expr_writes_any(cond, &deps)
                || (reads_heap && expr_has_heap_write_or_call(cond))
            {
                idx += 1;
                continue;
            }

            // Count total reads of `d` in `then_stmts` and `else_stmts` to ensure `d` is NEVER
            // read after `block[if_pos]`.
            let then_total_reads = count_ident_reads_stmts(then_stmts, &d);
            let else_total_reads = else_stmts
                .as_deref()
                .map_or(0, |es| count_ident_reads_stmts(es, &d));
            let total_in_window = pre_deref_reads
                + cond_scan.total_ident_reads()
                + then_total_reads
                + else_total_reads;
            if total_in_window != rw.usage[&d].reads {
                idx += 1;
                continue;
            }

            let mut then_scan = SlotUseScan::default();
            for s in then_stmts {
                then_scan.scan_stmt(s, &d);
            }
            let mut else_scan = SlotUseScan::default();
            if let Some(es) = else_stmts {
                for s in es {
                    else_scan.scan_stmt(s, &d);
                }
            }

            // Exactly ONE arm may escape `d`; the other arm may only deref `d.$b[d.$o]` (or not
            // use `d` at all) without mutating `deps` / heap before its derefs.
            let sink_into_then =
                if then_scan.escaped && !else_scan.escaped && else_scan.ident_writes == 0 {
                    let else_safe = else_stmts.as_deref().is_none_or(|es| {
                        else_scan.total_derefs() == 0
                            || (!stmts_write_any(es, &deps)
                                && (!reads_heap || !stmts_have_heap_write_or_call(es)))
                    });
                    if !else_safe {
                        idx += 1;
                        continue;
                    }
                    true
                } else if else_scan.escaped
                    && else_stmts.is_some()
                    && !then_scan.escaped
                    && then_scan.ident_writes == 0
                {
                    let then_safe = then_scan.total_derefs() == 0
                        || (!stmts_write_any(then_stmts, &deps)
                            && (!reads_heap || !stmts_have_heap_write_or_call(then_stmts)));
                    if !then_safe {
                        idx += 1;
                        continue;
                    }
                    false
                } else {
                    idx += 1;
                    continue;
                };

            // Apply rewrite: replace `d.$b[d.$o]` in pre-statements, `cond`, and non-escaping arm,
            // then move `block[idx]` (`d = { $b: buf, $o: off }`) to the start of the escaping arm.
            for stmt in &mut block[idx + 1..if_pos] {
                rewrite_slot_derefs_stmt(stmt, &d, &buf, &off);
            }
            let alloc_stmt = block.remove(idx);
            let new_if_pos = if_pos - 1;
            if let Stmt::If(cond_m, then_m, else_m) = &mut block[new_if_pos] {
                rewrite_slot_derefs_expr(cond_m, &d, &buf, &off);
                if sink_into_then {
                    if let Some(es) = else_m {
                        for stmt in es.iter_mut() {
                            rewrite_slot_derefs_stmt(stmt, &d, &buf, &off);
                        }
                    }
                    then_m.insert(0, alloc_stmt);
                } else {
                    for stmt in then_m.iter_mut() {
                        rewrite_slot_derefs_stmt(stmt, &d, &buf, &off);
                    }
                    if let Some(es) = else_m {
                        es.insert(0, alloc_stmt);
                    }
                }
            }
            changed = true;
        }
    });

    changed
}

fn count_ident_reads_stmts(stmts: &[Stmt], var: &str) -> usize {
    struct Counter<'a> {
        var: &'a str,
        reads: usize,
    }
    impl Visit for Counter<'_> {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            if !matches!(stmt, Stmt::FunctionDecl { .. }) {
                jsast::walk_stmt(self, stmt);
            }
        }
        fn visit_expr(&mut self, expr: &Expr) {
            match expr {
                Expr::Arrow(..) => {}
                Expr::Ident(id) if id == self.var => self.reads += 1,
                Expr::Assign(AssignTarget::Ident(_), rhs) => self.visit_expr(rhs),
                Expr::CompoundAssign(_, AssignTarget::Ident(id), rhs) => {
                    if id == self.var {
                        self.reads += 1;
                    }
                    self.visit_expr(rhs);
                }
                _ => jsast::walk_expr(self, expr),
            }
        }
    }
    let mut c = Counter { var, reads: 0 };
    c.visit_stmts(stmts);
    c.reads
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lower::js::ast_util::collect_fn_locals;

    fn run_fuse(params: &[&str], body: Vec<Stmt>) -> String {
        let mut decl = Stmt::FunctionDecl {
            name: "f".to_owned(),
            params: params.iter().map(|s| (*s).to_owned()).collect(),
            body,
        };
        if let Stmt::FunctionDecl { params, body, .. } = &mut decl {
            let (locals, _) = collect_fn_locals(params, body);
            fuse_local_slot_offset_derefs(body, &locals);
        }
        jsast::stmt_to_string(&decl)
    }

    fn run_sink(params: &[&str], body: Vec<Stmt>) -> String {
        let mut decl = Stmt::FunctionDecl {
            name: "f".to_owned(),
            params: params.iter().map(|s| (*s).to_owned()).collect(),
            body,
        };
        if let Stmt::FunctionDecl { params, body, .. } = &mut decl {
            let (locals, _) = collect_fn_locals(params, body);
            sink_cold_slot_allocs(body, &locals);
        }
        jsast::stmt_to_string(&decl)
    }

    fn slot_deref(v: &str) -> Expr {
        jsast::index(
            jsast::member(jsast::id(v), ptr::BUF),
            jsast::member(jsast::id(v), ptr::OFF),
        )
    }

    #[test]
    fn fuses_seq_zero_guard_hoisted_slot_offset_into_deref() {
        // v = (u = p >>> 0, u === 0 ? s : { $b: Y, $o: Z + u }); q = v.$b[v.$o].bbox;
        let body = vec![
            jsast::lets(vec![
                ("Y".to_owned(), None),
                ("Z".to_owned(), None),
                ("u".to_owned(), None),
                ("v".to_owned(), None),
                ("q".to_owned(), None),
            ]),
            Stmt::ExprStmt(jsast::assign(
                AssignTarget::ident("Y"),
                jsast::member(jsast::id("s"), ptr::BUF),
            )),
            Stmt::ExprStmt(jsast::assign(
                AssignTarget::ident("Z"),
                jsast::member(jsast::id("s"), ptr::OFF),
            )),
            Stmt::ExprStmt(jsast::assign(
                AssignTarget::ident("v"),
                jsast::seq(vec![
                    jsast::assign(
                        AssignTarget::ident("u"),
                        jsast::binary(BinOp::UShr, jsast::id("p"), jsast::num(0.0)),
                    ),
                    jsast::cond(
                        jsast::binary(BinOp::StrictEq, jsast::id("u"), jsast::num(0.0)),
                        jsast::id("s"),
                        jsast::object_of(vec![
                            (ptr::BUF, jsast::id("Y")),
                            (
                                ptr::OFF,
                                jsast::binary(BinOp::Add, jsast::id("Z"), jsast::id("u")),
                            ),
                        ]),
                    ),
                ]),
            )),
            Stmt::ExprStmt(jsast::assign(
                AssignTarget::ident("q"),
                jsast::member(slot_deref("v"), "bbox"),
            )),
            Stmt::Return(Some(jsast::id("q"))),
        ];
        let js = run_fuse(&["s", "p"], body);
        assert!(
            !js.contains("$b:") && !js.contains("=== 0 ?"),
            "slot offset alloc should be eliminated:\n{js}"
        );
        assert!(
            js.contains("Y[Z + (p >>> 0)].bbox"),
            "expected fused direct indexed read:\n{js}"
        );
    }

    #[test]
    fn fuses_immediate_self_kill_and_write_target() {
        // l = (w = A >>> 0, w === 0 ? k : { $b: k.$b, $o: k.$o + w }); l = l.$b[l.$o].bbox;
        // s = (o = n >>> 0, o === 0 ? d : { $b: d.$b, $o: d.$o + o }); s.$b[s.$o] = l;
        let body = vec![
            jsast::lets(vec![
                ("l".to_owned(), None),
                ("w".to_owned(), None),
                ("s".to_owned(), None),
                ("o".to_owned(), None),
            ]),
            Stmt::ExprStmt(jsast::assign(
                AssignTarget::ident("l"),
                jsast::seq(vec![
                    jsast::assign(
                        AssignTarget::ident("w"),
                        jsast::binary(BinOp::UShr, jsast::id("A"), jsast::num(0.0)),
                    ),
                    jsast::cond(
                        jsast::binary(BinOp::StrictEq, jsast::id("w"), jsast::num(0.0)),
                        jsast::id("k"),
                        jsast::object_of(vec![
                            (ptr::BUF, jsast::member(jsast::id("k"), ptr::BUF)),
                            (
                                ptr::OFF,
                                jsast::binary(
                                    BinOp::Add,
                                    jsast::member(jsast::id("k"), ptr::OFF),
                                    jsast::id("w"),
                                ),
                            ),
                        ]),
                    ),
                ]),
            )),
            Stmt::ExprStmt(jsast::assign(
                AssignTarget::ident("l"),
                jsast::member(slot_deref("l"), "bbox"),
            )),
            Stmt::ExprStmt(jsast::assign(
                AssignTarget::ident("s"),
                jsast::seq(vec![
                    jsast::assign(
                        AssignTarget::ident("o"),
                        jsast::binary(BinOp::UShr, jsast::id("n"), jsast::num(0.0)),
                    ),
                    jsast::cond(
                        jsast::binary(BinOp::StrictEq, jsast::id("o"), jsast::num(0.0)),
                        jsast::id("d"),
                        jsast::object_of(vec![
                            (ptr::BUF, jsast::member(jsast::id("d"), ptr::BUF)),
                            (
                                ptr::OFF,
                                jsast::binary(
                                    BinOp::Add,
                                    jsast::member(jsast::id("d"), ptr::OFF),
                                    jsast::id("o"),
                                ),
                            ),
                        ]),
                    ),
                ]),
            )),
            Stmt::ExprStmt(jsast::assign(
                AssignTarget::index(
                    jsast::member(jsast::id("s"), ptr::BUF),
                    jsast::member(jsast::id("s"), ptr::OFF),
                ),
                jsast::id("l"),
            )),
        ];
        let js = run_fuse(&["k", "A", "d", "n"], body);
        assert!(
            !js.contains("$b:") && !js.contains("=== 0 ?"),
            "both self-kill read and write target should fuse:\n{js}"
        );
        assert!(
            js.contains("k.$b[k.$o + (A >>> 0)].bbox") && js.contains("d.$b[d.$o + (n >>> 0)] = l"),
            "expected direct read and direct write:\n{js}"
        );
    }

    #[test]
    fn refuses_fusion_when_slot_escapes_or_string_keyed_or_deps_mutated() {
        // 1. Escaping `v` passed to call `use_ptr(v)`.
        let esc_body = vec![
            jsast::lets(vec![("v".to_owned(), None)]),
            Stmt::ExprStmt(jsast::assign(
                AssignTarget::ident("v"),
                jsast::cond(
                    jsast::binary(BinOp::StrictEq, jsast::id("d"), jsast::num(0.0)),
                    jsast::id("g"),
                    jsast::object_of(vec![
                        (ptr::BUF, jsast::member(jsast::id("g"), ptr::BUF)),
                        (
                            ptr::OFF,
                            jsast::binary(
                                BinOp::Add,
                                jsast::member(jsast::id("g"), ptr::OFF),
                                jsast::id("d"),
                            ),
                        ),
                    ]),
                ),
            )),
            Stmt::ExprStmt(jsast::call(jsast::id("use_ptr"), vec![jsast::id("v")])),
        ];
        let js_esc = run_fuse(&["g", "d"], esc_body);
        assert!(
            js_esc.contains("=== 0 ?"),
            "escaping slot must not fuse:\n{js_esc}"
        );

        // 2. String-keyed `$o` slot (`base = { $b: obj, $o: "x" }`).
        let str_body = vec![
            jsast::lets(vec![("g".to_owned(), None), ("v".to_owned(), None)]),
            Stmt::ExprStmt(jsast::assign(
                AssignTarget::ident("g"),
                jsast::object_of(vec![
                    (ptr::BUF, jsast::id("obj")),
                    (ptr::OFF, jsast::string("x")),
                ]),
            )),
            Stmt::ExprStmt(jsast::assign(
                AssignTarget::ident("v"),
                jsast::cond(
                    jsast::binary(BinOp::StrictEq, jsast::id("d"), jsast::num(0.0)),
                    jsast::id("g"),
                    jsast::object_of(vec![
                        (ptr::BUF, jsast::member(jsast::id("g"), ptr::BUF)),
                        (
                            ptr::OFF,
                            jsast::binary(
                                BinOp::Add,
                                jsast::member(jsast::id("g"), ptr::OFF),
                                jsast::id("d"),
                            ),
                        ),
                    ]),
                ),
            )),
            Stmt::Return(Some(slot_deref("v"))),
        ];
        let js_str = run_fuse(&["obj", "d"], str_body);
        assert!(
            js_str.contains("=== 0 ?"),
            "string-keyed slot must fail closed:\n{js_str}"
        );

        // 3. Intervening mutation to `d` before use.
        let mut_body = vec![
            jsast::lets(vec![("v".to_owned(), None)]),
            Stmt::ExprStmt(jsast::assign(
                AssignTarget::ident("v"),
                jsast::cond(
                    jsast::binary(BinOp::StrictEq, jsast::id("d"), jsast::num(0.0)),
                    jsast::id("g"),
                    jsast::object_of(vec![
                        (ptr::BUF, jsast::member(jsast::id("g"), ptr::BUF)),
                        (
                            ptr::OFF,
                            jsast::binary(
                                BinOp::Add,
                                jsast::member(jsast::id("g"), ptr::OFF),
                                jsast::id("d"),
                            ),
                        ),
                    ]),
                ),
            )),
            Stmt::ExprStmt(jsast::assign(AssignTarget::ident("d"), jsast::num(99.0))),
            Stmt::Return(Some(slot_deref("v"))),
        ];
        let js_mut = run_fuse(&["g", "d"], mut_body);
        assert!(
            js_mut.contains("=== 0 ?"),
            "mutated delta must fail closed:\n{js_mut}"
        );
    }

    #[test]
    fn sinks_cold_slot_alloc_into_single_escaping_branch() {
        // d = { $b: h.buf, $o: c }; n = d.$b[d.$o]; if (n === null) { e = init(d, p); } else { l = d.$b[d.$o]; }
        let body = vec![
            jsast::lets(vec![
                ("d".to_owned(), None),
                ("n".to_owned(), None),
                ("e".to_owned(), None),
                ("l".to_owned(), None),
            ]),
            Stmt::ExprStmt(jsast::assign(
                AssignTarget::ident("d"),
                jsast::object_of(vec![
                    (ptr::BUF, jsast::member(jsast::id("h"), "buf")),
                    (ptr::OFF, jsast::id("c")),
                ]),
            )),
            Stmt::ExprStmt(jsast::assign(AssignTarget::ident("n"), slot_deref("d"))),
            Stmt::If(
                jsast::binary(BinOp::StrictEq, jsast::id("n"), Expr::Null),
                vec![Stmt::ExprStmt(jsast::assign(
                    AssignTarget::ident("e"),
                    jsast::call(jsast::id("init"), vec![jsast::id("d"), jsast::id("p")]),
                ))],
                Some(vec![Stmt::ExprStmt(jsast::assign(
                    AssignTarget::ident("l"),
                    slot_deref("d"),
                ))]),
            ),
            Stmt::Return(Some(jsast::id("l"))),
        ];
        let js = run_sink(&["h", "c", "p"], body);
        let if_pos = js.find("if (n === null)").expect("has if");
        let alloc_pos = js.find("d = { $b: h.buf, $o: c }").expect("has sunk alloc");
        assert!(
            alloc_pos > if_pos,
            "slot allocation must be sunk inside the cold branch:\n{js}"
        );
        assert!(
            js.contains("n = h.buf[c];") && js.contains("l = h.buf[c];"),
            "non-escaping derefs must read h.buf[c] directly:\n{js}"
        );
    }

    #[test]
    fn fuses_multi_use_zero_guard_with_immutable_local_slice_across_call_and_write() {
        // e = { $b: g.buf, $o: 0, $l: g.len };
        // for (;;) {
        //   d = c === 0 ? e : { $b: e.$b, $o: e.$o + c };
        //   j = d.$b[d.$o];
        //   if (j !== null) {
        //     if (f === b.buf.length) grow(b);
        //     b.buf[f] = d.$b[d.$o].key.s;
        //     b.len = f + 1;
        //     break;
        //   }
        // }
        let body = vec![
            jsast::lets(vec![
                ("e".to_owned(), None),
                ("d".to_owned(), None),
                ("j".to_owned(), None),
            ]),
            Stmt::ExprStmt(jsast::assign(
                AssignTarget::ident("e"),
                jsast::object_of(vec![
                    (ptr::BUF, jsast::member(jsast::id("g"), "buf")),
                    (ptr::OFF, jsast::num(0.0)),
                    (ptr::LEN, jsast::member(jsast::id("g"), "len")),
                ]),
            )),
            Stmt::LoopForever(vec![
                Stmt::ExprStmt(jsast::assign(
                    AssignTarget::ident("d"),
                    jsast::cond(
                        jsast::binary(BinOp::StrictEq, jsast::id("c"), jsast::num(0.0)),
                        jsast::id("e"),
                        jsast::object_of(vec![
                            (ptr::BUF, jsast::member(jsast::id("e"), ptr::BUF)),
                            (
                                ptr::OFF,
                                jsast::binary(
                                    BinOp::Add,
                                    jsast::member(jsast::id("e"), ptr::OFF),
                                    jsast::id("c"),
                                ),
                            ),
                        ]),
                    ),
                )),
                Stmt::ExprStmt(jsast::assign(AssignTarget::ident("j"), slot_deref("d"))),
                Stmt::If(
                    jsast::binary(BinOp::StrictNe, jsast::id("j"), Expr::Null),
                    vec![
                        Stmt::If(
                            jsast::binary(
                                BinOp::StrictEq,
                                jsast::id("f"),
                                jsast::member(jsast::member(jsast::id("b"), "buf"), "length"),
                            ),
                            vec![Stmt::ExprStmt(jsast::call(
                                jsast::id("grow"),
                                vec![jsast::id("b")],
                            ))],
                            None,
                        ),
                        Stmt::ExprStmt(jsast::assign(
                            AssignTarget::index(
                                jsast::member(jsast::id("b"), "buf"),
                                jsast::id("f"),
                            ),
                            jsast::member(jsast::member(slot_deref("d"), "key"), "s"),
                        )),
                        Stmt::ExprStmt(jsast::assign(
                            AssignTarget::member(jsast::id("b"), "len"),
                            jsast::binary(BinOp::Add, jsast::id("f"), jsast::num(1.0)),
                        )),
                        Stmt::Break(None),
                    ],
                    None,
                ),
            ]),
        ];
        let js = run_fuse(&["g", "c", "b", "f"], body);
        assert!(
            !js.contains("=== 0 ?") && !js.contains("d.$b"),
            "multi-use slot offset on immutable local slice must eliminate {{ $b, $o }}:\n{js}"
        );
        assert!(
            js.contains("j = e.$b[e.$o + c];") && js.contains("b.buf[f] = e.$b[e.$o + c].key.s;"),
            "both derefs must read e.$b[e.$o + c] directly:\n{js}"
        );
    }

    #[test]
    fn fuses_multi_use_param_base_without_prior_call_and_refuses_after_call_or_escape() {
        let mk_loop_body = |with_call: bool| -> Vec<Stmt> {
            let mut if_body = Vec::new();
            if with_call {
                if_body.push(Stmt::ExprStmt(jsast::call(
                    jsast::id("grow"),
                    vec![jsast::id("b")],
                )));
            }
            if_body.push(Stmt::ExprStmt(jsast::assign(
                AssignTarget::index(jsast::member(jsast::id("b"), "buf"), jsast::id("f")),
                jsast::member(slot_deref("d"), "key"),
            )));
            if_body.push(Stmt::ExprStmt(jsast::assign(
                AssignTarget::member(jsast::id("b"), "len"),
                jsast::binary(BinOp::Add, jsast::id("f"), jsast::num(1.0)),
            )));
            if_body.push(Stmt::Break(None));

            vec![
                Stmt::ExprStmt(jsast::assign(
                    AssignTarget::ident("d"),
                    jsast::cond(
                        jsast::binary(BinOp::StrictEq, jsast::id("c"), jsast::num(0.0)),
                        jsast::id("e"),
                        jsast::object_of(vec![
                            (ptr::BUF, jsast::member(jsast::id("e"), ptr::BUF)),
                            (
                                ptr::OFF,
                                jsast::binary(
                                    BinOp::Add,
                                    jsast::member(jsast::id("e"), ptr::OFF),
                                    jsast::id("c"),
                                ),
                            ),
                        ]),
                    ),
                )),
                Stmt::ExprStmt(jsast::assign(AssignTarget::ident("j"), slot_deref("d"))),
                Stmt::If(
                    jsast::binary(BinOp::StrictNe, jsast::id("j"), Expr::Null),
                    if_body,
                    None,
                ),
            ]
        };

        // 1. Positive: parameter `e`, no call before second deref (index write occurs AFTER RHS).
        let ok_body = vec![
            jsast::lets(vec![("d".to_owned(), None), ("j".to_owned(), None)]),
            Stmt::LoopForever(mk_loop_body(false)),
        ];
        let js_ok = run_fuse(&["e", "c", "b", "f"], ok_body);
        assert!(
            !js_ok.contains("=== 0 ?")
                && js_ok.contains("j = e.$b[e.$o + c];")
                && js_ok.contains("b.buf[f] = e.$b[e.$o + c].key;"),
            "param base with no intervening call before deref must fuse:\n{js_ok}"
        );

        // 2. Negative: parameter `e` with call `grow(b)` before second deref must fail closed.
        let bad_param_body = vec![
            jsast::lets(vec![("d".to_owned(), None), ("j".to_owned(), None)]),
            Stmt::LoopForever(mk_loop_body(true)),
        ];
        let js_bad_param = run_fuse(&["e", "c", "b", "f"], bad_param_body);
        assert!(
            js_bad_param.contains("=== 0 ?"),
            "param base with call before second deref must fail closed:\n{js_bad_param}"
        );

        // 3. Negative: local slice `e` that escapes via `leak(e)` with intervening `grow(b)` must fail closed.
        let bad_esc_body = vec![
            jsast::lets(vec![
                ("e".to_owned(), None),
                ("d".to_owned(), None),
                ("j".to_owned(), None),
            ]),
            Stmt::ExprStmt(jsast::assign(
                AssignTarget::ident("e"),
                jsast::object_of(vec![
                    (ptr::BUF, jsast::member(jsast::id("g"), "buf")),
                    (ptr::OFF, jsast::num(0.0)),
                    (ptr::LEN, jsast::member(jsast::id("g"), "len")),
                ]),
            )),
            Stmt::ExprStmt(jsast::call(jsast::id("leak"), vec![jsast::id("e")])),
            Stmt::LoopForever(mk_loop_body(true)),
        ];
        let js_bad_esc = run_fuse(&["g", "c", "b", "f"], bad_esc_body);
        assert!(
            js_bad_esc.contains("=== 0 ?"),
            "escaped local slice with call before second deref must fail closed:\n{js_bad_esc}"
        );
    }

    #[test]
    fn fuses_post_loop_multi_use_slot_offset_deref_and_refuses_unsafe_breaks() {
        let def_f = || {
            Stmt::ExprStmt(jsast::assign(
                AssignTarget::ident("f"),
                jsast::cond(
                    jsast::binary(BinOp::StrictEq, jsast::id("e"), jsast::num(0.0)),
                    jsast::id("g"),
                    jsast::object_of(vec![
                        (ptr::BUF, jsast::id("r")),
                        (
                            ptr::OFF,
                            jsast::binary(BinOp::Add, jsast::id("s"), jsast::id("e")),
                        ),
                    ]),
                ),
            ))
        };
        let setup_hoist = || {
            vec![
                jsast::lets(vec![
                    ("r".to_owned(), None),
                    ("s".to_owned(), None),
                    ("f".to_owned(), None),
                    ("w".to_owned(), None),
                    ("o".to_owned(), None),
                ]),
                Stmt::ExprStmt(jsast::assign(
                    AssignTarget::ident("r"),
                    jsast::member(jsast::id("g"), ptr::BUF),
                )),
                Stmt::ExprStmt(jsast::assign(
                    AssignTarget::ident("s"),
                    jsast::member(jsast::id("g"), ptr::OFF),
                )),
            ]
        };

        // 1. Positive: `f = e === 0 ? g : { $b: r, $o: s + e }; w = f.$b[f.$o]; if (w !== null) break; e = e + 1; } o = f.$b[f.$o];`
        let mut ok_body = setup_hoist();
        ok_body.push(Stmt::LoopForever(vec![
            def_f(),
            Stmt::ExprStmt(jsast::assign(AssignTarget::ident("w"), slot_deref("f"))),
            Stmt::If(
                jsast::binary(BinOp::StrictNe, jsast::id("w"), Expr::Null),
                vec![Stmt::Break(None)],
                None,
            ),
            Stmt::ExprStmt(jsast::assign(
                AssignTarget::ident("e"),
                jsast::binary(BinOp::Add, jsast::id("e"), jsast::num(1.0)),
            )),
        ]));
        ok_body.push(Stmt::ExprStmt(jsast::assign(
            AssignTarget::ident("o"),
            slot_deref("f"),
        )));
        ok_body.push(Stmt::Return(Some(jsast::id("o"))));
        let js_ok = run_fuse(&["g", "e"], ok_body);
        assert!(
            !js_ok.contains("=== 0 ?") && !js_ok.contains("$b:"),
            "post-loop slot offset deref must fuse:\n{js_ok}"
        );
        assert!(
            js_ok.contains("w = r[s + e];") && js_ok.contains("o = r[s + e];"),
            "both in-loop and post-loop derefs must read r[s + e]:\n{js_ok}"
        );

        // 2. Negative: a `break` before `f = ...` must fail closed.
        let mut bad_pre_break = setup_hoist();
        bad_pre_break.push(Stmt::LoopForever(vec![
            Stmt::If(jsast::id("early"), vec![Stmt::Break(None)], None),
            def_f(),
            Stmt::ExprStmt(jsast::assign(AssignTarget::ident("w"), slot_deref("f"))),
            Stmt::If(
                jsast::binary(BinOp::StrictNe, jsast::id("w"), Expr::Null),
                vec![Stmt::Break(None)],
                None,
            ),
            Stmt::ExprStmt(jsast::assign(
                AssignTarget::ident("e"),
                jsast::binary(BinOp::Add, jsast::id("e"), jsast::num(1.0)),
            )),
        ]));
        bad_pre_break.push(Stmt::ExprStmt(jsast::assign(
            AssignTarget::ident("o"),
            slot_deref("f"),
        )));
        bad_pre_break.push(Stmt::Return(Some(jsast::id("o"))));
        let js_bad_pre = run_fuse(&["g", "e", "early"], bad_pre_break);
        assert!(
            js_bad_pre.contains("=== 0 ?"),
            "pre-definition break must fail closed:\n{js_bad_pre}"
        );

        // 3. Negative: modifying `e` before the `break` must fail closed.
        let mut bad_mut_before_break = setup_hoist();
        bad_mut_before_break.push(Stmt::LoopForever(vec![
            def_f(),
            Stmt::ExprStmt(jsast::assign(AssignTarget::ident("w"), slot_deref("f"))),
            Stmt::ExprStmt(jsast::assign(
                AssignTarget::ident("e"),
                jsast::binary(BinOp::Add, jsast::id("e"), jsast::num(1.0)),
            )),
            Stmt::If(
                jsast::binary(BinOp::StrictNe, jsast::id("w"), Expr::Null),
                vec![Stmt::Break(None)],
                None,
            ),
        ]));
        bad_mut_before_break.push(Stmt::ExprStmt(jsast::assign(
            AssignTarget::ident("o"),
            slot_deref("f"),
        )));
        bad_mut_before_break.push(Stmt::Return(Some(jsast::id("o"))));
        let js_bad_mut = run_fuse(&["g", "e"], bad_mut_before_break);
        assert!(
            js_bad_mut.contains("=== 0 ?"),
            "mutation of delta before break must fail closed:\n{js_bad_mut}"
        );
    }

    #[test]
    fn fuses_select_slot_with_trailing_dep_write_in_if_and_zero_off_base() {
        let slot_deref = |var: &str| {
            jsast::index(
                jsast::member(jsast::id(var), ptr::BUF),
                jsast::member(jsast::id(var), ptr::OFF),
            )
        };
        let zero_guard_m = || {
            Stmt::ExprStmt(jsast::assign(
                AssignTarget::ident("m"),
                jsast::cond(
                    jsast::binary(BinOp::StrictEq, jsast::id("u"), jsast::num(0.0)),
                    jsast::id("h"),
                    jsast::object_of(vec![
                        (ptr::BUF, jsast::member(jsast::id("h"), ptr::BUF)),
                        (
                            ptr::OFF,
                            jsast::binary(
                                BinOp::Add,
                                jsast::member(jsast::id("h"), ptr::OFF),
                                jsast::id("u"),
                            ),
                        ),
                    ]),
                ),
            ))
        };

        // 1. Positive (`react-flow` `$cQ` / `tanstack-table` `$7` shape):
        //    `h = { $b: src.buf, $o: 0, $l: src.len }; u = 0; while (...) { p = u + 1 | 0;
        //     m = u === 0 ? h : { $b: h.$b, $o: h.$o + u }; c = m.$b[m.$o];
        //     if (c !== null) { r = m.$b[m.$o]; u = p; continue; } u = p; }`
        //    Must fuse `m.$b[m.$o]` directly to `h.$b[u]` (no `{ $b, $o }`, no `h.$o +`).
        let ok_body = vec![
            jsast::lets(vec![
                ("h".to_owned(), None),
                ("u".to_owned(), None),
                ("p".to_owned(), None),
                ("m".to_owned(), None),
                ("c".to_owned(), None),
                ("r".to_owned(), None),
            ]),
            Stmt::ExprStmt(jsast::assign(
                AssignTarget::ident("h"),
                jsast::object_of(vec![
                    (ptr::BUF, jsast::member(jsast::id("src"), "buf")),
                    (ptr::OFF, jsast::num(0.0)),
                    (ptr::LEN, jsast::member(jsast::id("src"), "len")),
                ]),
            )),
            Stmt::ExprStmt(jsast::assign(AssignTarget::ident("u"), jsast::num(0.0))),
            Stmt::While(
                jsast::binary(
                    BinOp::Lt,
                    jsast::id("u"),
                    jsast::member(jsast::id("h"), ptr::LEN),
                ),
                vec![
                    Stmt::ExprStmt(jsast::assign(
                        AssignTarget::ident("p"),
                        jsast::binary(
                            BinOp::BitOr,
                            jsast::binary(BinOp::Add, jsast::id("u"), jsast::num(1.0)),
                            jsast::num(0.0),
                        ),
                    )),
                    zero_guard_m(),
                    Stmt::ExprStmt(jsast::assign(AssignTarget::ident("c"), slot_deref("m"))),
                    Stmt::If(
                        jsast::binary(BinOp::StrictNe, jsast::id("c"), Expr::Null),
                        vec![
                            Stmt::ExprStmt(jsast::assign(
                                AssignTarget::ident("r"),
                                slot_deref("m"),
                            )),
                            Stmt::ExprStmt(jsast::assign(AssignTarget::ident("u"), jsast::id("p"))),
                            Stmt::Continue(None),
                        ],
                        None,
                    ),
                    Stmt::ExprStmt(jsast::assign(AssignTarget::ident("u"), jsast::id("p"))),
                ],
            ),
            Stmt::Return(Some(jsast::id("r"))),
        ];
        let js_ok = run_fuse(&["src"], ok_body);
        assert!(
            !js_ok.contains("=== 0 ?")
                && js_ok.contains("c = h.$b[u];")
                && js_ok.contains("r = h.$b[u];"),
            "trailing dep write after last deref in `if` must fuse to h.$b[u]:\n{js_ok}"
        );

        // 2. Negative: `u = p;` BEFORE `r = m.$b[m.$o]` inside `if` MUST fail closed!
        let bad_body = vec![
            jsast::lets(vec![
                ("h".to_owned(), None),
                ("u".to_owned(), None),
                ("p".to_owned(), None),
                ("m".to_owned(), None),
                ("c".to_owned(), None),
                ("r".to_owned(), None),
            ]),
            Stmt::ExprStmt(jsast::assign(
                AssignTarget::ident("h"),
                jsast::object_of(vec![
                    (ptr::BUF, jsast::member(jsast::id("src"), "buf")),
                    (ptr::OFF, jsast::num(0.0)),
                    (ptr::LEN, jsast::member(jsast::id("src"), "len")),
                ]),
            )),
            Stmt::ExprStmt(jsast::assign(AssignTarget::ident("u"), jsast::num(0.0))),
            Stmt::While(
                jsast::binary(
                    BinOp::Lt,
                    jsast::id("u"),
                    jsast::member(jsast::id("h"), ptr::LEN),
                ),
                vec![
                    Stmt::ExprStmt(jsast::assign(
                        AssignTarget::ident("p"),
                        jsast::binary(
                            BinOp::BitOr,
                            jsast::binary(BinOp::Add, jsast::id("u"), jsast::num(1.0)),
                            jsast::num(0.0),
                        ),
                    )),
                    zero_guard_m(),
                    Stmt::ExprStmt(jsast::assign(AssignTarget::ident("c"), slot_deref("m"))),
                    Stmt::If(
                        jsast::binary(BinOp::StrictNe, jsast::id("c"), Expr::Null),
                        vec![
                            Stmt::ExprStmt(jsast::assign(AssignTarget::ident("u"), jsast::id("p"))),
                            Stmt::ExprStmt(jsast::assign(
                                AssignTarget::ident("r"),
                                slot_deref("m"),
                            )),
                            Stmt::Continue(None),
                        ],
                        None,
                    ),
                    Stmt::ExprStmt(jsast::assign(AssignTarget::ident("u"), jsast::id("p"))),
                ],
            ),
            Stmt::Return(Some(jsast::id("r"))),
        ];
        let js_bad = run_fuse(&["src"], bad_body);
        assert!(
            js_bad.contains("=== 0 ?"),
            "dep write BEFORE deref in `if` must fail closed:\n{js_bad}"
        );
    }

    #[test]
    fn fuses_nullable_readonly_field_ref_slots_and_rejects_unproven_or_mutated() {
        let run_nullable = |params: &[&str], body: Vec<Stmt>| -> String {
            let mut decl = Stmt::FunctionDecl {
                name: "f".to_owned(),
                params: params.iter().map(|s| (*s).to_owned()).collect(),
                body,
            };
            if let Stmt::FunctionDecl { params, body, .. } = &mut decl {
                let (local_names, _) = collect_fn_locals(params, body);
                fuse_nullable_field_ref_slots(body, &local_names);
            }
            jsast::stmt_to_string(&decl)
        };
        let slot_deref = |var: &str| {
            jsast::index(
                jsast::member(jsast::id(var), ptr::BUF),
                jsast::member(jsast::id(var), ptr::OFF),
            )
        };

        // 1. Positive (`react-flow` `$cQ` pattern):
        //    `d = b.buf[i]; if (d === null) { c = null; } else { c = { $b: b.buf[i], $o: "value" }; }
        //     if (c !== null) { r = c.$b[c.$o].v; }`
        let ok_js = run_nullable(
            &["b", "i"],
            vec![
                jsast::lets(vec![
                    ("d".to_owned(), None),
                    ("c".to_owned(), None),
                    ("r".to_owned(), None),
                ]),
                Stmt::ExprStmt(jsast::assign(
                    AssignTarget::ident("d"),
                    jsast::index(jsast::member(jsast::id("b"), "buf"), jsast::id("i")),
                )),
                Stmt::If(
                    jsast::binary(BinOp::StrictEq, jsast::id("d"), Expr::Null),
                    vec![Stmt::ExprStmt(jsast::assign(
                        AssignTarget::ident("c"),
                        Expr::Null,
                    ))],
                    Some(vec![Stmt::ExprStmt(jsast::assign(
                        AssignTarget::ident("c"),
                        jsast::object_of(vec![
                            (
                                ptr::BUF,
                                jsast::index(jsast::member(jsast::id("b"), "buf"), jsast::id("i")),
                            ),
                            (ptr::OFF, jsast::string("value")),
                        ]),
                    ))]),
                ),
                Stmt::If(
                    jsast::binary(BinOp::StrictNe, jsast::id("c"), Expr::Null),
                    vec![Stmt::ExprStmt(jsast::assign(
                        AssignTarget::ident("r"),
                        jsast::member(slot_deref("c"), "v"),
                    ))],
                    None,
                ),
                Stmt::Return(Some(jsast::id("r"))),
            ],
        );
        assert!(
            !ok_js.contains("$b:") && ok_js.contains("c = d;") && ok_js.contains("c.value.v"),
            "nullable read-only field-ref slot must fuse to c = d and c.value.v:\n{ok_js}"
        );

        // 2. Negative 1: unguarded possibly-null `obj` MUST fail closed!
        let bad_unguarded = run_nullable(
            &["obj"],
            vec![
                jsast::lets(vec![("c".to_owned(), None), ("r".to_owned(), None)]),
                Stmt::ExprStmt(jsast::assign(
                    AssignTarget::ident("c"),
                    jsast::object_of(vec![
                        (ptr::BUF, jsast::id("obj")),
                        (ptr::OFF, jsast::string("value")),
                    ]),
                )),
                Stmt::If(
                    jsast::binary(BinOp::StrictNe, jsast::id("c"), Expr::Null),
                    vec![Stmt::ExprStmt(jsast::assign(
                        AssignTarget::ident("r"),
                        slot_deref("c"),
                    ))],
                    None,
                ),
                Stmt::Return(Some(jsast::id("r"))),
            ],
        );
        assert!(
            bad_unguarded.contains("$b:"),
            "unguarded possibly-null object must fail closed:\n{bad_unguarded}"
        );

        // 3. Negative 2: mutated slot (`c.$b[c.$o] = 1`) MUST fail closed!
        let bad_mut = run_nullable(
            &["obj"],
            vec![
                jsast::lets(vec![("c".to_owned(), None)]),
                Stmt::If(
                    jsast::binary(BinOp::StrictEq, jsast::id("obj"), Expr::Null),
                    vec![Stmt::ExprStmt(jsast::assign(
                        AssignTarget::ident("c"),
                        Expr::Null,
                    ))],
                    Some(vec![Stmt::ExprStmt(jsast::assign(
                        AssignTarget::ident("c"),
                        jsast::object_of(vec![
                            (ptr::BUF, jsast::id("obj")),
                            (ptr::OFF, jsast::string("value")),
                        ]),
                    ))]),
                ),
                Stmt::If(
                    jsast::binary(BinOp::StrictNe, jsast::id("c"), Expr::Null),
                    vec![Stmt::ExprStmt(jsast::assign(
                        AssignTarget::index(
                            jsast::member(jsast::id("c"), ptr::BUF),
                            jsast::member(jsast::id("c"), ptr::OFF),
                        ),
                        jsast::num(1.0),
                    ))],
                    None,
                ),
            ],
        );
        assert!(
            bad_mut.contains("$b:"),
            "mutated field-ref slot must fail closed:\n{bad_mut}"
        );
    }

    #[test]
    fn collect_proven_number_locals_single_pass_fixpoint_chain_and_bad_writes() {
        // 6-hop dependency chain: `n0 = 0; n1 = n0 + 1; ... n5 = n4 + 1; n6 = n5 + 1;`
        // 6 fixpoint iterations prove `n0..=n5`, while `n6` (7th hop), compound-assigned `bad_c`,
        // and multi-decl `bad_d` stay unproven.
        let body = vec![
            Stmt::Let("n0".to_owned(), Some(jsast::num(0.0))),
            Stmt::Let(
                "n1".to_owned(),
                Some(jsast::binary(BinOp::Add, jsast::id("n0"), jsast::num(1.0))),
            ),
            Stmt::Let(
                "n2".to_owned(),
                Some(jsast::binary(BinOp::Add, jsast::id("n1"), jsast::num(1.0))),
            ),
            Stmt::Let(
                "n3".to_owned(),
                Some(jsast::binary(BinOp::Add, jsast::id("n2"), jsast::num(1.0))),
            ),
            Stmt::Let(
                "n4".to_owned(),
                Some(jsast::binary(BinOp::Add, jsast::id("n3"), jsast::num(1.0))),
            ),
            Stmt::Let(
                "n5".to_owned(),
                Some(jsast::binary(BinOp::Add, jsast::id("n4"), jsast::num(1.0))),
            ),
            Stmt::Let(
                "n6".to_owned(),
                Some(jsast::binary(BinOp::Add, jsast::id("n5"), jsast::num(1.0))),
            ),
            Stmt::Let("bad_c".to_owned(), Some(jsast::num(1.0))),
            Stmt::ExprStmt(Expr::CompoundAssign(
                mires_jsast::jsast::CompoundOp::Add,
                AssignTarget::ident("bad_c"),
                Box::new(jsast::num(1.0)),
            )),
            Stmt::Let("bad_d".to_owned(), Some(jsast::num(1.0))),
            Stmt::Let("bad_d".to_owned(), Some(jsast::num(2.0))),
        ];
        let locals: HashSet<String> = ["n0", "n1", "n2", "n3", "n4", "n5", "n6", "bad_c", "bad_d"]
            .into_iter()
            .map(str::to_owned)
            .collect();
        let rw = scan_local_rw_usage(&body, Some(&locals));
        let proven = collect_proven_number_locals(&body, &locals, &rw);
        for ok in ["n0", "n1", "n2", "n3", "n4", "n5"] {
            assert!(proven.contains(ok), "{ok} must be proven within 6 rounds");
        }
        for bad in ["n6", "bad_c", "bad_d"] {
            assert!(!proven.contains(bad), "{bad} must NOT be proven");
        }
    }

    #[test]
    fn walk_slot_fuse_blocks_mut_hoisted_aliases_and_reassignment_suffix_exactness() {
        let slot_deref = |var: &str| {
            jsast::index(
                jsast::member(jsast::id(var), ptr::BUF),
                jsast::member(jsast::id(var), ptr::OFF),
            )
        };
        let zero_guard = |u: &str, base: &str, t: &str, off: &str| {
            jsast::cond(
                jsast::binary(BinOp::StrictEq, jsast::id(u), jsast::num(0.0)),
                jsast::id(base),
                jsast::object_of(vec![
                    (ptr::BUF, jsast::id(t)),
                    (
                        ptr::OFF,
                        jsast::binary(BinOp::Add, jsast::id(off), jsast::id(u)),
                    ),
                ]),
            )
        };

        // 1. Positive: `b` escapes in sibling `if`, hoisted `T = b.$b; U = b.$o;` in `else` fuses
        //    loop slot deref using O(S) backward suffix check.
        let mut ok_body = vec![
            jsast::lets(vec![
                ("T".to_owned(), None),
                ("U".to_owned(), None),
                ("g".to_owned(), None),
                ("r".to_owned(), None),
            ]),
            Stmt::If(
                jsast::id("c"),
                vec![Stmt::ExprStmt(jsast::call(
                    jsast::id("escape"),
                    vec![jsast::id("b")],
                ))],
                Some(vec![
                    Stmt::ExprStmt(jsast::assign(
                        AssignTarget::ident("T"),
                        jsast::member(jsast::id("b"), ptr::BUF),
                    )),
                    Stmt::ExprStmt(jsast::assign(
                        AssignTarget::ident("U"),
                        jsast::member(jsast::id("b"), ptr::OFF),
                    )),
                    Stmt::While(
                        jsast::id("cond"),
                        vec![
                            Stmt::ExprStmt(jsast::assign(
                                AssignTarget::ident("g"),
                                zero_guard("l", "b", "T", "U"),
                            )),
                            Stmt::ExprStmt(jsast::assign(
                                AssignTarget::ident("r"),
                                slot_deref("g"),
                            )),
                        ],
                    ),
                ]),
            ),
            Stmt::Return(Some(jsast::id("r"))),
        ];
        let locals: HashSet<String> = ["T", "U", "g", "r"]
            .into_iter()
            .map(str::to_owned)
            .collect();
        assert!(fuse_local_slot_offset_derefs(&mut ok_body, &locals));
        let printed_ok = jsast::stmt_to_string(&jsast::function(
            "ok",
            vec![
                "c".to_owned(),
                "cond".to_owned(),
                "b".to_owned(),
                "l".to_owned(),
            ],
            ok_body,
        ));
        assert!(
            !printed_ok.contains("$b: T"),
            "hoisted alias inside sibling else must fuse loop slot:\n{printed_ok}"
        );

        // 2. Negative: `b` escapes AFTER the loop inside the SAME `else` block -> hoisted alias
        //    MUST NOT register (must fail closed).
        let mut neg_body = vec![
            jsast::lets(vec![
                ("T".to_owned(), None),
                ("U".to_owned(), None),
                ("g".to_owned(), None),
                ("r".to_owned(), None),
            ]),
            Stmt::ExprStmt(jsast::assign(
                AssignTarget::ident("T"),
                jsast::member(jsast::id("b"), ptr::BUF),
            )),
            Stmt::ExprStmt(jsast::assign(
                AssignTarget::ident("U"),
                jsast::member(jsast::id("b"), ptr::OFF),
            )),
            Stmt::While(
                jsast::id("cond"),
                vec![
                    Stmt::ExprStmt(jsast::assign(
                        AssignTarget::ident("g"),
                        zero_guard("l", "b", "T", "U"),
                    )),
                    Stmt::ExprStmt(jsast::assign(AssignTarget::ident("r"), slot_deref("g"))),
                ],
            ),
            Stmt::ExprStmt(jsast::call(jsast::id("escape"), vec![jsast::id("b")])),
            Stmt::Return(Some(jsast::id("r"))),
        ];
        assert!(
            !fuse_local_slot_offset_derefs(&mut neg_body, &locals),
            "trailing escape of `b` must block hoisted alias fusion"
        );
    }
}
