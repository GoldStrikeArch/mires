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
    any_local_expr_in_stmts, expr_has_call, expr_has_side_effect, expr_mentions_ident,
    scan_local_rw_usage, visit_local_blocks_mut, visit_local_writes_expr_with,
    visit_local_writes_stmts, LocalRwSummary, LocalWrite, WriteScanMode,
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
/// (finite non-`-0.0` numeric literal, bitwise/numeric op, immutable slice `$o`/`$l`, or
/// add/sub/cond/copy over proven-number locals), so `0 + u` soundly simplifies to `u` and
/// `num + x` is proven disjoint from named object properties.
///
/// Collects all direct local write RHSs in a single AST pass and iterates the 6-round fixpoint on
/// the compact per-local map instead of re-walking the AST each round.
fn collect_proven_number_locals(
    body: &[Stmt],
    local_names: &HashSet<String>,
    rw: &LocalRwSummary,
    immutable_slices: &HashSet<String>,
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
                    || is_definitely_number_expr_with_slices(rhs, &proven, immutable_slices)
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

/// Collects single-declaration uninitialized `let name;` locals (excluding parameters,
/// initialized declarations, and closure/shadowed bindings) whose initial value at function entry
/// is guaranteed `undefined`.
fn collect_uninit_declared_locals(
    body: &[Stmt],
    local_names: &HashSet<String>,
    rw: &LocalRwSummary,
) -> HashSet<String> {
    let mut decl_count: HashMap<String, usize> = HashMap::new();
    let mut uninit_decl: HashSet<String> = HashSet::new();
    let mut init_decl: HashSet<String> = HashSet::new();
    visit_local_writes_stmts(body, |name, kind, ctx| {
        if !ctx.scope.is_direct() {
            return;
        }
        match kind {
            LocalWrite::LetUninit => {
                *decl_count.entry(name.to_owned()).or_default() += 1;
                uninit_decl.insert(name.to_owned());
            }
            LocalWrite::LetInit(_) | LocalWrite::ConstInit(_) => {
                *decl_count.entry(name.to_owned()).or_default() += 1;
                init_decl.insert(name.to_owned());
            }
            _ => {}
        }
    });
    uninit_decl
        .into_iter()
        .filter(|name| {
            local_names.contains(name)
                && !init_decl.contains(name)
                && decl_count.get(name).copied() == Some(1)
                && rw
                    .usage
                    .get(name)
                    .is_some_and(|u| !u.in_closure && !u.shadowed)
        })
        .collect()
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

fn is_definitely_number_expr_with_slices(
    expr: &Expr,
    num_locals: &HashSet<String>,
    immutable_slices: &HashSet<String>,
) -> bool {
    match expr {
        Expr::Ident(id) => num_locals.contains(id),
        Expr::Member(obj, prop)
            if (prop == ptr::OFF || prop == ptr::LEN)
                && matches!(obj.as_ref(), Expr::Ident(base) if immutable_slices.contains(base)) =>
        {
            true
        }
        Expr::Binary(BinOp::Add | BinOp::Sub, l, r) => {
            is_definitely_number_expr_with_slices(l, num_locals, immutable_slices)
                && is_definitely_number_expr_with_slices(r, num_locals, immutable_slices)
        }
        Expr::Cond(_, t, e) => {
            is_definitely_number_expr_with_slices(t, num_locals, immutable_slices)
                && is_definitely_number_expr_with_slices(e, num_locals, immutable_slices)
        }
        Expr::Seq(items) => items.last().is_some_and(|last| {
            is_definitely_number_expr_with_slices(last, num_locals, immutable_slices)
        }),
        other => is_definitely_number_expr(other),
    }
}

/// True iff `ToPropertyKey(expr)` (whenever evaluation does not throw) is guaranteed to begin
/// with an ASCII digit, `'-'`, `"NaN"`, or `"Infinity"`, and therefore cannot alias any property
/// accepted by [`is_non_aliasing_named_prop`].
///
/// Covers both proven JS numbers and `proven_num + any` (in ECMAScript, adding a JS `number` on
/// the left yields either a JS `number` or `String(num) + String(any)`).
fn is_non_aliasing_elem_index_expr(
    expr: &Expr,
    num_locals: &HashSet<String>,
    immutable_slices: &HashSet<String>,
) -> bool {
    if is_definitely_number_expr_with_slices(expr, num_locals, immutable_slices) {
        return true;
    }
    matches!(
        expr,
        Expr::Binary(BinOp::Add, l, _)
            if is_definitely_number_expr_with_slices(l, num_locals, immutable_slices)
    )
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

/// True iff `expr` is a pure 1-argument `recv.has(key)` native `Map`/`Set` probe whose receiver
/// and argument have no heap writes or non-probe calls.
fn is_pure_probe_call(expr: &Expr) -> bool {
    let Expr::Call(callee, args) = expr else {
        return false;
    };
    if args.len() != 1 {
        return false;
    }
    let ArgOrElem::Value(arg) = &args[0] else {
        return false;
    };
    let Expr::Member(recv, prop) = callee.as_ref() else {
        return false;
    };
    prop == "has"
        && !expr_has_heap_write_or_mutating_call(recv)
        && !expr_has_heap_write_or_mutating_call(arg)
}

/// True iff `stmts` (outside nested functions) may write heap properties/elements or invoke any
/// call other than a pure 1-argument `.has(key)` probe.
fn stmts_have_heap_write_or_mutating_call(stmts: &[Stmt]) -> bool {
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
                Expr::Call(..) if is_pure_probe_call(expr) => std::ops::ControlFlow::Continue(()),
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

/// True iff `expr` may write heap properties/elements or invoke any call other than a pure
/// 1-argument `.has(key)` probe.
fn expr_has_heap_write_or_mutating_call(expr: &Expr) -> bool {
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
                Expr::Call(..) if is_pure_probe_call(expr) => std::ops::ControlFlow::Continue(()),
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
                    // Allow `u === 0 ? base : { $b: ..., $o: ... }` (and flipped `u !== 0 ? { ... } : base`)
                    // without marking `base` escaped.
                    let zero_cmp = match_zero_cmp_expr(c);
                    match zero_cmp {
                        Some((_, true))
                            if matches!(t.as_ref(), Expr::Ident(_))
                                && matches!(e.as_ref(), Expr::Object(_)) =>
                        {
                            self.visit_expr(e);
                        }
                        Some((_, false))
                            if matches!(e.as_ref(), Expr::Ident(_))
                                && matches!(t.as_ref(), Expr::Object(_)) =>
                        {
                            self.visit_expr(t);
                        }
                        _ => {
                            self.visit_expr(t);
                            self.visit_expr(e);
                        }
                    }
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

/// Whether evaluating `expr` allocates a fresh mutable JS container (`[...]`, `{...}`, `new ...`,
/// arrow closure) or calls arbitrary code. Such an expression must never be duplicated into
/// multiple slot-deref sites or write targets (doing so turns `[0][0] = x` into a write to a
/// throwaway array and folds subsequent reads back to `0`).
fn expr_allocates_fresh(expr: &Expr) -> bool {
    struct Finder(bool);
    impl Visit for Finder {
        fn visit_expr(&mut self, expr: &Expr) {
            if self.0 {
                return;
            }
            match expr {
                Expr::Array(_)
                | Expr::Object(_)
                | Expr::New { .. }
                | Expr::Arrow(..)
                | Expr::Call(..)
                | Expr::Raw(_) => {
                    self.0 = true;
                }
                _ => jsast::walk_expr(self, expr),
            }
        }
    }
    let mut f = Finder(false);
    f.visit_expr(expr);
    f.0
}

fn stmts_contain_loop(stmts: &[Stmt]) -> bool {
    struct LoopFinder(bool);
    impl Visit for LoopFinder {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            if self.0 || matches!(stmt, Stmt::FunctionDecl { .. }) {
                return;
            }
            if matches!(stmt, Stmt::While(..) | Stmt::LoopForever(_)) {
                self.0 = true;
                return;
            }
            jsast::walk_stmt(self, stmt);
        }
        fn visit_expr(&mut self, expr: &Expr) {
            if self.0 || matches!(expr, Expr::Arrow(..)) {
                return;
            }
            jsast::walk_expr(self, expr);
        }
    }
    let mut f = LoopFinder(false);
    for s in stmts {
        f.visit_stmt(s);
        if f.0 {
            return true;
        }
    }
    false
}

/// Rewrites every `var.$b[var.$o]` read and `var.$b[var.$o] = rhs` / `op= rhs` write target inside
/// `stmt` / `expr` to `buf[off]`.
struct SlotDerefRewriter<'a> {
    var: &'a str,
    buf: &'a Expr,
    off: &'a Expr,
    allow_const_array_fold: bool,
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
                if self.allow_const_array_fold {
                    if let (Expr::Array(items), Expr::Num(n)) = (self.buf, self.off) {
                        if *n == 0.0 && items.len() == 1 {
                            if let Some(sole) = items[0].as_value() {
                                *expr = sole.clone();
                                self.rewrote += 1;
                                return;
                            }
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
    rewrite_slot_derefs_stmt_with(stmt, var, buf, off, false)
}

fn rewrite_slot_derefs_stmt_with(
    stmt: &mut Stmt,
    var: &str,
    buf: &Expr,
    off: &Expr,
    allow_const_array_fold: bool,
) -> usize {
    let mut rw = SlotDerefRewriter {
        var,
        buf,
        off,
        allow_const_array_fold,
        rewrote: 0,
    };
    rw.visit_stmt_mut(stmt);
    rw.rewrote
}

fn rewrite_slot_derefs_expr(expr: &mut Expr, var: &str, buf: &Expr, off: &Expr) -> usize {
    rewrite_slot_derefs_expr_with(expr, var, buf, off, false)
}

fn rewrite_slot_derefs_expr_with(
    expr: &mut Expr,
    var: &str,
    buf: &Expr,
    off: &Expr,
    allow_const_array_fold: bool,
) -> usize {
    let mut rw = SlotDerefRewriter {
        var,
        buf,
        off,
        allow_const_array_fold,
        rewrote: 0,
    };
    rw.visit_expr_mut(expr);
    rw.rewrote
}

struct SlotDerefToIdentRewriter<'a> {
    var: &'a str,
    rewrote: usize,
}

impl VisitMut for SlotDerefToIdentRewriter<'_> {
    fn visit_stmt_mut(&mut self, stmt: &mut Stmt) {
        if matches!(stmt, Stmt::FunctionDecl { .. }) {
            return;
        }
        jsast::walk_stmt_mut(self, stmt);
    }

    fn visit_expr_mut(&mut self, expr: &mut Expr) {
        if matches!(expr, Expr::Arrow(..)) {
            return;
        }
        if let Expr::Index(obj, idx) = expr {
            if is_slot_deref_parts(obj, idx, self.var) {
                *expr = Expr::Ident(self.var.to_owned());
                self.rewrote += 1;
                return;
            }
        }
        jsast::walk_expr_mut(self, expr);
    }
}

fn rewrite_slot_derefs_to_ident_stmt(stmt: &mut Stmt, var: &str) -> usize {
    let mut rw = SlotDerefToIdentRewriter { var, rewrote: 0 };
    rw.visit_stmt_mut(stmt);
    rw.rewrote
}

fn rewrite_slot_derefs_to_ident_expr(expr: &mut Expr, var: &str) -> usize {
    let mut rw = SlotDerefToIdentRewriter { var, rewrote: 0 };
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

/// Controls which heap writes act as barriers before a `var.$b[var.$o]` deref.
#[derive(Clone, Copy, Eq, PartialEq)]
enum HeapEffectMode {
    /// Any property/index write or non-probe call acts as a heap barrier.
    AllHeapWrites,
    /// For proven numeric-index read-only element loads `buf[num_idx]`: plain named-property
    /// writes `obj.prop = rhs` (where `prop` is non-array-index and non-special, and neither
    /// `obj` nor `rhs` has a mutating call or aliasing heap write) cannot alias `buf[num_idx]`.
    NumericElemLoadOnly,
}

/// True iff `prop` is a non-array-index, non-special named object property whose assignment
/// (`obj.prop = rhs` or `obj["prop"] = rhs`) cannot alias a numeric (or `num + any`) array/
/// TypedArray element read `buf[idx]` or mutate a slot descriptor (`$b`/`$o`/`$l`).
fn is_non_aliasing_named_prop(prop: &str) -> bool {
    if prop.is_empty()
        || prop.starts_with("NaN")
        || prop.starts_with("Infinity")
        || matches!(
            prop,
            "length" | "__proto__" | "prototype" | "constructor" | ptr::BUF | ptr::OFF | ptr::LEN
        )
    {
        return false;
    }
    let first = prop.as_bytes()[0];
    !first.is_ascii_digit() && first != b'-'
}

fn expr_has_heap_write_for_mode(expr: &Expr, mode: HeapEffectMode) -> bool {
    if mode == HeapEffectMode::AllHeapWrites {
        return expr_has_heap_write_or_mutating_call(expr);
    }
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
                Expr::Call(..) if is_pure_probe_call(expr) => std::ops::ControlFlow::Continue(()),
                Expr::Assign(AssignTarget::Member { object, prop }, rhs)
                | Expr::CompoundAssign(_, AssignTarget::Member { object, prop }, rhs)
                    if is_non_aliasing_named_prop(prop.as_str()) =>
                {
                    self.visit_expr(object)?;
                    self.visit_expr(rhs)
                }
                Expr::Assign(AssignTarget::Index(object, key), rhs)
                | Expr::CompoundAssign(_, AssignTarget::Index(object, key), rhs)
                    if matches!(key.as_ref(), Expr::Str(prop) if is_non_aliasing_named_prop(prop)) =>
                {
                    self.visit_expr(object)?;
                    self.visit_expr(rhs)
                }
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

fn stmts_have_heap_write_for_mode(stmts: &[Stmt], mode: HeapEffectMode) -> bool {
    if mode == HeapEffectMode::AllHeapWrites {
        return stmts_have_heap_write_or_mutating_call(stmts);
    }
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
                Expr::Call(..) if is_pure_probe_call(expr) => std::ops::ControlFlow::Continue(()),
                Expr::Assign(AssignTarget::Member { object, prop }, rhs)
                | Expr::CompoundAssign(_, AssignTarget::Member { object, prop }, rhs)
                    if is_non_aliasing_named_prop(prop.as_str()) =>
                {
                    self.visit_expr(object)?;
                    self.visit_expr(rhs)
                }
                Expr::Assign(AssignTarget::Index(object, key), rhs)
                | Expr::CompoundAssign(_, AssignTarget::Index(object, key), rhs)
                    if matches!(key.as_ref(), Expr::Str(prop) if is_non_aliasing_named_prop(prop)) =>
                {
                    self.visit_expr(object)?;
                    self.visit_expr(rhs)
                }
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

/// Checks whether evaluating `expr` can execute a heap write or non-probe call BEFORE a
/// `var.$b[var.$o]` deref inside `expr`.
fn expr_has_heap_effect_before_deref(expr: &Expr, var: &str) -> bool {
    expr_has_heap_effect_before_deref_with(expr, var, HeapEffectMode::AllHeapWrites)
}

fn expr_has_heap_effect_before_deref_with(expr: &Expr, var: &str, mode: HeapEffectMode) -> bool {
    if !expr_has_heap_write_for_mode(expr, mode) || !expr_has_deref(expr, var) {
        return false;
    }
    match expr {
        // `v.$b[v.$o] = rhs`: target `v.$b` and `v.$o` evaluate before `rhs`.
        Expr::Assign(AssignTarget::Index(obj, idx), rhs) if is_slot_deref_parts(obj, idx, var) => {
            expr_has_heap_effect_before_deref_with(rhs, var, mode)
        }
        // `obj[idx] = rhs`: JS evaluates `obj`, then `idx`, then `rhs`, writing `obj[idx]` last.
        Expr::Assign(AssignTarget::Index(obj, idx), rhs) => {
            if expr_has_heap_effect_before_deref_with(obj, var, mode) {
                return true;
            }
            let obj_eff = expr_has_heap_write_for_mode(obj, mode);
            if obj_eff && expr_has_deref(idx, var) {
                return true;
            }
            if expr_has_heap_effect_before_deref_with(idx, var, mode) {
                return true;
            }
            let idx_eff = obj_eff || expr_has_heap_write_for_mode(idx, mode);
            if idx_eff && expr_has_deref(rhs, var) {
                return true;
            }
            expr_has_heap_effect_before_deref_with(rhs, var, mode)
        }
        // `obj.prop = rhs`: JS evaluates `obj`, then `rhs`, writing `obj.prop` last.
        Expr::Assign(AssignTarget::Member { object, .. }, rhs) => {
            if expr_has_heap_effect_before_deref_with(object, var, mode) {
                return true;
            }
            if expr_has_heap_write_for_mode(object, mode) && expr_has_deref(rhs, var) {
                return true;
            }
            expr_has_heap_effect_before_deref_with(rhs, var, mode)
        }
        Expr::Assign(AssignTarget::Ident(_), rhs) => {
            expr_has_heap_effect_before_deref_with(rhs, var, mode)
        }
        Expr::Member(inner, _) | Expr::Unary(_, inner) => {
            expr_has_heap_effect_before_deref_with(inner, var, mode)
        }
        Expr::Index(obj, idx) => {
            if expr_has_heap_effect_before_deref_with(obj, var, mode) {
                return true;
            }
            if expr_has_heap_write_for_mode(obj, mode) && expr_has_deref(idx, var) {
                return true;
            }
            expr_has_heap_effect_before_deref_with(idx, var, mode)
        }
        Expr::Binary(_, lhs, rhs) => {
            if expr_has_heap_effect_before_deref_with(lhs, var, mode) {
                return true;
            }
            if expr_has_heap_write_for_mode(lhs, mode) && expr_has_deref(rhs, var) {
                return true;
            }
            expr_has_heap_effect_before_deref_with(rhs, var, mode)
        }
        Expr::Call(callee, args) => {
            if expr_has_heap_write_for_mode(callee, mode) {
                return true;
            }
            let mut seen_effect = false;
            for arg in args {
                let ArgOrElem::Value(ae) = arg else {
                    return true;
                };
                if expr_has_deref(ae, var)
                    && (seen_effect || expr_has_heap_effect_before_deref_with(ae, var, mode))
                {
                    return true;
                }
                if expr_has_heap_write_for_mode(ae, mode) {
                    seen_effect = true;
                }
            }
            false
        }
        _ => true,
    }
}

/// Scans `stmts` sequentially starting with `seen_effect`, returning `Ok(after_effect)` iff NO
/// `var.$b[var.$o]` deref can execute after a heap write or non-probe call. Handles `Stmt::If`
/// branches precisely (sibling arms are mutually exclusive) and fails closed on
/// loops/switches/try.
fn check_stmts_heap_effect_before_deref(
    stmts: &[Stmt],
    var: &str,
    seen_effect: bool,
) -> Result<bool, ()> {
    check_stmts_heap_effect_before_deref_with(
        stmts,
        var,
        seen_effect,
        HeapEffectMode::AllHeapWrites,
    )
}

fn check_stmts_heap_effect_before_deref_with(
    stmts: &[Stmt],
    var: &str,
    mut seen_effect: bool,
    mode: HeapEffectMode,
) -> Result<bool, ()> {
    for stmt in stmts {
        match stmt {
            Stmt::ExprStmt(expr) | Stmt::Let(_, Some(expr)) | Stmt::Const(_, expr) => {
                if seen_effect {
                    if expr_has_deref(expr, var) {
                        return Err(());
                    }
                } else if expr_has_heap_effect_before_deref_with(expr, var, mode) {
                    return Err(());
                }
                if expr_has_heap_write_for_mode(expr, mode) {
                    seen_effect = true;
                }
            }
            Stmt::Let(_, None) => {}
            Stmt::If(cond, then_stmts, else_stmts) => {
                if seen_effect {
                    if expr_has_deref(cond, var) {
                        return Err(());
                    }
                } else if expr_has_heap_effect_before_deref_with(cond, var, mode) {
                    return Err(());
                }
                let cond_effect = seen_effect || expr_has_heap_write_for_mode(cond, mode);
                let then_after =
                    check_stmts_heap_effect_before_deref_with(then_stmts, var, cond_effect, mode)?;
                let else_after = match else_stmts {
                    Some(es) => {
                        check_stmts_heap_effect_before_deref_with(es, var, cond_effect, mode)?
                    }
                    None => cond_effect,
                };
                seen_effect = then_after || else_after;
            }
            Stmt::Block(inner) => {
                seen_effect =
                    check_stmts_heap_effect_before_deref_with(inner, var, seen_effect, mode)?;
            }
            Stmt::Labeled(_, inner) if matches!(inner.as_ref(), Stmt::Block(_)) => {
                if let Stmt::Block(inner_b) = inner.as_ref() {
                    seen_effect =
                        check_stmts_heap_effect_before_deref_with(inner_b, var, seen_effect, mode)?;
                }
            }
            Stmt::Return(Some(expr)) | Stmt::Throw(expr) => {
                if seen_effect {
                    if expr_has_deref(expr, var) {
                        return Err(());
                    }
                } else if expr_has_heap_effect_before_deref_with(expr, var, mode) {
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
                if stmts_have_heap_write_for_mode(std::slice::from_ref(other), mode) {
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

fn stmt_unconditionally_derefs_before_effect(stmt: &Stmt, var: &str) -> bool {
    let expr = match stmt {
        Stmt::ExprStmt(e) | Stmt::Return(Some(e)) => e,
        Stmt::If(cond, _, _) => cond,
        _ => return false,
    };
    expr_unconditionally_derefs_before_effect(expr, var)
}

/// True iff `expr` is guaranteed to evaluate `var.$b[var.$o]` before any call, heap write, local
/// assignment side effect, or conditional short-circuit.
fn expr_unconditionally_derefs_before_effect(expr: &Expr, var: &str) -> bool {
    match expr {
        Expr::Index(obj, idx) if is_slot_deref_parts(obj, idx, var) => true,
        Expr::Member(inner, _) | Expr::Unary(_, inner) => {
            expr_unconditionally_derefs_before_effect(inner, var)
        }
        Expr::Index(obj, idx) => {
            expr_unconditionally_derefs_before_effect(obj, var)
                || (!expr_has_side_effect(obj)
                    && !expr_reads_heap(obj)
                    && expr_unconditionally_derefs_before_effect(idx, var))
        }
        Expr::Assign(AssignTarget::Ident(_), rhs) => {
            expr_unconditionally_derefs_before_effect(rhs, var)
        }
        Expr::Binary(op, lhs, rhs) => {
            expr_unconditionally_derefs_before_effect(lhs, var)
                || (!matches!(op, BinOp::And | BinOp::Or)
                    && !expr_has_side_effect(lhs)
                    && !expr_reads_heap(lhs)
                    && expr_unconditionally_derefs_before_effect(rhs, var))
        }
        Expr::Call(callee, args) => {
            if expr_unconditionally_derefs_before_effect(callee, var) {
                return true;
            }
            if expr_has_side_effect(callee) {
                return false;
            }
            for a in args {
                let ArgOrElem::Value(e) = a else {
                    return false;
                };
                if expr_unconditionally_derefs_before_effect(e, var) {
                    return true;
                }
                if expr_has_side_effect(e) || expr_reads_heap(e) {
                    return false;
                }
            }
            false
        }
        _ => false,
    }
}

/// Enclosing control-flow continuation frame used to prove a multi-def local is dead along every
/// path leaving a block (normal fallthrough, `continue` back to a loop header that overwrites it
/// before reading, or `break` to post-loop statements).
#[derive(Clone, Copy)]
enum ExitFrame<'a> {
    Seq {
        tail: &'a [Stmt],
    },
    Loop {
        label: Option<&'a str>,
        header_prefix: &'a [Stmt],
        while_cond: Option<&'a Expr>,
    },
    LabeledBlock {
        label: &'a str,
    },
    Unknown,
}

#[derive(Clone, Copy)]
struct SelfLoopInfo<'a> {
    label: Option<&'a str>,
    while_cond: Option<&'a Expr>,
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum VarKillState {
    /// Definitely overwritten before any read, or definitely returned/thrown/exited into a dead
    /// continuation.
    Dead,
    /// Falls through without reading or unconditionally killing `var`.
    Fallthrough,
    /// May read `var` before killing it, or hit unmodeled control flow (fail closed).
    Live,
}

/// True iff `expr` may read `var` (or contains `Expr::Raw`, failing closed). Top-level
/// `Assign(Ident(lhs), rhs)` reads only `rhs`; `CompoundAssign` reads both target and `rhs`.
fn expr_may_read_ident(expr: &Expr, var: &str) -> bool {
    struct ReadFinder<'a> {
        var: &'a str,
    }
    impl TryVisit for ReadFinder<'_> {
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
                Expr::Raw(..) => std::ops::ControlFlow::Break(()),
                Expr::Ident(id) if id == self.var => std::ops::ControlFlow::Break(()),
                Expr::Assign(AssignTarget::Ident(_), rhs) => self.visit_expr(rhs),
                Expr::CompoundAssign(_, AssignTarget::Ident(id), rhs) => {
                    if id == self.var {
                        return std::ops::ControlFlow::Break(());
                    }
                    self.visit_expr(rhs)
                }
                _ => jsast::try_walk_expr(self, expr),
            }
        }
    }
    ReadFinder { var }.visit_expr(expr).is_break()
}

fn stmts_may_read_ident_or_outer_jump(stmts: &[Stmt], var: &str) -> bool {
    struct Finder<'a> {
        var: &'a str,
    }
    impl TryVisit for Finder<'_> {
        type Break = ();
        fn visit_stmt(&mut self, stmt: &Stmt) -> std::ops::ControlFlow<()> {
            match stmt {
                Stmt::FunctionDecl { .. } => std::ops::ControlFlow::Continue(()),
                Stmt::Break(Some(_)) | Stmt::Continue(Some(_)) | Stmt::TryCatch { .. } => {
                    std::ops::ControlFlow::Break(())
                }
                _ => jsast::try_walk_stmt(self, stmt),
            }
        }
        fn visit_expr(&mut self, expr: &Expr) -> std::ops::ControlFlow<()> {
            match expr {
                Expr::Arrow(..) => std::ops::ControlFlow::Continue(()),
                Expr::Raw(..) => std::ops::ControlFlow::Break(()),
                Expr::Ident(id) if id == self.var => std::ops::ControlFlow::Break(()),
                _ => jsast::try_walk_expr(self, expr),
            }
        }
    }
    Finder { var }.visit_stmts(stmts).is_break()
}

fn check_stmts_var_dead(
    stmts: &[Stmt],
    var: &str,
    frames: &[ExitFrame<'_>],
    depth: u8,
) -> VarKillState {
    if depth > 16 {
        return VarKillState::Live;
    }
    for stmt in stmts {
        match stmt {
            Stmt::Loc(_) | Stmt::Comment(_) | Stmt::FunctionDecl { .. } => {}
            Stmt::ExprStmt(expr) => {
                if let Expr::Assign(AssignTarget::Ident(lhs), rhs) = expr {
                    if lhs == var {
                        return if expr_may_read_ident(rhs, var) {
                            VarKillState::Live
                        } else {
                            VarKillState::Dead
                        };
                    }
                }
                if expr_may_read_ident(expr, var) {
                    return VarKillState::Live;
                }
            }
            Stmt::Let(lhs, init) => {
                if init.as_ref().is_some_and(|e| expr_may_read_ident(e, var)) {
                    return VarKillState::Live;
                }
                if lhs == var {
                    return VarKillState::Dead;
                }
            }
            Stmt::Const(lhs, init) => {
                if expr_may_read_ident(init, var) {
                    return VarKillState::Live;
                }
                if lhs == var {
                    return VarKillState::Dead;
                }
            }
            Stmt::Return(opt_e) => {
                return if opt_e.as_ref().is_some_and(|e| expr_may_read_ident(e, var)) {
                    VarKillState::Live
                } else {
                    VarKillState::Dead
                };
            }
            Stmt::Throw(e) => {
                return if expr_may_read_ident(e, var) {
                    VarKillState::Live
                } else {
                    VarKillState::Dead
                };
            }
            Stmt::Continue(lbl) => {
                let target = frames.iter().enumerate().rev().find(|(_, f)| match f {
                    ExitFrame::Loop { label, .. } => match lbl.as_deref() {
                        None => true,
                        Some(want) => *label == Some(want),
                    },
                    _ => false,
                });
                let Some((
                    idx,
                    ExitFrame::Loop {
                        header_prefix,
                        while_cond,
                        ..
                    },
                )) = target
                else {
                    return VarKillState::Live;
                };
                if while_cond.is_some_and(|c| expr_may_read_ident(c, var)) {
                    return VarKillState::Live;
                }
                return if check_stmts_var_dead(header_prefix, var, &frames[..idx], depth + 1)
                    == VarKillState::Dead
                {
                    VarKillState::Dead
                } else {
                    VarKillState::Live
                };
            }
            Stmt::Break(lbl) => {
                let target = frames.iter().enumerate().rev().find(|(_, f)| match f {
                    ExitFrame::Loop { label, .. } => match lbl.as_deref() {
                        None => true,
                        Some(want) => *label == Some(want),
                    },
                    ExitFrame::LabeledBlock { label } => {
                        lbl.as_deref().is_some_and(|want| want == *label)
                    }
                    _ => false,
                });
                let Some((idx, _)) = target else {
                    return VarKillState::Live;
                };
                return if var_dead_from_frames(var, &frames[..idx], depth + 1) {
                    VarKillState::Dead
                } else {
                    VarKillState::Live
                };
            }
            Stmt::If(cond, then_b, else_b) => {
                if expr_may_read_ident(cond, var) {
                    return VarKillState::Live;
                }
                let then_st = check_stmts_var_dead(then_b, var, frames, depth + 1);
                if then_st == VarKillState::Live {
                    return VarKillState::Live;
                }
                let else_st = match else_b {
                    Some(eb) => check_stmts_var_dead(eb, var, frames, depth + 1),
                    None => VarKillState::Fallthrough,
                };
                if else_st == VarKillState::Live {
                    return VarKillState::Live;
                }
                if then_st == VarKillState::Dead && else_st == VarKillState::Dead {
                    return VarKillState::Dead;
                }
            }
            Stmt::Block(inner) => match check_stmts_var_dead(inner, var, frames, depth + 1) {
                VarKillState::Live => return VarKillState::Live,
                VarKillState::Dead => return VarKillState::Dead,
                VarKillState::Fallthrough => {}
            },
            Stmt::While(cond, body) => {
                if expr_may_read_ident(cond, var) || stmts_may_read_ident_or_outer_jump(body, var) {
                    return VarKillState::Live;
                }
            }
            Stmt::LoopForever(body) => {
                if stmts_may_read_ident_or_outer_jump(body, var) {
                    return VarKillState::Live;
                }
            }
            _ => return VarKillState::Live,
        }
    }
    VarKillState::Fallthrough
}

fn var_dead_from_frames(var: &str, frames: &[ExitFrame<'_>], depth: u8) -> bool {
    if depth > 16 {
        return false;
    }
    for idx in (0..frames.len()).rev() {
        match frames[idx] {
            ExitFrame::Seq { tail } => {
                match check_stmts_var_dead(tail, var, &frames[..idx], depth + 1) {
                    VarKillState::Dead => return true,
                    VarKillState::Live => return false,
                    VarKillState::Fallthrough => {}
                }
            }
            ExitFrame::Loop {
                header_prefix,
                while_cond,
                ..
            } => {
                if while_cond.is_some_and(|c| expr_may_read_ident(c, var)) {
                    return false;
                }
                // If `header_prefix` falls through without killing `var`, execution re-enters the
                // current statement where `var` might be read: fail closed!
                return check_stmts_var_dead(header_prefix, var, &frames[..idx], depth + 1)
                    == VarKillState::Dead;
            }
            ExitFrame::LabeledBlock { .. } => {}
            ExitFrame::Unknown => return false,
        }
    }
    // Reached end of function body: non-captured local `var` is dead.
    true
}

/// Checks that every `break`/`continue` inside `stmts` (targeting an enclosing frame outside
/// `stmts`) lands where `var` is dead. Fails closed on `try/catch`, `switch`, or unknown labels.
fn exits_inside_range_kill_var(
    stmts: &[Stmt],
    var: &str,
    frames: &[ExitFrame<'_>],
    nested_loop_depth: u32,
) -> bool {
    for (idx, stmt) in stmts.iter().enumerate() {
        match stmt {
            Stmt::FunctionDecl { .. }
            | Stmt::ExprStmt(_)
            | Stmt::Let(..)
            | Stmt::Const(..)
            | Stmt::Lets(..)
            | Stmt::Return(_)
            | Stmt::Throw(_)
            | Stmt::Loc(_)
            | Stmt::Comment(_) => {}
            Stmt::Break(None) => {
                if nested_loop_depth == 0
                    && check_stmts_var_dead(std::slice::from_ref(stmt), var, frames, 0)
                        != VarKillState::Dead
                {
                    return false;
                }
            }
            Stmt::Continue(None) => {
                if nested_loop_depth == 0
                    && check_stmts_var_dead(std::slice::from_ref(stmt), var, frames, 0)
                        != VarKillState::Dead
                {
                    return false;
                }
            }
            Stmt::Break(Some(_)) | Stmt::Continue(Some(_)) => {
                if check_stmts_var_dead(std::slice::from_ref(stmt), var, frames, 0)
                    != VarKillState::Dead
                {
                    return false;
                }
            }
            Stmt::If(_, then_b, else_b) => {
                if !exits_inside_range_kill_var(then_b, var, frames, nested_loop_depth) {
                    return false;
                }
                if let Some(eb) = else_b {
                    if !exits_inside_range_kill_var(eb, var, frames, nested_loop_depth) {
                        return false;
                    }
                }
            }
            Stmt::Block(inner) => {
                if !exits_inside_range_kill_var(inner, var, frames, nested_loop_depth) {
                    return false;
                }
            }
            Stmt::Labeled(lbl, inner) if matches!(inner.as_ref(), Stmt::Block(_)) => {
                if let Stmt::Block(inner_b) = inner.as_ref() {
                    let mut child_frames: Vec<ExitFrame<'_>> = Vec::with_capacity(frames.len() + 2);
                    child_frames.extend_from_slice(frames);
                    if idx + 1 < stmts.len() {
                        child_frames.push(ExitFrame::Seq {
                            tail: &stmts[idx + 1..],
                        });
                    }
                    child_frames.push(ExitFrame::LabeledBlock {
                        label: lbl.as_str(),
                    });
                    if !exits_inside_range_kill_var(inner_b, var, &child_frames, nested_loop_depth)
                    {
                        return false;
                    }
                }
            }
            Stmt::While(_, inner) | Stmt::LoopForever(inner) => {
                if !exits_inside_range_kill_var(inner, var, frames, nested_loop_depth + 1) {
                    return false;
                }
            }
            _ => return false,
        }
    }
    true
}

fn is_var_dead_after_stmts(after: &[Stmt], var: &str, frames: &[ExitFrame<'_>]) -> bool {
    match check_stmts_var_dead(after, var, frames, 0) {
        VarKillState::Dead => true,
        VarKillState::Live => false,
        VarKillState::Fallthrough => var_dead_from_frames(var, frames, 0),
    }
}

struct SlotFuseCtx<'a> {
    local_names: &'a HashSet<String>,
    immutable_slices: &'a HashSet<String>,
    rw: LocalRwSummary,
    uninit_locals: HashSet<String>,
    has_try: bool,
    string_off_locals: HashSet<String>,
    hoisted_aliases: HashMap<String, (String, &'static str)>,
    proven_non_null_bases: HashSet<String>,
    /// Maps a single-write uninitialized buffer alias `m` (assigned exclusively inside a guarded
    /// LICM `if (cond) { m = base.$b; ... }` that cannot carry a stale value from a prior outer
    /// loop iteration for a different `base`) to `base`: any non-throwing `m[idx]` read proves
    /// `m !== undefined`, which proves `m = base.$b` executed and therefore `base` is non-nullish.
    guarded_buf_proves_base_non_null: HashMap<String, String>,
    immutable_slot_bases: HashSet<String>,
    zero_off_bases: HashSet<String>,
    proven_num_locals: HashSet<String>,
    used_names: HashSet<String>,
    extra_decls: Vec<(String, Option<Expr>)>,
}

/// Collects every identifier appearing anywhere in `stmts` (including nested closures, inner
/// functions, catch bindings, and property-access roots) so freshly allocated `$sb_N`/`$so_N`
/// locals can never collide with any existing local, parameter, or global.
fn collect_all_idents_stmts(stmts: &[Stmt], seed: &HashSet<String>) -> HashSet<String> {
    struct Collector {
        out: HashSet<String>,
    }
    impl Visit for Collector {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            match stmt {
                Stmt::Let(name, _) | Stmt::Const(name, _) => {
                    self.out.insert(name.clone());
                }
                Stmt::Lets(decls) => {
                    for (name, _) in decls {
                        self.out.insert(name.clone());
                    }
                }
                Stmt::FunctionDecl { name, params, .. } => {
                    self.out.insert(name.clone());
                    for p in params {
                        self.out.insert(p.clone());
                    }
                }
                Stmt::TryCatch { binding, .. } => {
                    self.out.insert(binding.clone());
                }
                _ => {}
            }
            jsast::walk_stmt(self, stmt);
        }
        fn visit_expr(&mut self, expr: &Expr) {
            match expr {
                Expr::Ident(id) => {
                    self.out.insert(id.clone());
                }
                Expr::Arrow(params, _) => {
                    for p in params {
                        self.out.insert(p.clone());
                    }
                }
                Expr::Assign(AssignTarget::Ident(id), _)
                | Expr::CompoundAssign(_, AssignTarget::Ident(id), _) => {
                    self.out.insert(id.clone());
                }
                _ => {}
            }
            jsast::walk_expr(self, expr);
        }
    }
    let mut c = Collector { out: seed.clone() };
    c.visit_stmts(stmts);
    c.out
}

fn alloc_fresh_slot_local(
    used_names: &mut HashSet<String>,
    extra_decls: &mut Vec<(String, Option<Expr>)>,
    prefix: &str,
) -> String {
    let mut n = 0usize;
    loop {
        let cand = format!("{prefix}{n}");
        if used_names.insert(cand.clone()) {
            extra_decls.push((cand.clone(), None));
            return cand;
        }
        n += 1;
    }
}

fn prepend_slot_decls(body: &mut Vec<Stmt>, extra: Vec<(String, Option<Expr>)>) {
    if extra.is_empty() {
        return;
    }
    if let Some(Stmt::Lets(existing)) = body.first_mut() {
        existing.extend(extra);
    } else {
        body.insert(0, jsast::lets(extra));
    }
}

/// True iff `expr` or any statement in `stmts` directly assigns to a `.$b` or `.$o` property.
fn expr_writes_slot_prop(expr: &Expr) -> bool {
    struct Finder;
    impl TryVisit for Finder {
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
                Expr::Raw(..) => std::ops::ControlFlow::Break(()),
                Expr::Assign(AssignTarget::Member { prop, .. }, _)
                | Expr::CompoundAssign(_, AssignTarget::Member { prop, .. }, _)
                    if prop == ptr::BUF || prop == ptr::OFF =>
                {
                    std::ops::ControlFlow::Break(())
                }
                _ => jsast::try_walk_expr(self, expr),
            }
        }
    }
    Finder.visit_expr(expr).is_break()
}

fn stmts_write_slot_prop(stmts: &[Stmt]) -> bool {
    struct Finder;
    impl TryVisit for Finder {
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
                Expr::Raw(..) => std::ops::ControlFlow::Break(()),
                Expr::Assign(AssignTarget::Member { prop, .. }, _)
                | Expr::CompoundAssign(_, AssignTarget::Member { prop, .. }, _)
                    if prop == ptr::BUF || prop == ptr::OFF =>
                {
                    std::ops::ControlFlow::Break(())
                }
                _ => jsast::try_walk_expr(self, expr),
            }
        }
    }
    Finder.visit_stmts(stmts).is_break()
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
                    match match_zero_cmp_expr(c) {
                        Some((_, true))
                            if matches!(t.as_ref(), Expr::Ident(_))
                                && matches!(e.as_ref(), Expr::Object(_)) =>
                        {
                            self.visit_expr(e);
                        }
                        Some((_, false))
                            if matches!(e.as_ref(), Expr::Ident(_))
                                && matches!(t.as_ref(), Expr::Object(_)) =>
                        {
                            self.visit_expr(t);
                        }
                        _ => {
                            self.visit_expr(t);
                            self.visit_expr(e);
                        }
                    }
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

struct BlockSlotFacts {
    approved_non_null: Vec<(usize, String)>,
    approved_aliases: Vec<(usize, String, String, &'static str)>,
    approved_guarded_bufs: Vec<(usize, String, String)>,
}

/// Pre-scans candidate block-scoped hoisted aliases (`T = b.$b; U = b.$o;`), non-null base proofs,
/// and guarded LICM hoisting proofs (`if (guard) { m = base.$b; ... }`) and resolves all tail
/// write/escape checks in a single O(S) backward suffix scan over `stmts`.
fn precompute_block_slot_facts(
    stmts: &[Stmt],
    ctx: &SlotFuseCtx<'_>,
    in_loop: bool,
) -> BlockSlotFacts {
    let len = stmts.len();
    let mut out = BlockSlotFacts {
        approved_non_null: Vec::new(),
        approved_aliases: Vec::new(),
        approved_guarded_bufs: Vec::new(),
    };
    if len < 2 {
        return out;
    }

    struct NonNullCand {
        stmt_idx: usize,
        base: String,
    }
    struct AliasCand {
        stmt_idx: usize,
        lhs: String,
        base: String,
        tag: &'static str,
    }
    struct GuardedBufCand {
        stmt_idx: usize,
        buf_lhs: String,
        base: String,
    }

    let mut non_null_cands: Vec<NonNullCand> = Vec::new();
    let mut alias_cands: Vec<AliasCand> = Vec::new();
    let mut guarded_cands: Vec<GuardedBufCand> = Vec::new();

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
                let base_ok = ctx
                    .rw
                    .usage
                    .get(base)
                    .is_none_or(|bu| !bu.in_closure && !bu.shadowed);
                if base_ok && !ctx.proven_non_null_bases.contains(base) {
                    non_null_cands.push(NonNullCand {
                        stmt_idx: i,
                        base: base.clone(),
                    });
                }
                if ctx.local_names.contains(lhs)
                    && !ctx.hoisted_aliases.contains_key(lhs)
                    && ctx
                        .rw
                        .usage
                        .get(lhs)
                        .is_some_and(|u| !u.in_closure && !u.shadowed)
                    && base_ok
                {
                    alias_cands.push(AliasCand {
                        stmt_idx: i,
                        lhs: lhs.to_owned(),
                        base: base.clone(),
                        tag,
                    });
                }
            }
        } else if let Stmt::If(_, then_b, None) = stmt {
            // Guarded LICM hoisting (`if (guard) { m = base.$b; n = base.$o; }`): when `m` is
            // a single-write uninitialized `let m;` local and cannot carry a value from a
            // prior outer-loop iteration for a different `base` (`!in_loop || base.writes == 0`),
            // any subsequent non-throwing `m[idx]` read proves `m !== undefined`, which proves
            // `m = base.$b` executed and therefore `base` is non-nullish.
            let mut guarded_base: Option<&str> = None;
            let mut buf_lhs: Vec<&str> = Vec::new();
            let mut all_slot_loads = true;
            for s in then_b {
                if matches!(s, Stmt::Loc(_) | Stmt::Comment(_)) {
                    continue;
                }
                let Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(lhs), rhs)) = s else {
                    all_slot_loads = false;
                    break;
                };
                let Expr::Member(obj, prop) = rhs.as_ref() else {
                    all_slot_loads = false;
                    break;
                };
                let Expr::Ident(base) = obj.as_ref() else {
                    all_slot_loads = false;
                    break;
                };
                if lhs == base || (prop != ptr::BUF && prop != ptr::OFF) {
                    all_slot_loads = false;
                    break;
                }
                if let Some(prev_base) = guarded_base {
                    if prev_base != base {
                        all_slot_loads = false;
                        break;
                    }
                } else {
                    guarded_base = Some(base.as_str());
                }
                if prop == ptr::BUF {
                    buf_lhs.push(lhs.as_str());
                }
            }
            if all_slot_loads {
                if let Some(base) = guarded_base {
                    let base_usage = ctx.rw.usage.get(base);
                    let base_ok = base_usage.is_none_or(|bu| !bu.in_closure && !bu.shadowed);
                    let base_writes = base_usage.map_or(0, |bu| bu.writes);
                    if base_ok && (!in_loop || base_writes == 0) {
                        for m in buf_lhs {
                            let m_ok =
                                ctx.uninit_locals.contains(m)
                                    && ctx.rw.usage.get(m).is_some_and(|u| {
                                        u.writes == 1 && !u.in_closure && !u.shadowed
                                    });
                            if m_ok {
                                guarded_cands.push(GuardedBufCand {
                                    stmt_idx: i,
                                    buf_lhs: m.to_owned(),
                                    base: base.to_owned(),
                                });
                            }
                        }
                    }
                }
            }
        }
    }

    let min_i = [
        non_null_cands.first().map(|c| c.stmt_idx),
        alias_cands.first().map(|c| c.stmt_idx),
        guarded_cands.first().map(|c| c.stmt_idx),
    ]
    .into_iter()
    .flatten()
    .min();
    let Some(min_i) = min_i else {
        return out;
    };

    let mut watch_writes: HashMap<&str, usize> = HashMap::new();
    let mut watch_bases: HashMap<&str, usize> = HashMap::new();
    for c in &non_null_cands {
        let next = watch_writes.len();
        watch_writes.entry(c.base.as_str()).or_insert(next);
    }
    for c in &alias_cands {
        let next_w = watch_writes.len();
        watch_writes.entry(c.lhs.as_str()).or_insert(next_w);
        let next_b = watch_bases.len();
        watch_bases.entry(c.base.as_str()).or_insert(next_b);
    }
    for c in &guarded_cands {
        let next_b = watch_writes.len();
        watch_writes.entry(c.base.as_str()).or_insert(next_b);
        let next_m = watch_writes.len();
        watch_writes.entry(c.buf_lhs.as_str()).or_insert(next_m);
    }

    let mut last_write: Vec<Option<usize>> = vec![None; watch_writes.len()];
    let mut last_base_bad: Vec<Option<usize>> = vec![None; watch_bases.len()];
    let mut rem_writes = last_write.len();
    let mut rem_bases = last_base_bad.len();
    let mut last_raw: Option<usize> = None;

    for j in (min_i + 1..len).rev() {
        if rem_writes > 0 || last_raw.is_none() {
            let res = visit_local_writes_stmts(std::slice::from_ref(&stmts[j]), |name, _, _| {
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

    for c in &non_null_cands {
        let raw_after = last_raw.is_some_and(|r| r > c.stmt_idx);
        let base_written_after =
            last_write[watch_writes[c.base.as_str()]].is_some_and(|w| w > c.stmt_idx);
        if !raw_after && !base_written_after {
            out.approved_non_null.push((c.stmt_idx, c.base.clone()));
        }
    }
    for c in &alias_cands {
        let raw_after = last_raw.is_some_and(|r| r > c.stmt_idx);
        let lhs_written_after =
            last_write[watch_writes[c.lhs.as_str()]].is_some_and(|w| w > c.stmt_idx);
        let base_bad_after =
            last_base_bad[watch_bases[c.base.as_str()]].is_some_and(|b| b > c.stmt_idx);
        if !raw_after && !lhs_written_after && !base_bad_after {
            out.approved_aliases
                .push((c.stmt_idx, c.lhs.clone(), c.base.clone(), c.tag));
        }
    }
    for c in &guarded_cands {
        let raw_after = last_raw.is_some_and(|r| r > c.stmt_idx);
        let base_written_after =
            last_write[watch_writes[c.base.as_str()]].is_some_and(|w| w > c.stmt_idx);
        let m_written_after =
            last_write[watch_writes[c.buf_lhs.as_str()]].is_some_and(|w| w > c.stmt_idx);
        if !raw_after && !base_written_after && !m_written_after {
            out.approved_guarded_bufs
                .push((c.stmt_idx, c.buf_lhs.clone(), c.base.clone()));
        }
    }
    out
}

fn walk_slot_fuse_blocks_mut(
    stmts: &mut Vec<Stmt>,
    ctx: &mut SlotFuseCtx<'_>,
    frames: &[ExitFrame<'_>],
    self_loop: Option<SelfLoopInfo<'_>>,
) -> bool {
    let mut changed = fuse_local_slot_offset_derefs_in_block(stmts, ctx, frames, self_loop);
    let mut added_local_aliases: Vec<(String, Option<(String, &'static str)>)> = Vec::new();
    let mut added_non_null_bases: Vec<String> = Vec::new();
    let mut added_guarded_buf_proofs: Vec<(String, Option<String>)> = Vec::new();
    let in_loop = self_loop.is_some()
        || frames
            .iter()
            .any(|f| matches!(f, ExitFrame::Loop { .. } | ExitFrame::Unknown));
    let block_facts = precompute_block_slot_facts(stmts, ctx, in_loop);
    let mut nn_cursor = 0usize;
    let mut alias_cursor = 0usize;
    let mut guarded_cursor = 0usize;
    let len = stmts.len();
    for i in 0..len {
        while nn_cursor < block_facts.approved_non_null.len()
            && block_facts.approved_non_null[nn_cursor].0 == i
        {
            let base = &block_facts.approved_non_null[nn_cursor].1;
            nn_cursor += 1;
            if ctx.proven_non_null_bases.insert(base.clone()) {
                added_non_null_bases.push(base.clone());
            }
        }
        while alias_cursor < block_facts.approved_aliases.len()
            && block_facts.approved_aliases[alias_cursor].0 == i
        {
            let (_, lhs, base, tag) = &block_facts.approved_aliases[alias_cursor];
            alias_cursor += 1;
            if !ctx.hoisted_aliases.contains_key(lhs.as_str()) {
                let prev = ctx
                    .hoisted_aliases
                    .insert(lhs.clone(), (base.clone(), *tag));
                added_local_aliases.push((lhs.clone(), prev));
            }
        }
        while guarded_cursor < block_facts.approved_guarded_bufs.len()
            && block_facts.approved_guarded_bufs[guarded_cursor].0 == i
        {
            let (_, m, base) = &block_facts.approved_guarded_bufs[guarded_cursor];
            guarded_cursor += 1;
            let prev = ctx
                .guarded_buf_proves_base_non_null
                .insert(m.clone(), base.clone());
            added_guarded_buf_proofs.push((m.clone(), prev));
        }
        let (before_and_cur, tail) = stmts.split_at_mut(i + 1);
        let (before, cur_slice) = before_and_cur.split_at_mut(i);
        let cur = &mut cur_slice[0];
        let mut child_frames: Vec<ExitFrame<'_>> = Vec::with_capacity(frames.len() + 2);
        child_frames.extend_from_slice(frames);
        if let Some(lp) = self_loop {
            child_frames.push(ExitFrame::Loop {
                label: lp.label,
                header_prefix: before,
                while_cond: lp.while_cond,
            });
        }
        if !tail.is_empty() {
            child_frames.push(ExitFrame::Seq { tail });
        }
        match cur {
            Stmt::FunctionDecl { .. } => {}
            Stmt::Block(inner) => {
                changed |= walk_slot_fuse_blocks_mut(inner, ctx, &child_frames, None);
            }
            Stmt::LoopForever(inner) => {
                changed |= walk_slot_fuse_blocks_mut(
                    inner,
                    ctx,
                    &child_frames,
                    Some(SelfLoopInfo {
                        label: None,
                        while_cond: None,
                    }),
                );
            }
            Stmt::While(cond, inner) => {
                changed |= walk_slot_fuse_blocks_mut(
                    inner,
                    ctx,
                    &child_frames,
                    Some(SelfLoopInfo {
                        label: None,
                        while_cond: Some(cond),
                    }),
                );
            }
            Stmt::If(_, then_b, else_b) => {
                changed |= walk_slot_fuse_blocks_mut(then_b, ctx, &child_frames, None);
                if let Some(eb) = else_b {
                    changed |= walk_slot_fuse_blocks_mut(eb, ctx, &child_frames, None);
                }
            }
            Stmt::Labeled(lbl, inner) => match inner.as_mut() {
                Stmt::LoopForever(body) => {
                    changed |= walk_slot_fuse_blocks_mut(
                        body,
                        ctx,
                        &child_frames,
                        Some(SelfLoopInfo {
                            label: Some(lbl.as_str()),
                            while_cond: None,
                        }),
                    );
                }
                Stmt::While(cond, body) => {
                    changed |= walk_slot_fuse_blocks_mut(
                        body,
                        ctx,
                        &child_frames,
                        Some(SelfLoopInfo {
                            label: Some(lbl.as_str()),
                            while_cond: Some(cond),
                        }),
                    );
                }
                Stmt::Block(body) => {
                    child_frames.push(ExitFrame::LabeledBlock {
                        label: lbl.as_str(),
                    });
                    changed |= walk_slot_fuse_blocks_mut(body, ctx, &child_frames, None);
                }
                _ => {
                    child_frames.push(ExitFrame::Unknown);
                    let mut tmp = vec![std::mem::replace(inner.as_mut(), Stmt::Block(Vec::new()))];
                    changed |= walk_slot_fuse_blocks_mut(&mut tmp, ctx, &child_frames, None);
                    **inner = tmp.pop().unwrap_or_else(|| Stmt::Block(Vec::new()));
                }
            },
            Stmt::Switch(_, cases) => {
                child_frames.push(ExitFrame::Unknown);
                for c in cases {
                    changed |= walk_slot_fuse_blocks_mut(c.body_mut(), ctx, &child_frames, None);
                }
            }
            Stmt::TryCatch { body, handler, .. } => {
                child_frames.push(ExitFrame::Unknown);
                changed |= walk_slot_fuse_blocks_mut(body, ctx, &child_frames, None);
                changed |= walk_slot_fuse_blocks_mut(handler, ctx, &child_frames, None);
            }
            _ => {}
        }
    }
    for (k, prev) in added_guarded_buf_proofs.into_iter().rev() {
        match prev {
            Some(old) => {
                ctx.guarded_buf_proves_base_non_null.insert(k, old);
            }
            None => {
                ctx.guarded_buf_proves_base_non_null.remove(&k);
            }
        }
    }
    for b in added_non_null_bases.into_iter().rev() {
        ctx.proven_non_null_bases.remove(&b);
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
    let mut used_names = collect_all_idents_stmts(body, local_names);
    let mut extra_decls: Vec<(String, Option<Expr>)> = Vec::new();
    // Fixed-point loop (bounded to 3 passes) so eliminating an inner slot offset can expose
    // dead outer slots or adjacent offsets cleanly.
    for _ in 0..3 {
        let rw = scan_local_rw_usage(body, Some(local_names));
        if rw.has_raw {
            break;
        }
        let has_try = body_has_try_catch(body);
        let uninit_locals = collect_uninit_declared_locals(body, local_names, &rw);
        let string_off_locals = collect_string_off_slot_locals(body);
        let hoisted_aliases =
            collect_immutable_hoisted_slot_aliases(body, local_names, &rw, immutable_slices);
        let (immutable_slot_bases, zero_off_bases) =
            collect_immutable_slot_bases(body, local_names, &rw);
        let proven_num_locals =
            collect_proven_number_locals(body, local_names, &rw, immutable_slices);
        let mut ctx = SlotFuseCtx {
            local_names,
            immutable_slices,
            rw,
            uninit_locals,
            has_try,
            string_off_locals,
            hoisted_aliases,
            proven_non_null_bases: HashSet::new(),
            guarded_buf_proves_base_non_null: HashMap::new(),
            immutable_slot_bases,
            zero_off_bases,
            proven_num_locals,
            used_names: std::mem::take(&mut used_names),
            extra_decls: std::mem::take(&mut extra_decls),
        };

        let pass_changed = walk_slot_fuse_blocks_mut(body, &mut ctx, &[], None);
        used_names = ctx.used_names;
        extra_decls = ctx.extra_decls;

        if !pass_changed {
            break;
        }
        any_changed = true;
    }

    // Function-wide scalar replacement for any remaining non-escaping `{ $b, $o }` locals
    // (such as conditional `if (...) { e = { $b: q, $o: r + p }; } else { e = void 0; }` slots
    // or loop-IV `p = { $b: p.$b, $o: p.$o + 1 }` iterators).
    if scalar_replace_non_escaping_slot_locals(
        body,
        local_names,
        immutable_slices,
        &mut used_names,
        &mut extra_decls,
    ) {
        any_changed = true;
    }

    prepend_slot_decls(body, extra_decls);
    any_changed
}

#[expect(
    clippy::too_many_lines,
    reason = "local slot-offset fusion loop handling live-range scan, continuation liveness, readonly CSE, inline delta rewrite, and 2-register scalar replacement fallback"
)]
fn fuse_local_slot_offset_derefs_in_block(
    block: &mut Vec<Stmt>,
    ctx: &mut SlotFuseCtx<'_>,
    frames: &[ExitFrame<'_>],
    self_loop: Option<SelfLoopInfo<'_>>,
) -> bool {
    let mut pass_changed = false;
    // Eliminate dead ephemeral nullable `{ $b, $o }` slot allocations that only wrap an already-
    // loaded element `t = buf[idx]` before an immediate `if (h !== null) { ... h.$b[h.$o] ... }`.
    if elide_dead_nullable_elem_slot_in_block(block, ctx, frames, self_loop) {
        return true;
    }
    // First, fuse single-def slot offsets defined inside a `for (;;)` loop whose remaining
    // derefs occur inside the loop and immediately after the loop exits via `break`.
    if !ctx.has_try && fuse_post_loop_slot_offset_derefs_in_block(block, ctx) {
        pass_changed = true;
    }

    let local_names = ctx.local_names;
    let rw = &ctx.rw;
    let has_try = ctx.has_try;
    let string_off_locals = &ctx.string_off_locals;
    let hoisted_aliases = &ctx.hoisted_aliases;
    let immutable_slot_bases = &ctx.immutable_slot_bases;
    let zero_off_bases = &ctx.zero_off_bases;
    let proven_num_locals = &ctx.proven_num_locals;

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
        let mut first_use_idx: Option<usize> = None;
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
                        if last_use_idx.is_none() {
                            first_use_idx = Some(j);
                            if !seen_control_before_use && expr_unconditionally_derefs(rhs, &v) {
                                first_use_unconditional = true;
                            }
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
                if last_use_idx.is_none() {
                    first_use_idx = Some(j);
                    if !seen_control_before_use && stmt_unconditionally_derefs(stmt, &v) {
                        first_use_unconditional = true;
                    }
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
        } else if !has_try {
            let mut cur_frames: Vec<ExitFrame<'_>> = Vec::with_capacity(frames.len() + 1);
            cur_frames.extend_from_slice(frames);
            if let Some(lp) = self_loop {
                cur_frames.push(ExitFrame::Loop {
                    label: lp.label,
                    header_prefix: &block[..idx],
                    while_cond: lp.while_cond,
                });
            }
            exits_inside_range_kill_var(&block[idx + 1..=last_use], &v, &cur_frames, 0)
                && is_var_dead_after_stmts(&block[last_use + 1..], &v, &cur_frames)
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

        let mid = &block[idx + 1..last_use];
        let last_stmt = &block[last_use];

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

        let deps_written = stmts_write_any(mid, &deps)
            || stmt_writes_deps_before_deref(last_stmt, &v, &deps, killed_at == Some(last_use));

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
        let heap_blocked = reads_mut_heap
            && range_has_heap_effect_before_deref(mid, last_stmt, &v, killed_at == Some(last_use));

        // CSE fast path: when `v` has >= 2 read-only `v.$b[v.$o]` derefs, the first deref runs
        // unconditionally before any side effect or throw (and is NOT already a bare `x = v.$b[v.$o]`
        // copy, e.g. `h = b.$b[b.$o].id.s; if (i.has(h)) g = b.$b[b.$o]`), and no heap write or
        // non-probe call precedes any deref in `block[idx + 1 ..= last_use]`, replace `block[idx]`
        // directly with `v = buf[total_off]` and rewrite every `v.$b[v.$o]` to `v`.
        let first_use_is_bare_copy = first_use_idx.is_some_and(|fu| {
            matches!(
                &block[fu],
                Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(_), rhs))
                    if matches!(rhs.as_ref(), Expr::Index(obj, ix) if is_slot_deref_parts(obj, ix, &v))
            )
        });
        let can_cse_readonly_load = !deps_written
            && total_scan.deref_writes == 0
            && total_scan.deref_reads >= 2
            && first_use_unconditional
            && !first_use_is_bare_copy
            && first_use_idx.is_some_and(|fu| {
                let pre = &block[idx + 1..fu];
                !stmts_have_early_exit(pre)
                    && !stmts_have_heap_write_or_call(pre)
                    && pre.iter().all(|s| match s {
                        Stmt::ExprStmt(e) => !expr_has_side_effect(e) && !expr_reads_heap(e),
                        Stmt::Loc(_) | Stmt::Comment(_) => true,
                        _ => false,
                    })
                    && stmt_unconditionally_derefs_before_effect(&block[fu], &v)
            })
            && !range_has_heap_effect_before_deref(mid, last_stmt, &v, killed_at == Some(last_use));

        if can_cse_readonly_load {
            let inline_cse_delta = if let Some((ref u, ref init)) = matched.delta_bind {
                let u_only_in_def = rw
                    .usage
                    .get(u)
                    .is_some_and(|uu| uu.writes == 1 && uu.reads == 2);
                (u_only_in_def && !expr_has_side_effect(init)).then(|| init.clone())
            } else {
                None
            };
            let total_off = matched.total_off(inline_cse_delta.as_ref(), proven_num_locals);
            let load_expr = jsast::index(matched.buf.clone(), total_off);
            let new_rhs = if inline_cse_delta.is_none() {
                if let Some((u, init)) = matched.delta_bind {
                    Expr::Seq(vec![jsast::assign(AssignTarget::ident(u), init), load_expr])
                } else {
                    load_expr
                }
            } else {
                load_expr
            };
            let mut rewrote_count = 0usize;
            for stmt in &mut block[idx + 1..last_use] {
                rewrote_count += rewrite_slot_derefs_to_ident_stmt(stmt, &v);
            }
            if killed_at == Some(last_use) {
                if let Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(_), rhs)) =
                    &mut block[last_use]
                {
                    rewrote_count += rewrite_slot_derefs_to_ident_expr(rhs, &v);
                }
            } else {
                rewrote_count += rewrite_slot_derefs_to_ident_stmt(&mut block[last_use], &v);
            }
            debug_assert_eq!(rewrote_count, total_scan.total_derefs());
            block[idx] = Stmt::ExprStmt(jsast::assign(AssignTarget::ident(v), new_rhs));
            idx += 1;
            pass_changed = true;
            continue;
        }

        let buf_allocates_fresh =
            expr_allocates_fresh(&matched.buf) || expr_allocates_fresh(&matched.base_off);
        let can_fold_single_const_array_read = total_scan.deref_writes == 0
            && total_scan.deref_reads == 1
            && matched.delta.is_none()
            && !stmts_contain_loop(&block[idx + 1..=last_use])
            && matches!(
                (&matched.buf, &matched.base_off),
                (Expr::Array(items), Expr::Num(n))
                    if *n == 0.0
                        && items.len() == 1
                        && items[0]
                            .as_value()
                            .is_some_and(|sole| !expr_allocates_fresh(sole))
            );

        if deps_written
            || heap_blocked
            || (buf_allocates_fresh && !can_fold_single_const_array_read)
        {
            // Scalar-replacement fallback: snapshot `(buf, total_off)` into local registers
            // `($sb, $so)` right at `block[idx]` and rewrite every `v.$b[v.$o]` in
            // `block[idx + 1 ..= last_use]` to `$sb[$so]`. Sound across arbitrary intervening
            // calls, heap stores, and mutations to `deps` because `$sb` and `$so` capture the
            // exact references `{ $b: buf, $o: total_off }` would have stored — with zero heap
            // allocation. Fail closed on direct `.$b`/`.$o` writes for zero-guarded slots (where
            // `delta === 0` aliases the base object in arbitrary JS) or when lifting `buf`/`off`
            // from `first_use_idx` could cross a side effect.
            let zero_guard_safe = if matched.delta.is_some() {
                let last_writes_prop = if killed_at == Some(last_use) {
                    matches!(
                        last_stmt,
                        Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(_), rhs))
                            if expr_writes_slot_prop(rhs)
                    )
                } else {
                    stmts_write_slot_prop(std::slice::from_ref(last_stmt))
                };
                let pre_pure = !needs_uncond
                    || first_use_idx.is_some_and(|fu| {
                        block[idx + 1..fu].iter().all(|s| match s {
                            Stmt::Loc(_) | Stmt::Comment(_) => true,
                            Stmt::ExprStmt(e) => !expr_has_side_effect(e),
                            _ => false,
                        })
                    });
                !stmts_write_slot_prop(mid) && !last_writes_prop && pre_pure
            } else {
                true
            };
            if !zero_guard_safe {
                idx += 1;
                continue;
            }

            let inline_scalar_delta = if let Some((ref u, ref init)) = matched.delta_bind {
                let u_only_in_def = rw
                    .usage
                    .get(u)
                    .is_some_and(|uu| uu.writes == 1 && uu.reads == 2);
                (u_only_in_def && !expr_has_side_effect(init)).then(|| init.clone())
            } else {
                None
            };
            let total_off = matched.total_off(inline_scalar_delta.as_ref(), proven_num_locals);

            // Reuse `matched.buf` directly when it is already an unmodified local ident; otherwise
            // snapshot it into a fresh `$sb_N` register.
            let reuse_buf_ident = match &matched.buf {
                Expr::Ident(id) if local_names.contains(id) && id != &v => {
                    let mut single = HashSet::new();
                    single.insert(id.clone());
                    let written = stmts_write_any(mid, &single)
                        || stmt_writes_deps_before_deref(
                            last_stmt,
                            &v,
                            &single,
                            killed_at == Some(last_use),
                        );
                    (!written).then(|| id.clone())
                }
                _ => None,
            };
            let (sb_expr, sb_assign) = if let Some(existing_buf) = reuse_buf_ident {
                (Expr::Ident(existing_buf), None)
            } else {
                let sb = alloc_fresh_slot_local(&mut ctx.used_names, &mut ctx.extra_decls, "$sb_");
                let assign = Stmt::ExprStmt(jsast::assign(
                    AssignTarget::ident(sb.clone()),
                    matched.buf.clone(),
                ));
                (Expr::Ident(sb), Some(assign))
            };
            let so = alloc_fresh_slot_local(&mut ctx.used_names, &mut ctx.extra_decls, "$so_");
            let so_expr = Expr::Ident(so.clone());

            let mut rewrote_count = 0usize;
            for stmt in &mut block[idx + 1..last_use] {
                rewrote_count += rewrite_slot_derefs_stmt(stmt, &v, &sb_expr, &so_expr);
            }
            if killed_at == Some(last_use) {
                if let Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(_), rhs)) =
                    &mut block[last_use]
                {
                    rewrote_count += rewrite_slot_derefs_expr(rhs, &v, &sb_expr, &so_expr);
                }
            } else {
                rewrote_count +=
                    rewrite_slot_derefs_stmt(&mut block[last_use], &v, &sb_expr, &so_expr);
            }
            debug_assert_eq!(rewrote_count, total_scan.total_derefs());

            let mut replacement_stmts = Vec::with_capacity(3);
            if inline_scalar_delta.is_none() {
                if let Some((u, init)) = matched.delta_bind {
                    replacement_stmts
                        .push(Stmt::ExprStmt(jsast::assign(AssignTarget::ident(u), init)));
                }
            }
            if let Some(sb_stmt) = sb_assign {
                replacement_stmts.push(sb_stmt);
            }
            replacement_stmts.push(Stmt::ExprStmt(jsast::assign(
                AssignTarget::ident(so),
                total_off,
            )));
            let step = replacement_stmts.len();
            block.splice(idx..=idx, replacement_stmts);
            idx += step;
            pass_changed = true;
            continue;
        }

        // If `v` is killed at `last_use` (`v = ... v.$b[v.$o] ...`), rewrite only the RHS
        // of `block[last_use]`; otherwise rewrite `block[idx + 1 ..= last_use]`.
        let total_off = matched.total_off(inline_delta_init.as_ref(), proven_num_locals);
        let mut rewrote_count = 0usize;
        for stmt in &mut block[idx + 1..last_use] {
            rewrote_count += rewrite_slot_derefs_stmt_with(
                stmt,
                &v,
                &matched.buf,
                &total_off,
                can_fold_single_const_array_read,
            );
        }
        if killed_at == Some(last_use) {
            if let Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(_), rhs)) = &mut block[last_use]
            {
                rewrote_count += rewrite_slot_derefs_expr_with(
                    rhs,
                    &v,
                    &matched.buf,
                    &total_off,
                    can_fold_single_const_array_read,
                );
            }
        } else {
            rewrote_count += rewrite_slot_derefs_stmt_with(
                &mut block[last_use],
                &v,
                &matched.buf,
                &total_off,
                can_fold_single_const_array_read,
            );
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

/// Matches a self-zero-guarded slot offset `u === 0 ? v : { $b: v.$b, $o: v.$o + u }` (optionally
/// wrapped in `(u = init, ...)`), returning `(delta_bind, delta_expr)`.
fn match_self_zero_guard_slot_rhs(
    rhs: &Expr,
    v: &str,
    local_names: &HashSet<String>,
    rw: &LocalRwSummary,
) -> Option<(Option<(String, Expr)>, Expr)> {
    let (delta_bind, core) = match rhs {
        Expr::Seq(items) if items.len() == 2 => {
            let Expr::Assign(AssignTarget::Ident(u), init) = &items[0] else {
                return None;
            };
            if u == v
                || !local_names.contains(u)
                || expr_has_side_effect(init)
                || rw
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
    let Expr::Cond(cond, then_e, else_e) = core else {
        return None;
    };
    if !matches!(then_e.as_ref(), Expr::Ident(id) if id == v) {
        return None;
    }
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
    if !matches!(buf, Expr::Member(o, p) if p == ptr::BUF && matches!(o.as_ref(), Expr::Ident(id) if id == v))
    {
        return None;
    }
    let Expr::Binary(BinOp::Add, add_l, add_r) = off_sum else {
        return None;
    };
    let is_v_off = |e: &Expr| matches!(e, Expr::Member(o, p) if p == ptr::OFF && matches!(o.as_ref(), Expr::Ident(id) if id == v));
    let ok = (is_v_off(add_l) && add_r.as_ref() == delta)
        || (is_v_off(add_r) && add_l.as_ref() == delta);
    if !ok {
        return None;
    }
    Some((delta_bind, delta.clone()))
}

/// True iff `expr` contains `Expr::Member(Ident(var), prop)` (skipping closures).
fn expr_reads_ident_member(expr: &Expr, var: &str, prop: &str) -> bool {
    struct Finder<'a> {
        var: &'a str,
        prop: &'a str,
    }
    impl TryVisit for Finder<'_> {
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
                Expr::Member(obj, p)
                    if p == self.prop
                        && matches!(obj.as_ref(), Expr::Ident(id) if id == self.var) =>
                {
                    std::ops::ControlFlow::Break(())
                }
                _ => jsast::try_walk_expr(self, expr),
            }
        }
    }
    Finder { var, prop }.visit_expr(expr).is_break()
}

/// Extracts the `then` branch identifier `B` from a zero-guarded offset `(u = ...,)? u === 0 ? B : { ... }`.
fn zero_guard_base_ident(rhs: &Expr) -> Option<&str> {
    let core = match rhs {
        Expr::Seq(items) if items.len() == 2 => &items[1],
        other => other,
    };
    let Expr::Cond(_, then_e, _) = core else {
        return None;
    };
    match then_e.as_ref() {
        Expr::Ident(id) => Some(id.as_str()),
        _ => None,
    }
}

#[derive(Default)]
struct ScalarSlotInfo {
    seen_stmt_writes: usize,
    flags: u8,
}

impl ScalarSlotInfo {
    const HAS_SLOT_LITERAL: u8 = 1 << 0;
    const HAS_NULLISH_WRITE: u8 = 1 << 1;
    const HAS_STR_OFF: u8 = 1 << 2;
    const HAS_SELF_ZERO_GUARD: u8 = 1 << 3;

    #[inline]
    fn set(&mut self, bit: u8) {
        self.flags |= bit;
    }

    #[inline]
    const fn has(&self, bit: u8) -> bool {
        (self.flags & bit) != 0
    }
}

/// Function-wide scalar replacement for non-escaping local `{ $b, $o }` slots (e.g. conditional
/// `if (...) { e = { $b: q, $o: r + p }; } else { e = void 0; } ... e.$b[e.$o]` or loop-IV
/// `p = { $b: p.$b, $o: p.$o + 1 }`). Reuses `v` for `$b` and introduces one fresh `$so_N` local
/// for `$o`, eliminating every `{ $b, $o }` object allocation with zero aliasing assumptions.
#[expect(
    clippy::too_many_lines,
    reason = "audits whole-function write shapes, non-escaping $b/$o reads, and splices rewritten assignments"
)]
fn scalar_replace_non_escaping_slot_locals(
    body: &mut Vec<Stmt>,
    local_names: &HashSet<String>,
    immutable_slices: &HashSet<String>,
    used_names: &mut HashSet<String>,
    extra_decls: &mut Vec<(String, Option<Expr>)>,
) -> bool {
    let has_slot_obj = any_local_expr_in_stmts(body, |e| match_plain_2field_slot(e).is_some());
    if !has_slot_obj {
        return false;
    }
    let rw = scan_local_rw_usage(body, Some(local_names));
    if rw.has_raw {
        return false;
    }

    let mut total_decls: HashMap<String, usize> = HashMap::new();
    let mut disqualified: HashSet<String> = HashSet::new();
    visit_local_writes_stmts(body, |name, kind, ctx| {
        if !ctx.scope.is_direct() {
            return;
        }
        match kind {
            LocalWrite::LetUninit | LocalWrite::LetInit(_) => {
                *total_decls.entry(name.to_owned()).or_default() += 1;
            }
            LocalWrite::ConstInit(_)
            | LocalWrite::CompoundAssign
            | LocalWrite::CatchBinding
            | LocalWrite::FunctionDecl => {
                disqualified.insert(name.to_owned());
            }
            LocalWrite::Assign(_) => {}
        }
    });
    for (name, count) in &total_decls {
        if *count > 1 {
            disqualified.insert(name.clone());
        }
    }

    let string_off_locals = collect_string_off_slot_locals(body);
    let hoisted_aliases =
        collect_immutable_hoisted_slot_aliases(body, local_names, &rw, immutable_slices);
    let (immutable_slot_bases, zero_off_bases) =
        collect_immutable_slot_bases(body, local_names, &rw);
    let proven_num_locals = collect_proven_number_locals(body, local_names, &rw, immutable_slices);
    let body_writes_slot_prop = stmts_write_slot_prop(body);

    let mut infos: BTreeMap<String, ScalarSlotInfo> = BTreeMap::new();
    for name in local_names {
        if disqualified.contains(name) {
            continue;
        }
        if rw
            .usage
            .get(name)
            .is_some_and(|u| u.writes >= 1 && u.reads >= 1 && !u.in_closure && !u.shadowed)
        {
            infos.insert(name.clone(), ScalarSlotInfo::default());
        }
    }
    if infos.is_empty() {
        return false;
    }

    // 1. Audit statement-level writes to candidate locals.
    struct WriteAudit<'a> {
        local_names: &'a HashSet<String>,
        rw: &'a LocalRwSummary,
        string_off_locals: &'a HashSet<String>,
        hoisted_aliases: &'a HashMap<String, (String, &'static str)>,
        immutable_slot_bases: &'a HashSet<String>,
        immutable_slices: &'a HashSet<String>,
        body_writes_slot_prop: bool,
        infos: BTreeMap<String, ScalarSlotInfo>,
        disqualified: HashSet<String>,
    }

    impl WriteAudit<'_> {
        fn check_write(&mut self, lhs: &str, rhs: &Expr) {
            let Some(info) = self.infos.get_mut(lhs) else {
                return;
            };
            if self.disqualified.contains(lhs) {
                return;
            }
            info.seen_stmt_writes += 1;
            if matches!(rhs, Expr::Undefined | Expr::Null) {
                info.set(ScalarSlotInfo::HAS_NULLISH_WRITE);
                return;
            }
            if let Some((buf, off)) = match_plain_2field_slot(rhs) {
                if expr_has_side_effect(buf) || expr_has_side_effect(off) {
                    self.disqualified.insert(lhs.to_owned());
                    return;
                }
                let buf_is_self_b = matches!(
                    buf,
                    Expr::Member(o, p)
                        if p == ptr::BUF && matches!(o.as_ref(), Expr::Ident(id) if id == lhs)
                );
                if !buf_is_self_b && expr_reads_ident_member(off, lhs, ptr::BUF) {
                    self.disqualified.insert(lhs.to_owned());
                    return;
                }
                info.set(ScalarSlotInfo::HAS_SLOT_LITERAL);
                if matches!(off, Expr::Str(_)) {
                    info.set(ScalarSlotInfo::HAS_STR_OFF);
                }
                return;
            }
            if match_self_zero_guard_slot_rhs(rhs, lhs, self.local_names, self.rw).is_some() {
                info.set(ScalarSlotInfo::HAS_SELF_ZERO_GUARD | ScalarSlotInfo::HAS_SLOT_LITERAL);
                return;
            }
            if !self.body_writes_slot_prop {
                if let Some(matched) = match_slot_def_rhs(
                    rhs,
                    lhs,
                    self.local_names,
                    self.rw,
                    self.string_off_locals,
                    self.hoisted_aliases,
                ) {
                    if matched.delta.is_some() {
                        let base_non_null = (!expr_reads_heap(&matched.buf)
                            && !expr_reads_heap(&matched.base_off))
                            || zero_guard_base_ident(rhs).is_some_and(|b| {
                                self.immutable_slot_bases.contains(b)
                                    || self.immutable_slices.contains(b)
                            });
                        let mut rhs_reads = HashSet::new();
                        collect_read_idents_expr(&matched.buf, &mut rhs_reads);
                        collect_read_idents_expr(&matched.base_off, &mut rhs_reads);
                        if let Some(ref d) = matched.delta {
                            collect_read_idents_expr(d, &mut rhs_reads);
                        }
                        if let Some((_, ref init)) = matched.delta_bind {
                            collect_read_idents_expr(init, &mut rhs_reads);
                        }
                        if base_non_null && !rhs_reads.contains(lhs) {
                            info.set(ScalarSlotInfo::HAS_SLOT_LITERAL);
                            return;
                        }
                    }
                }
            }
            self.disqualified.insert(lhs.to_owned());
        }

        fn audit_stmts(&mut self, stmts: &[Stmt]) {
            for stmt in stmts {
                match stmt {
                    Stmt::FunctionDecl { .. } => {}
                    Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(lhs), rhs)) => {
                        self.check_write(lhs, rhs);
                    }
                    Stmt::Let(lhs, Some(rhs)) => {
                        self.check_write(lhs, rhs);
                    }
                    Stmt::Block(inner) | Stmt::LoopForever(inner) | Stmt::While(_, inner) => {
                        self.audit_stmts(inner);
                    }
                    Stmt::If(_, then_b, else_b) => {
                        self.audit_stmts(then_b);
                        if let Some(eb) = else_b {
                            self.audit_stmts(eb);
                        }
                    }
                    Stmt::Labeled(_, inner) => match inner.as_ref() {
                        Stmt::Block(b) | Stmt::LoopForever(b) | Stmt::While(_, b) => {
                            self.audit_stmts(b);
                        }
                        _ => {}
                    },
                    Stmt::Switch(_, cases) => {
                        for c in cases {
                            self.audit_stmts(c.body());
                        }
                    }
                    Stmt::TryCatch {
                        body: tb, handler, ..
                    } => {
                        self.audit_stmts(tb);
                        self.audit_stmts(handler);
                    }
                    _ => {}
                }
            }
        }
    }

    let mut write_audit = WriteAudit {
        local_names,
        rw: &rw,
        string_off_locals: &string_off_locals,
        hoisted_aliases: &hoisted_aliases,
        immutable_slot_bases: &immutable_slot_bases,
        immutable_slices,
        body_writes_slot_prop,
        infos,
        disqualified,
    };
    write_audit.audit_stmts(body);
    let mut infos = write_audit.infos;
    let disqualified = write_audit.disqualified;

    infos.retain(|name, info| {
        !disqualified.contains(name)
            && info.has(ScalarSlotInfo::HAS_SLOT_LITERAL)
            && rw
                .usage
                .get(name)
                .is_some_and(|u| info.seen_stmt_writes == u.writes)
            && (!info.has(ScalarSlotInfo::HAS_SELF_ZERO_GUARD)
                || (!info.has(ScalarSlotInfo::HAS_NULLISH_WRITE)
                    && !info.has(ScalarSlotInfo::HAS_STR_OFF)
                    && !string_off_locals.contains(name)))
    });
    if infos.is_empty() {
        return false;
    }

    // 2. Audit every read and property-write of candidate locals across the entire body.
    struct ReadAudit<'a> {
        local_names: &'a HashSet<String>,
        rw: &'a LocalRwSummary,
        infos: &'a BTreeMap<String, ScalarSlotInfo>,
        disqualified: HashSet<String>,
        member_reads: HashMap<String, usize>,
    }
    impl Visit for ReadAudit<'_> {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            match stmt {
                Stmt::FunctionDecl { .. } => {}
                Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(lhs), rhs))
                    if self.infos.contains_key(lhs) =>
                {
                    if let Some((delta_bind, _)) =
                        match_self_zero_guard_slot_rhs(rhs, lhs, self.local_names, self.rw)
                    {
                        let core = match rhs.as_ref() {
                            Expr::Seq(items) => &items[1],
                            other => other,
                        };
                        if let Some((_, ref init)) = delta_bind {
                            self.visit_expr(init);
                        }
                        if let Expr::Cond(cond, _, else_e) = core {
                            self.visit_expr(cond);
                            self.visit_expr(else_e);
                        }
                        return;
                    }
                    self.visit_expr(rhs);
                }
                Stmt::Let(lhs, Some(rhs)) if self.infos.contains_key(lhs) => {
                    self.visit_expr(rhs);
                }
                _ => jsast::walk_stmt(self, stmt),
            }
        }
        fn visit_expr(&mut self, expr: &Expr) {
            match expr {
                Expr::Arrow(..) => {}
                Expr::Assign(AssignTarget::Member { object, .. }, rhs)
                | Expr::CompoundAssign(_, AssignTarget::Member { object, .. }, rhs) => {
                    if let Expr::Ident(id) = object.as_ref() {
                        if self.infos.contains_key(id) {
                            self.disqualified.insert(id.clone());
                        }
                    } else {
                        self.visit_expr(object);
                    }
                    self.visit_expr(rhs);
                }
                Expr::Member(obj, prop)
                    if (prop == ptr::BUF || prop == ptr::OFF)
                        && matches!(obj.as_ref(), Expr::Ident(id) if self.infos.contains_key(id)) =>
                {
                    if let Expr::Ident(id) = obj.as_ref() {
                        *self.member_reads.entry(id.clone()).or_default() += 1;
                    }
                }
                Expr::Assign(AssignTarget::Ident(lhs), rhs) => {
                    if self.infos.contains_key(lhs) {
                        // Non-statement-level assignment to candidate: disqualify.
                        self.disqualified.insert(lhs.clone());
                    }
                    self.visit_expr(rhs);
                }
                Expr::Ident(id) if self.infos.contains_key(id) => {
                    self.disqualified.insert(id.clone());
                }
                _ => jsast::walk_expr(self, expr),
            }
        }
    }

    let mut read_audit = ReadAudit {
        local_names,
        rw: &rw,
        infos: &infos,
        disqualified: HashSet::new(),
        member_reads: HashMap::new(),
    };
    read_audit.visit_stmts(body);

    let mut so_map: BTreeMap<String, String> = BTreeMap::new();
    for name in infos.keys() {
        if !read_audit.disqualified.contains(name)
            && read_audit.member_reads.get(name).copied().unwrap_or(0) > 0
        {
            let so = alloc_fresh_slot_local(used_names, extra_decls, "$so_");
            so_map.insert(name.clone(), so);
        }
    }
    if so_map.is_empty() {
        return false;
    }

    // 3. Rewrite all `v.$b` -> `v`, `v.$o` -> `$so_N`, and statement-level slot assignments.
    struct MemberRewriter<'a> {
        so_map: &'a BTreeMap<String, String>,
    }
    impl VisitMut for MemberRewriter<'_> {
        fn visit_stmt_mut(&mut self, stmt: &mut Stmt) {
            if !matches!(stmt, Stmt::FunctionDecl { .. }) {
                jsast::walk_stmt_mut(self, stmt);
            }
        }
        fn visit_expr_mut(&mut self, expr: &mut Expr) {
            if matches!(expr, Expr::Arrow(..)) {
                return;
            }
            if let Expr::Member(obj, prop) = expr {
                if let Expr::Ident(id) = obj.as_ref() {
                    if let Some(so_name) = self.so_map.get(id) {
                        if prop == ptr::BUF {
                            *expr = Expr::Ident(id.clone());
                            return;
                        }
                        if prop == ptr::OFF {
                            *expr = Expr::Ident(so_name.clone());
                            return;
                        }
                    }
                }
            }
            jsast::walk_expr_mut(self, expr);
        }
    }

    struct ScalarRewriteCtx<'a> {
        local_names: &'a HashSet<String>,
        rw: &'a LocalRwSummary,
        string_off_locals: &'a HashSet<String>,
        hoisted_aliases: &'a HashMap<String, (String, &'static str)>,
        zero_off_bases: &'a HashSet<String>,
        proven_num_locals: &'a HashSet<String>,
        so_map: &'a BTreeMap<String, String>,
    }

    fn rewrite_stmts_vec(stmts: &mut Vec<Stmt>, rctx: &ScalarRewriteCtx<'_>) {
        let mut mr = MemberRewriter {
            so_map: rctx.so_map,
        };
        let mut i = 0usize;
        while i < stmts.len() {
            let assign_lhs = match &stmts[i] {
                Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(lhs), _))
                    if rctx.so_map.contains_key(lhs) =>
                {
                    Some((lhs.clone(), false))
                }
                Stmt::Let(lhs, Some(_)) if rctx.so_map.contains_key(lhs) => {
                    Some((lhs.clone(), true))
                }
                _ => None,
            };
            if let Some((lhs, is_let)) = assign_lhs {
                let so_name = rctx.so_map[&lhs].clone();
                let rhs = match &stmts[i] {
                    Stmt::ExprStmt(Expr::Assign(_, rhs)) => rhs.as_ref().clone(),
                    Stmt::Let(_, Some(rhs)) => rhs.clone(),
                    _ => unreachable!(),
                };
                if matches!(rhs, Expr::Undefined | Expr::Null) {
                    i += 1;
                    continue;
                }
                if let Some((buf, off)) = match_plain_2field_slot(&rhs) {
                    let mut new_buf = buf.clone();
                    let mut new_off = off.clone();
                    mr.visit_expr_mut(&mut new_buf);
                    mr.visit_expr_mut(&mut new_off);
                    let mut repl = Vec::with_capacity(2);
                    if is_let {
                        repl.push(Stmt::Let(lhs, Some(new_buf)));
                    } else if !matches!(&new_buf, Expr::Ident(id) if id == &lhs) {
                        repl.push(Stmt::ExprStmt(jsast::assign(
                            AssignTarget::ident(lhs),
                            new_buf,
                        )));
                    }
                    repl.push(Stmt::ExprStmt(jsast::assign(
                        AssignTarget::ident(so_name),
                        new_off,
                    )));
                    let step = repl.len();
                    stmts.splice(i..=i, repl);
                    i += step;
                    continue;
                }
                if let Some((delta_bind, mut delta)) =
                    match_self_zero_guard_slot_rhs(&rhs, &lhs, rctx.local_names, rctx.rw)
                {
                    mr.visit_expr_mut(&mut delta);
                    let mut repl = Vec::with_capacity(2);
                    if let Some((u, mut init)) = delta_bind {
                        mr.visit_expr_mut(&mut init);
                        repl.push(Stmt::ExprStmt(jsast::assign(AssignTarget::ident(u), init)));
                    }
                    let sum = jsast::binary(BinOp::Add, Expr::Ident(so_name.clone()), delta);
                    repl.push(Stmt::ExprStmt(jsast::assign(
                        AssignTarget::ident(so_name),
                        sum,
                    )));
                    let step = repl.len();
                    stmts.splice(i..=i, repl);
                    i += step;
                    continue;
                }
                if let Some(mut matched) = match_slot_def_rhs(
                    &rhs,
                    &lhs,
                    rctx.local_names,
                    rctx.rw,
                    rctx.string_off_locals,
                    rctx.hoisted_aliases,
                ) {
                    matched.simplify_zero_base_off(rctx.zero_off_bases, rctx.hoisted_aliases);
                    let mut new_buf = matched.buf.clone();
                    let mut new_off = matched.total_off(None, rctx.proven_num_locals);
                    mr.visit_expr_mut(&mut new_buf);
                    mr.visit_expr_mut(&mut new_off);
                    let mut repl = Vec::with_capacity(3);
                    if let Some((u, mut init)) = matched.delta_bind {
                        mr.visit_expr_mut(&mut init);
                        repl.push(Stmt::ExprStmt(jsast::assign(AssignTarget::ident(u), init)));
                    }
                    if is_let {
                        repl.push(Stmt::Let(lhs, Some(new_buf)));
                    } else {
                        repl.push(Stmt::ExprStmt(jsast::assign(
                            AssignTarget::ident(lhs),
                            new_buf,
                        )));
                    }
                    repl.push(Stmt::ExprStmt(jsast::assign(
                        AssignTarget::ident(so_name),
                        new_off,
                    )));
                    let step = repl.len();
                    stmts.splice(i..=i, repl);
                    i += step;
                    continue;
                }
            }

            match &mut stmts[i] {
                Stmt::FunctionDecl { .. } => {}
                Stmt::Block(inner) | Stmt::LoopForever(inner) => {
                    rewrite_stmts_vec(inner, rctx);
                }
                Stmt::While(cond, inner) => {
                    mr.visit_expr_mut(cond);
                    rewrite_stmts_vec(inner, rctx);
                }
                Stmt::If(cond, then_b, else_b) => {
                    mr.visit_expr_mut(cond);
                    rewrite_stmts_vec(then_b, rctx);
                    if let Some(eb) = else_b {
                        rewrite_stmts_vec(eb, rctx);
                    }
                }
                Stmt::Labeled(_, inner) => match inner.as_mut() {
                    Stmt::Block(b) | Stmt::LoopForever(b) => rewrite_stmts_vec(b, rctx),
                    Stmt::While(cond, b) => {
                        mr.visit_expr_mut(cond);
                        rewrite_stmts_vec(b, rctx);
                    }
                    other => mr.visit_stmt_mut(other),
                },
                Stmt::Switch(scrut, cases) => {
                    mr.visit_expr_mut(scrut);
                    for c in cases {
                        rewrite_stmts_vec(c.body_mut(), rctx);
                    }
                }
                Stmt::TryCatch {
                    body: tb, handler, ..
                } => {
                    rewrite_stmts_vec(tb, rctx);
                    rewrite_stmts_vec(handler, rctx);
                }
                other => mr.visit_stmt_mut(other),
            }
            i += 1;
        }
    }

    let rctx = ScalarRewriteCtx {
        local_names,
        rw: &rw,
        string_off_locals: &string_off_locals,
        hoisted_aliases: &hoisted_aliases,
        zero_off_bases: &zero_off_bases,
        proven_num_locals: &proven_num_locals,
        so_map: &so_map,
    };
    rewrite_stmts_vec(body, &rctx);
    true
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
            if expr_allocates_fresh(&matched.buf) || expr_allocates_fresh(&matched.base_off) {
                idx += 1;
                continue;
            }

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

#[derive(Clone, Copy, Eq, PartialEq)]
enum NullishSentinel {
    Null,
    Undefined,
}

impl NullishSentinel {
    fn matches_expr(self, expr: &Expr) -> bool {
        match self {
            Self::Null => matches!(expr, Expr::Null),
            Self::Undefined => matches!(expr, Expr::Undefined),
        }
    }

    fn to_expr(self) -> Expr {
        match self {
            Self::Null => Expr::Null,
            Self::Undefined => Expr::Undefined,
        }
    }
}

fn match_ident_nullish_cmp(expr: &Expr) -> Option<(&str, NullishSentinel, bool)> {
    let Expr::Binary(op @ (BinOp::StrictEq | BinOp::StrictNe), l, r) = expr else {
        return None;
    };
    let is_eq = *op == BinOp::StrictEq;
    match (l.as_ref(), r.as_ref()) {
        (Expr::Ident(id), Expr::Null) | (Expr::Null, Expr::Ident(id)) => {
            Some((id.as_str(), NullishSentinel::Null, is_eq))
        }
        (Expr::Ident(id), Expr::Undefined) | (Expr::Undefined, Expr::Ident(id)) => {
            Some((id.as_str(), NullishSentinel::Undefined, is_eq))
        }
        _ => None,
    }
}

fn stmts_mention_ident(stmts: &[Stmt], target: &str) -> bool {
    struct MentionScan<'a> {
        target: &'a str,
        hit: bool,
    }
    impl Visit for MentionScan<'_> {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            if self.hit {
                return;
            }
            match stmt {
                Stmt::Let(n, _) | Stmt::Const(n, _) if n == self.target => {
                    self.hit = true;
                    return;
                }
                Stmt::Lets(decls) if decls.iter().any(|(n, _)| n == self.target) => {
                    self.hit = true;
                    return;
                }
                Stmt::TryCatch { binding, .. } if binding == self.target => {
                    self.hit = true;
                    return;
                }
                Stmt::FunctionDecl { name, params, .. }
                    if name == self.target || params.iter().any(|p| p == self.target) =>
                {
                    self.hit = true;
                    return;
                }
                _ => {}
            }
            jsast::walk_stmt(self, stmt);
        }

        fn visit_assign_target(&mut self, target: &AssignTarget) {
            if self.hit {
                return;
            }
            if let AssignTarget::Ident(id) = target {
                if id == self.target {
                    self.hit = true;
                    return;
                }
            }
            jsast::walk_assign_target(self, target);
        }

        fn visit_expr(&mut self, expr: &Expr) {
            if self.hit {
                return;
            }
            if let Expr::Ident(id) = expr {
                if id == self.target {
                    self.hit = true;
                    return;
                }
            }
            jsast::walk_expr(self, expr);
        }
    }
    let mut scan = MentionScan { target, hit: false };
    scan.visit_stmts(stmts);
    scan.hit
}

fn rewrite_slot_derefs_to_ident_target_stmts(stmts: &mut [Stmt], var: &str, repl: &str) -> usize {
    struct Rewriter<'a> {
        var: &'a str,
        repl: &'a str,
        rewrote: usize,
    }
    impl VisitMut for Rewriter<'_> {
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
                if is_slot_deref_parts(obj, idx, self.var) {
                    *expr = Expr::Ident(self.repl.to_owned());
                    self.rewrote += 1;
                    return;
                }
            }
            jsast::walk_expr_mut(self, expr);
        }
    }
    let mut rw = Rewriter {
        var,
        repl,
        rewrote: 0,
    };
    for stmt in stmts {
        rw.visit_stmt_mut(stmt);
    }
    rw.rewrote
}

fn match_single_ident_assign(stmts: &[Stmt]) -> Option<(&str, &Expr)> {
    let mut found = None;
    for stmt in stmts {
        if matches!(stmt, Stmt::Loc(_) | Stmt::Comment(_)) {
            continue;
        }
        if found.is_some() {
            return None;
        }
        let Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(lhs), rhs)) = stmt else {
            return None;
        };
        found = Some((lhs.as_str(), rhs.as_ref()));
    }
    found
}

fn match_nullable_slot_assign<'a>(
    stmt: &'a Stmt,
    t: &str,
) -> Option<(&'a str, NullishSentinel, &'a Expr)> {
    match stmt {
        Stmt::If(cond, then_b, Some(else_b)) => {
            let (cmp_id, sentinel, is_eq) = match_ident_nullish_cmp(cond)?;
            if cmp_id != t {
                return None;
            }
            let (h1, r1) = match_single_ident_assign(then_b)?;
            let (h2, r2) = match_single_ident_assign(else_b)?;
            if h1 != h2 {
                return None;
            }
            if is_eq {
                sentinel.matches_expr(r1).then_some((h1, sentinel, r2))
            } else {
                sentinel.matches_expr(r2).then_some((h1, sentinel, r1))
            }
        }
        Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(h), rhs)) => {
            let Expr::Cond(cond, then_e, else_e) = rhs.as_ref() else {
                return None;
            };
            let (cmp_id, sentinel, is_eq) = match_ident_nullish_cmp(cond)?;
            if cmp_id != t {
                return None;
            }
            if is_eq {
                sentinel
                    .matches_expr(then_e)
                    .then_some((h.as_str(), sentinel, else_e.as_ref()))
            } else {
                sentinel
                    .matches_expr(else_e)
                    .then_some((h.as_str(), sentinel, then_e.as_ref()))
            }
        }
        _ => None,
    }
}

fn match_zero_cmp_expr(cond: &Expr) -> Option<(&Expr, bool)> {
    let Expr::Binary(op @ (BinOp::StrictEq | BinOp::StrictNe), l, r) = cond else {
        return None;
    };
    let is_eq = *op == BinOp::StrictEq;
    if matches!(r.as_ref(), Expr::Num(n) if *n == 0.0) {
        Some((l.as_ref(), is_eq))
    } else if matches!(l.as_ref(), Expr::Num(n) if *n == 0.0) {
        Some((r.as_ref(), is_eq))
    } else {
        None
    }
}

fn lookup_slot_alias<'a>(
    ident: &str,
    block_aliases: &'a HashMap<String, (String, &'static str)>,
    killed_aliases: &HashSet<String>,
    hoisted_aliases: &'a HashMap<String, (String, &'static str)>,
) -> Option<(&'a str, &'static str)> {
    if let Some((base, prop)) = block_aliases.get(ident) {
        return Some((base.as_str(), *prop));
    }
    if killed_aliases.contains(ident) {
        return None;
    }
    hoisted_aliases
        .get(ident)
        .filter(|(base, _)| !killed_aliases.contains(base))
        .map(|(base, prop)| (base.as_str(), *prop))
}

fn buf_off_match_base_scoped(
    buf: &Expr,
    base_off: &Expr,
    base: &Expr,
    block_aliases: &HashMap<String, (String, &'static str)>,
    killed_aliases: &HashSet<String>,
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
                if lookup_slot_alias(y, block_aliases, killed_aliases, hoisted_aliases)
                    == Some((base_id.as_str(), ptr::BUF))
        );
    let off_ok = direct_off
        || matches!(
            base_off,
            Expr::Ident(z)
                if lookup_slot_alias(z, block_aliases, killed_aliases, hoisted_aliases)
                    == Some((base_id.as_str(), ptr::OFF))
        );
    buf_ok && off_ok
}

fn prev_non_meta_idx(block: &[Stmt], before: usize) -> Option<usize> {
    (0..before)
        .rev()
        .find(|&i| !matches!(block[i], Stmt::Loc(_) | Stmt::Comment(_)))
}

fn next_non_meta_idx(block: &[Stmt], start: usize) -> Option<usize> {
    (start..block.len()).find(|&i| !matches!(block[i], Stmt::Loc(_) | Stmt::Comment(_)))
}

fn advance_block_slot_alias_state(
    stmt: &Stmt,
    ctx: &SlotFuseCtx<'_>,
    block_aliases: &mut HashMap<String, (String, &'static str)>,
    block_non_null: &mut HashSet<String>,
    killed_aliases: &mut HashSet<String>,
) {
    let direct_alias = match stmt {
        Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(lhs), rhs)) => {
            Some((lhs.as_str(), rhs.as_ref()))
        }
        Stmt::Let(lhs, Some(rhs)) | Stmt::Const(lhs, rhs) => Some((lhs.as_str(), rhs)),
        _ => None,
    }
    .and_then(|(lhs, rhs)| {
        let Expr::Member(obj, prop) = rhs else {
            return None;
        };
        let tag: &'static str = if prop == ptr::BUF {
            ptr::BUF
        } else if prop == ptr::OFF {
            ptr::OFF
        } else {
            return None;
        };
        let Expr::Ident(base) = obj.as_ref() else {
            return None;
        };
        if lhs == base {
            return None;
        }
        Some((lhs, base.as_str(), tag))
    });

    if let Some((lhs, base, tag)) = direct_alias {
        let lhs_ok = ctx.local_names.contains(lhs)
            && ctx
                .rw
                .usage
                .get(lhs)
                .is_some_and(|u| !u.in_closure && !u.shadowed);
        let base_ok = ctx
            .rw
            .usage
            .get(base)
            .is_none_or(|bu| !bu.in_closure && !bu.shadowed);
        block_aliases.remove(lhs);
        block_aliases.retain(|_, (b, _)| b != lhs);
        block_non_null.remove(lhs);
        killed_aliases.insert(lhs.to_owned());
        if base_ok {
            block_non_null.insert(base.to_owned());
            if lhs_ok {
                block_aliases.insert(lhs.to_owned(), (base.to_owned(), tag));
            }
        }
        return;
    }

    let mut written = HashSet::new();
    let res = visit_local_writes_stmts(std::slice::from_ref(stmt), |name, _, _| {
        written.insert(name.to_owned());
    });
    if res.has_raw {
        block_aliases.clear();
        block_non_null.clear();
        return;
    }
    if stmts_have_heap_write_for_mode(
        std::slice::from_ref(stmt),
        HeapEffectMode::NumericElemLoadOnly,
    ) {
        block_aliases.retain(|_, (b, _)| ctx.immutable_slot_bases.contains(b));
    }
    for w in written {
        block_aliases.remove(&w);
        block_aliases.retain(|_, (b, _)| b != &w);
        block_non_null.remove(&w);
        killed_aliases.insert(w);
    }
}

/// Checks whether `slot_rhs` wraps the exact element loaded by `t = buf[idx_expr]`.
/// Returns `Some(is_numeric_elem_idx)` when sound (`true` iff the slot offset is proven to be a
/// numeric array/TypedArray element index, never a named object property string key).
#[expect(
    clippy::too_many_arguments,
    reason = "matches ephemeral nullable slot RHS against elem load using scoped hoisted aliases and non-null base facts"
)]
fn slot_rhs_matches_elem_load(
    slot_rhs: &Expr,
    buf: &Expr,
    idx_expr: &Expr,
    prev_idx_def: Option<(&str, &Expr)>,
    t: &str,
    h: &str,
    ctx: &SlotFuseCtx<'_>,
    block_aliases: &HashMap<String, (String, &'static str)>,
    block_non_null: &HashSet<String>,
    killed_aliases: &HashSet<String>,
) -> Option<bool> {
    if expr_mentions_ident(slot_rhs, h) || expr_mentions_ident(slot_rhs, t) {
        return None;
    }
    let eff_idx = match (idx_expr, prev_idx_def) {
        (Expr::Ident(k), Some((prev_k, prev_rhs)))
            if k == prev_k && !expr_mentions_ident(prev_rhs, t) =>
        {
            prev_rhs
        }
        _ => idx_expr,
    };
    let idx_matches = |o2: &Expr| -> bool {
        o2 == idx_expr
            || (prev_idx_def.is_some()
                && !expr_reads_heap(eff_idx)
                && !expr_mentions_ident(eff_idx, t)
                && o2 == eff_idx)
    };
    if let Some((b2, o2)) = match_plain_2field_slot(slot_rhs) {
        if b2 == buf && idx_matches(o2) {
            return Some(is_non_aliasing_elem_index_expr(
                eff_idx,
                &ctx.proven_num_locals,
                ctx.immutable_slices,
            ));
        }
        return None;
    }
    let Expr::Cond(cond, then_e, else_e) = slot_rhs else {
        return None;
    };
    let (delta, is_eq) = match_zero_cmp_expr(cond)?;
    if expr_has_side_effect(delta) {
        return None;
    }
    let (base, slot_obj) = if is_eq {
        (then_e.as_ref(), else_e.as_ref())
    } else {
        (else_e.as_ref(), then_e.as_ref())
    };
    let (b2, o2) = match_plain_2field_slot(slot_obj)?;
    if b2 != buf || !idx_matches(o2) {
        return None;
    }
    let Expr::Ident(base_id) = base else {
        return None;
    };
    if base_id == h || base_id == t || ctx.string_off_locals.contains(base_id) {
        return None;
    }
    let guarded_buf_proves_non_null = matches!(
        b2,
        Expr::Ident(m_id)
            if !killed_aliases.contains(m_id)
                && !killed_aliases.contains(base_id)
                && ctx
                    .guarded_buf_proves_base_non_null
                    .get(m_id)
                    .is_some_and(|b| b == base_id)
    );
    let base_non_null_known = ctx.immutable_slot_bases.contains(base_id)
        || block_non_null.contains(base_id)
        || (ctx.proven_non_null_bases.contains(base_id) && !killed_aliases.contains(base_id))
        || guarded_buf_proves_non_null;
    let buf_direct = matches!(b2, Expr::Member(o, p) if p == ptr::BUF && o.as_ref() == base);
    if let Expr::Binary(BinOp::Add, add_l, add_r) = eff_idx {
        let base_off = if add_r.as_ref() == delta {
            add_l.as_ref()
        } else if add_l.as_ref() == delta {
            add_r.as_ref()
        } else {
            return None;
        };
        if matches!(base_off, Expr::Str(_)) {
            return None;
        }
        let off_direct =
            matches!(base_off, Expr::Member(o, p) if p == ptr::OFF && o.as_ref() == base);
        let base_non_null = buf_direct || off_direct || base_non_null_known;
        return (base_non_null
            && buf_off_match_base_scoped(
                b2,
                base_off,
                base,
                block_aliases,
                killed_aliases,
                &ctx.hoisted_aliases,
            ))
        .then_some(true);
    }
    if eff_idx == delta && ctx.zero_off_bases.contains(base_id) {
        let buf_ok = buf_direct
            || matches!(
                b2,
                Expr::Ident(alias)
                    if lookup_slot_alias(
                        alias,
                        block_aliases,
                        killed_aliases,
                        &ctx.hoisted_aliases,
                    ) == Some((base_id.as_str(), ptr::BUF))
            );
        let base_non_null = buf_direct || base_non_null_known;
        return (buf_ok && base_non_null).then_some(true);
    }
    None
}

/// Flow-sensitive scanner for guarded nullable slot uses (`if (h !== sentinel) { ... h.$b[h.$o] ... }`)
/// across one or more statements following a cross-branch nullable slot assignment.
///
/// Tracks per-path `overwritten` / `maybe_overwritten` so a self-overwrite `h = h.$b[h.$o]` inside
/// a non-null arm cleanly stops slot-use scanning on that arm while failing closed if `h` is
/// subsequently used across a partial-overwrite join.
struct GuardedNullableSlotUseScan<'a> {
    var: &'a str,
    sentinel: NullishSentinel,
    null_checks: usize,
    deref_reads: usize,
    any_overwrite: bool,
    bad: bool,
}

impl GuardedNullableSlotUseScan<'_> {
    fn scan_expr(&mut self, expr: &Expr, non_null: bool) {
        if self.bad {
            return;
        }
        match expr {
            Expr::Arrow(..) => {
                if expr_mentions_ident(expr, self.var) {
                    self.bad = true;
                }
            }
            Expr::Raw(..) => {
                self.bad = true;
            }
            Expr::Index(obj, idx) if is_slot_deref_parts(obj, idx, self.var) => {
                if non_null {
                    self.deref_reads += 1;
                } else {
                    self.bad = true;
                }
            }
            Expr::Assign(AssignTarget::Index(obj, idx), _)
            | Expr::CompoundAssign(_, AssignTarget::Index(obj, idx), _)
                if is_slot_deref_parts(obj, idx, self.var) =>
            {
                self.bad = true;
            }
            Expr::Assign(AssignTarget::Ident(id), _)
            | Expr::CompoundAssign(_, AssignTarget::Ident(id), _)
                if id == self.var =>
            {
                self.bad = true;
            }
            Expr::Ident(id) if id == self.var => {
                self.bad = true;
            }
            Expr::Assign(target, rhs) | Expr::CompoundAssign(_, target, rhs) => {
                match target {
                    AssignTarget::Ident(_) => {}
                    AssignTarget::Member { object, .. } => self.scan_expr(object, non_null),
                    AssignTarget::Index(object, key) => {
                        self.scan_expr(object, non_null);
                        self.scan_expr(key, non_null);
                    }
                }
                self.scan_expr(rhs, non_null);
            }
            Expr::Member(obj, _) | Expr::Unary(_, obj) => self.scan_expr(obj, non_null),
            Expr::Index(a, b) | Expr::Binary(_, a, b) => {
                self.scan_expr(a, non_null);
                self.scan_expr(b, non_null);
            }
            Expr::Cond(c, t, e) => {
                self.scan_expr(c, non_null);
                self.scan_expr(t, non_null);
                self.scan_expr(e, non_null);
            }
            Expr::Call(callee, args) | Expr::New(callee, args) => {
                self.scan_expr(callee, non_null);
                for a in args {
                    self.scan_expr(a.expr(), non_null);
                }
            }
            Expr::Array(elems) => {
                for e in elems {
                    self.scan_expr(e.expr(), non_null);
                }
            }
            Expr::Object(entries) => {
                for (_, v) in entries {
                    self.scan_expr(v, non_null);
                }
            }
            Expr::Seq(items) => {
                for it in items {
                    self.scan_expr(it, non_null);
                }
            }
            Expr::Num(_)
            | Expr::BigInt(_)
            | Expr::Str(_)
            | Expr::Bool(_)
            | Expr::Null
            | Expr::Undefined
            | Expr::Ident(_) => {}
        }
    }

    fn scan_stmt(
        &mut self,
        stmt: &Stmt,
        non_null: bool,
        overwritten: &mut bool,
        maybe_overwritten: &mut bool,
    ) {
        if self.bad || *overwritten {
            return;
        }
        if *maybe_overwritten {
            if let Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(lhs), rhs)) = stmt {
                if lhs == self.var && !expr_mentions_ident(rhs, self.var) {
                    *overwritten = true;
                    *maybe_overwritten = false;
                    return;
                }
            }
            if stmts_mention_ident(std::slice::from_ref(stmt), self.var) {
                self.bad = true;
            }
            return;
        }
        match stmt {
            Stmt::Loc(_)
            | Stmt::Comment(_)
            | Stmt::FunctionDecl { .. }
            | Stmt::Let(_, None)
            | Stmt::Return(None)
            | Stmt::Break(_)
            | Stmt::Continue(_) => {}
            Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(lhs), rhs)) if lhs == self.var => {
                self.scan_expr(rhs, non_null);
                *overwritten = true;
                self.any_overwrite = true;
            }
            Stmt::If(cond, tb, eb) => {
                let (t_nn, e_nn) =
                    if let Some((cmp_id, cmp_sent, is_eq)) = match_ident_nullish_cmp(cond) {
                        if cmp_id == self.var {
                            if cmp_sent != self.sentinel {
                                self.bad = true;
                                return;
                            }
                            self.null_checks += 1;
                            if !is_eq {
                                (true, false)
                            } else {
                                (false, true)
                            }
                        } else {
                            (non_null, non_null)
                        }
                    } else {
                        if expr_mentions_ident(cond, self.var) {
                            self.bad = true;
                            return;
                        }
                        (non_null, non_null)
                    };
                let (mut t_ov, mut t_maybe) = (false, false);
                self.scan_stmts(tb, t_nn, &mut t_ov, &mut t_maybe);
                let (mut e_ov, mut e_maybe) = (false, false);
                if let Some(eb_stmts) = eb {
                    self.scan_stmts(eb_stmts, e_nn, &mut e_ov, &mut e_maybe);
                }
                if t_ov && e_ov {
                    *overwritten = true;
                } else if t_ov || e_ov || t_maybe || e_maybe {
                    *maybe_overwritten = true;
                }
            }
            Stmt::Block(inner) => {
                self.scan_stmts(inner, non_null, overwritten, maybe_overwritten);
            }
            Stmt::Labeled(_, inner) if matches!(inner.as_ref(), Stmt::Block(_)) => {
                if let Stmt::Block(inner_b) = inner.as_ref() {
                    let (mut b_ov, mut b_maybe) = (false, false);
                    self.scan_stmts(inner_b, non_null, &mut b_ov, &mut b_maybe);
                    if b_ov || b_maybe {
                        *maybe_overwritten = true;
                    }
                }
            }
            Stmt::ExprStmt(e)
            | Stmt::Let(_, Some(e))
            | Stmt::Const(_, e)
            | Stmt::Return(Some(e))
            | Stmt::Throw(e) => {
                if let Stmt::Let(n, _) | Stmt::Const(n, _) = stmt {
                    if n == self.var {
                        self.bad = true;
                        return;
                    }
                }
                self.scan_expr(e, non_null);
            }
            Stmt::Lets(decls) => {
                for (n, init) in decls {
                    if n == self.var {
                        self.bad = true;
                        return;
                    }
                    if let Some(e) = init {
                        self.scan_expr(e, non_null);
                    }
                }
            }
            other => {
                if stmts_mention_ident(std::slice::from_ref(other), self.var) {
                    self.bad = true;
                }
            }
        }
    }

    fn scan_stmts(
        &mut self,
        stmts: &[Stmt],
        non_null: bool,
        overwritten: &mut bool,
        maybe_overwritten: &mut bool,
    ) {
        for stmt in stmts {
            if self.bad || *overwritten {
                return;
            }
            self.scan_stmt(stmt, non_null, overwritten, maybe_overwritten);
        }
    }
}

/// Companion rewriter mirroring [`GuardedNullableSlotUseScan`]: replaces every guarded
/// `var.$b[var.$o]` read with `var` (stopping along paths after `var` is overwritten) and drops
/// newly trivial `var = var;` self-assignments.
fn rewrite_guarded_nullable_slot_stmts(
    stmts: &mut Vec<Stmt>,
    var: &str,
    sentinel: NullishSentinel,
    non_null: bool,
    overwritten: &mut bool,
    maybe_overwritten: &mut bool,
) -> usize {
    fn rewrite_expr(expr: &mut Expr, var: &str) -> usize {
        struct Rw<'a> {
            var: &'a str,
            count: usize,
        }
        impl VisitMut for Rw<'_> {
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
                    if is_slot_deref_parts(obj, idx, self.var) {
                        *expr = Expr::Ident(self.var.to_owned());
                        self.count += 1;
                        return;
                    }
                }
                jsast::walk_expr_mut(self, expr);
            }
        }
        let mut rw = Rw { var, count: 0 };
        rw.visit_expr_mut(expr);
        rw.count
    }

    let mut rewrote = 0usize;
    let old = std::mem::take(stmts);
    stmts.reserve(old.len());
    for mut stmt in old {
        if *overwritten {
            stmts.push(stmt);
            continue;
        }
        if *maybe_overwritten {
            if let Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(lhs), rhs)) = &stmt {
                if lhs == var && !expr_mentions_ident(rhs, var) {
                    *overwritten = true;
                    *maybe_overwritten = false;
                }
            }
            stmts.push(stmt);
            continue;
        }
        let mut drop_stmt = false;
        match &mut stmt {
            Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(lhs), rhs)) if lhs == var => {
                if non_null {
                    rewrote += rewrite_expr(rhs, var);
                }
                if matches!(rhs.as_ref(), Expr::Ident(id) if id == var) {
                    drop_stmt = true;
                }
                *overwritten = true;
            }
            Stmt::If(cond, tb, eb) => {
                let (t_nn, e_nn) =
                    if let Some((cmp_id, cmp_sent, is_eq)) = match_ident_nullish_cmp(cond) {
                        if cmp_id == var && cmp_sent == sentinel {
                            if !is_eq {
                                (true, false)
                            } else {
                                (false, true)
                            }
                        } else {
                            (non_null, non_null)
                        }
                    } else {
                        (non_null, non_null)
                    };
                let (mut t_ov, mut t_maybe) = (false, false);
                rewrote += rewrite_guarded_nullable_slot_stmts(
                    tb,
                    var,
                    sentinel,
                    t_nn,
                    &mut t_ov,
                    &mut t_maybe,
                );
                let (mut e_ov, mut e_maybe) = (false, false);
                if let Some(eb_stmts) = eb {
                    rewrote += rewrite_guarded_nullable_slot_stmts(
                        eb_stmts,
                        var,
                        sentinel,
                        e_nn,
                        &mut e_ov,
                        &mut e_maybe,
                    );
                }
                if t_ov && e_ov {
                    *overwritten = true;
                } else if t_ov || e_ov || t_maybe || e_maybe {
                    *maybe_overwritten = true;
                }
            }
            Stmt::Block(inner) => {
                rewrote += rewrite_guarded_nullable_slot_stmts(
                    inner,
                    var,
                    sentinel,
                    non_null,
                    overwritten,
                    maybe_overwritten,
                );
            }
            Stmt::Labeled(_, inner) if matches!(inner.as_ref(), Stmt::Block(_)) => {
                if let Stmt::Block(inner_b) = inner.as_mut() {
                    let (mut b_ov, mut b_maybe) = (false, false);
                    rewrote += rewrite_guarded_nullable_slot_stmts(
                        inner_b,
                        var,
                        sentinel,
                        non_null,
                        &mut b_ov,
                        &mut b_maybe,
                    );
                    if b_ov || b_maybe {
                        *maybe_overwritten = true;
                    }
                }
            }
            Stmt::ExprStmt(e)
            | Stmt::Let(_, Some(e))
            | Stmt::Const(_, e)
            | Stmt::Return(Some(e))
            | Stmt::Throw(e) => {
                if non_null {
                    rewrote += rewrite_expr(e, var);
                }
            }
            Stmt::Lets(decls) if non_null => {
                for (_, init) in decls {
                    if let Some(e) = init {
                        rewrote += rewrite_expr(e, var);
                    }
                }
            }
            _ => {}
        }
        if !drop_stmt {
            stmts.push(stmt);
        }
    }
    rewrote
}

struct CrossBranchElidePlan {
    slot_in_else: bool,
    wrap_idx: usize,
    t: String,
    h: String,
    sentinel: NullishSentinel,
    last_use_idx: usize,
    expected_derefs: usize,
}

#[expect(
    clippy::too_many_arguments,
    reason = "matches cross-branch nullable elem slot definition and verifies guarded subsequent uses against block alias state"
)]
fn match_cross_branch_nullable_elem_slot(
    block: &[Stmt],
    idx: usize,
    ctx: &SlotFuseCtx<'_>,
    frames: &[ExitFrame<'_>],
    self_loop: Option<SelfLoopInfo<'_>>,
    mutated_vars: &HashSet<String>,
    block_aliases: &HashMap<String, (String, &'static str)>,
    block_non_null: &HashSet<String>,
    killed_aliases: &HashSet<String>,
) -> Option<CrossBranchElidePlan> {
    let Stmt::If(outer_cond, then_b, Some(else_b)) = &block[idx] else {
        return None;
    };
    let try_orientation = |null_arm: &[Stmt],
                           slot_arm: &[Stmt],
                           slot_in_else: bool|
     -> Option<CrossBranchElidePlan> {
        let (h_null, null_rhs) = match_single_ident_assign(null_arm)?;
        let sentinel = if matches!(null_rhs, Expr::Null) {
            NullishSentinel::Null
        } else if matches!(null_rhs, Expr::Undefined) {
            NullishSentinel::Undefined
        } else {
            return None;
        };
        if mutated_vars.contains(h_null)
            || !ctx.local_names.contains(h_null)
            || !ctx
                .rw
                .usage
                .get(h_null)
                .is_some_and(|u| !u.in_closure && !u.shadowed)
        {
            return None;
        }
        let wrap_idx = prev_non_meta_idx(slot_arm, slot_arm.len())?;
        let load_idx = prev_non_meta_idx(slot_arm, wrap_idx)?;
        let (t, buf, idx_expr) = match &slot_arm[load_idx] {
            Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(t), rhs)) => {
                let Expr::Index(buf, idx_expr) = rhs.as_ref() else {
                    return None;
                };
                (t.as_str(), buf.as_ref(), idx_expr.as_ref())
            }
            _ => return None,
        };
        if mutated_vars.contains(t)
            || !ctx.local_names.contains(t)
            || !ctx
                .rw
                .usage
                .get(t)
                .is_some_and(|u| !u.in_closure && !u.shadowed)
            || expr_has_side_effect(buf)
            || expr_has_side_effect(idx_expr)
            || expr_mentions_ident(buf, t)
            || expr_mentions_ident(idx_expr, t)
            || expr_mentions_ident(buf, h_null)
            || expr_mentions_ident(idx_expr, h_null)
        {
            return None;
        }
        let (h_wrap, wrap_sentinel, slot_rhs) = match_nullable_slot_assign(&slot_arm[wrap_idx], t)?;
        if h_wrap != h_null || wrap_sentinel != sentinel {
            return None;
        }
        let mut arm_aliases = block_aliases.clone();
        let mut arm_non_null = block_non_null.clone();
        let mut arm_killed = killed_aliases.clone();
        for s in &slot_arm[..load_idx] {
            advance_block_slot_alias_state(
                s,
                ctx,
                &mut arm_aliases,
                &mut arm_non_null,
                &mut arm_killed,
            );
        }
        let prev_idx_def =
            prev_non_meta_idx(slot_arm, load_idx).and_then(|prev| match &slot_arm[prev] {
                Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(k), rhs))
                    if !expr_has_side_effect(rhs) =>
                {
                    Some((k.as_str(), rhs.as_ref()))
                }
                Stmt::Let(k, Some(rhs)) | Stmt::Const(k, rhs) if !expr_has_side_effect(rhs) => {
                    Some((k.as_str(), rhs))
                }
                _ => None,
            });
        let is_numeric_elem_idx = slot_rhs_matches_elem_load(
            slot_rhs,
            buf,
            idx_expr,
            prev_idx_def,
            t,
            h_null,
            ctx,
            &arm_aliases,
            &arm_non_null,
            &arm_killed,
        )?;

        let mut scan = GuardedNullableSlotUseScan {
            var: h_null,
            sentinel,
            null_checks: 0,
            deref_reads: 0,
            any_overwrite: false,
            bad: false,
        };
        let mut overwritten = false;
        let mut maybe_overwritten = false;
        let mut last_use_idx: Option<usize> = None;
        for (j, stmt) in block.iter().enumerate().skip(idx + 1) {
            if overwritten {
                break;
            }
            let prev_checks = scan.null_checks;
            let prev_derefs = scan.deref_reads;
            scan.scan_stmt(stmt, false, &mut overwritten, &mut maybe_overwritten);
            if scan.bad {
                return None;
            }
            if scan.null_checks > prev_checks || scan.deref_reads > prev_derefs {
                last_use_idx = Some(j);
            }
        }
        let last_use_idx = last_use_idx?;
        if scan.deref_reads == 0 {
            return None;
        }
        let heap_mode = if is_numeric_elem_idx {
            HeapEffectMode::NumericElemLoadOnly
        } else {
            HeapEffectMode::AllHeapWrites
        };
        if check_stmts_heap_effect_before_deref_with(
            &block[idx + 1..=last_use_idx],
            h_null,
            false,
            heap_mode,
        )
        .is_err()
        {
            return None;
        }
        let wrap_reads = usize::from(t == h_null);
        let total_h_reads_here = wrap_reads + scan.null_checks + scan.deref_reads * 2;
        let dead_after = if !scan.any_overwrite
            && !expr_mentions_ident(outer_cond, h_null)
            && !stmts_mention_ident(&slot_arm[..load_idx], h_null)
            && ctx
                .rw
                .usage
                .get(h_null)
                .is_some_and(|u| u.reads == total_h_reads_here)
        {
            true
        } else if !ctx.has_try {
            let mut cur_frames: Vec<ExitFrame<'_>> = Vec::with_capacity(frames.len() + 1);
            cur_frames.extend_from_slice(frames);
            if let Some(lp) = self_loop {
                cur_frames.push(ExitFrame::Loop {
                    label: lp.label,
                    header_prefix: &block[..idx],
                    while_cond: lp.while_cond,
                });
            }
            let mut exit_frames = cur_frames.clone();
            if last_use_idx + 1 < block.len() {
                exit_frames.push(ExitFrame::Seq {
                    tail: &block[last_use_idx + 1..],
                });
            }
            exits_inside_range_kill_var(&block[idx + 1..=last_use_idx], h_null, &exit_frames, 0)
                && is_var_dead_after_stmts(&block[last_use_idx + 1..], h_null, &cur_frames)
        } else {
            false
        };
        if !dead_after {
            return None;
        }
        Some(CrossBranchElidePlan {
            slot_in_else,
            wrap_idx,
            t: t.to_owned(),
            h: h_null.to_owned(),
            sentinel,
            last_use_idx,
            expected_derefs: scan.deref_reads,
        })
    };
    try_orientation(then_b, else_b, true).or_else(|| try_orientation(else_b, then_b, false))
}

struct StraightLineElidePlan {
    assign_idx: usize,
    if_idx: usize,
    t: String,
    h: String,
    cmp_is_eq: bool,
    expected_derefs: usize,
}

#[expect(
    clippy::too_many_arguments,
    reason = "matches straight-line nullable elem slot definition and verifies single-if consumer against block alias state"
)]
fn match_straight_line_nullable_elem_slot(
    block: &[Stmt],
    idx: usize,
    ctx: &SlotFuseCtx<'_>,
    frames: &[ExitFrame<'_>],
    self_loop: Option<SelfLoopInfo<'_>>,
    mutated_vars: &HashSet<String>,
    block_aliases: &HashMap<String, (String, &'static str)>,
    block_non_null: &HashSet<String>,
    killed_aliases: &HashSet<String>,
) -> Option<StraightLineElidePlan> {
    if idx + 2 >= block.len() {
        return None;
    }
    let (t, buf, idx_expr) = match &block[idx] {
        Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(t), rhs)) => {
            if let Expr::Index(buf, idx_expr) = rhs.as_ref() {
                (t.as_str(), buf.as_ref(), idx_expr.as_ref())
            } else {
                return None;
            }
        }
        Stmt::Let(t, Some(Expr::Index(buf, idx_expr)))
        | Stmt::Const(t, Expr::Index(buf, idx_expr)) => {
            (t.as_str(), buf.as_ref(), idx_expr.as_ref())
        }
        _ => return None,
    };
    if mutated_vars.contains(t)
        || !ctx.local_names.contains(t)
        || !ctx
            .rw
            .usage
            .get(t)
            .is_some_and(|u| !u.in_closure && !u.shadowed)
        || expr_has_side_effect(buf)
        || expr_has_side_effect(idx_expr)
        || expr_mentions_ident(buf, t)
        || expr_mentions_ident(idx_expr, t)
    {
        return None;
    }
    let assign_idx = next_non_meta_idx(block, idx + 1)?;
    let if_idx = next_non_meta_idx(block, assign_idx + 1)?;
    let (h, sentinel, slot_rhs) = match_nullable_slot_assign(&block[assign_idx], t)?;
    if mutated_vars.contains(h)
        || !ctx.local_names.contains(h)
        || !ctx
            .rw
            .usage
            .get(h)
            .is_some_and(|u| !u.in_closure && !u.shadowed)
        || expr_mentions_ident(buf, h)
        || expr_mentions_ident(idx_expr, h)
    {
        return None;
    }
    let prev_idx_def = prev_non_meta_idx(block, idx).and_then(|prev| match &block[prev] {
        Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(k), rhs)) if !expr_has_side_effect(rhs) => {
            Some((k.as_str(), rhs.as_ref()))
        }
        Stmt::Let(k, Some(rhs)) | Stmt::Const(k, rhs) if !expr_has_side_effect(rhs) => {
            Some((k.as_str(), rhs))
        }
        _ => None,
    });
    let is_numeric_elem_idx = slot_rhs_matches_elem_load(
        slot_rhs,
        buf,
        idx_expr,
        prev_idx_def,
        t,
        h,
        ctx,
        block_aliases,
        block_non_null,
        killed_aliases,
    )?;
    let Stmt::If(if_cond, then_b, else_b) = &block[if_idx] else {
        return None;
    };
    let (cmp_h, cmp_sentinel, cmp_is_eq) = match_ident_nullish_cmp(if_cond)?;
    if cmp_h != h || cmp_sentinel != sentinel {
        return None;
    }
    let (non_null_arm, null_arm) = if !cmp_is_eq {
        (then_b.as_slice(), else_b.as_deref())
    } else {
        let eb = else_b.as_deref()?;
        (eb, Some(then_b.as_slice()))
    };
    if null_arm.is_some_and(|na| stmts_mention_ident(na, h)) {
        return None;
    }
    let mut scan = SlotUseScan::default();
    for stmt in non_null_arm {
        scan.scan_stmt(stmt, h);
    }
    if scan.escaped || scan.ident_writes > 0 || scan.deref_writes > 0 || scan.deref_reads == 0 {
        return None;
    }
    let heap_mode = if is_numeric_elem_idx {
        HeapEffectMode::NumericElemLoadOnly
    } else {
        HeapEffectMode::AllHeapWrites
    };
    if check_stmts_heap_effect_before_deref_with(non_null_arm, h, false, heap_mode).is_err() {
        return None;
    }
    let t_set: HashSet<String> = HashSet::from([t.to_owned()]);
    if check_stmts_deps_write_before_deref(non_null_arm, h, &t_set, false).is_err() {
        return None;
    }
    let total_h_reads_here = usize::from(h == t) + 1 + scan.total_ident_reads();
    let dead_after = if ctx
        .rw
        .usage
        .get(h)
        .is_some_and(|u| u.reads == total_h_reads_here)
    {
        true
    } else if !ctx.has_try {
        let mut cur_frames: Vec<ExitFrame<'_>> = Vec::with_capacity(frames.len() + 1);
        cur_frames.extend_from_slice(frames);
        if let Some(lp) = self_loop {
            cur_frames.push(ExitFrame::Loop {
                label: lp.label,
                header_prefix: &block[..assign_idx],
                while_cond: lp.while_cond,
            });
        }
        exits_inside_range_kill_var(&block[if_idx..=if_idx], h, &cur_frames, 0)
            && is_var_dead_after_stmts(&block[if_idx + 1..], h, &cur_frames)
    } else {
        false
    };
    dead_after.then(|| StraightLineElidePlan {
        assign_idx,
        if_idx,
        t: t.to_owned(),
        h: h.to_owned(),
        cmp_is_eq,
        expected_derefs: scan.deref_reads,
    })
}

/// Eliminates dead ephemeral nullable `{ $b, $o }` slot allocations immediately wrapping an
/// already-loaded element:
/// ```js
/// t = buf[idx];
/// if (t === null) { h = null; } else { h = delta === 0 ? base : { $b: buf, $o: idx }; }
/// if (h !== null) { ... h.$b[h.$o] ... }
/// ```
/// ->
/// ```js
/// t = buf[idx];
/// if (t !== null) { ... t ... }
/// ```
/// Also handles cross-branch definitions `if (cond) { h = null; } else { ...; t = buf[idx];
/// if (t === null) { h = null; } else { h = ...; } }` followed by guarded `if (h !== null)`
/// read-only derefs.
/// Fails closed if `h` escapes, is mutated (`h.$b[h.$o] = ...`), is live after the `if`, or any
/// aliasing heap effect / write to `t` precedes a `h.$b[h.$o]` read.
fn elide_dead_nullable_elem_slot_in_block(
    block: &mut Vec<Stmt>,
    ctx: &SlotFuseCtx<'_>,
    frames: &[ExitFrame<'_>],
    self_loop: Option<SelfLoopInfo<'_>>,
) -> bool {
    if block.len() < 2 {
        return false;
    }
    let mut changed = false;
    let mut mutated_vars: HashSet<String> = HashSet::new();
    let mut block_aliases: HashMap<String, (String, &'static str)> = HashMap::new();
    let mut block_non_null: HashSet<String> = HashSet::new();
    let mut killed_aliases: HashSet<String> = HashSet::new();
    let mut idx = 0usize;
    while idx + 1 < block.len() {
        if let Some(plan) = match_cross_branch_nullable_elem_slot(
            block,
            idx,
            ctx,
            frames,
            self_loop,
            &mutated_vars,
            &block_aliases,
            &block_non_null,
            &killed_aliases,
        ) {
            if let Stmt::If(_, then_b, Some(else_b)) = &mut block[idx] {
                let slot_arm = if plan.slot_in_else { else_b } else { then_b };
                if plan.t == plan.h {
                    slot_arm.remove(plan.wrap_idx);
                } else {
                    slot_arm[plan.wrap_idx] = jsast::assign_stmt(
                        AssignTarget::ident(&plan.h),
                        Expr::Ident(plan.t.clone()),
                    );
                }
            }
            let tail_len = plan.last_use_idx - idx;
            let mut slice_vec: Vec<Stmt> = block.drain(idx + 1..=plan.last_use_idx).collect();
            debug_assert_eq!(slice_vec.len(), tail_len);
            let mut ov = false;
            let mut maybe_ov = false;
            let rewrote = rewrite_guarded_nullable_slot_stmts(
                &mut slice_vec,
                &plan.h,
                plan.sentinel,
                false,
                &mut ov,
                &mut maybe_ov,
            );
            debug_assert_eq!(rewrote, plan.expected_derefs);
            block.splice(idx + 1..idx + 1, slice_vec);
            mutated_vars.insert(plan.h);
            mutated_vars.insert(plan.t);
            changed = true;
            advance_block_slot_alias_state(
                &block[idx],
                ctx,
                &mut block_aliases,
                &mut block_non_null,
                &mut killed_aliases,
            );
            idx += 1;
            continue;
        }
        if let Some(plan) = match_straight_line_nullable_elem_slot(
            block,
            idx,
            ctx,
            frames,
            self_loop,
            &mutated_vars,
            &block_aliases,
            &block_non_null,
            &killed_aliases,
        ) {
            let sentinel = match &block[plan.if_idx] {
                Stmt::If(cond, _, _) => match_ident_nullish_cmp(cond).map(|(_, s, _)| s),
                _ => None,
            }
            .expect("checked match_ident_nullish_cmp above");
            if let Stmt::If(if_cond_mut, then_mut, else_mut) = &mut block[plan.if_idx] {
                let rewrote = if !plan.cmp_is_eq {
                    rewrite_slot_derefs_to_ident_target_stmts(then_mut, &plan.h, &plan.t)
                } else {
                    rewrite_slot_derefs_to_ident_target_stmts(
                        else_mut.as_mut().expect("checked Some above"),
                        &plan.h,
                        &plan.t,
                    )
                };
                debug_assert_eq!(rewrote, plan.expected_derefs);
                *if_cond_mut = jsast::binary(
                    if plan.cmp_is_eq {
                        BinOp::StrictEq
                    } else {
                        BinOp::StrictNe
                    },
                    Expr::Ident(plan.t.clone()),
                    sentinel.to_expr(),
                );
            }
            block.remove(plan.assign_idx);
            mutated_vars.insert(plan.h);
            mutated_vars.insert(plan.t);
            changed = true;
        }
        advance_block_slot_alias_state(
            &block[idx],
            ctx,
            &mut block_aliases,
            &mut block_non_null,
            &mut killed_aliases,
        );
        idx += 1;
    }
    changed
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
                        (!expr_has_side_effect(b)
                            && !expr_has_side_effect(o)
                            && !expr_allocates_fresh(b)
                            && !expr_allocates_fresh(o))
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

        // 3. Intervening mutation to `d` before use with heap-reading zero-guarded base:
        //    must fail closed (neither re-read mutated `d` nor hoist `g.$b`/`g.$o` across `d = 99`).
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

        // 2. Parameter `e` with call `grow(b)` before second deref: must NOT re-read `e.$b[e.$o + c]`
        //    after `grow(b)`, instead snapshots `($sb_0, $so_0)` before `grow(b)` and reloads `$sb_0[$so_0]`.
        let bad_param_body = vec![
            jsast::lets(vec![("d".to_owned(), None), ("j".to_owned(), None)]),
            Stmt::LoopForever(mk_loop_body(true)),
        ];
        let js_bad_param = run_fuse(&["e", "c", "b", "f"], bad_param_body);
        assert!(
            !js_bad_param.contains("$b:")
                && !js_bad_param.contains("e.$b[e.$o + c]")
                && js_bad_param.contains("j = $sb_0[$so_0];")
                && js_bad_param.contains("b.buf[f] = $sb_0[$so_0].key;"),
            "param base across call must snapshot ($sb, $so) before call and reload after:\n{js_bad_param}"
        );

        // 3. Escaped local slice `e` via `leak(e)` with intervening `grow(b)`: snapshots `($sb, $so)`
        //    before `grow(b)` and never re-reads `e.$b[e.$o + c]` after `grow(b)`.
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
            !js_bad_esc.contains("=== 0 ?")
                && !js_bad_esc.contains("e.$b[e.$o + c]")
                && js_bad_esc.contains("j = $sb_0[$so_0];")
                && js_bad_esc.contains("b.buf[f] = $sb_0[$so_0].key;"),
            "escaped local slice across call must snapshot ($sb, $so) before call:\n{js_bad_esc}"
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

        // 2. Pre-definition `break`: post-loop direct substitution (`o = r[s + e]`) must NOT
        //    fire, while function-wide scalar replacement safely snapshots `f = r; $so_0 = s + e;`
        //    at the exact original def site (preserving `undefined[$so_0]` TypeError on iter 1 and
        //    previous-iteration `$so_0` on iter 2+).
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
            !js_bad_pre.contains("o = r[s + e]")
                && !js_bad_pre.contains("$b:")
                && js_bad_pre.contains("$so_0 = s + e;")
                && js_bad_pre.contains("o = f[$so_0];"),
            "pre-definition break must not substitute `o = r[s + e]`, but safely scalar-replaces:\n{js_bad_pre}"
        );

        // 3. Modifying `e` before `break`: must NOT emit `o = r[s + e]` (would read incremented
        //    `e`), instead snapshots `$so_0 = s + e;` before `e = e + 1;` and reads `f[$so_0]`.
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
            !js_bad_mut.contains("o = r[s + e]")
                && !js_bad_mut.contains("$b:")
                && js_bad_mut.contains("$so_0 = s + e;")
                && js_bad_mut.contains("o = f[$so_0];"),
            "mutation of delta before break must snapshot before increment instead of substituting `o = r[s + e]`:\n{js_bad_mut}"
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
            !js_bad.contains("r = h.$b[u]")
                && !js_bad.contains("=== 0 ?")
                && js_bad.contains("$so_0 = u;")
                && js_bad.contains("r = $sb_0[$so_0];"),
            "dep write BEFORE deref in `if` must snapshot `$so_0 = u` before `u = p`:\n{js_bad}"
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
    fn fuses_self_delta_slot_in_loop_arm_dead_via_loop_header_redef_and_fails_closed() {
        let mk_self_delta_loop = |header_assign_rhs: Expr, post_loop_ret: Expr| {
            run_fuse(
                &["p", "z", "len"],
                vec![
                    jsast::lets(vec![("o".to_owned(), None), ("e".to_owned(), None)]),
                    Stmt::LoopForever(vec![
                        Stmt::ExprStmt(jsast::assign(AssignTarget::ident("o"), header_assign_rhs)),
                        Stmt::If(
                            jsast::binary(BinOp::Ge, jsast::id("o"), jsast::id("len")),
                            vec![Stmt::Break(None)],
                            Some(vec![
                                Stmt::ExprStmt(jsast::assign(
                                    AssignTarget::member(jsast::id("p"), "pos"),
                                    jsast::binary(BinOp::Add, jsast::id("o"), jsast::num(1.0)),
                                )),
                                Stmt::ExprStmt(jsast::assign(
                                    AssignTarget::ident("o"),
                                    jsast::cond(
                                        jsast::binary(
                                            BinOp::StrictEq,
                                            jsast::id("o"),
                                            jsast::num(0.0),
                                        ),
                                        jsast::id("z"),
                                        jsast::object_of(vec![
                                            (ptr::BUF, jsast::member(jsast::id("z"), ptr::BUF)),
                                            (
                                                ptr::OFF,
                                                jsast::binary(
                                                    BinOp::Add,
                                                    jsast::member(jsast::id("z"), ptr::OFF),
                                                    jsast::id("o"),
                                                ),
                                            ),
                                        ]),
                                    ),
                                )),
                                Stmt::ExprStmt(jsast::assign(
                                    AssignTarget::ident("e"),
                                    slot_deref("o"),
                                )),
                            ]),
                        ),
                    ]),
                    Stmt::Return(Some(post_loop_ret)),
                ],
            )
        };

        // 1. Positive: `o = p.pos` at loop header kills `o` before reading it on every backedge,
        //    and post-loop returns `e` (not `o`), so self-delta `o = o === 0 ? z : { ... }` fuses
        //    directly into `e = z.$b[z.$o + o]` with zero `{ $b, $o }` allocations!
        let ok_js = mk_self_delta_loop(jsast::member(jsast::id("p"), "pos"), jsast::id("e"));
        assert!(
            !ok_js.contains("$b:") && ok_js.contains("z.$b[z.$o + o]"),
            "self-delta slot dead via loop-header redef must fuse directly:\n{ok_js}"
        );

        // 2. Negative 1: loop header reads `o` (`o = o + 1`) before overwriting -> MUST fail closed!
        let bad_header_read = mk_self_delta_loop(
            jsast::binary(BinOp::Add, jsast::id("o"), jsast::num(1.0)),
            jsast::id("e"),
        );
        assert!(
            bad_header_read.contains("$b:"),
            "loop header reading `o` before overwrite must fail closed:\n{bad_header_read}"
        );

        // 3. Negative 2: `break` inside `else` arm exits loop where post-loop reads `o` -> MUST fail closed!
        let bad_post_break_read = run_fuse(
            &["p", "z", "len", "stop"],
            vec![
                jsast::lets(vec![("o".to_owned(), None), ("e".to_owned(), None)]),
                Stmt::LoopForever(vec![
                    Stmt::ExprStmt(jsast::assign(
                        AssignTarget::ident("o"),
                        jsast::member(jsast::id("p"), "pos"),
                    )),
                    Stmt::If(
                        jsast::binary(BinOp::Ge, jsast::id("o"), jsast::id("len")),
                        vec![Stmt::Break(None)],
                        Some(vec![
                            Stmt::ExprStmt(jsast::assign(
                                AssignTarget::ident("o"),
                                jsast::cond(
                                    jsast::binary(BinOp::StrictEq, jsast::id("o"), jsast::num(0.0)),
                                    jsast::id("z"),
                                    jsast::object_of(vec![
                                        (ptr::BUF, jsast::member(jsast::id("z"), ptr::BUF)),
                                        (
                                            ptr::OFF,
                                            jsast::binary(
                                                BinOp::Add,
                                                jsast::member(jsast::id("z"), ptr::OFF),
                                                jsast::id("o"),
                                            ),
                                        ),
                                    ]),
                                ),
                            )),
                            Stmt::ExprStmt(jsast::assign(
                                AssignTarget::ident("e"),
                                slot_deref("o"),
                            )),
                            Stmt::If(jsast::id("stop"), vec![Stmt::Break(None)], None),
                        ]),
                    ),
                ]),
                Stmt::Return(Some(jsast::id("o"))),
            ],
        );
        assert!(
            bad_post_break_read.contains("$b:"),
            "post-loop read of `o` reachable via break must fail closed:\n{bad_post_break_read}"
        );
    }

    #[test]
    fn cses_readonly_slot_derefs_across_pure_has_probe_and_fails_closed() {
        let mk_probe_body = |mid_stmt: Option<Stmt>, cond_expr: Expr| {
            let mut stmts = vec![
                jsast::lets(vec![
                    ("e".to_owned(), None),
                    ("b".to_owned(), None),
                    ("h".to_owned(), None),
                    ("g".to_owned(), None),
                ]),
                Stmt::ExprStmt(jsast::assign(
                    AssignTarget::ident("e"),
                    jsast::member(jsast::id("c"), "ptr"),
                )),
                Stmt::ExprStmt(jsast::assign(
                    AssignTarget::ident("b"),
                    jsast::cond(
                        jsast::binary(BinOp::StrictEq, jsast::id("d"), jsast::num(0.0)),
                        jsast::id("e"),
                        jsast::object_of(vec![
                            (ptr::BUF, jsast::member(jsast::id("e"), ptr::BUF)),
                            (
                                ptr::OFF,
                                jsast::binary(
                                    BinOp::Add,
                                    jsast::member(jsast::id("e"), ptr::OFF),
                                    jsast::id("d"),
                                ),
                            ),
                        ]),
                    ),
                )),
                Stmt::ExprStmt(jsast::assign(
                    AssignTarget::ident("h"),
                    jsast::member(jsast::member(slot_deref("b"), "id"), "s"),
                )),
            ];
            if let Some(m) = mid_stmt {
                stmts.push(m);
            }
            stmts.push(Stmt::If(
                cond_expr,
                vec![Stmt::ExprStmt(jsast::assign(
                    AssignTarget::ident("g"),
                    slot_deref("b"),
                ))],
                None,
            ));
            stmts.push(Stmt::Return(Some(jsast::id("g"))));
            run_fuse(&["c", "d", "i"], stmts)
        };

        // 1. Positive: pure 1-arg `i.has(h)` CSEs `b = e.$b[e.$o + d]; h = b.id.s; if (i.has(h)) g = b`.
        let ok_js = mk_probe_body(
            None,
            jsast::method_call(jsast::id("i"), "has", vec![jsast::id("h")]),
        );
        assert!(
            !ok_js.contains("$b:")
                && ok_js.contains("b = e.$b[e.$o + d];")
                && ok_js.contains("h = b.id.s;")
                && ok_js.contains("g = b;"),
            "read-only slot derefs across pure .has(h) must CSE into single load:\n{ok_js}"
        );

        // 2. Negative 1: mutating call `i.set(h, 1)` -> must NOT CSE `g = b`, instead
        //    scalar-replaces `b` into `($sb_0, $so_0)` and reloads `$sb_0[$so_0]` after `i.set`.
        let bad_set = mk_probe_body(
            None,
            jsast::method_call(jsast::id("i"), "set", vec![jsast::id("h"), jsast::num(1.0)]),
        );
        assert!(
            !bad_set.contains("$b:")
                && !bad_set.contains("g = b;")
                && bad_set.contains("g = $sb_0[$so_0];"),
            "mutating i.set(h, 1) call must not CSE load, but scalar-replaces slot:\n{bad_set}"
        );

        // 3. Negative 2: heap write `e.$o = 0` before second deref -> MUST fail closed!
        let bad_write = mk_probe_body(
            Some(Stmt::ExprStmt(jsast::assign(
                AssignTarget::member(jsast::id("e"), ptr::OFF),
                jsast::num(0.0),
            ))),
            jsast::method_call(jsast::id("i"), "has", vec![jsast::id("h")]),
        );
        assert!(
            bad_write.contains("$b:"),
            "heap write to e.$o before second deref must fail closed:\n{bad_write}"
        );

        // 4. Negative 3: arbitrary opaque call `foo(h)` -> must NOT CSE `g = b`, instead
        //    scalar-replaces `b` into `($sb, $so)` and reloads `$sb[$so]` after `foo(h)`.
        let bad_opaque = mk_probe_body(None, jsast::call(jsast::id("foo"), vec![jsast::id("h")]));
        assert!(
            !bad_opaque.contains("$b:")
                && !bad_opaque.contains("g = b;")
                && bad_opaque.contains("g = $sb_0[$so_0];"),
            "arbitrary opaque call must not CSE load, but scalar-replaces slot:\n{bad_opaque}"
        );
    }

    #[test]
    fn scalar_replaces_slot_across_opaque_calls_conditional_if_and_loop_iv_and_fails_closed() {
        // 1. Positive (`excalidraw` `Cloned::next` #2):
        //    `m = m === 0 ? B : { $b: B.$b, $o: B.$o + m }; d = m.$b[m.$o]; compute_bounds(d);
        //     is_inside(d); if (l) p = m.$b[m.$o];`
        let excalidraw_js = run_fuse(
            &["B", "m", "l"],
            vec![
                jsast::lets(vec![("d".to_owned(), None), ("p".to_owned(), None)]),
                Stmt::ExprStmt(jsast::assign(
                    AssignTarget::ident("m"),
                    jsast::cond(
                        jsast::binary(BinOp::StrictEq, jsast::id("m"), jsast::num(0.0)),
                        jsast::id("B"),
                        jsast::object_of(vec![
                            (ptr::BUF, jsast::member(jsast::id("B"), ptr::BUF)),
                            (
                                ptr::OFF,
                                jsast::binary(
                                    BinOp::Add,
                                    jsast::member(jsast::id("B"), ptr::OFF),
                                    jsast::id("m"),
                                ),
                            ),
                        ]),
                    ),
                )),
                Stmt::ExprStmt(jsast::assign(AssignTarget::ident("d"), slot_deref("m"))),
                Stmt::ExprStmt(jsast::call(
                    jsast::id("compute_bounds"),
                    vec![jsast::id("d")],
                )),
                Stmt::ExprStmt(jsast::call(jsast::id("is_inside"), vec![jsast::id("d")])),
                Stmt::If(
                    jsast::id("l"),
                    vec![Stmt::ExprStmt(jsast::assign(
                        AssignTarget::ident("p"),
                        slot_deref("m"),
                    ))],
                    None,
                ),
                Stmt::Return(Some(jsast::id("p"))),
            ],
        );
        assert!(
            !excalidraw_js.contains("$b:")
                && !excalidraw_js.contains("=== 0 ?")
                && excalidraw_js.contains("$sb_0 = B.$b;")
                && excalidraw_js.contains("$so_0 = B.$o + m;")
                && excalidraw_js.contains("d = $sb_0[$so_0];")
                && excalidraw_js.contains("p = $sb_0[$so_0];"),
            "Cloned::next #2 must scalar-replace slot across opaque calls:\n{excalidraw_js}"
        );

        // 2. Positive (`preact` `find_matching_index` conditional `if/else` slot):
        //    `if (p >= 0 && p < g) { e = { $b: q, $o: r + p }; hit = 1; } else { e = void 0; hit = 0; }
        //     if (hit) { f = e.$b[e.$o]; }`
        let preact_js = run_fuse(
            &["p", "g", "q", "r"],
            vec![
                jsast::lets(vec![
                    ("e".to_owned(), None),
                    ("hit".to_owned(), None),
                    ("f".to_owned(), None),
                ]),
                Stmt::If(
                    jsast::binary(
                        BinOp::And,
                        jsast::binary(BinOp::Ge, jsast::id("p"), jsast::num(0.0)),
                        jsast::binary(BinOp::Lt, jsast::id("p"), jsast::id("g")),
                    ),
                    vec![
                        Stmt::ExprStmt(jsast::assign(
                            AssignTarget::ident("e"),
                            jsast::object_of(vec![
                                (ptr::BUF, jsast::id("q")),
                                (
                                    ptr::OFF,
                                    jsast::binary(BinOp::Add, jsast::id("r"), jsast::id("p")),
                                ),
                            ]),
                        )),
                        Stmt::ExprStmt(jsast::assign(AssignTarget::ident("hit"), jsast::num(1.0))),
                    ],
                    Some(vec![
                        Stmt::ExprStmt(jsast::assign(AssignTarget::ident("e"), Expr::Undefined)),
                        Stmt::ExprStmt(jsast::assign(AssignTarget::ident("hit"), jsast::num(0.0))),
                    ]),
                ),
                Stmt::If(
                    jsast::id("hit"),
                    vec![Stmt::ExprStmt(jsast::assign(
                        AssignTarget::ident("f"),
                        slot_deref("e"),
                    ))],
                    None,
                ),
                Stmt::Return(Some(jsast::id("f"))),
            ],
        );
        assert!(
            !preact_js.contains("$b:")
                && preact_js.contains("e = q;")
                && preact_js.contains("$so_0 = r + p;")
                && preact_js.contains("f = e[$so_0];"),
            "find_matching_index conditional slot must scalar-replace to (e, $so_0):\n{preact_js}"
        );

        // 3. Positive (loop-IV `{ $b, $o }` iterator):
        //    `p = { $b: arr, $o: 0 }; for (;;) { if (p.$o >= end) break; x = p.$b[p.$o];
        //     p = { $b: p.$b, $o: p.$o + 1 }; }`
        let loop_iv_js = run_fuse(
            &["arr", "end"],
            vec![
                jsast::lets(vec![("p".to_owned(), None), ("x".to_owned(), None)]),
                Stmt::ExprStmt(jsast::assign(
                    AssignTarget::ident("p"),
                    jsast::object_of(vec![
                        (ptr::BUF, jsast::id("arr")),
                        (ptr::OFF, jsast::num(0.0)),
                    ]),
                )),
                Stmt::LoopForever(vec![
                    Stmt::If(
                        jsast::binary(
                            BinOp::Ge,
                            jsast::member(jsast::id("p"), ptr::OFF),
                            jsast::id("end"),
                        ),
                        vec![Stmt::Break(None)],
                        None,
                    ),
                    Stmt::ExprStmt(jsast::assign(AssignTarget::ident("x"), slot_deref("p"))),
                    Stmt::ExprStmt(jsast::assign(
                        AssignTarget::ident("p"),
                        jsast::object_of(vec![
                            (ptr::BUF, jsast::member(jsast::id("p"), ptr::BUF)),
                            (
                                ptr::OFF,
                                jsast::binary(
                                    BinOp::Add,
                                    jsast::member(jsast::id("p"), ptr::OFF),
                                    jsast::num(1.0),
                                ),
                            ),
                        ]),
                    )),
                ]),
                Stmt::Return(Some(jsast::id("x"))),
            ],
        );
        assert!(
            !loop_iv_js.contains("$b:")
                && loop_iv_js.contains("p = arr;")
                && loop_iv_js.contains("$so_0 = 0;")
                && loop_iv_js.contains("if ($so_0 >= end)")
                && loop_iv_js.contains("x = p[$so_0];")
                && loop_iv_js.contains("$so_0 = $so_0 + 1;"),
            "loop-IV slot iterator must scalar-replace with zero heap allocation:\n{loop_iv_js}"
        );

        // 4. Negative: `e` compared against `null` (`if (e !== null)`) MUST fail closed in
        //    function-wide scalar replacement (since `e = q` could hide a null check if unproven).
        let neg_null_js = run_fuse(
            &["cond", "q", "r"],
            vec![
                jsast::lets(vec![("e".to_owned(), None), ("f".to_owned(), None)]),
                Stmt::If(
                    jsast::id("cond"),
                    vec![Stmt::ExprStmt(jsast::assign(
                        AssignTarget::ident("e"),
                        jsast::object_of(vec![
                            (ptr::BUF, jsast::id("q")),
                            (ptr::OFF, jsast::id("r")),
                        ]),
                    ))],
                    Some(vec![Stmt::ExprStmt(jsast::assign(
                        AssignTarget::ident("e"),
                        Expr::Null,
                    ))]),
                ),
                Stmt::If(
                    jsast::binary(BinOp::StrictNe, jsast::id("e"), Expr::Null),
                    vec![Stmt::ExprStmt(jsast::assign(
                        AssignTarget::ident("f"),
                        slot_deref("e"),
                    ))],
                    None,
                ),
                Stmt::Return(Some(jsast::id("f"))),
            ],
        );
        assert!(
            neg_null_js.contains("$b:"),
            "bare `e !== null` read must fail closed in function-wide slot scalar replacement:\n{neg_null_js}"
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "verifies positive If/Cond/polarity shapes, Node execution parity, and 5 fail-closed negatives for dead nullable slot elision"
    )]
    fn elides_dead_nullable_elem_slot_and_fails_closed_in_node() {
        let mk_fn = |name: &str, params: &[&str], body: Vec<Stmt>| Stmt::FunctionDecl {
            name: name.to_owned(),
            params: params.iter().map(|s| (*s).to_owned()).collect(),
            body,
        };
        let run_fuse_decl = |decl: &mut Stmt| {
            let Stmt::FunctionDecl { params, body, .. } = decl else {
                panic!("expected FunctionDecl");
            };
            let (locals, _) = crate::lower::js::ast_util::collect_fn_locals(params, body);
            fuse_local_slot_offset_derefs(body, &locals);
        };

        let elem_idx = || {
            jsast::binary(
                BinOp::Add,
                jsast::member(jsast::id("e"), ptr::OFF),
                jsast::id("f"),
            )
        };
        let slot_zero_guard = || {
            jsast::cond(
                jsast::binary(BinOp::StrictEq, jsast::id("f"), jsast::num(0.0)),
                jsast::id("e"),
                jsast::object_of(vec![
                    (ptr::BUF, jsast::member(jsast::id("e"), ptr::BUF)),
                    (ptr::OFF, elem_idx()),
                ]),
            )
        };

        // 1. Positive (exact `fuse::try_fold` shape with `for (;;)`, `break`, and `break a`):
        let orig_fuse = mk_fn(
            "try_fold_opt",
            &["g", "sn"],
            vec![
                jsast::lets(vec![
                    ("e".to_owned(), None),
                    ("f".to_owned(), None),
                    ("h".to_owned(), None),
                    ("j".to_owned(), None),
                    ("p".to_owned(), None),
                    ("s".to_owned(), None),
                    ("t".to_owned(), None),
                ]),
                Stmt::Labeled(
                    "a".to_owned(),
                    Box::new(Stmt::Block(vec![
                        Stmt::LoopForever(vec![
                            jsast::assign_stmt(
                                AssignTarget::ident("f"),
                                jsast::member(jsast::id("g"), "pos"),
                            ),
                            Stmt::If(
                                jsast::binary(
                                    BinOp::StrictEq,
                                    jsast::id("f"),
                                    jsast::member(jsast::id("g"), "end"),
                                ),
                                vec![Stmt::Break(None)],
                                None,
                            ),
                            jsast::assign_stmt(
                                AssignTarget::member(jsast::id("g"), "pos"),
                                jsast::binary(
                                    BinOp::UShr,
                                    jsast::binary(BinOp::Add, jsast::id("f"), jsast::num(1.0)),
                                    jsast::num(0.0),
                                ),
                            ),
                            jsast::assign_stmt(
                                AssignTarget::ident("e"),
                                jsast::member(jsast::id("g"), "ptr"),
                            ),
                            jsast::assign_stmt(
                                AssignTarget::ident("t"),
                                jsast::index(jsast::member(jsast::id("e"), ptr::BUF), elem_idx()),
                            ),
                            Stmt::If(
                                jsast::binary(BinOp::StrictEq, jsast::id("t"), Expr::Null),
                                vec![jsast::assign_stmt(AssignTarget::ident("h"), Expr::Null)],
                                Some(vec![jsast::assign_stmt(
                                    AssignTarget::ident("h"),
                                    slot_zero_guard(),
                                )]),
                            ),
                            Stmt::If(
                                jsast::binary(BinOp::StrictNe, jsast::id("h"), Expr::Null),
                                vec![
                                    jsast::assign_stmt(
                                        AssignTarget::ident("s"),
                                        jsast::member(slot_deref("h"), "$v"),
                                    ),
                                    jsast::assign_stmt(
                                        AssignTarget::ident("p"),
                                        jsast::index(jsast::id("s"), jsast::string("dom")),
                                    ),
                                    Stmt::If(
                                        jsast::binary(
                                            BinOp::StrictNe,
                                            jsast::id("p"),
                                            jsast::id("sn"),
                                        ),
                                        vec![
                                            jsast::assign_stmt(
                                                AssignTarget::ident("j"),
                                                jsast::id("p"),
                                            ),
                                            Stmt::Break(Some("a".to_owned())),
                                        ],
                                        None,
                                    ),
                                ],
                                None,
                            ),
                        ]),
                        jsast::assign_stmt(AssignTarget::ident("j"), jsast::id("sn")),
                    ])),
                ),
                Stmt::Return(Some(jsast::id("j"))),
            ],
        );
        let mut opt_fuse = orig_fuse.clone();
        run_fuse_decl(&mut opt_fuse);
        let opt_fuse_js = jsast::stmt_to_string(&opt_fuse);
        assert!(
            !opt_fuse_js.contains("$b:")
                && !opt_fuse_js.contains("h.$b")
                && opt_fuse_js.contains("if (t !== null)")
                && opt_fuse_js.contains("s = t.$v;"),
            "dead nullable ephemeral slot must elide completely to `if (t !== null) {{ s = t.$v; }}`:\n{opt_fuse_js}"
        );

        // 2. Positive (Cond ternary + reversed `if (h === null) { ... } else { ... }` polarity):
        let orig_tern = mk_fn(
            "tern_rev",
            &["arr", "i"],
            vec![
                jsast::lets(vec![
                    ("t".to_owned(), None),
                    ("h".to_owned(), None),
                    ("r".to_owned(), None),
                ]),
                jsast::assign_stmt(
                    AssignTarget::ident("t"),
                    jsast::index(jsast::id("arr"), jsast::id("i")),
                ),
                jsast::assign_stmt(
                    AssignTarget::ident("h"),
                    jsast::cond(
                        jsast::binary(BinOp::StrictNe, jsast::id("t"), Expr::Null),
                        jsast::object_of(vec![
                            (ptr::BUF, jsast::id("arr")),
                            (ptr::OFF, jsast::id("i")),
                        ]),
                        Expr::Null,
                    ),
                ),
                Stmt::If(
                    jsast::binary(BinOp::StrictEq, jsast::id("h"), Expr::Null),
                    vec![jsast::assign_stmt(
                        AssignTarget::ident("r"),
                        jsast::num(-1.0),
                    )],
                    Some(vec![jsast::assign_stmt(
                        AssignTarget::ident("r"),
                        jsast::member(slot_deref("h"), "val"),
                    )]),
                ),
                Stmt::Return(Some(jsast::id("r"))),
            ],
        );
        let mut opt_tern = orig_tern.clone();
        run_fuse_decl(&mut opt_tern);
        let opt_tern_js = jsast::stmt_to_string(&opt_tern);
        assert!(
            !opt_tern_js.contains("$b:")
                && opt_tern_js.contains("if (t === null)")
                && opt_tern_js.contains("r = t.val;"),
            "ternary + reversed-polarity nullable slot must elide cleanly:\n{opt_tern_js}"
        );

        // Node execution parity for Positive 1 and Positive 2:
        let orig_fuse_js = jsast::stmt_to_string(&orig_fuse)
            .replace("function try_fold_opt", "function orig_try_fold");
        let orig_tern_js = jsast::stmt_to_string(&orig_tern)
            .replace("function tern_rev", "function orig_tern_rev");
        let script = format!(
            r#"
{orig_fuse_js}
{opt_fuse_js}
{orig_tern_js}
{opt_tern_js}
const SN = {{ sent: 1 }};
const mkNode = (dom) => ({{ $v: {{ dom }} }});
for (const [buf, off, pos, end] of [
  [[mkNode("first")], 0, 0, 1],
  [[null, mkNode(SN), mkNode("hit"), mkNode("later")], 0, 0, 4],
  [[null, null, mkNode(SN)], 0, 0, 3],
  [[mkNode("pad"), null, mkNode(SN), mkNode("offhit")], 1, 0, 3],
  [[], 0, 0, 0],
]) {{
  const g1 = {{ pos, end, ptr: {{ $b: buf, $o: off }} }};
  const g2 = {{ pos, end, ptr: {{ $b: buf, $o: off }} }};
  const r1 = orig_try_fold(g1, SN);
  const r2 = try_fold_opt(g2, SN);
  if (r1 !== r2 || g1.pos !== g2.pos) {{
    throw new Error(`fuse mismatch: r=${{r1}}/${{r2}} pos=${{g1.pos}}/${{g2.pos}}`);
  }}
}}
for (const [arr, i] of [[[null, {{ val: 42 }}], 0], [[null, {{ val: 42 }}], 1]]) {{
  const r1 = orig_tern_rev(arr, i);
  const r2 = tern_rev(arr, i);
  if (r1 !== r2) throw new Error(`tern mismatch: ${{r1}} vs ${{r2}}`);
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
            "Node parity failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );

        // 3. Negatives (strictly fail-closed):
        let mk_neg_case = |extra_then: Vec<Stmt>, after_if: Vec<Stmt>| {
            let mut body = vec![
                jsast::lets(vec![
                    ("t".to_owned(), None),
                    ("h".to_owned(), None),
                    ("r".to_owned(), None),
                ]),
                jsast::assign_stmt(
                    AssignTarget::ident("t"),
                    jsast::index(jsast::id("arr"), jsast::id("i")),
                ),
                Stmt::If(
                    jsast::binary(BinOp::StrictEq, jsast::id("t"), Expr::Null),
                    vec![jsast::assign_stmt(AssignTarget::ident("h"), Expr::Null)],
                    Some(vec![jsast::assign_stmt(
                        AssignTarget::ident("h"),
                        jsast::object_of(vec![
                            (ptr::BUF, jsast::id("arr")),
                            (ptr::OFF, jsast::id("i")),
                        ]),
                    )]),
                ),
                Stmt::If(
                    jsast::binary(BinOp::StrictNe, jsast::id("h"), Expr::Null),
                    extra_then,
                    None,
                ),
            ];
            body.extend(after_if);
            body.push(Stmt::Return(Some(jsast::id("r"))));
            let mut d = mk_fn("neg", &["arr", "i", "other"], body);
            run_fuse_decl(&mut d);
            jsast::stmt_to_string(&d)
        };

        // 3a. Escaping `h` passed to call `sink(h)`
        let neg_esc = mk_neg_case(
            vec![
                jsast::expr_stmt(jsast::call(jsast::id("sink"), vec![jsast::id("h")])),
                jsast::assign_stmt(AssignTarget::ident("r"), slot_deref("h")),
            ],
            vec![],
        );
        assert!(
            neg_esc.contains("$b:"),
            "escaping `h` MUST fail closed:\n{neg_esc}"
        );

        // 3b. Mutating `h.$b[h.$o] = 99`
        let neg_mut = mk_neg_case(
            vec![
                jsast::assign_stmt(
                    AssignTarget::index(
                        jsast::member(jsast::id("h"), ptr::BUF),
                        jsast::member(jsast::id("h"), ptr::OFF),
                    ),
                    jsast::num(99.0),
                ),
                jsast::assign_stmt(AssignTarget::ident("r"), slot_deref("h")),
            ],
            vec![],
        );
        assert!(
            neg_mut.contains("$b:"),
            "mutating `h.$b[h.$o] = 99` MUST fail closed:\n{neg_mut}"
        );

        // 3c. `h` live after `if`
        let neg_live = mk_neg_case(
            vec![jsast::assign_stmt(
                AssignTarget::ident("r"),
                slot_deref("h"),
            )],
            vec![Stmt::Return(Some(jsast::id("h")))],
        );
        assert!(
            neg_live.contains("$b:"),
            "`h` live after `if` MUST fail closed:\n{neg_live}"
        );

        // 3d. Intervening call mutating heap before `h.$b[h.$o]` read
        let neg_heap = mk_neg_case(
            vec![
                jsast::expr_stmt(jsast::call(jsast::id("mutate"), vec![jsast::id("arr")])),
                jsast::assign_stmt(AssignTarget::ident("r"), slot_deref("h")),
            ],
            vec![],
        );
        assert!(
            neg_heap.contains("$b:"),
            "intervening heap call before `h.$b[h.$o]` MUST fail closed:\n{neg_heap}"
        );

        // 3e. Overwriting `t` before `h.$b[h.$o]` read
        let neg_t_clobber = mk_neg_case(
            vec![
                jsast::assign_stmt(AssignTarget::ident("t"), jsast::id("other")),
                jsast::assign_stmt(AssignTarget::ident("r"), slot_deref("h")),
            ],
            vec![],
        );
        assert!(
            neg_t_clobber.contains("$b:"),
            "writing `t` before `h.$b[h.$o]` MUST fail closed:\n{neg_t_clobber}"
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "verifies guarded hoisted aliases, non-aliasing named prop writes, Loc skipping, Node parity, and 6 fail-closed negatives"
    )]
    fn elides_nullable_elem_slot_with_guarded_aliases_named_prop_write_and_loc_in_node() {
        let mk_fn = |name: &str, params: &[&str], body: Vec<Stmt>| Stmt::FunctionDecl {
            name: name.to_owned(),
            params: params.iter().map(|s| (*s).to_owned()).collect(),
            body,
        };
        let run_fuse_decl = |decl: &mut Stmt| {
            let Stmt::FunctionDecl { params, body, .. } = decl else {
                panic!("expected FunctionDecl");
            };
            let (locals, _) = crate::lower::js::ast_util::collect_fn_locals(params, body);
            fuse_local_slot_offset_derefs(body, &locals);
        };
        let loc = |line: u32| {
            Stmt::Loc(jsast::Loc {
                file: std::sync::Arc::from("fuse.rs"),
                line,
                col: 1,
            })
        };

        // 1. Positive: `hoist_props` shape where `m = i.$b; n = i.$o;` sits INSIDE
        //    `if (p !== o) { ... }`, `f.pos = d` is sunk INSIDE `if (g !== null)` before
        //    `w = g.$b[g.$o]`, and `Stmt::Loc` markers interleave every statement.
        let orig_guarded = mk_fn(
            "try_fold_guarded",
            &["f", "sn"],
            vec![
                jsast::lets(vec![
                    ("p".to_owned(), None),
                    ("o".to_owned(), None),
                    ("d".to_owned(), None),
                    ("i".to_owned(), None),
                    ("m".to_owned(), None),
                    ("n".to_owned(), None),
                    ("t".to_owned(), None),
                    ("g".to_owned(), None),
                    ("w".to_owned(), None),
                    ("r".to_owned(), None),
                ]),
                jsast::assign_stmt(
                    AssignTarget::ident("o"),
                    jsast::member(jsast::id("f"), "end"),
                ),
                jsast::assign_stmt(
                    AssignTarget::ident("i"),
                    jsast::member(jsast::id("f"), "ptr"),
                ),
                Stmt::Labeled(
                    "out".to_owned(),
                    Box::new(Stmt::Block(vec![
                        Stmt::LoopForever(vec![
                            jsast::assign_stmt(
                                AssignTarget::ident("p"),
                                jsast::member(jsast::id("f"), "pos"),
                            ),
                            Stmt::If(
                                jsast::binary(BinOp::StrictNe, jsast::id("p"), jsast::id("o")),
                                vec![
                                    jsast::assign_stmt(
                                        AssignTarget::ident("d"),
                                        jsast::binary(
                                            BinOp::UShr,
                                            jsast::binary(
                                                BinOp::Add,
                                                jsast::id("p"),
                                                jsast::num(1.0),
                                            ),
                                            jsast::num(0.0),
                                        ),
                                    ),
                                    jsast::assign_stmt(
                                        AssignTarget::ident("m"),
                                        jsast::member(jsast::id("i"), ptr::BUF),
                                    ),
                                    jsast::assign_stmt(
                                        AssignTarget::ident("n"),
                                        jsast::member(jsast::id("i"), ptr::OFF),
                                    ),
                                    loc(10),
                                    jsast::assign_stmt(
                                        AssignTarget::ident("t"),
                                        jsast::index(
                                            jsast::id("m"),
                                            jsast::binary(
                                                BinOp::Add,
                                                jsast::id("n"),
                                                jsast::id("p"),
                                            ),
                                        ),
                                    ),
                                    loc(11),
                                    Stmt::If(
                                        jsast::binary(BinOp::StrictEq, jsast::id("t"), Expr::Null),
                                        vec![
                                            loc(12),
                                            jsast::assign_stmt(
                                                AssignTarget::ident("g"),
                                                Expr::Null,
                                            ),
                                        ],
                                        Some(vec![
                                            loc(13),
                                            jsast::assign_stmt(
                                                AssignTarget::ident("g"),
                                                jsast::cond(
                                                    jsast::binary(
                                                        BinOp::StrictEq,
                                                        jsast::id("p"),
                                                        jsast::num(0.0),
                                                    ),
                                                    jsast::id("i"),
                                                    jsast::object_of(vec![
                                                        (ptr::BUF, jsast::id("m")),
                                                        (
                                                            ptr::OFF,
                                                            jsast::binary(
                                                                BinOp::Add,
                                                                jsast::id("n"),
                                                                jsast::id("p"),
                                                            ),
                                                        ),
                                                    ]),
                                                ),
                                            ),
                                        ]),
                                    ),
                                    loc(14),
                                    Stmt::If(
                                        jsast::binary(BinOp::StrictNe, jsast::id("g"), Expr::Null),
                                        vec![
                                            loc(15),
                                            jsast::assign_stmt(
                                                AssignTarget::member(jsast::id("f"), "pos"),
                                                jsast::id("d"),
                                            ),
                                            jsast::assign_stmt(
                                                AssignTarget::ident("w"),
                                                slot_deref("g"),
                                            ),
                                            Stmt::If(
                                                jsast::binary(
                                                    BinOp::StrictNe,
                                                    jsast::member(jsast::id("w"), "dom"),
                                                    jsast::id("sn"),
                                                ),
                                                vec![
                                                    jsast::assign_stmt(
                                                        AssignTarget::ident("r"),
                                                        jsast::member(jsast::id("w"), "dom"),
                                                    ),
                                                    Stmt::Break(Some("out".to_owned())),
                                                ],
                                                None,
                                            ),
                                        ],
                                        Some(vec![jsast::assign_stmt(
                                            AssignTarget::member(jsast::id("f"), "pos"),
                                            jsast::id("d"),
                                        )]),
                                    ),
                                ],
                                Some(vec![Stmt::Break(None)]),
                            ),
                        ]),
                        jsast::assign_stmt(AssignTarget::ident("r"), jsast::id("sn")),
                    ])),
                ),
                Stmt::Return(Some(jsast::id("r"))),
            ],
        );
        let mut opt_guarded = orig_guarded.clone();
        run_fuse_decl(&mut opt_guarded);
        let opt_guarded_js = jsast::stmt_to_string(&opt_guarded);
        assert!(
            !opt_guarded_js.contains("$b:")
                && !opt_guarded_js.contains("g.$b")
                && opt_guarded_js.contains("if (t !== null)")
                && opt_guarded_js.contains("f.pos = d;")
                && opt_guarded_js.contains("w = t;"),
            "guarded hoisted aliases + sunk f.pos = d + Loc must elide nullable slot completely:\n{opt_guarded_js}"
        );

        // 2. Positive: outer guarded loop-level hoisted aliases `if (p !== o) { m = i.$b; n = i.$o; for (;;) { k = n + p; t = m[k]; ... } }`
        let orig_outer = mk_fn(
            "try_fold_outer_hoist",
            &["f", "sn"],
            vec![
                jsast::lets(vec![
                    ("p".to_owned(), None),
                    ("o".to_owned(), None),
                    ("d".to_owned(), None),
                    ("i".to_owned(), None),
                    ("m".to_owned(), None),
                    ("n".to_owned(), None),
                    ("k".to_owned(), None),
                    ("t".to_owned(), None),
                    ("g".to_owned(), None),
                    ("w".to_owned(), None),
                    ("r".to_owned(), None),
                ]),
                jsast::assign_stmt(
                    AssignTarget::ident("p"),
                    jsast::member(jsast::id("f"), "pos"),
                ),
                jsast::assign_stmt(
                    AssignTarget::ident("o"),
                    jsast::member(jsast::id("f"), "end"),
                ),
                jsast::assign_stmt(
                    AssignTarget::ident("i"),
                    jsast::member(jsast::id("f"), "ptr"),
                ),
                jsast::assign_stmt(AssignTarget::ident("r"), jsast::id("sn")),
                Stmt::If(
                    jsast::binary(BinOp::StrictNe, jsast::id("p"), jsast::id("o")),
                    vec![
                        jsast::assign_stmt(
                            AssignTarget::ident("m"),
                            jsast::member(jsast::id("i"), ptr::BUF),
                        ),
                        jsast::assign_stmt(
                            AssignTarget::ident("n"),
                            jsast::member(jsast::id("i"), ptr::OFF),
                        ),
                        Stmt::LoopForever(vec![
                            jsast::assign_stmt(
                                AssignTarget::ident("p"),
                                jsast::member(jsast::id("f"), "pos"),
                            ),
                            Stmt::If(
                                jsast::binary(BinOp::StrictEq, jsast::id("p"), jsast::id("o")),
                                vec![Stmt::Break(None)],
                                None,
                            ),
                            jsast::assign_stmt(
                                AssignTarget::ident("d"),
                                jsast::binary(
                                    BinOp::UShr,
                                    jsast::binary(BinOp::Add, jsast::id("p"), jsast::num(1.0)),
                                    jsast::num(0.0),
                                ),
                            ),
                            jsast::assign_stmt(
                                AssignTarget::ident("k"),
                                jsast::binary(BinOp::Add, jsast::id("n"), jsast::id("p")),
                            ),
                            loc(20),
                            jsast::assign_stmt(
                                AssignTarget::ident("t"),
                                jsast::index(jsast::id("m"), jsast::id("k")),
                            ),
                            Stmt::If(
                                jsast::binary(BinOp::StrictEq, jsast::id("t"), Expr::Null),
                                vec![jsast::assign_stmt(AssignTarget::ident("g"), Expr::Null)],
                                Some(vec![jsast::assign_stmt(
                                    AssignTarget::ident("g"),
                                    jsast::cond(
                                        jsast::binary(
                                            BinOp::StrictEq,
                                            jsast::id("p"),
                                            jsast::num(0.0),
                                        ),
                                        jsast::id("i"),
                                        jsast::object_of(vec![
                                            (ptr::BUF, jsast::id("m")),
                                            (ptr::OFF, jsast::id("k")),
                                        ]),
                                    ),
                                )]),
                            ),
                            Stmt::If(
                                jsast::binary(BinOp::StrictNe, jsast::id("g"), Expr::Null),
                                vec![
                                    jsast::assign_stmt(
                                        AssignTarget::member(jsast::id("f"), "pos"),
                                        jsast::id("d"),
                                    ),
                                    jsast::assign_stmt(AssignTarget::ident("w"), slot_deref("g")),
                                    Stmt::If(
                                        jsast::binary(
                                            BinOp::StrictNe,
                                            jsast::member(jsast::id("w"), "dom"),
                                            jsast::id("sn"),
                                        ),
                                        vec![
                                            jsast::assign_stmt(
                                                AssignTarget::ident("r"),
                                                jsast::member(jsast::id("w"), "dom"),
                                            ),
                                            Stmt::Break(None),
                                        ],
                                        None,
                                    ),
                                ],
                                Some(vec![jsast::assign_stmt(
                                    AssignTarget::member(jsast::id("f"), "pos"),
                                    jsast::id("d"),
                                )]),
                            ),
                        ]),
                    ],
                    None,
                ),
                Stmt::Return(Some(jsast::id("r"))),
            ],
        );
        let mut opt_outer = orig_outer.clone();
        run_fuse_decl(&mut opt_outer);
        let opt_outer_js = jsast::stmt_to_string(&opt_outer);
        assert!(
            !opt_outer_js.contains("$b:")
                && !opt_outer_js.contains("g.$b")
                && opt_outer_js.contains("if (t !== null)")
                && opt_outer_js.contains("w = t;"),
            "outer guarded hoisted aliases + k = n + p + sunk f.pos = d must elide nullable slot:\n{opt_outer_js}"
        );

        // Node execution parity for Positive 1 and Positive 2:
        let orig_guarded_js = jsast::stmt_to_string(&orig_guarded)
            .replace("function try_fold_guarded", "function orig_guarded");
        let orig_outer_js = jsast::stmt_to_string(&orig_outer)
            .replace("function try_fold_outer_hoist", "function orig_outer");
        let script = format!(
            r#"
{orig_guarded_js}
{opt_guarded_js}
{orig_outer_js}
{opt_outer_js}
const SN = {{ sent: 1 }};
const mk = (dom) => ({{ dom }});
for (const [buf, off, pos, end] of [
  [[mk("a")], 0, 0, 1],
  [[null, mk(SN), mk("hit"), mk("later")], 0, 0, 4],
  [[null, null, mk(SN)], 0, 0, 3],
  [[mk("pad"), null, mk(SN), mk("offhit")], 1, 0, 3],
  [[], 0, 0, 0],
]) {{
  for (const [fOrig, fOpt, label] of [
    [orig_guarded, try_fold_guarded, "guarded"],
    [orig_outer, try_fold_outer_hoist, "outer"],
  ]) {{
    const g1 = {{ pos, end, ptr: {{ $b: buf, $o: off }} }};
    const g2 = {{ pos, end, ptr: {{ $b: buf, $o: off }} }};
    const r1 = fOrig(g1, SN);
    const r2 = fOpt(g2, SN);
    if (r1 !== r2 || g1.pos !== g2.pos) {{
      throw new Error(`${{label}} mismatch: r=${{r1}}/${{r2}} pos=${{g1.pos}}/${{g2.pos}}`);
    }}
  }}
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
            "Node parity failed:\n{}",
            String::from_utf8_lossy(&out.stderr)
        );

        // 3. Fail-closed negatives:
        let mk_zero_guard_neg = |before_deref: Stmt| {
            let mut d = mk_fn(
                "neg",
                &["f", "i", "p", "other"],
                vec![
                    jsast::lets(vec![
                        ("m".to_owned(), None),
                        ("n".to_owned(), None),
                        ("t".to_owned(), None),
                        ("g".to_owned(), None),
                        ("w".to_owned(), None),
                    ]),
                    jsast::assign_stmt(
                        AssignTarget::ident("m"),
                        jsast::member(jsast::id("i"), ptr::BUF),
                    ),
                    jsast::assign_stmt(
                        AssignTarget::ident("n"),
                        jsast::member(jsast::id("i"), ptr::OFF),
                    ),
                    jsast::assign_stmt(
                        AssignTarget::ident("t"),
                        jsast::index(
                            jsast::id("m"),
                            jsast::binary(BinOp::Add, jsast::id("n"), jsast::id("p")),
                        ),
                    ),
                    Stmt::If(
                        jsast::binary(BinOp::StrictEq, jsast::id("t"), Expr::Null),
                        vec![jsast::assign_stmt(AssignTarget::ident("g"), Expr::Null)],
                        Some(vec![jsast::assign_stmt(
                            AssignTarget::ident("g"),
                            jsast::cond(
                                jsast::binary(BinOp::StrictEq, jsast::id("p"), jsast::num(0.0)),
                                jsast::id("i"),
                                jsast::object_of(vec![
                                    (ptr::BUF, jsast::id("m")),
                                    (
                                        ptr::OFF,
                                        jsast::binary(BinOp::Add, jsast::id("n"), jsast::id("p")),
                                    ),
                                ]),
                            ),
                        )]),
                    ),
                    Stmt::If(
                        jsast::binary(BinOp::StrictNe, jsast::id("g"), Expr::Null),
                        vec![
                            before_deref,
                            jsast::assign_stmt(AssignTarget::ident("w"), slot_deref("g")),
                        ],
                        None,
                    ),
                    Stmt::Return(Some(jsast::id("w"))),
                ],
            );
            run_fuse_decl(&mut d);
            jsast::stmt_to_string(&d)
        };

        // 3a. Writing `.length = 0` truncates array -> MUST fail closed!
        let neg_len = mk_zero_guard_neg(jsast::assign_stmt(
            AssignTarget::member(jsast::id("m"), "length"),
            jsast::num(0.0),
        ));
        assert!(
            neg_len.contains("$b:"),
            "writing `.length` before deref MUST fail closed:\n{neg_len}"
        );

        // 3b. Computed index write `f[p] = other` -> MUST fail closed!
        let neg_idx = mk_zero_guard_neg(jsast::assign_stmt(
            AssignTarget::index(jsast::id("f"), jsast::id("p")),
            jsast::id("other"),
        ));
        assert!(
            neg_idx.contains("$b:"),
            "computed index write `f[p] = ...` before deref MUST fail closed:\n{neg_idx}"
        );

        // 3c. Slot descriptor write `i.$b = other` -> MUST fail closed!
        let neg_slot_prop = mk_zero_guard_neg(jsast::assign_stmt(
            AssignTarget::member(jsast::id("i"), ptr::BUF),
            jsast::id("other"),
        ));
        assert!(
            neg_slot_prop.contains("$b:"),
            "writing `.$b` before deref MUST fail closed:\n{neg_slot_prop}"
        );

        // 3d. Mutating call inside RHS of named property write `f.pos = mutate()` -> MUST fail closed!
        let neg_rhs_call = mk_zero_guard_neg(jsast::assign_stmt(
            AssignTarget::member(jsast::id("f"), "pos"),
            jsast::call(jsast::id("mutate"), vec![jsast::id("m")]),
        ));
        assert!(
            neg_rhs_call.contains("$b:"),
            "call inside named prop write RHS MUST fail closed:\n{neg_rhs_call}"
        );

        // 3e. Plain `{ $b: obj, $o: k }` with opaque (non-numeric) key `k` + `obj.pos = 99` -> MUST fail closed!
        let mut neg_opaque = mk_fn(
            "neg_opaque_key",
            &["obj", "k"],
            vec![
                jsast::lets(vec![
                    ("t".to_owned(), None),
                    ("g".to_owned(), None),
                    ("w".to_owned(), None),
                ]),
                jsast::assign_stmt(
                    AssignTarget::ident("t"),
                    jsast::index(jsast::id("obj"), jsast::id("k")),
                ),
                Stmt::If(
                    jsast::binary(BinOp::StrictEq, jsast::id("t"), Expr::Null),
                    vec![jsast::assign_stmt(AssignTarget::ident("g"), Expr::Null)],
                    Some(vec![jsast::assign_stmt(
                        AssignTarget::ident("g"),
                        jsast::object_of(vec![
                            (ptr::BUF, jsast::id("obj")),
                            (ptr::OFF, jsast::id("k")),
                        ]),
                    )]),
                ),
                Stmt::If(
                    jsast::binary(BinOp::StrictNe, jsast::id("g"), Expr::Null),
                    vec![
                        jsast::assign_stmt(
                            AssignTarget::member(jsast::id("obj"), "pos"),
                            jsast::num(99.0),
                        ),
                        jsast::assign_stmt(AssignTarget::ident("w"), slot_deref("g")),
                    ],
                    None,
                ),
                Stmt::Return(Some(jsast::id("w"))),
            ],
        );
        run_fuse_decl(&mut neg_opaque);
        let neg_opaque_js = jsast::stmt_to_string(&neg_opaque);
        assert!(
            neg_opaque_js.contains("$b:"),
            "plain slot with opaque key `k` + `obj.pos = 99` MUST fail closed:\n{neg_opaque_js}"
        );

        // 3f. `t = t[k]` overwriting `buf` -> MUST fail closed!
        let mut neg_clobber_buf = mk_fn(
            "neg_clobber_buf",
            &["t", "k"],
            vec![
                jsast::lets(vec![("g".to_owned(), None), ("w".to_owned(), None)]),
                jsast::assign_stmt(
                    AssignTarget::ident("t"),
                    jsast::index(jsast::id("t"), jsast::id("k")),
                ),
                Stmt::If(
                    jsast::binary(BinOp::StrictEq, jsast::id("t"), Expr::Null),
                    vec![jsast::assign_stmt(AssignTarget::ident("g"), Expr::Null)],
                    Some(vec![jsast::assign_stmt(
                        AssignTarget::ident("g"),
                        jsast::object_of(vec![
                            (ptr::BUF, jsast::id("t")),
                            (ptr::OFF, jsast::id("k")),
                        ]),
                    )]),
                ),
                Stmt::If(
                    jsast::binary(BinOp::StrictNe, jsast::id("g"), Expr::Null),
                    vec![jsast::assign_stmt(
                        AssignTarget::ident("w"),
                        slot_deref("g"),
                    )],
                    None,
                ),
                Stmt::Return(Some(jsast::id("w"))),
            ],
        );
        run_fuse_decl(&mut neg_clobber_buf);
        let neg_clobber_buf_js = jsast::stmt_to_string(&neg_clobber_buf);
        assert!(
            neg_clobber_buf_js.contains("$b:"),
            "`t = t[k]` overwriting buf MUST fail closed:\n{neg_clobber_buf_js}"
        );
    }

    #[test]
    fn elides_nullable_slot_under_guarded_licm_and_fails_closed_across_outer_loop() {
        let mk_fn = |name: &str, params: &[&str], body: Vec<Stmt>| Stmt::FunctionDecl {
            name: name.to_owned(),
            params: params.iter().map(|s| (*s).to_owned()).collect(),
            body,
        };
        let run_fuse_decl = |decl: &mut Stmt| -> bool {
            let Stmt::FunctionDecl { params, body, .. } = decl else {
                panic!("expected FunctionDecl");
            };
            let (locals, _) = collect_fn_locals(params, body);
            fuse_local_slot_offset_derefs(body, &locals)
        };
        // 1. Positive: exact post-LICM `fuse::try_fold` shape with guarded `if (f.pos !== o)
        //    { m = i.$b; n = i.$o; }` where `m` is an uninitialized `let m;` with a single write
        //    outside any enclosing loop.
        let orig_fuse = mk_fn(
            "fuse_guarded_licm",
            &["h", "sn"],
            vec![
                jsast::lets(vec![
                    ("f".to_owned(), None),
                    ("o".to_owned(), None),
                    ("i".to_owned(), None),
                    ("m".to_owned(), None),
                    ("n".to_owned(), None),
                    ("d".to_owned(), None),
                    ("l".to_owned(), None),
                    ("x".to_owned(), None),
                    ("g".to_owned(), None),
                    ("w".to_owned(), None),
                    ("t".to_owned(), None),
                    ("j".to_owned(), None),
                ]),
                Stmt::Labeled(
                    "a".to_owned(),
                    Box::new(Stmt::Block(vec![
                        jsast::assign_stmt(
                            AssignTarget::ident("f"),
                            jsast::member(jsast::id("h"), "iter"),
                        ),
                        jsast::assign_stmt(
                            AssignTarget::ident("o"),
                            jsast::member(jsast::id("f"), "end"),
                        ),
                        jsast::assign_stmt(
                            AssignTarget::ident("i"),
                            jsast::member(jsast::id("f"), "ptr"),
                        ),
                        Stmt::If(
                            jsast::binary(
                                BinOp::StrictNe,
                                jsast::member(jsast::id("f"), "pos"),
                                jsast::id("o"),
                            ),
                            vec![
                                jsast::assign_stmt(
                                    AssignTarget::ident("m"),
                                    jsast::member(jsast::id("i"), ptr::BUF),
                                ),
                                jsast::assign_stmt(
                                    AssignTarget::ident("n"),
                                    jsast::member(jsast::id("i"), ptr::OFF),
                                ),
                            ],
                            None,
                        ),
                        jsast::assign_stmt(
                            AssignTarget::ident("d"),
                            jsast::member(jsast::id("f"), "pos"),
                        ),
                        Stmt::LoopForever(vec![
                            jsast::assign_stmt(AssignTarget::ident("l"), jsast::id("d")),
                            Stmt::If(
                                jsast::binary(BinOp::StrictEq, jsast::id("d"), jsast::id("o")),
                                vec![Stmt::Break(None)],
                                None,
                            ),
                            jsast::assign_stmt(
                                AssignTarget::ident("d"),
                                jsast::binary(
                                    BinOp::UShr,
                                    jsast::binary(BinOp::Add, jsast::id("d"), jsast::num(1.0)),
                                    jsast::num(0.0),
                                ),
                            ),
                            jsast::assign_stmt(
                                AssignTarget::ident("x"),
                                jsast::index(
                                    jsast::id("m"),
                                    jsast::binary(BinOp::Add, jsast::id("n"), jsast::id("l")),
                                ),
                            ),
                            Stmt::If(
                                jsast::binary(BinOp::StrictEq, jsast::id("x"), Expr::Null),
                                vec![jsast::assign_stmt(AssignTarget::ident("g"), Expr::Null)],
                                Some(vec![jsast::assign_stmt(
                                    AssignTarget::ident("g"),
                                    jsast::cond(
                                        jsast::binary(
                                            BinOp::StrictEq,
                                            jsast::id("l"),
                                            jsast::num(0.0),
                                        ),
                                        jsast::id("i"),
                                        jsast::object_of(vec![
                                            (ptr::BUF, jsast::id("m")),
                                            (
                                                ptr::OFF,
                                                jsast::binary(
                                                    BinOp::Add,
                                                    jsast::id("n"),
                                                    jsast::id("l"),
                                                ),
                                            ),
                                        ]),
                                    ),
                                )]),
                            ),
                            Stmt::If(
                                jsast::binary(BinOp::StrictNe, jsast::id("g"), Expr::Null),
                                vec![
                                    jsast::assign_stmt(
                                        AssignTarget::member(jsast::id("f"), "pos"),
                                        jsast::id("d"),
                                    ),
                                    jsast::assign_stmt(AssignTarget::ident("w"), slot_deref("g")),
                                    jsast::assign_stmt(
                                        AssignTarget::ident("t"),
                                        jsast::index(jsast::id("w"), jsast::string("dom")),
                                    ),
                                    Stmt::If(
                                        jsast::binary(
                                            BinOp::StrictNe,
                                            jsast::id("t"),
                                            jsast::id("sn"),
                                        ),
                                        vec![
                                            jsast::assign_stmt(
                                                AssignTarget::ident("j"),
                                                jsast::id("t"),
                                            ),
                                            jsast::assign_stmt(
                                                AssignTarget::member(jsast::id("f"), "pos"),
                                                jsast::id("d"),
                                            ),
                                            Stmt::Break(Some("a".to_owned())),
                                        ],
                                        None,
                                    ),
                                ],
                                None,
                            ),
                        ]),
                        jsast::assign_stmt(
                            AssignTarget::member(jsast::id("f"), "pos"),
                            jsast::id("d"),
                        ),
                        jsast::assign_stmt(AssignTarget::ident("j"), jsast::id("sn")),
                    ])),
                ),
                Stmt::Return(Some(jsast::id("j"))),
            ],
        );
        let mut opt_fuse = orig_fuse.clone();
        assert!(
            run_fuse_decl(&mut opt_fuse),
            "guarded LICM nullable slot must elide"
        );
        let opt_fuse_js = jsast::stmt_to_string(&opt_fuse);
        assert!(
            !opt_fuse_js.contains("$b:")
                && !opt_fuse_js.contains("g.$b")
                && opt_fuse_js.contains("if (x !== null)"),
            "expected guarded LICM slot `g` to be fully elided:\n{opt_fuse_js}"
        );

        // Node.js execution parity for `fuse_guarded_licm` (including null ptr when empty and
        // throwing TypeError identically when non-empty with null ptr).
        let orig_fuse_js = jsast::stmt_to_string(&orig_fuse).replace(
            "function fuse_guarded_licm",
            "function orig_fuse_guarded_licm",
        );
        let script = format!(
            r#"
{orig_fuse_js}
{opt_fuse_js}
const SN = {{ sent: 1 }};
for (const [ptr, pos, end] of [
  [null, 0, 0],
  [{{ $b: [{{ dom: "d0" }}], $o: 0 }}, 0, 1],
  [{{ $b: [null, {{ dom: SN }}, {{ dom: "d2" }}, {{ dom: "d3" }}], $o: 0 }}, 0, 4],
  [{{ $b: [null, {{ dom: SN }}, null], $o: 0 }}, 0, 3],
  [{{ $b: [{{ dom: "pad" }}, null, {{ dom: SN }}, {{ dom: "d3" }}], $o: 1 }}, 0, 3],
]) {{
  const h1 = {{ iter: {{ pos, end, ptr }} }};
  const h2 = {{ iter: {{ pos, end, ptr }} }};
  const r1 = orig_fuse_guarded_licm(h1, SN);
  const r2 = fuse_guarded_licm(h2, SN);
  if (r1 !== r2 || h1.iter.pos !== h2.iter.pos) {{
    throw new Error(`mismatch: r=${{r1}}/${{r2}} pos=${{h1.iter.pos}}/${{h2.iter.pos}}`);
  }}
}}
for (const fn of [orig_fuse_guarded_licm, fuse_guarded_licm]) {{
  let threw = false;
  try {{ fn({{ iter: {{ pos: 0, end: 1, ptr: null }} }}, SN); }} catch (e) {{ threw = e instanceof TypeError; }}
  if (!threw) throw new Error("expected TypeError on non-empty null ptr");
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
            "Node parity failed for guarded LICM nullable slot:\n{}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    #[test]
    fn guarded_licm_nullable_slot_fails_closed_on_outer_loop_or_param() {
        let mk_fn = |name: &str, params: &[&str], body: Vec<Stmt>| Stmt::FunctionDecl {
            name: name.to_owned(),
            params: params.iter().map(|s| (*s).to_owned()).collect(),
            body,
        };
        let run_fuse_decl = |decl: &mut Stmt| -> bool {
            let Stmt::FunctionDecl { params, body, .. } = decl else {
                panic!("expected FunctionDecl");
            };
            let (locals, _) = collect_fn_locals(params, body);
            fuse_local_slot_offset_derefs(body, &locals)
        };

        // 1. Fail-closed negative: outer loop mutates `i = get_i(k)` with `if (k === 0) { m = i.$b;
        //    n = i.$o; }`: iter-1 can reuse iter-0's `m` while `i` is `undefined` (so `l === 0 ? i`
        //    would throw on `i.$b` in original!). MUST NOT elide!
        let mut outer_loop_neg = mk_fn(
            "outer_loop_stale_m_neg",
            &["get_i"],
            vec![
                jsast::lets(vec![
                    ("k".to_owned(), Some(jsast::num(0.0))),
                    ("i".to_owned(), None),
                    ("m".to_owned(), None),
                    ("n".to_owned(), None),
                    ("x".to_owned(), None),
                    ("g".to_owned(), None),
                    ("w".to_owned(), None),
                    ("l".to_owned(), Some(jsast::num(0.0))),
                ]),
                Stmt::While(
                    jsast::binary(BinOp::Lt, jsast::id("k"), jsast::num(2.0)),
                    vec![
                        jsast::assign_stmt(
                            AssignTarget::ident("i"),
                            jsast::call(jsast::id("get_i"), vec![jsast::id("k")]),
                        ),
                        Stmt::If(
                            jsast::binary(BinOp::StrictEq, jsast::id("k"), jsast::num(0.0)),
                            vec![
                                jsast::assign_stmt(
                                    AssignTarget::ident("m"),
                                    jsast::member(jsast::id("i"), ptr::BUF),
                                ),
                                jsast::assign_stmt(
                                    AssignTarget::ident("n"),
                                    jsast::member(jsast::id("i"), ptr::OFF),
                                ),
                            ],
                            None,
                        ),
                        jsast::assign_stmt(
                            AssignTarget::ident("x"),
                            jsast::index(
                                jsast::id("m"),
                                jsast::binary(BinOp::Add, jsast::id("n"), jsast::id("l")),
                            ),
                        ),
                        Stmt::If(
                            jsast::binary(BinOp::StrictEq, jsast::id("x"), Expr::Null),
                            vec![jsast::assign_stmt(AssignTarget::ident("g"), Expr::Null)],
                            Some(vec![jsast::assign_stmt(
                                AssignTarget::ident("g"),
                                jsast::cond(
                                    jsast::binary(BinOp::StrictEq, jsast::id("l"), jsast::num(0.0)),
                                    jsast::id("i"),
                                    jsast::object_of(vec![
                                        (ptr::BUF, jsast::id("m")),
                                        (
                                            ptr::OFF,
                                            jsast::binary(
                                                BinOp::Add,
                                                jsast::id("n"),
                                                jsast::id("l"),
                                            ),
                                        ),
                                    ]),
                                ),
                            )]),
                        ),
                        Stmt::If(
                            jsast::binary(BinOp::StrictNe, jsast::id("g"), Expr::Null),
                            vec![jsast::assign_stmt(
                                AssignTarget::ident("w"),
                                slot_deref("g"),
                            )],
                            None,
                        ),
                        jsast::assign_stmt(
                            AssignTarget::ident("k"),
                            jsast::binary(BinOp::Add, jsast::id("k"), jsast::num(1.0)),
                        ),
                    ],
                ),
                Stmt::Return(Some(jsast::id("w"))),
            ],
        );
        let outer_loop_orig_js = jsast::stmt_to_string(&outer_loop_neg);
        run_fuse_decl(&mut outer_loop_neg);
        let outer_loop_after_js = jsast::stmt_to_string(&outer_loop_neg);
        assert!(
            outer_loop_after_js.contains("$b:") && outer_loop_after_js == outer_loop_orig_js,
            "outer-loop stale `m` with reassigned `i` MUST fail closed:\n{outer_loop_after_js}"
        );

        // 3. Fail-closed negative: `m` is a parameter (may already be non-undefined before guarded
        //    `if`), so `m[n + l]` does NOT prove `i` is non-null!
        let mut param_m_neg = mk_fn(
            "param_m_neg",
            &["cond", "i", "m", "n", "l"],
            vec![
                jsast::lets(vec![
                    ("x".to_owned(), None),
                    ("g".to_owned(), None),
                    ("w".to_owned(), None),
                ]),
                Stmt::If(
                    jsast::id("cond"),
                    vec![
                        jsast::assign_stmt(
                            AssignTarget::ident("m"),
                            jsast::member(jsast::id("i"), ptr::BUF),
                        ),
                        jsast::assign_stmt(
                            AssignTarget::ident("n"),
                            jsast::member(jsast::id("i"), ptr::OFF),
                        ),
                    ],
                    None,
                ),
                jsast::assign_stmt(
                    AssignTarget::ident("x"),
                    jsast::index(
                        jsast::id("m"),
                        jsast::binary(BinOp::Add, jsast::id("n"), jsast::id("l")),
                    ),
                ),
                Stmt::If(
                    jsast::binary(BinOp::StrictEq, jsast::id("x"), Expr::Null),
                    vec![jsast::assign_stmt(AssignTarget::ident("g"), Expr::Null)],
                    Some(vec![jsast::assign_stmt(
                        AssignTarget::ident("g"),
                        jsast::cond(
                            jsast::binary(BinOp::StrictEq, jsast::id("l"), jsast::num(0.0)),
                            jsast::id("i"),
                            jsast::object_of(vec![
                                (ptr::BUF, jsast::id("m")),
                                (
                                    ptr::OFF,
                                    jsast::binary(BinOp::Add, jsast::id("n"), jsast::id("l")),
                                ),
                            ]),
                        ),
                    )]),
                ),
                Stmt::If(
                    jsast::binary(BinOp::StrictNe, jsast::id("g"), Expr::Null),
                    vec![jsast::assign_stmt(
                        AssignTarget::ident("w"),
                        slot_deref("g"),
                    )],
                    None,
                ),
                Stmt::Return(Some(jsast::id("w"))),
            ],
        );
        run_fuse_decl(&mut param_m_neg);
        let param_m_js = jsast::stmt_to_string(&param_m_neg);
        assert!(
            param_m_js.contains("$b:"),
            "parameter `m` (not uninit local) MUST fail closed:\n{param_m_js}"
        );
    }

    #[test]
    fn elides_cross_branch_nullable_elem_slot_and_fails_closed() {
        let mk_fn = |name: &str, params: &[&str], body: Vec<Stmt>| Stmt::FunctionDecl {
            name: name.to_owned(),
            params: params.iter().map(|s| (*s).to_owned()).collect(),
            body,
        };
        let mk_cross_branch = |name: &str,
                               between_stmt: Option<Stmt>,
                               second_arm_tail: Option<Stmt>,
                               after_a_stmt: Option<Stmt>| {
            let mut a_body = vec![
                Stmt::If(
                    jsast::binary(BinOp::StrictEq, jsast::id("z"), jsast::num(1.0)),
                    vec![Stmt::If(
                        jsast::binary(BinOp::StrictNe, jsast::id("e"), Expr::Null),
                        vec![
                            jsast::assign_stmt(AssignTarget::ident("e"), slot_deref("e")),
                            jsast::assign_stmt(
                                AssignTarget::ident("e"),
                                jsast::index(jsast::id("e"), jsast::string("original")),
                            ),
                            Stmt::If(
                                jsast::binary(BinOp::StrictNe, jsast::id("e"), Expr::Null),
                                vec![
                                    jsast::assign_stmt(AssignTarget::ident("res"), jsast::id("e")),
                                    Stmt::Break(Some("a".to_owned())),
                                ],
                                None,
                            ),
                        ],
                        None,
                    )],
                    None,
                ),
                jsast::assign_stmt(AssignTarget::ident("res"), jsast::num(-1.0)),
            ];
            if let Some(extra) = second_arm_tail {
                a_body.push(extra);
            }
            let mut body = vec![
                jsast::lets(vec![
                    ("q".to_owned(), None),
                    ("m".to_owned(), None),
                    ("e".to_owned(), None),
                    ("g".to_owned(), None),
                    ("res".to_owned(), None),
                ]),
                jsast::assign_stmt(
                    AssignTarget::ident("q"),
                    jsast::member(jsast::id("c"), ptr::BUF),
                ),
                jsast::assign_stmt(
                    AssignTarget::ident("m"),
                    jsast::member(jsast::id("c"), ptr::OFF),
                ),
                Stmt::If(
                    jsast::binary(BinOp::StrictEq, jsast::id("z"), jsast::num(0.0)),
                    vec![jsast::assign_stmt(AssignTarget::ident("e"), Expr::Null)],
                    Some(vec![
                        Stmt::If(
                            jsast::unary(
                                UnOp::Not,
                                jsast::binary(BinOp::Lt, jsast::id("h"), jsast::id("y")),
                            ),
                            vec![Stmt::Throw(jsast::string("oob"))],
                            None,
                        ),
                        jsast::assign_stmt(
                            AssignTarget::ident("e"),
                            jsast::index(
                                jsast::id("q"),
                                jsast::binary(BinOp::Add, jsast::id("m"), jsast::id("h")),
                            ),
                        ),
                        Stmt::If(
                            jsast::binary(BinOp::StrictEq, jsast::id("e"), Expr::Null),
                            vec![jsast::assign_stmt(AssignTarget::ident("e"), Expr::Null)],
                            Some(vec![jsast::assign_stmt(
                                AssignTarget::ident("e"),
                                jsast::object_of(vec![
                                    (ptr::BUF, jsast::id("q")),
                                    (
                                        ptr::OFF,
                                        jsast::binary(BinOp::Add, jsast::id("m"), jsast::id("h")),
                                    ),
                                ]),
                            )]),
                        ),
                    ]),
                ),
                Stmt::If(
                    jsast::binary(BinOp::StrictNe, jsast::id("e"), Expr::Null),
                    vec![
                        jsast::assign_stmt(AssignTarget::ident("g"), slot_deref("e")),
                        jsast::assign_stmt(
                            AssignTarget::index(jsast::id("g"), jsast::string("matched")),
                            Expr::Bool(true),
                        ),
                    ],
                    None,
                ),
            ];
            if let Some(mid) = between_stmt {
                body.push(mid);
            }
            body.push(Stmt::Labeled("a".to_owned(), Box::new(Stmt::Block(a_body))));
            if let Some(after) = after_a_stmt {
                body.push(after);
            }
            body.push(Stmt::Return(Some(jsast::id("res"))));
            mk_fn(name, &["c", "z", "h", "y"], body)
        };

        let slices = HashSet::from(["c".to_owned()]);
        let run_with_slices = |decl: &mut Stmt| -> bool {
            let Stmt::FunctionDecl { params, body, .. } = decl else {
                panic!("expected FunctionDecl");
            };
            let (local_names, _) = collect_fn_locals(params, body);
            fuse_local_slot_offset_derefs_with_slices(body, &local_names, &slices)
        };

        // 1. Positive: exact `construct_new_children` cross-branch pattern elides `{ $b: q, $o: m + h }`.
        let orig = mk_cross_branch("cross_branch_pos", None, None, None);
        let mut opt = orig.clone();
        assert!(
            run_with_slices(&mut opt),
            "cross-branch nullable elem slot must elide"
        );
        let opt_js = jsast::stmt_to_string(&opt);
        assert!(
            !opt_js.contains("$b:") && !opt_js.contains("e.$b"),
            "expected cross-branch slot allocation to be fully eliminated:\n{opt_js}"
        );

        // 2. Fail-closed negative: `e` is read after a partial overwrite (`return e` after `a:`).
        let mut neg_live = mk_cross_branch(
            "neg_live_after",
            None,
            None,
            Some(jsast::assign_stmt(
                AssignTarget::ident("res"),
                jsast::id("e"),
            )),
        );
        run_with_slices(&mut neg_live);
        let neg_live_js = jsast::stmt_to_string(&neg_live);
        assert!(
            neg_live_js.contains("$b:"),
            "reading `e` after partial overwrite MUST fail closed:\n{neg_live_js}"
        );

        // 3. Fail-closed negative: intervening array element write `q[m + h] = null` between derefs.
        let mut neg_write = mk_cross_branch(
            "neg_elem_write",
            Some(jsast::assign_stmt(
                AssignTarget::index(
                    jsast::id("q"),
                    jsast::binary(BinOp::Add, jsast::id("m"), jsast::id("h")),
                ),
                Expr::Null,
            )),
            None,
            None,
        );
        run_with_slices(&mut neg_write);
        let neg_write_js = jsast::stmt_to_string(&neg_write);
        assert!(
            neg_write_js.contains("$b:"),
            "intervening `q[m + h] = null` write before second deref MUST fail closed:\n{neg_write_js}"
        );

        // 4. Fail-closed negative: `NaN`-prefixed named prop write `g["NaNfoo"] = true` (could
        //    alias `NaN + "foo"`!).
        let mut neg_nan_prop = mk_cross_branch(
            "neg_nan_prop",
            Some(jsast::assign_stmt(
                AssignTarget::index(jsast::id("q"), jsast::string("NaNfoo")),
                Expr::Bool(true),
            )),
            None,
            None,
        );
        run_with_slices(&mut neg_nan_prop);
        let neg_nan_js = jsast::stmt_to_string(&neg_nan_prop);
        assert!(
            neg_nan_js.contains("$b:"),
            "`NaN`-prefixed string prop write MUST fail closed:\n{neg_nan_js}"
        );

        // 5. Node.js execution parity across all branches + adversarial string `h`.
        let orig_js = jsast::stmt_to_string(&orig).replace(
            "function cross_branch_pos",
            "function orig_cross_branch_pos",
        );
        let script = format!(
            r#"
{orig_js}
{opt_js}
for (const [z, h, arr, off] of [
  [0, 0, [{{ matched: false, original: 7 }}], 0],
  [1, 0, [null], 0],
  [1, 0, [{{ matched: false, original: null }}], 0],
  [1, 1, [null, {{ matched: false, original: 42 }}], 0],
  [1, 0, [{{ matched: false, original: 1 }}, {{ matched: false, original: 99 }}], 1],
  [2, 0, [{{ matched: false, original: 55 }}], 0],
]) {{
  const b1 = arr.map(v => v ? {{ ...v }} : null);
  const b2 = arr.map(v => v ? {{ ...v }} : null);
  const r1 = orig_cross_branch_pos({{ $b: b1, $o: off }}, z, h, arr.length);
  const r2 = cross_branch_pos({{ $b: b2, $o: off }}, z, h, arr.length);
  if (r1 !== r2 || JSON.stringify(b1) !== JSON.stringify(b2)) {{
    throw new Error(`cross-branch mismatch: r=${{r1}}/${{r2}} b1=${{JSON.stringify(b1)}} b2=${{JSON.stringify(b2)}}`);
  }}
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
            "Node parity failed for cross-branch nullable elem slot:\n{}",
            String::from_utf8_lossy(&out.stderr)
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
        let proven = collect_proven_number_locals(&body, &locals, &rw, &HashSet::new());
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
