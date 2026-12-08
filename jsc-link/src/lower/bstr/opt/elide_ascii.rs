//! Intraprocedural ASCII-provenance elision passes for `js-str=bytes`:
//!
//! 1. **ASCII-in elision (`__rt.bstr_in`)**: elides `__rt.bstr_in(X)` when a local (or one live
//!    range of a reused local) is only inspected via ASCII-invariant predicates (`===`/`!==`
//!    against ASCII constants, `switch` with ASCII cases, `.startsWith`/`.endsWith`/`.includes`
//!    with ASCII needles, `.charCodeAt(0)` against ASCII bounds, `.length ===/!==/> 0`, or
//!    `typeof x === "..."`).
//! 2. **Known-ASCII elision (`__rt.bstr_out` / `__rt.bstr_in` / `__rt._bstr_is_ascii*` /
//!    `__rt.bstr_to_{lower,upper}case`)**: proves local scalar strings and non-escaping native
//!    `{ s, cap }` `String` objects contain only ASCII bytes (`0..128`), rewrites calls on them,
//!    and returns the proven `KnownAscii` scalar local set for `elide_sub`.

use std::collections::{BTreeMap, BTreeSet};
use std::ops::ControlFlow;

use jsc_runtime::rt_helper::ShimHelper;

use crate::jsast::{
    self, try_walk_assign_target, try_walk_expr, walk_assign_target, walk_expr, walk_expr_mut,
    walk_stmt, walk_stmt_mut, ArgOrElem, AssignTarget, BinOp, CompoundOp, Expr, Stmt, TryVisit,
    UnOp, Visit, VisitMut,
};

use super::super::super::js::ast_util::{
    exact_int_lit, ident_member, visit_local_writes_stmts_with, LocalWrite, WriteScanMode,
};
use super::{
    collect_written_locals, is_ascii_str_lit, is_const_ascii_expr,
    match_ascii_charcode0_or_emptiness_recv, match_simple_binding, rt_shim_member, unwrap_rt_unary,
    FnScope,
};

/// Runs both ASCII-in and Known-ASCII-out elision passes using a shared [`FnScope`], returning the
/// set of scalar local variable names proven `KnownAscii` for downstream `elide_sub`.
pub(super) fn elide_ascii_passes(
    body: &mut Vec<Stmt>,
    scope: &FnScope,
    ascii_statics: &BTreeSet<String>,
) -> (BTreeSet<String>, bool) {
    let mut changed = false;
    if !scope.locals.is_empty() {
        changed |= elide_bstr_in(body, scope, ascii_statics);
    }
    let (known_ascii, out_changed) = elide_bstr_out(body, scope);
    (known_ascii, changed | out_changed)
}

#[cfg(test)]
pub(in crate::lower::bstr) fn elide_ascii_only_bstr_in(body: &mut Vec<Stmt>) {
    let empty = BTreeSet::new();
    elide_ascii_only_bstr_in_with_statics(body, &[], &empty);
}

#[cfg(test)]
pub(in crate::lower::bstr) fn elide_ascii_only_bstr_in_with_statics(
    body: &mut Vec<Stmt>,
    params: &[String],
    ascii_statics: &BTreeSet<String>,
) {
    let scope = FnScope::scan(params, body);
    if !scope.locals.is_empty() {
        let _ = elide_bstr_in(body, &scope, ascii_statics);
    }
}

#[cfg(test)]
pub(in crate::lower::bstr) fn elide_known_ascii_bstr_out(body: &mut [Stmt]) -> BTreeSet<String> {
    let scope = FnScope::scan(&[], body);
    elide_bstr_out(body, &scope).0
}

// =================================================================================================
// Part 1: ASCII-only `__rt.bstr_in` elision (whole-function + flow-sensitive live-range)
// =================================================================================================

struct AsciiInCtx<'a> {
    scope: &'a FnScope,
    const_ascii: BTreeSet<String>,
    ascii_statics: &'a BTreeSet<String>,
}

impl AsciiInCtx<'_> {
    fn is_ascii(&self, expr: &Expr, flow: &BTreeSet<String>) -> bool {
        is_const_ascii_expr(expr, self.ascii_statics, &self.scope.shadowed)
            || matches!(expr, Expr::Ident(n) if self.const_ascii.contains(n) || flow.contains(n))
    }

    fn update_flow(&self, flow: &mut BTreeSet<String>, name: &str, rhs: &Expr) {
        if self.scope.locals.contains(name) && !self.scope.captured.contains(name) {
            if self.is_ascii(rhs, flow) {
                flow.insert(name.to_owned());
            } else {
                flow.remove(name);
            }
        }
    }

    fn is_safe_ascii_read(
        &self,
        expr: &Expr,
        flow: &BTreeSet<String>,
        is_target: impl Fn(&str) -> bool,
    ) -> bool {
        match expr {
            Expr::Binary(op, l, r) => {
                if matches!(op, BinOp::StrictEq | BinOp::StrictNe) {
                    let is_typeof_target = |e: &Expr| {
                        matches!(
                            e,
                            Expr::Unary(UnOp::TypeOf, inner)
                                if matches!(inner.as_ref(), Expr::Ident(n) if is_target(n))
                        )
                    };
                    if (is_typeof_target(l) && matches!(r.as_ref(), Expr::Str(_)))
                        || (is_typeof_target(r) && matches!(l.as_ref(), Expr::Str(_)))
                        || (matches!(l.as_ref(), Expr::Ident(n) if is_target(n))
                            && self.is_ascii(r, flow))
                        || (matches!(r.as_ref(), Expr::Ident(n) if is_target(n))
                            && self.is_ascii(l, flow))
                    {
                        return true;
                    }
                }
                matches!(
                    match_ascii_charcode0_or_emptiness_recv(*op, l, r),
                    Some(Expr::Ident(n)) if is_target(n)
                )
            }
            Expr::Call(callee, args) if matches!(args.as_slice(), [ArgOrElem::Value(arg)] if self.is_ascii(arg, flow)) =>
            {
                matches!(
                    callee.as_ref(),
                    Expr::Member(obj, m)
                        if matches!(m.as_str(), "startsWith" | "endsWith" | "includes")
                            && matches!(obj.as_ref(), Expr::Ident(n) if is_target(n))
                )
            }
            _ => false,
        }
    }

    /// Checks whether `expr` only reads `target` in ASCII-safe contexts, without overwriting
    /// `target` or capturing it in a closure / raw JS fragment.
    fn expr_reads_safe(&self, expr: &Expr, target: &str, flow: &BTreeSet<String>) -> bool {
        struct SafeReadCheck<'a> {
            ctx: &'a AsciiInCtx<'a>,
            target: &'a str,
            flow: &'a BTreeSet<String>,
        }
        impl TryVisit for SafeReadCheck<'_> {
            type Break = ();
            fn visit_assign_target(&mut self, target: &AssignTarget) -> ControlFlow<()> {
                if matches!(target, AssignTarget::Ident(n) if n == self.target) {
                    return ControlFlow::Break(());
                }
                try_walk_assign_target(self, target)
            }
            fn visit_expr(&mut self, expr: &Expr) -> ControlFlow<()> {
                if self
                    .ctx
                    .is_safe_ascii_read(expr, self.flow, |n| n == self.target)
                {
                    return ControlFlow::Continue(());
                }
                match expr {
                    Expr::Ident(n) if n == self.target => ControlFlow::Break(()),
                    Expr::Assign(lhs, _) | Expr::CompoundAssign(_, lhs, _) if matches!(lhs, AssignTarget::Ident(n) if n == self.target) => {
                        ControlFlow::Break(())
                    }
                    Expr::Arrow(_, _) | Expr::Raw(_) => ControlFlow::Break(()),
                    _ => try_walk_expr(self, expr),
                }
            }
        }
        SafeReadCheck {
            ctx: self,
            target,
            flow,
        }
        .visit_expr(expr)
        .is_continue()
    }
}

fn collect_const_ascii_locals(
    stmts: &[Stmt],
    scope: &FnScope,
    ascii_statics: &BTreeSet<String>,
) -> BTreeSet<String> {
    let mut writes: BTreeMap<String, (usize, bool)> = BTreeMap::new();
    let res = visit_local_writes_stmts_with(stmts, WriteScanMode::ALL, |name, kind, ctx| {
        if !scope.locals.contains(name) || !ctx.scope.targets_outer() {
            return;
        }
        match kind {
            LocalWrite::LetUninit => {}
            LocalWrite::LetInit(rhs) | LocalWrite::ConstInit(rhs) | LocalWrite::Assign(rhs) => {
                let entry = writes.entry(name.to_owned()).or_insert((0, true));
                entry.0 += 1;
                if ctx.scope.in_closure()
                    || !is_const_ascii_expr(rhs, ascii_statics, &scope.shadowed)
                {
                    entry.1 = false;
                }
            }
            LocalWrite::CompoundAssign | LocalWrite::CatchBinding | LocalWrite::FunctionDecl => {
                writes.insert(name.to_owned(), (2, false));
            }
        }
    });
    if res.has_raw {
        return BTreeSet::new();
    }
    writes
        .into_iter()
        .filter(|(_, (count, ok))| *count == 1 && *ok)
        .map(|(n, _)| n)
        .collect()
}

fn kill_written(flow: &mut BTreeSet<String>, stmts: &[Stmt]) {
    let mut written = BTreeSet::new();
    collect_written_locals(stmts, &mut written);
    flow.retain(|k| !written.contains(k));
}

#[derive(Default)]
struct BstrInInfo {
    bstr_in_writes: usize,
    copy_from: Vec<String>,
    bad: bool,
}

struct AsciiInScan<'a> {
    ctx: &'a AsciiInCtx<'a>,
    empty_flow: BTreeSet<String>,
    in_closure: bool,
    info: BTreeMap<String, BstrInInfo>,
}

impl AsciiInScan<'_> {
    fn mark_bad_target(&mut self, target: &AssignTarget) {
        let prev = self.in_closure;
        self.in_closure = true;
        self.visit_assign_target(target);
        self.in_closure = prev;
    }

    fn scan_write_arm(&mut self, lhs: &str, arm: &Expr) {
        if let Some(arg) = unwrap_rt_unary(arm, ShimHelper::BstrIn) {
            self.info.entry(lhs.to_owned()).or_default().bstr_in_writes += 1;
            if !matches!(arg, Expr::Ident(n) if n == lhs) {
                self.visit_expr(arg);
            }
        } else if let Expr::Ident(src) = arm {
            if self.ctx.scope.locals.contains(src) && !self.ctx.is_ascii(arm, &self.empty_flow) {
                self.info
                    .entry(lhs.to_owned())
                    .or_default()
                    .copy_from
                    .push(src.clone());
            }
        }
    }

    fn handle_local_write(&mut self, name: &str, rhs: &Expr) {
        let is_safe_arm = |e: &Expr| {
            unwrap_rt_unary(e, ShimHelper::BstrIn).is_some()
                || self.ctx.is_ascii(e, &self.empty_flow)
                || matches!(e, Expr::Ident(s) if self.ctx.scope.locals.contains(s))
        };
        if is_safe_arm(rhs) {
            self.scan_write_arm(name, rhs);
        } else if let Expr::Cond(cond, t, f) = rhs {
            if is_safe_arm(t) && is_safe_arm(f) {
                self.visit_expr(cond);
                self.scan_write_arm(name, t);
                self.scan_write_arm(name, f);
                return;
            }
            self.info.entry(name.to_owned()).or_default().bad = true;
            self.visit_expr(rhs);
        } else {
            self.info.entry(name.to_owned()).or_default().bad = true;
            self.visit_expr(rhs);
        }
    }
}

impl Visit for AsciiInScan<'_> {
    fn visit_stmt(&mut self, stmt: &Stmt) {
        match stmt {
            Stmt::Let(n, Some(init)) | Stmt::Const(n, init)
                if !self.in_closure && self.ctx.scope.locals.contains(n) =>
            {
                self.handle_local_write(n, init);
            }
            Stmt::Lets(decls) => {
                for (n, init) in decls {
                    if let Some(init) = init {
                        if !self.in_closure && self.ctx.scope.locals.contains(n) {
                            self.handle_local_write(n, init);
                        } else {
                            self.visit_expr(init);
                        }
                    }
                }
            }
            Stmt::Switch(d, cases) => {
                let all_ascii = cases
                    .iter()
                    .all(|c| c.tests().all(|t| self.ctx.is_ascii(t, &self.empty_flow)));
                let safe_disc = !self.in_closure
                    && all_ascii
                    && matches!(d, Expr::Ident(n) if self.ctx.scope.locals.contains(n));
                if !safe_disc {
                    self.visit_expr(d);
                }
                for c in cases {
                    if !safe_disc {
                        for t in c.tests() {
                            self.visit_expr(t);
                        }
                    }
                    self.visit_stmts(c.body());
                }
            }
            Stmt::TryCatch {
                body,
                binding,
                handler,
            } => {
                if self.ctx.scope.locals.contains(binding) {
                    self.info.entry(binding.clone()).or_default().bad = true;
                }
                self.visit_stmts(body);
                self.visit_stmts(handler);
            }
            Stmt::FunctionDecl { body, .. } => {
                let prev = self.in_closure;
                self.in_closure = true;
                self.visit_stmts(body);
                self.in_closure = prev;
            }
            _ => walk_stmt(self, stmt),
        }
    }

    fn visit_assign_target(&mut self, target: &AssignTarget) {
        if let AssignTarget::Ident(n) = target {
            if self.ctx.scope.locals.contains(n) {
                self.info.entry(n.clone()).or_default().bad = true;
            }
        }
        walk_assign_target(self, target);
    }

    fn visit_expr(&mut self, expr: &Expr) {
        if !self.in_closure
            && self.ctx.is_safe_ascii_read(expr, &self.empty_flow, |n| {
                self.ctx.scope.locals.contains(n)
            })
        {
            return;
        }
        match expr {
            Expr::Ident(n) if self.ctx.scope.locals.contains(n) => {
                self.info.entry(n.clone()).or_default().bad = true;
            }
            Expr::Assign(lhs, rhs) if !self.in_closure => {
                if let AssignTarget::Ident(n) = lhs {
                    if self.ctx.scope.locals.contains(n) {
                        self.handle_local_write(n, rhs);
                        return;
                    }
                }
                self.mark_bad_target(lhs);
                self.visit_expr(rhs);
            }
            Expr::CompoundAssign(_, l, r) if !self.in_closure => {
                self.mark_bad_target(l);
                self.visit_expr(r);
            }
            Expr::Arrow(_, _) => {
                let prev = self.in_closure;
                self.in_closure = true;
                walk_expr(self, expr);
                self.in_closure = prev;
            }
            _ => walk_expr(self, expr),
        }
    }
}

fn unwrap_bstr_in_rhs(rhs: &mut Expr) -> bool {
    if let Some(arg) = unwrap_rt_unary(rhs, ShimHelper::BstrIn).cloned() {
        *rhs = arg;
        return true;
    }
    let mut changed = false;
    if let Expr::Cond(_, t, f) = rhs {
        if let Some(arg) = unwrap_rt_unary(t, ShimHelper::BstrIn).cloned() {
            **t = arg;
            changed = true;
        }
        if let Some(arg) = unwrap_rt_unary(f, ShimHelper::BstrIn).cloned() {
            **f = arg;
            changed = true;
        }
    }
    changed
}

struct AsciiInRewriter<'a> {
    elided: &'a BTreeSet<String>,
    changed: bool,
}

impl VisitMut for AsciiInRewriter<'_> {
    fn visit_stmt_mut(&mut self, stmt: &mut Stmt) {
        match stmt {
            Stmt::Let(n, Some(init)) | Stmt::Const(n, init) if self.elided.contains(n) => {
                self.changed |= unwrap_bstr_in_rhs(init);
                self.visit_expr_mut(init);
            }
            Stmt::Lets(decls) => {
                for (n, init) in decls {
                    if let Some(init) = init {
                        if self.elided.contains(n) {
                            self.changed |= unwrap_bstr_in_rhs(init);
                        }
                        self.visit_expr_mut(init);
                    }
                }
            }
            Stmt::FunctionDecl { .. } => {}
            _ => walk_stmt_mut(self, stmt),
        }
    }

    fn visit_expr_mut(&mut self, e: &mut Expr) {
        match e {
            Expr::Assign(lhs, rhs) => {
                if let AssignTarget::Ident(n) = lhs {
                    if self.elided.contains(n) {
                        self.changed |= unwrap_bstr_in_rhs(rhs);
                        self.visit_expr_mut(rhs);
                        return;
                    }
                }
                self.visit_assign_target_mut(lhs);
                self.visit_expr_mut(rhs);
            }
            Expr::Arrow(_, _) => {}
            _ => walk_expr_mut(self, e),
        }
    }
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum TailOutcome {
    /// Every reachable path overwrites `target` before any unsafe read or terminates.
    Killed,
    /// All observed reads of `target` are ASCII-safe; `target` may remain live on fallthrough.
    SafeLiveOut,
    /// An unsafe read, closure/try-catch escape, or unsupported control-flow exit was encountered.
    Unsafe,
}

fn check_tail_stmts(
    ctx: &AsciiInCtx<'_>,
    target: &str,
    stmts: &[Stmt],
    flow: &mut BTreeSet<String>,
    allow_break_label: Option<&str>,
) -> TailOutcome {
    let check_binding =
        |name: &str, rhs: &Expr, flow: &mut BTreeSet<String>| -> Option<TailOutcome> {
            if !ctx.expr_reads_safe(rhs, target, flow) {
                return Some(TailOutcome::Unsafe);
            }
            if name == target {
                return Some(TailOutcome::Killed);
            }
            ctx.update_flow(flow, name, rhs);
            None
        };

    for stmt in stmts {
        if let Some((name, _, rhs)) = match_simple_binding(stmt) {
            if let Some(out) = check_binding(name, rhs, flow) {
                return out;
            }
            continue;
        }
        match stmt {
            Stmt::Return(None) => return TailOutcome::Killed,
            Stmt::Return(Some(expr)) | Stmt::Throw(expr) => {
                return if ctx.expr_reads_safe(expr, target, flow) {
                    TailOutcome::Killed
                } else {
                    TailOutcome::Unsafe
                };
            }
            Stmt::Break(lbl) => {
                return if allow_break_label.is_some() && lbl.as_deref() == allow_break_label {
                    TailOutcome::SafeLiveOut
                } else {
                    TailOutcome::Unsafe
                };
            }
            Stmt::Continue(_) => return TailOutcome::Unsafe,
            Stmt::ExprStmt(expr) => {
                if !ctx.expr_reads_safe(expr, target, flow) {
                    return TailOutcome::Unsafe;
                }
            }
            Stmt::Let(_, None) | Stmt::Comment(_) | Stmt::Loc(_) => {}
            Stmt::Lets(decls) => {
                for (n, init) in decls {
                    if let Some(init) = init {
                        if let Some(out) = check_binding(n, init, flow) {
                            return out;
                        }
                    }
                }
            }
            Stmt::If(test, then_b, else_b) => {
                if !ctx.expr_reads_safe(test, target, flow) {
                    return TailOutcome::Unsafe;
                }
                let mut flow_then = flow.clone();
                let out_then =
                    check_tail_stmts(ctx, target, then_b, &mut flow_then, allow_break_label);
                if out_then == TailOutcome::Unsafe {
                    return TailOutcome::Unsafe;
                }
                let mut flow_else = flow.clone();
                let out_else = match else_b {
                    Some(eb) => {
                        check_tail_stmts(ctx, target, eb, &mut flow_else, allow_break_label)
                    }
                    None => TailOutcome::SafeLiveOut,
                };
                match (out_then, out_else) {
                    (_, TailOutcome::Unsafe) => return TailOutcome::Unsafe,
                    (TailOutcome::Killed, TailOutcome::Killed) => return TailOutcome::Killed,
                    (TailOutcome::Killed, TailOutcome::SafeLiveOut) => *flow = flow_else,
                    (TailOutcome::SafeLiveOut, TailOutcome::Killed) => *flow = flow_then,
                    _ => {
                        flow_then.retain(|k| flow_else.contains(k));
                        *flow = flow_then;
                    }
                }
            }
            Stmt::Switch(disc, cases) => {
                let all_ascii = cases
                    .iter()
                    .all(|c| c.tests().all(|t| ctx.is_ascii(t, flow)));
                if !((all_ascii && matches!(disc, Expr::Ident(n) if n == target))
                    || ctx.expr_reads_safe(disc, target, flow))
                {
                    return TailOutcome::Unsafe;
                }
                let mut base_flow = flow.clone();
                for c in cases {
                    kill_written(&mut base_flow, c.body());
                }
                let mut all_killed = cases.iter().any(jsast::SwitchCase::is_default);
                for (idx, c) in cases.iter().enumerate() {
                    if c.body().is_empty() && idx + 1 < cases.len() {
                        continue;
                    }
                    if !all_ascii
                        && !c
                            .tests()
                            .all(|t| ctx.expr_reads_safe(t, target, &base_flow))
                    {
                        return TailOutcome::Unsafe;
                    }
                    let mut case_flow = base_flow.clone();
                    match check_tail_stmts(ctx, target, c.body(), &mut case_flow, None) {
                        TailOutcome::Unsafe => return TailOutcome::Unsafe,
                        TailOutcome::Killed => {}
                        TailOutcome::SafeLiveOut => all_killed = false,
                    }
                }
                *flow = base_flow;
                if all_killed {
                    return TailOutcome::Killed;
                }
            }
            Stmt::Labeled(lbl, inner) => {
                let slice = std::slice::from_ref(inner.as_ref());
                let outcome =
                    check_tail_stmts(ctx, target, slice, &mut flow.clone(), Some(lbl.as_str()));
                if outcome == TailOutcome::Unsafe {
                    return TailOutcome::Unsafe;
                }
                kill_written(flow, slice);
                if outcome == TailOutcome::Killed {
                    return TailOutcome::Killed;
                }
            }
            Stmt::Block(inner) => {
                let outcome =
                    check_tail_stmts(ctx, target, inner, &mut flow.clone(), allow_break_label);
                if outcome == TailOutcome::Unsafe {
                    return TailOutcome::Unsafe;
                }
                kill_written(flow, inner);
                if outcome == TailOutcome::Killed {
                    return TailOutcome::Killed;
                }
            }
            _ => return TailOutcome::Unsafe,
        }
    }
    TailOutcome::SafeLiveOut
}

fn elide_live_range_bstr_in_block(
    stmts: &mut Vec<Stmt>,
    ctx: &AsciiInCtx<'_>,
    in_loop: bool,
    outer_tail_safe: bool,
    changed: &mut bool,
) {
    let mut flow = BTreeSet::new();
    let mut i = 0;
    while i < stmts.len() {
        let mut elide_action: Option<Option<Expr>> = None;
        if let Some((target, is_decl, rhs)) = match_simple_binding(&stmts[i]) {
            if ctx.scope.locals.contains(target) && !ctx.scope.captured.contains(target) {
                if let Some(arg) = unwrap_rt_unary(rhs, ShimHelper::BstrIn) {
                    let mut tail_flow = flow.clone();
                    tail_flow.remove(target);
                    let safe = match check_tail_stmts(
                        ctx,
                        target,
                        &stmts[i + 1..],
                        &mut tail_flow,
                        None,
                    ) {
                        TailOutcome::Killed => true,
                        TailOutcome::SafeLiveOut => !in_loop && outer_tail_safe,
                        TailOutcome::Unsafe => false,
                    };
                    if safe {
                        let drop_self = !is_decl && matches!(arg, Expr::Ident(a) if a == target);
                        elide_action = Some((!drop_self).then(|| arg.clone()));
                    }
                }
            }
        }
        if let Some(replacement) = elide_action {
            *changed = true;
            match replacement {
                None => {
                    stmts.remove(i);
                    continue;
                }
                Some(arg) => match &mut stmts[i] {
                    Stmt::ExprStmt(Expr::Assign(_, rhs)) => **rhs = arg,
                    Stmt::Const(_, rhs) | Stmt::Let(_, Some(rhs)) => *rhs = arg,
                    _ => {}
                },
            }
        }
        let next_outer_safe = outer_tail_safe && i + 1 == stmts.len();
        if let Some((n, _, rhs)) = match_simple_binding(&stmts[i]) {
            ctx.update_flow(&mut flow, n, rhs);
            i += 1;
            continue;
        }
        kill_written(&mut flow, std::slice::from_ref(&stmts[i]));
        match &mut stmts[i] {
            Stmt::If(_, then_b, else_b) => {
                elide_live_range_bstr_in_block(then_b, ctx, in_loop, next_outer_safe, changed);
                if let Some(eb) = else_b {
                    elide_live_range_bstr_in_block(eb, ctx, in_loop, next_outer_safe, changed);
                }
            }
            Stmt::Block(inner) => {
                elide_live_range_bstr_in_block(inner, ctx, in_loop, next_outer_safe, changed);
            }
            Stmt::Labeled(_, inner) => match inner.as_mut() {
                Stmt::Block(block) => {
                    elide_live_range_bstr_in_block(block, ctx, in_loop, next_outer_safe, changed);
                }
                Stmt::While(_, body) | Stmt::LoopForever(body) => {
                    elide_live_range_bstr_in_block(body, ctx, true, false, changed);
                }
                _ => {}
            },
            Stmt::While(_, body) | Stmt::LoopForever(body) => {
                elide_live_range_bstr_in_block(body, ctx, true, false, changed);
            }
            Stmt::Switch(_, cases) => {
                for c in cases.iter_mut() {
                    elide_live_range_bstr_in_block(c.body_mut(), ctx, in_loop, false, changed);
                }
            }
            _ => {}
        }
        i += 1;
    }
}

fn elide_bstr_in(body: &mut Vec<Stmt>, scope: &FnScope, ascii_statics: &BTreeSet<String>) -> bool {
    let ctx = AsciiInCtx {
        scope,
        const_ascii: collect_const_ascii_locals(body, scope, ascii_statics),
        ascii_statics,
    };
    let mut scan = AsciiInScan {
        ctx: &ctx,
        empty_flow: BTreeSet::new(),
        in_closure: false,
        info: BTreeMap::new(),
    };
    scan.visit_stmts(body);
    let mut info = scan.info;
    // Propagate `bad` backwards across `dst = src` copy edges.
    while {
        let mut changed = false;
        let bad_sources: Vec<String> = info
            .values()
            .filter(|v| v.bad)
            .flat_map(|v| v.copy_from.iter().cloned())
            .collect();
        for src in bad_sources {
            let entry = info.entry(src).or_default();
            if !entry.bad {
                entry.bad = true;
                changed = true;
            }
        }
        changed
    } {}
    let elided: BTreeSet<String> = info
        .into_iter()
        .filter(|(_, v)| !v.bad && v.bstr_in_writes >= 1)
        .map(|(k, _)| k)
        .collect();
    let mut changed = false;
    if !elided.is_empty() {
        let mut rewriter = AsciiInRewriter {
            elided: &elided,
            changed: false,
        };
        rewriter.visit_stmts_mut(body);
        changed |= rewriter.changed;
    }
    elide_live_range_bstr_in_block(body, &ctx, false, true, &mut changed);
    changed
}

// =================================================================================================
// Part 2: Known-ASCII provenance (`__rt.bstr_out` / `_bstr_is_ascii*` / `bstr_to_*case`)
// =================================================================================================

const SCALAR: usize = 0;
const OBJ: usize = 1;

#[derive(Default)]
struct AsciiTrackInfo {
    /// Plain writes (`x = rhs`, `o = { s: init, cap }`, or `o.s = rhs`) that can ground.
    plain_writes: Vec<Expr>,
    /// Compound append writes (`x += rhs` or `o.s += rhs`) that cannot ground alone.
    append_writes: Vec<Expr>,
    bad: bool,
}

impl AsciiTrackInfo {
    fn all_writes_ascii(&self, known: &[BTreeSet<String>; 2]) -> bool {
        self.plain_writes
            .iter()
            .all(|e| is_known_ascii_expr(e, known, 0))
            && self
                .append_writes
                .iter()
                .all(|e| is_known_ascii_expr(e, known, 0) || is_numeric_or_bool(e, 0))
    }

    fn has_grounded_plain_write(&self, grounded: &[BTreeSet<String>; 2]) -> bool {
        self.plain_writes
            .iter()
            .any(|e| is_known_ascii_expr(e, grounded, 0))
    }
}

fn int_range(e: &Expr, depth: u8) -> Option<(i64, i64)> {
    if depth > 6 {
        return None;
    }
    if let Some(v) = exact_int_lit(e) {
        return Some((v, v));
    }
    match e {
        Expr::Binary(BinOp::BitAnd, l, r) => {
            match (int_range(l, depth + 1), int_range(r, depth + 1)) {
                (Some((a, b)), Some((c, d)))
                    if a >= 0 && c >= 0 && b <= 0x7fff_ffff && d <= 0x7fff_ffff =>
                {
                    Some((0, b.min(d)))
                }
                (_, Some((c, d))) if c >= 0 && d <= 0x7fff_ffff => Some((0, d)),
                (Some((a, b)), _) if a >= 0 && b <= 0x7fff_ffff => Some((0, b)),
                _ => None,
            }
        }
        Expr::Binary(BinOp::UShr, l, r) => {
            let (k, k2) = int_range(r, depth + 1)?;
            let (lo, hi) = int_range(l, depth + 1)?;
            (k == k2 && (0..=31).contains(&k) && lo >= 0 && hi <= 0xffff_ffff)
                .then_some((lo >> k, hi >> k))
        }
        Expr::Binary(BinOp::Add, l, r) => {
            let (a, b) = int_range(l, depth + 1)?;
            let (c, d) = int_range(r, depth + 1)?;
            Some((a.checked_add(c)?, b.checked_add(d)?))
        }
        Expr::Binary(BinOp::Rem, l, r) => {
            let (m, m2) = int_range(r, depth + 1)?;
            if m != m2 || m < 1 {
                return None;
            }
            if int_range(l, depth + 1).is_some_and(|(lo, _)| lo >= 0) {
                Some((0, m - 1))
            } else {
                Some((-m, m))
            }
        }
        Expr::Cond(_, t, f) => {
            let (a, b) = int_range(t, depth + 1)?;
            let (c, d) = int_range(f, depth + 1)?;
            Some((a.min(c), b.max(d)))
        }
        _ => None,
    }
}

fn is_numeric_or_bool(e: &Expr, depth: u8) -> bool {
    if depth > 6 {
        return false;
    }
    match e {
        Expr::Num(_) | Expr::Bool(_) | Expr::BigInt(_) => true,
        Expr::Unary(UnOp::Neg | UnOp::Pos | UnOp::Not | UnOp::BitNot, _) => true,
        Expr::Binary(BinOp::Add | BinOp::And | BinOp::Or, l, r) => {
            is_numeric_or_bool(l, depth + 1) && is_numeric_or_bool(r, depth + 1)
        }
        Expr::Binary(..) => true,
        Expr::Call(callee, _) => match callee.as_ref() {
            Expr::Ident(n) => n == "Number",
            Expr::Member(obj, _) => matches!(obj.as_ref(), Expr::Ident(n) if n == "Math"),
            _ => false,
        },
        Expr::Cond(_, t, f) => is_numeric_or_bool(t, depth + 1) && is_numeric_or_bool(f, depth + 1),
        _ => false,
    }
}

fn is_known_ascii_expr(e: &Expr, known: &[BTreeSet<String>; 2], depth: u8) -> bool {
    if depth > 10 {
        return false;
    }
    match e {
        Expr::Str(_) => is_ascii_str_lit(e),
        Expr::Ident(n) => known[SCALAR].contains(n),
        Expr::Member(_, prop) if prop == "s" => {
            ident_member(e, "s").is_some_and(|n| known[OBJ].contains(n))
        }
        Expr::Member(obj, prop) if prop == "text" => matches!(
            obj.as_ref(),
            Expr::Call(callee, _)
                if matches!(
                    rt_shim_member(callee),
                    Some(ShimHelper::NativeF64ToString | ShimHelper::NativeF32ToString)
                )
        ),
        Expr::Binary(BinOp::Add, l, r) => {
            let la = is_known_ascii_expr(l, known, depth + 1);
            let ra = is_known_ascii_expr(r, known, depth + 1);
            (la && (ra || is_numeric_or_bool(r, 0))) || (ra && is_numeric_or_bool(l, 0))
        }
        Expr::Cond(_, t, f) => {
            is_known_ascii_expr(t, known, depth + 1) && is_known_ascii_expr(f, known, depth + 1)
        }
        Expr::Seq(items) => items
            .last()
            .is_some_and(|last| is_known_ascii_expr(last, known, depth + 1)),
        Expr::Call(callee, args) => is_known_ascii_call(callee, args, known, depth),
        _ => false,
    }
}

fn is_known_ascii_call(
    callee: &Expr,
    args: &[ArgOrElem],
    known: &[BTreeSet<String>; 2],
    depth: u8,
) -> bool {
    if let Some(helper) = rt_shim_member(callee) {
        return match helper {
            ShimHelper::FmtIntDec | ShimHelper::FmtIntHex | ShimHelper::FmtFloatFixed => true,
            ShimHelper::BstrOut
            | ShimHelper::BstrIn
            | ShimHelper::BstrSlice
            | ShimHelper::BstrSub
            | ShimHelper::BstrSubFrom
            | ShimHelper::BstrSubTo
            | ShimHelper::BstrTrim
            | ShimHelper::BstrTrimStart
            | ShimHelper::BstrTrimEnd
            | ShimHelper::BstrToLowercase
            | ShimHelper::BstrToUppercase => args
                .first()
                .and_then(ArgOrElem::as_value)
                .is_some_and(|a| is_known_ascii_expr(a, known, depth + 1)),
            _ => false,
        };
    }
    match callee {
        Expr::Ident(n) if n == "String" => match args {
            [ArgOrElem::Value(arg)] => {
                is_numeric_or_bool(arg, 0) || is_known_ascii_expr(arg, known, depth + 1)
            }
            _ => false,
        },
        Expr::Member(obj, method) => match (obj.as_ref(), method.as_str()) {
            (Expr::Ident(n), "fromCharCode") if n == "String" => args.iter().all(|a| {
                a.as_value()
                    .is_some_and(|e| int_range(e, 0).is_some_and(|(lo, hi)| lo >= 0 && hi <= 127))
            }),
            (recv, "toString")
                if args.is_empty()
                    || matches!(args, [ArgOrElem::Value(a)] if is_numeric_or_bool(a, 0)) =>
            {
                is_numeric_or_bool(recv, 0) || is_known_ascii_expr(recv, known, depth + 1)
            }
            (
                recv,
                "slice" | "substring" | "repeat" | "toLowerCase" | "toUpperCase" | "trim"
                | "trimStart" | "trimEnd",
            ) => is_known_ascii_expr(recv, known, depth + 1),
            _ => false,
        },
        _ => false,
    }
}

fn match_nstr_obj_init(e: &Expr) -> Option<&Expr> {
    let Expr::Object(entries) = e else {
        return None;
    };
    if entries.len() != 2 {
        return None;
    }
    let s_val = entries.iter().find(|(k, _)| k == "s").map(|(_, v)| v)?;
    entries.iter().any(|(k, _)| k == "cap").then_some(s_val)
}

struct AsciiOutCollector<'a> {
    locals: &'a BTreeSet<String>,
    infos: [BTreeMap<String, AsciiTrackInfo>; 2],
}

impl AsciiOutCollector<'_> {
    fn record_init(&mut self, n: &str, init: &Expr) {
        if self.locals.contains(n) {
            self.infos[SCALAR]
                .entry(n.to_owned())
                .or_default()
                .plain_writes
                .push(init.clone());
            if let Some(s_init) = match_nstr_obj_init(init) {
                self.infos[OBJ]
                    .entry(n.to_owned())
                    .or_default()
                    .plain_writes
                    .push(s_init.clone());
            } else {
                self.infos[OBJ].entry(n.to_owned()).or_default().bad = true;
            }
        }
    }

    fn record_obj_member_assign(
        &mut self,
        lhs: &AssignTarget,
        rhs: &Expr,
        op: Option<CompoundOp>,
    ) -> bool {
        let AssignTarget::Member(obj, prop) = lhs else {
            return false;
        };
        let Expr::Ident(n) = obj.as_ref() else {
            return false;
        };
        if !self.locals.contains(n) {
            return false;
        }
        if prop == "s" {
            let entry = self.infos[OBJ].entry(n.clone()).or_default();
            match op {
                None => entry.plain_writes.push(rhs.clone()),
                Some(CompoundOp::Add) => entry.append_writes.push(rhs.clone()),
                Some(_) => entry.bad = true,
            }
            self.visit_expr(rhs);
            return true;
        }
        if prop == "cap" {
            self.visit_expr(rhs);
            return true;
        }
        false
    }
}

impl Visit for AsciiOutCollector<'_> {
    fn visit_stmt(&mut self, stmt: &Stmt) {
        match stmt {
            Stmt::Let(n, Some(init)) | Stmt::Const(n, init) => {
                self.record_init(n, init);
                self.visit_expr(init);
            }
            Stmt::Lets(decls) => {
                for (n, init) in decls {
                    if let Some(init) = init {
                        self.record_init(n, init);
                        self.visit_expr(init);
                    }
                }
            }
            Stmt::TryCatch {
                body,
                binding,
                handler,
            } => {
                if self.locals.contains(binding) {
                    self.infos[SCALAR].entry(binding.clone()).or_default().bad = true;
                    self.infos[OBJ].entry(binding.clone()).or_default().bad = true;
                }
                self.visit_stmts(body);
                self.visit_stmts(handler);
            }
            Stmt::FunctionDecl { .. } => {}
            _ => walk_stmt(self, stmt),
        }
    }

    fn visit_expr(&mut self, e: &Expr) {
        match e {
            Expr::Ident(n) if self.locals.contains(n) => {
                // Standalone read of `o` (not `o.s`/`o.cap`/`nstr_reserve(o, ...)`) escapes `o`.
                self.infos[OBJ].entry(n.clone()).or_default().bad = true;
            }
            _ if ident_member(e, "s")
                .or_else(|| ident_member(e, "cap"))
                .is_some_and(|n| self.locals.contains(n)) => {}
            Expr::Assign(lhs, rhs) => {
                if let AssignTarget::Ident(n) = lhs {
                    if self.locals.contains(n) {
                        self.record_init(n, rhs);
                        self.visit_expr(rhs);
                        return;
                    }
                }
                if !self.record_obj_member_assign(lhs, rhs, None) {
                    self.visit_assign_target(lhs);
                    self.visit_expr(rhs);
                }
            }
            Expr::CompoundAssign(op, lhs, rhs) => {
                if let AssignTarget::Ident(n) = lhs {
                    if self.locals.contains(n) {
                        self.infos[OBJ].entry(n.clone()).or_default().bad = true;
                        let entry = self.infos[SCALAR].entry(n.clone()).or_default();
                        if *op == CompoundOp::Add {
                            entry.append_writes.push((**rhs).clone());
                        } else {
                            entry.bad = true;
                        }
                        self.visit_expr(rhs);
                        return;
                    }
                }
                if !self.record_obj_member_assign(lhs, rhs, Some(*op)) {
                    self.visit_assign_target(lhs);
                    self.visit_expr(rhs);
                }
            }
            Expr::Call(callee, args)
                if rt_shim_member(callee) == Some(ShimHelper::NstrReserve)
                    && matches!(
                        args.as_slice(),
                        [ArgOrElem::Value(Expr::Ident(n)), ArgOrElem::Value(_)]
                            if self.locals.contains(n)
                    ) =>
            {
                self.visit_expr(args[1].expr());
            }
            // Closure captures (including `Arrow` expr/block) are already marked `bad` via `scope.captured`.
            Expr::Arrow(_, _) => {}
            _ => walk_expr(self, e),
        }
    }
}

fn solve_known_ascii(infos: &[BTreeMap<String, AsciiTrackInfo>; 2]) -> [BTreeSet<String>; 2] {
    // Phase A: Greatest fixpoint — shrink optimistic sets until every write is proven pure ASCII.
    let mut known: [BTreeSet<String>; 2] = std::array::from_fn(|k| {
        infos[k]
            .iter()
            .filter(|(_, info)| !info.bad && !info.plain_writes.is_empty())
            .map(|(n, _)| n.clone())
            .collect()
    });
    while {
        let mut changed = false;
        for k in [SCALAR, OBJ] {
            let bad: Vec<String> = known[k]
                .iter()
                .filter(|n| !infos[k][*n].all_writes_ascii(&known))
                .cloned()
                .collect();
            for n in bad {
                changed |= known[k].remove(&n);
            }
        }
        changed
    } {}

    // Phase B: Least fixpoint for groundedness so ungrounded self-cycles cannot claim KnownAscii.
    let mut grounded: [BTreeSet<String>; 2] = Default::default();
    while {
        let mut changed = false;
        for k in [SCALAR, OBJ] {
            let newly_grounded: Vec<String> = known[k]
                .iter()
                .filter(|n| {
                    !grounded[k].contains(*n) && infos[k][*n].has_grounded_plain_write(&grounded)
                })
                .cloned()
                .collect();
            for n in newly_grounded {
                changed |= grounded[k].insert(n);
            }
        }
        changed
    } {}
    grounded
}

struct AsciiOutRewriter<'a> {
    known: &'a [BTreeSet<String>; 2],
    changed: bool,
}

impl VisitMut for AsciiOutRewriter<'_> {
    fn visit_stmt_mut(&mut self, stmt: &mut Stmt) {
        if !matches!(stmt, Stmt::FunctionDecl { .. }) {
            walk_stmt_mut(self, stmt);
        }
    }

    fn visit_expr_mut(&mut self, expr: &mut Expr) {
        if matches!(expr, Expr::Arrow(_, _)) {
            return;
        }
        walk_expr_mut(self, expr);
        let Expr::Call(callee, args) = expr else {
            return;
        };
        let Some(helper) = rt_shim_member(callee) else {
            return;
        };
        if args
            .first()
            .and_then(ArgOrElem::as_value)
            .is_none_or(|a| !is_known_ascii_expr(a, self.known, 0))
        {
            return;
        }
        match (helper, args.as_slice()) {
            (ShimHelper::BstrOut | ShimHelper::BstrIn, [ArgOrElem::Value(_)]) => {
                *expr = args
                    .pop()
                    .and_then(ArgOrElem::into_value)
                    .expect("one value argument");
                self.changed = true;
            }
            (ShimHelper::BstrIsAscii, [ArgOrElem::Value(_)])
            | (
                ShimHelper::BstrIsAsciiRange,
                [ArgOrElem::Value(_), ArgOrElem::Value(_), ArgOrElem::Value(_)],
            ) => {
                let mut seq: Vec<Expr> = args
                    .drain(..)
                    .filter_map(ArgOrElem::into_value)
                    .filter(|a| !jsast::is_droppable(a))
                    .collect();
                *expr = if seq.is_empty() {
                    Expr::Bool(true)
                } else {
                    seq.push(Expr::Bool(true));
                    Expr::Seq(seq)
                };
                self.changed = true;
            }
            (ShimHelper::BstrToLowercase, [ArgOrElem::Value(_)]) => {
                *expr = jsast::method_call(
                    args.pop()
                        .and_then(ArgOrElem::into_value)
                        .expect("one value argument"),
                    "toLowerCase",
                    vec![],
                );
                self.changed = true;
            }
            (ShimHelper::BstrToUppercase, [ArgOrElem::Value(_)]) => {
                *expr = jsast::method_call(
                    args.pop()
                        .and_then(ArgOrElem::into_value)
                        .expect("one value argument"),
                    "toUpperCase",
                    vec![],
                );
                self.changed = true;
            }
            _ => {}
        }
    }
}

fn elide_bstr_out(body: &mut [Stmt], scope: &FnScope) -> (BTreeSet<String>, bool) {
    let mut collector = AsciiOutCollector {
        locals: &scope.locals,
        infos: Default::default(),
    };
    collector.visit_stmts(body);
    let mut infos = collector.infos;
    for c in &scope.captured {
        infos[SCALAR].entry(c.clone()).or_default().bad = true;
        infos[OBJ].entry(c.clone()).or_default().bad = true;
    }
    let grounded = solve_known_ascii(&infos);
    let mut rewriter = AsciiOutRewriter {
        known: &grounded,
        changed: false,
    };
    rewriter.visit_stmts_mut(body);
    let changed = rewriter.changed;
    let [scalars, _] = grounded;
    (scalars, changed)
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use super::super::super::HostStrExpr;
    use super::elide_ascii_only_bstr_in_with_statics;
    use crate::jsast::{self, BinOp, Stmt};

    fn render(stmts: &[Stmt]) -> String {
        jsast::program_to_string(stmts)
    }

    fn bstr_in(expr: crate::jsast::Expr) -> crate::jsast::Expr {
        HostStrExpr::from_host(expr).encode_to_bytes().into_expr()
    }

    #[test]
    fn elides_bstr_in_across_reused_ascii_temp_and_self_reassignment() {
        let mut statics = BTreeSet::new();
        statics.insert("$H".to_owned());
        statics.insert("$O".to_owned());

        let mut body = vec![
            Stmt::Lets(vec![
                ("c".to_owned(), None),
                ("d".to_owned(), None),
                ("e".to_owned(), None),
            ]),
            jsast::assign_stmt(
                jsast::AssignTarget::ident("c"),
                jsast::member(jsast::id("a"), "type"),
            ),
            jsast::assign_stmt(
                jsast::AssignTarget::ident("e"),
                jsast::binary(
                    BinOp::StrictEq,
                    jsast::unary(jsast::UnOp::TypeOf, jsast::id("c")),
                    jsast::string("string"),
                ),
            ),
            jsast::if_(
                jsast::id("e"),
                vec![
                    jsast::assign_stmt(jsast::AssignTarget::ident("c"), bstr_in(jsast::id("c"))),
                    jsast::if_else(
                        jsast::binary(BinOp::StrictEq, jsast::id("c"), jsast::string("Field")),
                        vec![
                            jsast::assign_stmt(
                                jsast::AssignTarget::ident("c"),
                                jsast::member(jsast::id("a"), "name"),
                            ),
                            jsast::ret(jsast::index(jsast::id("b"), jsast::id("c"))),
                        ],
                        vec![jsast::switch(
                            jsast::id("c"),
                            vec![
                                jsast::case(
                                    jsast::string("MultiSelectHash"),
                                    vec![
                                        jsast::assign_stmt(
                                            jsast::AssignTarget::ident("d"),
                                            jsast::index(jsast::id("$H"), jsast::num(0)),
                                        ),
                                        jsast::assign_stmt(
                                            jsast::AssignTarget::ident("e"),
                                            jsast::binary(
                                                BinOp::StrictEq,
                                                jsast::id("c"),
                                                jsast::id("d"),
                                            ),
                                        ),
                                        jsast::assign_stmt(
                                            jsast::AssignTarget::ident("d"),
                                            jsast::member(jsast::id("a"), "children"),
                                        ),
                                        jsast::ret(jsast::id("e")),
                                    ],
                                ),
                                jsast::default_case(vec![
                                    jsast::assign_stmt(
                                        jsast::AssignTarget::ident("c"),
                                        jsast::null(),
                                    ),
                                    jsast::ret(jsast::id("c")),
                                ]),
                            ],
                        )],
                    ),
                ],
            ),
        ];

        elide_ascii_only_bstr_in_with_statics(
            &mut body,
            &["a".to_owned(), "b".to_owned()],
            &statics,
        );
        let js = render(&body);
        assert!(
            !js.contains("bstr_in"),
            "expected bstr_in to be elided:\n{js}"
        );
    }

    #[test]
    fn refuses_elision_when_reused_temp_is_non_ascii_at_compare_or_escapes_after() {
        let mut statics = BTreeSet::new();
        statics.insert("$H".to_owned());

        // Case 1: `d = a.children` BEFORE `c === d`, then `d = $H[0]` AFTER.
        let mut body1 = vec![
            Stmt::Lets(vec![("c".to_owned(), None), ("d".to_owned(), None)]),
            jsast::assign_stmt(jsast::AssignTarget::ident("c"), bstr_in(jsast::id("raw"))),
            jsast::assign_stmt(
                jsast::AssignTarget::ident("d"),
                jsast::member(jsast::id("a"), "children"),
            ),
            jsast::expr_stmt(jsast::binary(
                BinOp::StrictEq,
                jsast::id("c"),
                jsast::id("d"),
            )),
            jsast::assign_stmt(
                jsast::AssignTarget::ident("d"),
                jsast::index(jsast::id("$H"), jsast::num(0)),
            ),
        ];
        elide_ascii_only_bstr_in_with_statics(
            &mut body1,
            &["a".to_owned(), "raw".to_owned()],
            &statics,
        );
        assert!(render(&body1).contains("bstr_in"));

        // Case 2: `c = __rt.bstr_in(c)` is live-out into `return c` on an untaken overwrite path.
        let mut body2 = vec![
            Stmt::Lets(vec![("c".to_owned(), None)]),
            jsast::assign_stmt(jsast::AssignTarget::ident("c"), jsast::id("raw")),
            jsast::if_(
                jsast::id("flag"),
                vec![
                    jsast::assign_stmt(jsast::AssignTarget::ident("c"), bstr_in(jsast::id("c"))),
                    jsast::if_(
                        jsast::binary(BinOp::StrictEq, jsast::id("c"), jsast::string("Field")),
                        vec![jsast::assign_stmt(
                            jsast::AssignTarget::ident("c"),
                            jsast::string("ok"),
                        )],
                    ),
                ],
            ),
            jsast::ret(jsast::id("c")),
        ];
        elide_ascii_only_bstr_in_with_statics(
            &mut body2,
            &["flag".to_owned(), "raw".to_owned()],
            &statics,
        );
        assert!(render(&body2).contains("bstr_in"));
    }
}
