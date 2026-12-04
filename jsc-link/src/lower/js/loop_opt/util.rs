//! Shared AST traversal and loop-analysis helpers used across `loop_opt` submodules.

use std::collections::HashSet;
use std::ops::ControlFlow;

use rcgjs_object::jsast::{self, ArrowBody, Expr, Stmt, TryVisit, Visit};

use super::super::ast_util::{
    any_local_stmt, expr_has_side_effect, is_panic_callee, is_pure_math_callee,
    stmts_definitely_diverge,
};

/// Returns `true` if `stmts` contains any `while` or `for (;;)` loop outside nested functions.
pub(super) fn stmts_have_loop(stmts: &[Stmt]) -> bool {
    any_local_stmt(stmts, |s| {
        matches!(s, Stmt::LoopForever(..) | Stmt::While(..))
    })
}

pub(super) fn count_stmts(stmts: &[Stmt]) -> usize {
    struct Counter(usize);
    impl Visit for Counter {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            self.0 += 1;
            if !matches!(stmt, Stmt::FunctionDecl { .. }) {
                jsast::walk_stmt(self, stmt);
            }
        }
        fn visit_expr(&mut self, _: &Expr) {}
    }
    let mut counter = Counter(0);
    counter.visit_stmts(stmts);
    counter.0
}

/// Returns `true` if `expr` is a pure error construction (e.g. `new TypeError("...")` or a
/// pure identifier/literal) that cannot mutate any outer local variable or heap object.
fn is_pure_throw_arg(expr: &Expr) -> bool {
    match expr {
        Expr::New(callee, args) => {
            matches!(
                callee.as_ref(),
                Expr::Ident(c) if matches!(c.as_str(), "Error" | "TypeError" | "RangeError")
            ) && args.iter().all(|a| !expr_has_side_effect(a))
        }
        other => !expr_has_side_effect(other),
    }
}

/// Returns `true` if `stmts` contains a nested arrow/function that may mutate outer state or
/// execute arbitrary side effects. Pure expression-bodied arrows (like `m => ({ hi: m.hi, lo: m.lo })`
/// emitted for array clones in `compress512`) and pure throw-only arrows (like `() => { throw new TypeError(...); }`
/// emitted by `JsValue::read` / `throw_value`) cannot mutate outer state and do not block outer loop passes.
pub(super) fn stmts_have_mutating_nested_fn(stmts: &[Stmt]) -> bool {
    struct Finder;
    impl TryVisit for Finder {
        type Break = ();
        fn visit_stmt(&mut self, stmt: &Stmt) -> ControlFlow<()> {
            match stmt {
                Stmt::FunctionDecl { .. } => ControlFlow::Break(()),
                _ => jsast::try_walk_stmt(self, stmt),
            }
        }
        fn visit_expr(&mut self, expr: &Expr) -> ControlFlow<()> {
            match expr {
                Expr::Arrow(_, ArrowBody::Block(body)) => {
                    if let [Stmt::Throw(arg)] = body.as_slice() {
                        if is_pure_throw_arg(arg) {
                            return ControlFlow::Continue(());
                        }
                    }
                    ControlFlow::Break(())
                }
                Expr::Arrow(_, ArrowBody::Expr(body)) => {
                    if expr_has_side_effect(body) {
                        ControlFlow::Break(())
                    } else {
                        self.visit_expr(body)
                    }
                }
                _ => jsast::try_walk_expr(self, expr),
            }
        }
    }
    Finder.visit_stmts(stmts).is_break()
}

fn is_pure_char_callee(callee: &Expr) -> bool {
    match callee {
        Expr::Member(obj, prop) => match obj.as_ref() {
            Expr::Ident(base) if base == "String" && prop == "fromCharCode" => true,
            Expr::Ident(base) if base == "__rt" && prop == "bstr_char" => true,
            _ => false,
        },
        _ => false,
    }
}

struct NonPanicCallFinder;
impl TryVisit for NonPanicCallFinder {
    type Break = ();
    fn visit_stmt(&mut self, stmt: &Stmt) -> ControlFlow<()> {
        match stmt {
            Stmt::Throw(_) | Stmt::FunctionDecl { .. } => ControlFlow::Continue(()),
            _ => jsast::try_walk_stmt(self, stmt),
        }
    }
    fn visit_expr(&mut self, expr: &Expr) -> ControlFlow<()> {
        match expr {
            Expr::New(..) | Expr::Raw(_) => ControlFlow::Break(()),
            Expr::Arrow(..) => ControlFlow::Continue(()),
            Expr::Call(callee, args) => {
                if is_panic_callee(callee) {
                    return ControlFlow::Continue(());
                }
                if !is_pure_math_callee(callee) && !is_pure_char_callee(callee) {
                    return ControlFlow::Break(());
                }
                for a in args {
                    self.visit_expr(a)?;
                }
                ControlFlow::Continue(())
            }
            _ => jsast::try_walk_expr(self, expr),
        }
    }
}

pub(super) fn expr_has_non_panic_call(expr: &Expr) -> bool {
    NonPanicCallFinder.visit_expr(expr).is_break()
}

pub(super) fn stmts_have_non_panic_call(stmts: &[Stmt]) -> bool {
    NonPanicCallFinder.visit_stmts(stmts).is_break()
}

pub(super) fn stmts_have_control_flow(stmts: &[Stmt]) -> bool {
    stmts.iter().any(|s| match s {
        Stmt::Break(_)
        | Stmt::Continue(_)
        | Stmt::Return(_)
        | Stmt::Throw(_)
        | Stmt::LoopForever(..)
        | Stmt::While(..)
        | Stmt::Switch(..)
        | Stmt::TryCatch { .. } => true,
        Stmt::If(_, a, b) => {
            (!stmts_definitely_diverge(a) && stmts_have_control_flow(a))
                || b.as_ref()
                    .is_some_and(|b| !stmts_definitely_diverge(b) && stmts_have_control_flow(b))
        }
        Stmt::Block(b) => stmts_have_control_flow(b),
        Stmt::Labeled(_, inner) => stmts_have_control_flow(std::slice::from_ref(inner.as_ref())),
        _ => false,
    })
}

pub(super) fn stmts_have_var_decl(stmts: &[Stmt]) -> bool {
    any_local_stmt(stmts, |s| {
        matches!(
            s,
            Stmt::Let(..) | Stmt::Const(..) | Stmt::Lets(..) | Stmt::FunctionDecl { .. }
        )
    })
}

struct AnyPropNameWriteCollector<'a>(&'a mut HashSet<String>);
impl Visit for AnyPropNameWriteCollector<'_> {
    fn visit_stmt(&mut self, stmt: &Stmt) {
        if !matches!(stmt, Stmt::FunctionDecl { .. }) {
            jsast::walk_stmt(self, stmt);
        }
    }
    fn visit_expr(&mut self, expr: &Expr) {
        if matches!(expr, Expr::Arrow(..)) {
            return;
        }
        if let Expr::Assign(lhs, _) | Expr::CompoundAssign(_, lhs, _) = expr {
            match lhs.as_ref() {
                Expr::Member(_, prop) => {
                    self.0.insert(prop.clone());
                }
                Expr::Index(_, key) => {
                    if let Expr::Str(prop) = key.as_ref() {
                        self.0.insert(prop.clone());
                    }
                }
                _ => {}
            }
        }
        jsast::walk_expr(self, expr);
    }
}

pub(super) fn collect_any_prop_name_writes_expr(expr: &Expr, out: &mut HashSet<String>) {
    AnyPropNameWriteCollector(out).visit_expr(expr);
}

pub(super) fn collect_any_prop_name_writes_stmts(stmts: &[Stmt], out: &mut HashSet<String>) {
    AnyPropNameWriteCollector(out).visit_stmts(stmts);
}

pub(super) fn stmts_have_index_write(stmts: &[Stmt]) -> bool {
    struct Finder;
    impl TryVisit for Finder {
        type Break = ();
        fn visit_stmt(&mut self, stmt: &Stmt) -> ControlFlow<()> {
            if matches!(stmt, Stmt::FunctionDecl { .. }) {
                ControlFlow::Continue(())
            } else {
                jsast::try_walk_stmt(self, stmt)
            }
        }
        fn visit_expr(&mut self, expr: &Expr) -> ControlFlow<()> {
            if matches!(expr, Expr::Arrow(..)) {
                return ControlFlow::Continue(());
            }
            if let Expr::Assign(lhs, _) | Expr::CompoundAssign(_, lhs, _) = expr {
                if matches!(lhs.as_ref(), Expr::Index(..)) {
                    return ControlFlow::Break(());
                }
            }
            jsast::try_walk_expr(self, expr)
        }
    }
    Finder.visit_stmts(stmts).is_break()
}

fn stmts_continue_current_loop(stmts: &[Stmt], loop_label: Option<&str>) -> bool {
    struct ContinueFinder<'a> {
        loop_label: Option<&'a str>,
        nested: bool,
    }
    impl TryVisit for ContinueFinder<'_> {
        type Break = ();
        fn visit_stmt(&mut self, stmt: &Stmt) -> ControlFlow<()> {
            match stmt {
                Stmt::Continue(None) if !self.nested => ControlFlow::Break(()),
                Stmt::Continue(Some(lbl)) if self.loop_label == Some(lbl.as_str()) => {
                    ControlFlow::Break(())
                }
                Stmt::LoopForever(_, b) | Stmt::While(_, b) => {
                    if self.loop_label.is_some() {
                        let prev = self.nested;
                        self.nested = true;
                        let res = self.visit_stmts(b);
                        self.nested = prev;
                        res
                    } else {
                        ControlFlow::Continue(())
                    }
                }
                Stmt::FunctionDecl { .. } => ControlFlow::Continue(()),
                _ => jsast::try_walk_stmt(self, stmt),
            }
        }
        fn visit_expr(&mut self, _: &Expr) -> ControlFlow<()> {
            ControlFlow::Continue(())
        }
    }
    ContinueFinder {
        loop_label,
        nested: false,
    }
    .visit_stmts(stmts)
    .is_break()
}

pub(super) fn stmts_definitely_exit_loop(stmts: &[Stmt], loop_label: Option<&str>) -> bool {
    if stmts_continue_current_loop(stmts, loop_label) {
        return false;
    }
    match stmts.last() {
        Some(Stmt::Break(_) | Stmt::Return(_) | Stmt::Throw(_)) => true,
        Some(Stmt::ExprStmt(Expr::Call(callee, _))) if is_panic_callee(callee) => true,
        Some(Stmt::Continue(Some(target))) => loop_label != Some(target.as_str()),
        Some(Stmt::If(_, then_b, Some(else_b))) => {
            stmts_definitely_exit_loop(then_b, loop_label)
                && stmts_definitely_exit_loop(else_b, loop_label)
        }
        Some(Stmt::Block(b)) => stmts_definitely_exit_loop(b, loop_label),
        _ => false,
    }
}

pub(super) fn extract_iter0_then_body_mut(stmt: &mut Stmt) -> Option<&mut [Stmt]> {
    let lp = stmt.as_loop_mut()?;
    if lp.cond.is_some() {
        return Some(lp.body.as_mut_slice());
    }
    let loop_label = lp.label;
    let is_else_exit = matches!(
        lp.body.as_slice(),
        [Stmt::If(_, _, Some(else_b))] | [_, Stmt::If(_, _, Some(else_b))]
            if stmts_definitely_exit_loop(else_b, loop_label)
    );
    if is_else_exit {
        return match lp.body.as_mut_slice() {
            [Stmt::If(_, then_b, Some(_))] | [_, Stmt::If(_, then_b, Some(_))] => {
                Some(then_b.as_mut_slice())
            }
            _ => None,
        };
    }
    let is_leading_exit = matches!(
        lp.body.as_slice(),
        [Stmt::If(_, exit_b, None), rest @ ..]
            if !rest.is_empty() && stmts_definitely_exit_loop(exit_b, loop_label)
    );
    if is_leading_exit {
        return match lp.body.as_mut_slice() {
            [Stmt::If(_, _, None), rest @ ..] => Some(rest),
            _ => None,
        };
    }
    None
}
