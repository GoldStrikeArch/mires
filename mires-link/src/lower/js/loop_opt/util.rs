//! Shared AST traversal helpers for `loop_opt`.

use std::ops::ControlFlow;

use mires_jsast::jsast::{self, ArrowBody, Expr, Stmt, TryVisit};

use super::super::ast_util::{any_local_stmt, expr_has_side_effect};

/// Returns `true` if `stmts` contains any `while` or `for (;;)` loop outside nested functions.
pub(super) fn stmts_have_loop(stmts: &[Stmt]) -> bool {
    any_local_stmt(stmts, |s| {
        matches!(s, Stmt::LoopForever(..) | Stmt::While(..))
    })
}

/// Returns `true` if `expr` is a pure error construction (e.g. `new TypeError("...")` or a
/// pure identifier/literal) that cannot mutate any outer local variable or heap object.
fn is_pure_throw_arg(expr: &Expr) -> bool {
    match expr {
        Expr::New(callee, args) => {
            matches!(
                callee.as_ref(),
                Expr::Ident(c) if matches!(c.as_str(), "Error" | "TypeError" | "RangeError")
            ) && args
                .iter()
                .all(|a| a.as_value().is_some_and(|e| !expr_has_side_effect(e)))
        }
        other => !expr_has_side_effect(other),
    }
}

/// Returns `true` if `stmts` contains a nested arrow/function that may mutate outer state or
/// execute arbitrary side effects. Pure expression-bodied arrows (like `m => ({ hi: m.hi, lo: m.lo })`
/// emitted for shallow array clones) and pure throw-only arrows (like `() => { throw new TypeError(...); }`
/// emitted by `JsValue::read` / `throw_value`) cannot mutate outer state and do not block outer
/// loop passes.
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
