//! Shared AST traversal and loop-analysis helpers for `loop_opt`.

use std::collections::HashSet;
use std::ops::ControlFlow;

use mires_jsast::jsast::{self, ArrowBody, AssignTarget, BinOp, Expr, Stmt, TryVisit, Visit};
use mires_runtime::rt_helper::ShimHelper;

use super::super::ast_util::{
    any_local_stmt, exact_u32, expr_has_side_effect, expr_mentions_ident, is_panic_callee,
    is_pure_math_callee, rt_shim_member,
};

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
/// emitted by `JsValue::read` / `throw_value`) cannot mutate outer state and do not block outer LICM.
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

pub(super) fn is_pure_char_callee(callee: &Expr) -> bool {
    if rt_shim_member(callee) == Some(ShimHelper::BstrChar) {
        return true;
    }
    matches!(
        callee,
        Expr::Member(obj, prop)
            if prop == "fromCharCode" && matches!(obj.as_ref(), Expr::Ident(base) if base == "String")
    )
}

/// Pure, non-mutating `Math.*` callees extending `ast_util::is_pure_math_callee` with standard
/// IEEE-754 rounding/root/trig/log intrinsics when `Math` is not shadowed by a local binding.
pub(super) fn is_pure_math_callee_ext(callee: &Expr, local_names: &HashSet<String>) -> bool {
    if is_pure_math_callee(callee) {
        return true;
    }
    if local_names.contains("Math") {
        return false;
    }
    matches!(
        callee,
        Expr::Member(obj, prop)
            if matches!(obj.as_ref(), Expr::Ident(base) if base == "Math")
                && matches!(
                    prop.as_str(),
                    "ceil"
                        | "floor"
                        | "trunc"
                        | "round"
                        | "sqrt"
                        | "fround"
                        | "sign"
                        | "sin"
                        | "cos"
                        | "tan"
                        | "asin"
                        | "acos"
                        | "atan"
                        | "atan2"
                        | "sinh"
                        | "cosh"
                        | "tanh"
                        | "exp"
                        | "expm1"
                        | "log"
                        | "log1p"
                        | "log2"
                        | "log10"
                        | "cbrt"
                        | "hypot"
                )
    )
}

/// Read-only, non-throwing, non-diverging `__rt.*` helpers (derived from the single typed
/// [`ShimHelper::effects`] registry plus window/fn-addr helpers).
pub(super) fn is_readonly_shim_helper(helper: ShimHelper) -> bool {
    if matches!(
        helper,
        ShimHelper::Unwindow | ShimHelper::ArrayRef | ShimHelper::ResolveFnAddr
    ) {
        return true;
    }
    let eff = helper.effects();
    helper.is_callable() && !eff.writes_heap() && !eff.may_throw() && !eff.diverges()
}

/// `NativeVec` buffer growth/reservation helpers whose sole observable heap effect (outside
/// OOM/overflow aborts) is replacing or extending `arg0.buf`.
pub(super) fn is_nv_buf_realloc_helper(helper: ShimHelper) -> bool {
    matches!(
        helper,
        ShimHelper::NvGrowOneArr
            | ShimHelper::NvGrowU8
            | ShimHelper::NvGrowI8
            | ShimHelper::NvGrowU16
            | ShimHelper::NvGrowI16
            | ShimHelper::NvGrowU32
            | ShimHelper::NvGrowI32
            | ShimHelper::NvGrowF32
            | ShimHelper::NvGrowF64
            | ShimHelper::NvReserveArr
            | ShimHelper::NvReserveU8
            | ShimHelper::NvReserveI8
            | ShimHelper::NvReserveU16
            | ShimHelper::NvReserveI16
            | ShimHelper::NvReserveU32
            | ShimHelper::NvReserveI32
            | ShimHelper::NvReserveF32
            | ShimHelper::NvReserveF64
    )
}

/// Returns `true` iff `expr` is guaranteed to evaluate to a finite 32-bit JS integer (so using it
/// as a bracket key `arr[expr] = v` converts to digits / leading `-` and can NEVER equal any
/// identifier property name such as `.buf`, `.len`, `.value`, `.x`).
pub(super) fn expr_is_proven_int32_or_u32(expr: &Expr, int_idents: &HashSet<&str>) -> bool {
    match expr {
        Expr::Num(n) => {
            n.is_finite() && n.fract() == 0.0 && *n >= -2_147_483_648.0 && *n <= 4_294_967_295.0
        }
        Expr::Ident(id) => int_idents.contains(id.as_str()),
        Expr::Binary(
            BinOp::BitOr | BinOp::BitAnd | BinOp::BitXor | BinOp::Shl | BinOp::Shr | BinOp::UShr,
            _,
            _,
        ) => true,
        Expr::Binary(BinOp::Add, l, r) => {
            (matches!(l.as_ref(), Expr::Num(n) if *n == 0.0)
                && expr_is_proven_int32_or_u32(r, int_idents))
                || (matches!(r.as_ref(), Expr::Num(n) if *n == 0.0)
                    && expr_is_proven_int32_or_u32(l, int_idents))
        }
        Expr::Unary(mires_jsast::jsast::UnOp::BitNot, _) => true,
        Expr::Call(callee, _) => matches!(
            callee.as_ref(),
            Expr::Member(obj, prop)
                if prop == "imul" && matches!(obj.as_ref(), Expr::Ident(base) if base == "Math")
        ),
        _ => false,
    }
}

/// Sentinel inserted into `any_prop_name_written` sets whenever a dynamic `obj[key] = ...`
/// assignment (where `key` is not a string literal) could mutate any named property.
pub(super) const DYNAMIC_PROP_WRITE_WILDCARD: &str = "*";

#[inline]
pub(super) fn prop_name_written(written: &HashSet<String>, prop: &str) -> bool {
    written.contains(DYNAMIC_PROP_WRITE_WILDCARD) || written.contains(prop)
}

struct NonPanicCallFinder {
    in_try_body: bool,
}
impl TryVisit for NonPanicCallFinder {
    type Break = ();
    fn visit_stmt(&mut self, stmt: &Stmt) -> ControlFlow<()> {
        match stmt {
            Stmt::FunctionDecl { .. } => ControlFlow::Continue(()),
            Stmt::Throw(e) => {
                if self.in_try_body {
                    self.visit_expr(e)
                } else {
                    ControlFlow::Continue(())
                }
            }
            Stmt::TryCatch { body, handler, .. } => {
                let prev = self.in_try_body;
                self.in_try_body = true;
                let res = self.visit_stmts(body);
                self.in_try_body = prev;
                res?;
                self.visit_stmts(handler)
            }
            _ => jsast::try_walk_stmt(self, stmt),
        }
    }
    fn visit_expr(&mut self, expr: &Expr) -> ControlFlow<()> {
        match expr {
            Expr::New(..) | Expr::Raw(_) => ControlFlow::Break(()),
            Expr::Arrow(..) => ControlFlow::Continue(()),
            Expr::Call(callee, args) => {
                if is_panic_callee(callee) {
                    if self.in_try_body {
                        return ControlFlow::Break(());
                    }
                    for a in args {
                        let Some(ae) = a.as_value() else {
                            return ControlFlow::Break(());
                        };
                        self.visit_expr(ae)?;
                    }
                    return ControlFlow::Continue(());
                }
                if !is_pure_math_callee(callee) && !is_pure_char_callee(callee) {
                    return ControlFlow::Break(());
                }
                for a in args {
                    let Some(ae) = a.as_value() else {
                        return ControlFlow::Break(());
                    };
                    self.visit_expr(ae)?;
                }
                ControlFlow::Continue(())
            }
            _ => jsast::try_walk_expr(self, expr),
        }
    }
}

pub(super) fn expr_has_non_panic_call(expr: &Expr) -> bool {
    NonPanicCallFinder { in_try_body: false }
        .visit_expr(expr)
        .is_break()
}

pub(super) fn stmts_have_non_panic_call(stmts: &[Stmt]) -> bool {
    NonPanicCallFinder { in_try_body: false }
        .visit_stmts(stmts)
        .is_break()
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
            match lhs {
                AssignTarget::Member { prop, .. } => {
                    self.0.insert(prop.as_str().to_owned());
                }
                AssignTarget::Index(_, key) => {
                    if let Expr::Str(prop) = key.as_ref() {
                        self.0.insert(prop.clone());
                    } else {
                        self.0.insert(DYNAMIC_PROP_WRITE_WILDCARD.to_owned());
                    }
                }
                AssignTarget::Ident(_) => {}
            }
        }
        jsast::walk_expr(self, expr);
    }
}

#[cfg(test)]
pub(super) fn collect_any_prop_name_writes_expr(expr: &Expr, out: &mut HashSet<String>) {
    AnyPropNameWriteCollector(out).visit_expr(expr);
}

pub(super) fn collect_any_prop_name_writes_stmts(stmts: &[Stmt], out: &mut HashSet<String>) {
    AnyPropNameWriteCollector(out).visit_stmts(stmts);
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
                Stmt::LoopForever(b) | Stmt::While(_, b) => {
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

fn find_const_init_in_expr(expr: &Expr, iv: &str) -> Result<Option<u32>, ()> {
    match expr {
        Expr::Assign(lhs, rhs) => {
            if matches!(lhs, AssignTarget::Ident(id) if id == iv) {
                return exact_u32(rhs).map(Some).ok_or(());
            }
            if expr_has_non_panic_call(rhs) || expr_mentions_ident(rhs, iv) {
                return Err(());
            }
            if !matches!(lhs, AssignTarget::Ident(_)) {
                return Err(());
            }
            Ok(None)
        }
        Expr::Seq(items) => {
            for item in items.iter().rev() {
                if let Some(c) = find_const_init_in_expr(item, iv)? {
                    return Ok(Some(c));
                }
            }
            Ok(None)
        }
        _ => Err(()),
    }
}

fn find_prior_const_init(stmts: &[Stmt], loop_idx: usize, iv: &str) -> Option<u32> {
    let mut k = loop_idx;
    let mut steps = 0;
    while k > 0 && steps < 8 {
        k -= 1;
        steps += 1;
        match &stmts[k] {
            Stmt::ExprStmt(expr) => match find_const_init_in_expr(expr, iv) {
                Ok(Some(c)) => return Some(c),
                Ok(None) => {}
                Err(()) => return None,
            },
            Stmt::Let(id, Some(rhs)) | Stmt::Const(id, rhs) => {
                if id == iv {
                    return exact_u32(rhs);
                }
                if expr_has_non_panic_call(rhs) || expr_mentions_ident(rhs, iv) {
                    return None;
                }
            }
            _ => return None,
        }
    }
    None
}

fn match_iv_plus_opt_offset(expr: &Expr) -> Option<(String, u32)> {
    let inner = match expr {
        Expr::Binary(BinOp::UShr | BinOp::BitOr, l, r) if exact_u32(r) == Some(0) => l.as_ref(),
        other => other,
    };
    match inner {
        Expr::Ident(iv) => Some((iv.clone(), 0)),
        Expr::Binary(BinOp::Add, al, ar) => {
            if let (Expr::Ident(iv), Some(c)) = (al.as_ref(), exact_u32(ar)) {
                if (1..=8).contains(&c) {
                    return Some((iv.clone(), c));
                }
            }
            if let (Some(c), Expr::Ident(iv)) = (exact_u32(al), ar.as_ref()) {
                if (1..=8).contains(&c) {
                    return Some((iv.clone(), c));
                }
            }
            None
        }
        _ => None,
    }
}

/// If the loop at `stmts[loop_idx]` is statically guaranteed to enter iteration 0 (its entry
/// condition checks `(iv [+ off]) < c_end` or `<= c_end` where `iv` was initialized to a constant
/// `c_start` satisfying the check), returns the body slice that executes unconditionally on entry.
pub(super) fn loop_guaranteed_iter0_body(stmts: &[Stmt], loop_idx: usize) -> Option<&[Stmt]> {
    let lp = stmts[loop_idx].as_loop()?;
    let (cond_expr, negated, body0): (&Expr, bool, &[Stmt]) = if let Some(cond) = lp.cond {
        (cond, false, lp.body)
    } else {
        match lp.body {
            [Stmt::If(cond, then_b, Some(else_b))]
                if stmts_definitely_exit_loop(else_b, lp.label) =>
            {
                (cond, false, then_b.as_slice())
            }
            [Stmt::If(cond, exit_b, Some(else_b))]
                if stmts_definitely_exit_loop(exit_b, lp.label) =>
            {
                (cond, true, else_b.as_slice())
            }
            [Stmt::If(cond, exit_b, None), rest @ ..]
                if !rest.is_empty() && stmts_definitely_exit_loop(exit_b, lp.label) =>
            {
                (cond, true, rest)
            }
            [Stmt::ExprStmt(Expr::Assign(fl, fr)), Stmt::If(Expr::Ident(fu), then_b, Some(else_b))]
                if matches!(fl, AssignTarget::Ident(fn_) if fn_ == fu)
                    && stmts_definitely_exit_loop(else_b, lp.label) =>
            {
                (fr.as_ref(), false, then_b.as_slice())
            }
            _ => return None,
        }
    };
    let (cond_expr, negated) = match cond_expr {
        Expr::Unary(mires_jsast::jsast::UnOp::Not, inner) if negated => (inner.as_ref(), false),
        other => (other, negated),
    };
    let (l, r, strict_lt) = match cond_expr {
        Expr::Binary(BinOp::Lt, l, r) if !negated => (l, r, true),
        Expr::Binary(BinOp::Le, l, r) if !negated => (l, r, false),
        Expr::Binary(BinOp::Ge, l, r) if negated => (l, r, true),
        Expr::Binary(BinOp::Gt, l, r) if negated => (l, r, false),
        _ => return None,
    };
    let c_end = exact_u32(r)?;
    let (iv, off) = match_iv_plus_opt_offset(l)?;
    let c_start = find_prior_const_init(stmts, loop_idx, &iv)?;
    c_start
        .checked_add(off)
        .is_some_and(|v| if strict_lt { v < c_end } else { v <= c_end })
        .then_some(body0)
}
