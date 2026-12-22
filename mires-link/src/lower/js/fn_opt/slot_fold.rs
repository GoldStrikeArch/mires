//! Post-lowering zero-offset, slot-deref, and deref-only `__rt.sfp` folding passes.

use std::collections::{HashMap, HashSet};
use std::ops::ControlFlow;

use mires_jsast::jsast::{
    self, try_walk_expr, try_walk_stmt, walk_assign_target_mut, walk_expr, walk_expr_mut,
    walk_stmt, walk_stmt_mut, ArgOrElem, AssignTarget, BinOp, Expr, Stmt, TryVisit, UnOp, Visit,
    VisitMut,
};
use mires_jsast::ptr;
use mires_runtime::rt_helper::ShimHelper;

use super::super::ast_util::{self, LocalUseMatch, LocalUsePolicy, LocalWrite, WriteScanMode};

// ---------------------------------------------------------------------------
// fold_zero_offset_arith
// ---------------------------------------------------------------------------

fn is_numeric_offset_expr(expr: &Expr) -> bool {
    match expr {
        Expr::Num(n) => n.is_finite() && !(*n == 0.0 && n.is_sign_negative()),
        Expr::Ident(_) | Expr::Member(_, _) | Expr::Index(_, _) => true,
        Expr::Unary(UnOp::BitNot, inner) => is_numeric_offset_expr(inner),
        Expr::Unary(UnOp::Neg, inner) => {
            !ast_util::is_pos_zero(inner) && is_numeric_offset_expr(inner)
        }
        Expr::Binary(
            BinOp::Add
            | BinOp::Sub
            | BinOp::Mul
            | BinOp::Div
            | BinOp::Rem
            | BinOp::BitAnd
            | BinOp::BitOr
            | BinOp::BitXor
            | BinOp::Shl
            | BinOp::Shr
            | BinOp::UShr,
            l,
            r,
        ) => is_numeric_offset_expr(l) && is_numeric_offset_expr(r),
        Expr::Cond(_, t, e) => is_numeric_offset_expr(t) && is_numeric_offset_expr(e),
        _ => matches!(
            ast_util::math_call(expr),
            Some(
                ("imul", [ArgOrElem::Value(_), ArgOrElem::Value(_)])
                    | ("clz32", [ArgOrElem::Value(_)])
            )
        ),
    }
}

fn simplify_zero_add(expr: &mut Expr) {
    let take_right = match expr {
        Expr::Binary(BinOp::Add, l, r) => {
            if ast_util::is_pos_zero(l) && is_numeric_offset_expr(r) {
                Some(true)
            } else if ast_util::is_pos_zero(r) && is_numeric_offset_expr(l) {
                Some(false)
            } else {
                None
            }
        }
        _ => None,
    };
    if let Some(right) = take_right {
        if let Expr::Binary(BinOp::Add, l, r) = std::mem::replace(expr, Expr::Undefined) {
            *expr = if right { *r } else { *l };
        }
    }
}

/// Simplifies `0 + idx` / `idx + 0` inside array indexes and `{ $b, $o [, $l] }` literals.
pub(super) fn fold_zero_offset_arith(body: &mut [Stmt]) {
    struct Folder;
    impl VisitMut for Folder {
        fn visit_assign_target_mut(&mut self, target: &mut AssignTarget) {
            walk_assign_target_mut(self, target);
            if let AssignTarget::Index(_, idx) = target {
                simplify_zero_add(idx);
            }
        }
        fn visit_expr_mut(&mut self, expr: &mut Expr) {
            walk_expr_mut(self, expr);
            match expr {
                Expr::Index(_, idx) => simplify_zero_add(idx),
                Expr::Object(entries)
                    if (entries.len() == 2
                        && entries[0].0 == ptr::BUF
                        && entries[1].0 == ptr::OFF)
                        || (entries.len() == 3
                            && entries[0].0 == ptr::BUF
                            && entries[1].0 == ptr::OFF
                            && entries[2].0 == ptr::LEN) =>
                {
                    simplify_zero_add(&mut entries[1].1);
                }
                _ => {}
            }
        }
    }
    Folder.visit_stmts_mut(body);
}

// ---------------------------------------------------------------------------
// fold_offset_slot_derefs
// ---------------------------------------------------------------------------

fn is_base_atom(expr: &Expr) -> bool {
    matches!(expr, Expr::Ident(_))
        || matches!(expr, Expr::Member(obj, _) if matches!(obj.as_ref(), Expr::Ident(_)))
}

fn is_simple_idx(expr: &Expr) -> bool {
    matches!(expr, Expr::Num(_)) || is_base_atom(expr)
}

fn is_simple_off_expr(expr: &Expr) -> bool {
    is_simple_idx(expr)
        || matches!(
            expr,
            Expr::Binary(BinOp::Add | BinOp::Sub, l, r) if is_simple_idx(l) && is_simple_idx(r)
        )
}

fn is_nonneg_num_lit(expr: &Expr) -> Option<f64> {
    match expr {
        Expr::Num(n) if n.is_finite() && !(*n == 0.0 && n.is_sign_negative()) => Some(*n),
        _ => None,
    }
}

fn match_offset_obj(expr: &Expr) -> Option<(&Expr, BinOp, &Expr)> {
    let Expr::Object(entries) = expr else {
        return None;
    };
    if entries.len() != 2 || entries[0].0 != ptr::BUF || entries[1].0 != ptr::OFF {
        return None;
    }
    let (Expr::Member(b1, bp), Expr::Binary(op @ (BinOp::Add | BinOp::Sub), lhs, rhs)) =
        (&entries[0].1, &entries[1].1)
    else {
        return None;
    };
    let Expr::Member(b2, op_prop) = lhs.as_ref() else {
        return None;
    };
    (bp == ptr::BUF && op_prop == ptr::OFF && b1 == b2 && is_base_atom(b1) && is_simple_idx(rhs))
        .then_some((b1.as_ref(), *op, rhs.as_ref()))
}

fn is_two_or_three_field_slot_obj(expr: &Expr) -> bool {
    matches!(
        expr,
        Expr::Object(entries)
            if (entries.len() == 2 && entries[0].0 == ptr::BUF && entries[1].0 == ptr::OFF)
                || (entries.len() == 3
                    && entries[0].0 == ptr::BUF
                    && entries[1].0 == ptr::OFF
                    && entries[2].0 == ptr::LEN)
    )
}

/// Fast pre-check matching any RHS shape that could satisfy `is_slot_def` (including before
/// `fold_zero_offset_arith` simplifies `0 + x`).
pub(super) fn is_potential_slot_def_rhs(rhs: &Expr) -> bool {
    match rhs {
        Expr::Cond(_, _, else_e) => is_two_or_three_field_slot_obj(else_e),
        other => is_two_or_three_field_slot_obj(other),
    }
}

fn match_plain_slot_obj(expr: &Expr) -> Option<(&Expr, &Expr)> {
    let Expr::Object(entries) = expr else {
        return None;
    };
    if entries.len() == 2 && entries[0].0 == ptr::BUF && entries[1].0 == ptr::OFF {
        Some((&entries[0].1, &entries[1].1))
    } else {
        None
    }
}

fn match_plain_slice_obj(expr: &Expr) -> Option<(&Expr, &Expr, &Expr)> {
    let Expr::Object(entries) = expr else {
        return None;
    };
    if entries.len() == 3
        && entries[0].0 == ptr::BUF
        && entries[1].0 == ptr::OFF
        && entries[2].0 == ptr::LEN
    {
        Some((&entries[0].1, &entries[1].1, &entries[2].1))
    } else {
        None
    }
}

struct SlotDef {
    buf: Expr,
    off: Expr,
    len: Option<Expr>,
    cond_off: bool,
    deps: Vec<String>,
    dep_props: Vec<String>,
    forbid_calls: bool,
}

fn collect_atom_deps(expr: &Expr, deps: &mut Vec<String>, dep_props: &mut Vec<String>) {
    match expr {
        Expr::Ident(s) => {
            if !deps.iter().any(|d| d == s) {
                deps.push(s.clone());
            }
        }
        Expr::Member(obj, prop) => {
            if !dep_props.iter().any(|p| p == prop) {
                dep_props.push(prop.clone());
            }
            collect_atom_deps(obj, deps, dep_props);
        }
        Expr::Binary(_, l, r) => {
            collect_atom_deps(l, deps, dep_props);
            collect_atom_deps(r, deps, dep_props);
        }
        Expr::Cond(c, t, e) => {
            collect_atom_deps(c, deps, dep_props);
            collect_atom_deps(t, deps, dep_props);
            collect_atom_deps(e, deps, dep_props);
        }
        _ => {}
    }
}

fn expr_has_atom_dep(expr: &Expr, target: &str) -> bool {
    match expr {
        Expr::Ident(s) => s == target,
        Expr::Member(obj, _) => expr_has_atom_dep(obj, target),
        Expr::Binary(_, l, r) => expr_has_atom_dep(l, target) || expr_has_atom_dep(r, target),
        Expr::Cond(c, t, e) => {
            expr_has_atom_dep(c, target)
                || expr_has_atom_dep(t, target)
                || expr_has_atom_dep(e, target)
        }
        _ => false,
    }
}

/// Allocation-free check equivalent to `match_slot_def(target, rhs).is_some()`.
fn is_slot_def(target: &str, rhs: &Expr) -> bool {
    match rhs {
        Expr::Cond(cond, then_e, else_e) => {
            let Expr::Binary(BinOp::StrictEq, cl, cr) = cond.as_ref() else {
                return false;
            };
            if !ast_util::is_zero_num(cr) {
                return false;
            }
            if let Some((base, _, idx)) = match_offset_obj(else_e) {
                then_e.as_ref() == base
                    && cl.as_ref() == idx
                    && !expr_has_atom_dep(base, target)
                    && !expr_has_atom_dep(idx, target)
            } else if let (Some((tb, to)), Some((eb, eo))) =
                (match_plain_slot_obj(then_e), match_plain_slot_obj(else_e))
            {
                let Some(k) = is_nonneg_num_lit(to) else {
                    return false;
                };
                if tb != eb || !is_base_atom(tb) || !is_simple_idx(cl) {
                    return false;
                }
                let idx = cl.as_ref();
                let off_expr = if k == 0.0
                    && (eo == idx
                        || matches!(
                            eo,
                            Expr::Binary(BinOp::Add, l, r)
                                if (ast_util::is_pos_zero(l) && r.as_ref() == idx)
                                    || (ast_util::is_pos_zero(r) && l.as_ref() == idx)
                        )) {
                    idx
                } else if matches!(
                    eo,
                    Expr::Binary(BinOp::Add, l, r)
                        if is_nonneg_num_lit(l) == Some(k) && r.as_ref() == idx
                ) {
                    eo
                } else {
                    return false;
                };
                !expr_has_atom_dep(tb, target) && !expr_has_atom_dep(off_expr, target)
            } else {
                false
            }
        }
        _ => {
            if let Some((base, _, idx)) = match_offset_obj(rhs) {
                !expr_has_atom_dep(base, target) && !expr_has_atom_dep(idx, target)
            } else if let Some((b, o)) = match_plain_slot_obj(rhs) {
                is_base_atom(b)
                    && is_simple_off_expr(o)
                    && !expr_has_atom_dep(b, target)
                    && !expr_has_atom_dep(o, target)
            } else if let Some((b, o, l)) = match_plain_slice_obj(rhs) {
                is_base_atom(b)
                    && is_simple_off_expr(o)
                    && is_simple_idx(l)
                    && !expr_has_atom_dep(b, target)
                    && !expr_has_atom_dep(o, target)
                    && !expr_has_atom_dep(l, target)
            } else {
                false
            }
        }
    }
}

fn match_slot_def(target: &str, rhs: &Expr) -> Option<SlotDef> {
    let (buf, off, len, cond_off) = match rhs {
        Expr::Cond(cond, then_e, else_e) => {
            let Expr::Binary(BinOp::StrictEq, cl, cr) = cond.as_ref() else {
                return None;
            };
            if !ast_util::is_zero_num(cr) {
                return None;
            }
            if let Some((base, op, idx)) = match_offset_obj(else_e) {
                if then_e.as_ref() != base || cl.as_ref() != idx {
                    return None;
                }
                let base_off = jsast::member(base.clone(), ptr::OFF);
                let shifted = jsast::binary(op, base_off.clone(), idx.clone());
                let off_expr = jsast::cond(
                    jsast::binary(BinOp::StrictEq, idx.clone(), jsast::num(0.0)),
                    base_off,
                    shifted,
                );
                (jsast::member(base.clone(), ptr::BUF), off_expr, None, true)
            } else if let (Some((tb, to)), Some((eb, eo))) =
                (match_plain_slot_obj(then_e), match_plain_slot_obj(else_e))
            {
                let k = is_nonneg_num_lit(to)?;
                if tb != eb || !is_base_atom(tb) || !is_simple_idx(cl) {
                    return None;
                }
                let idx = cl.as_ref();
                let off_expr = if k == 0.0
                    && (eo == idx
                        || matches!(
                            eo,
                            Expr::Binary(BinOp::Add, l, r)
                                if (ast_util::is_pos_zero(l) && r.as_ref() == idx)
                                    || (ast_util::is_pos_zero(r) && l.as_ref() == idx)
                        )) {
                    idx.clone()
                } else if matches!(
                    eo,
                    Expr::Binary(BinOp::Add, l, r)
                        if is_nonneg_num_lit(l) == Some(k) && r.as_ref() == idx
                ) {
                    eo.clone()
                } else {
                    return None;
                };
                (tb.clone(), off_expr, None, false)
            } else {
                return None;
            }
        }
        _ if match_offset_obj(rhs).is_some() => {
            let (base, op, idx) = match_offset_obj(rhs)?;
            (
                jsast::member(base.clone(), ptr::BUF),
                jsast::binary(op, jsast::member(base.clone(), ptr::OFF), idx.clone()),
                None,
                false,
            )
        }
        _ if match_plain_slice_obj(rhs).is_some() => {
            let (b, o, l) = match_plain_slice_obj(rhs)?;
            if !is_base_atom(b) || !is_simple_off_expr(o) || !is_simple_idx(l) {
                return None;
            }
            (b.clone(), o.clone(), Some(l.clone()), false)
        }
        _ => {
            let (b, o) = match_plain_slot_obj(rhs)?;
            if !is_base_atom(b) || !is_simple_off_expr(o) {
                return None;
            }
            (b.clone(), o.clone(), None, false)
        }
    };
    let mut deps = Vec::with_capacity(3);
    let mut dep_props = Vec::with_capacity(3);
    collect_atom_deps(&buf, &mut deps, &mut dep_props);
    collect_atom_deps(&off, &mut deps, &mut dep_props);
    if let Some(ref l) = len {
        collect_atom_deps(l, &mut deps, &mut dep_props);
    }
    if deps.iter().any(|r| r == target) {
        return None;
    }
    let forbid_calls = !dep_props.is_empty();
    Some(SlotDef {
        buf,
        off,
        len,
        cond_off,
        deps,
        dep_props,
        forbid_calls,
    })
}

fn is_readonly_slot_callee(callee: &Expr, allow_panic: bool) -> bool {
    (allow_panic && ast_util::is_panic_callee(callee))
        || ast_util::is_pure_math_callee(callee)
        || matches!(
            ast_util::rt_shim_member(callee),
            Some(
                ShimHelper::Sfp
                    | ShimHelper::SliceFromParts
                    | ShimHelper::Unwindow
                    | ShimHelper::BstrBytes
                    | ShimHelper::BstrBytesConst
                    | ShimHelper::AddrDiff
                    | ShimHelper::PtrAlignMask
                    | ShimHelper::PtrIsNull
            )
        )
}

struct SlotClobberFinder<'a> {
    deps: &'a [String],
    dep_props: &'a [String],
    forbid_calls: bool,
    visit_arrow_exprs: bool,
    in_try: bool,
}

impl SlotClobberFinder<'_> {
    #[inline]
    fn is_dep(&self, name: &str) -> bool {
        self.deps.iter().any(|r| r == name)
    }

    #[inline]
    fn is_dep_prop(&self, prop: &str) -> bool {
        self.dep_props.iter().any(|p| p == prop)
    }

    #[inline]
    fn index_key_clobbers_prop(&self, key: &Expr) -> bool {
        match key {
            Expr::Str(prop) => self.is_dep_prop(prop),
            _ => !self.dep_props.is_empty(),
        }
    }

    fn closure_expr_clobbers_prop_or_call(&self, expr: &Expr) -> bool {
        jsast::any_expr(expr, |e| match e {
            Expr::Assign(lhs, _) | Expr::CompoundAssign(_, lhs, _) => match lhs {
                AssignTarget::Member { prop, .. } => self.is_dep_prop(prop.as_str()),
                AssignTarget::Index(_, key) => self.index_key_clobbers_prop(key),
                AssignTarget::Ident(_) => false,
            },
            Expr::Call(c, _) => self.forbid_calls && !is_readonly_slot_callee(c, false),
            Expr::New(..) => self.forbid_calls,
            _ => false,
        })
    }
}

impl TryVisit for SlotClobberFinder<'_> {
    type Break = ();

    fn visit_stmt(&mut self, stmt: &Stmt) -> ControlFlow<()> {
        match stmt {
            Stmt::Let(n, init) => {
                if self.is_dep(n) {
                    return ControlFlow::Break(());
                }
                if let Some(e) = init {
                    self.visit_expr(e)?;
                }
                ControlFlow::Continue(())
            }
            Stmt::Const(n, e) => {
                if self.is_dep(n) {
                    return ControlFlow::Break(());
                }
                self.visit_expr(e)
            }
            Stmt::Lets(decls) => {
                for (n, init) in decls {
                    if self.is_dep(n) {
                        return ControlFlow::Break(());
                    }
                    if let Some(e) = init {
                        self.visit_expr(e)?;
                    }
                }
                ControlFlow::Continue(())
            }
            Stmt::TryCatch {
                body,
                binding,
                handler,
            } => {
                if self.is_dep(binding) {
                    return ControlFlow::Break(());
                }
                let prev_try = self.in_try;
                self.in_try = true;
                let res = self.visit_stmts(body);
                self.in_try = prev_try;
                res?;
                self.visit_stmts(handler)
            }
            Stmt::FunctionDecl { name, .. } => {
                if self.is_dep(name) {
                    return ControlFlow::Break(());
                }
                let mut clobbered = false;
                ast_util::visit_local_writes_stmts_with(
                    std::slice::from_ref(stmt),
                    WriteScanMode::ALL,
                    |w, _kind, ctx| {
                        if !clobbered && ctx.scope.targets_outer() && self.is_dep(w) {
                            clobbered = true;
                        }
                    },
                );
                if clobbered {
                    ControlFlow::Break(())
                } else {
                    ControlFlow::Continue(())
                }
            }
            _ => try_walk_stmt(self, stmt),
        }
    }

    fn visit_expr(&mut self, expr: &Expr) -> ControlFlow<()> {
        match expr {
            Expr::Arrow(..) => {
                let mut clobbered = false;
                ast_util::visit_local_writes_expr_with(
                    expr,
                    WriteScanMode::ALL,
                    |w, _kind, ctx| {
                        if !clobbered && ctx.scope.targets_outer() && self.is_dep(w) {
                            clobbered = true;
                        }
                    },
                );
                if clobbered
                    || (self.visit_arrow_exprs && self.closure_expr_clobbers_prop_or_call(expr))
                {
                    ControlFlow::Break(())
                } else {
                    ControlFlow::Continue(())
                }
            }
            Expr::Assign(lhs, rhs) | Expr::CompoundAssign(_, lhs, rhs) => {
                match lhs {
                    AssignTarget::Ident(id) => {
                        if self.is_dep(id) {
                            return ControlFlow::Break(());
                        }
                    }
                    AssignTarget::Member { object: obj, prop } => {
                        if self.is_dep_prop(prop.as_str()) {
                            return ControlFlow::Break(());
                        }
                        self.visit_expr(obj)?;
                    }
                    AssignTarget::Index(obj, key) => {
                        if self.index_key_clobbers_prop(key) {
                            return ControlFlow::Break(());
                        }
                        self.visit_expr(obj)?;
                        self.visit_expr(key)?;
                    }
                }
                self.visit_expr(rhs)
            }
            Expr::Call(c, _) => {
                if self.forbid_calls && !is_readonly_slot_callee(c, !self.in_try) {
                    return ControlFlow::Break(());
                }
                try_walk_expr(self, expr)
            }
            Expr::New(..) => {
                if self.forbid_calls {
                    return ControlFlow::Break(());
                }
                try_walk_expr(self, expr)
            }
            _ => try_walk_expr(self, expr),
        }
    }
}

fn expr_clobbers_slot(
    expr: &Expr,
    deps: &[String],
    dep_props: &[String],
    forbid_calls: bool,
    in_try: bool,
) -> bool {
    SlotClobberFinder {
        deps,
        dep_props,
        forbid_calls,
        visit_arrow_exprs: true,
        in_try,
    }
    .visit_expr(expr)
    .is_break()
}

fn stmt_clobbers_slot(
    stmt: &Stmt,
    deps: &[String],
    dep_props: &[String],
    forbid_calls: bool,
    in_try: bool,
) -> bool {
    SlotClobberFinder {
        deps,
        dep_props,
        forbid_calls,
        visit_arrow_exprs: false,
        in_try,
    }
    .visit_stmt(stmt)
    .is_break()
}

fn stmt_mentions_local(stmt: &Stmt, target: &str) -> bool {
    ast_util::any_local_expr_in_stmts(std::slice::from_ref(stmt), |e| {
        matches!(e, Expr::Ident(id) if id == target)
            || matches!(
                e,
                Expr::Assign(AssignTarget::Ident(id), _)
                    | Expr::CompoundAssign(_, AssignTarget::Ident(id), _)
                    if id == target
            )
    })
}

fn stmts_clobber_before_known_last(
    stmts: &[Stmt],
    last_idx: usize,
    target: &str,
    deps: &[String],
    dep_props: &[String],
    forbid_calls: bool,
    in_try: bool,
) -> bool {
    if stmts[..last_idx]
        .iter()
        .any(|s| stmt_clobbers_slot(s, deps, dep_props, forbid_calls, in_try))
    {
        return true;
    }
    match &stmts[last_idx] {
        Stmt::If(cond, then_b, else_b) => {
            expr_clobbers_slot(cond, deps, dep_props, forbid_calls, in_try)
                || stmts_clobber_before_last_use(
                    then_b,
                    target,
                    deps,
                    dep_props,
                    forbid_calls,
                    in_try,
                )
                || else_b.as_ref().is_some_and(|eb| {
                    stmts_clobber_before_last_use(eb, target, deps, dep_props, forbid_calls, in_try)
                })
        }
        Stmt::Switch(disc, cases) => {
            if expr_clobbers_slot(disc, deps, dep_props, forbid_calls, in_try) {
                return true;
            }
            let any_case_mentions = cases.iter().any(|case| {
                case.tests()
                    .any(|t| ast_util::expr_mentions_ident(t, target))
                    || case.body().iter().any(|s| stmt_mentions_local(s, target))
            });
            if !any_case_mentions {
                return false;
            }
            let may_fallthrough = cases
                .iter()
                .take(cases.len().saturating_sub(1))
                .any(|case| {
                    !matches!(
                        case.body().last(),
                        Some(Stmt::Break(_) | Stmt::Continue(_) | Stmt::Return(_) | Stmt::Throw(_))
                    )
                });
            if may_fallthrough {
                return stmt_clobbers_slot(&stmts[last_idx], deps, dep_props, forbid_calls, in_try);
            }
            cases.iter().any(|case| {
                case.tests()
                    .any(|t| expr_clobbers_slot(t, deps, dep_props, forbid_calls, in_try))
                    || stmts_clobber_before_last_use(
                        case.body(),
                        target,
                        deps,
                        dep_props,
                        forbid_calls,
                        in_try,
                    )
            })
        }
        Stmt::Block(b) => {
            stmts_clobber_before_last_use(b, target, deps, dep_props, forbid_calls, in_try)
        }
        Stmt::Labeled(_, inner) if matches!(inner.as_ref(), Stmt::Block(_)) => {
            let Stmt::Block(b) = inner.as_ref() else {
                unreachable!()
            };
            stmts_clobber_before_last_use(b, target, deps, dep_props, forbid_calls, in_try)
        }
        Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(_), rhs)) => {
            expr_clobbers_slot(rhs, deps, dep_props, forbid_calls, in_try)
        }
        Stmt::ExprStmt(Expr::Seq(items)) => {
            let Some(last_item) = items
                .iter()
                .rposition(|e| ast_util::expr_mentions_ident(e, target))
            else {
                return false;
            };
            if items[..last_item]
                .iter()
                .any(|e| expr_clobbers_slot(e, deps, dep_props, forbid_calls, in_try))
            {
                return true;
            }
            match &items[last_item] {
                Expr::Assign(AssignTarget::Ident(_), rhs) => {
                    expr_clobbers_slot(rhs, deps, dep_props, forbid_calls, in_try)
                }
                other => expr_clobbers_slot(other, deps, dep_props, forbid_calls, in_try),
            }
        }
        Stmt::Let(_, Some(rhs))
        | Stmt::Const(_, rhs)
        | Stmt::Return(Some(rhs))
        | Stmt::Throw(rhs) => expr_clobbers_slot(rhs, deps, dep_props, forbid_calls, in_try),
        other => stmt_clobbers_slot(other, deps, dep_props, forbid_calls, in_try),
    }
}

fn stmts_clobber_before_last_use(
    stmts: &[Stmt],
    target: &str,
    deps: &[String],
    dep_props: &[String],
    forbid_calls: bool,
    in_try: bool,
) -> bool {
    let Some(last_idx) = stmts.iter().rposition(|s| stmt_mentions_local(s, target)) else {
        return false;
    };
    stmts_clobber_before_known_last(
        stmts,
        last_idx,
        target,
        deps,
        dep_props,
        forbid_calls,
        in_try,
    )
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum SlotProp {
    Buf,
    Off,
    Len,
}

fn match_slot_prop_read(expr: &Expr) -> Option<(&str, SlotProp)> {
    if let Some(name) = ast_util::ident_member(expr, ptr::BUF) {
        Some((name, SlotProp::Buf))
    } else if let Some(name) = ast_util::ident_member(expr, ptr::OFF) {
        Some((name, SlotProp::Off))
    } else if let Some(name) = ast_util::ident_member(expr, ptr::LEN) {
        Some((name, SlotProp::Len))
    } else {
        None
    }
}

fn match_slot_prop_target(target: &AssignTarget) -> Option<(&str, SlotProp)> {
    match target {
        AssignTarget::Member { object: obj, prop } => match obj.as_ref() {
            Expr::Ident(name) if prop == ptr::BUF => Some((name.as_str(), SlotProp::Buf)),
            Expr::Ident(name) if prop == ptr::OFF => Some((name.as_str(), SlotProp::Off)),
            Expr::Ident(name) if prop == ptr::LEN => Some((name.as_str(), SlotProp::Len)),
            _ => None,
        },
        _ => None,
    }
}

#[derive(Default)]
struct SlotUsage {
    writes: usize,
    defs: usize,
    buf_reads: usize,
    off_reads: usize,
    len_reads: usize,
    other: usize,
}

struct SlotScan<'a> {
    usage: HashMap<&'a str, SlotUsage>,
    has_raw: bool,
}

impl SlotScan<'_> {
    #[inline]
    fn entry(&mut self, name: &str) -> Option<&mut SlotUsage> {
        self.usage.get_mut(name)
    }
}

impl LocalUsePolicy for SlotScan<'_> {
    fn on_stmt_write(&mut self, name: &str, rhs: &Expr) -> bool {
        if let Some(u) = self.entry(name) {
            u.writes += 1;
            if u.writes == 1 && u.other == 0 && is_slot_def(name, rhs) {
                u.defs += 1;
            }
        }
        true
    }
    fn on_decl_binding(&mut self, name: &str, kind: LocalWrite<'_>, in_closure: bool) {
        if in_closure || !matches!(kind, LocalWrite::LetUninit) {
            if let Some(u) = self.entry(name) {
                u.other += 1;
            }
        }
    }
    fn match_expr<'a>(&mut self, expr: &'a Expr, _locals: &HashSet<String>) -> LocalUseMatch<'a> {
        if let Some((name, prop)) = match_slot_prop_read(expr) {
            if let Some(u) = self.entry(name) {
                match prop {
                    SlotProp::Buf => u.buf_reads += 1,
                    SlotProp::Off => u.off_reads += 1,
                    SlotProp::Len => u.len_reads += 1,
                }
                return LocalUseMatch::Consumed;
            }
        }
        LocalUseMatch::NoMatch
    }
    fn match_assign_lhs<'a>(
        &mut self,
        lhs: &'a AssignTarget,
        _locals: &HashSet<String>,
    ) -> LocalUseMatch<'a> {
        if let Some((name, _)) = match_slot_prop_target(lhs) {
            if let Some(u) = self.entry(name) {
                u.other += 1;
                return LocalUseMatch::Consumed;
            }
        }
        LocalUseMatch::NoMatch
    }
    fn on_other_use(&mut self, name: &str, _in_closure: bool) {
        if let Some(u) = self.entry(name) {
            u.other += 1;
        }
    }
    fn on_raw(&mut self) {
        self.has_raw = true;
    }
}

struct SlotReadCounter<'a>(&'a str, usize);

impl Visit for SlotReadCounter<'_> {
    fn visit_stmt(&mut self, stmt: &Stmt) {
        if !matches!(stmt, Stmt::FunctionDecl { .. }) {
            walk_stmt(self, stmt);
        }
    }
    fn visit_expr(&mut self, expr: &Expr) {
        if match_slot_prop_read(expr).is_some_and(|(n, _)| n == self.0) {
            self.1 += 1;
        } else if !matches!(expr, Expr::Arrow(..)) {
            walk_expr(self, expr);
        }
    }
}

struct SlotReplacer<'a> {
    name: &'a str,
    buf: &'a Expr,
    off: &'a Expr,
    len: Option<&'a Expr>,
}

impl VisitMut for SlotReplacer<'_> {
    fn visit_stmt_mut(&mut self, stmt: &mut Stmt) {
        if !matches!(stmt, Stmt::FunctionDecl { .. }) {
            walk_stmt_mut(self, stmt);
        }
    }
    fn visit_assign_target_mut(&mut self, target: &mut AssignTarget) {
        walk_assign_target_mut(self, target);
        if let AssignTarget::Index(_, idx) = target {
            simplify_zero_add(idx);
        }
    }
    fn visit_expr_mut(&mut self, expr: &mut Expr) {
        if let Expr::Cond(cond, then_e, else_e) = expr {
            if let Some(k) = is_nonneg_num_lit(self.off) {
                if let Expr::Binary(BinOp::StrictEq, idx, zero) = cond.as_ref() {
                    if ast_util::is_pos_zero(zero)
                        && is_simple_idx(idx)
                        && ast_util::ident_member(then_e, ptr::OFF) == Some(self.name)
                        && matches!(
                            else_e.as_ref(),
                            Expr::Binary(BinOp::Add, l, r)
                                if ast_util::ident_member(l, ptr::OFF) == Some(self.name)
                                    && r.as_ref() == idx.as_ref()
                        )
                    {
                        *expr = if k == 0.0 {
                            (**idx).clone()
                        } else {
                            jsast::binary(BinOp::Add, self.off.clone(), (**idx).clone())
                        };
                        return;
                    }
                }
            }
        }
        if let Some((n, prop)) = match_slot_prop_read(expr) {
            if n == self.name {
                match prop {
                    SlotProp::Buf => {
                        *expr = self.buf.clone();
                        return;
                    }
                    SlotProp::Off => {
                        *expr = self.off.clone();
                        return;
                    }
                    SlotProp::Len => {
                        if let Some(len) = self.len {
                            *expr = len.clone();
                            return;
                        }
                    }
                }
            }
        }
        if !matches!(expr, Expr::Arrow(..)) {
            walk_expr_mut(self, expr);
            if let Expr::Index(_, idx) = expr {
                simplify_zero_add(idx);
            }
        }
    }
}

/// Folds single-assignment local slot objects (`{ $b, $o }`, `{ $b: p.$b, $o: p.$o + n }`, and
/// conditional zero-offset `n === 0 ? p : { $b: p.$b, $o: p.$o + n }`) directly into their
/// buffer/offset expressions when every use of `v` in the function is strictly a read of `v.$b`
/// or `v.$o` within the same block and no dependency is mutated before the last use.
pub(super) fn fold_offset_slot_derefs(body: &mut Vec<Stmt>, locals: &HashSet<String>) {
    let mut usage_map: HashMap<&str, SlotUsage> = HashMap::with_capacity(locals.len());
    for name in locals {
        usage_map.insert(name.as_str(), SlotUsage::default());
    }
    for round in 0..4 {
        if round > 0 {
            for u in usage_map.values_mut() {
                *u = SlotUsage::default();
            }
        }
        let mut scan = SlotScan {
            usage: usage_map,
            has_raw: false,
        };
        ast_util::scan_local_uses(body, locals, &mut scan);
        usage_map = scan.usage;
        if scan.has_raw {
            return;
        }
        let eligible: HashMap<&str, (usize, usize, usize)> = usage_map
            .iter()
            .filter(|(_, u)| {
                u.writes == 1
                    && u.defs == 1
                    && (u.buf_reads + u.off_reads + u.len_reads) >= 1
                    && u.other == 0
            })
            .map(|(&name, u)| (name, (u.buf_reads, u.off_reads, u.len_reads)))
            .collect();
        if eligible.is_empty() {
            return;
        }

        let mut changed = false;
        fn fold_slot_derefs_in_stmts(
            stmts: &mut Vec<Stmt>,
            eligible: &HashMap<&str, (usize, usize, usize)>,
            in_try: bool,
            changed: &mut bool,
        ) {
            let mut i = 0;
            while i < stmts.len() {
                let matched = match &stmts[i] {
                    Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(n), rhs)) => {
                        eligible.get(n.as_str()).and_then(|&(br, or, lr)| {
                            match_slot_def(n, rhs).map(|d| (n.clone(), br, or, lr, d))
                        })
                    }
                    Stmt::Let(n, Some(rhs)) => {
                        eligible.get(n.as_str()).and_then(|&(br, or, lr)| {
                            match_slot_def(n, rhs).map(|d| (n.clone(), br, or, lr, d))
                        })
                    }
                    _ => None,
                };
                let Some((name, buf_reads, off_reads, len_reads, def)) = matched else {
                    i += 1;
                    continue;
                };
                if (len_reads > 0 && def.len.is_none())
                    || (def.cond_off && off_reads > 2)
                    || (matches!(def.off, Expr::Binary(..)) && off_reads > 4)
                    || (matches!(def.buf, Expr::Member(..)) && buf_reads == 0)
                    || (matches!(def.off, Expr::Member(..)) && off_reads == 0)
                    || (matches!(def.len, Some(Expr::Member(..))) && len_reads == 0)
                {
                    i += 1;
                    continue;
                }
                let total = buf_reads + off_reads + len_reads;
                let (mut last_use, mut seen) = (None, 0usize);
                for (j, s) in stmts.iter().enumerate().skip(i + 1) {
                    let mut c = SlotReadCounter(&name, 0);
                    c.visit_stmt(s);
                    if c.1 > 0 {
                        seen += c.1;
                        last_use = Some(j);
                        if seen == total {
                            break;
                        }
                    }
                }
                if let Some(last) = last_use {
                    if seen == total
                        && !stmts_clobber_before_known_last(
                            &stmts[i + 1..=last],
                            last - (i + 1),
                            &name,
                            &def.deps,
                            &def.dep_props,
                            def.forbid_calls,
                            in_try,
                        )
                    {
                        let mut rep = SlotReplacer {
                            name: &name,
                            buf: &def.buf,
                            off: &def.off,
                            len: def.len.as_ref(),
                        };
                        for s in &mut stmts[i + 1..=last] {
                            rep.visit_stmt_mut(s);
                        }
                        stmts.remove(i);
                        *changed = true;
                        continue;
                    }
                }
                i += 1;
            }
            for stmt in stmts.iter_mut() {
                match stmt {
                    Stmt::Block(b) | Stmt::While(_, b) | Stmt::LoopForever(b) => {
                        fold_slot_derefs_in_stmts(b, eligible, in_try, changed);
                    }
                    Stmt::If(_, tb, eb) => {
                        fold_slot_derefs_in_stmts(tb, eligible, in_try, changed);
                        if let Some(eb) = eb {
                            fold_slot_derefs_in_stmts(eb, eligible, in_try, changed);
                        }
                    }
                    Stmt::Switch(_, cases) => {
                        for case in cases {
                            fold_slot_derefs_in_stmts(case.body_mut(), eligible, in_try, changed);
                        }
                    }
                    Stmt::Labeled(_, inner) => {
                        if let Stmt::Block(b) | Stmt::While(_, b) | Stmt::LoopForever(b) =
                            inner.as_mut()
                        {
                            fold_slot_derefs_in_stmts(b, eligible, in_try, changed);
                        } else if let Stmt::Switch(_, cases) = inner.as_mut() {
                            for case in cases {
                                fold_slot_derefs_in_stmts(
                                    case.body_mut(),
                                    eligible,
                                    in_try,
                                    changed,
                                );
                            }
                        }
                    }
                    Stmt::TryCatch { body, handler, .. } => {
                        fold_slot_derefs_in_stmts(body, eligible, true, changed);
                        fold_slot_derefs_in_stmts(handler, eligible, in_try, changed);
                    }
                    _ => {}
                }
            }
        }
        fold_slot_derefs_in_stmts(body, &eligible, false, &mut changed);
        if !changed {
            break;
        }
    }
}

// ---------------------------------------------------------------------------
// fold_sfp_deref_only
// ---------------------------------------------------------------------------

fn is_v_off_index(expr: &Expr, name: &str) -> bool {
    match expr {
        Expr::Member(obj, p) if p == ptr::OFF => {
            matches!(obj.as_ref(), Expr::Ident(n) if n == name)
        }
        Expr::Binary(BinOp::Add | BinOp::Sub, l, r) => {
            is_v_off_index(l, name) && !ast_util::expr_mentions_ident(r, name)
        }
        _ => false,
    }
}

fn is_pure_len_expr(expr: &Expr) -> bool {
    match expr {
        Expr::Ident(_) | Expr::Num(_) => true,
        Expr::Member(obj, _) => is_pure_len_expr(obj),
        _ => false,
    }
}

fn is_proven_fresh_non_refuse_buf(
    expr: &Expr,
    prior_defs: &HashMap<String, Expr>,
    locals: &HashSet<String>,
    write_counts: &HashMap<String, usize>,
    depth: usize,
) -> bool {
    if depth > 4 {
        return false;
    }
    match expr {
        Expr::Array(_) => true,
        Expr::New(ctor, _) => matches!(
            ctor.as_ref(),
            Expr::Ident(name)
                if matches!(
                    name.as_str(),
                    "Array"
                        | "Int8Array"
                        | "Uint8Array"
                        | "Uint8ClampedArray"
                        | "Int16Array"
                        | "Uint16Array"
                        | "Int32Array"
                        | "Uint32Array"
                        | "Float32Array"
                        | "Float64Array"
                        | "BigInt64Array"
                        | "BigUint64Array"
                )
        ),
        Expr::Member(obj, prop) if prop == "buf" => matches!(
            ast_util::rt_shim_call(obj),
            Some((
                ShimHelper::NvWithCapU8
                    | ShimHelper::NvWithCapI8
                    | ShimHelper::NvWithCapU16
                    | ShimHelper::NvWithCapI16
                    | ShimHelper::NvWithCapU32
                    | ShimHelper::NvWithCapI32
                    | ShimHelper::NvWithCapF32
                    | ShimHelper::NvWithCapF64
                    | ShimHelper::NvZeroedU8
                    | ShimHelper::NvZeroedI8
                    | ShimHelper::NvZeroedU16
                    | ShimHelper::NvZeroedI16
                    | ShimHelper::NvZeroedU32
                    | ShimHelper::NvZeroedI32
                    | ShimHelper::NvZeroedF32
                    | ShimHelper::NvZeroedF64,
                _
            ))
        ),
        Expr::Ident(name) => {
            if name.ends_with("$buf") && !locals.contains(name) && !write_counts.contains_key(name)
            {
                return true;
            }
            prior_defs.get(name).is_some_and(|def| {
                is_proven_fresh_non_refuse_buf(def, prior_defs, locals, write_counts, depth + 1)
            })
        }
        _ => false,
    }
}

fn is_proven_numeric_off(
    expr: &Expr,
    prior_defs: &HashMap<String, Expr>,
    locals: &HashSet<String>,
    write_counts: &HashMap<String, usize>,
    depth: usize,
) -> bool {
    if depth > 4 {
        return false;
    }
    match expr {
        Expr::Num(n) => n.is_finite(),
        Expr::Binary(BinOp::UShr, _, _) => true,
        Expr::Binary(
            BinOp::Add
            | BinOp::Sub
            | BinOp::Mul
            | BinOp::Div
            | BinOp::Rem
            | BinOp::BitAnd
            | BinOp::BitOr
            | BinOp::BitXor
            | BinOp::Shl
            | BinOp::Shr,
            l,
            r,
        ) => {
            is_proven_numeric_off(l, prior_defs, locals, write_counts, depth + 1)
                && is_proven_numeric_off(r, prior_defs, locals, write_counts, depth + 1)
        }
        Expr::Unary(UnOp::Neg | UnOp::BitNot, inner) => {
            is_proven_numeric_off(inner, prior_defs, locals, write_counts, depth + 1)
        }
        Expr::Cond(_, t, e) => {
            is_proven_numeric_off(t, prior_defs, locals, write_counts, depth + 1)
                && is_proven_numeric_off(e, prior_defs, locals, write_counts, depth + 1)
        }
        Expr::Ident(name) => {
            if (name.ends_with("$off") || name.ends_with("$len"))
                && !locals.contains(name)
                && !write_counts.contains_key(name)
            {
                return true;
            }
            prior_defs.get(name).is_some_and(|def| {
                is_proven_numeric_off(def, prior_defs, locals, write_counts, depth + 1)
            })
        }
        _ => ast_util::math_call(expr).is_some(),
    }
}

/// Proves `p` in `__rt.sfp(p, len)` is a direct non-refuse numeric-offset slot (never a
/// string-keyed field slot `{ $b: obj, $o: "x" }`, raw address/number, or `_unscale_refuse_of`
/// view) so eliding `__rt.sfp` to `p` preserves exact runtime behavior.
fn is_proven_numeric_slot(
    p: &Expr,
    len: &Expr,
    prior_defs: &HashMap<String, Expr>,
    locals: &HashSet<String>,
    write_counts: &HashMap<String, usize>,
    depth: usize,
) -> bool {
    if depth > 4 {
        return false;
    }
    match p {
        Expr::Object(entries) => {
            let mut buf_expr = None;
            let mut off_expr = None;
            for (k, v) in entries {
                if k == ptr::BUF {
                    buf_expr = Some(v);
                } else if k == ptr::OFF {
                    off_expr = Some(v);
                } else if k == ptr::SCALE {
                    return false;
                }
            }
            let (Some(buf), Some(off)) = (buf_expr, off_expr) else {
                return false;
            };
            let off_ok = is_proven_numeric_off(off, prior_defs, locals, write_counts, depth + 1);
            let buf_ok =
                is_proven_fresh_non_refuse_buf(buf, prior_defs, locals, write_counts, depth + 1)
                    || (ast_util::is_pos_zero(len)
                        && matches!(buf, Expr::Array(_) | Expr::Object(_) | Expr::New(..)));
            off_ok && buf_ok
        }
        Expr::Cond(_, t, e) => {
            is_proven_numeric_slot(t, len, prior_defs, locals, write_counts, depth + 1)
                && is_proven_numeric_slot(e, len, prior_defs, locals, write_counts, depth + 1)
        }
        Expr::Ident(name) => prior_defs.get(name).is_some_and(|def| {
            is_proven_numeric_slot(def, len, prior_defs, locals, write_counts, depth + 1)
        }),
        _ => false,
    }
}

fn extract_slot_buf_off<'a>(
    p: &'a Expr,
    prior_defs: &'a HashMap<String, Expr>,
    depth: usize,
) -> Option<(&'a Expr, &'a Expr)> {
    if depth > 4 {
        return None;
    }
    match p {
        Expr::Object(entries) => {
            let mut buf_expr = None;
            let mut off_expr = None;
            for (k, v) in entries {
                if k == ptr::BUF {
                    buf_expr = Some(v);
                } else if k == ptr::OFF {
                    off_expr = Some(v);
                } else if k != ptr::LEN {
                    return None;
                }
            }
            let (Some(buf), Some(off)) = (buf_expr, off_expr) else {
                return None;
            };
            (jsast::is_droppable(buf) && jsast::is_droppable(off)).then_some((buf, off))
        }
        Expr::Ident(name) => prior_defs
            .get(name)
            .and_then(|def| extract_slot_buf_off(def, prior_defs, depth + 1)),
        _ => None,
    }
}

fn rewrite_sfp_stmts(
    stmts: &mut [Stmt],
    deref_only: &HashMap<String, bool>,
    locals: &HashSet<String>,
    write_counts: &HashMap<String, usize>,
    inherited_defs: &HashMap<String, Expr>,
) {
    let mut prior_defs = inherited_defs.clone();
    let try_rewrite_sfp = |expr: &mut Expr, reads_len: bool, prior_defs: &HashMap<String, Expr>| {
        if let Some((ShimHelper::Sfp, [ArgOrElem::Value(p), ArgOrElem::Value(len)])) =
            ast_util::rt_shim_call(expr)
        {
            if (jsast::is_droppable(len) || is_pure_len_expr(len))
                && is_proven_numeric_slot(p, len, prior_defs, locals, write_counts, 0)
            {
                if reads_len {
                    if let Some((buf, off)) = extract_slot_buf_off(p, prior_defs, 0) {
                        *expr = ptr::fat_slice(buf.clone(), off.clone(), len.clone());
                    }
                } else {
                    *expr = p.clone();
                }
            }
        }
    };
    for stmt in stmts.iter_mut() {
        let mut single_def: Option<(String, Expr)> = None;
        let mut handled = false;
        match stmt {
            Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(n), rhs)) => {
                if let Some(&reads_len) = deref_only.get(n.as_str()) {
                    try_rewrite_sfp(rhs, reads_len, &prior_defs);
                    handled = true;
                } else if write_counts.get(n.as_str()).copied() == Some(1) {
                    single_def = Some((n.clone(), (**rhs).clone()));
                }
            }
            Stmt::Let(name, Some(init)) | Stmt::Const(name, init) => {
                if let Some(&reads_len) = deref_only.get(name.as_str()) {
                    try_rewrite_sfp(init, reads_len, &prior_defs);
                    handled = true;
                } else if write_counts.get(name.as_str()).copied() == Some(1) {
                    single_def = Some((name.clone(), init.clone()));
                }
            }
            Stmt::Lets(decls) => {
                for (name, init) in decls.iter() {
                    if let Some(init) = init {
                        if write_counts.get(name.as_str()).copied() == Some(1) {
                            prior_defs.insert(name.clone(), init.clone());
                        }
                    }
                }
                handled = true;
            }
            Stmt::FunctionDecl { .. } => {
                handled = true;
            }
            _ => {}
        }
        if let Some((k, v)) = single_def {
            prior_defs.insert(k, v);
        }
        if handled {
            continue;
        }
        match stmt {
            Stmt::Block(b) => {
                rewrite_sfp_stmts(b, deref_only, locals, write_counts, &prior_defs);
            }
            Stmt::If(_, tb, eb) => {
                rewrite_sfp_stmts(tb, deref_only, locals, write_counts, &prior_defs);
                if let Some(eb) = eb {
                    rewrite_sfp_stmts(eb, deref_only, locals, write_counts, &prior_defs);
                }
            }
            Stmt::While(_, b) | Stmt::LoopForever(b) => {
                rewrite_sfp_stmts(b, deref_only, locals, write_counts, &prior_defs);
            }
            Stmt::Switch(_, cases) => {
                for case in cases {
                    rewrite_sfp_stmts(
                        case.body_mut(),
                        deref_only,
                        locals,
                        write_counts,
                        &prior_defs,
                    );
                }
            }
            Stmt::Labeled(_, inner) => match inner.as_mut() {
                Stmt::Block(b) | Stmt::While(_, b) | Stmt::LoopForever(b) => {
                    rewrite_sfp_stmts(b, deref_only, locals, write_counts, &prior_defs);
                }
                Stmt::Switch(_, cases) => {
                    for case in cases {
                        rewrite_sfp_stmts(
                            case.body_mut(),
                            deref_only,
                            locals,
                            write_counts,
                            &prior_defs,
                        );
                    }
                }
                _ => {}
            },
            Stmt::TryCatch { body, handler, .. } => {
                rewrite_sfp_stmts(body, deref_only, locals, write_counts, &prior_defs);
                rewrite_sfp_stmts(handler, deref_only, locals, write_counts, &prior_defs);
            }
            _ => {}
        }
    }
}

/// Eliminates `__rt.sfp(ptr, len)` allocations on single-assignment locals whose only uses are
/// element dereferences `v.$b[v.$o ...]` or non-escaping `v.$b`/`v.$o`/`v.$l` reads and whose
/// pointer operand `ptr` is proven to be a non-refuse numeric-offset slot.
pub(super) fn fold_sfp_deref_only(body: &mut [Stmt], locals: &HashSet<String>) {
    #[derive(Default)]
    struct SfpUsage {
        writes: usize,
        sfp_writes: usize,
        reads: usize,
        other: usize,
        reads_len: bool,
    }
    struct SfpScan<'a> {
        usage: HashMap<&'a str, SfpUsage>,
        has_raw: bool,
    }
    impl SfpScan<'_> {
        #[inline]
        fn entry(&mut self, name: &str) -> Option<&mut SfpUsage> {
            self.usage.get_mut(name)
        }

        fn match_index<'e>(&mut self, obj: &'e Expr, idx: &'e Expr) -> LocalUseMatch<'e> {
            if let Some(name) = ast_util::ident_member(obj, ptr::BUF) {
                if let Some(u) = self.usage.get_mut(name) {
                    if is_v_off_index(idx, name) {
                        u.reads += 1;
                        return match idx {
                            Expr::Binary(_, _, r) => LocalUseMatch::ConsumedAndVisit(r),
                            _ => LocalUseMatch::Consumed,
                        };
                    }
                }
            }
            LocalUseMatch::NoMatch
        }
    }
    impl LocalUsePolicy for SfpScan<'_> {
        fn on_stmt_write(&mut self, name: &str, rhs: &Expr) -> bool {
            if let Some(u) = self.entry(name) {
                u.writes += 1;
                if u.writes == 1
                    && u.other == 0
                    && matches!(
                        ast_util::rt_shim_call(rhs),
                        Some((ShimHelper::Sfp, [ArgOrElem::Value(_), ArgOrElem::Value(_)]))
                    )
                {
                    u.sfp_writes += 1;
                }
            }
            true
        }
        fn on_decl_binding(&mut self, name: &str, kind: LocalWrite<'_>, in_closure: bool) {
            if in_closure || !matches!(kind, LocalWrite::LetUninit) {
                if let Some(u) = self.entry(name) {
                    u.other += 1;
                }
            }
        }
        fn match_assign_lhs<'a>(
            &mut self,
            lhs: &'a AssignTarget,
            _locals: &HashSet<String>,
        ) -> LocalUseMatch<'a> {
            if let AssignTarget::Index(obj, idx) = lhs {
                return self.match_index(obj, idx);
            }
            if let Some((name, _)) = match_slot_prop_target(lhs) {
                if let Some(u) = self.entry(name) {
                    u.other += 1;
                    return LocalUseMatch::Consumed;
                }
            }
            LocalUseMatch::NoMatch
        }
        fn match_expr<'a>(
            &mut self,
            expr: &'a Expr,
            _locals: &HashSet<String>,
        ) -> LocalUseMatch<'a> {
            if let Expr::Index(obj, idx) = expr {
                let m = self.match_index(obj, idx);
                if !matches!(m, LocalUseMatch::NoMatch) {
                    return m;
                }
            }
            if let Some((name, prop)) = match_slot_prop_read(expr) {
                if let Some(u) = self.entry(name) {
                    u.reads += 1;
                    if prop == SlotProp::Len {
                        u.reads_len = true;
                    }
                    return LocalUseMatch::Consumed;
                }
            }
            LocalUseMatch::NoMatch
        }
        fn on_other_use(&mut self, name: &str, _in_closure: bool) {
            if let Some(u) = self.entry(name) {
                u.other += 1;
            }
        }
        fn on_raw(&mut self) {
            self.has_raw = true;
        }
    }

    let mut usage: HashMap<&str, SfpUsage> = HashMap::with_capacity(locals.len());
    for name in locals {
        usage.insert(name.as_str(), SfpUsage::default());
    }
    let mut scan = SfpScan {
        usage,
        has_raw: false,
    };
    ast_util::scan_local_uses(body, locals, &mut scan);
    if scan.has_raw {
        return;
    }
    let deref_only: HashMap<String, bool> = scan
        .usage
        .into_iter()
        .filter(|(_, u)| u.writes == 1 && u.sfp_writes == 1 && u.other == 0)
        .map(|(name, u)| (name.to_owned(), u.reads_len))
        .collect();
    if deref_only.is_empty() {
        return;
    }

    // Track write counts across the whole function so we only trust single-assignment local
    // definitions that strictly precede the `__rt.sfp` site in the same lexical scope.
    let mut write_counts: HashMap<String, usize> = HashMap::new();
    let write_scan =
        ast_util::visit_local_writes_stmts_with(body, WriteScanMode::ALL, |name, kind, _| {
            if !matches!(kind, LocalWrite::LetUninit) {
                *write_counts.entry(name.to_owned()).or_default() += 1;
            }
        });
    if write_scan.has_raw {
        return;
    }

    let empty_defs = HashMap::new();
    rewrite_sfp_stmts(body, &deref_only, locals, &write_counts, &empty_defs);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_offset_slot_and_sfp_deref_folds_work_and_guard_mutations() {
        let mut zbody = vec![
            jsast::assign_stmt(
                jsast::AssignTarget::ident("p"),
                ptr::slot(
                    jsast::id("a"),
                    jsast::binary(BinOp::Add, jsast::num(0.0), jsast::id("i")),
                ),
            ),
            jsast::assign_stmt(
                jsast::AssignTarget::ident("z"),
                jsast::binary(BinOp::Add, jsast::num(0.0), jsast::id("s")),
            ),
        ];
        fold_zero_offset_arith(&mut zbody);
        let zjs = jsast::stmt_to_string(&Stmt::Block(zbody));
        assert!(
            zjs.contains("p = { $b: a, $o: i };") && zjs.contains("z = 0 + s;"),
            "{zjs}"
        );

        let slot_obj = ptr::slot(
            ptr::slot_buf(jsast::id("p")),
            jsast::binary(BinOp::Add, ptr::slot_off(jsast::id("p")), jsast::id("i")),
        );
        let slot_deref = |slot: &str| ptr::slot_element(jsast::id(slot));
        let locals: HashSet<String> = ["b", "q", "slot", "s", "out"]
            .into_iter()
            .map(str::to_owned)
            .collect();
        let mut body = vec![
            jsast::assign_stmt(
                jsast::AssignTarget::ident("b"),
                jsast::array(vec![
                    jsast::num(1.0),
                    jsast::num(2.0),
                    jsast::num(3.0),
                    jsast::num(4.0),
                ]),
            ),
            jsast::assign_stmt(
                jsast::AssignTarget::ident("q"),
                ptr::slot(jsast::id("b"), jsast::num(0.0)),
            ),
            jsast::assign_stmt(jsast::AssignTarget::ident("slot"), slot_obj.clone()),
            jsast::assign_stmt(jsast::AssignTarget::ident("out"), slot_deref("slot")),
            jsast::assign_stmt(
                jsast::AssignTarget::ident("s"),
                ast_util::call_rt(ShimHelper::Sfp, vec![jsast::id("q"), jsast::num(4.0)]),
            ),
            Stmt::Return(Some(jsast::binary(
                BinOp::Add,
                jsast::id("out"),
                jsast::index(
                    ptr::slot_buf(jsast::id("s")),
                    jsast::binary(BinOp::Add, ptr::slot_off(jsast::id("s")), jsast::id("i")),
                ),
            ))),
        ];
        fold_offset_slot_derefs(&mut body, &locals);
        fold_sfp_deref_only(&mut body, &locals);
        let printed = jsast::stmt_to_string(&Stmt::Block(body));
        assert!(
            printed.contains("p.$b[p.$o + i]")
                && !printed.contains("slot =")
                && !printed.contains("__rt.sfp"),
            "{printed}"
        );

        let mut mutated = vec![
            jsast::assign_stmt(jsast::AssignTarget::ident("slot"), slot_obj),
            jsast::assign_stmt(jsast::AssignTarget::ident("i"), jsast::num(9.0)),
            Stmt::Return(Some(slot_deref("slot"))),
        ];
        fold_offset_slot_derefs(&mut mutated, &locals);
        assert!(jsast::stmt_to_string(&Stmt::Block(mutated)).contains("slot ="));
    }

    #[test]
    fn folds_conditional_zero_offset_slot_chain_and_guards_clobbers() {
        let mk_cond_offset = |base: &str, n: &str| {
            jsast::cond(
                jsast::binary(BinOp::StrictEq, jsast::id(n), jsast::num(0.0)),
                jsast::id(base),
                ptr::slot(
                    ptr::slot_buf(jsast::id(base)),
                    jsast::binary(BinOp::Add, ptr::slot_off(jsast::id(base)), jsast::id(n)),
                ),
            )
        };
        let locals: HashSet<String> = ["l", "o", "f", "j", "i"]
            .into_iter()
            .map(str::to_owned)
            .collect();

        // 1. `Vec::extend_from_slice` / `inline_ta_copy_nonoverlapping` pattern:
        //    `l = { $b: a.buf, $o: 0 }; o = n === 0 ? l : { $b: l.$b, $o: l.$o + n };
        //     i = __rt.sfp(p, e);
        //     if (e > 0) { f = o.$b; j = o.$o; __rt.copy_nonoverlapping({ $b: f, $o: j }, i, e); }`
        //    Both `l` and `o` must collapse completely to `f = a.buf; j = n;`.
        let mut extend_body = vec![
            jsast::assign_stmt(
                jsast::AssignTarget::ident("l"),
                ptr::slot(jsast::member(jsast::id("a"), "buf"), jsast::num(0.0)),
            ),
            jsast::assign_stmt(jsast::AssignTarget::ident("o"), mk_cond_offset("l", "n")),
            jsast::assign_stmt(
                jsast::AssignTarget::ident("i"),
                ast_util::call_rt(ShimHelper::Sfp, vec![jsast::id("p"), jsast::id("e")]),
            ),
            Stmt::If(
                jsast::binary(BinOp::Gt, jsast::id("e"), jsast::num(0.0)),
                vec![
                    jsast::assign_stmt(
                        jsast::AssignTarget::ident("f"),
                        ptr::slot_buf(jsast::id("o")),
                    ),
                    jsast::assign_stmt(
                        jsast::AssignTarget::ident("j"),
                        ptr::slot_off(jsast::id("o")),
                    ),
                    Stmt::ExprStmt(ast_util::call_rt(
                        ShimHelper::CopyNonoverlapping,
                        vec![
                            ptr::slot(jsast::id("f"), jsast::id("j")),
                            jsast::id("i"),
                            jsast::id("e"),
                        ],
                    )),
                ],
                None,
            ),
        ];
        fold_offset_slot_derefs(&mut extend_body, &locals);
        let ext_js = jsast::stmt_to_string(&Stmt::Block(extend_body));
        assert!(
            ext_js.contains("f = a.buf;")
                && ext_js.contains("j = n;")
                && !ext_js.contains("l =")
                && !ext_js.contains("o ="),
            "expected both l and o slot wrappers folded away:\n{ext_js}"
        );

        // 2. Unknown base param `p`: preserves zero-offset guard on `$o` so string field keys
        //    `{ $b: obj, $o: "x" }` stay exact when `n === 0`, while eliminating `{ $b, $o }`.
        let mut param_body = vec![
            jsast::assign_stmt(jsast::AssignTarget::ident("o"), mk_cond_offset("p", "n")),
            jsast::assign_stmt(
                jsast::AssignTarget::ident("f"),
                ptr::slot_buf(jsast::id("o")),
            ),
            jsast::assign_stmt(
                jsast::AssignTarget::ident("j"),
                ptr::slot_off(jsast::id("o")),
            ),
        ];
        fold_offset_slot_derefs(&mut param_body, &locals);
        let param_js = jsast::stmt_to_string(&Stmt::Block(param_body));
        assert!(
            param_js.contains("f = p.$b;")
                && param_js.contains("j = n === 0 ? p.$o : p.$o + n;")
                && !param_js.contains("o ="),
            "expected unknown-base conditional slot folded soundly:\n{param_js}"
        );

        // 3. Negative: mutating call (`grow(a)`) before `f = o.$b` must block folding `l`.
        let mut call_body = vec![
            jsast::assign_stmt(
                jsast::AssignTarget::ident("l"),
                ptr::slot(jsast::member(jsast::id("a"), "buf"), jsast::num(0.0)),
            ),
            Stmt::ExprStmt(jsast::call(jsast::id("grow"), vec![jsast::id("a")])),
            jsast::assign_stmt(
                jsast::AssignTarget::ident("f"),
                ptr::slot_buf(jsast::id("l")),
            ),
            jsast::assign_stmt(
                jsast::AssignTarget::ident("j"),
                ptr::slot_off(jsast::id("l")),
            ),
        ];
        fold_offset_slot_derefs(&mut call_body, &locals);
        assert!(
            jsast::stmt_to_string(&Stmt::Block(call_body)).contains("l ="),
            "mutating call before read must block folding a.buf"
        );

        // 4. Negative: aliased property write (`other.buf = newBuf`) before read blocks folding.
        let mut alias_body = vec![
            jsast::assign_stmt(
                jsast::AssignTarget::ident("l"),
                ptr::slot(jsast::member(jsast::id("a"), "buf"), jsast::num(0.0)),
            ),
            jsast::assign_stmt(
                jsast::AssignTarget::member(jsast::id("other"), "buf"),
                jsast::id("nb"),
            ),
            jsast::assign_stmt(
                jsast::AssignTarget::ident("f"),
                ptr::slot_buf(jsast::id("l")),
            ),
            jsast::assign_stmt(
                jsast::AssignTarget::ident("j"),
                ptr::slot_off(jsast::id("l")),
            ),
        ];
        fold_offset_slot_derefs(&mut alias_body, &locals);
        assert!(
            jsast::stmt_to_string(&Stmt::Block(alias_body)).contains("l ="),
            "aliased .buf write must block folding a.buf"
        );

        // 5. Negative: mutating `o.$o += 1` or `o.$o = 5` must NOT fold `o`.
        let mut lhs_mut = vec![
            jsast::assign_stmt(jsast::AssignTarget::ident("o"), mk_cond_offset("p", "n")),
            Stmt::ExprStmt(jsast::compound_assign(
                jsast::CompoundOp::Add,
                AssignTarget::member(jsast::id("o"), ptr::OFF),
                jsast::num(1.0),
            )),
            jsast::assign_stmt(
                jsast::AssignTarget::ident("f"),
                ptr::slot_buf(jsast::id("o")),
            ),
        ];
        fold_offset_slot_derefs(&mut lhs_mut, &locals);
        assert!(
            jsast::stmt_to_string(&Stmt::Block(lhs_mut)).contains("o ="),
            "LHS compound mutation of o.$o must block folding"
        );
    }

    #[test]
    fn fold_sfp_rejects_unproven_or_non_numeric_slots_and_guards_dynamic_writes_and_try_panic() {
        let locals: HashSet<String> = ["q", "s", "l", "f", "j"]
            .into_iter()
            .map(str::to_owned)
            .collect();
        let sfp_deref_ret = || {
            Stmt::Return(Some(jsast::index(
                ptr::slot_buf(jsast::id("s")),
                jsast::binary(BinOp::Add, ptr::slot_off(jsast::id("s")), jsast::id("i")),
            )))
        };

        // 1. Unknown param `p` must NOT fold `__rt.sfp(p, 4)` (could be string field slot, raw addr, or scaled view).
        let mut unknown_p = vec![
            jsast::assign_stmt(
                AssignTarget::ident("s"),
                ast_util::call_rt(ShimHelper::Sfp, vec![jsast::id("p"), jsast::num(4.0)]),
            ),
            sfp_deref_ret(),
        ];
        fold_sfp_deref_only(&mut unknown_p, &locals);
        assert!(
            jsast::stmt_to_string(&Stmt::Block(unknown_p)).contains("__rt.sfp"),
            "unknown param must not fold __rt.sfp"
        );

        // 2. String-keyed field slot `{ $b: obj, $o: "x" }` must NOT fold.
        let mut str_field_slot = vec![
            jsast::assign_stmt(
                AssignTarget::ident("q"),
                ptr::slot(jsast::id("obj"), jsast::string("x")),
            ),
            jsast::assign_stmt(
                AssignTarget::ident("s"),
                ast_util::call_rt(ShimHelper::Sfp, vec![jsast::id("q"), jsast::num(1.0)]),
            ),
            sfp_deref_ret(),
        ];
        fold_sfp_deref_only(&mut str_field_slot, &locals);
        assert!(
            jsast::stmt_to_string(&Stmt::Block(str_field_slot)).contains("__rt.sfp"),
            "string-keyed field slot must not fold __rt.sfp"
        );

        // 3. Raw numeric address `q = 4096` must NOT fold.
        let mut raw_addr = vec![
            jsast::assign_stmt(AssignTarget::ident("q"), jsast::num(4096.0)),
            jsast::assign_stmt(
                AssignTarget::ident("s"),
                ast_util::call_rt(ShimHelper::Sfp, vec![jsast::id("q"), jsast::num(1.0)]),
            ),
            sfp_deref_ret(),
        ];
        fold_sfp_deref_only(&mut raw_addr, &locals);
        assert!(
            jsast::stmt_to_string(&Stmt::Block(raw_addr)).contains("__rt.sfp"),
            "raw numeric address must not fold __rt.sfp"
        );

        // 4. Non-fresh buffer `{ $b: raw_view.$b, $o: 0 }` could be an unscale-refuse view -> must NOT fold.
        let mut non_fresh = vec![
            jsast::assign_stmt(
                AssignTarget::ident("q"),
                ptr::slot(ptr::slot_buf(jsast::id("raw_view")), jsast::num(0.0)),
            ),
            jsast::assign_stmt(
                AssignTarget::ident("s"),
                ast_util::call_rt(ShimHelper::Sfp, vec![jsast::id("q"), jsast::num(4.0)]),
            ),
            sfp_deref_ret(),
        ];
        fold_sfp_deref_only(&mut non_fresh, &locals);
        assert!(
            jsast::stmt_to_string(&Stmt::Block(non_fresh)).contains("__rt.sfp"),
            "non-fresh buffer slot must not fold __rt.sfp"
        );

        // 5. Dynamic `other[k] = nb` can alias `.buf` -> blocks `fold_offset_slot_derefs`.
        let mut dyn_index_body = vec![
            jsast::assign_stmt(
                AssignTarget::ident("l"),
                ptr::slot(jsast::member(jsast::id("a"), "buf"), jsast::num(0.0)),
            ),
            jsast::assign_stmt(
                AssignTarget::index(jsast::id("other"), jsast::id("k")),
                jsast::id("nb"),
            ),
            jsast::assign_stmt(AssignTarget::ident("f"), ptr::slot_buf(jsast::id("l"))),
            jsast::assign_stmt(AssignTarget::ident("j"), ptr::slot_off(jsast::id("l"))),
        ];
        fold_offset_slot_derefs(&mut dyn_index_body, &locals);
        assert!(
            jsast::stmt_to_string(&Stmt::Block(dyn_index_body)).contains("l ="),
            "dynamic index write must block folding a.buf"
        );

        // 6. Panic callee inside `Stmt::TryCatch { body }` can unwind to a catch handler -> blocks folding.
        let mut try_panic_body = vec![
            jsast::assign_stmt(
                AssignTarget::ident("l"),
                ptr::slot(jsast::member(jsast::id("a"), "buf"), jsast::num(0.0)),
            ),
            Stmt::TryCatch {
                body: vec![Stmt::ExprStmt(jsast::call(
                    jsast::id("core$panicking$panic"),
                    vec![jsast::id("a")],
                ))],
                binding: "e".to_owned(),
                handler: vec![],
            },
            jsast::assign_stmt(AssignTarget::ident("f"), ptr::slot_buf(jsast::id("l"))),
            jsast::assign_stmt(AssignTarget::ident("j"), ptr::slot_off(jsast::id("l"))),
        ];
        fold_offset_slot_derefs(&mut try_panic_body, &locals);
        assert!(
            jsast::stmt_to_string(&Stmt::Block(try_panic_body)).contains("l ="),
            "panic callee inside try must block folding a.buf"
        );
    }

    #[test]
    fn folds_fat_slice_literal_and_sfp_on_flat_slice_param_lanes() {
        let locals: HashSet<String> = ["g", "p", "s", "out_b", "out_o", "out_l", "elem"]
            .into_iter()
            .map(str::to_owned)
            .collect();

        // 1. `fold_sfp_deref_only` folds `__rt.sfp({ $b: a$buf, $o: a$off + g }, h)` when `a$buf`
        //    and `a$off` are read-only flat-slice param lanes and `g` is proven numeric, both with
        //    and without `s.$l` reads, and `fold_offset_slot_derefs` scalarizes `{ $b, $o, $l }`.
        let mut with_len = vec![
            jsast::assign_stmt(
                AssignTarget::ident("g"),
                jsast::binary(BinOp::UShr, jsast::id("idx"), jsast::num(0.0)),
            ),
            jsast::assign_stmt(
                AssignTarget::ident("p"),
                ptr::slot(
                    jsast::id("a$buf"),
                    jsast::binary(BinOp::Add, jsast::id("a$off"), jsast::id("g")),
                ),
            ),
            jsast::assign_stmt(
                AssignTarget::ident("s"),
                ast_util::call_rt(ShimHelper::Sfp, vec![jsast::id("p"), jsast::id("h")]),
            ),
            jsast::assign_stmt(AssignTarget::ident("out_b"), ptr::slot_buf(jsast::id("s"))),
            jsast::assign_stmt(AssignTarget::ident("out_o"), ptr::slot_off(jsast::id("s"))),
            jsast::assign_stmt(AssignTarget::ident("out_l"), ptr::slot_len(jsast::id("s"))),
            jsast::assign_stmt(
                AssignTarget::ident("elem"),
                jsast::index(
                    ptr::slot_buf(jsast::id("s")),
                    jsast::binary(BinOp::Add, ptr::slot_off(jsast::id("s")), jsast::num(1.0)),
                ),
            ),
        ];
        fold_sfp_deref_only(&mut with_len, &locals);
        let after_sfp = jsast::stmt_to_string(&Stmt::Block(with_len.clone()));
        assert!(
            !after_sfp.contains("__rt.sfp"),
            "flat-slice param __rt.sfp with $b/$o/$l reads must fold:\n{after_sfp}"
        );
        fold_offset_slot_derefs(&mut with_len, &locals);
        let after_slot = jsast::stmt_to_string(&Stmt::Block(with_len));
        assert!(
            !after_slot.contains("s = {") && after_slot.contains("out_l = h"),
            "3-field fat-slice literal must scalarize $b/$o/$l reads:\n{after_slot}"
        );
        assert!(
            after_slot.contains("elem = a$buf[a$off + g + 1]")
                || after_slot.contains("elem = a$buf[(a$off + g) + 1]"),
            "indexed deref must scalarize cleanly:\n{after_slot}"
        );

        // 2. Negative: mutating `s.$l = 0` must block folding `__rt.sfp`!
        let mut mut_len = vec![
            jsast::assign_stmt(
                AssignTarget::ident("p"),
                ptr::slot(jsast::id("a$buf"), jsast::id("a$off")),
            ),
            jsast::assign_stmt(
                AssignTarget::ident("s"),
                ast_util::call_rt(ShimHelper::Sfp, vec![jsast::id("p"), jsast::id("h")]),
            ),
            jsast::assign_stmt(
                AssignTarget::member(jsast::id("s"), ptr::LEN),
                jsast::num(0.0),
            ),
            Stmt::Return(Some(ptr::slot_len(jsast::id("s")))),
        ];
        fold_sfp_deref_only(&mut mut_len, &locals);
        assert!(
            jsast::stmt_to_string(&Stmt::Block(mut_len)).contains("__rt.sfp"),
            "mutating s.$l must block fold_sfp_deref_only"
        );
    }
}
