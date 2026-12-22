//! Fresh zero-initialized integer `TypedArray` zero-fill loop elision.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use mires_jsast::jsast::{self, ArgOrElem, AssignTarget, BinOp, CompoundOp, Expr, Stmt, Visit};
use mires_runtime::rt_helper::ShimHelper;

use super::super::super::ast_util::{
    exact_f64_lit, exact_int_lit, exact_u32, expr_has_call, expr_has_side_effect, expr_reads_ident,
    rt_shim_call, scan_local_rw_usage, visit_local_writes_expr_with, LocalRwSummary, WriteScanMode,
};
use super::super::fold::{is_already_i32_expr, is_guaranteed_int_expr};
use super::{
    fresh_zero_int_typed_array_len, is_finite_num_lit, is_numeric_compound_op,
    is_pure_numeric_expr, is_valid_plain_obj_lit, static_ident_prop_expr, static_ident_prop_target,
    visit_ident_reads_expr, visit_ident_reads_stmt,
};

fn is_ident_plus_one(expr: &Expr, var: &str) -> bool {
    matches!(
        expr,
        Expr::Binary(BinOp::Add, l, r)
            if (matches!(l.as_ref(), Expr::Ident(id) if id == var) && exact_int_lit(r) == Some(1))
                || (matches!(r.as_ref(), Expr::Ident(id) if id == var) && exact_int_lit(l) == Some(1))
    )
}

fn match_unit_step_inc(expr: &Expr) -> Option<&str> {
    match expr {
        Expr::CompoundAssign(CompoundOp::Add, AssignTarget::Ident(var), rhs)
            if exact_int_lit(rhs) == Some(1) =>
        {
            Some(var.as_str())
        }
        Expr::Assign(AssignTarget::Ident(var), rhs) => {
            let inner = match rhs.as_ref() {
                Expr::Binary(BinOp::UShr | BinOp::BitOr, l, r) if exact_int_lit(r) == Some(0) => {
                    l.as_ref()
                }
                other => other,
            };
            is_ident_plus_one(inner, var).then_some(var.as_str())
        }
        _ => None,
    }
}

fn match_pure_numeric_self_update(expr: &Expr) -> Option<&str> {
    match expr {
        Expr::Assign(AssignTarget::Ident(var), rhs)
            if is_pure_numeric_expr(rhs, Some((var.as_str(), None))) =>
        {
            Some(var.as_str())
        }
        Expr::CompoundAssign(op, AssignTarget::Ident(var), rhs)
            if is_numeric_compound_op(*op)
                && is_pure_numeric_expr(rhs, Some((var.as_str(), None))) =>
        {
            Some(var.as_str())
        }
        _ => None,
    }
}

fn collect_self_update_only_locals(
    body: &[Stmt],
    local_names: &HashSet<String>,
    rw: &LocalRwSummary,
) -> BTreeSet<String> {
    let mut cands: BTreeSet<String> = local_names
        .iter()
        .filter(|n| {
            rw.usage
                .get(*n)
                .is_some_and(|u| u.reads >= 1 && !u.in_closure && !u.shadowed)
        })
        .cloned()
        .collect();
    if cands.is_empty() {
        return cands;
    }

    struct Scan<'a> {
        cands: &'a mut BTreeSet<String>,
    }
    impl Visit for Scan<'_> {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            if self.cands.is_empty() {
                return;
            }
            match stmt {
                Stmt::FunctionDecl { .. } => {}
                Stmt::ExprStmt(Expr::Seq(arms)) => {
                    for arm in arms {
                        if match_pure_numeric_self_update(arm).is_none() {
                            self.visit_expr(arm);
                        }
                    }
                }
                Stmt::ExprStmt(expr) => {
                    if match_pure_numeric_self_update(expr).is_none() {
                        self.visit_expr(expr);
                    }
                }
                _ => jsast::walk_stmt(self, stmt),
            }
        }
        fn visit_expr(&mut self, expr: &Expr) {
            if self.cands.is_empty() {
                return;
            }
            match expr {
                Expr::Arrow(..) => {}
                Expr::Ident(id) => {
                    self.cands.remove(id);
                }
                Expr::Assign(lhs, rhs) => {
                    jsast::walk_assign_target(self, lhs);
                    self.visit_expr(rhs);
                }
                Expr::CompoundAssign(_, lhs, rhs) => {
                    if let AssignTarget::Ident(id) = lhs {
                        self.cands.remove(id);
                    } else {
                        jsast::walk_assign_target(self, lhs);
                    }
                    self.visit_expr(rhs);
                }
                _ => jsast::walk_expr(self, expr),
            }
        }
    }

    Scan { cands: &mut cands }.visit_stmts(body);
    cands
}

fn resolve_const_u32<'a>(
    expr: &'a Expr,
    tracker: &ZeroFillTracker,
) -> Option<(u32, Option<&'a str>)> {
    if let Some(n) = exact_u32(expr) {
        return (n <= i32::MAX as u32).then_some((n, None));
    }
    if let Expr::Ident(id) = expr {
        let &n = tracker.known_const_u32.get(id.as_str())?;
        return (n <= i32::MAX as u32).then_some((n, Some(id.as_str())));
    }
    None
}

fn match_continue_cond<'a>(
    cond: &'a Expr,
    tracker: &ZeroFillTracker,
) -> Option<(&'a str, u32, Option<&'a str>)> {
    let Expr::Binary(op, lhs, rhs) = cond else {
        return None;
    };
    let (idx, bound, bound_var) = match (op, lhs.as_ref(), rhs.as_ref()) {
        (BinOp::StrictNe | BinOp::Ne | BinOp::Lt, Expr::Ident(id), val)
        | (BinOp::StrictNe | BinOp::Ne | BinOp::Gt, val, Expr::Ident(id)) => {
            let (n, bv) = resolve_const_u32(val, tracker)?;
            (id.as_str(), n, bv)
        }
        (BinOp::Le, Expr::Ident(id), val) | (BinOp::Ge, val, Expr::Ident(id)) => {
            let (n, bv) = resolve_const_u32(val, tracker)?;
            (id.as_str(), n.checked_add(1)?, bv)
        }
        _ => return None,
    };
    (bound <= i32::MAX as u32 && bound_var != Some(idx)).then_some((idx, bound, bound_var))
}

fn match_exit_cond<'a>(
    cond: &'a Expr,
    tracker: &ZeroFillTracker,
) -> Option<(&'a str, u32, Option<&'a str>)> {
    let Expr::Binary(op, lhs, rhs) = cond else {
        return None;
    };
    let (idx, bound, bound_var) = match (op, lhs.as_ref(), rhs.as_ref()) {
        (BinOp::StrictEq | BinOp::Eq | BinOp::Ge, Expr::Ident(id), val)
        | (BinOp::StrictEq | BinOp::Eq | BinOp::Le, val, Expr::Ident(id)) => {
            let (n, bv) = resolve_const_u32(val, tracker)?;
            (id.as_str(), n, bv)
        }
        (BinOp::Gt, Expr::Ident(id), val) | (BinOp::Lt, val, Expr::Ident(id)) => {
            let (n, bv) = resolve_const_u32(val, tracker)?;
            (id.as_str(), n.checked_add(1)?, bv)
        }
        _ => return None,
    };
    (bound <= i32::MAX as u32 && bound_var != Some(idx)).then_some((idx, bound, bound_var))
}

struct CountedLoopParts<'a> {
    idx_var: &'a str,
    index_alias: Option<&'a str>,
    bound: u32,
    bound_var: Option<&'a str>,
    header_copy_stmt: Option<&'a Stmt>,
    cond: &'a Expr,
    fill_body: &'a [Stmt],
    exit_tail: &'a [Stmt],
}

fn has_target_loop_transfer_or_raw(stmts: &[Stmt], outer_lbl: Option<&str>) -> bool {
    struct Scan<'a> {
        outer_lbl: Option<&'a str>,
        loop_depth: usize,
        switch_depth: usize,
        outer_shadowed: usize,
        found: bool,
    }
    impl Scan<'_> {
        fn scan_stmts(&mut self, stmts: &[Stmt]) {
            for s in stmts {
                if self.found {
                    return;
                }
                self.scan_stmt(s);
            }
        }
        fn scan_stmt(&mut self, stmt: &Stmt) {
            if self.found {
                return;
            }
            match stmt {
                Stmt::FunctionDecl { .. } => {}
                Stmt::Break(None) => {
                    if self.loop_depth == 0 && self.switch_depth == 0 {
                        self.found = true;
                    }
                }
                Stmt::Continue(None) => {
                    if self.loop_depth == 0 {
                        self.found = true;
                    }
                }
                Stmt::Break(Some(lbl)) | Stmt::Continue(Some(lbl)) => {
                    if self.outer_shadowed == 0 && self.outer_lbl == Some(lbl.as_str()) {
                        self.found = true;
                    }
                }
                Stmt::Block(b) => self.scan_stmts(b),
                Stmt::If(c, tb, eb) => {
                    self.scan_expr(c);
                    self.scan_stmts(tb);
                    if let Some(e) = eb {
                        self.scan_stmts(e);
                    }
                }
                Stmt::While(c, b) => {
                    self.scan_expr(c);
                    self.loop_depth += 1;
                    self.scan_stmts(b);
                    self.loop_depth -= 1;
                }
                Stmt::LoopForever(b) => {
                    self.loop_depth += 1;
                    self.scan_stmts(b);
                    self.loop_depth -= 1;
                }
                Stmt::Switch(d, cases) => {
                    self.scan_expr(d);
                    self.switch_depth += 1;
                    for c in cases {
                        for test in c.tests() {
                            self.scan_expr(test);
                        }
                        self.scan_stmts(c.body());
                    }
                    self.switch_depth -= 1;
                }
                Stmt::Labeled(lbl, inner) => {
                    let shadows = self.outer_lbl == Some(lbl.as_str());
                    if shadows {
                        self.outer_shadowed += 1;
                    }
                    self.scan_stmt(inner);
                    if shadows {
                        self.outer_shadowed -= 1;
                    }
                }
                Stmt::TryCatch { body, handler, .. } => {
                    self.scan_stmts(body);
                    self.scan_stmts(handler);
                }
                _ => jsast::walk_stmt(self, stmt),
            }
        }
        fn scan_expr(&mut self, expr: &Expr) {
            if self.found {
                return;
            }
            if matches!(expr, Expr::Raw(_)) {
                self.found = true;
                return;
            }
            if !matches!(expr, Expr::Arrow(..)) {
                jsast::walk_expr(self, expr);
            }
        }
    }
    impl Visit for Scan<'_> {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            self.scan_stmt(stmt);
        }
        fn visit_expr(&mut self, expr: &Expr) {
            self.scan_expr(expr);
        }
    }
    let mut scan = Scan {
        outer_lbl,
        loop_depth: 0,
        switch_depth: 0,
        outer_shadowed: 0,
        found: false,
    };
    scan.scan_stmts(stmts);
    scan.found
}

fn is_trivia_stmt(stmt: &Stmt) -> bool {
    matches!(stmt, Stmt::Loc(_) | Stmt::Comment(_))
}

/// Matches a loop exit block that unconditionally leaves the loop without ever continuing or
/// falling through back to the header, returning the statements to run in place of the loop
/// (with any trailing `break` targeting this loop stripped).
fn extract_unconditional_loop_exit<'a>(
    stmts: &'a [Stmt],
    outer_lbl: Option<&str>,
) -> Option<&'a [Stmt]> {
    let last_idx = stmts.iter().rposition(|s| !is_trivia_stmt(s))?;
    let prefix = &stmts[..last_idx];
    let last = &stmts[last_idx];
    if prefix.iter().any(|s| {
        matches!(
            s,
            Stmt::Let(..) | Stmt::Lets(..) | Stmt::Const(..) | Stmt::FunctionDecl { .. }
        )
    }) {
        return None;
    }
    if has_target_loop_transfer_or_raw(prefix, outer_lbl) {
        return None;
    }
    match last {
        Stmt::Break(b_lbl) if b_lbl.as_deref().is_none_or(|l| Some(l) == outer_lbl) => Some(prefix),
        Stmt::Return(_) | Stmt::Throw(_)
            if !has_target_loop_transfer_or_raw(std::slice::from_ref(last), outer_lbl) =>
        {
            Some(&stmts[..=last_idx])
        }
        _ => None,
    }
}

fn extract_loop_forever_parts<'a>(
    body: &'a [Stmt],
    outer_lbl: Option<&str>,
    tracker: &ZeroFillTracker,
) -> Option<CountedLoopParts<'a>> {
    let first_idx = body.iter().position(|s| !is_trivia_stmt(s))?;
    // Allow an optional leading `tmp = idx;` copy at the top of `for (;;)` before the header `if`.
    let (header_copy, if_idx) = match &body[first_idx] {
        Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(alias), rhs)) => {
            if let Expr::Ident(src) = rhs.as_ref() {
                if alias != src {
                    let next_idx = body[first_idx + 1..]
                        .iter()
                        .position(|s| !is_trivia_stmt(s))
                        .map(|rel| first_idx + 1 + rel)?;
                    (
                        Some((alias.as_str(), src.as_str(), &body[first_idx])),
                        next_idx,
                    )
                } else {
                    (None, first_idx)
                }
            } else {
                (None, first_idx)
            }
        }
        _ => (None, first_idx),
    };
    let resolve_header_idx =
        |cond_var: &'a str| -> Option<(&'a str, Option<&'a str>, Option<&'a Stmt>)> {
            match header_copy {
                Some((alias, src, copy_stmt)) => {
                    (cond_var == alias).then_some((src, Some(alias), Some(copy_stmt)))
                }
                None => Some((cond_var, None, None)),
            }
        };

    let has_later_exec = body[if_idx + 1..].iter().any(|s| !is_trivia_stmt(s));
    if !has_later_exec {
        if let Stmt::If(cond, then_b, Some(else_b)) = &body[if_idx] {
            if let Some(exit_tail) = extract_unconditional_loop_exit(else_b, outer_lbl) {
                let (cond_var, bound, bound_var) = match_continue_cond(cond, tracker)?;
                let (idx_var, index_alias, header_copy_stmt) = resolve_header_idx(cond_var)?;
                return Some(CountedLoopParts {
                    idx_var,
                    index_alias,
                    bound,
                    bound_var,
                    header_copy_stmt,
                    cond,
                    fill_body: then_b.as_slice(),
                    exit_tail,
                });
            }
            if let Some(exit_tail) = extract_unconditional_loop_exit(then_b, outer_lbl) {
                let (cond_var, bound, bound_var) = match_exit_cond(cond, tracker)?;
                let (idx_var, index_alias, header_copy_stmt) = resolve_header_idx(cond_var)?;
                return Some(CountedLoopParts {
                    idx_var,
                    index_alias,
                    bound,
                    bound_var,
                    header_copy_stmt,
                    cond,
                    fill_body: else_b.as_slice(),
                    exit_tail,
                });
            }
        }
        return None;
    }
    if let Stmt::If(exit_cond, then_b, None) = &body[if_idx] {
        if let Some(exit_tail) = extract_unconditional_loop_exit(then_b, outer_lbl) {
            let (cond_var, bound, bound_var) = match_exit_cond(exit_cond, tracker)?;
            let (idx_var, index_alias, header_copy_stmt) = resolve_header_idx(cond_var)?;
            return Some(CountedLoopParts {
                idx_var,
                index_alias,
                bound,
                bound_var,
                header_copy_stmt,
                cond: exit_cond,
                fill_body: &body[if_idx + 1..],
                exit_tail,
            });
        }
    }
    None
}

fn extract_counted_loop_parts<'a>(
    stmt: &'a Stmt,
    tracker: &ZeroFillTracker,
) -> Option<CountedLoopParts<'a>> {
    match stmt {
        Stmt::While(cond, body) => {
            let (idx_var, bound, bound_var) = match_continue_cond(cond, tracker)?;
            Some(CountedLoopParts {
                idx_var,
                index_alias: None,
                bound,
                bound_var,
                header_copy_stmt: None,
                cond,
                fill_body: body.as_slice(),
                exit_tail: &[],
            })
        }
        Stmt::LoopForever(body) => extract_loop_forever_parts(body, None, tracker),
        Stmt::Labeled(lbl, inner) => match inner.as_ref() {
            Stmt::While(cond, body) => {
                let (idx_var, bound, bound_var) = match_continue_cond(cond, tracker)?;
                Some(CountedLoopParts {
                    idx_var,
                    index_alias: None,
                    bound,
                    bound_var,
                    header_copy_stmt: None,
                    cond,
                    fill_body: body.as_slice(),
                    exit_tail: &[],
                })
            }
            Stmt::LoopForever(body) => {
                extract_loop_forever_parts(body, Some(lbl.as_str()), tracker)
            }
            _ => None,
        },
        _ => None,
    }
}

fn flatten_expr_stmts(stmts: &[Stmt]) -> Option<Vec<&Expr>> {
    let mut out = Vec::new();
    for stmt in stmts {
        match stmt {
            Stmt::Loc(_) | Stmt::Comment(_) => {}
            Stmt::ExprStmt(Expr::Seq(arms)) => out.extend(arms.iter()),
            Stmt::ExprStmt(expr) => out.push(expr),
            _ => return None,
        }
    }
    Some(out)
}

fn is_killed_straight_line_after(stmts: &[Stmt], loop_idx: usize, var: &str) -> bool {
    for stmt in &stmts[loop_idx + 1..] {
        match stmt {
            Stmt::Comment(_) | Stmt::Loc(_) => {}
            Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(dst), rhs)) if dst == var => {
                return !expr_reads_ident(rhs, var);
            }
            Stmt::ExprStmt(Expr::Seq(arms)) => {
                for arm in arms {
                    if let Expr::Assign(AssignTarget::Ident(dst), rhs) = arm {
                        if dst == var {
                            return !expr_reads_ident(rhs, var);
                        }
                    }
                    if expr_reads_ident(arm, var) {
                        return false;
                    }
                }
            }
            Stmt::ExprStmt(expr) => {
                if expr_reads_ident(expr, var) {
                    return false;
                }
            }
            Stmt::Let(dst, init) => {
                if let Some(rhs) = init {
                    if expr_reads_ident(rhs, var) {
                        return false;
                    }
                }
                if dst == var {
                    return true;
                }
            }
            Stmt::Const(dst, rhs) => {
                if expr_reads_ident(rhs, var) {
                    return false;
                }
                if dst == var {
                    return true;
                }
            }
            Stmt::Lets(decls) => {
                for (dst, init) in decls {
                    if let Some(rhs) = init {
                        if expr_reads_ident(rhs, var) {
                            return false;
                        }
                    }
                    if dst == var {
                        return true;
                    }
                }
            }
            _ => return false,
        }
    }
    false
}

#[derive(Clone, Debug, Eq, PartialEq)]
enum FreshTaSource {
    Local(String),
    ObjField(String, String),
}

impl FreshTaSource {
    fn refers_to(&self, name: &str) -> bool {
        match self {
            Self::Local(id) => id == name,
            Self::ObjField(obj, _) => obj == name,
        }
    }
}

#[derive(Default)]
struct ZeroFillTracker {
    fresh_zero_ta: BTreeMap<String, u32>,
    fresh_obj_ta_field: BTreeMap<(String, String), u32>,
    ta_obj_alias: BTreeMap<String, (String, String)>,
    slot_ta_source: BTreeMap<String, FreshTaSource>,
    known_zero_obj_field: BTreeSet<(String, String)>,
    pure_slot_wrapper_def: BTreeSet<String>,
    known_zero: BTreeSet<String>,
    known_const_u32: BTreeMap<String, u32>,
    known_num: BTreeSet<String>,
}

impl ZeroFillTracker {
    fn clear_all(&mut self) {
        self.clear_arrays();
        self.known_zero.clear();
        self.known_const_u32.clear();
        self.known_num.clear();
    }

    fn clear_arrays(&mut self) {
        self.fresh_zero_ta.clear();
        self.fresh_obj_ta_field.clear();
        self.ta_obj_alias.clear();
        self.slot_ta_source.clear();
        self.known_zero_obj_field.clear();
        self.pure_slot_wrapper_def.clear();
    }

    fn invalidate_slot_wrappers_by<F: Fn(&FreshTaSource) -> bool>(&mut self, pred: F) {
        let doomed: Vec<String> = self
            .slot_ta_source
            .iter()
            .filter(|(_, src)| pred(src))
            .map(|(w, _)| w.clone())
            .collect();
        for w in doomed {
            self.slot_ta_source.remove(&w);
            self.pure_slot_wrapper_def.remove(&w);
            self.fresh_obj_ta_field.retain(|(o, _), _| o != &w);
            self.known_zero_obj_field.retain(|(o, _)| o != &w);
        }
    }

    fn rebind_ident(&mut self, name: &str) {
        self.known_zero.remove(name);
        self.known_const_u32.remove(name);
        self.known_num.remove(name);
        self.fresh_zero_ta.remove(name);
        self.ta_obj_alias.remove(name);
        self.slot_ta_source.remove(name);
        self.pure_slot_wrapper_def.remove(name);
        self.fresh_obj_ta_field.retain(|(obj, _), _| obj != name);
        self.known_zero_obj_field.retain(|(obj, _)| obj != name);
        // Existing aliases (`t = g.array`, `e = { $b: c, $o: 0 }`) still point to the old array
        // even if `g` or `c` is rebound; just unlink them from `name`.
        self.ta_obj_alias.retain(|_, (obj, _)| obj != name);
        self.slot_ta_source.retain(|_, src| !src.refers_to(name));
    }

    fn mutate_or_escape_ident(&mut self, name: &str) {
        if let Some(src) = self.slot_ta_source.remove(name) {
            match src {
                FreshTaSource::Local(base) => {
                    self.fresh_zero_ta.remove(&base);
                    self.invalidate_slot_wrappers_by(
                        |s| matches!(s, FreshTaSource::Local(b) if b == &base),
                    );
                }
                FreshTaSource::ObjField(obj, prop) => {
                    self.invalidate_obj_field(&obj, &prop);
                }
            }
        }
        if let Some(key) = self.ta_obj_alias.remove(name) {
            self.invalidate_obj_field(&key.0, &key.1);
        }
        self.fresh_zero_ta.remove(name);
        self.pure_slot_wrapper_def.remove(name);
        self.invalidate_slot_wrappers_by(|src| src.refers_to(name));
        let obj_aliases: Vec<String> = self
            .ta_obj_alias
            .iter()
            .filter(|(_, (obj, _))| obj == name)
            .map(|(alias, _)| alias.clone())
            .collect();
        for alias in obj_aliases {
            self.ta_obj_alias.remove(&alias);
            self.fresh_zero_ta.remove(&alias);
        }
        self.fresh_obj_ta_field.retain(|(obj, _), _| obj != name);
        self.known_zero_obj_field.retain(|(obj, _)| obj != name);
    }

    fn invalidate_obj_field(&mut self, obj: &str, prop: &str) {
        self.fresh_obj_ta_field
            .remove(&(obj.to_owned(), prop.to_owned()));
        self.known_zero_obj_field
            .remove(&(obj.to_owned(), prop.to_owned()));
        let aliases: Vec<String> = self
            .ta_obj_alias
            .iter()
            .filter(|(_, (o, p))| o == obj && p == prop)
            .map(|(alias, _)| alias.clone())
            .collect();
        for alias in aliases {
            self.ta_obj_alias.remove(&alias);
            self.fresh_zero_ta.remove(&alias);
        }
        self.invalidate_slot_wrappers_by(
            |src| matches!(src, FreshTaSource::ObjField(o, p) if o == obj && p == prop),
        );
    }

    fn invalidate_mentioned_arrays(&mut self, expr: &Expr) {
        if self.fresh_zero_ta.is_empty() && self.fresh_obj_ta_field.is_empty() {
            return;
        }
        struct MentionScan<'a> {
            found: &'a mut BTreeSet<String>,
        }
        impl Visit for MentionScan<'_> {
            fn visit_stmt(&mut self, stmt: &Stmt) {
                if !matches!(stmt, Stmt::FunctionDecl { .. }) {
                    jsast::walk_stmt(self, stmt);
                }
            }
            fn visit_expr(&mut self, expr: &Expr) {
                if matches!(expr, Expr::Arrow(..)) {
                    return;
                }
                if let Expr::Ident(id) = expr {
                    self.found.insert(id.clone());
                }
                jsast::walk_expr(self, expr);
            }
        }
        let mut found = BTreeSet::new();
        MentionScan { found: &mut found }.visit_expr(expr);
        for name in found {
            self.mutate_or_escape_ident(&name);
        }
    }

    fn is_eligible_local(name: &str, ctx: &ZeroFillCtx<'_>) -> bool {
        ctx.local_names.contains(name)
            && ctx
                .rw
                .usage
                .get(name)
                .is_none_or(|u| !u.in_closure && !u.shadowed)
    }

    fn expr_is_known_zero(&self, expr: &Expr) -> bool {
        exact_int_lit(expr) == Some(0)
            || matches!(expr, Expr::Ident(id) if self.known_zero.contains(id.as_str()))
    }

    /// Resolves `expr` to a currently tracked fresh zero-initialized integer TypedArray
    /// `(optional_source_link, len)` when `expr` is either a direct `new <IntTA>(N)`, a tracked
    /// local ident `c`, or a tracked object property `g.array` (never aliasing `dst`).
    fn resolve_fresh_zero_ta_ref(
        &self,
        expr: &Expr,
        dst: &str,
        ctx: &ZeroFillCtx<'_>,
    ) -> Option<(Option<FreshTaSource>, u32)> {
        if let Some(len) = fresh_zero_int_typed_array_len(expr, ctx.local_names) {
            return Some((None, len));
        }
        if let Expr::Ident(id) = expr {
            if id != dst {
                let &len = self.fresh_zero_ta.get(id.as_str())?;
                return Some((Some(FreshTaSource::Local(id.clone())), len));
            }
        }
        if let Some((obj, prop)) = static_ident_prop_expr(expr) {
            if obj != dst {
                let &len = self
                    .fresh_obj_ta_field
                    .get(&(obj.to_owned(), prop.to_owned()))?;
                return Some((
                    Some(FreshTaSource::ObjField(obj.to_owned(), prop.to_owned())),
                    len,
                ));
            }
        }
        None
    }

    /// Matches a zero-offset slot or slice wrapper over a fresh zero-initialized integer
    /// TypedArray:
    /// - `{ $b: <fresh TA>, $o: 0 }` or `{ $b: <fresh TA>, $o: 0, $l: <pure_num> }`
    /// - `__rt.sfp({ $b: <fresh TA>, $o: 0 }, <finite_num>)`
    /// - 2-arg `__rt.slice_from_parts({ $b: <fresh TA>, $o: 0 }, <finite_num>)` (no `byte` arg).
    fn match_fresh_zero_slot_wrapper(
        &self,
        rhs: &Expr,
        dst: &str,
        ctx: &ZeroFillCtx<'_>,
    ) -> Option<(Option<FreshTaSource>, u32)> {
        let match_slot_obj = |entries: &[(jsast::PropKey, Expr)],
                              allow_len: bool|
         -> Option<(Option<FreshTaSource>, u32)> {
            if !is_valid_plain_obj_lit(entries) {
                return None;
            }
            let mut buf_expr = None;
            let mut off_ok = false;
            for (k, v) in entries {
                if k == mires_jsast::ptr::BUF {
                    buf_expr = Some(v);
                } else if k == mires_jsast::ptr::OFF {
                    off_ok = self.expr_is_known_zero(v);
                } else if allow_len && k == mires_jsast::ptr::LEN {
                    if !is_finite_num_lit(v)
                        && !matches!(v, Expr::Ident(id) if self.known_num.contains(id.as_str()))
                    {
                        return None;
                    }
                } else {
                    return None;
                }
            }
            if !off_ok {
                return None;
            }
            self.resolve_fresh_zero_ta_ref(buf_expr?, dst, ctx)
        };

        if let Expr::Object(entries) = rhs {
            return match_slot_obj(entries, true);
        }
        if let Some((helper, args)) = rt_shim_call(rhs) {
            if matches!(helper, ShimHelper::Sfp | ShimHelper::SliceFromParts) {
                if let [ArgOrElem::Value(Expr::Object(entries)), ArgOrElem::Value(len_expr)] = args
                {
                    if is_finite_num_lit(len_expr) {
                        return match_slot_obj(entries, false);
                    }
                }
            }
        }
        None
    }

    fn record_assign(
        &mut self,
        dst: &str,
        rhs: &Expr,
        standalone_stmt: bool,
        ctx: &ZeroFillCtx<'_>,
    ) {
        if let Some(len) = fresh_zero_int_typed_array_len(rhs, ctx.local_names) {
            self.rebind_ident(dst);
            if Self::is_eligible_local(dst, ctx) {
                self.fresh_zero_ta.insert(dst.to_owned(), len);
            }
            return;
        }
        if let Some((src, len)) = self.match_fresh_zero_slot_wrapper(rhs, dst, ctx) {
            self.rebind_ident(dst);
            if Self::is_eligible_local(dst, ctx) {
                self.fresh_obj_ta_field
                    .insert((dst.to_owned(), mires_jsast::ptr::BUF.to_owned()), len);
                self.known_zero_obj_field
                    .insert((dst.to_owned(), mires_jsast::ptr::OFF.to_owned()));
                if let Some(s) = src {
                    self.slot_ta_source.insert(dst.to_owned(), s);
                }
                if standalone_stmt
                    && ctx
                        .rw
                        .usage
                        .get(dst)
                        .is_some_and(|u| u.writes == 1 && !u.in_closure && !u.shadowed)
                {
                    self.pure_slot_wrapper_def.insert(dst.to_owned());
                }
            }
            return;
        }
        if let Expr::Object(entries) = rhs {
            if is_valid_plain_obj_lit(entries)
                && entries.iter().all(|(_, v)| {
                    fresh_zero_int_typed_array_len(v, ctx.local_names).is_some()
                        || !expr_has_side_effect(v)
                })
            {
                for (_, v) in entries {
                    if fresh_zero_int_typed_array_len(v, ctx.local_names).is_none() {
                        self.invalidate_mentioned_arrays(v);
                    }
                }
                self.rebind_ident(dst);
                if Self::is_eligible_local(dst, ctx) {
                    for (k, v) in entries {
                        if let Some(len) = fresh_zero_int_typed_array_len(v, ctx.local_names) {
                            self.fresh_obj_ta_field
                                .insert((dst.to_owned(), k.as_str().to_owned()), len);
                        } else if self.expr_is_known_zero(v) {
                            self.known_zero_obj_field
                                .insert((dst.to_owned(), k.as_str().to_owned()));
                        }
                    }
                }
                return;
            }
        }
        if let Some((obj, prop)) = static_ident_prop_expr(rhs) {
            if dst != obj {
                if let Some(&len) = self
                    .fresh_obj_ta_field
                    .get(&(obj.to_owned(), prop.to_owned()))
                {
                    self.rebind_ident(dst);
                    if Self::is_eligible_local(dst, ctx) {
                        self.fresh_zero_ta.insert(dst.to_owned(), len);
                        self.ta_obj_alias
                            .insert(dst.to_owned(), (obj.to_owned(), prop.to_owned()));
                    }
                    return;
                }
            }
        }
        if let Some(val) = exact_u32(rhs).filter(|&n| n <= i32::MAX as u32) {
            self.rebind_ident(dst);
            if Self::is_eligible_local(dst, ctx) {
                self.known_const_u32.insert(dst.to_owned(), val);
                self.known_num.insert(dst.to_owned());
                if val == 0 {
                    self.known_zero.insert(dst.to_owned());
                }
            }
            return;
        }
        if is_finite_num_lit(rhs) {
            self.rebind_ident(dst);
            if Self::is_eligible_local(dst, ctx) {
                self.known_num.insert(dst.to_owned());
            }
            return;
        }

        if expr_has_call(rhs) {
            self.clear_arrays();
        } else {
            self.invalidate_mentioned_arrays(rhs);
        }
        let mut written = Vec::new();
        visit_local_writes_expr_with(rhs, WriteScanMode::ALL, |name, _, _| {
            written.push(name.to_owned());
        });
        for name in written {
            self.rebind_ident(&name);
        }
        self.rebind_ident(dst);
        if (is_already_i32_expr(rhs) || is_guaranteed_int_expr(rhs))
            && Self::is_eligible_local(dst, ctx)
        {
            self.known_num.insert(dst.to_owned());
        }
    }

    fn record_expr(&mut self, expr: &Expr, standalone_stmt: bool, ctx: &ZeroFillCtx<'_>) {
        match expr {
            Expr::Seq(arms) => {
                for arm in arms {
                    self.record_expr(arm, false, ctx);
                }
            }
            Expr::Assign(AssignTarget::Ident(dst), rhs) => {
                self.record_assign(dst, rhs, standalone_stmt, ctx);
            }
            Expr::Assign(lhs, rhs)
                if static_ident_prop_target(lhs).is_some()
                    && !expr_has_call(rhs)
                    && !expr_has_side_effect(rhs) =>
            {
                self.invalidate_mentioned_arrays(rhs);
                if let Some((obj, prop)) = static_ident_prop_target(lhs) {
                    self.invalidate_obj_field(obj, prop);
                }
            }
            _ => {
                if expr_has_call(expr) {
                    self.clear_arrays();
                } else {
                    self.invalidate_mentioned_arrays(expr);
                }
                let mut written = Vec::new();
                visit_local_writes_expr_with(expr, WriteScanMode::ALL, |name, _, _| {
                    written.push(name.to_owned());
                });
                for name in written {
                    self.rebind_ident(&name);
                }
            }
        }
    }

    fn record_stmt(&mut self, stmt: &Stmt, ctx: &ZeroFillCtx<'_>) {
        match stmt {
            Stmt::Comment(_) | Stmt::Loc(_) => {}
            Stmt::Let(dst, None) => self.rebind_ident(dst),
            Stmt::Let(dst, Some(rhs)) | Stmt::Const(dst, rhs) => {
                self.record_assign(dst, rhs, false, ctx);
            }
            Stmt::Lets(decls) => {
                for (dst, init) in decls {
                    if let Some(rhs) = init {
                        self.record_assign(dst, rhs, false, ctx);
                    } else {
                        self.rebind_ident(dst);
                    }
                }
            }
            Stmt::ExprStmt(expr) => self.record_expr(expr, true, ctx),
            _ => self.clear_all(),
        }
    }
}

struct ZeroFillCtx<'a> {
    local_names: &'a HashSet<String>,
    rw: &'a LocalRwSummary,
    self_update_only: &'a BTreeSet<String>,
    deleted_reads: HashMap<String, usize>,
}

struct ZeroFillReplacement {
    set_idx: Option<(String, u32)>,
    exit_tail: Vec<Stmt>,
    deleted_reads: HashMap<String, usize>,
    dead_slot_wrappers: Vec<String>,
}

fn match_zero_offset_index<'a>(
    key: &'a Expr,
    idx_var: &str,
    index_alias: Option<&str>,
    tracker: &ZeroFillTracker,
) -> Option<Option<&'a str>> {
    let is_idx = |expr: &Expr| -> bool {
        matches!(expr, Expr::Ident(k) if k == idx_var || index_alias == Some(k.as_str()))
    };
    let check_zero = |expr: &'a Expr| -> Option<Option<&'a str>> {
        if exact_int_lit(expr) == Some(0) {
            Some(None)
        } else if let Expr::Ident(z) = expr {
            (z != idx_var
                && index_alias != Some(z.as_str())
                && tracker.known_zero.contains(z.as_str()))
            .then_some(Some(z.as_str()))
        } else if let Some((obj, prop)) = static_ident_prop_expr(expr) {
            (obj != idx_var
                && index_alias != Some(obj)
                && tracker
                    .known_zero_obj_field
                    .contains(&(obj.to_owned(), prop.to_owned())))
            .then_some(None)
        } else {
            None
        }
    };
    if is_idx(key) {
        return Some(None);
    }
    if let Expr::Binary(BinOp::Add, lhs, rhs) = key {
        if is_idx(lhs) {
            return check_zero(rhs);
        }
        if is_idx(rhs) {
            return check_zero(lhs);
        }
    }
    None
}

/// Matches a two-op clamped/saturating unit-step increment emitted by Rust `saturating_add(1)`:
/// `tmp = idx + 1; idx = tmp > MAX ? MAX : tmp < MIN ? MIN : tmp;` (or MIN/MAX arms swapped),
/// where `bound <= MAX` and `MIN <= 0` so the clamp never saturates during `0 <= idx < bound`.
fn match_saturating_unit_step_inc<'a>(
    op0: &'a Expr,
    op1: &'a Expr,
    idx_var: &str,
    bound: u32,
) -> Option<&'a str> {
    let Expr::Assign(AssignTarget::Ident(tmp), rhs0) = op0 else {
        return None;
    };
    if tmp == idx_var || !is_ident_plus_one(rhs0, idx_var) {
        return None;
    }
    let Expr::Assign(AssignTarget::Ident(dst), rhs1) = op1 else {
        return None;
    };
    if dst != idx_var {
        return None;
    }
    let match_upper = |cond: &Expr, then_e: &Expr| -> bool {
        let Some(max_val) = exact_f64_lit(then_e) else {
            return false;
        };
        if !max_val.is_finite() || max_val < f64::from(bound) {
            return false;
        }
        matches!(
            cond,
            Expr::Binary(BinOp::Gt | BinOp::Ge, l, r)
                if matches!(l.as_ref(), Expr::Ident(id) if id == tmp)
                    && exact_f64_lit(r) == Some(max_val)
        ) || matches!(
            cond,
            Expr::Binary(BinOp::Lt | BinOp::Le, l, r)
                if matches!(r.as_ref(), Expr::Ident(id) if id == tmp)
                    && exact_f64_lit(l) == Some(max_val)
        )
    };
    let match_lower = |cond: &Expr, then_e: &Expr| -> bool {
        let Some(min_val) = exact_f64_lit(then_e) else {
            return false;
        };
        if !min_val.is_finite() || min_val > 0.0 {
            return false;
        }
        matches!(
            cond,
            Expr::Binary(BinOp::Lt | BinOp::Le, l, r)
                if matches!(l.as_ref(), Expr::Ident(id) if id == tmp)
                    && exact_f64_lit(r) == Some(min_val)
        ) || matches!(
            cond,
            Expr::Binary(BinOp::Gt | BinOp::Ge, l, r)
                if matches!(r.as_ref(), Expr::Ident(id) if id == tmp)
                    && exact_f64_lit(l) == Some(min_val)
        )
    };
    let Expr::Cond(c1, t1, e1) = rhs1.as_ref() else {
        return None;
    };
    let Expr::Cond(c2, t2, e2) = e1.as_ref() else {
        return None;
    };
    if !matches!(e2.as_ref(), Expr::Ident(id) if id == tmp) {
        return None;
    }
    let ok = (match_upper(c1, t1) && match_lower(c2, t2))
        || (match_lower(c1, t1) && match_upper(c2, t2));
    ok.then_some(tmp.as_str())
}

fn try_match_zero_fill_loop(
    stmts: &[Stmt],
    loop_idx: usize,
    in_try: bool,
    tracker: &ZeroFillTracker,
    ctx: &ZeroFillCtx<'_>,
) -> Option<ZeroFillReplacement> {
    let stmt = &stmts[loop_idx];
    let parts = extract_counted_loop_parts(stmt, tracker)?;
    let idx_var = parts.idx_var;
    let index_alias = parts.index_alias;
    let bound = parts.bound;
    let bound_var = parts.bound_var;
    if !tracker.known_zero.contains(idx_var) || !ZeroFillTracker::is_eligible_local(idx_var, ctx) {
        return None;
    }
    if let Some(alias) = index_alias {
        if alias == idx_var || !ZeroFillTracker::is_eligible_local(alias, ctx) {
            return None;
        }
    }
    if bound_var == Some(idx_var) || (index_alias.is_some() && bound_var == index_alias) {
        return None;
    }
    let ops = flatten_expr_stmts(parts.fill_body)?;
    if ops.is_empty() {
        return None;
    }

    let mut idx_incremented = false;
    let mut zero_writes = 0usize;
    let mut zero_index_locals: BTreeSet<&str> = BTreeSet::new();
    let mut secondary_counters: BTreeSet<&str> = BTreeSet::new();
    let mut sat_temp: Option<&str> = None;
    let mut used_slot_wrappers: BTreeSet<String> = BTreeSet::new();

    let mut op_i = 0usize;
    while op_i < ops.len() {
        let op = ops[op_i];
        if let Expr::Assign(AssignTarget::Index(base, key), rhs) = op {
            let (base_matches, wrapper_obj) = match base.as_ref() {
                Expr::Ident(arr) => (
                    arr != idx_var
                        && index_alias != Some(arr.as_str())
                        && tracker.fresh_zero_ta.get(arr.as_str()) == Some(&bound),
                    None,
                ),
                _ => match static_ident_prop_expr(base) {
                    Some((obj, prop))
                        if obj != idx_var
                            && index_alias != Some(obj)
                            && tracker
                                .fresh_obj_ta_field
                                .get(&(obj.to_owned(), prop.to_owned()))
                                == Some(&bound) =>
                    {
                        let w = tracker
                            .pure_slot_wrapper_def
                            .contains(obj)
                            .then(|| obj.to_owned());
                        (true, w)
                    }
                    _ => (false, None),
                },
            };
            if !idx_incremented && exact_int_lit(rhs) == Some(0) && base_matches {
                if let Some(zero_local) =
                    match_zero_offset_index(key, idx_var, index_alias, tracker)
                {
                    if let Some(z) = zero_local {
                        zero_index_locals.insert(z);
                    }
                    if let Some(w) = wrapper_obj {
                        used_slot_wrappers.insert(w);
                    }
                    zero_writes += 1;
                    op_i += 1;
                    continue;
                }
            }
        }
        if let Some(inc_var) = match_unit_step_inc(op) {
            if inc_var == idx_var && !idx_incremented {
                idx_incremented = true;
                op_i += 1;
                continue;
            }
        }
        if !idx_incremented && op_i + 1 < ops.len() {
            if let Some(tmp) = match_saturating_unit_step_inc(op, ops[op_i + 1], idx_var, bound) {
                if ZeroFillTracker::is_eligible_local(tmp, ctx)
                    && index_alias != Some(tmp)
                    && bound_var != Some(tmp)
                    && !tracker.fresh_zero_ta.contains_key(tmp)
                    && !zero_index_locals.contains(tmp)
                    && !secondary_counters.contains(tmp)
                {
                    sat_temp = Some(tmp);
                    idx_incremented = true;
                    op_i += 2;
                    continue;
                }
            }
        }
        if let Some(sec_var) = match_pure_numeric_self_update(op) {
            if sec_var != idx_var
                && index_alias != Some(sec_var)
                && bound_var != Some(sec_var)
                && sat_temp != Some(sec_var)
                && tracker.known_num.contains(sec_var)
                && !tracker.fresh_zero_ta.contains_key(sec_var)
                && ZeroFillTracker::is_eligible_local(sec_var, ctx)
            {
                secondary_counters.insert(sec_var);
                op_i += 1;
                continue;
            }
        }
        return None;
    }

    if zero_writes == 0 || !idx_incremented {
        return None;
    }
    // Any local assumed constant (`0` offset or bound) must not be mutated inside the loop.
    if zero_index_locals
        .iter()
        .any(|z| secondary_counters.contains(z) || sat_temp == Some(*z))
    {
        return None;
    }

    // Count reads strictly in the deleted portion (`header_copy` + `cond` + `fill_body`),
    // excluding `exit_tail` which stays in place and may still read `idx_var` or other locals.
    let mut deleted_reads: HashMap<String, usize> = HashMap::new();
    if let Some(copy_stmt) = parts.header_copy_stmt {
        visit_ident_reads_stmt(copy_stmt, |name| {
            *deleted_reads.entry(name.to_owned()).or_default() += 1;
        });
    }
    visit_ident_reads_expr(parts.cond, |name| {
        *deleted_reads.entry(name.to_owned()).or_default() += 1;
    });
    for fill_stmt in parts.fill_body {
        visit_ident_reads_stmt(fill_stmt, |name| {
            *deleted_reads.entry(name.to_owned()).or_default() += 1;
        });
    }

    let is_globally_dead_after = |var: &str| -> bool {
        let total = ctx.rw.usage.get(var).map_or(0, |u| u.reads);
        let in_loop = deleted_reads.get(var).copied().unwrap_or(0);
        let prior_deleted = ctx.deleted_reads.get(var).copied().unwrap_or(0);
        in_loop + prior_deleted == total
    };
    let is_dead_after = |var: &str| -> bool {
        is_globally_dead_after(var)
            || (parts.exit_tail.is_empty()
                && !in_try
                && is_killed_straight_line_after(stmts, loop_idx, var))
    };

    if let Some(alias) = index_alias {
        if !is_dead_after(alias) {
            return None;
        }
    }
    if let Some(tmp) = sat_temp {
        if !is_dead_after(tmp) {
            return None;
        }
    }
    for sec in secondary_counters {
        if !ctx.self_update_only.contains(sec) && !is_dead_after(sec) {
            return None;
        }
    }

    let dead_slot_wrappers: Vec<String> = used_slot_wrappers
        .into_iter()
        .filter(|w| is_globally_dead_after(w))
        .collect();

    let set_idx = if bound == 0 || is_dead_after(idx_var) {
        None
    } else {
        Some((idx_var.to_owned(), bound))
    };
    Some(ZeroFillReplacement {
        set_idx,
        exit_tail: parts.exit_tail.to_vec(),
        deleted_reads,
        dead_slot_wrappers,
    })
}

fn recurse_zero_fill_stmt_children(
    stmt: &mut Stmt,
    in_try: bool,
    ctx: &mut ZeroFillCtx<'_>,
) -> bool {
    match stmt {
        Stmt::FunctionDecl { .. } => false,
        Stmt::Block(b) | Stmt::While(_, b) | Stmt::LoopForever(b) => {
            elide_zero_fill_loops_in_block(b, in_try, ctx)
        }
        Stmt::If(_, tb, eb) => {
            let mut changed = elide_zero_fill_loops_in_block(tb, in_try, ctx);
            if let Some(e) = eb {
                changed |= elide_zero_fill_loops_in_block(e, in_try, ctx);
            }
            changed
        }
        Stmt::Labeled(_, inner) => recurse_zero_fill_stmt_children(inner, in_try, ctx),
        Stmt::Switch(_, cases) => {
            let mut changed = false;
            for c in cases {
                changed |= elide_zero_fill_loops_in_block(c.body_mut(), in_try, ctx);
            }
            changed
        }
        Stmt::TryCatch { body, handler, .. } => {
            let mut changed = elide_zero_fill_loops_in_block(body, true, ctx);
            changed |= elide_zero_fill_loops_in_block(handler, in_try, ctx);
            changed
        }
        _ => false,
    }
}

fn elide_zero_fill_loops_in_block(
    stmts: &mut Vec<Stmt>,
    in_try: bool,
    ctx: &mut ZeroFillCtx<'_>,
) -> bool {
    let mut tracker = ZeroFillTracker::default();
    let mut dead_wrappers: BTreeSet<String> = BTreeSet::new();
    let mut changed = false;
    let mut i = 0usize;
    while i < stmts.len() {
        if let Some(repl) = try_match_zero_fill_loop(stmts, i, in_try, &tracker, ctx) {
            for (name, cnt) in repl.deleted_reads {
                *ctx.deleted_reads.entry(name).or_default() += cnt;
            }
            dead_wrappers.extend(repl.dead_slot_wrappers);
            changed = true;
            let mut spliced = Vec::with_capacity(repl.exit_tail.len() + 1);
            if let Some((idx_var, bound)) = repl.set_idx {
                spliced.push(jsast::assign_stmt(
                    AssignTarget::ident(idx_var),
                    Expr::Num(f64::from(bound)),
                ));
            }
            spliced.extend(repl.exit_tail);
            stmts.splice(i..=i, spliced);
            continue;
        }
        tracker.record_stmt(&stmts[i], ctx);
        changed |= recurse_zero_fill_stmt_children(&mut stmts[i], in_try, ctx);
        i += 1;
    }
    if !dead_wrappers.is_empty() {
        stmts.retain(|stmt| {
            !matches!(
                stmt,
                Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(dst), _))
                    if dead_wrappers.contains(dst.as_str())
            )
        });
    }
    changed
}

/// Eliminates bounded zero-fill loops over freshly allocated spec-zero-initialized integer
/// `TypedArray`s (including straight-line aliases from local object literals), replacing the loop
/// with `idx = N;` if the induction variable remains live or deleting it outright if dead.
pub(super) fn elide_fresh_typed_array_zero_fill_loops(
    body: &mut Vec<Stmt>,
    local_names: &HashSet<String>,
) -> bool {
    let rw = scan_local_rw_usage(body, None);
    if rw.has_raw {
        return false;
    }
    let self_update_only = collect_self_update_only_locals(body, local_names, &rw);
    let mut ctx = ZeroFillCtx {
        local_names,
        rw: &rw,
        self_update_only: &self_update_only,
        deleted_reads: HashMap::new(),
    };
    elide_zero_fill_loops_in_block(body, false, &mut ctx)
}
