//! Constant-string computed member access collapsing (`obj[s] -> obj.prop`).
//!
//! Tracks exact string-literal values assigned to non-closure, non-shadowed locals across
//! straight-line statements, `if / else` joins (where all non-terminating arms assign the same
//! string literal), and `switch` joins. When `s` is known to hold a valid JS identifier other than
//! `"__proto__"`, rewrites `obj[s]` / `obj[s] = v` to `obj.prop` / `obj.prop = v` and strips
//! dead pure string assignments and no-op `x = x` self-assignments.

use std::collections::{HashMap, HashSet};

use mires_jsast::jsast::{self, ArgOrElem, AssignTarget, BinOp, Expr, PropName, Stmt};

use super::super::super::ast_util::{
    any_local_expr_in_stmts, scan_local_rw_usage, visit_local_writes_expr_with,
    visit_local_writes_stmts, LocalRwSummary, WriteScanMode,
};

/// True iff `prop` is a safe ASCII JS identifier name suitable for dot member access (excluding
/// `"__proto__"` to preserve own-property assignment semantics).
fn is_safe_dot_prop(prop: &str) -> bool {
    if prop.is_empty() || PropName::from_str_checked(prop).is_none() {
        return false;
    }
    let mut chars = prop.bytes();
    let Some(first) = chars.next() else {
        return false;
    };
    let start_ok = first.is_ascii_alphabetic() || first == b'_' || first == b'$';
    start_ok && chars.all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'$')
}

fn stmt_list_always_exits(stmts: &[Stmt]) -> bool {
    matches!(
        stmts.last(),
        Some(Stmt::Return(_) | Stmt::Throw(_) | Stmt::Break(_) | Stmt::Continue(_))
    )
}

fn has_unlabeled_switch_break_in_stmts(stmts: &[Stmt]) -> bool {
    for stmt in stmts {
        match stmt {
            Stmt::Break(None) => return true,
            Stmt::Block(b) => {
                if has_unlabeled_switch_break_in_stmts(b) {
                    return true;
                }
            }
            Stmt::If(_, tb, eb) => {
                if has_unlabeled_switch_break_in_stmts(tb)
                    || eb
                        .as_deref()
                        .is_some_and(has_unlabeled_switch_break_in_stmts)
                {
                    return true;
                }
            }
            Stmt::Labeled(_, inner) => {
                if has_unlabeled_switch_break_in_stmts(std::slice::from_ref(inner.as_ref())) {
                    return true;
                }
            }
            Stmt::TryCatch { body, handler, .. }
                if has_unlabeled_switch_break_in_stmts(body)
                    || has_unlabeled_switch_break_in_stmts(handler) =>
            {
                return true;
            }
            // Inner loops/switches own their own unlabeled `break;`.
            _ => {}
        }
    }
    false
}

fn intersect_known(
    a: &HashMap<String, String>,
    b: &HashMap<String, String>,
) -> HashMap<String, String> {
    let mut out = HashMap::new();
    for (k, v) in a {
        if b.get(k) == Some(v) {
            out.insert(k.clone(), v.clone());
        }
    }
    out
}

fn invalidate_written_in_stmts(stmts: &[Stmt], known: &mut HashMap<String, String>) {
    let res = visit_local_writes_stmts(stmts, |name, _, _| {
        known.remove(name);
    });
    if res.has_raw {
        known.clear();
    }
}

fn invalidate_written_in_expr(expr: &Expr, known: &mut HashMap<String, String>) {
    let res = visit_local_writes_expr_with(expr, WriteScanMode::ALL, |name, _, _| {
        known.remove(name);
    });
    if res.has_raw {
        known.clear();
    }
}

struct KeyFolder<'a> {
    trackable: &'a HashSet<String>,
    changed: bool,
}

impl KeyFolder<'_> {
    fn is_trackable(&self, name: &str) -> bool {
        self.trackable.contains(name)
    }

    fn rewrite_expr(&mut self, expr: &mut Expr, known: &mut HashMap<String, String>) {
        match expr {
            Expr::Ident(_)
            | Expr::Num(_)
            | Expr::Str(_)
            | Expr::Bool(_)
            | Expr::Null
            | Expr::Undefined
            | Expr::BigInt(_) => {}
            Expr::Raw(_) => {
                known.clear();
            }
            Expr::Arrow(..) => {}
            Expr::Unary(_, inner) => {
                self.rewrite_expr(inner, known);
            }
            Expr::Member(obj, _) => {
                self.rewrite_expr(obj, known);
            }
            Expr::Index(obj, idx) => {
                self.rewrite_expr(obj, known);
                self.rewrite_expr(idx, known);
                if let Expr::Ident(k) = idx.as_ref() {
                    if let Some(prop) = known.get(k) {
                        if is_safe_dot_prop(prop) {
                            let obj_owned = std::mem::replace(obj.as_mut(), Expr::Undefined);
                            *expr = jsast::index(obj_owned, jsast::string(prop.clone()));
                            self.changed = true;
                        }
                    }
                }
            }
            Expr::Binary(op @ (BinOp::And | BinOp::Or), lhs, rhs) => {
                let _ = op;
                self.rewrite_expr(lhs, known);
                let mut rhs_known = known.clone();
                self.rewrite_expr(rhs, &mut rhs_known);
                *known = intersect_known(known, &rhs_known);
            }
            Expr::Binary(_, lhs, rhs) => {
                self.rewrite_expr(lhs, known);
                self.rewrite_expr(rhs, known);
            }
            Expr::Cond(c, t, e) => {
                self.rewrite_expr(c, known);
                let mut t_known = known.clone();
                let mut e_known = known.clone();
                self.rewrite_expr(t, &mut t_known);
                self.rewrite_expr(e, &mut e_known);
                *known = intersect_known(&t_known, &e_known);
            }
            Expr::Assign(target, rhs) => match target {
                AssignTarget::Ident(lhs) => {
                    self.rewrite_expr(rhs, known);
                    if self.is_trackable(lhs) {
                        if let Expr::Str(s) = rhs.as_ref() {
                            known.insert(lhs.clone(), s.clone());
                        } else if let Expr::Ident(src) = rhs.as_ref() {
                            if let Some(val) = known.get(src).cloned() {
                                known.insert(lhs.clone(), val);
                            } else {
                                known.remove(lhs);
                            }
                        } else {
                            known.remove(lhs);
                        }
                    }
                }
                AssignTarget::Member { object, .. } => {
                    self.rewrite_expr(object, known);
                    self.rewrite_expr(rhs, known);
                }
                AssignTarget::Index(obj, idx) => {
                    self.rewrite_expr(obj, known);
                    self.rewrite_expr(idx, known);
                    if let Expr::Ident(k) = idx.as_ref() {
                        if let Some(prop) = known.get(k).cloned() {
                            if is_safe_dot_prop(&prop) {
                                let obj_owned = std::mem::replace(obj.as_mut(), Expr::Undefined);
                                *target = AssignTarget::index(obj_owned, jsast::string(prop));
                                self.changed = true;
                            }
                        }
                    }
                    self.rewrite_expr(rhs, known);
                }
            },
            Expr::CompoundAssign(_, target, rhs) => match target {
                AssignTarget::Ident(lhs) => {
                    self.rewrite_expr(rhs, known);
                    known.remove(lhs);
                }
                AssignTarget::Member { object, .. } => {
                    self.rewrite_expr(object, known);
                    self.rewrite_expr(rhs, known);
                }
                AssignTarget::Index(obj, idx) => {
                    self.rewrite_expr(obj, known);
                    self.rewrite_expr(idx, known);
                    if let Expr::Ident(k) = idx.as_ref() {
                        if let Some(prop) = known.get(k).cloned() {
                            if is_safe_dot_prop(&prop) {
                                let obj_owned = std::mem::replace(obj.as_mut(), Expr::Undefined);
                                *target = AssignTarget::index(obj_owned, jsast::string(prop));
                                self.changed = true;
                            }
                        }
                    }
                    self.rewrite_expr(rhs, known);
                }
            },
            Expr::Seq(items) => {
                for item in items.iter_mut() {
                    self.rewrite_expr(item, known);
                }
            }
            Expr::Call(callee, args) | Expr::New(callee, args) => {
                self.rewrite_expr(callee, known);
                for arg in args.iter_mut() {
                    match arg {
                        ArgOrElem::Value(e) | ArgOrElem::Spread(e) => self.rewrite_expr(e, known),
                    }
                }
            }
            Expr::Array(elems) => {
                for el in elems.iter_mut() {
                    match el {
                        ArgOrElem::Value(e) | ArgOrElem::Spread(e) => self.rewrite_expr(e, known),
                    }
                }
            }
            Expr::Object(props) => {
                for (_, val) in props.iter_mut() {
                    self.rewrite_expr(val, known);
                }
            }
        }
    }

    fn rewrite_stmts(&mut self, stmts: &mut [Stmt], known: &mut HashMap<String, String>) {
        for stmt in stmts.iter_mut() {
            match stmt {
                Stmt::FunctionDecl { .. } => {}
                Stmt::Let(name, init) => {
                    if let Some(rhs) = init {
                        self.rewrite_expr(rhs, known);
                        if self.is_trackable(name) {
                            if let Expr::Str(s) = rhs {
                                known.insert(name.clone(), s.clone());
                            } else {
                                known.remove(name);
                            }
                        }
                    } else {
                        known.remove(name);
                    }
                }
                Stmt::Const(name, rhs) => {
                    self.rewrite_expr(rhs, known);
                    if self.is_trackable(name) {
                        if let Expr::Str(s) = rhs {
                            known.insert(name.clone(), s.clone());
                        } else {
                            known.remove(name);
                        }
                    }
                }
                Stmt::Lets(decls) => {
                    for (name, init) in decls.iter_mut() {
                        if let Some(rhs) = init {
                            self.rewrite_expr(rhs, known);
                            if self.is_trackable(name) {
                                if let Expr::Str(s) = rhs {
                                    known.insert(name.clone(), s.clone());
                                } else {
                                    known.remove(name);
                                }
                            }
                        } else {
                            known.remove(name);
                        }
                    }
                }
                Stmt::ExprStmt(expr) => self.rewrite_expr(expr, known),
                Stmt::Return(Some(expr)) | Stmt::Throw(expr) => {
                    self.rewrite_expr(expr, known);
                    known.clear();
                }
                Stmt::Return(None) | Stmt::Break(_) | Stmt::Continue(_) => {
                    known.clear();
                }
                Stmt::Block(inner) => self.rewrite_stmts(inner, known),
                Stmt::If(cond, then_stmts, else_stmts) => {
                    self.rewrite_expr(cond, known);
                    let mut then_known = known.clone();
                    self.rewrite_stmts(then_stmts, &mut then_known);
                    let then_exits = stmt_list_always_exits(then_stmts);
                    if let Some(es) = else_stmts {
                        let mut else_known = known.clone();
                        self.rewrite_stmts(es, &mut else_known);
                        let else_exits = stmt_list_always_exits(es);
                        *known = match (then_exits, else_exits) {
                            (true, true) => HashMap::new(),
                            (true, false) => else_known,
                            (false, true) => then_known,
                            (false, false) => intersect_known(&then_known, &else_known),
                        };
                    } else if !then_exits {
                        *known = intersect_known(known, &then_known);
                    }
                }
                Stmt::Switch(disc, cases) => {
                    self.rewrite_expr(disc, known);
                    let has_default = cases.iter().any(|c| c.is_default());
                    let no_fallthrough = has_default
                        && cases
                            .iter()
                            .enumerate()
                            .all(|(i, c)| i + 1 == cases.len() || stmt_list_always_exits(c.body()));
                    let mut joined: Option<HashMap<String, String>> = None;
                    let mut join_valid = no_fallthrough;
                    for case in cases.iter_mut() {
                        let mut arm_known = known.clone();
                        let body = case.body_mut();
                        let ends_with_unlabeled_break =
                            matches!(body.last(), Some(Stmt::Break(None)));
                        let pre_len = if ends_with_unlabeled_break {
                            body.len() - 1
                        } else {
                            body.len()
                        };
                        let has_inner_break = has_unlabeled_switch_break_in_stmts(&body[..pre_len]);
                        self.rewrite_stmts(&mut body[..pre_len], &mut arm_known);
                        if join_valid {
                            if has_inner_break {
                                join_valid = false;
                            } else if ends_with_unlabeled_break || !stmt_list_always_exits(body) {
                                joined = Some(match joined {
                                    None => arm_known,
                                    Some(prev) => intersect_known(&prev, &arm_known),
                                });
                            }
                        }
                    }
                    if join_valid {
                        if let Some(j) = joined {
                            *known = j;
                        } else {
                            known.clear();
                        }
                    } else {
                        for case in cases.iter() {
                            invalidate_written_in_stmts(case.body(), known);
                        }
                    }
                }
                Stmt::While(cond, body) => {
                    invalidate_written_in_expr(cond, known);
                    invalidate_written_in_stmts(body, known);
                    let mut loop_known = known.clone();
                    self.rewrite_expr(cond, &mut loop_known);
                    self.rewrite_stmts(body, &mut loop_known);
                }
                Stmt::LoopForever(body) => {
                    invalidate_written_in_stmts(body, known);
                    let mut loop_known = known.clone();
                    self.rewrite_stmts(body, &mut loop_known);
                }
                Stmt::Labeled(_, inner) => {
                    let mut inner_known = known.clone();
                    self.rewrite_stmts(std::slice::from_mut(inner.as_mut()), &mut inner_known);
                    // A labeled `break` may exit early from any point inside `inner`, so invalidate
                    // any local written anywhere inside `inner`.
                    invalidate_written_in_stmts(std::slice::from_ref(inner.as_ref()), known);
                }
                Stmt::TryCatch {
                    body,
                    binding,
                    handler,
                } => {
                    let mut try_known = known.clone();
                    self.rewrite_stmts(body, &mut try_known);
                    invalidate_written_in_stmts(body, known);
                    let mut catch_known = known.clone();
                    catch_known.remove(binding);
                    self.rewrite_stmts(handler, &mut catch_known);
                    invalidate_written_in_stmts(handler, known);
                }
                Stmt::Import { .. } | Stmt::Comment(_) | Stmt::Loc(_) => {}
            }
        }
    }
}

/// Strips pure dead assignments `s = "lit"` for locals whose read count dropped to 0, as well as
/// pure no-op `x = x` self-assignments on non-closure locals (e.g. `if (k.TAG === 0) { n = n, s = "handle" }`).
fn cleanup_dead_key_assigns(
    body: &mut Vec<Stmt>,
    dead_locals: &HashSet<String>,
    trackable: &HashSet<String>,
) -> bool {
    fn is_dead_pure_assign(
        expr: &Expr,
        dead_locals: &HashSet<String>,
        trackable: &HashSet<String>,
    ) -> bool {
        let Expr::Assign(AssignTarget::Ident(lhs), rhs) = expr else {
            return false;
        };
        if dead_locals.contains(lhs)
            && matches!(
                rhs.as_ref(),
                Expr::Str(_) | Expr::Num(_) | Expr::Bool(_) | Expr::Null | Expr::Undefined
            )
        {
            return true;
        }
        trackable.contains(lhs) && matches!(rhs.as_ref(), Expr::Ident(r) if r == lhs)
    }

    struct Stripper<'a> {
        dead_locals: &'a HashSet<String>,
        trackable: &'a HashSet<String>,
        changed: bool,
    }
    impl Stripper<'_> {
        fn clean_stmts(&mut self, stmts: &mut Vec<Stmt>) {
            let mut i = 0usize;
            while i < stmts.len() {
                match &mut stmts[i] {
                    Stmt::FunctionDecl { .. } => {
                        i += 1;
                        continue;
                    }
                    Stmt::ExprStmt(expr) => {
                        if let Expr::Seq(items) = expr {
                            let before = items.len();
                            items.retain(|it| {
                                !is_dead_pure_assign(it, self.dead_locals, self.trackable)
                            });
                            if items.len() != before {
                                self.changed = true;
                            }
                            if items.is_empty() {
                                stmts.remove(i);
                                continue;
                            }
                            if items.len() == 1 {
                                let only = items.pop().expect("len 1");
                                *expr = only;
                            }
                        }
                        if is_dead_pure_assign(expr, self.dead_locals, self.trackable) {
                            stmts.remove(i);
                            self.changed = true;
                            continue;
                        }
                    }
                    Stmt::If(_, then_b, else_b) => {
                        self.clean_stmts(then_b);
                        if let Some(eb) = else_b {
                            self.clean_stmts(eb);
                            if eb.is_empty() {
                                *else_b = None;
                                self.changed = true;
                            }
                        }
                    }
                    Stmt::Block(b) | Stmt::While(_, b) | Stmt::LoopForever(b) => {
                        self.clean_stmts(b);
                    }
                    Stmt::Switch(_, cases) => {
                        for c in cases.iter_mut() {
                            self.clean_stmts(c.body_mut());
                        }
                    }
                    Stmt::Labeled(_, inner) => {
                        let mut tmp =
                            vec![std::mem::replace(inner.as_mut(), Stmt::Block(Vec::new()))];
                        self.clean_stmts(&mut tmp);
                        **inner = tmp.pop().unwrap_or_else(|| Stmt::Block(Vec::new()));
                    }
                    Stmt::TryCatch { body, handler, .. } => {
                        self.clean_stmts(body);
                        self.clean_stmts(handler);
                    }
                    _ => {}
                }
                i += 1;
            }
        }
    }

    let mut s = Stripper {
        dead_locals,
        trackable,
        changed: false,
    };
    s.clean_stmts(body);
    s.changed
}

/// Rewrites computed member accesses `obj[s]` -> `obj.prop` when local `s` is proven to hold the
/// same valid non-`"__proto__"` identifier string literal along all incoming paths (including
/// across `if/else` joins where every branch assigns `"prop"` to `s`), and strips dead pure string
/// assignments and no-op `x = x` self-assignments exposed by the rewrite.
pub(in super::super) fn fold_identical_key_member_access(
    body: &mut Vec<Stmt>,
    local_names: &HashSet<String>,
) -> bool {
    // Fast-exit unless the body contains BOTH a string literal and a computed `obj[ident]` access.
    if !any_local_expr_in_stmts(body, |e| matches!(e, Expr::Str(_))) {
        return false;
    }
    if !any_local_expr_in_stmts(body, |e| {
        matches!(
            e,
            Expr::Index(_, idx)
                | Expr::Assign(AssignTarget::Index(_, idx), _)
                | Expr::CompoundAssign(_, AssignTarget::Index(_, idx), _)
                if matches!(idx.as_ref(), Expr::Ident(_))
        )
    }) {
        return false;
    }

    let rw: LocalRwSummary = scan_local_rw_usage(body, Some(local_names));
    if rw.has_raw {
        return false;
    }
    let trackable: HashSet<String> = local_names
        .iter()
        .filter(|name| {
            rw.usage
                .get(*name)
                .is_none_or(|u| !u.in_closure && !u.shadowed)
        })
        .cloned()
        .collect();
    if trackable.is_empty() {
        return false;
    }

    let mut folder = KeyFolder {
        trackable: &trackable,
        changed: false,
    };
    let mut known = HashMap::new();
    folder.rewrite_stmts(body, &mut known);
    if !folder.changed {
        return false;
    }

    // Re-scan usage and remove pure assignments to locals whose reads dropped to 0 (and `n = n`).
    let post_rw = scan_local_rw_usage(body, Some(&trackable));
    if !post_rw.has_raw {
        let dead_locals: HashSet<String> = post_rw
            .usage
            .iter()
            .filter(|(_, u)| u.reads == 0 && u.writes > 0 && !u.in_closure && !u.shadowed)
            .map(|(name, _)| name.clone())
            .collect();
        cleanup_dead_key_assigns(body, &dead_locals, &trackable);
    }

    true
}

// =================================================================================================
// Straight-line same-index array load CSE (`f = e[v]; if (f !== null) { ... e[v].$v ... }`)
// =================================================================================================

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
enum IndexWrap {
    None,
    I32,
    U32,
}

#[derive(Clone, Debug, Eq, Hash, PartialEq)]
enum PureIndexKind {
    Ident(String),
    Int(i32),
    IdentPlusInt(String, i32),
    IntPlusIdent(i32, String),
}

#[derive(Clone, Debug, Eq, Hash, PartialEq)]
struct PureIndexKey {
    kind: PureIndexKind,
    wrap: IndexWrap,
}

impl PureIndexKey {
    fn from_expr(expr: &Expr, trackable: &HashSet<String>) -> Option<Self> {
        let (wrap, unwrapped) = match expr {
            Expr::Binary(BinOp::BitOr, l, r) if matches!(r.as_ref(), Expr::Num(n) if *n == 0.0) => {
                (IndexWrap::I32, l.as_ref())
            }
            Expr::Binary(BinOp::UShr, l, r) if matches!(r.as_ref(), Expr::Num(n) if *n == 0.0) => {
                (IndexWrap::U32, l.as_ref())
            }
            other => (IndexWrap::None, other),
        };
        let is_exact_i32 = |n: f64| {
            n.is_finite()
                && n.fract() == 0.0
                && !(n == 0.0 && n.is_sign_negative())
                && n >= f64::from(i32::MIN)
                && n <= f64::from(i32::MAX)
        };
        let kind = match unwrapped {
            Expr::Ident(id) if trackable.contains(id) => PureIndexKind::Ident(id.clone()),
            Expr::Num(n) if is_exact_i32(*n) => PureIndexKind::Int(*n as i32),
            Expr::Binary(BinOp::Add, l, r) => match (l.as_ref(), r.as_ref()) {
                (Expr::Ident(id), Expr::Num(n)) if trackable.contains(id) && is_exact_i32(*n) => {
                    PureIndexKind::IdentPlusInt(id.clone(), *n as i32)
                }
                (Expr::Num(n), Expr::Ident(id)) if trackable.contains(id) && is_exact_i32(*n) => {
                    PureIndexKind::IntPlusIdent(*n as i32, id.clone())
                }
                _ => return None,
            },
            _ => return None,
        };
        Some(Self { kind, wrap })
    }

    fn mentions(&self, ident: &str) -> bool {
        match &self.kind {
            PureIndexKind::Ident(id)
            | PureIndexKind::IdentPlusInt(id, _)
            | PureIndexKind::IntPlusIdent(_, id) => id == ident,
            PureIndexKind::Int(_) => false,
        }
    }
}

type IndexLoadMap = HashMap<(String, PureIndexKey), String>;

fn invalidate_index_ident(active: &mut IndexLoadMap, ident: &str) {
    active.retain(|(arr, key), dst| dst != ident && arr != ident && !key.mentions(ident));
}

fn intersect_index_maps(a: &IndexLoadMap, b: &IndexLoadMap) -> IndexLoadMap {
    let mut out = IndexLoadMap::new();
    for (k, v) in a {
        if b.get(k) == Some(v) {
            out.insert(k.clone(), v.clone());
        }
    }
    out
}

struct IndexLoadCse<'a> {
    trackable: &'a HashSet<String>,
    changed: bool,
}

impl IndexLoadCse<'_> {
    fn match_pure_load(&self, expr: &Expr) -> Option<(String, PureIndexKey)> {
        let Expr::Index(obj, idx) = expr else {
            return None;
        };
        let Expr::Ident(arr) = obj.as_ref() else {
            return None;
        };
        if !self.trackable.contains(arr) {
            return None;
        }
        let key = PureIndexKey::from_expr(idx, self.trackable)?;
        Some((arr.clone(), key))
    }

    fn record_def(&mut self, lhs: &str, rhs: &mut Expr, active: &mut IndexLoadMap) {
        self.rewrite_expr(rhs, active);
        invalidate_index_ident(active, lhs);
        if self.trackable.contains(lhs) {
            if let Some((arr, key)) = self.match_pure_load(rhs) {
                if arr != lhs && !key.mentions(lhs) {
                    active.insert((arr, key), lhs.to_owned());
                }
            }
        }
    }

    fn rewrite_expr(&mut self, expr: &mut Expr, active: &mut IndexLoadMap) {
        match expr {
            Expr::Ident(_)
            | Expr::Num(_)
            | Expr::Str(_)
            | Expr::Bool(_)
            | Expr::Null
            | Expr::Undefined
            | Expr::BigInt(_)
            | Expr::Arrow(..) => {}
            Expr::Raw(_) => {
                active.clear();
            }
            Expr::Unary(_, inner) => self.rewrite_expr(inner, active),
            Expr::Member(obj, _) => self.rewrite_expr(obj, active),
            Expr::Index(obj, idx) => {
                self.rewrite_expr(obj, active);
                self.rewrite_expr(idx, active);
                if let Some(pair) = self.match_pure_load(expr) {
                    if let Some(cached) = active.get(&pair) {
                        *expr = jsast::id(cached);
                        self.changed = true;
                    }
                }
            }
            Expr::Binary(BinOp::And | BinOp::Or, l, r) => {
                self.rewrite_expr(l, active);
                let mut r_active = active.clone();
                self.rewrite_expr(r, &mut r_active);
                *active = intersect_index_maps(active, &r_active);
            }
            Expr::Binary(_, l, r) => {
                self.rewrite_expr(l, active);
                self.rewrite_expr(r, active);
            }
            Expr::Cond(c, t, e) => {
                self.rewrite_expr(c, active);
                let mut t_active = active.clone();
                let mut e_active = active.clone();
                self.rewrite_expr(t, &mut t_active);
                self.rewrite_expr(e, &mut e_active);
                *active = intersect_index_maps(&t_active, &e_active);
            }
            Expr::Assign(lhs, rhs) => match lhs {
                AssignTarget::Ident(dst) => {
                    self.record_def(dst.as_str(), rhs, active);
                }
                AssignTarget::Member { object, .. } => {
                    self.rewrite_expr(object, active);
                    self.rewrite_expr(rhs, active);
                    active.clear();
                }
                AssignTarget::Index(obj, idx) => {
                    self.rewrite_expr(obj, active);
                    self.rewrite_expr(idx, active);
                    self.rewrite_expr(rhs, active);
                    active.clear();
                }
            },
            Expr::CompoundAssign(_, lhs, rhs) => match lhs {
                AssignTarget::Ident(dst) => {
                    self.rewrite_expr(rhs, active);
                    invalidate_index_ident(active, dst);
                }
                AssignTarget::Member { object, .. } => {
                    self.rewrite_expr(object, active);
                    self.rewrite_expr(rhs, active);
                    active.clear();
                }
                AssignTarget::Index(obj, idx) => {
                    self.rewrite_expr(obj, active);
                    self.rewrite_expr(idx, active);
                    self.rewrite_expr(rhs, active);
                    active.clear();
                }
            },
            Expr::Seq(items) => {
                for it in items {
                    self.rewrite_expr(it, active);
                }
            }
            Expr::Call(callee, args) => {
                // Calling `e[v](args)` binds `this = e`, whereas `f(args)` binds `this = undefined`.
                // Recurse into index subexpressions without substituting the direct call target.
                if let Expr::Index(obj, idx) = callee.as_mut() {
                    self.rewrite_expr(obj, active);
                    self.rewrite_expr(idx, active);
                } else {
                    self.rewrite_expr(callee, active);
                }
                for arg in args {
                    match arg {
                        ArgOrElem::Value(e) => self.rewrite_expr(e, active),
                        ArgOrElem::Spread(e) => {
                            self.rewrite_expr(e, active);
                            active.clear();
                        }
                    }
                }
                active.clear();
            }
            Expr::New(callee, args) => {
                self.rewrite_expr(callee, active);
                for arg in args {
                    match arg {
                        ArgOrElem::Value(e) => self.rewrite_expr(e, active),
                        ArgOrElem::Spread(e) => {
                            self.rewrite_expr(e, active);
                            active.clear();
                        }
                    }
                }
                active.clear();
            }
            Expr::Array(items) => {
                for it in items {
                    match it {
                        ArgOrElem::Value(e) => self.rewrite_expr(e, active),
                        ArgOrElem::Spread(e) => {
                            self.rewrite_expr(e, active);
                            active.clear();
                        }
                    }
                }
            }
            Expr::Object(entries) => {
                for (_, v) in entries {
                    self.rewrite_expr(v, active);
                }
            }
        }
    }

    fn rewrite_stmts(&mut self, stmts: &mut [Stmt], active: &mut IndexLoadMap) {
        for stmt in stmts {
            match stmt {
                Stmt::FunctionDecl { .. }
                | Stmt::Import { .. }
                | Stmt::Comment(_)
                | Stmt::Loc(_) => {}
                Stmt::ExprStmt(e) => self.rewrite_expr(e, active),
                Stmt::Return(opt) => {
                    if let Some(e) = opt {
                        self.rewrite_expr(e, active);
                    }
                    active.clear();
                }
                Stmt::Throw(e) => {
                    self.rewrite_expr(e, active);
                    active.clear();
                }
                Stmt::Break(_) | Stmt::Continue(_) => {
                    active.clear();
                }
                Stmt::Let(n, Some(rhs)) | Stmt::Const(n, rhs) => {
                    self.record_def(n.as_str(), rhs, active);
                }
                Stmt::Let(n, None) => {
                    invalidate_index_ident(active, n);
                }
                Stmt::Lets(decls) => {
                    for (n, init) in decls {
                        if let Some(rhs) = init {
                            self.record_def(n.as_str(), rhs, active);
                        } else {
                            invalidate_index_ident(active, n);
                        }
                    }
                }
                Stmt::Block(b) => self.rewrite_stmts(b, active),
                Stmt::If(cond, tb, eb) => {
                    self.rewrite_expr(cond, active);
                    let mut t_active = active.clone();
                    let mut e_active = active.clone();
                    self.rewrite_stmts(tb, &mut t_active);
                    if let Some(e) = eb {
                        self.rewrite_stmts(e, &mut e_active);
                    }
                    let t_exits = stmt_list_always_exits(tb);
                    let e_exits = eb.as_deref().is_some_and(stmt_list_always_exits);
                    *active = match (t_exits, e_exits) {
                        (true, true) => IndexLoadMap::new(),
                        (true, false) => e_active,
                        (false, true) => t_active,
                        (false, false) => intersect_index_maps(&t_active, &e_active),
                    };
                }
                Stmt::While(cond, b) => {
                    active.clear();
                    let mut cond_active = IndexLoadMap::new();
                    self.rewrite_expr(cond, &mut cond_active);
                    let mut body_active = IndexLoadMap::new();
                    self.rewrite_stmts(b, &mut body_active);
                    active.clear();
                }
                Stmt::LoopForever(b) => {
                    active.clear();
                    let mut body_active = IndexLoadMap::new();
                    self.rewrite_stmts(b, &mut body_active);
                    active.clear();
                }
                Stmt::Labeled(_, inner) => {
                    active.clear();
                    let mut inner_active = IndexLoadMap::new();
                    self.rewrite_stmts(std::slice::from_mut(inner.as_mut()), &mut inner_active);
                    active.clear();
                }
                Stmt::Switch(disc, cases) => {
                    self.rewrite_expr(disc, active);
                    for case in cases {
                        let mut case_active = IndexLoadMap::new();
                        self.rewrite_stmts(case.body_mut(), &mut case_active);
                    }
                    active.clear();
                }
                Stmt::TryCatch { body, handler, .. } => {
                    active.clear();
                    let mut b_active = IndexLoadMap::new();
                    self.rewrite_stmts(body, &mut b_active);
                    let mut h_active = IndexLoadMap::new();
                    self.rewrite_stmts(handler, &mut h_active);
                    active.clear();
                }
            }
        }
    }
}

/// Eliminates redundant straight-line and `if`-guarded same-index array loads
/// (`f = e[v]; if (f !== null) { ... e[v].$v ... }` -> `f.$v`), invalidating strictly on any
/// write to `f`/`e`/`v`, any heap write (`AssignTarget::Index`/`Member`), any call/`new`/`raw`,
/// or loop/`switch`/`try` boundary.
pub(in super::super) fn cse_straight_line_index_loads(
    body: &mut [Stmt],
    local_names: &HashSet<String>,
) -> bool {
    if local_names.is_empty() || !any_local_expr_in_stmts(body, |e| matches!(e, Expr::Index(..))) {
        return false;
    }
    let rw = scan_local_rw_usage(body, Some(local_names));
    if rw.has_raw {
        return false;
    }
    let trackable: HashSet<String> = local_names
        .iter()
        .filter(|name| {
            rw.usage
                .get(*name)
                .is_none_or(|u| !u.in_closure && !u.shadowed)
        })
        .cloned()
        .collect();
    if trackable.is_empty() {
        return false;
    }
    let mut cse = IndexLoadCse {
        trackable: &trackable,
        changed: false,
    };
    let mut active = IndexLoadMap::new();
    cse.rewrite_stmts(body, &mut active);
    cse.changed
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lower::js::ast_util::collect_fn_locals;

    fn run_same_key(params: &[&str], body: Vec<Stmt>) -> String {
        let mut decl = Stmt::FunctionDecl {
            name: "f".to_owned(),
            params: params.iter().map(|s| (*s).to_owned()).collect(),
            body,
        };
        if let Stmt::FunctionDecl { params, body, .. } = &mut decl {
            let (locals, _) = collect_fn_locals(params, body);
            fold_identical_key_member_access(body, &locals);
        }
        jsast::stmt_to_string(&decl)
    }

    #[test]
    fn collapses_identical_if_else_key_into_dot_member_and_strips_dead_key() {
        // if (k.TAG === 0) { n = n, s = "handle" } else { n = n, s = "handle" }; n = n[s];
        let body = vec![
            jsast::lets(vec![("s".to_owned(), None)]),
            Stmt::If(
                jsast::binary(
                    BinOp::StrictEq,
                    jsast::member(jsast::id("k"), "TAG"),
                    jsast::num(0.0),
                ),
                vec![Stmt::ExprStmt(jsast::seq(vec![
                    jsast::assign(AssignTarget::ident("n"), jsast::id("n")),
                    jsast::assign(AssignTarget::ident("s"), jsast::string("handle")),
                ]))],
                Some(vec![Stmt::ExprStmt(jsast::seq(vec![
                    jsast::assign(AssignTarget::ident("n"), jsast::id("n")),
                    jsast::assign(AssignTarget::ident("s"), jsast::string("handle")),
                ]))]),
            ),
            Stmt::ExprStmt(jsast::assign(
                AssignTarget::ident("n"),
                jsast::index(jsast::id("n"), jsast::id("s")),
            )),
            Stmt::Return(Some(jsast::id("n"))),
        ];
        let js = run_same_key(&["k", "n"], body);
        assert!(
            js.contains("n = n.handle;"),
            "identical-key computed access must fold to n.handle:\n{js}"
        );
        assert!(
            !js.contains("\"handle\""),
            "dead key assignments must be stripped:\n{js}"
        );
    }

    #[test]
    fn preserves_divergent_keys_and_rejects_proto_and_invalid_idents() {
        // 1. Different keys in arms must NOT collapse.
        let div_body = vec![
            jsast::lets(vec![("s".to_owned(), None)]),
            Stmt::If(
                jsast::id("cond"),
                vec![Stmt::ExprStmt(jsast::assign(
                    AssignTarget::ident("s"),
                    jsast::string("left"),
                ))],
                Some(vec![Stmt::ExprStmt(jsast::assign(
                    AssignTarget::ident("s"),
                    jsast::string("right"),
                ))]),
            ),
            Stmt::Return(Some(jsast::index(jsast::id("n"), jsast::id("s")))),
        ];
        let js_div = run_same_key(&["cond", "n"], div_body);
        assert!(
            js_div.contains("n[s]"),
            "divergent keys must keep computed n[s]:\n{js_div}"
        );

        // 2. `"__proto__"` must NEVER become `.` member access.
        let proto_body = vec![
            jsast::lets(vec![("s".to_owned(), None)]),
            Stmt::ExprStmt(jsast::assign(
                AssignTarget::ident("s"),
                jsast::string("__proto__"),
            )),
            Stmt::ExprStmt(jsast::assign(
                AssignTarget::index(jsast::id("n"), jsast::id("s")),
                jsast::num(1.0),
            )),
        ];
        let js_proto = run_same_key(&["n"], proto_body);
        assert!(
            !js_proto.contains("n.__proto__"),
            "__proto__ must never fold to dot member access:\n{js_proto}"
        );

        // 3. Invalid JS identifier `"foo-bar"` must stay computed `n[s]`.
        let invalid_body = vec![
            jsast::lets(vec![("s".to_owned(), None)]),
            Stmt::ExprStmt(jsast::assign(
                AssignTarget::ident("s"),
                jsast::string("foo-bar"),
            )),
            Stmt::Return(Some(jsast::index(jsast::id("n"), jsast::id("s")))),
        ];
        let js_invalid = run_same_key(&["n"], invalid_body);
        assert!(
            js_invalid.contains("n[s]"),
            "non-identifier string key must stay computed:\n{js_invalid}"
        );
    }

    #[test]
    fn handles_multi_reassignment_and_loop_invalidation_soundly() {
        // Reassigned twice in the same function with different valid keys, plus mutated inside loop.
        let body = vec![
            jsast::lets(vec![
                ("s".to_owned(), None),
                ("a".to_owned(), None),
                ("b".to_owned(), None),
            ]),
            Stmt::ExprStmt(jsast::assign(
                AssignTarget::ident("s"),
                jsast::string("first"),
            )),
            Stmt::ExprStmt(jsast::assign(
                AssignTarget::ident("a"),
                jsast::index(jsast::id("n"), jsast::id("s")),
            )),
            Stmt::ExprStmt(jsast::assign(
                AssignTarget::ident("s"),
                jsast::string("second"),
            )),
            Stmt::ExprStmt(jsast::assign(
                AssignTarget::ident("b"),
                jsast::index(jsast::id("n"), jsast::id("s")),
            )),
            Stmt::While(
                jsast::id("cond"),
                vec![
                    Stmt::ExprStmt(jsast::assign(
                        AssignTarget::ident("a"),
                        jsast::index(jsast::id("n"), jsast::id("s")),
                    )),
                    Stmt::ExprStmt(jsast::assign(
                        AssignTarget::ident("s"),
                        jsast::string("third"),
                    )),
                ],
            ),
            Stmt::Return(Some(jsast::id("a"))),
        ];
        let js = run_same_key(&["n", "cond"], body);
        assert!(
            js.contains("a = n.first;") && js.contains("b = n.second;"),
            "sequential reassignments must fold to their respective dot props:\n{js}"
        );
        assert!(
            js.contains("while (cond)") && js.contains("a = n[s];"),
            "loop-mutated key must NOT fold to pre-loop value:\n{js}"
        );
    }

    #[test]
    fn cse_straight_line_index_loads_reuses_cached_elem_and_fails_closed() {
        let run_cse = |params: &[&str], body: Vec<Stmt>| -> String {
            let mut decl = Stmt::FunctionDecl {
                name: "f".to_owned(),
                params: params.iter().map(|s| (*s).to_owned()).collect(),
                body,
            };
            if let Stmt::FunctionDecl { params, body, .. } = &mut decl {
                let (locals, _) = collect_fn_locals(params, body);
                cse_straight_line_index_loads(body, &locals);
            }
            jsast::stmt_to_string(&decl)
        };

        // 1. Positive: `f = e[v]; if (f !== null) { return e[v].$v; }` -> `return f.$v;`.
        let js_ok = run_cse(
            &["e", "v"],
            vec![
                jsast::lets(vec![("f".to_owned(), None)]),
                jsast::assign_stmt(
                    AssignTarget::ident("f"),
                    jsast::index(jsast::id("e"), jsast::id("v")),
                ),
                Stmt::If(
                    jsast::binary(BinOp::StrictNe, jsast::id("f"), Expr::Null),
                    vec![Stmt::Return(Some(jsast::member(
                        jsast::index(jsast::id("e"), jsast::id("v")),
                        "$v",
                    )))],
                    None,
                ),
                Stmt::Return(Some(Expr::Null)),
            ],
        );
        assert!(
            js_ok.contains("return f.$v;") && js_ok.matches("e[v]").count() == 1,
            "expected redundant e[v] inside `if (f !== null)` to reuse `f`:\n{js_ok}"
        );

        // 2. Negative: intervening call invalidates cached `e[v]`.
        let js_call = run_cse(
            &["e", "v"],
            vec![
                jsast::lets(vec![("f".to_owned(), None)]),
                jsast::assign_stmt(
                    AssignTarget::ident("f"),
                    jsast::index(jsast::id("e"), jsast::id("v")),
                ),
                Stmt::If(
                    jsast::binary(BinOp::StrictNe, jsast::id("f"), Expr::Null),
                    vec![
                        jsast::expr_stmt(jsast::call(jsast::id("mutate"), vec![])),
                        Stmt::Return(Some(jsast::member(
                            jsast::index(jsast::id("e"), jsast::id("v")),
                            "$v",
                        ))),
                    ],
                    None,
                ),
            ],
        );
        assert!(
            js_call.contains("e[v].$v"),
            "intervening call must invalidate cached array load:\n{js_call}"
        );

        // 3. Negative: intervening heap write invalidates cached `e[v]`.
        let js_write = run_cse(
            &["e", "other", "v"],
            vec![
                jsast::lets(vec![("f".to_owned(), None)]),
                jsast::assign_stmt(
                    AssignTarget::ident("f"),
                    jsast::index(jsast::id("e"), jsast::id("v")),
                ),
                jsast::assign_stmt(
                    AssignTarget::index(jsast::id("other"), jsast::id("v")),
                    Expr::Null,
                ),
                Stmt::Return(Some(jsast::index(jsast::id("e"), jsast::id("v")))),
            ],
        );
        assert!(
            js_write.contains("return e[v];"),
            "intervening index store must invalidate cached array load:\n{js_write}"
        );

        // 4. Negative: modifying index `v` invalidates cached `e[v]`.
        let js_idx = run_cse(
            &["e", "v"],
            vec![
                jsast::lets(vec![("f".to_owned(), None)]),
                jsast::assign_stmt(
                    AssignTarget::ident("f"),
                    jsast::index(jsast::id("e"), jsast::id("v")),
                ),
                jsast::assign_stmt(
                    AssignTarget::ident("v"),
                    jsast::binary(BinOp::Add, jsast::id("v"), jsast::num(1.0)),
                ),
                Stmt::Return(Some(jsast::index(jsast::id("e"), jsast::id("v")))),
            ],
        );
        assert!(
            js_idx.contains("return e[v];"),
            "reassigned index `v` must invalidate cached `e[v]`:\n{js_idx}"
        );

        // 5. Negative: `e[v | 0]` and `e[v >>> 0]` differ for negative `v` and must not alias.
        let js_wrap = run_cse(
            &["e", "v"],
            vec![
                jsast::lets(vec![("f".to_owned(), None)]),
                jsast::assign_stmt(
                    AssignTarget::ident("f"),
                    jsast::index(
                        jsast::id("e"),
                        jsast::binary(BinOp::BitOr, jsast::id("v"), jsast::num(0.0)),
                    ),
                ),
                Stmt::Return(Some(jsast::index(
                    jsast::id("e"),
                    jsast::binary(BinOp::UShr, jsast::id("v"), jsast::num(0.0)),
                ))),
            ],
        );
        assert!(
            js_wrap.contains("e[v >>> 0]"),
            "`e[v | 0]` must not alias `e[v >>> 0]`:\n{js_wrap}"
        );

        // 6. Negative: method call `e[v](1)` binds `this = e` and must not become `f(1)`.
        let js_method = run_cse(
            &["e", "v"],
            vec![
                jsast::lets(vec![("f".to_owned(), None)]),
                jsast::assign_stmt(
                    AssignTarget::ident("f"),
                    jsast::index(jsast::id("e"), jsast::id("v")),
                ),
                Stmt::Return(Some(jsast::call(
                    jsast::index(jsast::id("e"), jsast::id("v")),
                    vec![jsast::num(1.0)],
                ))),
            ],
        );
        assert!(
            js_method.contains("e[v](1)"),
            "method call `e[v](1)` must preserve receiver `e`:\n{js_method}"
        );

        // 7. Negative: array spread `[...iter]` can invoke `Symbol.iterator` and mutate `e[v]`.
        let js_spread = run_cse(
            &["e", "v", "iter"],
            vec![
                jsast::lets(vec![("f".to_owned(), None), ("a".to_owned(), None)]),
                jsast::assign_stmt(
                    AssignTarget::ident("f"),
                    jsast::index(jsast::id("e"), jsast::id("v")),
                ),
                jsast::assign_stmt(
                    AssignTarget::ident("a"),
                    Expr::Array(vec![ArgOrElem::Spread(jsast::id("iter"))]),
                ),
                Stmt::Return(Some(jsast::index(jsast::id("e"), jsast::id("v")))),
            ],
        );
        assert!(
            js_spread.contains("return e[v];"),
            "array spread must invalidate cached `e[v]`:\n{js_spread}"
        );
    }
}
