//! Induction-variable analysis, small constant-trip loop unrolling, counted loop step
//! strength reduction (Smi-ization), and loop/branch body transforms (`fold_guarded_f2i`,
//! `elide_dead_fresh_slice_clones`).

use std::collections::{HashMap, HashSet};
use std::ops::ControlFlow;

use rcgjs_object::jsast::{
    self, ArrowBody, BinOp, CompoundOp, Expr, Stmt, TryVisit, UnOp, Visit, VisitMut,
};

use super::super::ast_util::{
    collect_written_idents_expr, collect_written_idents_stmts_with, count_ident_reads_stmts,
    exact_i32, exact_u32, exact_u8, expr_has_side_effect, expr_mentions_any_local_ident,
    expr_reads_ident, expr_writes_ident, ident_member, is_zero_num, math_member, rt_call,
    scan_local_rw_usage, stmts_definitely_diverge, stmts_read_ident, subst_ident_stmt,
    visit_local_blocks_mut, LocalRwUsage, WriteScanMode, TA_CTORS,
};
use super::util::{
    collect_any_prop_name_writes_expr, collect_any_prop_name_writes_stmts, count_stmts,
    expr_has_non_panic_call, extract_iter0_then_body_mut, stmts_definitely_exit_loop,
    stmts_have_control_flow, stmts_have_index_write, stmts_have_loop,
    stmts_have_mutating_nested_fn, stmts_have_non_panic_call, stmts_have_var_decl,
};

// =================================================================================================
// Induction-Variable Detection (shared with LICM & Loop Versioning)
// =================================================================================================

#[derive(Clone)]
pub(super) struct CounterInfo {
    pub(super) iv: String,
    pub(super) bound: Expr, // Ident or exact_u32 Num
    pub(super) iv_min: Option<u32>,
}

pub(super) fn find_prior_const_init(stmts: &[Stmt], loop_idx: usize, iv: &str) -> Option<u32> {
    let mut k = loop_idx;
    let mut steps = 0;
    while k > 0 && steps < 8 {
        k -= 1;
        steps += 1;
        match &stmts[k] {
            Stmt::ExprStmt(Expr::Assign(lhs, rhs)) => {
                if matches!(lhs.as_ref(), Expr::Ident(id) if id == iv) {
                    return exact_u32(rhs);
                }
                if expr_has_non_panic_call(rhs) || expr_reads_ident(rhs, iv) {
                    return None;
                }
                if !matches!(lhs.as_ref(), Expr::Ident(_)) {
                    return None;
                }
            }
            _ => return None,
        }
    }
    None
}

fn is_iv_plus_one(expr: &Expr, iv: &str) -> bool {
    let inner = match expr {
        Expr::Binary(BinOp::UShr, l, r) if exact_u32(r) == Some(0) => l.as_ref(),
        Expr::Binary(BinOp::BitOr, l, r) if exact_i32(r) == Some(0) => l.as_ref(),
        other => other,
    };
    matches!(
        inner,
        Expr::Binary(BinOp::Add, l, r)
            if (matches!(l.as_ref(), Expr::Ident(id) if id == iv) && exact_u32(r) == Some(1))
                || (exact_u32(l) == Some(1) && matches!(r.as_ref(), Expr::Ident(id) if id == iv))
    )
}

pub(super) fn detect_loop_counter(
    enclosing: &[Stmt],
    loop_idx: usize,
    assigned_in_loop: &HashSet<String>,
    pre_loop_consts: Option<&HashMap<String, u32>>,
) -> Option<CounterInfo> {
    let lp = enclosing[loop_idx].as_loop()?;
    let (iv, bound, body): (String, Expr, &[Stmt]) = if let Some(cond) = lp.cond {
        let Expr::Binary(BinOp::Lt, l, r) = cond else {
            return None;
        };
        let Expr::Ident(iv) = l.as_ref() else {
            return None;
        };
        (iv.clone(), r.as_ref().clone(), lp.body)
    } else {
        match lp.body {
            [Stmt::If(Expr::Binary(BinOp::Lt, l, r), then_b, Some(else_b))]
                if stmts_definitely_exit_loop(else_b, lp.label) =>
            {
                let Expr::Ident(iv) = l.as_ref() else {
                    return None;
                };
                (iv.clone(), r.as_ref().clone(), then_b.as_slice())
            }
            [Stmt::ExprStmt(Expr::Assign(fl, fr)), Stmt::If(Expr::Ident(fu), then_b, Some(else_b))]
                if matches!(fl.as_ref(), Expr::Ident(fn_) if fn_ == fu)
                    && stmts_definitely_exit_loop(else_b, lp.label) =>
            {
                let Expr::Binary(BinOp::Lt, l, r) = fr.as_ref() else {
                    return None;
                };
                let Expr::Ident(iv) = l.as_ref() else {
                    return None;
                };
                (iv.clone(), r.as_ref().clone(), then_b.as_slice())
            }
            _ => return None,
        }
    };
    // `bound` must be an exact u32 constant, a loop-invariant identifier, or an invariant
    // slice/vec length property (`k.len` / `k.$l` / `k.length`) in a call-free loop.
    let bound_invariant = match &bound {
        Expr::Ident(b_id) => b_id != &iv && !assigned_in_loop.contains(b_id),
        Expr::Member(obj, prop)
            if matches!(prop.as_str(), "len" | "length" | rcgjs_object::ptr::LEN) =>
        {
            match obj.as_ref() {
                Expr::Ident(b_id)
                    if b_id != &iv
                        && !assigned_in_loop.contains(b_id)
                        && !lp.cond.is_some_and(expr_has_non_panic_call)
                        && !stmts_have_non_panic_call(lp.body) =>
                {
                    let mut prop_w = HashSet::new();
                    if let Some(c) = lp.cond {
                        collect_any_prop_name_writes_expr(c, &mut prop_w);
                    }
                    collect_any_prop_name_writes_stmts(lp.body, &mut prop_w);
                    !prop_w.contains(prop) && (prop != "length" || !stmts_have_index_write(lp.body))
                }
                _ => false,
            }
        }
        other => exact_u32(other).is_some(),
    };
    if !bound_invariant {
        return None;
    }
    // Verify EVERY assignment to `iv` inside `body` is a monotonic `+ 1` step.
    if !all_iv_writes_are_plus_one(body, &iv) {
        return None;
    }
    let iv_min = find_prior_const_init(enclosing, loop_idx, &iv)
        .or_else(|| pre_loop_consts.and_then(|m| m.get(&iv).copied()));
    Some(CounterInfo { iv, bound, iv_min })
}

fn all_iv_writes_are_plus_one(stmts: &[Stmt], iv: &str) -> bool {
    fn check_stmts(
        stmts: &[Stmt],
        iv: &str,
        local_plus_one: &mut HashSet<String>,
        saw_write: &mut bool,
    ) -> bool {
        for s in stmts {
            match s {
                Stmt::ExprStmt(Expr::Assign(lhs, rhs)) => {
                    if expr_writes_ident(rhs, iv) {
                        return false;
                    }
                    if let Expr::Ident(id) = lhs.as_ref() {
                        if id == iv {
                            *saw_write = true;
                            let ok = is_iv_plus_one(rhs, iv)
                                || matches!(rhs.as_ref(), Expr::Ident(n) if local_plus_one.contains(n));
                            if !ok {
                                return false;
                            }
                            local_plus_one.clear();
                        } else if is_iv_plus_one(rhs, iv) {
                            local_plus_one.insert(id.clone());
                        } else {
                            local_plus_one.remove(id);
                        }
                    } else if expr_writes_ident(lhs, iv) {
                        return false;
                    }
                }
                Stmt::ExprStmt(e) | Stmt::Throw(e) | Stmt::Return(Some(e)) => {
                    if expr_writes_ident(e, iv) {
                        return false;
                    }
                }
                Stmt::If(c, a, b) => {
                    if expr_writes_ident(c, iv) {
                        return false;
                    }
                    let mut a_p = local_plus_one.clone();
                    if !check_stmts(a, iv, &mut a_p, saw_write) {
                        return false;
                    }
                    if let Some(b) = b {
                        let mut b_p = local_plus_one.clone();
                        if !check_stmts(b, iv, &mut b_p, saw_write) {
                            return false;
                        }
                    }
                    let mut w = HashSet::new();
                    collect_written_idents_stmts_with(a, &mut w, WriteScanMode::NON_DIVERGING);
                    if let Some(b) = b {
                        collect_written_idents_stmts_with(b, &mut w, WriteScanMode::NON_DIVERGING);
                    }
                    for k in w {
                        local_plus_one.remove(&k);
                    }
                }
                Stmt::Block(b) => {
                    if !check_stmts(b, iv, local_plus_one, saw_write) {
                        return false;
                    }
                }
                Stmt::Labeled(_, inner) => {
                    if !check_stmts(
                        std::slice::from_ref(inner.as_ref()),
                        iv,
                        local_plus_one,
                        saw_write,
                    ) {
                        return false;
                    }
                }
                Stmt::LoopForever(_, b) | Stmt::While(_, b) => {
                    let mut w = HashSet::new();
                    collect_written_idents_stmts_with(b, &mut w, WriteScanMode::NON_DIVERGING);
                    if w.contains(iv) {
                        return false;
                    }
                    for k in w {
                        local_plus_one.remove(&k);
                    }
                }
                Stmt::Switch(d, cases) => {
                    if expr_writes_ident(d, iv) {
                        return false;
                    }
                    for c in cases {
                        let mut w = HashSet::new();
                        collect_written_idents_stmts_with(
                            &c.body,
                            &mut w,
                            WriteScanMode::NON_DIVERGING,
                        );
                        if w.contains(iv) {
                            return false;
                        }
                    }
                    local_plus_one.clear();
                }
                _ => {}
            }
        }
        true
    }
    let mut local_plus_one: HashSet<String> = HashSet::new();
    let mut saw_write = false;
    check_stmts(stmts, iv, &mut local_plus_one, &mut saw_write) && saw_write
}

// =================================================================================================
// 1. Guarded `f2i` Folding & Nested `if` Collapse
// =================================================================================================

pub(in super::super) fn fold_guarded_f2i(stmts: &mut [Stmt]) {
    collapse_nested_ifs(stmts);
    let mut in_i32_range: HashSet<String> = HashSet::new();
    fold_f2i_in_stmts(stmts, &mut in_i32_range);
}

fn collapse_nested_ifs(stmts: &mut [Stmt]) {
    struct Collapser;
    impl VisitMut for Collapser {
        fn visit_stmt_mut(&mut self, stmt: &mut Stmt) {
            if matches!(stmt, Stmt::FunctionDecl { .. }) {
                return;
            }
            jsast::walk_stmt_mut(self, stmt);
            if let Stmt::If(cond, then_body, None) = stmt {
                while then_body.len() == 1
                    && matches!(then_body.first(), Some(Stmt::If(_, _, None)))
                {
                    let Some(Stmt::If(inner_cond, inner_then, None)) = then_body.pop() else {
                        break;
                    };
                    let outer = std::mem::replace(cond, Expr::Bool(false));
                    *cond = Expr::Binary(BinOp::And, Box::new(outer), Box::new(inner_cond));
                    *then_body = inner_then;
                }
            }
        }
        fn visit_expr_mut(&mut self, _: &mut Expr) {}
    }
    Collapser.visit_stmts_mut(stmts);
}

/// Checks if `cond` (conjunction of comparisons) proves `v >= -2147483648 && v <= 2147483647`.
fn extract_i32_range_vars(cond: &Expr) -> Vec<String> {
    let mut ge_min: HashSet<String> = HashSet::new();
    let mut le_max: HashSet<String> = HashSet::new();
    fn visit(e: &Expr, ge_min: &mut HashSet<String>, le_max: &mut HashSet<String>) {
        match e {
            Expr::Binary(BinOp::And, l, r) => {
                visit(l, ge_min, le_max);
                visit(r, ge_min, le_max);
            }
            Expr::Binary(BinOp::Ge, l, r) => {
                if let (Expr::Ident(v), Some(-2147483648)) = (l.as_ref(), exact_i32(r)) {
                    ge_min.insert(v.clone());
                } else if let (Some(2147483647), Expr::Ident(v)) = (exact_i32(l), r.as_ref()) {
                    le_max.insert(v.clone());
                }
            }
            Expr::Binary(BinOp::Le, l, r) => {
                if let (Expr::Ident(v), Some(2147483647)) = (l.as_ref(), exact_i32(r)) {
                    le_max.insert(v.clone());
                } else if let (Some(-2147483648), Expr::Ident(v)) = (exact_i32(l), r.as_ref()) {
                    ge_min.insert(v.clone());
                }
            }
            _ => {}
        }
    }
    visit(cond, &mut ge_min, &mut le_max);
    ge_min.intersection(&le_max).cloned().collect()
}

/// Matches `v <= -2147483648 ? -2147483648 : (v >= 2147483647 ? 2147483647 : v | 0)` for `v` in
/// `in_i32_range` and replaces it with `v | 0`.
fn is_i32_clamp_for(expr: &Expr, in_i32_range: &HashSet<String>) -> Option<String> {
    let Expr::Cond(c1, t1, e1) = expr else {
        return None;
    };
    let Expr::Binary(BinOp::Le, c1_l, c1_r) = c1.as_ref() else {
        return None;
    };
    let Expr::Ident(v) = c1_l.as_ref() else {
        return None;
    };
    if !in_i32_range.contains(v)
        || exact_i32(c1_r) != Some(-2147483648)
        || exact_i32(t1) != Some(-2147483648)
    {
        return None;
    }
    let Expr::Cond(c2, t2, e2) = e1.as_ref() else {
        return None;
    };
    let Expr::Binary(BinOp::Ge, c2_l, c2_r) = c2.as_ref() else {
        return None;
    };
    if !matches!(c2_l.as_ref(), Expr::Ident(v2) if v2 == v)
        || exact_i32(c2_r) != Some(2147483647)
        || exact_i32(t2) != Some(2147483647)
    {
        return None;
    }
    let Expr::Binary(BinOp::BitOr, e2_l, e2_r) = e2.as_ref() else {
        return None;
    };
    if matches!(e2_l.as_ref(), Expr::Ident(v3) if v3 == v) && exact_i32(e2_r) == Some(0) {
        Some(v.clone())
    } else {
        None
    }
}

fn rewrite_f2i_expr(expr: &mut Expr, in_i32_range: &mut HashSet<String>) {
    struct Rewriter<'a>(&'a mut HashSet<String>);
    impl VisitMut for Rewriter<'_> {
        fn visit_expr_mut(&mut self, expr: &mut Expr) {
            if let Some(v) = is_i32_clamp_for(expr, self.0) {
                *expr = Expr::Binary(
                    BinOp::BitOr,
                    Box::new(Expr::Ident(v)),
                    Box::new(Expr::Num(0.0)),
                );
                return;
            }
            match expr {
                Expr::Arrow(..) => {}
                Expr::Assign(lhs, rhs) | Expr::CompoundAssign(_, lhs, rhs) => {
                    self.visit_expr_mut(rhs);
                    if let Expr::Ident(n) = lhs.as_ref() {
                        self.0.remove(n);
                    } else {
                        self.visit_expr_mut(lhs);
                    }
                }
                Expr::Cond(c, t, e) => {
                    self.visit_expr_mut(c);
                    let mut t_set = self.0.clone();
                    for v in extract_i32_range_vars(c) {
                        t_set.insert(v);
                    }
                    Rewriter(&mut t_set).visit_expr_mut(t);
                    let mut e_set = self.0.clone();
                    Rewriter(&mut e_set).visit_expr_mut(e);
                    // Any variable written in either branch is invalidated.
                    let mut written = HashSet::new();
                    collect_written_idents_expr(t, &mut written);
                    collect_written_idents_expr(e, &mut written);
                    for w in written {
                        self.0.remove(&w);
                    }
                }
                _ => jsast::walk_expr_mut(self, expr),
            }
        }
    }
    Rewriter(in_i32_range).visit_expr_mut(expr);
}

fn fold_f2i_in_stmts(stmts: &mut [Stmt], in_i32_range: &mut HashSet<String>) {
    for stmt in stmts.iter_mut() {
        if let Some(lp) = stmt.as_loop_mut() {
            let mut written = HashSet::new();
            if let Some(cond) = lp.cond.as_deref() {
                collect_written_idents_expr(cond, &mut written);
            }
            collect_written_idents_stmts_with(lp.body, &mut written, WriteScanMode::ALL);
            for w in &written {
                in_i32_range.remove(w);
            }
            let mut b_set = in_i32_range.clone();
            if let Some(cond) = lp.cond {
                rewrite_f2i_expr(cond, in_i32_range);
                for v in extract_i32_range_vars(cond) {
                    b_set.insert(v);
                }
            }
            fold_f2i_in_stmts(lp.body, &mut b_set);
            continue;
        }
        match stmt {
            Stmt::ExprStmt(e) | Stmt::Throw(e) | Stmt::Return(Some(e)) => {
                rewrite_f2i_expr(e, in_i32_range);
            }
            Stmt::Let(n, init) => {
                if let Some(e) = init {
                    rewrite_f2i_expr(e, in_i32_range);
                }
                in_i32_range.remove(n);
            }
            Stmt::Const(n, e) => {
                rewrite_f2i_expr(e, in_i32_range);
                in_i32_range.remove(n);
            }
            Stmt::Lets(decls) => {
                for (n, init) in decls {
                    if let Some(e) = init {
                        rewrite_f2i_expr(e, in_i32_range);
                    }
                    in_i32_range.remove(n);
                }
            }
            Stmt::If(cond, then_body, else_body) => {
                rewrite_f2i_expr(cond, in_i32_range);
                let mut then_set = in_i32_range.clone();
                for v in extract_i32_range_vars(cond) {
                    then_set.insert(v);
                }
                fold_f2i_in_stmts(then_body, &mut then_set);
                if let Some(eb) = else_body {
                    let mut else_set = in_i32_range.clone();
                    fold_f2i_in_stmts(eb, &mut else_set);
                }
                let mut written = HashSet::new();
                collect_written_idents_stmts_with(then_body, &mut written, WriteScanMode::ALL);
                if let Some(eb) = else_body {
                    collect_written_idents_stmts_with(eb, &mut written, WriteScanMode::ALL);
                }
                for w in written {
                    in_i32_range.remove(&w);
                }
            }
            Stmt::Switch(disc, cases) => {
                rewrite_f2i_expr(disc, in_i32_range);
                let mut written = HashSet::new();
                for c in cases.iter_mut() {
                    let mut c_set = in_i32_range.clone();
                    fold_f2i_in_stmts(&mut c.body, &mut c_set);
                    collect_written_idents_stmts_with(&c.body, &mut written, WriteScanMode::ALL);
                }
                for w in written {
                    in_i32_range.remove(&w);
                }
            }
            Stmt::Block(b) => fold_f2i_in_stmts(b, in_i32_range),
            Stmt::Labeled(_, inner) => {
                let mut written = HashSet::new();
                collect_written_idents_stmts_with(
                    std::slice::from_ref(inner.as_ref()),
                    &mut written,
                    WriteScanMode::ALL,
                );
                let mut inner_set = in_i32_range.clone();
                fold_f2i_in_stmts(std::slice::from_mut(inner.as_mut()), &mut inner_set);
                for w in written {
                    in_i32_range.remove(&w);
                }
            }
            Stmt::TryCatch { body, handler, .. } => {
                let mut written = HashSet::new();
                collect_written_idents_stmts_with(body, &mut written, WriteScanMode::ALL);
                collect_written_idents_stmts_with(handler, &mut written, WriteScanMode::ALL);
                let mut b_set = in_i32_range.clone();
                fold_f2i_in_stmts(body, &mut b_set);
                let mut h_set = in_i32_range.clone();
                for w in &written {
                    h_set.remove(w);
                    in_i32_range.remove(w);
                }
                fold_f2i_in_stmts(handler, &mut h_set);
            }
            _ => {}
        }
    }
}

// =================================================================================================
// 2. Dead Fresh `.slice()` Clone Elision (`aC = [...]; Z = aC.slice(); data: Z.slice()`)
// =================================================================================================

pub(in super::super) fn elide_dead_fresh_slice_clones(
    stmts: &mut Vec<Stmt>,
    local_names: &HashSet<String>,
) {
    // Run up to 3 rounds so chained `aC = [...]; Z = aC.slice(); data: Z.slice()` collapses fully.
    for _ in 0..3 {
        let rw = scan_local_rw_usage(stmts, Some(local_names));
        if rw.has_raw {
            return;
        }
        let mut elider = FreshSliceElider {
            usage: &rw.usage,
            changed: false,
        };
        elider.visit_slice(stmts);
        if !elider.changed {
            break;
        }
    }
    // Rewrite dead-source `e = e[h..].to_vec()` on TypedArray `NativeVec`s to in-place
    // `e.buf.copyWithin(0, h, end); e.len = new_len;` (`big-js` `div`/`normalize`).
    elide_dead_vec_self_slice_clones(stmts, local_names);
}

fn fresh_array_obj_keys(expr: &Expr) -> Option<Vec<String>> {
    let Expr::Array(items) = expr else {
        return None;
    };
    if items.is_empty() {
        return None;
    }
    let mut expected: Option<Vec<String>> = None;
    for item in items {
        let Expr::Object(entries) = item else {
            return None;
        };
        let mut keys: Vec<String> = entries.iter().map(|(k, _)| k.clone()).collect();
        keys.sort();
        keys.dedup();
        if keys.len() != entries.len() {
            return None;
        }
        match &expected {
            None => expected = Some(keys),
            Some(prev) if prev == &keys => {}
            Some(_) => return None,
        }
    }
    expected
}

fn is_void_expr(expr: &Expr) -> bool {
    matches!(expr, Expr::Undefined)
        || matches!(expr, Expr::Unary(UnOp::Void, inner) if exact_u32(inner) == Some(0))
}

fn is_shallow_obj_copy_of(expr: &Expr, param: &str, expected_keys: &[String]) -> bool {
    let Expr::Object(entries) = expr else {
        return false;
    };
    if entries.len() != expected_keys.len() {
        return false;
    }
    let mut keys: Vec<String> = Vec::with_capacity(entries.len());
    for (k, v) in entries {
        let ok = matches!(
            v,
            Expr::Member(obj, prop) if prop == k && matches!(obj.as_ref(), Expr::Ident(id) if id == param)
        );
        if !ok {
            return false;
        }
        keys.push(k.clone());
    }
    keys.sort();
    keys == expected_keys
}

fn is_shallow_obj_clone_map(expr: &Expr, target: &str, expected_keys: &[String]) -> bool {
    let Expr::Call(callee, args) = expr else {
        return false;
    };
    if args.len() != 1 {
        return false;
    }
    let is_target_map = matches!(
        callee.as_ref(),
        Expr::Member(obj, prop) if prop == "map" && matches!(obj.as_ref(), Expr::Ident(id) if id == target)
    );
    if !is_target_map {
        return false;
    }
    let Expr::Arrow(params, ArrowBody::Expr(body)) = &args[0] else {
        return false;
    };
    if params.len() != 1 {
        return false;
    }
    let p = &params[0];
    if is_shallow_obj_copy_of(body, p, expected_keys) {
        return true;
    }
    if let Expr::Cond(cond, then_e, else_e) = body.as_ref() {
        let is_p_ne_undef = |e: &Expr| -> Option<bool> {
            let Expr::Binary(op, l, r) = e else {
                return None;
            };
            let matches_pair = (matches!(l.as_ref(), Expr::Ident(id) if id == p)
                && is_void_expr(r))
                || (is_void_expr(l) && matches!(r.as_ref(), Expr::Ident(id) if id == p));
            if !matches_pair {
                return None;
            }
            match op {
                BinOp::StrictNe => Some(true),
                BinOp::StrictEq => Some(false),
                _ => None,
            }
        };
        if let Some(true) = is_p_ne_undef(cond) {
            return is_shallow_obj_copy_of(then_e, p, expected_keys) && is_void_expr(else_e);
        }
        if let Some(false) = is_p_ne_undef(cond) {
            return is_void_expr(then_e) && is_shallow_obj_copy_of(else_e, p, expected_keys);
        }
    }
    false
}

fn is_fresh_array_expr(expr: &Expr) -> bool {
    match expr {
        Expr::Array(_) => true,
        Expr::Call(callee, args) if args.is_empty() => {
            matches!(callee.as_ref(), Expr::Member(_, prop) if prop == "slice")
        }
        _ => false,
    }
}

fn extract_fresh_array_def(
    stmt: &Stmt,
    fresh_vars: &HashSet<String>,
    fresh_obj_keys: &HashMap<String, Vec<String>>,
) -> Option<(String, Option<Vec<String>>)> {
    fn from_expr(
        expr: &Expr,
        fresh_vars: &HashSet<String>,
        fresh_obj_keys: &HashMap<String, Vec<String>>,
    ) -> Option<(String, Option<Vec<String>>)> {
        match expr {
            Expr::Assign(lhs, rhs) => {
                let Expr::Ident(name) = lhs.as_ref() else {
                    return None;
                };
                if let Some(keys) = fresh_array_obj_keys(rhs) {
                    return Some((name.clone(), Some(keys)));
                }
                if let Expr::Ident(src) = rhs.as_ref() {
                    if fresh_vars.contains(src) {
                        return Some((name.clone(), fresh_obj_keys.get(src).cloned()));
                    }
                }
                if is_fresh_array_expr(rhs) {
                    return Some((name.clone(), None));
                }
                None
            }
            Expr::Seq(items) => items
                .last()
                .and_then(|e| from_expr(e, fresh_vars, fresh_obj_keys)),
            _ => None,
        }
    }
    match stmt {
        Stmt::ExprStmt(e) => from_expr(e, fresh_vars, fresh_obj_keys),
        _ => None,
    }
}

fn replace_ident_slice_call_stmt(
    stmt: &mut Stmt,
    target: &str,
    expected_obj_keys: Option<&[String]>,
) -> bool {
    struct Replacer<'a> {
        target: &'a str,
        expected_obj_keys: Option<&'a [String]>,
        changed: bool,
    }
    impl VisitMut for Replacer<'_> {
        fn visit_stmt_mut(&mut self, stmt: &mut Stmt) {
            if !matches!(stmt, Stmt::FunctionDecl { .. }) {
                jsast::walk_stmt_mut(self, stmt);
            }
        }
        fn visit_expr_mut(&mut self, expr: &mut Expr) {
            if matches!(expr, Expr::Arrow(..)) {
                return;
            }
            if let Expr::Call(callee, args) = expr {
                if args.is_empty() {
                    if let Expr::Member(obj, prop) = callee.as_ref() {
                        if prop == "slice"
                            && matches!(obj.as_ref(), Expr::Ident(id) if id == self.target)
                        {
                            *expr = Expr::Ident(self.target.to_owned());
                            self.changed = true;
                            return;
                        }
                    }
                }
            }
            if let Some(keys) = self.expected_obj_keys {
                if is_shallow_obj_clone_map(expr, self.target, keys) {
                    *expr = Expr::Ident(self.target.to_owned());
                    self.changed = true;
                    return;
                }
            }
            jsast::walk_expr_mut(self, expr);
        }
    }
    let mut replacer = Replacer {
        target,
        expected_obj_keys,
        changed: false,
    };
    replacer.visit_stmt_mut(stmt);
    replacer.changed
}

struct FreshSliceElider<'a> {
    usage: &'a HashMap<String, LocalRwUsage>,
    changed: bool,
}

impl FreshSliceElider<'_> {
    fn visit_slice(&mut self, stmts: &mut [Stmt]) {
        let mut fresh_vars: HashSet<String> = HashSet::new();
        let mut fresh_obj_keys: HashMap<String, Vec<String>> = HashMap::new();
        for i in 0..stmts.len() {
            // Recurse into child blocks first.
            self.visit_stmt_mut(&mut stmts[i]);
            if let Some((v, obj_keys)) =
                extract_fresh_array_def(&stmts[i], &fresh_vars, &fresh_obj_keys)
            {
                if self
                    .usage
                    .get(&v)
                    .is_some_and(|u| u.writes == 1 && u.reads == 1 && !u.in_closure && !u.shadowed)
                {
                    fresh_vars.insert(v.clone());
                    if let Some(ref k) = obj_keys {
                        fresh_obj_keys.insert(v.clone(), k.clone());
                    }
                    // Replace the single `v.slice()` or pure shallow-object-copy `v.map(...)` in
                    // trailing sibling statements.
                    for tail in &mut stmts[i + 1..] {
                        if replace_ident_slice_call_stmt(tail, &v, obj_keys.as_deref()) {
                            self.changed = true;
                            break;
                        }
                    }
                }
            }
        }
    }
}

impl VisitMut for FreshSliceElider<'_> {
    fn visit_stmt_mut(&mut self, stmt: &mut Stmt) {
        if !matches!(stmt, Stmt::FunctionDecl { .. }) {
            jsast::walk_stmt_mut(self, stmt);
        }
    }

    fn visit_expr_mut(&mut self, _: &mut Expr) {}

    fn visit_block_mut(&mut self, stmts: &mut Vec<Stmt>) {
        self.visit_slice(stmts);
    }
}

// =================================================================================================
// 2b. Dead-Source `e = e[h..].to_vec()` -> In-Place `copyWithin` (`big-js` `div`/`normalize`)
// =================================================================================================

fn is_ta_nv_with_cap_name(name: &str) -> bool {
    let suffix = name
        .strip_prefix("nv_with_cap_")
        .or_else(|| name.strip_prefix("$rt_nv_with_cap_"));
    matches!(
        suffix,
        Some("u8" | "i8" | "u16" | "i16" | "u32" | "i32" | "f32" | "f64")
    )
}

fn match_ta_nv_with_cap(expr: &Expr) -> Option<Expr> {
    if let Some((method, args)) = rt_call(expr) {
        if is_ta_nv_with_cap_name(method) && !args.is_empty() {
            return Some(args[0].clone());
        }
    }
    if let Expr::Call(callee, args) = expr {
        if let Expr::Ident(name) = callee.as_ref() {
            if is_ta_nv_with_cap_name(name) && !args.is_empty() {
                return Some(args[0].clone());
            }
        }
    }
    None
}

fn is_ta_nv_from_slice_name(name: &str) -> bool {
    let suffix = name
        .strip_prefix("nv_from_slice_")
        .or_else(|| name.strip_prefix("$rt_nv_from_slice_"));
    matches!(
        suffix,
        Some("u8" | "i8" | "u16" | "i16" | "u32" | "i32" | "f32" | "f64")
    )
}

fn match_nv_from_slice_call(expr: &Expr) -> Option<(Expr, Expr, Expr)> {
    let args = if let Some((method, args)) = rt_call(expr) {
        is_ta_nv_from_slice_name(method).then_some(args)?
    } else if let Expr::Call(callee, args) = expr {
        match callee.as_ref() {
            Expr::Ident(name) if is_ta_nv_from_slice_name(name) => args.as_slice(),
            _ => return None,
        }
    } else {
        return None;
    };
    if args.len() >= 3 {
        Some((args[0].clone(), args[1].clone(), args[2].clone()))
    } else {
        None
    }
}

fn strip_zero_add(expr: &Expr) -> &Expr {
    let inner = match expr {
        Expr::Binary(BinOp::UShr, l, r) if exact_u32(r) == Some(0) => l.as_ref(),
        Expr::Binary(BinOp::BitOr, l, r) if exact_i32(r) == Some(0) => l.as_ref(),
        other => other,
    };
    match inner {
        Expr::Binary(BinOp::Add, l, r) if is_zero_num(l) => strip_zero_add(r),
        Expr::Binary(BinOp::Add, l, r) if is_zero_num(r) => strip_zero_add(l),
        _ => expr,
    }
}

fn unwrap_u32_sub(expr: &Expr) -> Option<(&Expr, &Expr)> {
    let inner = match expr {
        Expr::Binary(BinOp::UShr, l, r) if exact_u32(r) == Some(0) => l.as_ref(),
        Expr::Binary(BinOp::BitOr, l, r) if exact_i32(r) == Some(0) => l.as_ref(),
        other => other,
    };
    match inner {
        Expr::Binary(BinOp::Sub, l, r) => Some((l.as_ref(), r.as_ref())),
        _ => None,
    }
}

fn expr_resolves_to_vec_prop(
    expr: &Expr,
    vec_name: &str,
    prop: &str,
    aliases: &HashMap<String, String>,
) -> bool {
    if ident_member(expr, prop) == Some(vec_name) {
        return true;
    }
    matches!(expr, Expr::Ident(id) if aliases.get(id).map(String::as_str) == Some(vec_name))
}

fn is_nonneg_int_expr_basic(expr: &Expr, nonneg: &HashSet<String>) -> bool {
    if exact_u32(expr).is_some() || super::super::post_opt::is_proven_nonneg_i31(expr) {
        return true;
    }
    match expr {
        Expr::Ident(id) => nonneg.contains(id),
        Expr::Binary(BinOp::UShr, _, _) => true,
        Expr::Member(_, prop)
            if prop == "len" || prop == "length" || prop == rcgjs_object::ptr::LEN =>
        {
            true
        }
        _ => false,
    }
}

fn record_panic_le_guard(
    cond: &Expr,
    len_aliases: &HashMap<String, String>,
    guarded_le_len: &mut Vec<(String, Expr)>,
) {
    let mut push_unique = |v: String, e: Expr| {
        if !guarded_le_len.iter().any(|(ev, ee)| ev == &v && ee == &e) {
            guarded_le_len.push((v, e));
        }
    };
    let resolve_vec = |e: &Expr| -> Option<String> {
        if let Some(v) = ident_member(e, "len") {
            return Some(v.to_owned());
        }
        match e {
            Expr::Ident(id) => len_aliases.get(id).cloned(),
            _ => None,
        }
    };
    match cond {
        // `if (h > e.len) panic;` or `if (h >= e.len) panic;` -> `h <= e.len`
        Expr::Binary(BinOp::Gt | BinOp::Ge, l, r) => {
            if let Some(v) = resolve_vec(r) {
                push_unique(v, (**l).clone());
            }
        }
        // `if (e.len < h) panic;` or `if (e.len <= h) panic;` -> `h <= e.len`
        Expr::Binary(BinOp::Lt | BinOp::Le, l, r) => {
            if let Some(v) = resolve_vec(l) {
                push_unique(v, (**r).clone());
            }
        }
        // `if (!(h <= e.len)) panic;` or `if (!(h < e.len)) panic;`
        Expr::Unary(UnOp::Not, inner) => match inner.as_ref() {
            Expr::Binary(BinOp::Le | BinOp::Lt, l, r) => {
                if let Some(v) = resolve_vec(r) {
                    push_unique(v, (**l).clone());
                }
            }
            Expr::Binary(BinOp::Ge | BinOp::Gt, l, r) => {
                if let Some(v) = resolve_vec(l) {
                    push_unique(v, (**r).clone());
                }
            }
            _ => {}
        },
        _ => {}
    }
}

/// Checks if `expr` is `{ $b: buf, $o: off }` or `{ $b: buf, $o: off, $l: len }` (or `{ buf, off }`)
/// and returns `(buf, off)`.
fn match_slot_obj(expr: &Expr) -> Option<(&Expr, &Expr)> {
    let Expr::Object(entries) = expr else {
        return None;
    };
    if entries.len() != 2 && entries.len() != 3 {
        return None;
    }
    let mut buf = None;
    let mut off = None;
    for (k, v) in entries {
        if k == rcgjs_object::ptr::BUF || k == "buf" {
            buf = Some(v);
        } else if k == rcgjs_object::ptr::OFF || k == "off" {
            off = Some(v);
        } else if k != rcgjs_object::ptr::LEN && k != "len" {
            return None;
        }
    }
    buf.zip(off)
}

fn stmt_simple_binding(stmt: &Stmt) -> Option<(&str, &Expr)> {
    match stmt {
        Stmt::ExprStmt(Expr::Assign(lhs, rhs)) => match lhs.as_ref() {
            Expr::Ident(id) => Some((id.as_str(), rhs.as_ref())),
            _ => None,
        },
        Stmt::Const(id, rhs) | Stmt::Let(id, Some(rhs)) => Some((id.as_str(), rhs)),
        _ => None,
    }
}

/// Checks whether `stmts` may read `ident` before unconditionally overwriting it:
/// - `Some(true)`: `ident` may be read before being overwritten.
/// - `Some(false)`: `ident` is definitely overwritten without being read first.
/// - `None`: `stmts` neither reads nor unconditionally overwrites `ident`.
fn stmts_may_read_before_kill(stmts: &[Stmt], ident: &str) -> Option<bool> {
    for stmt in stmts {
        match stmt {
            Stmt::ExprStmt(Expr::Assign(lhs, rhs)) => {
                if expr_reads_ident(rhs, ident) {
                    return Some(true);
                }
                if matches!(lhs.as_ref(), Expr::Ident(id) if id == ident) {
                    return Some(false);
                }
                if expr_reads_ident(lhs, ident) {
                    return Some(true);
                }
            }
            Stmt::Const(id, rhs) | Stmt::Let(id, Some(rhs)) => {
                if expr_reads_ident(rhs, ident) {
                    return Some(true);
                }
                if id == ident {
                    return Some(false);
                }
            }
            Stmt::Let(id, None) if id == ident => return Some(false),
            Stmt::Block(b) => {
                if let Some(res) = stmts_may_read_before_kill(b, ident) {
                    return Some(res);
                }
            }
            other => {
                if stmts_read_ident(std::slice::from_ref(other), ident) {
                    return Some(true);
                }
            }
        }
    }
    None
}

fn stmts_only_ta_copy_calls(stmts: &[Stmt]) -> bool {
    struct Check;
    impl TryVisit for Check {
        type Break = ();
        fn visit_stmt(&mut self, stmt: &Stmt) -> ControlFlow<()> {
            if matches!(stmt, Stmt::FunctionDecl { .. }) {
                return ControlFlow::Break(());
            }
            jsast::try_walk_stmt(self, stmt)
        }
        fn visit_expr(&mut self, expr: &Expr) -> ControlFlow<()> {
            match expr {
                Expr::New(..) | Expr::Raw(_) | Expr::Arrow(..) => ControlFlow::Break(()),
                Expr::Call(callee, args) => {
                    let ok = matches!(
                        callee.as_ref(),
                        Expr::Member(_, prop) if matches!(prop.as_str(), "set" | "subarray")
                    );
                    if !ok {
                        return ControlFlow::Break(());
                    }
                    self.visit_expr(callee)?;
                    for a in args {
                        self.visit_expr(a)?;
                    }
                    ControlFlow::Continue(())
                }
                _ => jsast::try_walk_expr(self, expr),
            }
        }
    }
    Check.visit_stmts(stmts).is_continue()
}

/// Matches a copy of `count` elements from `(src_buf, start_off)` into `(dst_buf, 0)` inside
/// `stmt` (handling `inline_ta_copy_nonoverlapping`, direct `__rt.copy_nonoverlapping`, and
/// `dst_buf.set(src_buf.subarray(start, end), 0)`).
#[allow(
    clippy::too_many_arguments,
    reason = "matches inline and direct TypedArray slice copy patterns against tracked aliases"
)]
fn match_vec_slice_copy_stmt(
    stmt: &Stmt,
    dst_vec: &str,
    dst_buf_aliases: &HashSet<String>,
    src_buf_aliases: &HashMap<String, String>,
    slot_aliases: &HashMap<String, (String, Expr)>,
    start_aliases: &HashMap<String, Expr>,
    expected_count: &Expr,
    len_aliases: &HashMap<String, String>,
) -> Option<(String, Expr, Option<Expr>)> {
    let is_dst_buf = |e: &Expr| {
        ident_member(e, "buf") == Some(dst_vec)
            || matches!(e, Expr::Ident(id) if dst_buf_aliases.contains(id))
    };
    let resolve_src_vec = |e: &Expr| -> Option<String> {
        if let Some(v) = ident_member(e, "buf") {
            return Some(v.to_owned());
        }
        if let Some(slot_id) = ident_member(e, rcgjs_object::ptr::BUF) {
            if let Some((v, _)) = slot_aliases.get(slot_id) {
                return Some(v.clone());
            }
        }
        match e {
            Expr::Ident(id) => src_buf_aliases.get(id).cloned(),
            _ => None,
        }
    };
    let resolve_off = |e: &Expr| -> Expr {
        let stripped = strip_zero_add(e);
        if let Some(slot_id) = ident_member(stripped, rcgjs_object::ptr::OFF) {
            if let Some((_, off)) = slot_aliases.get(slot_id) {
                return strip_zero_add(off).clone();
            }
        }
        if let Expr::Ident(id) = stripped {
            if let Some(orig) = start_aliases.get(id) {
                return strip_zero_add(orig).clone();
            }
        }
        stripped.clone()
    };

    // Unwrap optional `if (n > 0) { ... }` wrapper around the copy.
    if let Stmt::If(cond, then_b, None) = stmt {
        let is_gt_zero = matches!(
            cond,
            Expr::Binary(BinOp::Gt, l, r) if l.as_ref() == expected_count && is_zero_num(r)
        ) || matches!(
            cond,
            Expr::Binary(BinOp::Lt, l, r) if is_zero_num(l) && r.as_ref() == expected_count
        ) || matches!(
            cond,
            Expr::Binary(BinOp::StrictNe, l, r)
                if (l.as_ref() == expected_count && is_zero_num(r))
                    || (is_zero_num(l) && r.as_ref() == expected_count)
        );
        if is_gt_zero {
            let mut local_dst_bufs = dst_buf_aliases.clone();
            let mut local_src_bufs = src_buf_aliases.clone();
            let mut local_slots = slot_aliases.clone();
            let mut local_starts = start_aliases.clone();
            for (k, inner) in then_b.iter().enumerate() {
                if k + 1 == then_b.len() {
                    return match_vec_slice_copy_stmt(
                        inner,
                        dst_vec,
                        &local_dst_bufs,
                        &local_src_bufs,
                        &local_slots,
                        &local_starts,
                        expected_count,
                        len_aliases,
                    );
                }
                if let Some((id, rhs)) = stmt_simple_binding(inner) {
                    if ident_member(rhs, "buf") == Some(dst_vec) {
                        local_dst_bufs.insert(id.to_owned());
                        continue;
                    }
                    if let Some((sb, soff)) = match_slot_obj(rhs) {
                        if let Some(sv) = resolve_src_vec(sb) {
                            local_slots.insert(id.to_owned(), (sv, resolve_off(soff)));
                            continue;
                        }
                    }
                    if let Some(sv) = resolve_src_vec(rhs) {
                        local_src_bufs.insert(id.to_owned(), sv);
                        continue;
                    }
                    if !expr_has_side_effect(rhs) {
                        local_starts.insert(id.to_owned(), resolve_off(rhs));
                        continue;
                    }
                }
                return None;
            }
            return None;
        }
    }

    // Shape 1: `if (ArrayBuffer.isView(db) && ArrayBuffer.isView(sb) && db.constructor === sb.constructor) { ... } else { __rt.copy_nonoverlapping(...); }`
    if let Stmt::If(cond, then_b, Some(else_b)) = stmt {
        let is_same_ta_cond = matches!(
            cond,
            Expr::Binary(
                BinOp::And,
                _,
                r
            ) if matches!(
                r.as_ref(),
                Expr::Binary(BinOp::StrictEq, rl, rr)
                    if ident_member(rl, "constructor").is_some()
                        && ident_member(rr, "constructor").is_some()
            )
        );
        if is_same_ta_cond && else_b.len() == 1 && stmts_only_ta_copy_calls(then_b) {
            return match_vec_slice_copy_stmt(
                &else_b[0],
                dst_vec,
                dst_buf_aliases,
                src_buf_aliases,
                slot_aliases,
                start_aliases,
                expected_count,
                len_aliases,
            );
        }
        return None;
    }

    // Shape 2: `__rt.copy_nonoverlapping({ $b: db, $o: 0 }, { $b: sb, $o: h } | slot_id, n)`
    if let Stmt::ExprStmt(call_expr) = stmt {
        if let Some(("copy_nonoverlapping", args)) = rt_call(call_expr) {
            if args.len() >= 3 && &args[2] == expected_count {
                let (db, doff) = match_slot_obj(&args[0])?;
                if is_dst_buf(db) && is_zero_num(doff) {
                    if let Some((sb, soff)) = match_slot_obj(&args[1]) {
                        let src_vec = resolve_src_vec(sb)?;
                        return Some((src_vec, resolve_off(soff), None));
                    }
                    if let Expr::Ident(slot_id) = &args[1] {
                        if let Some((src_vec, soff)) = slot_aliases.get(slot_id) {
                            return Some((src_vec.clone(), soff.clone(), None));
                        }
                    }
                }
            }
        }
        // Shape 3: `db.set(sb.subarray(h, end), 0)`
        if let Expr::Call(callee, args) = call_expr {
            if let Expr::Member(db, prop) = callee.as_ref() {
                if prop == "set"
                    && is_dst_buf(db)
                    && (args.len() == 1 || (args.len() == 2 && is_zero_num(&args[1])))
                {
                    if let Expr::Call(sub_callee, sub_args) = &args[0] {
                        if let Expr::Member(sb, sub_prop) = sub_callee.as_ref() {
                            if sub_prop == "subarray" && sub_args.len() == 2 {
                                let src_vec = resolve_src_vec(sb)?;
                                let start = resolve_off(&sub_args[0]);
                                let end = &sub_args[1];
                                let end_is_vec_len =
                                    expr_resolves_to_vec_prop(end, &src_vec, "len", len_aliases);
                                let end_is_start_plus_n = matches!(
                                    end,
                                    Expr::Binary(BinOp::Add, l, r)
                                        if (l.as_ref() == &sub_args[0] && r.as_ref() == expected_count)
                                            || (r.as_ref() == &sub_args[0] && l.as_ref() == expected_count)
                                );
                                if end_is_vec_len || end_is_start_plus_n {
                                    return Some((
                                        src_vec,
                                        start,
                                        end_is_vec_len.then(|| end.clone()),
                                    ));
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    None
}

fn match_writeback_assign(
    stmt: &Stmt,
    src_vec: &str,
    dst_vec: &str,
    dst_buf_aliases: &HashSet<String>,
    expected_count: &Expr,
) -> Option<(bool, bool)> {
    // Returns `(wrote_buf, wrote_len)`.
    let check_pair = |lhs: &Expr, rhs: &Expr| -> Option<(bool, bool)> {
        if ident_member(lhs, "buf") == Some(src_vec)
            && (ident_member(rhs, "buf") == Some(dst_vec)
                || matches!(rhs, Expr::Ident(id) if dst_buf_aliases.contains(id)))
        {
            return Some((true, false));
        }
        if ident_member(lhs, "len") == Some(src_vec)
            && (ident_member(rhs, "len") == Some(dst_vec) || rhs == expected_count)
        {
            return Some((false, true));
        }
        None
    };
    match stmt {
        Stmt::ExprStmt(Expr::Assign(lhs, rhs)) => check_pair(lhs, rhs),
        Stmt::ExprStmt(Expr::Seq(items)) if items.len() == 2 => {
            let (Expr::Assign(l1, r1), Expr::Assign(l2, r2)) = (&items[0], &items[1]) else {
                return None;
            };
            let (b1, ln1) = check_pair(l1, r1)?;
            let (b2, ln2) = check_pair(l2, r2)?;
            Some((b1 || b2, ln1 || ln2))
        }
        _ => None,
    }
}

fn collect_inner_block_decls(stmts: &[Stmt], in_nested: bool, out: &mut HashSet<String>) {
    for stmt in stmts {
        match stmt {
            Stmt::Let(n, _) | Stmt::Const(n, _) if in_nested => {
                out.insert(n.clone());
            }
            Stmt::Lets(decls) if in_nested => {
                for (n, _) in decls {
                    out.insert(n.clone());
                }
            }
            Stmt::If(_, a, b) => {
                collect_inner_block_decls(a, true, out);
                if let Some(b) = b {
                    collect_inner_block_decls(b, true, out);
                }
            }
            Stmt::Block(b) | Stmt::While(_, b) | Stmt::LoopForever(_, b) => {
                collect_inner_block_decls(b, true, out);
            }
            Stmt::Labeled(_, inner) => {
                collect_inner_block_decls(std::slice::from_ref(inner.as_ref()), true, out);
            }
            Stmt::Switch(_, cases) => {
                for c in cases {
                    collect_inner_block_decls(&c.body, true, out);
                }
            }
            Stmt::TryCatch { body, handler, .. } => {
                collect_inner_block_decls(body, true, out);
                collect_inner_block_decls(handler, true, out);
            }
            _ => {}
        }
    }
}

fn elide_dead_vec_self_slice_clones(stmts: &mut Vec<Stmt>, local_names: &HashSet<String>) {
    if stmts_have_mutating_nested_fn(stmts) {
        return;
    }
    let rw = scan_local_rw_usage(stmts, Some(local_names));
    if rw.has_raw {
        return;
    }
    let usage = rw.usage;

    // Collect every variable ever assigned `<vec>.buf` (or `{ $b: <vec>.buf, ... }`) across the
    // function so we can guarantee no live alias of `e.buf` survives past the in-place `copyWithin`.
    let mut vec_buf_aliases_global: HashMap<String, Vec<String>> = HashMap::new();
    struct BufAliasScan<'a>(&'a mut HashMap<String, Vec<String>>);
    impl BufAliasScan<'_> {
        fn record(&mut self, alias: &str, rhs: &Expr) {
            if let Some(vec_id) = ident_member(rhs, "buf") {
                self.0
                    .entry(vec_id.to_owned())
                    .or_default()
                    .push(alias.to_owned());
            } else if let Some((sb, _)) = match_slot_obj(rhs) {
                if let Some(vec_id) = ident_member(sb, "buf") {
                    self.0
                        .entry(vec_id.to_owned())
                        .or_default()
                        .push(alias.to_owned());
                }
            }
        }
    }
    impl Visit for BufAliasScan<'_> {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            if matches!(stmt, Stmt::FunctionDecl { .. }) {
                return;
            }
            match stmt {
                Stmt::Const(alias, rhs) | Stmt::Let(alias, Some(rhs)) => self.record(alias, rhs),
                Stmt::Lets(decls) => {
                    for (alias, init) in decls {
                        if let Some(rhs) = init {
                            self.record(alias, rhs);
                        }
                    }
                }
                _ => {}
            }
            jsast::walk_stmt(self, stmt);
        }
        fn visit_expr(&mut self, expr: &Expr) {
            if matches!(expr, Expr::Arrow(..)) {
                return;
            }
            if let Expr::Assign(lhs, rhs) = expr {
                if let Expr::Ident(alias) = lhs.as_ref() {
                    self.record(alias, rhs);
                }
            }
            jsast::walk_expr(self, expr);
        }
    }
    BufAliasScan(&mut vec_buf_aliases_global).visit_stmts(stmts);

    // Check which local vars are NEVER used bare (only via `.buf`/`.len` or fresh assignment),
    // needed only for the `e = D;` whole-object rebind form.
    let mut bare_escaped: HashSet<String> = HashSet::new();
    struct BareEscapeScan<'a>(&'a mut HashSet<String>);
    impl Visit for BareEscapeScan<'_> {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            if !matches!(stmt, Stmt::FunctionDecl { .. }) {
                jsast::walk_stmt(self, stmt);
            }
        }
        fn visit_expr(&mut self, expr: &Expr) {
            match expr {
                Expr::Arrow(..) => {}
                Expr::Member(obj, prop)
                    if matches!(prop.as_str(), "buf" | "len")
                        && matches!(obj.as_ref(), Expr::Ident(_)) => {}
                Expr::Assign(lhs, rhs) if matches!(lhs.as_ref(), Expr::Ident(_)) => {
                    self.visit_expr(rhs);
                }
                Expr::Ident(id) => {
                    self.0.insert(id.clone());
                }
                _ => jsast::walk_expr(self, expr),
            }
        }
    }
    BareEscapeScan(&mut bare_escaped).visit_stmts(stmts);

    let root_ptr = stmts.as_ptr();
    visit_local_blocks_mut(stmts, false, |block| {
        let is_top_level = block.as_ptr() == root_ptr;
        let mut buf_aliases: HashMap<String, String> = HashMap::new();
        let mut slot_aliases: HashMap<String, (String, Expr)> = HashMap::new();
        let mut len_aliases: HashMap<String, String> = HashMap::new();
        let mut sub_defs: HashMap<String, (String, Expr)> = HashMap::new();
        let mut nonneg: HashSet<String> = HashSet::new();
        let mut guarded_le_len: Vec<(String, Expr)> = Vec::new();

        let mut i = 0usize;
        while i < block.len() {
            // Try matching `D = __rt.nv_with_cap_{ta}(n, max)` (or `nv_from_slice_{ta}`) at `block[i]`.
            if let Some((end_idx, repl)) = try_match_dead_vec_self_slice(
                block,
                i,
                is_top_level,
                local_names,
                &usage,
                &vec_buf_aliases_global,
                &bare_escaped,
                &buf_aliases,
                &slot_aliases,
                &len_aliases,
                &sub_defs,
                &nonneg,
                &guarded_le_len,
            ) {
                let n_repl = repl.len();
                block.splice(i..=end_idx, repl);
                // Invalidate tracked aliases for mutated vecs and advance past replacement.
                buf_aliases.clear();
                slot_aliases.clear();
                len_aliases.clear();
                sub_defs.clear();
                guarded_le_len.clear();
                i += n_repl;
                continue;
            }

            // Update straight-line tracking across `block[i]`.
            match &block[i] {
                Stmt::If(cond, then_b, None) if stmts_definitely_diverge(then_b) => {
                    record_panic_le_guard(cond, &len_aliases, &mut guarded_le_len);
                }
                s if stmt_simple_binding(s).is_some() => {
                    let (id, rhs) = stmt_simple_binding(s).expect("checked is_some");
                    let is_nn = is_nonneg_int_expr_basic(rhs, &nonneg);
                    let buf_v = ident_member(rhs, "buf").map(str::to_owned);
                    let slot_v = match_slot_obj(rhs).and_then(|(sb, soff)| {
                        let v = if let Some(v) = ident_member(sb, "buf") {
                            v.to_owned()
                        } else if let Expr::Ident(bid) = sb {
                            buf_aliases.get(bid)?.clone()
                        } else {
                            return None;
                        };
                        Some((v, strip_zero_add(soff).clone()))
                    });
                    let len_v = ident_member(rhs, "len").map(str::to_owned);
                    let sub_info = unwrap_u32_sub(rhs).and_then(|(l, r)| {
                        let vec_id = if let Some(v) = ident_member(l, "len") {
                            v.to_owned()
                        } else if let Expr::Ident(lid) = l {
                            len_aliases.get(lid)?.clone()
                        } else {
                            return None;
                        };
                        Some((vec_id, strip_zero_add(r).clone()))
                    });
                    // Invalidate dependents of `id`.
                    buf_aliases.remove(id);
                    buf_aliases.retain(|_, v| v != id);
                    slot_aliases.remove(id);
                    slot_aliases.retain(|_, (v, h)| v != id && !expr_reads_ident(h, id));
                    len_aliases.remove(id);
                    len_aliases.retain(|_, v| v != id);
                    sub_defs.remove(id);
                    sub_defs.retain(|_, (v, h)| v != id && !expr_reads_ident(h, id));
                    guarded_le_len.retain(|(v, h)| v != id && !expr_reads_ident(h, id));
                    nonneg.remove(id);

                    if is_nn {
                        nonneg.insert(id.to_owned());
                    }
                    if let Some(v) = buf_v {
                        if v != id {
                            buf_aliases.insert(id.to_owned(), v);
                        }
                    }
                    if let Some((v, off)) = slot_v {
                        if v != id {
                            slot_aliases.insert(id.to_owned(), (v, off));
                        }
                    }
                    if let Some(v) = len_v {
                        if v != id {
                            len_aliases.insert(id.to_owned(), v);
                        }
                    }
                    if let Some((v, h)) = sub_info {
                        if v != id {
                            sub_defs.insert(id.to_owned(), (v, h));
                        }
                    }
                }
                Stmt::ExprStmt(Expr::Assign(lhs, _)) => {
                    // Heap/property write invalidates length/buffer aliases.
                    if let Expr::Member(obj, prop) = lhs.as_ref() {
                        if let Expr::Ident(v) = obj.as_ref() {
                            if prop == "len" {
                                len_aliases.retain(|_, tv| tv != v);
                                sub_defs.retain(|_, (tv, _)| tv != v);
                                guarded_le_len.retain(|(tv, _)| tv != v);
                            } else if prop == "buf" {
                                buf_aliases.retain(|_, tv| tv != v);
                                slot_aliases.retain(|_, (tv, _)| tv != v);
                            }
                        }
                    }
                }
                stmt => {
                    // Conservative invalidation across loops/calls/branches, while preserving
                    // `nonneg` for monotonic `+ 1` loop counters (`h = 0; while (...) { h = h + 1; }`).
                    let mut written = HashSet::new();
                    collect_written_idents_stmts_with(
                        std::slice::from_ref(stmt),
                        &mut written,
                        WriteScanMode::NON_DIVERGING,
                    );
                    let mut preserve_nonneg = HashSet::new();
                    if let Some(lp) = stmt.as_loop() {
                        for w in &written {
                            if nonneg.contains(w) && all_iv_writes_are_plus_one(lp.body, w) {
                                preserve_nonneg.insert(w.clone());
                            }
                        }
                    }
                    if stmts_have_non_panic_call(std::slice::from_ref(stmt)) {
                        buf_aliases.clear();
                        slot_aliases.clear();
                        len_aliases.clear();
                        sub_defs.clear();
                        guarded_le_len.clear();
                    }
                    for w in written {
                        buf_aliases.remove(&w);
                        buf_aliases.retain(|_, v| v != &w);
                        slot_aliases.remove(&w);
                        slot_aliases.retain(|_, (v, h)| v != &w && !expr_reads_ident(h, &w));
                        len_aliases.remove(&w);
                        len_aliases.retain(|_, v| v != &w);
                        sub_defs.remove(&w);
                        sub_defs.retain(|_, (v, h)| v != &w && !expr_reads_ident(h, &w));
                        guarded_le_len.retain(|(v, h)| v != &w && !expr_reads_ident(h, &w));
                        if !preserve_nonneg.contains(&w) {
                            nonneg.remove(&w);
                        }
                    }
                }
            }
            i += 1;
        }
    });
}

#[allow(
    clippy::too_many_arguments,
    reason = "matches dead NativeVec self-slice copy pattern with precomputed block invariants"
)]
fn try_match_dead_vec_self_slice(
    block: &[Stmt],
    alloc_idx: usize,
    is_top_level: bool,
    local_names: &HashSet<String>,
    usage: &HashMap<String, LocalRwUsage>,
    vec_buf_aliases_global: &HashMap<String, Vec<String>>,
    bare_escaped: &HashSet<String>,
    buf_aliases: &HashMap<String, String>,
    slot_aliases: &HashMap<String, (String, Expr)>,
    len_aliases: &HashMap<String, String>,
    sub_defs: &HashMap<String, (String, Expr)>,
    nonneg: &HashSet<String>,
    guarded_le_len: &[(String, Expr)],
) -> Option<(usize, Vec<Stmt>)> {
    let (dst_vec, alloc_rhs) = stmt_simple_binding(&block[alloc_idx])?;
    let dst_vec_declared_here = matches!(&block[alloc_idx], Stmt::Const(..) | Stmt::Let(..));
    if !dst_vec_declared_here {
        if !local_names.contains(dst_vec) {
            return None;
        }
        let dst_u = usage.get(dst_vec)?;
        if dst_u.in_closure || dst_u.shadowed {
            return None;
        }
    }

    let mut dst_buf_aliases: HashSet<String> = HashSet::new();
    let mut local_src_bufs = buf_aliases.clone();
    let mut local_slots = slot_aliases.clone();
    let mut local_starts: HashMap<String, Expr> = HashMap::new();

    let (cap_expr, mut matched_copy): (Expr, Option<(String, Expr, Option<Expr>)>) =
        if let Some(cap) = match_ta_nv_with_cap(alloc_rhs) {
            (cap, None)
        } else if let Some((sb, h, n)) = match_nv_from_slice_call(alloc_rhs) {
            let src_vec = if let Some(v) = ident_member(&sb, "buf") {
                v.to_owned()
            } else if let Expr::Ident(id) = &sb {
                buf_aliases.get(id)?.clone()
            } else {
                return None;
            };
            (n, Some((src_vec, strip_zero_add(&h).clone(), None)))
        } else {
            return None;
        };

    // Scan forward in a bounded straight-line window for copy + `D.len = n` + writeback to `e`.
    let max_end = (alloc_idx + 12).min(block.len());
    let mut wrote_buf = false;
    let mut wrote_len = false;
    let mut writeback_end: Option<usize> = None;
    let mut rebind_whole_vec = false;

    let mut j = alloc_idx + 1;
    while j < max_end {
        let s = &block[j];
        // Once copy is matched, look for writeback `e.buf = D.buf; e.len = D.len` or `e = D;`.
        if let Some((ref src_vec, _, _)) = matched_copy {
            if let Stmt::ExprStmt(Expr::Assign(lhs, rhs)) = s {
                if !wrote_buf
                    && !wrote_len
                    && matches!(lhs.as_ref(), Expr::Ident(id) if id == src_vec)
                    && matches!(rhs.as_ref(), Expr::Ident(id) if id == dst_vec)
                {
                    rebind_whole_vec = true;
                    writeback_end = Some(j);
                    break;
                }
            }
            if let Some((wb, wl)) =
                match_writeback_assign(s, src_vec, dst_vec, &dst_buf_aliases, &cap_expr)
            {
                wrote_buf |= wb;
                wrote_len |= wl;
                if wrote_buf && wrote_len {
                    writeback_end = Some(j);
                    break;
                }
                j += 1;
                continue;
            }
        }
        if wrote_buf || wrote_len {
            return None;
        }
        // Optional `D.len = n` before writeback.
        if let Stmt::ExprStmt(Expr::Assign(lhs, rhs)) = s {
            if ident_member(lhs, "len") == Some(dst_vec) && rhs.as_ref() == &cap_expr {
                j += 1;
                continue;
            }
        }
        // Try matching the copy statement.
        if matched_copy.is_none() {
            if let Some(copy_hit) = match_vec_slice_copy_stmt(
                s,
                dst_vec,
                &dst_buf_aliases,
                &local_src_bufs,
                &local_slots,
                &local_starts,
                &cap_expr,
                len_aliases,
            ) {
                matched_copy = Some(copy_hit);
                j += 1;
                continue;
            }
            // Allow copy-setup alias assignments (`db = D.buf`, `sb = e.buf`, `S = { $b: e.buf, $o: h }`, `so = h`).
            if let Some((id, rhs)) = stmt_simple_binding(s) {
                if ident_member(rhs, "buf") == Some(dst_vec) {
                    dst_buf_aliases.insert(id.to_owned());
                    j += 1;
                    continue;
                }
                if let Some((sb, soff)) = match_slot_obj(rhs) {
                    let sv = ident_member(sb, "buf")
                        .map(str::to_owned)
                        .or_else(|| match sb {
                            Expr::Ident(bid) => local_src_bufs.get(bid).cloned(),
                            _ => None,
                        });
                    if let Some(sv) = sv {
                        local_slots.insert(id.to_owned(), (sv, strip_zero_add(soff).clone()));
                        j += 1;
                        continue;
                    }
                }
                if let Some(sv) = ident_member(rhs, "buf") {
                    local_src_bufs.insert(id.to_owned(), sv.to_owned());
                    j += 1;
                    continue;
                }
                if !expr_has_side_effect(rhs) {
                    local_starts.insert(id.to_owned(), strip_zero_add(rhs).clone());
                    j += 1;
                    continue;
                }
            }
        }
        return None;
    }

    let end_idx = writeback_end?;
    let (src_vec, start_expr, _opt_end) = matched_copy?;
    if src_vec == dst_vec || expr_has_side_effect(&start_expr) {
        return None;
    }
    // For `e = D;`, `e` must be an unaliased local (never copied or passed bare elsewhere).
    if rebind_whole_vec && (!local_names.contains(&src_vec) || bare_escaped.contains(&src_vec)) {
        return None;
    }

    // Verify `cap_expr` equals `(e.len - h) >>> 0` (inline or via a local defined in `sub_defs`).
    let matches_sub = match &cap_expr {
        Expr::Ident(cid) => sub_defs
            .get(cid)
            .is_some_and(|(v, h)| v == &src_vec && h == &start_expr),
        other => unwrap_u32_sub(other).is_some_and(|(l, r)| {
            expr_resolves_to_vec_prop(l, &src_vec, "len", len_aliases)
                && strip_zero_add(r) == &start_expr
        }),
    };
    if !matches_sub {
        return None;
    }

    // Verify `0 <= h <= e.len` is proven / guarded prior to `alloc_idx`.
    let start_nonneg = is_nonneg_int_expr_basic(&start_expr, nonneg);
    let start_le_len = is_zero_num(&start_expr)
        || guarded_le_len
            .iter()
            .any(|(v, e)| v == &src_vec && e == &start_expr);
    if !start_nonneg || !start_le_len {
        return None;
    }

    // Verify `D` and EVERY local written inside `block[alloc_idx..=end_idx]` (other than `src_vec`)
    // is completely dead outside `block[alloc_idx..=end_idx]`.
    let span = &block[alloc_idx..=end_idx];
    let tail = &block[end_idx + 1..];
    let mut inner_decls = HashSet::new();
    collect_inner_block_decls(span, false, &mut inner_decls);
    let mut top_span_decls = HashSet::new();
    for s in span {
        match s {
            Stmt::Const(n, _) | Stmt::Let(n, _) => {
                top_span_decls.insert(n.clone());
            }
            Stmt::Lets(decls) => {
                for (n, _) in decls {
                    top_span_decls.insert(n.clone());
                }
            }
            _ => {}
        }
    }
    let mut span_written = HashSet::new();
    collect_written_idents_stmts_with(span, &mut span_written, WriteScanMode::ALL);
    span_written.insert(dst_vec.to_owned());
    for w in &span_written {
        if w == &src_vec {
            continue;
        }
        if inner_decls.contains(w) && !local_names.contains(w) {
            continue;
        }
        if top_span_decls.contains(w) && !local_names.contains(w) {
            if stmts_read_ident(tail, w) {
                return None;
            }
            continue;
        }
        let u = usage.get(w)?;
        if u.in_closure || u.shadowed {
            return None;
        }
        if count_ident_reads_stmts(span, w) != u.reads {
            return None;
        }
    }

    // Verify no live alias of `src_vec.buf` can be read after `end_idx` before being overwritten.
    if let Some(aliases) = vec_buf_aliases_global.get(&src_vec) {
        for alias in aliases {
            if span_written.contains(alias) {
                continue;
            }
            match stmts_may_read_before_kill(tail, alias) {
                Some(true) => return None,
                Some(false) => {}
                None => {
                    if !is_top_level {
                        let dead_outside = usage.get(alias).is_some_and(|u| {
                            !u.in_closure
                                && !u.shadowed
                                && count_ident_reads_stmts(&block[..=end_idx], alias) == u.reads
                        });
                        if !dead_outside {
                            return None;
                        }
                    }
                }
            }
        }
    }

    let copy_stmt = Stmt::ExprStmt(jsast::method_call(
        jsast::member(jsast::id(&src_vec), "buf"),
        "copyWithin",
        vec![
            Expr::Num(0.0),
            start_expr.clone(),
            jsast::member(jsast::id(&src_vec), "len"),
        ],
    ));
    let new_len_expr = if matches!(&cap_expr, Expr::Ident(_)) {
        cap_expr
    } else {
        Expr::Binary(
            BinOp::UShr,
            Box::new(Expr::Binary(
                BinOp::Sub,
                Box::new(jsast::member(jsast::id(&src_vec), "len")),
                Box::new(start_expr),
            )),
            Box::new(Expr::Num(0.0)),
        )
    };
    let len_stmt = jsast::assign_stmt(jsast::member(jsast::id(&src_vec), "len"), new_len_expr);
    Some((end_idx, vec![copy_stmt, len_stmt]))
}

// =================================================================================================
// 3. Small Constant-Trip Loop Unrolling (`2..=10` iters, bottom-up)
// =================================================================================================

pub(in super::super) fn unroll_small_const_loops(stmts: &mut Vec<Stmt>) -> bool {
    let mut changed = false;
    // Bottom-up: unroll inner loops first so outer small loops (like `sha3::permute` `m=0..5`
    // containing `n=0..5`) can also unroll cleanly.
    visit_local_blocks_mut(stmts, false, |block| {
        let mut i = 0;
        while i < block.len() {
            let Some(unrolled) = try_unroll_loop_at(block, i) else {
                i += 1;
                continue;
            };
            let new_len = unrolled.len();
            block.splice(i..=i, unrolled);
            i += new_len;
            changed = true;
        }
    });
    changed
}

struct ParsedConstLoop {
    iv: String,
    flag: Option<String>,
    c_start: u32,
    c_end: u32,
    /// Statements inside the loop body (with the final `iv = next` and optional `next = iv + 1`
    /// already stripped).
    iter_body: Vec<Stmt>,
    /// Exit statements from the `else { ...; break; }` branch.
    exit_stmts: Vec<Stmt>,
}

fn is_const_table_expr(expr: &Expr) -> bool {
    match expr {
        Expr::Array(elems) => {
            elems.len() >= 2
                && elems
                    .iter()
                    .all(|e| exact_i32(e).is_some() || exact_u32(e).is_some())
        }
        Expr::New(callee, args) if args.len() == 1 => {
            matches!(
                callee.as_ref(),
                Expr::Ident(ctor) if TA_CTORS.contains(&ctor.as_str())
            ) && is_const_table_expr(&args[0])
        }
        _ => false,
    }
}

fn collect_prior_const_tables(
    stmts: &[Stmt],
    loop_idx: usize,
    written_in_loop: &HashSet<String>,
) -> HashSet<String> {
    let mut tables = HashSet::new();
    for s in &stmts[..loop_idx] {
        match s {
            Stmt::ExprStmt(Expr::Assign(lhs, rhs)) => {
                if let Expr::Ident(id) = lhs.as_ref() {
                    if is_const_table_expr(rhs) && !written_in_loop.contains(id) {
                        tables.insert(id.clone());
                    } else {
                        tables.remove(id);
                    }
                }
            }
            Stmt::Let(id, Some(rhs)) | Stmt::Const(id, rhs) => {
                if is_const_table_expr(rhs) && !written_in_loop.contains(id) {
                    tables.insert(id.clone());
                } else {
                    tables.remove(id);
                }
            }
            Stmt::Lets(decls) => {
                for (id, init) in decls {
                    if init.as_ref().is_some_and(is_const_table_expr)
                        && !written_in_loop.contains(id)
                    {
                        tables.insert(id.clone());
                    } else {
                        tables.remove(id);
                    }
                }
            }
            _ => {}
        }
    }
    tables
}

fn count_non_guard_stmts(stmts: &[Stmt]) -> usize {
    struct Counter(usize);
    impl Visit for Counter {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            if matches!(stmt, Stmt::If(_, then_b, None) if stmts_definitely_diverge(then_b)) {
                return;
            }
            self.0 += 1;
            if !matches!(stmt, Stmt::FunctionDecl { .. }) {
                jsast::walk_stmt(self, stmt);
            }
        }
        fn visit_expr(&mut self, _: &Expr) {}
    }
    let mut c = Counter(0);
    c.visit_stmts(stmts);
    c.0
}

fn stmts_index_const_table_by_iv(stmts: &[Stmt], iv: &str, prior_tables: &HashSet<String>) -> bool {
    struct Finder<'a> {
        iv: &'a str,
        prior_tables: &'a HashSet<String>,
        found: bool,
    }
    impl Visit for Finder<'_> {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            if !self.found && !matches!(stmt, Stmt::FunctionDecl { .. }) {
                jsast::walk_stmt(self, stmt);
            }
        }
        fn visit_expr(&mut self, expr: &Expr) {
            if self.found || matches!(expr, Expr::Arrow(..)) {
                return;
            }
            if let Expr::Index(base, idx) = expr {
                if expr_reads_ident(idx, self.iv) {
                    let base_is_const_tbl = is_const_table_expr(base)
                        || matches!(base.as_ref(), Expr::Ident(id) if self.prior_tables.contains(id));
                    if base_is_const_tbl {
                        self.found = true;
                        return;
                    }
                }
            }
            jsast::walk_expr(self, expr);
        }
    }
    let mut f = Finder {
        iv,
        prior_tables,
        found: false,
    };
    f.visit_stmts(stmts);
    f.found
}

fn try_unroll_loop_at(stmts: &[Stmt], loop_idx: usize) -> Option<Vec<Stmt>> {
    let parsed = parse_small_const_loop(stmts, loop_idx)?;
    let trip = parsed.c_end - parsed.c_start;
    if !(2..=24).contains(&trip) {
        return None;
    }
    let body_cost = count_stmts(&parsed.iter_body);
    if body_cost == 0 {
        return None;
    }
    if trip <= 10 {
        if (trip as usize) * body_cost > 160 {
            return None;
        }
    } else {
        // Constant-table loops up to trip 24 (e.g. `sha3_256` 24-iter rho/pi loop): require a
        // tiny body (`<= 6` non-guard statements) that indexes a constant table by `iv`.
        let non_guard = count_non_guard_stmts(&parsed.iter_body);
        if non_guard == 0 || non_guard > 6 || body_cost > 14 {
            return None;
        }
        let mut written_in_loop = HashSet::new();
        collect_written_idents_stmts_with(
            &parsed.iter_body,
            &mut written_in_loop,
            WriteScanMode::ALL,
        );
        let prior_tables = collect_prior_const_tables(stmts, loop_idx, &written_in_loop);
        if !stmts_index_const_table_by_iv(&parsed.iter_body, &parsed.iv, &prior_tables) {
            return None;
        }
    }

    let mut out = Vec::with_capacity((trip as usize) * parsed.iter_body.len() + 3);
    for k in parsed.c_start..parsed.c_end {
        for s in &parsed.iter_body {
            let mut cloned = s.clone();
            subst_ident_stmt(&mut cloned, &parsed.iv, &Expr::Num(f64::from(k)));
            out.push(cloned);
        }
    }
    out.push(jsast::assign_stmt(
        jsast::id(&parsed.iv),
        Expr::Num(f64::from(parsed.c_end)),
    ));
    if let Some(flag) = parsed.flag {
        out.push(jsast::assign_stmt(jsast::id(flag), Expr::Bool(false)));
    }
    out.extend(parsed.exit_stmts);
    Some(out)
}

fn parse_small_const_loop(stmts: &[Stmt], loop_idx: usize) -> Option<ParsedConstLoop> {
    let (iv, flag, c_end, then_body, exit_stmts) = match &stmts[loop_idx] {
        Stmt::While(Expr::Binary(BinOp::Lt, l, r), body) => {
            let Expr::Ident(iv) = l.as_ref() else {
                return None;
            };
            let c_end = exact_u32(r)?;
            (iv.clone(), None, c_end, body.clone(), Vec::new())
        }
        Stmt::LoopForever(None, loop_body) => {
            // Form A: `[if (iv < C_end) { ... } else { exit...; break; }]`
            // Form B: `[flag = iv < C_end; if (flag) { ... } else { exit...; break; }]`
            // Form C: `[if (!(iv < C_end) | iv >= C_end) { exit...; break; }, body...]`
            let (iv, flag, c_end, then_b, else_b): (String, Option<String>, u32, &[Stmt], &[Stmt]) =
                match loop_body.as_slice() {
                    [Stmt::If(Expr::Binary(BinOp::Lt, l, r), then_b, Some(else_b))] => {
                        let Expr::Ident(iv) = l.as_ref() else {
                            return None;
                        };
                        (
                            iv.clone(),
                            None,
                            exact_u32(r)?,
                            then_b.as_slice(),
                            else_b.as_slice(),
                        )
                    }
                    [Stmt::ExprStmt(Expr::Assign(flag_lhs, flag_rhs)), Stmt::If(Expr::Ident(flag_use), then_b, Some(else_b))] =>
                    {
                        let Expr::Ident(flag_name) = flag_lhs.as_ref() else {
                            return None;
                        };
                        if flag_name != flag_use {
                            return None;
                        }
                        let Expr::Binary(BinOp::Lt, l, r) = flag_rhs.as_ref() else {
                            return None;
                        };
                        let Expr::Ident(iv) = l.as_ref() else {
                            return None;
                        };
                        (
                            iv.clone(),
                            Some(flag_name.clone()),
                            exact_u32(r)?,
                            then_b.as_slice(),
                            else_b.as_slice(),
                        )
                    }
                    [Stmt::If(exit_cond, exit_b, None), rest @ ..] if !rest.is_empty() => {
                        let cont = invert_comparison_for_exit(exit_cond)?;
                        let Expr::Binary(BinOp::Lt, l, r) = cont else {
                            return None;
                        };
                        let Expr::Ident(iv) = l.as_ref() else {
                            return None;
                        };
                        (iv.clone(), None, exact_u32(&r)?, rest, exit_b.as_slice())
                    }
                    _ => return None,
                };
            if !matches!(else_b.last(), Some(Stmt::Break(None))) {
                return None;
            }
            let exit = else_b[..else_b.len() - 1].to_vec();
            if stmts_have_control_flow(&exit) || stmts_have_non_panic_call(&exit) {
                return None;
            }
            (iv, flag, c_end, then_b.to_vec(), exit)
        }
        _ => return None,
    };

    let c_start = find_prior_const_init(stmts, loop_idx, &iv)?;
    if c_start >= c_end {
        return None;
    }
    if stmts_have_control_flow(&then_body) || stmts_have_non_panic_call(&then_body) {
        return None;
    }

    // Verify the final statement increments `iv` by 1 and `iv` is not written anywhere else.
    let mut iter_body = then_body;
    let last = iter_body.pop()?;
    let Stmt::ExprStmt(Expr::Assign(last_lhs, last_rhs)) = last else {
        return None;
    };
    if !matches!(last_lhs.as_ref(), Expr::Ident(id) if id == &iv) {
        return None;
    }
    if is_iv_plus_one(&last_rhs, &iv) {
        // Direct `iv = iv + 1 >>> 0;`
    } else if let Expr::Ident(next_var) = last_rhs.as_ref() {
        // `next = iv + 1 >>> 0;` as first statement of `iter_body`, never modified in `iter_body`.
        let first_matches = matches!(
            iter_body.first(),
            Some(Stmt::ExprStmt(Expr::Assign(fl, fr)))
                if matches!(fl.as_ref(), Expr::Ident(id) if id == next_var)
                    && is_iv_plus_one(fr, &iv)
        );
        if !first_matches {
            return None;
        }
        let mut rest_written = HashSet::new();
        collect_written_idents_stmts_with(&iter_body[1..], &mut rest_written, WriteScanMode::ALL);
        if rest_written.contains(next_var) {
            return None;
        }
        // Only remove `next = iv + 1` if `next` is not read anywhere else in `iter_body[1..]` or
        // `exit_stmts` (if it is read, keep it so `next` gets substituted with `k + 1`!).
        let next_read_in_body = stmts_read_ident(&iter_body[1..], next_var);
        let next_read_after = stmts_read_ident(&exit_stmts, next_var)
            || stmts_read_ident(&stmts[loop_idx + 1..], next_var);
        if !next_read_in_body && !next_read_after {
            iter_body.remove(0);
        }
    } else {
        return None;
    }

    // Ensure `iv` is never modified inside `iter_body`, and no `let`/`const` declarations exist
    // inside `iter_body` that would collide across unrolled copies.
    let mut body_written = HashSet::new();
    collect_written_idents_stmts_with(&iter_body, &mut body_written, WriteScanMode::ALL);
    if body_written.contains(&iv) || stmts_have_var_decl(&iter_body) {
        return None;
    }

    Some(ParsedConstLoop {
        iv,
        flag,
        c_start,
        c_end,
        iter_body,
        exit_stmts,
    })
}

// =================================================================================================
// 7. Counted Loop Step Smi-ization (`i = i + 1 >>> 0` -> `i = i + 1 | 0`)
// =================================================================================================

#[derive(Clone, Default)]
struct SmiEnv {
    /// Locals whose value is mathematically guaranteed to be in `[0, 0x7fff_ffff]`.
    proven_smi_bounds: HashSet<String>,
    /// Locals derived from `.length` / `.len` / `.$l`, which are only bounded by `0x7fff_ffff`
    /// when the loop unconditionally indexes a materialized buffer/string by `iv` (ruling out
    /// ZST slices like `&[(); usize::MAX]` and arbitrary user struct `.len: u32` fields).
    member_len_bounds: HashSet<String>,
    nonneg_i31: HashSet<String>,
}

impl SmiEnv {
    fn invalidate(&mut self, ident: &str) {
        self.proven_smi_bounds.remove(ident);
        self.member_len_bounds.remove(ident);
        self.nonneg_i31.remove(ident);
    }

    fn invalidate_all(&mut self, idents: &HashSet<String>) {
        for ident in idents {
            self.invalidate(ident);
        }
    }

    fn record_binding(&mut self, name: &str, init: Option<&Expr>) {
        let bound_kind = init.and_then(|e| classify_smi_bound_expr(e, self));
        let is_nn = init.is_some_and(|e| is_known_nonneg_i31_expr(e, &self.nonneg_i31));
        self.invalidate(name);
        match bound_kind {
            Some(SmiBoundKind::Proven) => {
                self.proven_smi_bounds.insert(name.to_owned());
            }
            Some(SmiBoundKind::MemberLen) => {
                self.member_len_bounds.insert(name.to_owned());
            }
            None => {}
        }
        if is_nn {
            self.nonneg_i31.insert(name.to_owned());
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum SmiBoundKind {
    Proven,
    MemberLen,
}

pub(in super::super) fn smi_ize_counted_loop_steps(stmts: &mut [Stmt]) {
    if !stmts_have_loop(stmts) || stmts_have_mutating_nested_fn(stmts) {
        return;
    }
    rewrite_memchr_loops(stmts);
    if !stmts_have_loop(stmts) {
        return;
    }
    let mut env = SmiEnv::default();
    smi_ize_in_block(stmts, &mut env);
}

fn classify_smi_bound_expr(expr: &Expr, env: &SmiEnv) -> Option<SmiBoundKind> {
    if exact_u32(expr).is_some_and(|c| c <= 0x7fff_ffff)
        || super::super::post_opt::is_proven_nonneg_i31(expr)
    {
        return Some(SmiBoundKind::Proven);
    }
    match expr {
        Expr::Ident(id) => {
            if env.proven_smi_bounds.contains(id) {
                Some(SmiBoundKind::Proven)
            } else if env.member_len_bounds.contains(id) {
                Some(SmiBoundKind::MemberLen)
            } else {
                None
            }
        }
        Expr::Member(_, prop)
            if prop == "length" || prop == "len" || prop == rcgjs_object::ptr::LEN =>
        {
            Some(SmiBoundKind::MemberLen)
        }
        Expr::Binary(BinOp::Sub, l, r) if exact_u32(r).is_some() => classify_smi_bound_expr(l, env),
        Expr::Call(callee, args) if args.len() == 2 => {
            if math_member(callee) != Some("min") {
                return None;
            }
            match (
                classify_smi_bound_expr(&args[0], env),
                classify_smi_bound_expr(&args[1], env),
            ) {
                (Some(SmiBoundKind::Proven), _) | (_, Some(SmiBoundKind::Proven)) => {
                    Some(SmiBoundKind::Proven)
                }
                (Some(SmiBoundKind::MemberLen), _) | (_, Some(SmiBoundKind::MemberLen)) => {
                    Some(SmiBoundKind::MemberLen)
                }
                (None, None) => None,
            }
        }
        _ => None,
    }
}

fn is_known_nonneg_i31_expr(expr: &Expr, nonneg_i31: &HashSet<String>) -> bool {
    if super::super::post_opt::is_proven_nonneg_i31(expr) {
        return true;
    }
    matches!(expr, Expr::Ident(id) if nonneg_i31.contains(id))
}

fn is_direct_iv_index(expr: &Expr, iv: &str) -> bool {
    match expr {
        Expr::Ident(id) => id == iv,
        Expr::Binary(BinOp::Add, l, r) => {
            matches!(l.as_ref(), Expr::Ident(id) if id == iv)
                || matches!(r.as_ref(), Expr::Ident(id) if id == iv)
        }
        _ => false,
    }
}

fn expr_unconditionally_indexes_iv(expr: &Expr, iv: &str) -> bool {
    match expr {
        Expr::Index(base, idx) => {
            is_direct_iv_index(idx, iv)
                || expr_unconditionally_indexes_iv(base, iv)
                || expr_unconditionally_indexes_iv(idx, iv)
        }
        Expr::Call(callee, args) => {
            if let Expr::Member(_, prop) = callee.as_ref() {
                if matches!(prop.as_str(), "charCodeAt" | "codePointAt")
                    && args.len() == 1
                    && is_direct_iv_index(&args[0], iv)
                {
                    return true;
                }
            }
            expr_unconditionally_indexes_iv(callee, iv)
                || args.iter().any(|a| expr_unconditionally_indexes_iv(a, iv))
        }
        Expr::Unary(_, inner) => expr_unconditionally_indexes_iv(inner, iv),
        Expr::Binary(op, l, r) => {
            if expr_unconditionally_indexes_iv(l, iv) {
                return true;
            }
            !matches!(op, BinOp::And | BinOp::Or) && expr_unconditionally_indexes_iv(r, iv)
        }
        Expr::Assign(l, r) | Expr::CompoundAssign(_, l, r) => {
            expr_unconditionally_indexes_iv(l, iv) || expr_unconditionally_indexes_iv(r, iv)
        }
        Expr::Member(obj, _) => expr_unconditionally_indexes_iv(obj, iv),
        Expr::Cond(c, _, _) => expr_unconditionally_indexes_iv(c, iv),
        Expr::Seq(items) | Expr::Array(items) => {
            items.iter().any(|e| expr_unconditionally_indexes_iv(e, iv))
        }
        Expr::Object(entries) => entries
            .iter()
            .any(|(_, v)| expr_unconditionally_indexes_iv(v, iv)),
        Expr::New(callee, args) => {
            expr_unconditionally_indexes_iv(callee, iv)
                || args.iter().any(|a| expr_unconditionally_indexes_iv(a, iv))
        }
        _ => false,
    }
}

fn stmts_definitely_throw_or_return(stmts: &[Stmt]) -> bool {
    matches!(
        stmts.last(),
        Some(Stmt::Throw(_) | Stmt::Return(_) | Stmt::Break(_) | Stmt::Continue(_))
    )
}

fn stmts_unconditionally_index_iv(stmts: &[Stmt], iv: &str) -> bool {
    for s in stmts {
        match s {
            Stmt::ExprStmt(e) | Stmt::Return(Some(e)) | Stmt::Throw(e) | Stmt::Const(_, e) => {
                if expr_unconditionally_indexes_iv(e, iv) {
                    return true;
                }
            }
            Stmt::Let(_, Some(e)) => {
                if expr_unconditionally_indexes_iv(e, iv) {
                    return true;
                }
            }
            Stmt::Lets(decls) => {
                if decls.iter().any(|(_, init)| {
                    init.as_ref()
                        .is_some_and(|e| expr_unconditionally_indexes_iv(e, iv))
                }) {
                    return true;
                }
            }
            Stmt::If(c, then_b, else_b) => {
                if expr_unconditionally_indexes_iv(c, iv) {
                    return true;
                }
                if let Some(else_b) = else_b {
                    if stmts_definitely_throw_or_return(then_b)
                        && stmts_unconditionally_index_iv(else_b, iv)
                    {
                        return true;
                    }
                    if stmts_definitely_throw_or_return(else_b)
                        && stmts_unconditionally_index_iv(then_b, iv)
                    {
                        return true;
                    }
                }
            }
            Stmt::Block(b) => {
                if stmts_unconditionally_index_iv(b, iv) {
                    return true;
                }
            }
            Stmt::Labeled(_, inner) => {
                if let Stmt::Block(b) = inner.as_ref() {
                    if stmts_unconditionally_index_iv(b, iv) {
                        return true;
                    }
                }
            }
            _ => {}
        }
    }
    false
}

/// Extracts `(iv, max_step, bound_kind)` from a loop continuation condition proving
/// `iv + max_step <= 0x7fff_ffff` (either unconditionally for `Proven`, or when the loop body
/// unconditionally indexes a materialized array/string by `iv` for `MemberLen`).
fn extract_smi_loop_guard(
    cond: &Expr,
    assigned_in_loop: &HashSet<String>,
    env: &SmiEnv,
) -> Option<(String, u32, SmiBoundKind)> {
    // Normalize `bound > lhs` / `bound >= lhs` into `lhs < bound` / `lhs <= bound`.
    let (lhs, rhs, strict) = match cond {
        Expr::Binary(BinOp::Lt, l, r) => (l.as_ref(), r.as_ref(), true),
        Expr::Binary(BinOp::Le, l, r) => (l.as_ref(), r.as_ref(), false),
        Expr::Binary(BinOp::Gt, l, r) => (r.as_ref(), l.as_ref(), true),
        Expr::Binary(BinOp::Ge, l, r) => (r.as_ref(), l.as_ref(), false),
        _ => return None,
    };
    if expr_mentions_any_local_ident(rhs, assigned_in_loop) {
        return None;
    }
    match lhs {
        Expr::Ident(iv) => {
            if expr_reads_ident(rhs, iv) {
                return None;
            }
            if strict {
                classify_smi_bound_expr(rhs, env).map(|kind| (iv.clone(), 1, kind))
            } else if exact_u32(rhs).is_some_and(|c| c <= 0x7fff_fffe) {
                Some((iv.clone(), 1, SmiBoundKind::Proven))
            } else {
                None
            }
        }
        Expr::Binary(BinOp::Add, a, b) => {
            let (iv, k) = match (a.as_ref(), b.as_ref()) {
                (Expr::Ident(iv), other) => (iv, exact_u32(other)?),
                (other, Expr::Ident(iv)) => (iv, exact_u32(other)?),
                _ => return None,
            };
            if k == 0 || k > 0x7fff_ffff || expr_reads_ident(rhs, iv) {
                return None;
            }
            classify_smi_bound_expr(rhs, env).map(|kind| (iv.clone(), k, kind))
        }
        _ => None,
    }
}

fn invert_comparison_for_exit(cond: &Expr) -> Option<Expr> {
    match cond {
        Expr::Unary(UnOp::Not, inner) => Some((**inner).clone()),
        Expr::Binary(op, l, r) => {
            let inv = match op {
                BinOp::Ge => BinOp::Lt,
                BinOp::Gt => BinOp::Le,
                BinOp::Le => BinOp::Gt,
                BinOp::Lt => BinOp::Ge,
                _ => return None,
            };
            Some(Expr::Binary(inv, l.clone(), r.clone()))
        }
        _ => None,
    }
}

/// Returns `Some((step, is_ushr_zero))` if `expr` is `(iv + step) >>> 0`, `(iv + step) | 0`, or
/// `iv + step` with `1 <= step <= max_step`.
fn match_iv_add_step(expr: &Expr, iv: &str, max_step: u32) -> Option<(u32, bool)> {
    let (inner, is_ushr_zero) = match expr {
        Expr::Binary(BinOp::UShr, l, r) if exact_u32(r) == Some(0) => (l.as_ref(), true),
        Expr::Binary(BinOp::BitOr, l, r) if exact_i32(r) == Some(0) => (l.as_ref(), false),
        other => (other, false),
    };
    let Expr::Binary(BinOp::Add, l, r) = inner else {
        return None;
    };
    let step = match (l.as_ref(), r.as_ref()) {
        (Expr::Ident(id), other) if id == iv => exact_u32(other)?,
        (other, Expr::Ident(id)) if id == iv => exact_u32(other)?,
        _ => return None,
    };
    (step >= 1 && step <= max_step).then_some((step, is_ushr_zero))
}

/// Checks that every write to `iv` in `stmts` is a monotonic `+ step` (`1 <= step <= max_step`)
/// and returns the maximum number of writes to `iv` along any single path through `stmts`.
/// Returns `None` if any non-step write to `iv` exists or if `iv` is written inside an inner loop.
fn max_step_writes_per_iter(stmts: &[Stmt], iv: &str, max_step: u32) -> Option<usize> {
    fn check(
        stmts: &[Stmt],
        iv: &str,
        max_step: u32,
        local_steps: &mut HashSet<String>,
    ) -> Option<usize> {
        let mut total = 0usize;
        for s in stmts {
            match s {
                Stmt::ExprStmt(Expr::Assign(lhs, rhs)) => {
                    if expr_writes_ident(rhs, iv) {
                        return None;
                    }
                    if let Expr::Ident(id) = lhs.as_ref() {
                        if id == iv {
                            let ok = match_iv_add_step(rhs, iv, max_step).is_some()
                                || matches!(rhs.as_ref(), Expr::Ident(n) if local_steps.contains(n));
                            if !ok {
                                return None;
                            }
                            total += 1;
                            local_steps.clear();
                        } else if match_iv_add_step(rhs, iv, max_step).is_some() {
                            local_steps.insert(id.clone());
                        } else {
                            local_steps.remove(id);
                        }
                    } else if expr_writes_ident(lhs, iv) {
                        return None;
                    }
                }
                Stmt::ExprStmt(e) | Stmt::Throw(e) | Stmt::Return(Some(e)) => {
                    if expr_writes_ident(e, iv) {
                        return None;
                    }
                    let mut w = HashSet::new();
                    collect_written_idents_expr(e, &mut w);
                    for k in w {
                        local_steps.remove(&k);
                    }
                }
                Stmt::If(c, a, b) => {
                    if expr_writes_ident(c, iv) {
                        return None;
                    }
                    let mut a_ls = local_steps.clone();
                    let a_n = check(a, iv, max_step, &mut a_ls)?;
                    let b_n = if let Some(b) = b {
                        let mut b_ls = local_steps.clone();
                        check(b, iv, max_step, &mut b_ls)?
                    } else {
                        0
                    };
                    total += a_n.max(b_n);
                    let mut w = HashSet::new();
                    collect_written_idents_stmts_with(a, &mut w, WriteScanMode::NON_DIVERGING);
                    if let Some(b) = b {
                        collect_written_idents_stmts_with(b, &mut w, WriteScanMode::NON_DIVERGING);
                    }
                    if w.contains(iv) {
                        local_steps.clear();
                    } else {
                        for k in w {
                            local_steps.remove(&k);
                        }
                    }
                }
                Stmt::Block(b) => total += check(b, iv, max_step, local_steps)?,
                Stmt::Labeled(_, inner) => {
                    total += check(
                        std::slice::from_ref(inner.as_ref()),
                        iv,
                        max_step,
                        local_steps,
                    )?;
                }
                Stmt::LoopForever(_, b) | Stmt::While(_, b) => {
                    let mut w = HashSet::new();
                    collect_written_idents_stmts_with(b, &mut w, WriteScanMode::NON_DIVERGING);
                    if w.contains(iv) {
                        return None;
                    }
                    for k in w {
                        local_steps.remove(&k);
                    }
                }
                Stmt::Switch(d, cases) => {
                    if expr_writes_ident(d, iv) {
                        return None;
                    }
                    for c in cases {
                        let mut w = HashSet::new();
                        collect_written_idents_stmts_with(
                            &c.body,
                            &mut w,
                            WriteScanMode::NON_DIVERGING,
                        );
                        if w.contains(iv) {
                            return None;
                        }
                    }
                    local_steps.clear();
                }
                Stmt::TryCatch { body, handler, .. } => {
                    let mut w = HashSet::new();
                    collect_written_idents_stmts_with(body, &mut w, WriteScanMode::ALL);
                    collect_written_idents_stmts_with(handler, &mut w, WriteScanMode::ALL);
                    if w.contains(iv) {
                        return None;
                    }
                    local_steps.clear();
                }
                _ => {}
            }
        }
        Some(total)
    }
    let mut local_steps = HashSet::new();
    check(stmts, iv, max_step, &mut local_steps)
}

/// Rewrites `(iv + step) >>> 0` to `(iv + step) | 0` on paths prior to the single update of `iv`.
fn rewrite_iv_steps_in_body(stmts: &mut [Stmt], iv: &str, max_step: u32, iv_updated: &mut bool) {
    for stmt in stmts.iter_mut() {
        if *iv_updated {
            return;
        }
        match stmt {
            Stmt::ExprStmt(Expr::Assign(lhs, rhs)) => {
                if let Some((_, true)) = match_iv_add_step(rhs, iv, max_step) {
                    if let Expr::Binary(op, _, _) = rhs.as_mut() {
                        *op = BinOp::BitOr;
                    }
                }
                if matches!(lhs.as_ref(), Expr::Ident(id) if id == iv) {
                    *iv_updated = true;
                }
            }
            Stmt::If(_, a, b) => {
                let mut a_upd = *iv_updated;
                rewrite_iv_steps_in_body(a, iv, max_step, &mut a_upd);
                let mut b_upd = *iv_updated;
                if let Some(b) = b {
                    rewrite_iv_steps_in_body(b, iv, max_step, &mut b_upd);
                }
                if a_upd || b_upd {
                    *iv_updated = true;
                }
            }
            Stmt::Block(b) => rewrite_iv_steps_in_body(b, iv, max_step, iv_updated),
            Stmt::Labeled(_, inner) => {
                rewrite_iv_steps_in_body(
                    std::slice::from_mut(inner.as_mut()),
                    iv,
                    max_step,
                    iv_updated,
                );
            }
            _ => {}
        }
    }
}

fn try_smi_ize_loop(stmts: &mut [Stmt], idx: usize, env: &SmiEnv) {
    let Some(lp) = stmts[idx].as_loop() else {
        return;
    };
    let mut assigned_in_loop = HashSet::new();
    if let Some(c) = lp.cond {
        collect_written_idents_expr(c, &mut assigned_in_loop);
    }
    collect_written_idents_stmts_with(lp.body, &mut assigned_in_loop, WriteScanMode::NON_DIVERGING);
    let guard_expr: Option<Expr> = if let Some(c) = lp.cond {
        Some(c.clone())
    } else {
        match lp.body {
            [Stmt::If(c, _, Some(else_b))] if stmts_definitely_exit_loop(else_b, lp.label) => {
                Some(c.clone())
            }
            [Stmt::ExprStmt(Expr::Assign(fl, fr)), Stmt::If(Expr::Ident(fu), _, Some(else_b))]
                if matches!(fl.as_ref(), Expr::Ident(fn_) if fn_ == fu)
                    && stmts_definitely_exit_loop(else_b, lp.label) =>
            {
                Some(fr.as_ref().clone())
            }
            [Stmt::If(c, exit_b, None), rest @ ..]
                if !rest.is_empty() && stmts_definitely_exit_loop(exit_b, lp.label) =>
            {
                invert_comparison_for_exit(c)
            }
            _ => None,
        }
    };
    let Some(cond) = guard_expr else { return };
    let Some((iv, max_step, bound_kind)) = extract_smi_loop_guard(&cond, &assigned_in_loop, env)
    else {
        return;
    };
    let iv_starts_nonneg = env.nonneg_i31.contains(&iv)
        || find_prior_const_init(stmts, idx, &iv).is_some_and(|c| c <= 0x7fff_ffff);
    if !iv_starts_nonneg {
        return;
    }
    let Some(body_mut) = extract_iter0_then_body_mut(&mut stmts[idx]) else {
        return;
    };
    if bound_kind == SmiBoundKind::MemberLen && !stmts_unconditionally_index_iv(body_mut, &iv) {
        return;
    }
    if max_step_writes_per_iter(body_mut, &iv, max_step) != Some(1) {
        return;
    }
    let mut updated = false;
    rewrite_iv_steps_in_body(body_mut, &iv, max_step, &mut updated);
}

fn smi_ize_in_block(stmts: &mut [Stmt], env: &mut SmiEnv) {
    let Some(last_loop) = stmts
        .iter()
        .rposition(|s| stmts_have_loop(std::slice::from_ref(s)))
    else {
        return;
    };
    for i in 0..=last_loop {
        if stmts[i].as_loop().is_some() {
            let pre_env = env.clone();
            if let Some(lp) = stmts[i].as_loop_mut() {
                let mut w = HashSet::new();
                if let Some(c) = lp.cond.as_deref() {
                    collect_written_idents_expr(c, &mut w);
                }
                collect_written_idents_stmts_with(lp.body, &mut w, WriteScanMode::NON_DIVERGING);
                env.invalidate_all(&w);
                if stmts_have_loop(lp.body) {
                    let mut inner_env = env.clone();
                    smi_ize_in_block(lp.body, &mut inner_env);
                }
            }
            try_smi_ize_loop(stmts, i, &pre_env);
            continue;
        }
        match &mut stmts[i] {
            Stmt::ExprStmt(Expr::Assign(lhs, rhs)) => {
                let mut rhs_w = HashSet::new();
                collect_written_idents_expr(rhs, &mut rhs_w);
                env.invalidate_all(&rhs_w);
                if let Expr::Ident(id) = lhs.as_ref() {
                    let id = id.clone();
                    env.record_binding(&id, Some(rhs));
                } else {
                    let mut lhs_w = HashSet::new();
                    collect_written_idents_expr(lhs, &mut lhs_w);
                    env.invalidate_all(&lhs_w);
                }
            }
            Stmt::Let(n, init) => {
                let n = n.clone();
                env.record_binding(&n, init.as_ref());
            }
            Stmt::Const(n, e) => {
                let n = n.clone();
                env.record_binding(&n, Some(e));
            }
            Stmt::Lets(decls) => {
                for (n, init) in decls {
                    env.record_binding(n, init.as_ref());
                }
            }
            Stmt::If(c, a, b) => {
                let mut w = HashSet::new();
                collect_written_idents_expr(c, &mut w);
                env.invalidate_all(&w);
                if stmts_have_loop(a) {
                    let mut a_env = env.clone();
                    smi_ize_in_block(a, &mut a_env);
                }
                collect_written_idents_stmts_with(a, &mut w, WriteScanMode::NON_DIVERGING);
                if let Some(b) = b {
                    if stmts_have_loop(b) {
                        let mut b_env = env.clone();
                        smi_ize_in_block(b, &mut b_env);
                    }
                    collect_written_idents_stmts_with(b, &mut w, WriteScanMode::NON_DIVERGING);
                }
                env.invalidate_all(&w);
            }
            Stmt::Switch(d, cases) => {
                let mut w = HashSet::new();
                collect_written_idents_expr(d, &mut w);
                env.invalidate_all(&w);
                for c in cases {
                    if stmts_have_loop(&c.body) {
                        let mut c_env = env.clone();
                        smi_ize_in_block(&mut c.body, &mut c_env);
                    }
                    collect_written_idents_stmts_with(
                        &c.body,
                        &mut w,
                        WriteScanMode::NON_DIVERGING,
                    );
                }
                env.invalidate_all(&w);
            }
            Stmt::Block(b) => smi_ize_in_block(b, env),
            Stmt::Labeled(_, inner) => match inner.as_mut() {
                Stmt::Block(b) => {
                    let mut w = HashSet::new();
                    collect_written_idents_stmts_with(b, &mut w, WriteScanMode::ALL);
                    if stmts_have_loop(b) {
                        let mut b_env = env.clone();
                        smi_ize_in_block(b, &mut b_env);
                    }
                    env.invalidate_all(&w);
                }
                other => {
                    if stmts_have_loop(std::slice::from_ref(other)) {
                        let mut inner_env = env.clone();
                        smi_ize_in_block(std::slice::from_mut(other), &mut inner_env);
                    }
                    let mut w = HashSet::new();
                    collect_written_idents_stmts_with(
                        std::slice::from_ref(other),
                        &mut w,
                        WriteScanMode::NON_DIVERGING,
                    );
                    env.invalidate_all(&w);
                }
            },
            Stmt::TryCatch { body, handler, .. } => {
                if stmts_have_loop(body) {
                    let mut b_env = env.clone();
                    smi_ize_in_block(body, &mut b_env);
                }
                let mut w = HashSet::new();
                collect_written_idents_stmts_with(body, &mut w, WriteScanMode::ALL);
                env.invalidate_all(&w);
                if stmts_have_loop(handler) {
                    let mut h_env = env.clone();
                    smi_ize_in_block(handler, &mut h_env);
                }
                collect_written_idents_stmts_with(handler, &mut w, WriteScanMode::ALL);
                env.invalidate_all(&w);
            }
            other => {
                let mut w = HashSet::new();
                collect_written_idents_stmts_with(
                    std::slice::from_ref(other),
                    &mut w,
                    WriteScanMode::NON_DIVERGING,
                );
                env.invalidate_all(&w);
            }
        }
    }
}

// =================================================================================================
// 7b. `memchr` (`indexOf`) Single-Byte Scan Loop Idiom Recognition (`diff/bench-lines`, `bench-patch`)
// =================================================================================================

#[derive(Clone, Default)]
struct MemchrEnv {
    /// Locals proven to hold a non-negative integer (`>= 0`, no fraction, no NaN).
    nonneg_ints: HashSet<String>,
    /// Locals proven to hold an integer in `0..=255`.
    u8_vals: HashSet<String>,
    /// Locals proven to hold a `Uint8Array` instance (never a plain `Array` or Proxy).
    u8_arrays: HashSet<String>,
    /// Locals proven to be a `NativeVec<u8>` (`{ buf: Uint8Array, len }`).
    u8_nvs: HashSet<String>,
}

impl MemchrEnv {
    fn invalidate(&mut self, ident: &str) {
        self.nonneg_ints.remove(ident);
        self.u8_vals.remove(ident);
        self.u8_arrays.remove(ident);
        self.u8_nvs.remove(ident);
    }

    fn invalidate_all(&mut self, idents: &HashSet<String>) {
        for ident in idents {
            self.invalidate(ident);
        }
    }

    fn record_binding(&mut self, name: &str, init: Option<&Expr>, ctx: &MemchrCtx) {
        let is_nn = init.is_some_and(|e| is_memchr_nonneg_int_expr(e, self));
        let is_u8 = init.is_some_and(|e| is_memchr_u8_expr(e, self));
        let is_u8_arr =
            init.is_some_and(|e| is_proven_u8_array_expr(e, self, ctx.shadowed_u8_array));
        let is_u8_nv = init.is_some_and(|e| is_proven_u8_nv_expr(e, self));
        self.invalidate(name);
        if is_nn {
            self.nonneg_ints.insert(name.to_owned());
        }
        if is_u8 {
            self.u8_vals.insert(name.to_owned());
            self.nonneg_ints.insert(name.to_owned());
        }
        if is_u8_arr {
            self.u8_arrays.insert(name.to_owned());
        }
        if is_u8_nv {
            self.u8_nvs.insert(name.to_owned());
        }
    }
}

struct MemchrCtx {
    all_idents: HashSet<String>,
    declared_locals: HashSet<String>,
    usage: HashMap<String, LocalRwUsage>,
    has_raw: bool,
    shadowed_string: bool,
    shadowed_u8_array: bool,
    next_temp_id: usize,
}

impl MemchrCtx {
    fn fresh_idx_name(&mut self) -> String {
        loop {
            let name = if self.next_temp_id == 0 {
                "$mc".to_owned()
            } else {
                format!("$mc{}", self.next_temp_id)
            };
            self.next_temp_id += 1;
            if self.all_idents.insert(name.clone()) {
                return name;
            }
        }
    }

    /// Returns `true` if `ident` (assigned inside `loop_stmt` at `block[loop_idx]`) cannot be
    /// observed outside `loop_stmt`.
    fn is_dead_outside_loop(
        &self,
        ident: &str,
        loop_stmt: &Stmt,
        block: &[Stmt],
        loop_idx: usize,
        is_top_level: bool,
        declared_inside_loop: &HashSet<String>,
    ) -> bool {
        if declared_inside_loop.contains(ident) && !self.declared_locals.contains(ident) {
            return true;
        }
        if self.has_raw {
            return false;
        }
        let Some(u) = self.usage.get(ident) else {
            return false;
        };
        if u.in_closure || u.shadowed {
            return false;
        }
        if count_ident_reads_stmts(std::slice::from_ref(loop_stmt), ident) == u.reads {
            return true;
        }
        let tail = &block[loop_idx + 1..];
        match stmts_may_read_before_kill(tail, ident) {
            Some(false) => true,
            None if is_top_level => true,
            _ => false,
        }
    }
}

fn is_memchr_u8_expr(expr: &Expr, env: &MemchrEnv) -> bool {
    if exact_u8(expr).is_some() {
        return true;
    }
    match expr {
        Expr::Ident(id) => env.u8_vals.contains(id),
        Expr::Binary(BinOp::BitAnd, l, r) => exact_u8(l).is_some() || exact_u8(r).is_some(),
        _ => false,
    }
}

fn is_memchr_nonneg_int_expr(expr: &Expr, env: &MemchrEnv) -> bool {
    if exact_u32(expr).is_some() || super::super::post_opt::is_proven_nonneg_i31(expr) {
        return true;
    }
    match expr {
        Expr::Ident(id) => env.nonneg_ints.contains(id),
        Expr::Binary(BinOp::UShr, _, _) => true,
        Expr::Member(_, prop)
            if prop == "length"
                || prop == "len"
                || prop == rcgjs_object::ptr::LEN
                || prop == rcgjs_object::ptr::OFF
                || prop == "off" =>
        {
            true
        }
        Expr::Binary(BinOp::Add, l, r) => {
            is_memchr_nonneg_int_expr(l, env) && is_memchr_nonneg_int_expr(r, env)
        }
        Expr::Call(callee, args) if args.len() == 2 && math_member(callee) == Some("min") => {
            is_memchr_nonneg_int_expr(&args[0], env) && is_memchr_nonneg_int_expr(&args[1], env)
        }
        _ => false,
    }
}

fn is_memchr_number_expr(expr: &Expr, env: &MemchrEnv) -> bool {
    if exact_i32(expr).is_some()
        || exact_u32(expr).is_some()
        || is_memchr_nonneg_int_expr(expr, env)
    {
        return true;
    }
    match expr {
        Expr::Num(_) => true,
        Expr::Ident(id) => env.u8_vals.contains(id) || env.nonneg_ints.contains(id),
        Expr::Binary(
            BinOp::BitOr | BinOp::BitAnd | BinOp::BitXor | BinOp::Shl | BinOp::Shr | BinOp::UShr,
            _,
            _,
        ) => true,
        _ => false,
    }
}

fn is_u8_nv_ctor_name(name: &str) -> bool {
    matches!(
        name,
        "nv_with_cap_u8"
            | "$rt_nv_with_cap_u8"
            | "nv_zeroed_u8"
            | "$rt_nv_zeroed_u8"
            | "nv_from_slice_u8"
            | "$rt_nv_from_slice_u8"
    )
}

fn is_proven_u8_nv_expr(expr: &Expr, env: &MemchrEnv) -> bool {
    if let Expr::Ident(id) = expr {
        return env.u8_nvs.contains(id);
    }
    if let Some((method, _)) = rt_call(expr) {
        if is_u8_nv_ctor_name(method) {
            return true;
        }
    }
    if let Expr::Call(callee, _) = expr {
        if let Expr::Ident(name) = callee.as_ref() {
            if is_u8_nv_ctor_name(name) {
                return true;
            }
        }
    }
    false
}

fn is_proven_u8_array_expr(expr: &Expr, env: &MemchrEnv, shadowed_u8_array: bool) -> bool {
    match expr {
        Expr::Ident(id) => env.u8_arrays.contains(id),
        Expr::New(callee, _) if !shadowed_u8_array => {
            matches!(callee.as_ref(), Expr::Ident(ctor) if ctor == "Uint8Array")
        }
        Expr::Member(obj, prop) if prop == "buf" => is_proven_u8_nv_expr(obj, env),
        Expr::Call(callee, _) => {
            if let Expr::Member(recv, prop) = callee.as_ref() {
                if matches!(prop.as_str(), "fill" | "subarray" | "slice") {
                    return is_proven_u8_array_expr(recv, env, shadowed_u8_array);
                }
            }
            false
        }
        _ => false,
    }
}

fn collect_all_idents_and_shadowing(
    stmts: &[Stmt],
    all_idents: &mut HashSet<String>,
    declared_locals: &mut HashSet<String>,
    shadowed_string: &mut bool,
    shadowed_u8_array: &mut bool,
) {
    for stmt in stmts {
        match stmt {
            Stmt::Let(n, _) | Stmt::Const(n, _) => {
                declared_locals.insert(n.clone());
            }
            Stmt::Lets(decls) => {
                for (n, _) in decls {
                    declared_locals.insert(n.clone());
                }
            }
            _ => {}
        }
    }
    struct Scan<'a> {
        all_idents: &'a mut HashSet<String>,
        shadowed_string: &'a mut bool,
        shadowed_u8_array: &'a mut bool,
    }
    impl Scan<'_> {
        fn check_decl(&mut self, name: &str) {
            self.all_idents.insert(name.to_owned());
            if name == "String" {
                *self.shadowed_string = true;
            }
            if name == "Uint8Array" {
                *self.shadowed_u8_array = true;
            }
        }
    }
    impl Visit for Scan<'_> {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            match stmt {
                Stmt::Let(n, _) | Stmt::Const(n, _) => self.check_decl(n),
                Stmt::Lets(decls) => {
                    for (n, _) in decls {
                        self.check_decl(n);
                    }
                }
                Stmt::FunctionDecl { name, params, .. } => {
                    self.check_decl(name);
                    for p in params {
                        self.check_decl(p);
                    }
                    return;
                }
                Stmt::TryCatch { binding, .. } => self.check_decl(binding),
                _ => {}
            }
            jsast::walk_stmt(self, stmt);
        }
        fn visit_expr(&mut self, expr: &Expr) {
            if let Expr::Ident(id) = expr {
                self.all_idents.insert(id.clone());
            } else if let Expr::Assign(lhs, _) | Expr::CompoundAssign(_, lhs, _) = expr {
                if let Expr::Ident(id) = lhs.as_ref() {
                    self.check_decl(id);
                }
            }
            jsast::walk_expr(self, expr);
        }
    }
    Scan {
        all_idents,
        shadowed_string,
        shadowed_u8_array,
    }
    .visit_stmts(stmts);
}

fn rewrite_memchr_loops(stmts: &mut [Stmt]) {
    let mut all_idents = HashSet::new();
    let mut declared_locals = HashSet::new();
    let mut shadowed_string = false;
    let mut shadowed_u8_array = false;
    collect_all_idents_and_shadowing(
        stmts,
        &mut all_idents,
        &mut declared_locals,
        &mut shadowed_string,
        &mut shadowed_u8_array,
    );
    let rw = scan_local_rw_usage(stmts, Some(&declared_locals));
    let mut ctx = MemchrCtx {
        all_idents,
        declared_locals,
        usage: rw.usage,
        has_raw: rw.has_raw,
        shadowed_string,
        shadowed_u8_array,
        next_temp_id: 0,
    };
    let mut env = MemchrEnv::default();
    rewrite_memchr_in_block(stmts, &mut env, &mut ctx, true);
}

/// Checks if every non-diverging write to `var` in `stmts` preserves `nonneg_ints` assuming `var`
/// is already a non-negative integer.
fn all_writes_preserve_nonneg(stmts: &[Stmt], var: &str, env: &MemchrEnv) -> bool {
    fn is_preserving_rhs(rhs: &Expr, var: &str, env: &MemchrEnv) -> bool {
        if is_memchr_nonneg_int_expr(rhs, env) {
            return true;
        }
        match rhs {
            Expr::Binary(BinOp::Add, l, r) => {
                (matches!(l.as_ref(), Expr::Ident(id) if id == var) && exact_u32(r).is_some())
                    || (exact_u32(l).is_some()
                        && matches!(r.as_ref(), Expr::Ident(id) if id == var))
            }
            Expr::Cond(_, t, e) => is_preserving_rhs(t, var, env) && is_preserving_rhs(e, var, env),
            _ => false,
        }
    }
    fn check(stmts: &[Stmt], var: &str, env: &MemchrEnv, local_ok: &mut HashSet<String>) -> bool {
        for stmt in stmts {
            match stmt {
                Stmt::ExprStmt(Expr::Assign(lhs, rhs)) => {
                    if expr_writes_ident(rhs, var) {
                        return false;
                    }
                    if let Expr::Ident(id) = lhs.as_ref() {
                        if id == var {
                            let ok = is_preserving_rhs(rhs, var, env)
                                || matches!(rhs.as_ref(), Expr::Ident(src) if local_ok.contains(src));
                            if !ok {
                                return false;
                            }
                            local_ok.clear();
                        } else if is_preserving_rhs(rhs, var, env) {
                            local_ok.insert(id.clone());
                        } else {
                            local_ok.remove(id);
                        }
                    } else if expr_writes_ident(lhs, var) {
                        return false;
                    }
                }
                Stmt::ExprStmt(Expr::CompoundAssign(CompoundOp::Add, lhs, rhs))
                    if matches!(lhs.as_ref(), Expr::Ident(id) if id == var)
                        && !expr_writes_ident(rhs, var)
                        && exact_u32(rhs).is_some() =>
                {
                    local_ok.clear();
                }
                Stmt::ExprStmt(e) | Stmt::Throw(e) | Stmt::Return(Some(e)) => {
                    if expr_writes_ident(e, var) {
                        return false;
                    }
                }
                Stmt::If(c, a, b) => {
                    if expr_writes_ident(c, var) {
                        return false;
                    }
                    let mut a_ok = local_ok.clone();
                    if !check(a, var, env, &mut a_ok) {
                        return false;
                    }
                    if let Some(b) = b {
                        let mut b_ok = local_ok.clone();
                        if !check(b, var, env, &mut b_ok) {
                            return false;
                        }
                    }
                    let mut w = HashSet::new();
                    collect_written_idents_stmts_with(a, &mut w, WriteScanMode::NON_DIVERGING);
                    if let Some(b) = b {
                        collect_written_idents_stmts_with(b, &mut w, WriteScanMode::NON_DIVERGING);
                    }
                    for k in w {
                        local_ok.remove(&k);
                    }
                }
                Stmt::Block(b) => {
                    if !check(b, var, env, local_ok) {
                        return false;
                    }
                }
                Stmt::Labeled(_, inner) => {
                    if !check(std::slice::from_ref(inner.as_ref()), var, env, local_ok) {
                        return false;
                    }
                }
                Stmt::LoopForever(_, b) | Stmt::While(_, b) => {
                    let mut inner_ok = HashSet::new();
                    if !check(b, var, env, &mut inner_ok) {
                        return false;
                    }
                    local_ok.clear();
                }
                Stmt::Switch(d, cases) => {
                    if expr_writes_ident(d, var) {
                        return false;
                    }
                    for c in cases {
                        let mut c_ok = HashSet::new();
                        if !check(&c.body, var, env, &mut c_ok) {
                            return false;
                        }
                    }
                    local_ok.clear();
                }
                Stmt::TryCatch { body, handler, .. } => {
                    let mut w = HashSet::new();
                    collect_written_idents_stmts_with(body, &mut w, WriteScanMode::ALL);
                    collect_written_idents_stmts_with(handler, &mut w, WriteScanMode::ALL);
                    if w.contains(var) {
                        return false;
                    }
                }
                _ => {}
            }
        }
        true
    }
    let mut local_ok = HashSet::new();
    check(stmts, var, env, &mut local_ok)
}

fn update_memchr_env_expr(expr: &Expr, env: &mut MemchrEnv, ctx: &MemchrCtx) {
    match expr {
        Expr::Seq(items) => {
            for item in items {
                update_memchr_env_expr(item, env, ctx);
            }
        }
        Expr::Assign(lhs, rhs) => {
            let mut rhs_w = HashSet::new();
            collect_written_idents_expr(rhs, &mut rhs_w);
            env.invalidate_all(&rhs_w);
            if let Expr::Ident(id) = lhs.as_ref() {
                env.record_binding(id, Some(rhs), ctx);
            } else {
                let mut lhs_w = HashSet::new();
                collect_written_idents_expr(lhs, &mut lhs_w);
                env.invalidate_all(&lhs_w);
            }
        }
        Expr::CompoundAssign(CompoundOp::Add, lhs, rhs)
            if matches!(lhs.as_ref(), Expr::Ident(id) if env.nonneg_ints.contains(id))
                && !expr_has_side_effect(rhs)
                && exact_u32(rhs).is_some() =>
        {
            if let Expr::Ident(id) = lhs.as_ref() {
                env.u8_vals.remove(id);
                env.u8_arrays.remove(id);
                env.u8_nvs.remove(id);
            }
        }
        other => {
            let mut w = HashSet::new();
            collect_written_idents_expr(other, &mut w);
            env.invalidate_all(&w);
        }
    }
}

fn rewrite_memchr_in_block(
    stmts: &mut [Stmt],
    env: &mut MemchrEnv,
    ctx: &mut MemchrCtx,
    is_top_level: bool,
) {
    let Some(last_loop) = stmts
        .iter()
        .rposition(|s| stmts_have_loop(std::slice::from_ref(s)))
    else {
        return;
    };
    for i in 0..=last_loop {
        if stmts[i].as_loop().is_some() {
            let pre_env = env.clone();
            // Compute which nonneg vars stay nonneg inside an outer loop (e.g. `diff/bench-lines`
            // outer loop scanning lines with an inner `\n` memchr loop).
            let mut written_in_lp = HashSet::new();
            let mut preserved_nonneg = HashSet::new();
            if let Some(lp) = stmts[i].as_loop() {
                if let Some(c) = lp.cond {
                    collect_written_idents_expr(c, &mut written_in_lp);
                }
                collect_written_idents_stmts_with(
                    lp.body,
                    &mut written_in_lp,
                    WriteScanMode::NON_DIVERGING,
                );
                for w in &written_in_lp {
                    if pre_env.nonneg_ints.contains(w)
                        && all_writes_preserve_nonneg(lp.body, w, &pre_env)
                    {
                        preserved_nonneg.insert(w.clone());
                    }
                }
            }
            // Recurse into inner loops first.
            if let Some(lp) = stmts[i].as_loop_mut() {
                if stmts_have_loop(lp.body) {
                    let mut inner_env = pre_env.clone();
                    inner_env.invalidate_all(&written_in_lp);
                    for p in &preserved_nonneg {
                        inner_env.nonneg_ints.insert(p.clone());
                    }
                    rewrite_memchr_in_block(lp.body, &mut inner_env, ctx, false);
                }
            }
            // Try rewriting this loop itself as `indexOf`.
            if let Some(rewritten) = try_rewrite_memchr_loop(stmts, i, &pre_env, ctx, is_top_level)
            {
                stmts[i] = rewritten;
            }
            env.invalidate_all(&written_in_lp);
            for p in preserved_nonneg {
                env.nonneg_ints.insert(p);
            }
            continue;
        }

        match &mut stmts[i] {
            Stmt::ExprStmt(e) => update_memchr_env_expr(e, env, ctx),
            Stmt::Let(n, init) => {
                let n = n.clone();
                env.record_binding(&n, init.as_ref(), ctx);
            }
            Stmt::Const(n, e) => {
                let n = n.clone();
                env.record_binding(&n, Some(e), ctx);
            }
            Stmt::Lets(decls) => {
                for (n, init) in decls {
                    env.record_binding(n, init.as_ref(), ctx);
                }
            }
            Stmt::If(c, a, b) => {
                let mut w = HashSet::new();
                collect_written_idents_expr(c, &mut w);
                env.invalidate_all(&w);
                if stmts_have_loop(a) {
                    let mut a_env = env.clone();
                    rewrite_memchr_in_block(a, &mut a_env, ctx, false);
                }
                collect_written_idents_stmts_with(a, &mut w, WriteScanMode::NON_DIVERGING);
                if let Some(b) = b {
                    if stmts_have_loop(b) {
                        let mut b_env = env.clone();
                        rewrite_memchr_in_block(b, &mut b_env, ctx, false);
                    }
                    collect_written_idents_stmts_with(b, &mut w, WriteScanMode::NON_DIVERGING);
                }
                let mut preserve = HashSet::new();
                for id in &w {
                    if env.nonneg_ints.contains(id)
                        && all_writes_preserve_nonneg(a, id, env)
                        && b.as_ref()
                            .is_none_or(|eb| all_writes_preserve_nonneg(eb, id, env))
                    {
                        preserve.insert(id.clone());
                    }
                }
                env.invalidate_all(&w);
                for p in preserve {
                    env.nonneg_ints.insert(p);
                }
            }
            Stmt::Switch(d, cases) => {
                let mut w = HashSet::new();
                collect_written_idents_expr(d, &mut w);
                env.invalidate_all(&w);
                for c in cases {
                    if stmts_have_loop(&c.body) {
                        let mut c_env = env.clone();
                        rewrite_memchr_in_block(&mut c.body, &mut c_env, ctx, false);
                    }
                    collect_written_idents_stmts_with(
                        &c.body,
                        &mut w,
                        WriteScanMode::NON_DIVERGING,
                    );
                }
                env.invalidate_all(&w);
            }
            Stmt::Block(b) => rewrite_memchr_in_block(b, env, ctx, false),
            Stmt::Labeled(_, inner) => match inner.as_mut() {
                Stmt::Block(b) => {
                    let mut w = HashSet::new();
                    collect_written_idents_stmts_with(b, &mut w, WriteScanMode::ALL);
                    if stmts_have_loop(b) {
                        let mut b_env = env.clone();
                        rewrite_memchr_in_block(b, &mut b_env, ctx, false);
                    }
                    env.invalidate_all(&w);
                }
                other => {
                    if stmts_have_loop(std::slice::from_ref(other)) {
                        let mut inner_env = env.clone();
                        rewrite_memchr_in_block(
                            std::slice::from_mut(other),
                            &mut inner_env,
                            ctx,
                            false,
                        );
                    }
                    let mut w = HashSet::new();
                    collect_written_idents_stmts_with(
                        std::slice::from_ref(other),
                        &mut w,
                        WriteScanMode::NON_DIVERGING,
                    );
                    env.invalidate_all(&w);
                }
            },
            Stmt::TryCatch { body, handler, .. } => {
                if stmts_have_loop(body) {
                    let mut b_env = env.clone();
                    rewrite_memchr_in_block(body, &mut b_env, ctx, false);
                }
                let mut w = HashSet::new();
                collect_written_idents_stmts_with(body, &mut w, WriteScanMode::ALL);
                env.invalidate_all(&w);
                if stmts_have_loop(handler) {
                    let mut h_env = env.clone();
                    rewrite_memchr_in_block(handler, &mut h_env, ctx, false);
                }
                collect_written_idents_stmts_with(handler, &mut w, WriteScanMode::ALL);
                env.invalidate_all(&w);
            }
            other => {
                let mut w = HashSet::new();
                collect_written_idents_stmts_with(
                    std::slice::from_ref(other),
                    &mut w,
                    WriteScanMode::NON_DIVERGING,
                );
                env.invalidate_all(&w);
            }
        }
    }
}

fn match_lt_iv_bound(cond: &Expr) -> Option<(String, Expr)> {
    match cond {
        Expr::Binary(BinOp::Lt, l, r) => match l.as_ref() {
            Expr::Ident(iv) => Some((iv.clone(), r.as_ref().clone())),
            _ => None,
        },
        Expr::Binary(BinOp::Gt, l, r) => match r.as_ref() {
            Expr::Ident(iv) => Some((iv.clone(), l.as_ref().clone())),
            _ => None,
        },
        _ => None,
    }
}

fn is_valid_memchr_bound(bound: &Expr, iv: &str, scan_written: &HashSet<String>) -> bool {
    if matches!(bound, Expr::Num(_)) && exact_u32(bound).is_none() {
        return false;
    }
    if expr_has_side_effect(bound)
        || expr_has_non_panic_call(bound)
        || expr_reads_ident(bound, iv)
        || expr_mentions_any_local_ident(bound, scan_written)
    {
        return false;
    }
    true
}

fn stmts_target_current_loop(stmts: &[Stmt], loop_label: Option<&str>) -> bool {
    struct Finder<'a> {
        loop_label: Option<&'a str>,
        nested_loop: bool,
        nested_switch: bool,
    }
    impl TryVisit for Finder<'_> {
        type Break = ();
        fn visit_stmt(&mut self, stmt: &Stmt) -> ControlFlow<()> {
            match stmt {
                Stmt::Break(None) if !self.nested_loop && !self.nested_switch => {
                    ControlFlow::Break(())
                }
                Stmt::Continue(None) if !self.nested_loop => ControlFlow::Break(()),
                Stmt::Break(Some(lbl)) | Stmt::Continue(Some(lbl))
                    if self.loop_label == Some(lbl.as_str()) =>
                {
                    ControlFlow::Break(())
                }
                Stmt::LoopForever(_, b) | Stmt::While(_, b) => {
                    if self.loop_label.is_some() {
                        let prev = self.nested_loop;
                        self.nested_loop = true;
                        let r = self.visit_stmts(b);
                        self.nested_loop = prev;
                        r
                    } else {
                        ControlFlow::Continue(())
                    }
                }
                Stmt::Switch(d, cases) => {
                    let prev = self.nested_switch;
                    self.nested_switch = true;
                    let r = (|| {
                        self.visit_expr(d)?;
                        for c in cases {
                            self.visit_stmts(&c.body)?;
                        }
                        ControlFlow::Continue(())
                    })();
                    self.nested_switch = prev;
                    r
                }
                Stmt::FunctionDecl { .. } => ControlFlow::Continue(()),
                _ => jsast::try_walk_stmt(self, stmt),
            }
        }
        fn visit_expr(&mut self, _: &Expr) -> ControlFlow<()> {
            ControlFlow::Continue(())
        }
    }
    Finder {
        loop_label,
        nested_loop: false,
        nested_switch: false,
    }
    .visit_stmts(stmts)
    .is_break()
}

/// Strips a trailing `break` (or `break <loop_label>`) from an exiting branch and verifies no
/// remaining statement targets the current loop.
fn strip_exiting_arm(stmts: &[Stmt], loop_label: Option<&str>) -> Option<Vec<Stmt>> {
    if !stmts_definitely_exit_loop(stmts, loop_label) {
        return None;
    }
    let mut out = stmts.to_vec();
    let pops_this_loop_break = match out.last() {
        Some(Stmt::Break(None)) => true,
        Some(Stmt::Break(Some(lbl))) if loop_label == Some(lbl.as_str()) => true,
        _ => false,
    };
    if pops_this_loop_break {
        out.pop();
    }
    if stmts_target_current_loop(&out, loop_label) {
        return None;
    }
    Some(out)
}

fn is_matching_continue(stmt: &Stmt, loop_label: Option<&str>) -> bool {
    match stmt {
        Stmt::Continue(None) => true,
        Stmt::Continue(Some(lbl)) => loop_label == Some(lbl.as_str()),
        _ => false,
    }
}

fn match_step_one_stmt(
    stmts: &[Stmt],
    iv: &str,
    pre_next: Option<&str>,
    loop_label: Option<&str>,
) -> Option<Option<String>> {
    // Strip optional trailing `continue` targeting this loop.
    let slice = match stmts.last() {
        Some(last) if is_matching_continue(last, loop_label) => &stmts[..stmts.len() - 1],
        _ => stmts,
    };
    match slice {
        [Stmt::ExprStmt(Expr::Assign(lhs, rhs))] if matches!(lhs.as_ref(), Expr::Ident(id) if id == iv) =>
        {
            if is_iv_plus_one(rhs, iv) {
                return Some(None);
            }
            if let Some(nv) = pre_next {
                if matches!(rhs.as_ref(), Expr::Ident(id) if id == nv) {
                    return Some(None);
                }
            }
            None
        }
        [Stmt::ExprStmt(Expr::CompoundAssign(CompoundOp::Add, lhs, rhs))]
            if matches!(lhs.as_ref(), Expr::Ident(id) if id == iv) && exact_u32(rhs) == Some(1) =>
        {
            Some(None)
        }
        [s0, Stmt::ExprStmt(Expr::Assign(lhs, rhs))] if matches!(lhs.as_ref(), Expr::Ident(id) if id == iv) =>
        {
            let (tmp, step_rhs) = stmt_simple_binding(s0)?;
            if tmp != iv
                && is_iv_plus_one(step_rhs, iv)
                && matches!(rhs.as_ref(), Expr::Ident(id) if id == tmp)
            {
                Some(Some(tmp.to_owned()))
            } else {
                None
            }
        }
        _ => None,
    }
}

fn parse_iv_or_off_plus_iv(
    idx: &Expr,
    iv: &str,
    scan_written: &HashSet<String>,
    env: &MemchrEnv,
) -> Option<Option<Expr>> {
    match idx {
        Expr::Ident(id) if id == iv => Some(None),
        Expr::Binary(BinOp::Add, l, r) => {
            let off = if matches!(l.as_ref(), Expr::Ident(id) if id == iv) {
                r.as_ref()
            } else if matches!(r.as_ref(), Expr::Ident(id) if id == iv) {
                l.as_ref()
            } else {
                return None;
            };
            if is_zero_num(off) {
                return Some(None);
            }
            if !expr_has_side_effect(off)
                && !expr_has_non_panic_call(off)
                && !expr_reads_ident(off, iv)
                && !expr_mentions_any_local_ident(off, scan_written)
                && is_memchr_nonneg_int_expr(off, env)
            {
                Some(Some(off.clone()))
            } else {
                None
            }
        }
        _ => None,
    }
}

enum MemchrTarget {
    ByteStr {
        recv: Expr,
        off: Option<Expr>,
        needle: Expr,
    },
    Uint8Arr {
        recv: Expr,
        off: Option<Expr>,
        needle: Expr,
    },
}

#[allow(
    clippy::too_many_arguments,
    reason = "matches charCodeAt / Uint8Array equality check with tracked purity & type facts"
)]
fn match_memchr_cmp(
    cond: &Expr,
    want_eq: bool,
    iv: &str,
    byte_binding: Option<(&str, &Expr)>,
    scan_written: &HashSet<String>,
    env: &MemchrEnv,
    ctx: &MemchrCtx,
) -> Option<MemchrTarget> {
    if let Expr::Unary(UnOp::Not, inner) = cond {
        return match_memchr_cmp(inner, !want_eq, iv, byte_binding, scan_written, env, ctx);
    }
    let Expr::Binary(op, l, r) = cond else {
        return None;
    };
    let expected = if want_eq {
        BinOp::StrictEq
    } else {
        BinOp::StrictNe
    };
    if *op != expected {
        return None;
    }
    for (load_side, needle_side) in [(l.as_ref(), r.as_ref()), (r.as_ref(), l.as_ref())] {
        let load_expr = match (load_side, byte_binding) {
            (Expr::Ident(id), Some((bname, bexpr))) if id == bname => bexpr,
            _ => load_side,
        };
        if expr_has_side_effect(needle_side)
            || expr_has_non_panic_call(needle_side)
            || expr_reads_ident(needle_side, iv)
            || expr_mentions_any_local_ident(needle_side, scan_written)
        {
            continue;
        }
        // Kind 1: `s.charCodeAt(i)` or `s.charCodeAt(off + i)`
        if let Expr::Call(callee, args) = load_expr {
            if args.len() == 1 {
                if let Expr::Member(recv, prop) = callee.as_ref() {
                    if prop == "charCodeAt"
                        && !expr_has_side_effect(recv)
                        && !expr_has_non_panic_call(recv)
                        && !expr_reads_ident(recv, iv)
                        && !expr_mentions_any_local_ident(recv, scan_written)
                    {
                        if let Some(off) = parse_iv_or_off_plus_iv(&args[0], iv, scan_written, env)
                        {
                            if let Some(byte) = exact_u8(needle_side) {
                                return Some(MemchrTarget::ByteStr {
                                    recv: recv.as_ref().clone(),
                                    off,
                                    needle: Expr::Str(char::from(byte).to_string()),
                                });
                            }
                            if !ctx.shadowed_string && is_memchr_u8_expr(needle_side, env) {
                                return Some(MemchrTarget::ByteStr {
                                    recv: recv.as_ref().clone(),
                                    off,
                                    needle: jsast::method_call(
                                        jsast::id("String"),
                                        "fromCharCode",
                                        vec![needle_side.clone()],
                                    ),
                                });
                            }
                        }
                    }
                }
            }
        }
        // Kind 2: `buf[i]` or `buf[off + i]` on a PROVEN `Uint8Array`
        if let Expr::Index(recv, idx) = load_expr {
            if is_proven_u8_array_expr(recv, env, ctx.shadowed_u8_array)
                && !expr_has_side_effect(recv)
                && !expr_has_non_panic_call(recv)
                && !expr_reads_ident(recv, iv)
                && !expr_mentions_any_local_ident(recv, scan_written)
                && is_memchr_number_expr(needle_side, env)
            {
                if let Some(off) = parse_iv_or_off_plus_iv(idx, iv, scan_written, env) {
                    return Some(MemchrTarget::Uint8Arr {
                        recv: recv.as_ref().clone(),
                        off,
                        needle: needle_side.clone(),
                    });
                }
            }
        }
    }
    None
}

struct MemchrHeader<'a> {
    iv: String,
    bound: Expr,
    flag: Option<String>,
    scan_body: &'a [Stmt],
    miss_stmts: Vec<Stmt>,
    cond_ne_check: Option<&'a Expr>,
}

fn parse_memchr_header<'a>(loop_stmt: &'a Stmt) -> Option<MemchrHeader<'a>> {
    let lp = loop_stmt.as_loop()?;
    let loop_label = lp.label;
    if let Some(cond) = lp.cond {
        if let Some((iv, bound)) = match_lt_iv_bound(cond) {
            return Some(MemchrHeader {
                iv,
                bound,
                flag: None,
                scan_body: lp.body,
                miss_stmts: Vec::new(),
                cond_ne_check: None,
            });
        }
        if let Expr::Binary(BinOp::And, l, r) = cond {
            let (iv, bound) = match_lt_iv_bound(l)?;
            return Some(MemchrHeader {
                iv,
                bound,
                flag: None,
                scan_body: lp.body,
                miss_stmts: Vec::new(),
                cond_ne_check: Some(r.as_ref()),
            });
        }
        return None;
    }

    match lp.body {
        [Stmt::If(cond, then_b, Some(else_b))] => {
            if let Some((iv, bound)) = match_lt_iv_bound(cond) {
                let miss_stmts = strip_exiting_arm(else_b, loop_label)?;
                Some(MemchrHeader {
                    iv,
                    bound,
                    flag: None,
                    scan_body: then_b.as_slice(),
                    miss_stmts,
                    cond_ne_check: None,
                })
            } else {
                let inv = invert_comparison_for_exit(cond)?;
                let (iv, bound) = match_lt_iv_bound(&inv)?;
                let miss_stmts = strip_exiting_arm(then_b, loop_label)?;
                Some(MemchrHeader {
                    iv,
                    bound,
                    flag: None,
                    scan_body: else_b.as_slice(),
                    miss_stmts,
                    cond_ne_check: None,
                })
            }
        }
        [Stmt::ExprStmt(Expr::Assign(fl, fr)), Stmt::If(Expr::Ident(fu), then_b, Some(else_b))]
            if matches!(fl.as_ref(), Expr::Ident(fn_) if fn_ == fu) =>
        {
            let (iv, bound) = match_lt_iv_bound(fr)?;
            let miss_stmts = strip_exiting_arm(else_b, loop_label)?;
            Some(MemchrHeader {
                iv,
                bound,
                flag: Some(fu.clone()),
                scan_body: then_b.as_slice(),
                miss_stmts,
                cond_ne_check: None,
            })
        }
        [Stmt::If(exit_cond, exit_b, None), rest @ ..] if !rest.is_empty() => {
            let inv = invert_comparison_for_exit(exit_cond)?;
            let (iv, bound) = match_lt_iv_bound(&inv)?;
            let miss_stmts = strip_exiting_arm(exit_b, loop_label)?;
            Some(MemchrHeader {
                iv,
                bound,
                flag: None,
                scan_body: rest,
                miss_stmts,
                cond_ne_check: None,
            })
        }
        _ => None,
    }
}

#[allow(
    clippy::too_many_arguments,
    reason = "constructs the indexOf replacement Stmt::If from parsed memchr loop components"
)]
fn build_memchr_if_stmt(
    iv: &str,
    bound: Expr,
    flag: Option<String>,
    target: MemchrTarget,
    hit_stmts: Vec<Stmt>,
    miss_stmts: Vec<Stmt>,
    pre_next_for_hit: Option<(String, Expr)>,
    ctx: &mut MemchrCtx,
) -> Stmt {
    let (recv, off, needle) = match target {
        MemchrTarget::ByteStr { recv, off, needle }
        | MemchrTarget::Uint8Arr { recv, off, needle } => (recv, off, needle),
    };
    let idx_tmp = ctx.fresh_idx_name();
    let start_expr = match &off {
        Some(o) => jsast::binary(BinOp::Add, o.clone(), jsast::id(iv)),
        None => jsast::id(iv),
    };
    let limit_expr = match &off {
        Some(o) => jsast::binary(BinOp::Add, o.clone(), bound.clone()),
        None => bound.clone(),
    };
    let hit_iv_expr = match &off {
        Some(o) => jsast::binary(BinOp::Sub, jsast::id(&idx_tmp), o.clone()),
        None => jsast::id(&idx_tmp),
    };
    let index_of_stmt = Stmt::Const(
        idx_tmp.clone(),
        jsast::method_call(recv, "indexOf", vec![needle, start_expr]),
    );
    let entry_cond = jsast::binary(BinOp::Lt, jsast::id(iv), bound.clone());

    if hit_stmts.is_empty() && miss_stmts.is_empty() && flag.is_none() && pre_next_for_hit.is_none()
    {
        let miss_cond = jsast::binary(
            BinOp::Or,
            jsast::binary(BinOp::StrictEq, jsast::id(&idx_tmp), Expr::Num(-1.0)),
            jsast::binary(BinOp::Ge, jsast::id(&idx_tmp), limit_expr),
        );
        let assign_iv =
            jsast::assign_stmt(jsast::id(iv), jsast::cond(miss_cond, bound, hit_iv_expr));
        return Stmt::If(entry_cond, vec![index_of_stmt, assign_iv], None);
    }

    let hit_cond = jsast::binary(
        BinOp::And,
        jsast::binary(BinOp::StrictNe, jsast::id(&idx_tmp), Expr::Num(-1.0)),
        jsast::binary(BinOp::Lt, jsast::id(&idx_tmp), limit_expr),
    );
    let mut hit_branch = Vec::with_capacity(hit_stmts.len() + 3);
    hit_branch.push(jsast::assign_stmt(jsast::id(iv), hit_iv_expr));
    if let Some(ref f) = flag {
        hit_branch.push(jsast::assign_stmt(jsast::id(f), Expr::Bool(true)));
    }
    if let Some((nname, nrhs)) = pre_next_for_hit {
        hit_branch.push(jsast::assign_stmt(jsast::id(nname), nrhs));
    }
    hit_branch.extend(hit_stmts);

    let mut inner_miss_branch = Vec::with_capacity(miss_stmts.len() + 2);
    inner_miss_branch.push(jsast::assign_stmt(jsast::id(iv), bound));
    if let Some(ref f) = flag {
        inner_miss_branch.push(jsast::assign_stmt(jsast::id(f), Expr::Bool(false)));
    }
    inner_miss_branch.extend(miss_stmts.iter().cloned());

    let outer_else = if miss_stmts.is_empty() && flag.is_none() {
        None
    } else {
        let mut outer_miss = Vec::with_capacity(miss_stmts.len() + 1);
        if let Some(ref f) = flag {
            outer_miss.push(jsast::assign_stmt(jsast::id(f), Expr::Bool(false)));
        }
        outer_miss.extend(miss_stmts);
        Some(outer_miss)
    };

    Stmt::If(
        entry_cond,
        vec![
            index_of_stmt,
            Stmt::If(hit_cond, hit_branch, Some(inner_miss_branch)),
        ],
        outer_else,
    )
}

fn try_rewrite_memchr_loop(
    stmts: &[Stmt],
    loop_idx: usize,
    env: &MemchrEnv,
    ctx: &mut MemchrCtx,
    is_top_level: bool,
) -> Option<Stmt> {
    let loop_stmt = &stmts[loop_idx];
    let loop_label = loop_stmt.as_loop()?.label;
    let MemchrHeader {
        iv,
        bound,
        flag,
        scan_body,
        miss_stmts,
        cond_ne_check,
    } = parse_memchr_header(loop_stmt)?;

    // Prove `iv` starts as a non-negative integer at loop entry.
    let iv_nonneg =
        env.nonneg_ints.contains(&iv) || find_prior_const_init(stmts, loop_idx, &iv).is_some();
    if !iv_nonneg {
        return None;
    }

    let mut declared_inside_loop = HashSet::new();
    collect_inner_block_decls(
        std::slice::from_ref(loop_stmt),
        false,
        &mut declared_inside_loop,
    );

    // Parse `scan_body` into `(target, hit_stmts, pre_next_for_hit)` and collect temps to check dead.
    let mut dead_temps: Vec<String> = Vec::new();
    let mut scan_written: HashSet<String> = HashSet::new();
    scan_written.insert(iv.clone());
    if let Some(ref f) = flag {
        scan_written.insert(f.clone());
    }

    let (target, hit_stmts, pre_next_for_hit): (MemchrTarget, Vec<Stmt>, Option<(String, Expr)>) =
        if let Some(ne_cond) = cond_ne_check {
            let step_tmp = match_step_one_stmt(scan_body, &iv, None, loop_label)?;
            if let Some(t) = step_tmp {
                scan_written.insert(t.clone());
                dead_temps.push(t);
            }
            let target = match_memchr_cmp(ne_cond, false, &iv, None, &scan_written, env, ctx)?;
            (target, Vec::new(), None)
        } else {
            // Peel optional leading `next = step` and/or `b = load` and/or `cmp = (b === C)`.
            let mut cursor = 0usize;
            let mut pre_next: Option<(String, Expr)> = None;
            let mut byte_binding: Option<(String, Expr)> = None;
            let mut cmp_binding: Option<(String, Expr)> = None;

            while cursor < scan_body.len() {
                let Some((id, rhs)) = stmt_simple_binding(&scan_body[cursor]) else {
                    break;
                };
                if id == iv {
                    break;
                }
                if pre_next.is_none() && is_iv_plus_one(rhs, &iv) {
                    pre_next = Some((id.to_owned(), rhs.clone()));
                    scan_written.insert(id.to_owned());
                    cursor += 1;
                    continue;
                }
                if byte_binding.is_none()
                    && (matches!(rhs, Expr::Index(..))
                        || matches!(
                            rhs,
                            Expr::Call(c, a) if a.len() == 1
                                && matches!(c.as_ref(), Expr::Member(_, p) if p == "charCodeAt")
                        ))
                {
                    byte_binding = Some((id.to_owned(), rhs.clone()));
                    scan_written.insert(id.to_owned());
                    dead_temps.push(id.to_owned());
                    cursor += 1;
                    continue;
                }
                if cmp_binding.is_none()
                    && matches!(rhs, Expr::Binary(BinOp::StrictEq | BinOp::StrictNe, _, _))
                {
                    cmp_binding = Some((id.to_owned(), rhs.clone()));
                    scan_written.insert(id.to_owned());
                    dead_temps.push(id.to_owned());
                    cursor += 1;
                    continue;
                }
                break;
            }

            let rest = &scan_body[cursor..];
            let cmp_ref = cmp_binding.as_ref().map(|(k, v)| (k.as_str(), v));
            fn resolve_cond<'a>(c: &'a Expr, cmp_ref: Option<(&str, &'a Expr)>) -> &'a Expr {
                if let (Expr::Ident(id), Some((cname, cexpr))) = (c, cmp_ref) {
                    if id == cname {
                        return cexpr;
                    }
                }
                c
            }
            let byte_ref = byte_binding.as_ref().map(|(k, v)| (k.as_str(), v));
            let pre_next_name = pre_next.as_ref().map(|(k, _)| k.as_str());

            let (target, hit_stmts, step_tmp): (MemchrTarget, Vec<Stmt>, Option<String>) =
                match rest {
                    [Stmt::If(cond, hit_b, None), tail_step @ ..] if !tail_step.is_empty() => {
                        let stmp = match_step_one_stmt(tail_step, &iv, pre_next_name, loop_label)?;
                        let hit = strip_exiting_arm(hit_b, loop_label)?;
                        let tgt = match_memchr_cmp(
                            resolve_cond(cond, cmp_ref),
                            true,
                            &iv,
                            byte_ref,
                            &scan_written,
                            env,
                            ctx,
                        )?;
                        (tgt, hit, stmp)
                    }
                    [Stmt::If(cond, then_b, Some(else_b))] => {
                        let rcond = resolve_cond(cond, cmp_ref);
                        if let Some(tgt) =
                            match_memchr_cmp(rcond, true, &iv, byte_ref, &scan_written, env, ctx)
                        {
                            let stmp = match_step_one_stmt(else_b, &iv, pre_next_name, loop_label)?;
                            let hit = strip_exiting_arm(then_b, loop_label)?;
                            (tgt, hit, stmp)
                        } else {
                            let tgt = match_memchr_cmp(
                                rcond,
                                false,
                                &iv,
                                byte_ref,
                                &scan_written,
                                env,
                                ctx,
                            )?;
                            let stmp = match_step_one_stmt(then_b, &iv, pre_next_name, loop_label)?;
                            let hit = strip_exiting_arm(else_b, loop_label)?;
                            (tgt, hit, stmp)
                        }
                    }
                    [Stmt::If(cond, cont_b, None), hit_tail @ ..]
                        if !hit_tail.is_empty()
                            && cont_b
                                .last()
                                .is_some_and(|l| is_matching_continue(l, loop_label)) =>
                    {
                        let stmp = match_step_one_stmt(cont_b, &iv, pre_next_name, loop_label)?;
                        let hit = strip_exiting_arm(hit_tail, loop_label)?;
                        let tgt = match_memchr_cmp(
                            resolve_cond(cond, cmp_ref),
                            false,
                            &iv,
                            byte_ref,
                            &scan_written,
                            env,
                            ctx,
                        )?;
                        (tgt, hit, stmp)
                    }
                    _ => return None,
                };

            if let Some(t) = step_tmp {
                dead_temps.push(t);
            }
            if let Some((ref bname, _)) = byte_binding {
                if stmts_read_ident(&hit_stmts, bname) || stmts_read_ident(&miss_stmts, bname) {
                    return None;
                }
            }
            if let Some((ref cname, _)) = cmp_binding {
                if stmts_read_ident(&hit_stmts, cname) || stmts_read_ident(&miss_stmts, cname) {
                    return None;
                }
            }
            let pre_next_for_hit = if let Some((nname, nrhs)) = pre_next {
                if stmts_read_ident(&miss_stmts, &nname)
                    || !ctx.is_dead_outside_loop(
                        &nname,
                        loop_stmt,
                        stmts,
                        loop_idx,
                        is_top_level,
                        &declared_inside_loop,
                    )
                {
                    return None;
                }
                stmts_read_ident(&hit_stmts, &nname).then_some((nname, nrhs))
            } else {
                None
            };
            (target, hit_stmts, pre_next_for_hit)
        };

    // Verify `bound` is invariant/pure and all scan temps are dead outside the loop.
    if !is_valid_memchr_bound(&bound, &iv, &scan_written) {
        return None;
    }
    for t in &dead_temps {
        if !ctx.is_dead_outside_loop(
            t,
            loop_stmt,
            stmts,
            loop_idx,
            is_top_level,
            &declared_inside_loop,
        ) {
            return None;
        }
    }

    Some(build_memchr_if_stmt(
        &iv,
        bound,
        flag,
        target,
        hit_stmts,
        miss_stmts,
        pre_next_for_hit,
        ctx,
    ))
}
