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

fn find_const_init_in_expr(expr: &Expr, iv: &str) -> Result<Option<u32>, ()> {
    match expr {
        Expr::Assign(lhs, rhs) => {
            if matches!(lhs.as_ref(), Expr::Ident(id) if id == iv) {
                return exact_u32(rhs).map(Some).ok_or(());
            }
            if expr_has_non_panic_call(rhs) || expr_reads_ident(rhs, iv) {
                return Err(());
            }
            if !matches!(lhs.as_ref(), Expr::Ident(_)) {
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

pub(super) fn find_prior_const_init(stmts: &[Stmt], loop_idx: usize, iv: &str) -> Option<u32> {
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
                if expr_has_non_panic_call(rhs) || expr_reads_ident(rhs, iv) {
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
    // Fast zero-alloc pre-scan: >95% of functions contain neither `.slice()`/`.map()` calls nor
    // TypedArray `nv_with_cap_*`/`nv_from_slice_*` allocations, so skipping all 6 AST walks and
    // HashMap builds on them saves substantial link time with identical output.
    struct SliceCloneTriggerScan {
        has_slice_or_map: bool,
        has_ta_nv_alloc: bool,
    }
    impl Visit for SliceCloneTriggerScan {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            if self.has_slice_or_map && self.has_ta_nv_alloc {
                return;
            }
            jsast::walk_stmt(self, stmt);
        }
        fn visit_expr(&mut self, expr: &Expr) {
            if self.has_slice_or_map && self.has_ta_nv_alloc {
                return;
            }
            if let Expr::Call(callee, _) = expr {
                if !self.has_slice_or_map
                    && matches!(callee.as_ref(), Expr::Member(_, prop) if prop == "slice" || prop == "map")
                {
                    self.has_slice_or_map = true;
                }
                if !self.has_ta_nv_alloc
                    && (match_ta_nv_with_cap_with_suffix(expr).is_some()
                        || match_nv_from_slice_with_suffix(expr).is_some())
                {
                    self.has_ta_nv_alloc = true;
                }
            }
            jsast::walk_expr(self, expr);
        }
    }
    let mut triggers = SliceCloneTriggerScan {
        has_slice_or_map: false,
        has_ta_nv_alloc: false,
    };
    triggers.visit_stmts(stmts);

    if triggers.has_slice_or_map {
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
    }
    if triggers.has_ta_nv_alloc {
        // Rewrite dead-source `e = e[h..].to_vec()` on TypedArray `NativeVec`s to in-place
        // `e.buf.copyWithin(0, h, end); e.len = new_len;` (`big-js` `div`/`normalize`).
        elide_dead_vec_self_slice_clones(stmts, local_names);
    }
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

fn ta_nv_with_cap_suffix(name: &str) -> Option<&'static str> {
    let suffix = name
        .strip_prefix("nv_with_cap_")
        .or_else(|| name.strip_prefix("$rt_nv_with_cap_"))?;
    match suffix {
        "u8" => Some("u8"),
        "i8" => Some("i8"),
        "u16" => Some("u16"),
        "i16" => Some("i16"),
        "u32" => Some("u32"),
        "i32" => Some("i32"),
        "f32" => Some("f32"),
        "f64" => Some("f64"),
        _ => None,
    }
}

fn match_ta_nv_with_cap_with_suffix(expr: &Expr) -> Option<(&'static str, Expr)> {
    if let Some((method, args)) = rt_call(expr) {
        if let Some(sfx) = ta_nv_with_cap_suffix(method) {
            if !args.is_empty() {
                return Some((sfx, args[0].clone()));
            }
        }
    }
    if let Expr::Call(callee, args) = expr {
        if let Expr::Ident(name) = callee.as_ref() {
            if let Some(sfx) = ta_nv_with_cap_suffix(name) {
                if !args.is_empty() {
                    return Some((sfx, args[0].clone()));
                }
            }
        }
    }
    None
}

fn ta_nv_from_slice_suffix(name: &str) -> Option<&'static str> {
    let suffix = name
        .strip_prefix("nv_from_slice_")
        .or_else(|| name.strip_prefix("$rt_nv_from_slice_"))?;
    match suffix {
        "u8" => Some("u8"),
        "i8" => Some("i8"),
        "u16" => Some("u16"),
        "i16" => Some("i16"),
        "u32" => Some("u32"),
        "i32" => Some("i32"),
        "f32" => Some("f32"),
        "f64" => Some("f64"),
        _ => None,
    }
}

fn match_nv_from_slice_with_suffix(expr: &Expr) -> Option<(&'static str, Expr, Expr, Expr)> {
    let (sfx, args) = if let Some((method, args)) = rt_call(expr) {
        (ta_nv_from_slice_suffix(method)?, args)
    } else if let Expr::Call(callee, args) = expr {
        match callee.as_ref() {
            Expr::Ident(name) => (ta_nv_from_slice_suffix(name)?, args.as_slice()),
            _ => return None,
        }
    } else {
        return None;
    };
    if args.len() >= 3 {
        Some((sfx, args[0].clone(), args[1].clone(), args[2].clone()))
    } else {
        None
    }
}

fn fresh_ta_nv_suffix_from_init(expr: &Expr) -> Option<&'static str> {
    if let Some((sfx, _)) = match_ta_nv_with_cap_with_suffix(expr) {
        return Some(sfx);
    }
    if let Some((sfx, _, _, _)) = match_nv_from_slice_with_suffix(expr) {
        return Some(sfx);
    }
    if let Some((method, _)) = rt_call(expr) {
        if let Some(sfx) = method
            .strip_prefix("nv_zeroed_")
            .or_else(|| method.strip_prefix("$rt_nv_zeroed_"))
        {
            return match sfx {
                "u8" => Some("u8"),
                "i8" => Some("i8"),
                "u16" => Some("u16"),
                "i16" => Some("i16"),
                "u32" => Some("u32"),
                "i32" => Some("i32"),
                "f32" => Some("f32"),
                "f64" => Some("f64"),
                _ => None,
            };
        }
    }
    if let Expr::Object(entries) = expr {
        if entries.len() == 2 {
            let buf = entries.iter().find(|(k, _)| k == "buf").map(|(_, v)| v)?;
            let has_len = entries.iter().any(|(k, _)| k == "len");
            if !has_len {
                return None;
            }
            if let Some(("_nv_et", args)) = rt_call(buf) {
                if let Some(kind) = args.first().and_then(exact_u32) {
                    return super::super::ast_util::TA_SUFFIXES
                        .get(kind as usize)
                        .copied();
                }
            }
            if let Expr::New(ctor, _) = buf {
                if let Expr::Ident(cname) = ctor.as_ref() {
                    if let Some(idx) = TA_CTORS.iter().position(|c| *c == cname) {
                        return Some(super::super::ast_util::TA_SUFFIXES[idx]);
                    }
                }
            }
        }
    }
    None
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
/// and returns `(buf, off, opt_len)`.
fn match_slot_obj_with_len(expr: &Expr) -> Option<(&Expr, &Expr, Option<&Expr>)> {
    let Expr::Object(entries) = expr else {
        return None;
    };
    if entries.len() != 2 && entries.len() != 3 {
        return None;
    }
    let mut buf = None;
    let mut off = None;
    let mut len = None;
    for (k, v) in entries {
        if k == rcgjs_object::ptr::BUF || k == "buf" {
            buf = Some(v);
        } else if k == rcgjs_object::ptr::OFF || k == "off" {
            off = Some(v);
        } else if k == rcgjs_object::ptr::LEN || k == "len" {
            len = Some(v);
        } else {
            return None;
        }
    }
    Some((buf?, off?, len))
}

/// Checks if `expr` is `{ $b: buf, $o: off }` or `{ $b: buf, $o: off, $l: len }` (or `{ buf, off }`)
/// and returns `(buf, off)`.
fn match_slot_obj(expr: &Expr) -> Option<(&Expr, &Expr)> {
    let (b, o, _) = match_slot_obj_with_len(expr)?;
    Some((b, o))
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
/// `dst_buf.set(src_buf.subarray(start, end), 0)`). Returns `(src_vec, start, opt_end, set_dst_len)`.
#[allow(
    clippy::too_many_arguments,
    reason = "matches inline and direct TypedArray slice copy patterns against tracked aliases"
)]
fn match_vec_slice_copy_stmt(
    stmt: &Stmt,
    dst_vec: &str,
    dst_buf_aliases: &HashSet<String>,
    dst_slot_aliases: &HashSet<String>,
    src_buf_aliases: &HashMap<String, String>,
    slot_aliases: &HashMap<String, (String, Expr, Option<Expr>)>,
    start_aliases: &HashMap<String, Expr>,
    expected_count: &Expr,
    len_aliases: &HashMap<String, String>,
) -> Option<(String, Expr, Option<Expr>, bool)> {
    let is_dst_buf = |e: &Expr| {
        ident_member(e, "buf") == Some(dst_vec)
            || matches!(e, Expr::Ident(id) if dst_buf_aliases.contains(id))
            || ident_member(e, rcgjs_object::ptr::BUF)
                .is_some_and(|id| dst_slot_aliases.contains(id))
    };
    let resolve_src_vec = |e: &Expr| -> Option<String> {
        if let Some(v) = ident_member(e, "buf") {
            return Some(v.to_owned());
        }
        if let Some(slot_id) = ident_member(e, rcgjs_object::ptr::BUF) {
            if let Some((v, _, _)) = slot_aliases.get(slot_id) {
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
            if let Some((_, off, _)) = slot_aliases.get(slot_id) {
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

    // Unwrap optional `if (n > 0) { ... [dst_vec.len = n] }` wrapper around the copy.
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
        if is_gt_zero && !then_b.is_empty() {
            let (body_slice, trailing_dst_len) = match then_b.last() {
                Some(Stmt::ExprStmt(Expr::Assign(lhs, rhs)))
                    if ident_member(lhs, "len") == Some(dst_vec)
                        && rhs.as_ref() == expected_count =>
                {
                    (&then_b[..then_b.len() - 1], true)
                }
                _ => (then_b.as_slice(), false),
            };
            let mut local_dst_bufs = dst_buf_aliases.clone();
            let mut local_dst_slots = dst_slot_aliases.clone();
            let mut local_src_bufs = src_buf_aliases.clone();
            let mut local_slots = slot_aliases.clone();
            let mut local_starts = start_aliases.clone();
            for (k, inner) in body_slice.iter().enumerate() {
                if k + 1 == body_slice.len() {
                    let (sv, st, oe, inner_len) = match_vec_slice_copy_stmt(
                        inner,
                        dst_vec,
                        &local_dst_bufs,
                        &local_dst_slots,
                        &local_src_bufs,
                        &local_slots,
                        &local_starts,
                        expected_count,
                        len_aliases,
                    )?;
                    return Some((sv, st, oe, trailing_dst_len || inner_len));
                }
                if let Some((id, rhs)) = stmt_simple_binding(inner) {
                    if ident_member(rhs, "buf") == Some(dst_vec)
                        || ident_member(rhs, rcgjs_object::ptr::BUF)
                            .is_some_and(|sid| local_dst_slots.contains(sid))
                    {
                        local_dst_bufs.insert(id.to_owned());
                        continue;
                    }
                    if let Some((sb, soff, slen)) = match_slot_obj_with_len(rhs) {
                        if is_dst_buf(sb) && is_zero_num(soff) {
                            local_dst_slots.insert(id.to_owned());
                            continue;
                        }
                        if let Some(sv) = resolve_src_vec(sb) {
                            local_slots
                                .insert(id.to_owned(), (sv, resolve_off(soff), slen.cloned()));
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
                dst_slot_aliases,
                src_buf_aliases,
                slot_aliases,
                start_aliases,
                expected_count,
                len_aliases,
            );
        }
        return None;
    }

    // Shape 2: `__rt.copy_nonoverlapping({ $b: db, $o: 0 } | dst_slot, { $b: sb, $o: h } | slot_id, n)`
    if let Stmt::ExprStmt(call_expr) = stmt {
        if let Some(("copy_nonoverlapping", args)) = rt_call(call_expr) {
            if args.len() >= 3 && &args[2] == expected_count {
                let dst_ok = match &args[0] {
                    Expr::Ident(id) => dst_slot_aliases.contains(id),
                    other => match_slot_obj(other)
                        .is_some_and(|(db, doff)| is_dst_buf(db) && is_zero_num(doff)),
                };
                if dst_ok {
                    if let Some((sb, soff)) = match_slot_obj(&args[1]) {
                        let src_vec = resolve_src_vec(sb)?;
                        return Some((src_vec, resolve_off(soff), None, false));
                    }
                    if let Expr::Ident(slot_id) = &args[1] {
                        if let Some((src_vec, soff, _)) = slot_aliases.get(slot_id) {
                            return Some((src_vec.clone(), soff.clone(), None, false));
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
                                        false,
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

#[derive(Clone, Default)]
struct SelfSliceEnv {
    buf_aliases: HashMap<String, String>,
    slot_aliases: HashMap<String, (String, Expr, Option<Expr>)>,
    len_aliases: HashMap<String, String>,
    exact_len_aliases: HashMap<String, Expr>,
    sub_defs: HashMap<String, (Expr, Expr)>,
    nonneg: HashSet<String>,
    guarded_le_len: Vec<(String, Expr)>,
    guarded_le: Vec<(Expr, Expr)>,
    fresh_ta_vecs: HashMap<String, &'static str>,
}

impl SelfSliceEnv {
    fn invalidate_ident(&mut self, id: &str) {
        self.buf_aliases.remove(id);
        self.buf_aliases.retain(|_, v| v != id);
        self.slot_aliases.remove(id);
        self.slot_aliases.retain(|_, (v, h, l)| {
            v != id
                && !expr_reads_ident(h, id)
                && l.as_ref().is_none_or(|e| !expr_reads_ident(e, id))
        });
        self.len_aliases.remove(id);
        self.len_aliases.retain(|_, v| v != id);
        self.exact_len_aliases.remove(id);
        self.exact_len_aliases
            .retain(|_, e| !expr_reads_ident(e, id));
        self.sub_defs.remove(id);
        self.sub_defs
            .retain(|_, (hi, lo)| !expr_reads_ident(hi, id) && !expr_reads_ident(lo, id));
        self.guarded_le_len
            .retain(|(v, h)| v != id && !expr_reads_ident(h, id));
        self.guarded_le
            .retain(|(lo, hi)| !expr_reads_ident(lo, id) && !expr_reads_ident(hi, id));
        self.nonneg.remove(id);
        self.fresh_ta_vecs.remove(id);
    }

    fn invalidate_vec_len(&mut self, vec_id: &str) {
        self.len_aliases.retain(|_, v| v != vec_id);
        self.exact_len_aliases
            .retain(|_, e| ident_member(e, "len") != Some(vec_id));
        self.sub_defs.retain(|_, (hi, lo)| {
            ident_member(hi, "len") != Some(vec_id) && ident_member(lo, "len") != Some(vec_id)
        });
        self.guarded_le_len.retain(|(v, _)| v != vec_id);
    }

    fn invalidate_vec_buf(&mut self, vec_id: &str) {
        self.buf_aliases.retain(|_, v| v != vec_id);
        self.slot_aliases.retain(|_, (v, _, _)| v != vec_id);
    }

    fn invalidate_calls(&mut self) {
        self.buf_aliases.clear();
        self.slot_aliases.clear();
        self.len_aliases.clear();
        self.exact_len_aliases.clear();
        self.sub_defs.clear();
        self.guarded_le_len.clear();
        self.guarded_le.clear();
    }

    fn resolve_vec_from_len_expr(&self, e: &Expr) -> Option<String> {
        if let Some(v) = ident_member(e, "len") {
            return Some(v.to_owned());
        }
        if let Some(slot_id) = ident_member(e, rcgjs_object::ptr::LEN) {
            if let Some((v, _, Some(len_e))) = self.slot_aliases.get(slot_id) {
                if expr_resolves_to_vec_prop(len_e, v, "len", &self.len_aliases) {
                    return Some(v.clone());
                }
            }
        }
        match e {
            Expr::Ident(id) => self.len_aliases.get(id).cloned(),
            _ => None,
        }
    }

    fn record_le_fact(&mut self, lo: &Expr, hi: &Expr) {
        let lo_c = strip_zero_add(lo).clone();
        let hi_c = strip_zero_add(hi).clone();
        if let Some(v) = self.resolve_vec_from_len_expr(&hi_c) {
            if !self
                .guarded_le_len
                .iter()
                .any(|(ev, ee)| ev == &v && ee == &lo_c)
            {
                self.guarded_le_len.push((v, lo_c.clone()));
            }
        }
        if !self
            .guarded_le
            .iter()
            .any(|(a, b)| a == &lo_c && b == &hi_c)
        {
            self.guarded_le.push((lo_c, hi_c));
        }
    }

    fn record_cond_truth(&mut self, cond: &Expr, truth: bool) {
        match (cond, truth) {
            (Expr::Unary(UnOp::Not, inner), _) => self.record_cond_truth(inner, !truth),
            (Expr::Binary(BinOp::And, l, r), true) => {
                self.record_cond_truth(l, true);
                self.record_cond_truth(r, true);
            }
            (Expr::Binary(BinOp::Or, l, r), false) => {
                self.record_cond_truth(l, false);
                self.record_cond_truth(r, false);
            }
            // `l <= r` or `l < r` is true -> `l <= r`
            (Expr::Binary(BinOp::Le | BinOp::Lt, l, r), true) => self.record_le_fact(l, r),
            // `l >= r` or `l > r` is true -> `r <= l`
            (Expr::Binary(BinOp::Ge | BinOp::Gt, l, r), true) => self.record_le_fact(r, l),
            // `l > r` or `l >= r` is false -> `l <= r`
            (Expr::Binary(BinOp::Gt | BinOp::Ge, l, r), false) => self.record_le_fact(l, r),
            // `l < r` or `l <= r` is false -> `r <= l`
            (Expr::Binary(BinOp::Lt | BinOp::Le, l, r), false) => self.record_le_fact(r, l),
            _ => {}
        }
    }
}

fn match_sfp_slice(
    expr: &Expr,
    buf_aliases: &HashMap<String, String>,
    slot_aliases: &HashMap<String, (String, Expr, Option<Expr>)>,
) -> Option<(String, Expr, Option<Expr>)> {
    let (method, args) = rt_call(expr)?;
    if !matches!(method, "sfp" | "slice_from_parts") || args.len() < 2 {
        return None;
    }
    let ptr_arg = &args[0];
    let len_arg = args[1].clone();

    let resolve_ptr = |p: &Expr| -> Option<(String, Expr)> {
        if let Expr::Ident(id) = p {
            let (v, off, _) = slot_aliases.get(id)?;
            return Some((v.clone(), off.clone()));
        }
        if let Some((sb, soff)) = match_slot_obj(p) {
            let v = if let Some(v) = ident_member(sb, "buf") {
                v.to_owned()
            } else if let Some(slot_id) = ident_member(sb, rcgjs_object::ptr::BUF) {
                slot_aliases.get(slot_id)?.0.clone()
            } else if let Expr::Ident(bid) = sb {
                buf_aliases.get(bid)?.clone()
            } else {
                return None;
            };
            let resolved_off = match soff {
                Expr::Binary(BinOp::Add, l, r) => {
                    if let Some(slot_id) = ident_member(l, rcgjs_object::ptr::OFF) {
                        if let Some((_, base_off, _)) = slot_aliases.get(slot_id) {
                            if is_zero_num(base_off) {
                                strip_zero_add(r).clone()
                            } else {
                                Expr::Binary(
                                    BinOp::Add,
                                    Box::new(base_off.clone()),
                                    Box::new(strip_zero_add(r).clone()),
                                )
                            }
                        } else {
                            strip_zero_add(soff).clone()
                        }
                    } else {
                        strip_zero_add(soff).clone()
                    }
                }
                other => strip_zero_add(other).clone(),
            };
            return Some((v, resolved_off));
        }
        None
    };

    if let Expr::Cond(c, t, e) = ptr_arg {
        // `off === 0 ? base : { $b: base.$b, $o: base.$o + off }`
        let zero_var = match c.as_ref() {
            Expr::Binary(BinOp::StrictEq, l, r) if is_zero_num(r) => Some(l.as_ref()),
            Expr::Binary(BinOp::StrictEq, l, r) if is_zero_num(l) => Some(r.as_ref()),
            _ => None,
        }?;
        let (v_t, off_t) = resolve_ptr(t)?;
        let (v_e, off_e) = resolve_ptr(e)?;
        if v_t != v_e {
            return None;
        }
        let matches_add = (is_zero_num(&off_t) && &off_e == strip_zero_add(zero_var))
            || matches!(
                &off_e,
                Expr::Binary(BinOp::Add, l, r)
                    if l.as_ref() == &off_t && r.as_ref() == strip_zero_add(zero_var)
            );
        if matches_add {
            return Some((v_e, off_e, Some(len_arg)));
        }
        return None;
    }

    let (v, off) = resolve_ptr(ptr_arg)?;
    Some((v, off, Some(len_arg)))
}

#[derive(Clone, Copy)]
enum ContFrame<'a> {
    Seq(&'a [Stmt]),
    Label(Option<&'a str>),
    Loop(&'a [Stmt]),
    /// Marks the exit boundary of a `Loop` frame currently being analyzed so `break;` jumps out
    /// of the loop into the enclosing frames without re-entering the loop body.
    LoopExit,
}

/// Conservatively checks whether `ident` may be read on any execution path starting from `tail`
/// and continuing through `stack`. Returns `false` ONLY when every reachable path either kills
/// `ident`, returns/throws, or exits the function without reading `ident`.
fn may_read_ident_reachable(tail: &[Stmt], stack: &[ContFrame<'_>], ident: &str) -> bool {
    for (idx, stmt) in tail.iter().enumerate() {
        let rest = &tail[idx + 1..];
        match stmt {
            Stmt::Return(opt) => {
                return opt.as_ref().is_some_and(|e| expr_reads_ident(e, ident));
            }
            Stmt::Throw(e) => return expr_reads_ident(e, ident),
            Stmt::Break(target) => {
                let mut pos = stack.len();
                while pos > 0 {
                    pos -= 1;
                    match (&stack[pos], target) {
                        (ContFrame::Label(Some(lbl)), Some(t)) if *lbl == t.as_str() => {
                            return may_read_ident_reachable(&[], &stack[..pos], ident);
                        }
                        (ContFrame::Loop(_) | ContFrame::LoopExit, None) => {
                            return may_read_ident_reachable(&[], &stack[..pos], ident);
                        }
                        _ => {}
                    }
                }
                return true;
            }
            Stmt::Continue(_) => return true,
            Stmt::ExprStmt(Expr::Assign(lhs, rhs)) => {
                if expr_reads_ident(rhs, ident) {
                    return true;
                }
                if matches!(lhs.as_ref(), Expr::Ident(id) if id == ident) {
                    return false;
                }
                if expr_reads_ident(lhs, ident) {
                    return true;
                }
            }
            Stmt::Const(id, rhs) | Stmt::Let(id, Some(rhs)) => {
                if expr_reads_ident(rhs, ident) {
                    return true;
                }
                if id == ident {
                    return false;
                }
            }
            Stmt::Let(id, None) if id == ident => return false,
            Stmt::If(c, then_b, else_b) => {
                if expr_reads_ident(c, ident) {
                    return true;
                }
                let mut sub_stack: Vec<ContFrame<'_>> = stack.to_vec();
                if !rest.is_empty() {
                    sub_stack.push(ContFrame::Seq(rest));
                }
                if may_read_ident_reachable(then_b, &sub_stack, ident) {
                    return true;
                }
                let else_slice = else_b.as_deref().unwrap_or(&[]);
                return may_read_ident_reachable(else_slice, &sub_stack, ident);
            }
            Stmt::Block(b) => {
                let mut sub_stack: Vec<ContFrame<'_>> = Vec::with_capacity(stack.len() + 1);
                sub_stack.extend(stack.iter().map(|f| match f {
                    ContFrame::Seq(s) => ContFrame::Seq(s),
                    ContFrame::Label(l) => ContFrame::Label(*l),
                    ContFrame::Loop(lb) => ContFrame::Loop(lb),
                    ContFrame::LoopExit => ContFrame::LoopExit,
                }));
                if !rest.is_empty() {
                    sub_stack.push(ContFrame::Seq(rest));
                }
                return may_read_ident_reachable(b, &sub_stack, ident);
            }
            Stmt::Labeled(lbl, inner) => {
                let mut sub_stack: Vec<ContFrame<'_>> = Vec::with_capacity(stack.len() + 2);
                sub_stack.extend(stack.iter().map(|f| match f {
                    ContFrame::Seq(s) => ContFrame::Seq(s),
                    ContFrame::Label(l) => ContFrame::Label(*l),
                    ContFrame::Loop(lb) => ContFrame::Loop(lb),
                    ContFrame::LoopExit => ContFrame::LoopExit,
                }));
                if !rest.is_empty() {
                    sub_stack.push(ContFrame::Seq(rest));
                }
                sub_stack.push(ContFrame::Label(Some(lbl.as_str())));
                return may_read_ident_reachable(
                    std::slice::from_ref(inner.as_ref()),
                    &sub_stack,
                    ident,
                );
            }
            other => {
                if stmts_read_ident(std::slice::from_ref(other), ident) {
                    return true;
                }
            }
        }
    }
    if let Some((last, prefix)) = stack.split_last() {
        match last {
            ContFrame::Seq(next_tail) => may_read_ident_reachable(next_tail, prefix, ident),
            ContFrame::Label(_) | ContFrame::LoopExit => {
                may_read_ident_reachable(&[], prefix, ident)
            }
            ContFrame::Loop(loop_body) => {
                let mut loop_stack: Vec<ContFrame<'_>> = Vec::with_capacity(prefix.len() + 1);
                loop_stack.extend(prefix.iter().map(|f| match f {
                    ContFrame::Seq(s) => ContFrame::Seq(s),
                    ContFrame::Label(l) => ContFrame::Label(*l),
                    ContFrame::Loop(lb) => ContFrame::Loop(lb),
                    ContFrame::LoopExit => ContFrame::LoopExit,
                }));
                loop_stack.push(ContFrame::LoopExit);
                may_read_ident_reachable(loop_body, &loop_stack, ident)
            }
        }
    } else {
        false
    }
}

struct SelfSliceCtx<'a> {
    local_names: &'a HashSet<String>,
    usage: &'a HashMap<String, LocalRwUsage>,
    vec_buf_aliases_global: &'a HashMap<String, Vec<String>>,
    bare_escaped: &'a HashSet<String>,
    owned_ta_params: &'a HashMap<String, &'static str>,
}

fn collect_transitive_buf_aliases(stmts: &[Stmt]) -> HashMap<String, Vec<String>> {
    let mut direct_vec_aliases: HashMap<String, HashSet<String>> = HashMap::new();
    let mut derive_edges: Vec<(String, String)> = Vec::new();

    struct Scan<'a> {
        direct: &'a mut HashMap<String, HashSet<String>>,
        edges: &'a mut Vec<(String, String)>,
    }
    impl Scan<'_> {
        fn record_from_expr(&mut self, alias: &str, rhs: &Expr) {
            if let Some(vec_id) = ident_member(rhs, "buf") {
                self.direct
                    .entry(vec_id.to_owned())
                    .or_default()
                    .insert(alias.to_owned());
                return;
            }
            if let Some((sb, _)) = match_slot_obj(rhs) {
                self.record_from_expr(alias, sb);
                return;
            }
            if let Some((method, args)) = rt_call(rhs) {
                if matches!(method, "sfp" | "slice_from_parts") && !args.is_empty() {
                    self.record_from_expr(alias, &args[0]);
                    return;
                }
            }
            match rhs {
                Expr::Ident(src) => self.edges.push((src.clone(), alias.to_owned())),
                Expr::Member(obj, prop) if prop == rcgjs_object::ptr::BUF => {
                    self.record_from_expr(alias, obj);
                }
                Expr::Cond(_, t, e) => {
                    self.record_from_expr(alias, t);
                    self.record_from_expr(alias, e);
                }
                _ => {}
            }
        }
    }
    impl Visit for Scan<'_> {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            if matches!(stmt, Stmt::FunctionDecl { .. }) {
                return;
            }
            match stmt {
                Stmt::Const(alias, rhs) | Stmt::Let(alias, Some(rhs)) => {
                    self.record_from_expr(alias, rhs);
                }
                Stmt::Lets(decls) => {
                    for (alias, init) in decls {
                        if let Some(rhs) = init {
                            self.record_from_expr(alias, rhs);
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
                    self.record_from_expr(alias, rhs);
                }
            }
            jsast::walk_expr(self, expr);
        }
    }
    Scan {
        direct: &mut direct_vec_aliases,
        edges: &mut derive_edges,
    }
    .visit_stmts(stmts);

    // Transitive closure so `h = {$b: c.buf}; l = __rt.sfp(h, B); j = l.$b` are all tracked under `c`.
    let mut out: HashMap<String, Vec<String>> = HashMap::new();
    for (vec_id, mut set) in direct_vec_aliases {
        loop {
            let mut added = false;
            for (src, dst) in &derive_edges {
                if set.contains(src) && set.insert(dst.clone()) {
                    added = true;
                }
            }
            if !added {
                break;
            }
        }
        out.insert(vec_id, set.into_iter().collect());
    }
    out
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
    let vec_buf_aliases_global = collect_transitive_buf_aliases(stmts);

    // Check which vars are NEVER used bare (only via `.buf`/`.len` or fresh assignment).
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

    let (owned_ta_params, u32_int_params) =
        super::super::function::with_current_lowering_facts(|f| {
            (
                f.owned_ta_native_vec_params.clone(),
                f.u32_int_params.clone(),
            )
        });
    let ctx = SelfSliceCtx {
        local_names,
        usage: &usage,
        vec_buf_aliases_global: &vec_buf_aliases_global,
        bare_escaped: &bare_escaped,
        owned_ta_params: &owned_ta_params,
    };
    let mut env = SelfSliceEnv {
        nonneg: u32_int_params,
        ..SelfSliceEnv::default()
    };
    elide_self_slice_in_block(stmts, &mut env, &ctx, &[]);
}

fn update_env_for_simple_binding(env: &mut SelfSliceEnv, id: &str, rhs: &Expr) {
    let is_nn = is_nonneg_int_expr_basic(rhs, &env.nonneg);
    let fresh_sfx = fresh_ta_nv_suffix_from_init(rhs);
    let buf_v = ident_member(rhs, "buf").map(str::to_owned);
    let slot_v = match_slot_obj_with_len(rhs)
        .and_then(|(sb, soff, slen)| {
            let v = if let Some(v) = ident_member(sb, "buf") {
                v.to_owned()
            } else if let Expr::Ident(bid) = sb {
                env.buf_aliases.get(bid)?.clone()
            } else {
                return None;
            };
            Some((v, strip_zero_add(soff).clone(), slen.cloned()))
        })
        .or_else(|| match_sfp_slice(rhs, &env.buf_aliases, &env.slot_aliases));
    let len_v = env.resolve_vec_from_len_expr(rhs);
    let exact_len = ident_member(rhs, rcgjs_object::ptr::LEN)
        .and_then(|sid| env.slot_aliases.get(sid))
        .and_then(|(_, _, slen)| slen.clone());
    let sub_info = unwrap_u32_sub(rhs).map(|(l, r)| {
        let hi = if let Some(v) = env.resolve_vec_from_len_expr(l) {
            jsast::member(jsast::id(v), "len")
        } else {
            strip_zero_add(l).clone()
        };
        (hi, strip_zero_add(r).clone())
    });

    env.invalidate_ident(id);
    if is_nn {
        env.nonneg.insert(id.to_owned());
    }
    if let Some(sfx) = fresh_sfx {
        env.fresh_ta_vecs.insert(id.to_owned(), sfx);
    }
    if let Some(v) = buf_v {
        if v != id {
            env.buf_aliases.insert(id.to_owned(), v);
        }
    }
    if let Some((v, off, slen)) = slot_v {
        if v != id {
            env.slot_aliases.insert(id.to_owned(), (v, off, slen));
        }
    }
    if let Some(v) = len_v {
        if v != id {
            env.len_aliases.insert(id.to_owned(), v);
        }
    }
    if let Some(el) = exact_len {
        if !expr_reads_ident(&el, id) {
            env.exact_len_aliases.insert(id.to_owned(), el);
        }
    }
    if let Some((hi, lo)) = sub_info {
        if !expr_reads_ident(&hi, id) && !expr_reads_ident(&lo, id) {
            env.sub_defs.insert(id.to_owned(), (hi, lo));
        }
    }
}

fn elide_self_slice_in_block(
    block: &mut Vec<Stmt>,
    env: &mut SelfSliceEnv,
    ctx: &SelfSliceCtx<'_>,
    cont_stack: &[ContFrame<'_>],
) {
    let mut i = 0usize;
    while i < block.len() {
        if let Some((end_idx, repl)) = try_match_dead_vec_self_slice(block, i, env, ctx, cont_stack)
        {
            let n_repl = repl.len();
            block.splice(i..=end_idx, repl);
            env.invalidate_calls();
            i += n_repl;
            continue;
        }

        // Recurse lexically into nested blocks with inherited env and exact outer continuation stack.
        let has_nested = matches!(
            &block[i],
            Stmt::If(..)
                | Stmt::Block(_)
                | Stmt::Labeled(_, _)
                | Stmt::LoopForever(_, _)
                | Stmt::While(_, _)
                | Stmt::Switch(_, _)
        );
        if has_nested {
            let mut written_here = HashSet::new();
            let mut preserve_nonneg = HashSet::new();
            let has_call = stmts_have_non_panic_call(std::slice::from_ref(&block[i]));
            collect_written_idents_stmts_with(
                std::slice::from_ref(&block[i]),
                &mut written_here,
                WriteScanMode::NON_DIVERGING,
            );
            if let Some(lp) = block[i].as_loop() {
                for w in &written_here {
                    if env.nonneg.contains(w)
                        && (all_iv_writes_are_plus_one(lp.body, w)
                            || all_writes_are_nonneg_basic(lp.body, w, &env.nonneg))
                    {
                        preserve_nonneg.insert(w.clone());
                    }
                }
            }

            let (head, tail) = block.split_at_mut(i + 1);
            let mut child_stack: Vec<ContFrame<'_>> = cont_stack.to_vec();
            if !tail.is_empty() {
                child_stack.push(ContFrame::Seq(tail));
            }

            match &mut head[i] {
                Stmt::If(cond, then_b, else_b) => {
                    let cond_clone = cond.clone();
                    let then_diverges = stmts_definitely_diverge(then_b);
                    let else_diverges = else_b.as_deref().is_some_and(stmts_definitely_diverge);

                    let mut then_env = env.clone();
                    then_env.record_cond_truth(&cond_clone, true);
                    elide_self_slice_in_block(then_b, &mut then_env, ctx, &child_stack);

                    if let Some(eb) = else_b {
                        let mut else_env = env.clone();
                        else_env.record_cond_truth(&cond_clone, false);
                        elide_self_slice_in_block(eb, &mut else_env, ctx, &child_stack);
                    }

                    if then_diverges && else_b.is_none() {
                        env.record_cond_truth(&cond_clone, false);
                        record_panic_le_guard(
                            &cond_clone,
                            &env.len_aliases,
                            &mut env.guarded_le_len,
                        );
                    } else if else_diverges {
                        env.record_cond_truth(&cond_clone, true);
                    } else {
                        if has_call {
                            env.invalidate_calls();
                        }
                        for w in &written_here {
                            env.invalidate_ident(w);
                        }
                    }
                }
                Stmt::Block(b) => {
                    elide_self_slice_in_block(b, env, ctx, &child_stack);
                }
                Stmt::Labeled(lbl, inner) => {
                    let lbl_name = lbl.clone();
                    child_stack.push(ContFrame::Label(Some(lbl_name.as_str())));
                    match inner.as_mut() {
                        Stmt::Block(b) => {
                            let mut inner_env = env.clone();
                            elide_self_slice_in_block(b, &mut inner_env, ctx, &child_stack);
                        }
                        Stmt::LoopForever(_, b) | Stmt::While(_, b) => {
                            let mut inner_env = env.clone();
                            if has_call {
                                inner_env.invalidate_calls();
                            }
                            for w in &written_here {
                                inner_env.invalidate_ident(w);
                            }
                            for p in &preserve_nonneg {
                                inner_env.nonneg.insert(p.clone());
                            }
                            let loop_snapshot = b.clone();
                            child_stack.push(ContFrame::Loop(&loop_snapshot));
                            elide_self_slice_in_block(b, &mut inner_env, ctx, &child_stack);
                        }
                        _ => {}
                    }
                    if has_call {
                        env.invalidate_calls();
                    }
                    for w in &written_here {
                        env.invalidate_ident(w);
                    }
                }
                Stmt::LoopForever(_, b) | Stmt::While(_, b) => {
                    let mut inner_env = env.clone();
                    if has_call {
                        inner_env.invalidate_calls();
                    }
                    for w in &written_here {
                        inner_env.invalidate_ident(w);
                    }
                    for p in &preserve_nonneg {
                        inner_env.nonneg.insert(p.clone());
                    }
                    let loop_snapshot = b.clone();
                    child_stack.push(ContFrame::Loop(&loop_snapshot));
                    elide_self_slice_in_block(b, &mut inner_env, ctx, &child_stack);
                    if has_call {
                        env.invalidate_calls();
                    }
                    for w in &written_here {
                        env.invalidate_ident(w);
                    }
                    for p in preserve_nonneg {
                        env.nonneg.insert(p);
                    }
                }
                Stmt::Switch(_, cases) => {
                    for c in cases {
                        let mut case_env = env.clone();
                        elide_self_slice_in_block(&mut c.body, &mut case_env, ctx, &child_stack);
                    }
                    if has_call {
                        env.invalidate_calls();
                    }
                    for w in &written_here {
                        env.invalidate_ident(w);
                    }
                }
                _ => {}
            }
            i += 1;
            continue;
        }

        // Update straight-line tracking across non-nested `block[i]`.
        match &block[i] {
            s if stmt_simple_binding(s).is_some() => {
                let (id, rhs) = stmt_simple_binding(s).expect("checked is_some");
                update_env_for_simple_binding(env, id, rhs);
            }
            Stmt::ExprStmt(Expr::Assign(lhs, _)) => {
                if let Expr::Member(obj, prop) = lhs.as_ref() {
                    if let Expr::Ident(v) = obj.as_ref() {
                        if prop == "len" {
                            env.invalidate_vec_len(v);
                        } else if prop == "buf" {
                            env.invalidate_vec_buf(v);
                        }
                    }
                }
            }
            stmt => {
                let mut written = HashSet::new();
                collect_written_idents_stmts_with(
                    std::slice::from_ref(stmt),
                    &mut written,
                    WriteScanMode::NON_DIVERGING,
                );
                if stmts_have_non_panic_call(std::slice::from_ref(stmt)) {
                    env.invalidate_calls();
                }
                for w in written {
                    env.invalidate_ident(&w);
                }
            }
        }
        i += 1;
    }
}

/// Checks if every non-diverging write to `var` in `stmts` assigns a basic non-negative integer
/// expression (e.g. `g = g - 1 >>> 0`).
fn all_writes_are_nonneg_basic(stmts: &[Stmt], var: &str, nonneg: &HashSet<String>) -> bool {
    let mut saw_write = false;
    let mut ok = true;
    struct Check<'a> {
        var: &'a str,
        nonneg: &'a HashSet<String>,
        saw_write: &'a mut bool,
        ok: &'a mut bool,
    }
    impl Visit for Check<'_> {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            if !*self.ok || matches!(stmt, Stmt::FunctionDecl { .. }) {
                return;
            }
            jsast::walk_stmt(self, stmt);
        }
        fn visit_expr(&mut self, expr: &Expr) {
            if !*self.ok || matches!(expr, Expr::Arrow(..)) {
                return;
            }
            if let Expr::Assign(lhs, rhs) = expr {
                if matches!(lhs.as_ref(), Expr::Ident(id) if id == self.var) {
                    *self.saw_write = true;
                    if !is_nonneg_int_expr_basic(rhs, self.nonneg) {
                        *self.ok = false;
                        return;
                    }
                }
            } else if let Expr::CompoundAssign(_, lhs, _) = expr {
                if matches!(lhs.as_ref(), Expr::Ident(id) if id == self.var) {
                    *self.ok = false;
                    return;
                }
            }
            jsast::walk_expr(self, expr);
        }
    }
    Check {
        var,
        nonneg,
        saw_write: &mut saw_write,
        ok: &mut ok,
    }
    .visit_stmts(stmts);
    ok && saw_write
}

#[allow(
    clippy::too_many_lines,
    reason = "matches both writeback and owned-param dead-source NativeVec self-slice reuse"
)]
fn try_match_dead_vec_self_slice(
    block: &[Stmt],
    alloc_idx: usize,
    env: &SelfSliceEnv,
    ctx: &SelfSliceCtx<'_>,
    cont_stack: &[ContFrame<'_>],
) -> Option<(usize, Vec<Stmt>)> {
    type MatchedCopy = (String, Expr, Option<Expr>);
    let (dst_vec, alloc_rhs) = stmt_simple_binding(&block[alloc_idx])?;
    let dst_vec_declared_here = matches!(&block[alloc_idx], Stmt::Const(..) | Stmt::Let(..));
    if !dst_vec_declared_here {
        if !ctx.local_names.contains(dst_vec) {
            return None;
        }
        let dst_u = ctx.usage.get(dst_vec)?;
        if dst_u.in_closure || dst_u.shadowed {
            return None;
        }
    }

    let mut dst_buf_aliases: HashSet<String> = HashSet::new();
    let mut dst_slot_aliases: HashSet<String> = HashSet::new();
    let mut local_src_bufs = env.buf_aliases.clone();
    let mut local_slots = env.slot_aliases.clone();
    let mut local_starts: HashMap<String, Expr> = HashMap::new();

    let (ta_suffix, cap_expr, mut matched_copy, mut dst_len_already_set): (
        &'static str,
        Expr,
        Option<MatchedCopy>,
        bool,
    ) = if let Some((sfx, cap)) = match_ta_nv_with_cap_with_suffix(alloc_rhs) {
        (sfx, cap, None, false)
    } else if let Some((sfx, sb, h, n)) = match_nv_from_slice_with_suffix(alloc_rhs) {
        let src_vec = if let Some(v) = ident_member(&sb, "buf") {
            v.to_owned()
        } else if let Expr::Ident(id) = &sb {
            env.buf_aliases.get(id)?.clone()
        } else {
            return None;
        };
        (
            sfx,
            n,
            Some((src_vec, strip_zero_add(&h).clone(), None)),
            true,
        )
    } else {
        return None;
    };

    // Scan forward in a bounded straight-line window for copy + `D.len = n` + optional writeback.
    let max_end = (alloc_idx + 12).min(block.len());
    let mut wrote_buf = false;
    let mut wrote_len = false;
    let mut writeback_end: Option<usize> = None;
    let mut copy_end: Option<usize> = matched_copy.is_some().then_some(alloc_idx);
    let mut rebind_whole_vec = false;

    let mut j = alloc_idx + 1;
    while j < max_end {
        let s = &block[j];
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
            if wrote_buf || wrote_len {
                return None;
            }
            if let Stmt::ExprStmt(Expr::Assign(lhs, rhs)) = s {
                if ident_member(lhs, "len") == Some(dst_vec) && rhs.as_ref() == &cap_expr {
                    dst_len_already_set = true;
                    copy_end = Some(j);
                    j += 1;
                    continue;
                }
            }
            // No writeback followed the copy: stop scanning and test owned-param / dead-source reuse.
            break;
        }
        // Optional `D.len = n` before copy.
        if let Stmt::ExprStmt(Expr::Assign(lhs, rhs)) = s {
            if ident_member(lhs, "len") == Some(dst_vec) && rhs.as_ref() == &cap_expr {
                dst_len_already_set = true;
                j += 1;
                continue;
            }
        }
        if let Some((sv, st, oe, set_len)) = match_vec_slice_copy_stmt(
            s,
            dst_vec,
            &dst_buf_aliases,
            &dst_slot_aliases,
            &local_src_bufs,
            &local_slots,
            &local_starts,
            &cap_expr,
            &env.len_aliases,
        ) {
            matched_copy = Some((sv, st, oe));
            dst_len_already_set |= set_len;
            copy_end = Some(j);
            j += 1;
            continue;
        }
        // Allow copy-setup alias assignments (`db = D.buf`, `ds = {$b: D.buf, $o: 0}`, `sb = e.buf`, `S = {$b: e.buf, $o: h}`, `so = h`).
        if let Some((id, rhs)) = stmt_simple_binding(s) {
            if ident_member(rhs, "buf") == Some(dst_vec) {
                dst_buf_aliases.insert(id.to_owned());
                j += 1;
                continue;
            }
            if let Some((sb, soff, slen)) = match_slot_obj_with_len(rhs) {
                if (ident_member(sb, "buf") == Some(dst_vec)
                    || matches!(sb, Expr::Ident(bid) if dst_buf_aliases.contains(bid)))
                    && is_zero_num(soff)
                {
                    dst_slot_aliases.insert(id.to_owned());
                    j += 1;
                    continue;
                }
                let sv = ident_member(sb, "buf")
                    .map(str::to_owned)
                    .or_else(|| match sb {
                        Expr::Ident(bid) => local_src_bufs.get(bid).cloned(),
                        _ => None,
                    });
                if let Some(sv) = sv {
                    local_slots.insert(
                        id.to_owned(),
                        (sv, strip_zero_add(soff).clone(), slen.cloned()),
                    );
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
        return None;
    }

    let (src_vec, start_expr, _opt_end) = matched_copy?;
    if src_vec == dst_vec || expr_has_side_effect(&start_expr) {
        return None;
    }

    // Mode 1: Writeback to `src_vec` (`e.buf = D.buf; e.len = D.len` or `e = D`).
    // Mode 2: Dead-source owned-param / fresh-local reuse (`r = c`, no writeback to `c`, `c` dead after).
    let (end_idx, is_dead_src_reuse) = if let Some(wb_end) = writeback_end {
        if rebind_whole_vec
            && (!ctx.local_names.contains(&src_vec) || ctx.bare_escaped.contains(&src_vec))
        {
            return None;
        }
        (wb_end, false)
    } else {
        // Dead-source reuse requires `dst_len_already_set` (so `r.len = f` happened) and `src_vec`
        // proven to be an owned TA NativeVec with matching `ta_suffix` and no bare escapes.
        if !dst_len_already_set || ctx.bare_escaped.contains(&src_vec) {
            return None;
        }
        let src_sfx = ctx
            .owned_ta_params
            .get(&src_vec)
            .copied()
            .or_else(|| env.fresh_ta_vecs.get(&src_vec).copied())?;
        if src_sfx != ta_suffix {
            return None;
        }
        (copy_end?, true)
    };

    // Resolve `cap_expr` through `exact_len_aliases` (`f = l.$l` -> `B` or `u - g >>> 0`) and
    // `sub_defs` (`B = g - e >>> 0` -> `(g, e)`), proving `0 <= start_expr <= end_expr <= src_vec.len`.
    let resolved_cap = match &cap_expr {
        Expr::Ident(cid) => env.exact_len_aliases.get(cid).unwrap_or(&cap_expr),
        other => other,
    };
    let (end_expr, sub_start): (Expr, Expr) = match resolved_cap {
        Expr::Ident(cid) => env.sub_defs.get(cid)?.clone(),
        other => {
            let (l, r) = unwrap_u32_sub(other)?;
            let hi = if let Some(v) = env.resolve_vec_from_len_expr(l) {
                jsast::member(jsast::id(v), "len")
            } else {
                strip_zero_add(l).clone()
            };
            (hi, strip_zero_add(r).clone())
        }
    };
    if sub_start != start_expr {
        return None;
    }

    let start_nonneg = is_nonneg_int_expr_basic(&start_expr, &env.nonneg);
    if !start_nonneg {
        return None;
    }
    let end_is_src_len = expr_resolves_to_vec_prop(&end_expr, &src_vec, "len", &env.len_aliases);
    let end_le_src_len = end_is_src_len
        || env
            .guarded_le_len
            .iter()
            .any(|(v, e)| v == &src_vec && e == &end_expr);
    let start_le_end = is_zero_num(&start_expr)
        || (end_is_src_len
            && env
                .guarded_le_len
                .iter()
                .any(|(v, e)| v == &src_vec && e == &start_expr))
        || env
            .guarded_le
            .iter()
            .any(|(lo, hi)| lo == &start_expr && hi == &end_expr);
    if !end_le_src_len || !start_le_end {
        return None;
    }

    // Verify all temporaries written inside `block[alloc_idx..=end_idx]` (other than `src_vec`,
    // and in dead-source reuse mode other than `dst_vec`) are dead outside the span.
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
        if w == &src_vec || (is_dead_src_reuse && w == dst_vec) {
            continue;
        }
        if inner_decls.contains(w) && !ctx.local_names.contains(w) {
            continue;
        }
        if top_span_decls.contains(w) && !ctx.local_names.contains(w) {
            if may_read_ident_reachable(tail, cont_stack, w) {
                return None;
            }
            continue;
        }
        let u = ctx.usage.get(w)?;
        if u.in_closure || u.shadowed {
            return None;
        }
        if count_ident_reads_stmts(span, w) != u.reads
            && may_read_ident_reachable(tail, cont_stack, w)
        {
            return None;
        }
    }

    // In dead-source reuse mode, `src_vec` itself must be dead on all paths reachable after `end_idx`.
    if is_dead_src_reuse && may_read_ident_reachable(tail, cont_stack, &src_vec) {
        return None;
    }

    // Verify no live alias of `src_vec.buf` can be read on any path reachable after `end_idx`.
    if let Some(aliases) = ctx.vec_buf_aliases_global.get(&src_vec) {
        for alias in aliases {
            if span_written.contains(alias) {
                continue;
            }
            if may_read_ident_reachable(tail, cont_stack, alias) {
                return None;
            }
        }
    }

    let copy_end_expr = if end_is_src_len {
        jsast::member(jsast::id(&src_vec), "len")
    } else {
        end_expr
    };
    let copy_call = Stmt::ExprStmt(jsast::method_call(
        jsast::member(jsast::id(&src_vec), "buf"),
        "copyWithin",
        vec![Expr::Num(0.0), start_expr.clone(), copy_end_expr.clone()],
    ));
    let new_len_expr = if matches!(&cap_expr, Expr::Ident(_)) {
        cap_expr.clone()
    } else {
        Expr::Binary(
            BinOp::UShr,
            Box::new(Expr::Binary(
                BinOp::Sub,
                Box::new(copy_end_expr),
                Box::new(start_expr.clone()),
            )),
            Box::new(Expr::Num(0.0)),
        )
    };
    let len_stmt = jsast::assign_stmt(jsast::member(jsast::id(&src_vec), "len"), new_len_expr);

    let mut repl = Vec::with_capacity(3);
    if !is_zero_num(&start_expr) {
        if is_dead_src_reuse {
            let cond = Expr::Binary(
                BinOp::And,
                Box::new(Expr::Binary(
                    BinOp::StrictNe,
                    Box::new(start_expr),
                    Box::new(Expr::Num(0.0)),
                )),
                Box::new(Expr::Binary(
                    BinOp::Gt,
                    Box::new(cap_expr),
                    Box::new(Expr::Num(0.0)),
                )),
            );
            repl.push(Stmt::If(cond, vec![copy_call], None));
        } else {
            repl.push(copy_call);
        }
    }
    repl.push(len_stmt);
    if is_dead_src_reuse {
        if dst_vec_declared_here {
            repl.push(Stmt::Let(dst_vec.to_owned(), Some(jsast::id(&src_vec))));
        } else {
            repl.push(jsast::assign_stmt(jsast::id(dst_vec), jsast::id(&src_vec)));
        }
    }
    Some((end_idx, repl))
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
    if fold_linear_counting_loops(stmts) {
        changed = true;
    }
    changed
}

/// Folds pure linear counting loops (`for (;;) { z = o < e; if (z) { A = o + 1 >>> 0; p = p - 1; o = A } else break }`)
/// to closed-form arithmetic (`if (o < e) { if ((p | 0) === p) { p = p - (e - o); o = e; } else { ... } }`).
/// Wrapping `| 0` / `>>> 0` accumulators fold unconditionally; non-wrapping `f64` accumulators are
/// guarded by `(p | 0) === p` so fractional / `>= 2^53` / `NaN` / `Infinity` floats stay 100%
/// IEEE-754 bit-exact via the original loop fallback.
fn fold_linear_counting_loops(stmts: &mut Vec<Stmt>) -> bool {
    if !stmts_have_loop(stmts) || stmts_have_mutating_nested_fn(stmts) {
        return false;
    }
    let mut declared_locals = HashSet::new();
    for s in stmts.iter() {
        match s {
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
    let rw = scan_local_rw_usage(stmts, Some(&declared_locals));
    if rw.has_raw {
        return false;
    }
    let u32_int_params =
        super::super::function::with_current_lowering_facts(|f| f.u32_int_params.clone());
    let mut nonneg: HashSet<String> = u32_int_params;
    let mut changed = false;
    fold_linear_loops_in_block(
        stmts,
        &mut nonneg,
        &rw.usage,
        &declared_locals,
        &mut changed,
    );
    changed
}

#[derive(Clone, Copy)]
enum LinearAccumWrap {
    None,
    Signed32,
    Unsigned32,
}

struct LinearCountLoop {
    iv: String,
    bound: Expr,
    flag: Option<String>,
    accum: String,
    is_sub: bool,
    step: u32,
    wrap: LinearAccumWrap,
    dead_tmp: Option<String>,
}

fn match_linear_accum_update(
    stmt: &Stmt,
    iv: &str,
    bound: &Expr,
) -> Option<(String, bool, u32, LinearAccumWrap)> {
    match stmt {
        Stmt::ExprStmt(Expr::CompoundAssign(op, lhs, rhs)) => {
            let Expr::Ident(acc) = lhs.as_ref() else {
                return None;
            };
            if acc == iv || expr_reads_ident(bound, acc) {
                return None;
            }
            let is_sub = match op {
                CompoundOp::Sub => true,
                CompoundOp::Add => false,
                _ => return None,
            };
            let step = exact_u32(rhs)?;
            (1..=65536).contains(&step).then_some((
                acc.clone(),
                is_sub,
                step,
                LinearAccumWrap::None,
            ))
        }
        Stmt::ExprStmt(Expr::Assign(lhs, rhs)) => {
            let Expr::Ident(acc) = lhs.as_ref() else {
                return None;
            };
            if acc == iv || expr_reads_ident(bound, acc) {
                return None;
            }
            let (inner, wrap) = match rhs.as_ref() {
                Expr::Binary(BinOp::BitOr, l, r) if exact_i32(r) == Some(0) => {
                    (l.as_ref(), LinearAccumWrap::Signed32)
                }
                Expr::Binary(BinOp::UShr, l, r) if exact_u32(r) == Some(0) => {
                    (l.as_ref(), LinearAccumWrap::Unsigned32)
                }
                other => (other, LinearAccumWrap::None),
            };
            let (is_sub, step) = match inner {
                Expr::Binary(BinOp::Sub, l, r) if matches!(l.as_ref(), Expr::Ident(id) if id == acc) => {
                    (true, exact_u32(r)?)
                }
                Expr::Binary(BinOp::Add, l, r) if matches!(l.as_ref(), Expr::Ident(id) if id == acc) => {
                    (false, exact_u32(r)?)
                }
                Expr::Binary(BinOp::Add, l, r) if matches!(r.as_ref(), Expr::Ident(id) if id == acc) => {
                    (false, exact_u32(l)?)
                }
                _ => return None,
            };
            (1..=65536)
                .contains(&step)
                .then_some((acc.clone(), is_sub, step, wrap))
        }
        _ => None,
    }
}

fn parse_linear_counting_loop(
    stmt: &Stmt,
    nonneg: &HashSet<String>,
    usage: &HashMap<String, LocalRwUsage>,
    declared_locals: &HashSet<String>,
) -> Option<LinearCountLoop> {
    let lp = stmt.as_loop()?;
    if lp.label.is_some() {
        return None;
    }
    let (iv, bound, flag, body): (String, Expr, Option<String>, &[Stmt]) = if let Some(cond) =
        lp.cond
    {
        let (iv, bound) = match_lt_iv_bound(cond)?;
        (iv, bound, None, lp.body)
    } else {
        match lp.body {
            [Stmt::If(cond, then_b, Some(else_b))]
                if matches!(else_b.as_slice(), [Stmt::Break(None)]) =>
            {
                let (iv, bound) = match_lt_iv_bound(cond)?;
                (iv, bound, None, then_b.as_slice())
            }
            [Stmt::ExprStmt(Expr::Assign(fl, fr)), Stmt::If(Expr::Ident(fu), then_b, Some(else_b))]
                if matches!(fl.as_ref(), Expr::Ident(fn_) if fn_ == fu)
                    && matches!(else_b.as_slice(), [Stmt::Break(None)]) =>
            {
                let (iv, bound) = match_lt_iv_bound(fr)?;
                (iv, bound, Some(fu.clone()), then_b.as_slice())
            }
            _ => return None,
        }
    };

    // Both `iv` and `bound` must be proven non-negative u32-bounded integers so `bound - iv` is an
    // exact integer in `1..=0xffff_ffff` whenever `iv < bound`.
    if !nonneg.contains(&iv)
        || !is_nonneg_int_expr_basic(&bound, nonneg)
        || expr_has_side_effect(&bound)
        || expr_has_non_panic_call(&bound)
        || expr_reads_ident(&bound, &iv)
    {
        return None;
    }

    // Match 2-stmt `{ p = p ± c; iv = iv + 1; }` or 3-stmt `{ A = iv + 1; p = p ± c; iv = A; }`.
    let (accum, is_sub, step, wrap, dead_tmp) = match body {
        [s0, s1] => {
            if let Some((a, sub, st, w)) = match_linear_accum_update(s0, &iv, &bound) {
                match_step_one_stmt(std::slice::from_ref(s1), &iv, None, None)?;
                (a, sub, st, w, None)
            } else {
                match_step_one_stmt(std::slice::from_ref(s0), &iv, None, None)?;
                let (a, sub, st, w) = match_linear_accum_update(s1, &iv, &bound)?;
                (a, sub, st, w, None)
            }
        }
        [s0, s1, s2] => {
            let (tmp, tmp_rhs) = stmt_simple_binding(s0)?;
            if tmp == iv || !is_iv_plus_one(tmp_rhs, &iv) {
                return None;
            }
            let (a, sub, st, w) = match_linear_accum_update(s1, &iv, &bound)?;
            if a == tmp {
                return None;
            }
            let Stmt::ExprStmt(Expr::Assign(lhs, rhs)) = s2 else {
                return None;
            };
            if !matches!(lhs.as_ref(), Expr::Ident(id) if id == &iv)
                || !matches!(rhs.as_ref(), Expr::Ident(id) if id == tmp)
            {
                return None;
            }
            (a, sub, st, w, Some(tmp.to_owned()))
        }
        _ => return None,
    };

    if let Some(ref tmp) = dead_tmp {
        if !declared_locals.contains(tmp) {
            return None;
        }
        let u = usage.get(tmp)?;
        if u.in_closure
            || u.shadowed
            || count_ident_reads_stmts(std::slice::from_ref(stmt), tmp) != u.reads
        {
            return None;
        }
    }
    if let Some(ref f) = flag {
        if f == &iv || f == &accum || expr_reads_ident(&bound, f) {
            return None;
        }
    }
    Some(LinearCountLoop {
        iv,
        bound,
        flag,
        accum,
        is_sub,
        step,
        wrap,
        dead_tmp,
    })
}

fn fold_linear_loops_in_block(
    block: &mut Vec<Stmt>,
    nonneg: &mut HashSet<String>,
    usage: &HashMap<String, LocalRwUsage>,
    declared_locals: &HashSet<String>,
    changed: &mut bool,
) {
    let mut i = 0usize;
    while i < block.len() {
        if let Some(parsed) = parse_linear_counting_loop(&block[i], nonneg, usage, declared_locals)
        {
            let diff = Expr::Binary(
                BinOp::Sub,
                Box::new(parsed.bound.clone()),
                Box::new(jsast::id(&parsed.iv)),
            );
            let delta = if parsed.step == 1 {
                diff
            } else if matches!(
                parsed.wrap,
                LinearAccumWrap::Signed32 | LinearAccumWrap::Unsigned32
            ) {
                jsast::method_call(
                    jsast::id("Math"),
                    "imul",
                    vec![
                        Expr::Binary(BinOp::BitOr, Box::new(diff), Box::new(Expr::Num(0.0))),
                        Expr::Num(f64::from(parsed.step)),
                    ],
                )
            } else {
                Expr::Binary(
                    BinOp::Mul,
                    Box::new(diff),
                    Box::new(Expr::Num(f64::from(parsed.step))),
                )
            };
            let op = if parsed.is_sub {
                BinOp::Sub
            } else {
                BinOp::Add
            };
            let raw_new = Expr::Binary(op, Box::new(jsast::id(&parsed.accum)), Box::new(delta));
            let new_accum = match parsed.wrap {
                LinearAccumWrap::None => raw_new,
                LinearAccumWrap::Signed32 => {
                    Expr::Binary(BinOp::BitOr, Box::new(raw_new), Box::new(Expr::Num(0.0)))
                }
                LinearAccumWrap::Unsigned32 => {
                    Expr::Binary(BinOp::UShr, Box::new(raw_new), Box::new(Expr::Num(0.0)))
                }
            };
            let fast_body = vec![
                jsast::assign_stmt(jsast::id(&parsed.accum), new_accum),
                jsast::assign_stmt(jsast::id(&parsed.iv), parsed.bound.clone()),
            ];
            let orig_loop = block[i].clone();
            let guard_cond = Expr::Binary(
                BinOp::Lt,
                Box::new(jsast::id(&parsed.iv)),
                Box::new(parsed.bound),
            );
            let then_body = match parsed.wrap {
                LinearAccumWrap::Signed32 | LinearAccumWrap::Unsigned32 => fast_body,
                LinearAccumWrap::None => {
                    // For `f64` accumulators: `(p | 0) === p` guarantees `p` is an exact i32
                    // integer, and `step * (e - o) <= 65536 * 2^32 = 2^48 << 2^53`, so every
                    // intermediate step is exact with zero IEEE-754 rounding.
                    let int_check = Expr::Binary(
                        BinOp::StrictEq,
                        Box::new(Expr::Binary(
                            BinOp::BitOr,
                            Box::new(jsast::id(&parsed.accum)),
                            Box::new(Expr::Num(0.0)),
                        )),
                        Box::new(jsast::id(&parsed.accum)),
                    );
                    vec![Stmt::If(int_check, fast_body, Some(vec![orig_loop]))]
                }
            };
            let mut repl = vec![Stmt::If(guard_cond, then_body, None)];
            if let Some(flag) = parsed.flag {
                repl.push(jsast::assign_stmt(jsast::id(flag), Expr::Bool(false)));
            }
            let n_repl = repl.len();
            block.splice(i..=i, repl);
            nonneg.remove(&parsed.accum);
            if let Some(tmp) = parsed.dead_tmp {
                nonneg.remove(&tmp);
            }
            *changed = true;
            i += n_repl;
            continue;
        }

        // Update `nonneg` and recurse into nested blocks.
        match &mut block[i] {
            Stmt::ExprStmt(Expr::Assign(lhs, rhs)) => {
                if let Expr::Ident(id) = lhs.as_ref() {
                    if is_nonneg_int_expr_basic(rhs, nonneg) {
                        nonneg.insert(id.clone());
                    } else {
                        nonneg.remove(id);
                    }
                }
            }
            Stmt::Let(id, init) => {
                if init
                    .as_ref()
                    .is_some_and(|e| is_nonneg_int_expr_basic(e, nonneg))
                {
                    nonneg.insert(id.clone());
                } else {
                    nonneg.remove(id);
                }
            }
            Stmt::Const(id, rhs) => {
                if is_nonneg_int_expr_basic(rhs, nonneg) {
                    nonneg.insert(id.clone());
                } else {
                    nonneg.remove(id);
                }
            }
            Stmt::Lets(decls) => {
                for (id, init) in decls {
                    if init
                        .as_ref()
                        .is_some_and(|e| is_nonneg_int_expr_basic(e, nonneg))
                    {
                        nonneg.insert(id.clone());
                    } else {
                        nonneg.remove(id);
                    }
                }
            }
            Stmt::If(_, then_b, else_b) => {
                let mut w = HashSet::new();
                collect_written_idents_stmts_with(then_b, &mut w, WriteScanMode::NON_DIVERGING);
                let mut t_nn = nonneg.clone();
                fold_linear_loops_in_block(then_b, &mut t_nn, usage, declared_locals, changed);
                if let Some(eb) = else_b {
                    collect_written_idents_stmts_with(eb, &mut w, WriteScanMode::NON_DIVERGING);
                    let mut e_nn = nonneg.clone();
                    fold_linear_loops_in_block(eb, &mut e_nn, usage, declared_locals, changed);
                }
                for id in w {
                    nonneg.remove(&id);
                }
            }
            Stmt::Block(b) => {
                fold_linear_loops_in_block(b, nonneg, usage, declared_locals, changed);
            }
            Stmt::Labeled(_, inner) => match inner.as_mut() {
                Stmt::Block(b) => {
                    let mut b_nn = nonneg.clone();
                    fold_linear_loops_in_block(b, &mut b_nn, usage, declared_locals, changed);
                    let mut w = HashSet::new();
                    collect_written_idents_stmts_with(b, &mut w, WriteScanMode::ALL);
                    for id in w {
                        nonneg.remove(&id);
                    }
                }
                Stmt::LoopForever(_, b) | Stmt::While(_, b) => {
                    let mut w = HashSet::new();
                    collect_written_idents_stmts_with(b, &mut w, WriteScanMode::NON_DIVERGING);
                    let mut preserve = HashSet::new();
                    for id in &w {
                        if nonneg.contains(id)
                            && (all_iv_writes_are_plus_one(b, id)
                                || all_writes_are_nonneg_basic(b, id, nonneg))
                        {
                            preserve.insert(id.clone());
                        }
                    }
                    for id in w {
                        if !preserve.contains(&id) {
                            nonneg.remove(&id);
                        }
                    }
                    let mut inner_nn = nonneg.clone();
                    fold_linear_loops_in_block(b, &mut inner_nn, usage, declared_locals, changed);
                }
                _ => {}
            },
            Stmt::LoopForever(_, b) | Stmt::While(_, b) => {
                let mut w = HashSet::new();
                collect_written_idents_stmts_with(b, &mut w, WriteScanMode::NON_DIVERGING);
                let mut preserve = HashSet::new();
                for id in &w {
                    if nonneg.contains(id)
                        && (all_iv_writes_are_plus_one(b, id)
                            || all_writes_are_nonneg_basic(b, id, nonneg))
                    {
                        preserve.insert(id.clone());
                    }
                }
                for id in w {
                    if !preserve.contains(&id) {
                        nonneg.remove(&id);
                    }
                }
                let mut inner_nn = nonneg.clone();
                fold_linear_loops_in_block(b, &mut inner_nn, usage, declared_locals, changed);
            }
            Stmt::Switch(_, cases) => {
                let mut w = HashSet::new();
                for c in cases {
                    collect_written_idents_stmts_with(
                        &c.body,
                        &mut w,
                        WriteScanMode::NON_DIVERGING,
                    );
                    let mut c_nn = nonneg.clone();
                    fold_linear_loops_in_block(
                        &mut c.body,
                        &mut c_nn,
                        usage,
                        declared_locals,
                        changed,
                    );
                }
                for id in w {
                    nonneg.remove(&id);
                }
            }
            other => {
                let mut w = HashSet::new();
                collect_written_idents_stmts_with(
                    std::slice::from_ref(other),
                    &mut w,
                    WriteScanMode::NON_DIVERGING,
                );
                for id in w {
                    nonneg.remove(&id);
                }
            }
        }
        i += 1;
    }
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

/// Matches `iv < C_end`, `(C_end - iv >>> 0) > 0`, `0 < (C_end - iv >>> 0)`,
/// `(C_end - iv >>> 0) !== 0`, or `0 !== (C_end - iv >>> 0)` with `C_end > 0`.
fn match_const_upper_bound(cond: &Expr) -> Option<(String, u32)> {
    match cond {
        Expr::Binary(BinOp::Lt, l, r) => {
            if let Expr::Ident(iv) = l.as_ref() {
                return Some((iv.clone(), exact_u32(r)?));
            }
            if is_zero_num(l) {
                let (c_end, iv) = unwrap_const_minus_iv_u32(r)?;
                return Some((iv, c_end));
            }
            None
        }
        Expr::Binary(BinOp::Gt, l, r) if is_zero_num(r) => {
            let (c_end, iv) = unwrap_const_minus_iv_u32(l)?;
            Some((iv, c_end))
        }
        Expr::Binary(BinOp::StrictNe, l, r) => {
            if is_zero_num(r) {
                let (c_end, iv) = unwrap_const_minus_iv_u32(l)?;
                Some((iv, c_end))
            } else if is_zero_num(l) {
                let (c_end, iv) = unwrap_const_minus_iv_u32(r)?;
                Some((iv, c_end))
            } else {
                None
            }
        }
        _ => None,
    }
}

fn unwrap_const_minus_iv_u32(expr: &Expr) -> Option<(u32, String)> {
    let Expr::Binary(BinOp::UShr, l, r) = expr else {
        return None;
    };
    if exact_u32(r) != Some(0) {
        return None;
    }
    let Expr::Binary(BinOp::Sub, sl, sr) = l.as_ref() else {
        return None;
    };
    let c_end = exact_u32(sl)?;
    let Expr::Ident(iv) = sr.as_ref() else {
        return None;
    };
    (c_end > 0).then_some((c_end, iv.clone()))
}

fn parse_small_const_loop(stmts: &[Stmt], loop_idx: usize) -> Option<ParsedConstLoop> {
    let (iv, flag, c_end, then_body, exit_stmts) = match &stmts[loop_idx] {
        Stmt::While(cond, body) => {
            let (iv, c_end) = match_const_upper_bound(cond)?;
            (iv, None, c_end, body.clone(), Vec::new())
        }
        Stmt::LoopForever(None, loop_body) => {
            // Form A: `[if (iv < C_end | (C_end - iv >>> 0) > 0) { ... } else { exit...; break|return }]`
            // Form B: `[flag = iv < C_end; if (flag) { ... } else { exit...; break|return }]`
            // Form C: `[if (!(iv < C_end) | iv >= C_end) { exit...; break|return }, body...]`
            let (iv, flag, c_end, then_b, else_b): (String, Option<String>, u32, &[Stmt], &[Stmt]) =
                match loop_body.as_slice() {
                    [Stmt::If(cond, then_b, Some(else_b))] => {
                        let (iv, c_end) = match_const_upper_bound(cond)?;
                        (iv, None, c_end, then_b.as_slice(), else_b.as_slice())
                    }
                    [Stmt::ExprStmt(Expr::Assign(flag_lhs, flag_rhs)), Stmt::If(Expr::Ident(flag_use), then_b, Some(else_b))] =>
                    {
                        let Expr::Ident(flag_name) = flag_lhs.as_ref() else {
                            return None;
                        };
                        if flag_name != flag_use {
                            return None;
                        }
                        let (iv, c_end) = match_const_upper_bound(flag_rhs)?;
                        (
                            iv,
                            Some(flag_name.clone()),
                            c_end,
                            then_b.as_slice(),
                            else_b.as_slice(),
                        )
                    }
                    [Stmt::If(exit_cond, exit_b, None), rest @ ..] if !rest.is_empty() => {
                        let cont = invert_comparison_for_exit(exit_cond)?;
                        let (iv, c_end) = match_const_upper_bound(&cont)?;
                        (iv, None, c_end, rest, exit_b.as_slice())
                    }
                    _ => return None,
                };
            let exit = match else_b.last() {
                Some(Stmt::Break(None)) => {
                    let prefix = &else_b[..else_b.len() - 1];
                    if stmts_have_control_flow(prefix) || stmts_have_non_panic_call(prefix) {
                        return None;
                    }
                    prefix.to_vec()
                }
                Some(Stmt::Return(_)) => {
                    let prefix = &else_b[..else_b.len() - 1];
                    if stmts_have_control_flow(prefix) || stmts_have_non_panic_call(else_b) {
                        return None;
                    }
                    else_b.to_vec()
                }
                _ => return None,
            };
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

    // Match either:
    // 1. Top-of-body post-increment (`old = iv; iv = old + 1 >>> 0; rest...`) where `iv` is not
    //    read/written in `rest`, OR
    // 2. Bottom-of-body increment (`...; iv = iv + 1 >>> 0` or `next = iv + 1; ...; iv = next`).
    let mut iter_body = then_body;
    let top_post_inc = if iter_body.len() >= 2 {
        match (&iter_body[0], &iter_body[1]) {
            (Stmt::ExprStmt(Expr::Assign(l0, r0)), Stmt::ExprStmt(Expr::Assign(l1, r1))) => {
                if let (Expr::Ident(old_var), Expr::Ident(r0_id), Expr::Ident(l1_id)) =
                    (l0.as_ref(), r0.as_ref(), l1.as_ref())
                {
                    old_var != &iv
                        && r0_id == &iv
                        && l1_id == &iv
                        && (is_iv_plus_one(r1, old_var) || is_iv_plus_one(r1, &iv))
                        && !stmts_read_ident(&iter_body[2..], &iv)
                } else {
                    false
                }
            }
            _ => false,
        }
    } else {
        false
    };
    if top_post_inc {
        // Remove `iv = old + 1 >>> 0`; `old = iv` stays and substitutes `iv -> k`.
        iter_body.remove(1);
    } else {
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
            collect_written_idents_stmts_with(
                &iter_body[1..],
                &mut rest_written,
                WriteScanMode::ALL,
            );
            if rest_written.contains(next_var) {
                return None;
            }
            let next_read_in_body = stmts_read_ident(&iter_body[1..], next_var);
            let next_read_after = stmts_read_ident(&exit_stmts, next_var)
                || stmts_read_ident(&stmts[loop_idx + 1..], next_var);
            if !next_read_in_body && !next_read_after {
                iter_body.remove(0);
            }
        } else {
            return None;
        }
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

fn match_iv_eq_const(cond: &Expr, want_eq: bool) -> Option<(String, u32)> {
    let expected = if want_eq {
        BinOp::StrictEq
    } else {
        BinOp::StrictNe
    };
    let Expr::Binary(op, l, r) = cond else {
        return None;
    };
    if *op != expected {
        return None;
    }
    match (l.as_ref(), r.as_ref()) {
        (Expr::Ident(iv), other) | (other, Expr::Ident(iv)) => {
            let c = exact_u32(other)?;
            (c <= 0x7fff_ffff).then_some((iv.clone(), c))
        }
        _ => None,
    }
}

fn try_smi_ize_eq_exit_loop(stmts: &mut [Stmt], idx: usize) -> bool {
    let Some((iv, cap, is_else_body)) = (match &stmts[idx] {
        Stmt::LoopForever(lbl, body) => match body.as_slice() {
            [Stmt::If(c, then_b, Some(else_b))]
                if stmts_definitely_exit_loop(then_b, lbl.as_deref()) =>
            {
                match_iv_eq_const(c, true).map(|(iv, cap)| (iv, cap, true))
            }
            [Stmt::If(c, then_b, Some(else_b))]
                if stmts_definitely_exit_loop(else_b, lbl.as_deref()) =>
            {
                match_iv_eq_const(c, false).map(|(iv, cap)| (iv, cap, false))
            }
            _ => None,
        },
        _ => None,
    }) else {
        return false;
    };
    let Some(c_start) = find_prior_const_init(stmts, idx, &iv) else {
        return false;
    };
    if c_start >= cap {
        return false;
    }
    let Stmt::LoopForever(_, loop_body) = &mut stmts[idx] else {
        return false;
    };
    let Some(Stmt::If(_, then_b, Some(else_b))) = loop_body.first_mut() else {
        return false;
    };
    let body_mut = if is_else_body { else_b } else { then_b };
    if max_step_writes_per_iter(body_mut, &iv, 1) != Some(1) {
        return false;
    }
    let mut updated = false;
    rewrite_iv_steps_in_body(body_mut, &iv, 1, &mut updated);
    true
}

fn try_smi_ize_loop(stmts: &mut [Stmt], idx: usize, env: &SmiEnv) {
    if try_smi_ize_eq_exit_loop(stmts, idx) {
        return;
    }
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
/// is already a non-negative integer, optionally seeding `local_ok` with a precomputed `var + 1`
/// temporary name (e.g. `r = i + 1 | 0` in a `ByteStr` outer loop).
fn all_writes_preserve_nonneg(stmts: &[Stmt], var: &str, env: &MemchrEnv) -> bool {
    all_writes_preserve_nonneg_with_seed(stmts, var, env, None)
}

fn all_writes_preserve_nonneg_with_seed(
    stmts: &[Stmt],
    var: &str,
    env: &MemchrEnv,
    seed_ok: Option<&str>,
) -> bool {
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
    if let Some(s) = seed_ok {
        local_ok.insert(s.to_owned());
    }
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
            // Try rewriting this loop itself as `indexOf` (inner scan OR outer-loop fast-forward).
            if let Some(rewritten) = try_rewrite_memchr_loop(stmts, i, &pre_env, ctx, is_top_level)
                .or_else(|| try_rewrite_outer_memchr_loop(stmts, i, &pre_env, ctx, is_top_level))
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

/// Replaces `scan_body` inside a cloned loop matching `parse_memchr_header` with `new_scan_body`,
/// preserving the loop header, flag assignment, and exit/else branch verbatim.
fn replace_memchr_loop_scan_body(loop_stmt: &Stmt, new_scan_body: Vec<Stmt>) -> Option<Stmt> {
    let mut cloned = loop_stmt.clone();
    match &mut cloned {
        Stmt::While(_, body) => {
            *body = new_scan_body;
            Some(cloned)
        }
        Stmt::LoopForever(lbl, body) => {
            let lbl_ref = lbl.as_deref();
            match body.as_mut_slice() {
                [Stmt::If(cond, then_b, Some(else_b))] => {
                    if match_lt_iv_bound(cond).is_some()
                        && stmts_definitely_exit_loop(else_b, lbl_ref)
                    {
                        *then_b = new_scan_body;
                        Some(cloned)
                    } else if invert_comparison_for_exit(cond)
                        .and_then(|inv| match_lt_iv_bound(&inv))
                        .is_some()
                        && stmts_definitely_exit_loop(then_b, lbl_ref)
                    {
                        *else_b = new_scan_body;
                        Some(cloned)
                    } else {
                        None
                    }
                }
                [Stmt::ExprStmt(Expr::Assign(_, _)), Stmt::If(_, then_b, Some(_))] => {
                    *then_b = new_scan_body;
                    Some(cloned)
                }
                [Stmt::If(_, _, None), rest @ ..] if !rest.is_empty() => {
                    body.truncate(1);
                    body.extend(new_scan_body);
                    Some(cloned)
                }
                _ => None,
            }
        }
        _ => None,
    }
}

/// Outer-loop `memchr` -> `String.prototype.indexOf` / `Uint8Array.prototype.indexOf` fast-forward
/// (`diff` line-splitting loop `$aa`):
///
/// ```js
/// for (;;) {
///   z = i < y;
///   if (z) {
///     r = i + 1 | 0;
///     if (q.charCodeAt(i) !== 10) { i = r; }
///     else { FOUND_BODY }
///   } else { EXIT_BODY }
/// }
/// ```
///
/// Rewrites `scan_body` inside the loop to jump straight to the next match via `indexOf`, setting
/// `i = y; continue;` on miss so the existing loop header cleanly executes `EXIT_BODY` once.
fn try_rewrite_outer_memchr_loop(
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
    if cond_ne_check.is_some() {
        return None;
    }

    let iv_nonneg =
        env.nonneg_ints.contains(&iv) || find_prior_const_init(stmts, loop_idx, &iv).is_some();
    if !iv_nonneg || !is_memchr_nonneg_int_expr(&bound, env) {
        return None;
    }

    let mut declared_inside_loop = HashSet::new();
    collect_inner_block_decls(
        std::slice::from_ref(loop_stmt),
        false,
        &mut declared_inside_loop,
    );

    let mut dead_temps: Vec<String> = Vec::new();
    let mut scan_written: HashSet<String> = HashSet::new();
    scan_written.insert(iv.clone());
    if let Some(ref f) = flag {
        scan_written.insert(f.clone());
    }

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

    let (target, found_body, step_tmp): (MemchrTarget, &[Stmt], Option<String>) = match rest {
        [Stmt::If(cond, then_b, Some(else_b))] => {
            let rcond = resolve_cond(cond, cmp_ref);
            if let Some(tgt) =
                match_memchr_cmp(rcond, false, &iv, byte_ref, &scan_written, env, ctx)
            {
                let stmp = match_step_one_stmt(then_b, &iv, pre_next_name, loop_label)?;
                (tgt, else_b.as_slice(), stmp)
            } else {
                let tgt = match_memchr_cmp(rcond, true, &iv, byte_ref, &scan_written, env, ctx)?;
                let stmp = match_step_one_stmt(else_b, &iv, pre_next_name, loop_label)?;
                (tgt, then_b.as_slice(), stmp)
            }
        }
        [Stmt::If(cond, cont_b, None), found_tail @ ..]
            if !found_tail.is_empty()
                && cont_b
                    .last()
                    .is_some_and(|l| is_matching_continue(l, loop_label)) =>
        {
            let stmp = match_step_one_stmt(cont_b, &iv, pre_next_name, loop_label)?;
            let tgt = match_memchr_cmp(
                resolve_cond(cond, cmp_ref),
                false,
                &iv,
                byte_ref,
                &scan_written,
                env,
                ctx,
            )?;
            (tgt, found_tail, stmp)
        }
        _ => return None,
    };

    if found_body.is_empty() {
        return None;
    }
    if let Some(t) = step_tmp {
        dead_temps.push(t);
    }

    // Collect every variable written in `found_body` to prove `bound`, `recv`, `off`, `needle`
    // remain invariant across outer-loop iterations.
    let mut all_written = scan_written;
    collect_written_idents_stmts_with(found_body, &mut all_written, WriteScanMode::ALL);
    if !is_valid_memchr_bound(&bound, &iv, &all_written) {
        return None;
    }
    let (is_byte_str, recv, off, needle) = match target {
        MemchrTarget::ByteStr { recv, off, needle } => (true, recv, off, needle),
        MemchrTarget::Uint8Arr { recv, off, needle } => (false, recv, off, needle),
    };
    if expr_mentions_any_local_ident(&recv, &all_written)
        || expr_mentions_any_local_ident(&needle, &all_written)
        || off
            .as_ref()
            .is_some_and(|o| expr_mentions_any_local_ident(o, &all_written))
    {
        return None;
    }
    // For `Uint8Array`, disallow element mutations or calls in `found_body` that could mutate `recv`.
    if !is_byte_str && (stmts_have_index_write(found_body) || stmts_have_non_panic_call(found_body))
    {
        return None;
    }

    // Prove every write to `iv` in `found_body` preserves non-negative integer invariant.
    let seed_ok = pre_next.as_ref().and_then(|(n, rhs)| {
        let is_nonneg_step = matches!(rhs, Expr::Binary(BinOp::UShr, _, _))
            || (is_byte_str && is_iv_plus_one(rhs, &iv));
        is_nonneg_step.then_some(n.as_str())
    });
    if !all_writes_preserve_nonneg_with_seed(found_body, &iv, env, seed_ok) {
        return None;
    }

    if let Some((ref bname, _)) = byte_binding {
        if stmts_read_ident(found_body, bname) || stmts_read_ident(&miss_stmts, bname) {
            return None;
        }
    }
    if let Some((ref cname, _)) = cmp_binding {
        if stmts_read_ident(found_body, cname) || stmts_read_ident(&miss_stmts, cname) {
            return None;
        }
    }
    let pre_next_for_hit = if let Some((nname, mut nrhs)) = pre_next {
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
        // For `ByteStr`, `indexOf` result is strictly `< 2^29`, so `i + 1 >>> 0` is exact as `| 0`.
        if is_byte_str {
            if let Expr::Binary(op, _, r) = &mut nrhs {
                if *op == BinOp::UShr && exact_u32(r) == Some(0) {
                    *op = BinOp::BitOr;
                }
            }
        }
        stmts_read_ident(found_body, &nname).then_some((nname, nrhs))
    } else {
        None
    };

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

    let idx_tmp = ctx.fresh_idx_name();
    let start_expr = match &off {
        Some(o) => jsast::binary(BinOp::Add, o.clone(), jsast::id(&iv)),
        None => jsast::id(&iv),
    };
    let limit_expr = match &off {
        Some(o) => jsast::binary(BinOp::Add, o.clone(), bound.clone()),
        None => bound.clone(),
    };
    let hit_iv_expr = match &off {
        Some(o) => jsast::binary(BinOp::Sub, jsast::id(&idx_tmp), o.clone()),
        None => jsast::id(&idx_tmp),
    };
    let miss_cond = jsast::binary(
        BinOp::Or,
        jsast::binary(BinOp::StrictEq, jsast::id(&idx_tmp), Expr::Num(-1.0)),
        jsast::binary(BinOp::Ge, jsast::id(&idx_tmp), limit_expr),
    );
    let cont_stmt = Stmt::Continue(loop_label.map(str::to_owned));

    let mut new_scan = Vec::with_capacity(found_body.len() + 4);
    new_scan.push(Stmt::Const(
        idx_tmp,
        jsast::method_call(recv, "indexOf", vec![needle, start_expr]),
    ));
    new_scan.push(Stmt::If(
        miss_cond,
        vec![jsast::assign_stmt(jsast::id(&iv), bound), cont_stmt],
        None,
    ));
    new_scan.push(jsast::assign_stmt(jsast::id(&iv), hit_iv_expr));
    if let Some((nname, nrhs)) = pre_next_for_hit {
        new_scan.push(jsast::assign_stmt(jsast::id(nname), nrhs));
    }
    new_scan.extend(found_body.iter().cloned());

    replace_memchr_loop_scan_body(loop_stmt, new_scan)
}

#[cfg(test)]
mod v6_2d_tests {
    use super::*;
    use crate::lower::js::function::{with_lowering_facts, LoweringFacts};

    fn render_fn(name: &str, params: &[&str], body: &[Stmt]) -> String {
        let decl = jsast::function(
            name,
            params.iter().map(|p| (*p).to_owned()).collect(),
            body.to_vec(),
        );
        jsast::stmt_to_string(&decl)
    }

    fn run_node_check(script: &str) {
        let out = std::process::Command::new("node")
            .arg("-e")
            .arg(script)
            .output()
            .expect("node must execute");
        assert!(
            out.status.success(),
            "node verification failed:\nstdout: {}\nstderr: {}\nscript:\n{script}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
    }

    #[test]
    fn diff_outer_memchr_loop_rewrites_to_index_of_and_matches_in_node() {
        // Exact `diff.mjs :: $aa` outer-loop scan shape.
        let mut body = vec![
            jsast::lets(vec![
                ("y".into(), None),
                ("k".into(), None),
                ("i".into(), None),
                ("z".into(), None),
                ("r".into(), None),
                ("h".into(), Some(jsast::array(Vec::new()))),
            ]),
            jsast::assign_stmt(jsast::id("y"), jsast::member(jsast::id("q"), "length")),
            jsast::assign_stmt(jsast::id("k"), jsast::num(0.0)),
            jsast::assign_stmt(jsast::id("i"), jsast::num(0.0)),
            Stmt::LoopForever(
                None,
                vec![
                    jsast::assign_stmt(
                        jsast::id("z"),
                        jsast::binary(BinOp::Lt, jsast::id("i"), jsast::id("y")),
                    ),
                    Stmt::If(
                        jsast::id("z"),
                        vec![
                            jsast::assign_stmt(
                                jsast::id("r"),
                                jsast::binary(
                                    BinOp::UShr,
                                    jsast::binary(BinOp::Add, jsast::id("i"), jsast::num(1.0)),
                                    jsast::num(0.0),
                                ),
                            ),
                            Stmt::If(
                                jsast::binary(
                                    BinOp::StrictNe,
                                    jsast::method_call(
                                        jsast::id("q"),
                                        "charCodeAt",
                                        vec![jsast::id("i")],
                                    ),
                                    jsast::num(10.0),
                                ),
                                vec![jsast::assign_stmt(jsast::id("i"), jsast::id("r"))],
                                vec![
                                    Stmt::ExprStmt(jsast::method_call(
                                        jsast::id("h"),
                                        "push",
                                        vec![jsast::method_call(
                                            jsast::id("q"),
                                            "slice",
                                            vec![jsast::id("k"), jsast::id("r")],
                                        )],
                                    )),
                                    jsast::assign_stmt(jsast::id("k"), jsast::id("r")),
                                    jsast::assign_stmt(jsast::id("i"), jsast::id("r")),
                                ]
                                .into(),
                            ),
                        ],
                        Some(vec![
                            Stmt::If(
                                jsast::binary(BinOp::Lt, jsast::id("k"), jsast::id("y")),
                                vec![Stmt::ExprStmt(jsast::method_call(
                                    jsast::id("h"),
                                    "push",
                                    vec![jsast::method_call(
                                        jsast::id("q"),
                                        "slice",
                                        vec![jsast::id("k"), jsast::id("y")],
                                    )],
                                ))],
                                None,
                            ),
                            Stmt::Return(Some(jsast::id("h"))),
                        ]),
                    ),
                ],
            ),
        ];

        let orig_js = render_fn("orig", &["q"], &body);
        smi_ize_counted_loop_steps(&mut body);
        let opt_js = render_fn("opt", &["q"], &body);

        assert!(
            opt_js.contains("q.indexOf(\"\\n\", i)"),
            "expected outer memchr fast-forward to indexOf:\n{opt_js}"
        );
        assert!(
            !opt_js.contains("charCodeAt"),
            "charCodeAt loop should be replaced by indexOf:\n{opt_js}"
        );

        let script = format!(
            "{orig_js}\n{opt_js}\n\
            for (const s of ['', 'abc', '\\n', '\\n\\n', 'a\\nb', 'a\\nb\\n', '\\na\\nb\\nc', 'hello world\\nfoo\\n\\nbar']) {{\n\
              const a = JSON.stringify(orig(s)), b = JSON.stringify(opt(s));\n\
              if (a !== b) throw new Error('mismatch on ' + JSON.stringify(s) + ': ' + a + ' vs ' + b);\n\
            }}"
        );
        run_node_check(&script);
    }

    #[test]
    #[allow(
        clippy::too_many_lines,
        reason = "explicit JS AST fixture for big-js normalize function"
    )]
    fn big_js_normalize_owned_param_copy_within_and_linear_counting_loop_fold() {
        // Exact `big-js.mjs :: $h` (`normalize`) shape:
        // 1. Linear counting loop `p = b; o = d; for (;;) { z = o < e; if (z) { A = o + 1 >>> 0; p = p - 1; o = A } else break }`
        // 2. Dead owned-param `NativeVec<u8>` subrange `e..g` slice copy reused in-place via `copyWithin`.
        let copy_loop = Stmt::If(
            jsast::binary(BinOp::Gt, jsast::id("f"), jsast::num(0.0)),
            vec![
                jsast::assign_stmt(
                    jsast::id("n"),
                    jsast::object_of(vec![
                        (rcgjs_object::ptr::BUF, jsast::member(jsast::id("r"), "buf")),
                        (rcgjs_object::ptr::OFF, jsast::num(0.0)),
                    ]),
                ),
                Stmt::If(
                    jsast::binary(BinOp::Gt, jsast::id("f"), jsast::num(0.0)),
                    vec![Stmt::ExprStmt(jsast::rt_call(
                        "copy_nonoverlapping",
                        vec![jsast::id("n"), jsast::id("l"), jsast::id("f")],
                    ))],
                    None,
                ),
                jsast::assign_stmt(jsast::member(jsast::id("r"), "len"), jsast::id("f")),
            ],
            None,
        );

        let mut body = vec![
            jsast::lets(vec![
                ("e".into(), None),
                ("g".into(), None),
                ("p".into(), None),
                ("o".into(), None),
                ("z".into(), None),
                ("A".into(), None),
                ("h".into(), None),
                ("B".into(), None),
                ("l".into(), None),
                ("f".into(), None),
                ("r".into(), None),
                ("n".into(), None),
                ("t".into(), None),
            ]),
            jsast::assign_stmt(jsast::id("e"), jsast::id("d")),
            Stmt::LoopForever(
                None,
                vec![Stmt::If(
                    jsast::binary(
                        BinOp::Lt,
                        jsast::id("e"),
                        jsast::member(jsast::id("c"), "len"),
                    ),
                    vec![Stmt::If(
                        jsast::binary(
                            BinOp::StrictEq,
                            Expr::Index(
                                Box::new(jsast::member(jsast::id("c"), "buf")),
                                Box::new(jsast::id("e")),
                            ),
                            jsast::num(0.0),
                        ),
                        vec![jsast::assign_stmt(
                            jsast::id("e"),
                            jsast::binary(
                                BinOp::UShr,
                                jsast::binary(BinOp::Add, jsast::id("e"), jsast::num(1.0)),
                                jsast::num(0.0),
                            ),
                        )],
                        Some(vec![Stmt::Break(None)]),
                    )],
                    Some(vec![Stmt::Break(None)]),
                )],
            ),
            Stmt::Labeled(
                "a".into(),
                Box::new(Stmt::Block(vec![
                    jsast::assign_stmt(jsast::id("g"), jsast::member(jsast::id("c"), "len")),
                    Stmt::LoopForever(
                        None,
                        vec![Stmt::If(
                            jsast::binary(BinOp::Gt, jsast::id("g"), jsast::id("e")),
                            vec![Stmt::If(
                                jsast::binary(
                                    BinOp::StrictEq,
                                    Expr::Index(
                                        Box::new(jsast::member(jsast::id("c"), "buf")),
                                        Box::new(jsast::binary(
                                            BinOp::UShr,
                                            jsast::binary(
                                                BinOp::Sub,
                                                jsast::id("g"),
                                                jsast::num(1.0),
                                            ),
                                            jsast::num(0.0),
                                        )),
                                    ),
                                    jsast::num(0.0),
                                ),
                                vec![jsast::assign_stmt(
                                    jsast::id("g"),
                                    jsast::binary(
                                        BinOp::UShr,
                                        jsast::binary(BinOp::Sub, jsast::id("g"), jsast::num(1.0)),
                                        jsast::num(0.0),
                                    ),
                                )],
                                Some(vec![Stmt::Break(None)]),
                            )],
                            Some(vec![Stmt::Break(None)]),
                        )],
                    ),
                    jsast::assign_stmt(jsast::id("p"), jsast::id("b")),
                    jsast::assign_stmt(jsast::id("o"), jsast::id("d")),
                    Stmt::LoopForever(
                        None,
                        vec![
                            jsast::assign_stmt(
                                jsast::id("z"),
                                jsast::binary(BinOp::Lt, jsast::id("o"), jsast::id("e")),
                            ),
                            Stmt::If(
                                jsast::id("z"),
                                vec![
                                    jsast::assign_stmt(
                                        jsast::id("A"),
                                        jsast::binary(
                                            BinOp::UShr,
                                            jsast::binary(
                                                BinOp::Add,
                                                jsast::id("o"),
                                                jsast::num(1.0),
                                            ),
                                            jsast::num(0.0),
                                        ),
                                    ),
                                    jsast::assign_stmt(
                                        jsast::id("p"),
                                        jsast::binary(BinOp::Sub, jsast::id("p"), jsast::num(1.0)),
                                    ),
                                    jsast::assign_stmt(jsast::id("o"), jsast::id("A")),
                                ],
                                Some(vec![Stmt::Break(None)]),
                            ),
                        ],
                    ),
                    jsast::assign_stmt(
                        jsast::id("h"),
                        jsast::object_of(vec![
                            (rcgjs_object::ptr::BUF, jsast::member(jsast::id("c"), "buf")),
                            (rcgjs_object::ptr::OFF, jsast::num(0.0)),
                            (rcgjs_object::ptr::LEN, jsast::member(jsast::id("c"), "len")),
                        ]),
                    ),
                    Stmt::If(
                        Expr::Unary(
                            UnOp::Not,
                            Box::new(jsast::binary(BinOp::Lt, jsast::id("g"), jsast::id("e"))),
                        ),
                        vec![
                            jsast::assign_stmt(
                                jsast::id("B"),
                                jsast::binary(
                                    BinOp::UShr,
                                    jsast::binary(BinOp::Sub, jsast::id("g"), jsast::id("e")),
                                    jsast::num(0.0),
                                ),
                            ),
                            Stmt::If(
                                jsast::binary(
                                    BinOp::Le,
                                    jsast::id("g"),
                                    jsast::member(jsast::id("h"), rcgjs_object::ptr::LEN),
                                ),
                                vec![
                                    jsast::assign_stmt(
                                        jsast::id("l"),
                                        jsast::rt_call(
                                            "sfp",
                                            vec![
                                                jsast::cond(
                                                    jsast::binary(
                                                        BinOp::StrictEq,
                                                        jsast::id("e"),
                                                        jsast::num(0.0),
                                                    ),
                                                    jsast::id("h"),
                                                    jsast::object_of(vec![
                                                        (
                                                            rcgjs_object::ptr::BUF,
                                                            jsast::member(
                                                                jsast::id("h"),
                                                                rcgjs_object::ptr::BUF,
                                                            ),
                                                        ),
                                                        (
                                                            rcgjs_object::ptr::OFF,
                                                            jsast::binary(
                                                                BinOp::Add,
                                                                jsast::member(
                                                                    jsast::id("h"),
                                                                    rcgjs_object::ptr::OFF,
                                                                ),
                                                                jsast::id("e"),
                                                            ),
                                                        ),
                                                    ]),
                                                ),
                                                jsast::id("B"),
                                            ],
                                        ),
                                    ),
                                    jsast::assign_stmt(
                                        jsast::id("f"),
                                        jsast::member(jsast::id("l"), rcgjs_object::ptr::LEN),
                                    ),
                                    jsast::assign_stmt(
                                        jsast::id("r"),
                                        jsast::rt_call(
                                            "nv_with_cap_u8",
                                            vec![jsast::id("f"), jsast::num(2147483647.0)],
                                        ),
                                    ),
                                    copy_loop,
                                    jsast::assign_stmt(
                                        jsast::id("t"),
                                        jsast::object_of(vec![
                                            ("sign", jsast::id("a")),
                                            ("exponent", jsast::id("p")),
                                            ("digits", jsast::id("r")),
                                        ]),
                                    ),
                                    Stmt::Break(Some("a".into())),
                                ],
                                None,
                            ),
                        ],
                        None,
                    ),
                    // Cold panic path referencing `h.$l` — unreachable from `break a;` above!
                    Stmt::Throw(jsast::member(jsast::id("h"), rcgjs_object::ptr::LEN)),
                ])),
            ),
            Stmt::Return(Some(jsast::id("t"))),
        ];

        let locals: HashSet<String> = [
            "e", "g", "p", "o", "z", "A", "h", "B", "l", "f", "r", "n", "t",
        ]
        .into_iter()
        .map(str::to_owned)
        .collect();

        let mut facts = LoweringFacts::default();
        facts.owned_ta_native_vec_params.insert("c".into(), "u8");
        facts.u32_int_params.insert("d".into());

        with_lowering_facts(facts, || {
            elide_dead_vec_self_slice_clones(&mut body, &locals);
            assert!(unroll_small_const_loops(&mut body));
        });

        let js = render_fn("norm", &["a", "b", "c", "d"], &body);
        assert!(
            !js.contains("nv_with_cap_u8"),
            "expected owned-param NativeVec self-slice to reuse `c` in place:\n{js}"
        );
        assert!(
            js.contains("c.buf.copyWithin(0, e, g)"),
            "expected in-place copyWithin(0, e, g):\n{js}"
        );
        assert!(
            js.contains("p = p - (e - o)"),
            "expected linear counting loop folded to p = p - (e - o):\n{js}"
        );
        assert!(
            js.contains("(p | 0) === p"),
            "f64 linear counting loop must guard IEEE-754 exactness with (p | 0) === p:\n{js}"
        );

        // Verify exact semantics in Node for both integer and fractional `b`, and `e === 0` / `e > 0`.
        let script = format!(
            "const __rt = {{ sfp: (p, l) => ({{ $b: p.$b, $o: p.$o, $l: l }}) }};\n\
            {js}\n\
            const r1 = norm(1, 5, {{ buf: new Uint8Array([0, 0, 3, 4, 0, 0]), len: 6 }}, 0);\n\
            if (r1.exponent !== 3 || r1.digits.len !== 2 || r1.digits.buf[0] !== 3 || r1.digits.buf[1] !== 4) throw new Error('r1: ' + JSON.stringify(r1));\n\
            const r2 = norm(1, 0.1, {{ buf: new Uint8Array([0, 0, 0, 7]), len: 4 }}, 0);\n\
            if (r2.exponent !== (((0.1 - 1) - 1) - 1) || r2.digits.len !== 1 || r2.digits.buf[0] !== 7) throw new Error('r2: ' + JSON.stringify(r2));"
        );
        run_node_check(&script);
    }

    #[test]
    fn sha256_countdown_tail_unrolls_and_keccak_eq_exit_smi_izes() {
        // 1. SHA-256 tail loop: `(_ = 0, aC = aD), Z = 0; for (;;) { if (8 - _ >>> 0 > 0) { as = _; _ = as + 1 >>> 0; a[Z] = a[Z] + aC[as] >>> 0; Z = Z + 1 >>> 0; } else return; }`
        let mut sha_body = vec![
            Stmt::ExprStmt(Expr::Seq(vec![
                Expr::Seq(vec![
                    jsast::assign(jsast::id("_"), jsast::num(0.0)),
                    jsast::assign(jsast::id("aC"), jsast::id("aD")),
                ]),
                jsast::assign(jsast::id("Z"), jsast::num(0.0)),
            ])),
            Stmt::LoopForever(
                None,
                vec![Stmt::If(
                    jsast::binary(
                        BinOp::Gt,
                        jsast::binary(
                            BinOp::UShr,
                            jsast::binary(BinOp::Sub, jsast::num(8.0), jsast::id("_")),
                            jsast::num(0.0),
                        ),
                        jsast::num(0.0),
                    ),
                    vec![
                        jsast::assign_stmt(jsast::id("as"), jsast::id("_")),
                        jsast::assign_stmt(
                            jsast::id("_"),
                            jsast::binary(
                                BinOp::UShr,
                                jsast::binary(BinOp::Add, jsast::id("as"), jsast::num(1.0)),
                                jsast::num(0.0),
                            ),
                        ),
                        jsast::assign_stmt(
                            Expr::Index(Box::new(jsast::id("a")), Box::new(jsast::id("as"))),
                            jsast::binary(
                                BinOp::UShr,
                                jsast::binary(
                                    BinOp::Add,
                                    Expr::Index(
                                        Box::new(jsast::id("a")),
                                        Box::new(jsast::id("as")),
                                    ),
                                    Expr::Index(
                                        Box::new(jsast::id("aC")),
                                        Box::new(jsast::id("as")),
                                    ),
                                ),
                                jsast::num(0.0),
                            ),
                        ),
                    ],
                    Some(vec![Stmt::Return(None)]),
                )],
            ),
        ];
        assert!(unroll_small_const_loops(&mut sha_body));
        let sha_js = render_fn("sha_tail", &["a", "aD"], &sha_body);
        assert!(
            !sha_js.contains("for (;;)"),
            "expected 8-iter countdown loop to unroll completely:\n{sha_js}"
        );
        assert!(
            sha_js.contains("as = 7;") && sha_js.contains("return;"),
            "expected all 8 iterations + trailing return:\n{sha_js}"
        );

        // 2. Keccak-f `if (l === 24) { return; } else { y = l + 1 >>> 0; ... l = y; }` Smi-izes `y`.
        let mut kec_body = vec![
            jsast::assign_stmt(jsast::id("l"), jsast::num(0.0)),
            Stmt::LoopForever(
                None,
                vec![Stmt::If(
                    jsast::binary(BinOp::StrictEq, jsast::id("l"), jsast::num(24.0)),
                    vec![Stmt::Return(None)],
                    Some(vec![
                        jsast::assign_stmt(
                            jsast::id("y"),
                            jsast::binary(
                                BinOp::UShr,
                                jsast::binary(BinOp::Add, jsast::id("l"), jsast::num(1.0)),
                                jsast::num(0.0),
                            ),
                        ),
                        jsast::assign_stmt(jsast::id("l"), jsast::id("y")),
                    ]),
                )],
            ),
        ];
        smi_ize_counted_loop_steps(&mut kec_body);
        let kec_js = render_fn("kec", &[], &kec_body);
        assert!(
            kec_js.contains("y = l + 1 | 0") && !kec_js.contains(">>> 0"),
            "expected `if (l === 24) return` step to Smi-ize:\n{kec_js}"
        );
    }
}
