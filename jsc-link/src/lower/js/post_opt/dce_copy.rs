//! Single-assign literal propagation, straight-line constant propagation, dominating `charCodeAt`
//! CSE, and spec-identical `Reflect.get(o, k)` fast-path + dominated object-guard CSE.

use std::collections::{HashMap, HashSet};

use rcgjs_object::jsast::{self, ArrowBody, BinOp, Expr, Stmt, UnOp, Visit, VisitMut};

use super::super::ast_util::{
    alloc_fresh_local, any_local_expr_in_stmts, any_local_stmt, collect_closure_captured,
    collect_written_idents_expr, collect_written_idents_stmt, collect_written_idents_stmts,
    count_ident_reads_expr, count_ident_reads_stmts, exact_i32, expr_has_side_effect,
    expr_mentions_ident, expr_writes_ident, is_pure_atom, num_expr_i32, rt_member,
    scan_local_rw_usage, stmt_may_exit_non_throw, stmts_definitely_diverge, subst_ident_stmts,
    tally_ident_reads_stmts, visit_local_blocks_mut, visit_local_writes_stmts, ClosureShadowMode,
    LocalWrite,
};
use super::fold::{fold_expr, fold_lvalue_expr, fold_stmt_list, is_pure_index_expr, SimpleLit};

// =============================================================================================
// Single-assign literal propagation & straight-line constant propagation
// =============================================================================================

fn is_lit_worth_inlining(lit: &SimpleLit, total_reads: usize) -> bool {
    match lit {
        // Only duplicate strings when single-use or very short (avoids bundle bloat).
        SimpleLit::Str(s) => total_reads <= 2 || s.len() <= 8,
        _ => total_reads <= 6,
    }
}

fn prop_local_lits_in_single_block(
    stmts: &mut Vec<Stmt>,
    single_write_reads: &HashMap<String, usize>,
) -> bool {
    let mut changed = false;
    let mut i = 0;
    while i < stmts.len() {
        // Handle both standalone `x = lit;` and comma-sequence `a = lit1, b = lit2;`
        if let Stmt::ExprStmt(Expr::Assign(lhs, rhs)) = &stmts[i] {
            if let (Expr::Ident(name), Some(lit)) = (lhs.as_ref(), SimpleLit::from_expr(rhs)) {
                if let Some(&total_reads) = single_write_reads.get(name) {
                    if is_lit_worth_inlining(&lit, total_reads)
                        && count_ident_reads_stmts(&stmts[i + 1..], name) == total_reads
                    {
                        let target = name.clone();
                        let repl = lit.to_expr();
                        subst_ident_stmts(&mut stmts[i + 1..], &target, &repl);
                        stmts.remove(i);
                        changed = true;
                        continue;
                    }
                }
            }
        } else if let Stmt::ExprStmt(Expr::Seq(items)) = &stmts[i] {
            // Check if any qualifying literal assignment in `Seq` has all its reads in
            // `stmts[i + 1..]` (and none in earlier/later elements of the same `Seq`).
            let mut extracted: Vec<(usize, String, SimpleLit)> = Vec::new();
            for (k, item) in items.iter().enumerate() {
                if let Expr::Assign(lhs, rhs) = item {
                    if let (Expr::Ident(name), Some(lit)) =
                        (lhs.as_ref(), SimpleLit::from_expr(rhs))
                    {
                        if let Some(&total_reads) = single_write_reads.get(name) {
                            let seq_reads: usize = items
                                .iter()
                                .map(|it| count_ident_reads_expr(it, name))
                                .sum();
                            if is_lit_worth_inlining(&lit, total_reads)
                                && seq_reads == 0
                                && count_ident_reads_stmts(&stmts[i + 1..], name) == total_reads
                            {
                                extracted.push((k, name.clone(), lit));
                            }
                        }
                    }
                }
            }
            if !extracted.is_empty() {
                let remove_set: HashSet<usize> = extracted.iter().map(|(k, _, _)| *k).collect();
                for (_, name, lit) in &extracted {
                    subst_ident_stmts(&mut stmts[i + 1..], name, &lit.to_expr());
                }
                if let Stmt::ExprStmt(Expr::Seq(items)) = &mut stmts[i] {
                    let mut idx = 0usize;
                    items.retain(|_| {
                        let keep = !remove_set.contains(&idx);
                        idx += 1;
                        keep
                    });
                    if items.is_empty() {
                        stmts.remove(i);
                        changed = true;
                        continue;
                    } else if items.len() == 1 {
                        let sole = items.pop().unwrap();
                        stmts[i] = Stmt::ExprStmt(sole);
                    }
                }
                changed = true;
                continue;
            }
        }
        i += 1;
    }
    changed
}

/// Propagates single-assignment uninit local literals whose definition strictly dominates every
/// read (all reads lie in the trailing sibling statements `stmts[i + 1..]`).
fn prop_local_lits_in_block(
    stmts: &mut Vec<Stmt>,
    single_write_reads: &HashMap<String, usize>,
) -> bool {
    let mut changed = false;
    visit_local_blocks_mut(stmts, false, |block| {
        changed |= prop_local_lits_in_single_block(block, single_write_reads);
    });
    changed
}

pub(super) fn fold_constants_and_switches(
    body: &mut Vec<Stmt>,
    uninit_locals: &HashSet<String>,
    local_names: &HashSet<String>,
) {
    for _ in 0..3 {
        let mut changed = strip_redundant_read_array_slices(body, local_names);
        if super::super::fn_opt::fold_const_bstr_of_stmts(body, local_names) {
            changed = true;
            changed |= super::super::fn_opt::cleanup_dead_local_buffers(body, local_names);
        }
        changed |= fold_stmt_list(body, local_names);
        changed |= fold_ord_cmp_if_chains(body, local_names);
        if !uninit_locals.is_empty() {
            let rw = scan_local_rw_usage(body, Some(uninit_locals));
            if !rw.has_raw {
                let single_write_reads: HashMap<String, usize> = rw
                    .usage
                    .into_iter()
                    .filter(|(_, u)| u.writes == 1 && u.reads >= 1 && !u.in_closure && !u.shadowed)
                    .map(|(n, u)| (n, u.reads))
                    .collect();
                if !single_write_reads.is_empty() {
                    changed |= prop_local_lits_in_block(body, &single_write_reads);
                }
            }
        }
        if !changed {
            break;
        }
    }
}

struct OrdCmpTernary {
    lhs: Expr,
    rhs: Expr,
    rel_op: BinOp,
    true_val: i32,
    false_val: i32,
}

impl OrdCmpTernary {
    fn fallback_cond(&self) -> Expr {
        jsast::cond(
            jsast::binary(self.rel_op, self.lhs.clone(), self.rhs.clone()),
            num_expr_i32(self.true_val),
            num_expr_i32(self.false_val),
        )
    }
}

fn is_pure_cmp_operand(expr: &Expr) -> bool {
    is_pure_atom(expr)
        || matches!(expr, Expr::Member(obj, _) if matches!(obj.as_ref(), Expr::Ident(_)))
}

fn match_strict_eq_pair(expr: &Expr, a: &Expr, b: &Expr) -> bool {
    matches!(
        expr,
        Expr::Binary(BinOp::StrictEq, l, r)
            if (l.as_ref() == a && r.as_ref() == b) || (l.as_ref() == b && r.as_ref() == a)
    )
}

/// Recognizes 3-way Rust `Ord::cmp` ternaries:
/// - `l < m ? -1 : l === m ? 0 : 1` (or `l > m ? 1 : l === m ? 0 : -1`, etc.)
/// - `l === m ? 0 : l < m ? -1 : 1`
fn match_ord_cmp_ternary(expr: &Expr) -> Option<OrdCmpTernary> {
    let Expr::Cond(c1, t1, e1) = expr else {
        return None;
    };
    // Pattern 1: `(l <op> m) ? v_true : ((l === m) ? 0 : v_false)`
    if let Expr::Binary(op @ (BinOp::Lt | BinOp::Gt), l, r) = c1.as_ref() {
        if let (Some(v_true), Expr::Cond(c2, t2, e2)) = (exact_i32(t1), e1.as_ref()) {
            if let (Some(0), Some(v_false)) = (exact_i32(t2), exact_i32(e2)) {
                if v_true != 0
                    && v_false != 0
                    && v_true != v_false
                    && is_pure_cmp_operand(l)
                    && is_pure_cmp_operand(r)
                    && match_strict_eq_pair(c2, l, r)
                {
                    return Some(OrdCmpTernary {
                        lhs: (**l).clone(),
                        rhs: (**r).clone(),
                        rel_op: *op,
                        true_val: v_true,
                        false_val: v_false,
                    });
                }
            }
        }
    }
    // Pattern 2: `(l === m) ? 0 : ((l <op> m) ? v_true : v_false)`
    if let Expr::Binary(BinOp::StrictEq, l, r) = c1.as_ref() {
        if let (Some(0), Expr::Cond(c2, t2, e2)) = (exact_i32(t1), e1.as_ref()) {
            if let (
                Expr::Binary(op @ (BinOp::Lt | BinOp::Gt), l2, r2),
                Some(v_true),
                Some(v_false),
            ) = (c2.as_ref(), exact_i32(t2), exact_i32(e2))
            {
                if v_true != 0
                    && v_false != 0
                    && v_true != v_false
                    && is_pure_cmp_operand(l2)
                    && is_pure_cmp_operand(r2)
                    && ((l.as_ref() == l2.as_ref() && r.as_ref() == r2.as_ref())
                        || (l.as_ref() == r2.as_ref() && r.as_ref() == l2.as_ref()))
                {
                    return Some(OrdCmpTernary {
                        lhs: (**l2).clone(),
                        rhs: (**r2).clone(),
                        rel_op: *op,
                        true_val: v_true,
                        false_val: v_false,
                    });
                }
            }
        }
    }
    None
}

fn match_ident_cmp_zero(cond: &Expr, target: &str) -> Option<bool> {
    let Expr::Binary(op @ (BinOp::StrictEq | BinOp::StrictNe), l, r) = cond else {
        return None;
    };
    let matches_target = (matches!(l.as_ref(), Expr::Ident(id) if id == target)
        && exact_i32(r) == Some(0))
        || (exact_i32(l) == Some(0) && matches!(r.as_ref(), Expr::Ident(id) if id == target));
    matches_target.then_some(*op == BinOp::StrictEq)
}

fn collect_cmp_deps(cmp: &OrdCmpTernary) -> (HashSet<String>, HashSet<String>) {
    let mut idents = HashSet::new();
    let mut props = HashSet::new();
    for operand in [&cmp.lhs, &cmp.rhs] {
        collect_read_idents_expr(operand, &mut idents);
        if let Expr::Member(_, prop) = operand {
            props.insert(prop.clone());
        }
    }
    (idents, props)
}

fn try_replace_sole_cmp_read(stmts: &mut [Stmt], target: &str, cmp: &OrdCmpTernary) -> bool {
    let total_reads = count_ident_reads_stmts(stmts, target);
    if total_reads == 0 {
        return true;
    }
    if total_reads > 1 {
        return false;
    }
    let Some(pos) = stmts
        .iter()
        .position(|s| count_ident_reads_stmts(std::slice::from_ref(s), target) > 0)
    else {
        return false;
    };
    let mut written_before = HashSet::new();
    collect_written_idents_stmts(&stmts[..pos], &mut written_before);
    if written_before.contains(target) {
        return false;
    }
    let (dep_idents, dep_props) = collect_cmp_deps(cmp);
    if stmts_clobber_slice_parts(&stmts[..pos], &dep_idents, &dep_props) {
        return false;
    }
    let fallback = cmp.fallback_cond();
    match &mut stmts[pos] {
        Stmt::ExprStmt(Expr::Assign(lhs, rhs))
            if matches!(lhs.as_ref(), Expr::Ident(_))
                && matches!(rhs.as_ref(), Expr::Ident(id) if id == target) =>
        {
            **rhs = fallback;
            true
        }
        Stmt::Return(Some(expr)) if matches!(&*expr, Expr::Ident(id) if id == target) => {
            *expr = fallback;
            true
        }
        other => {
            let single = std::slice::from_ref(other);
            if stmts_have_any_loop(single) {
                return false;
            }
            let mut written_here = HashSet::new();
            collect_written_idents_stmt(other, &mut written_here);
            if written_here.contains(target)
                || stmts_clobber_slice_parts(single, &dep_idents, &dep_props)
            {
                return false;
            }
            subst_ident_stmts(std::slice::from_mut(other), target, &fallback);
            true
        }
    }
}

/// Folds `Ord::cmp` tie-break chains (`minisearch/$bk`):
/// ```js
/// n = l < m ? -1 : l === m ? 0 : 1;
/// if (n === 0) { ... } else o = n;
/// ```
/// ->
/// ```js
/// if (l === m) { ... } else o = l < m ? -1 : 1;
/// ```
/// Preserves exact IEEE-754 `NaN` behavior while cutting equal-key comparisons from 3 to 1 and
/// eliminating the temporary `n` write/read.
fn fold_ord_cmp_if_chains(body: &mut Vec<Stmt>, local_names: &HashSet<String>) -> bool {
    if any_local_stmt(body, |s| matches!(s, Stmt::Raw(_)))
        || any_local_expr_in_stmts(body, |e| matches!(e, Expr::Raw(_)))
    {
        return false;
    }
    let closure_captured =
        collect_closure_captured(body, local_names, ClosureShadowMode::Conservative);
    let read_counts = tally_ident_reads_stmts(body);
    let mut dirty: HashSet<String> = HashSet::new();
    let mut changed = false;

    visit_local_blocks_mut(body, false, |stmts| {
        let mut i = 0usize;
        while i + 1 < stmts.len() {
            let matched = match &stmts[i] {
                Stmt::ExprStmt(Expr::Assign(lhs, rhs)) => match lhs.as_ref() {
                    Expr::Ident(n)
                        if local_names.contains(n)
                            && !closure_captured.contains(n)
                            && !dirty.contains(n) =>
                    {
                        match_ord_cmp_ternary(rhs).and_then(|cmp| {
                            (!expr_mentions_ident(&cmp.lhs, n) && !expr_mentions_ident(&cmp.rhs, n))
                                .then(|| (n.clone(), cmp))
                        })
                    }
                    _ => None,
                },
                _ => None,
            };
            let Some((n, cmp)) = matched else {
                i += 1;
                continue;
            };
            let total_reads = read_counts.get(&n).copied().unwrap_or(0);
            if total_reads == 0 || count_ident_reads_stmts(&stmts[i + 1..=i + 1], &n) != total_reads
            {
                i += 1;
                continue;
            }
            let Stmt::If(cond, then_b, else_b) = &mut stmts[i + 1] else {
                i += 1;
                continue;
            };
            let Some(eq_is_then) = match_ident_cmp_zero(cond, &n) else {
                i += 1;
                continue;
            };
            // Verify `eq` branch reads of `n` (if any) are never preceded by writes to `n`.
            let (eq_branch, ne_branch) = if eq_is_then {
                (Some(then_b.as_mut_slice()), else_b.as_deref_mut())
            } else {
                (else_b.as_deref_mut(), Some(then_b.as_mut_slice()))
            };
            let eq_ok = match &eq_branch {
                None => true,
                Some(eq_stmts) => {
                    let eq_reads = count_ident_reads_stmts(eq_stmts, &n);
                    if eq_reads == 0 {
                        true
                    } else {
                        let mut w = HashSet::new();
                        collect_written_idents_stmts(eq_stmts, &mut w);
                        !w.contains(&n)
                    }
                }
            };
            if !eq_ok {
                i += 1;
                continue;
            }
            let ne_ok = match ne_branch {
                None => true,
                Some(ne_stmts) => try_replace_sole_cmp_read(ne_stmts, &n, &cmp),
            };
            if !ne_ok {
                i += 1;
                continue;
            }
            if let Some(eq_stmts) = eq_branch {
                if count_ident_reads_stmts(eq_stmts, &n) > 0 {
                    subst_ident_stmts(eq_stmts, &n, &Expr::Num(0.0));
                }
            }
            let new_op = if eq_is_then {
                BinOp::StrictEq
            } else {
                BinOp::StrictNe
            };
            collect_read_idents_expr(&cmp.lhs, &mut dirty);
            collect_read_idents_expr(&cmp.rhs, &mut dirty);
            *cond = jsast::binary(new_op, cmp.lhs, cmp.rhs);
            stmts.remove(i);
            changed = true;
        }
    });
    changed
}

fn is_non_undefined_window_val(expr: &Expr) -> bool {
    matches!(
        expr,
        Expr::Num(_)
            | Expr::RawNum(_)
            | Expr::Bool(_)
            | Expr::Str(_)
            | Expr::Null
            | Expr::BigInt(_)
    )
}

fn is_window_slot_expr(expr: &Expr) -> bool {
    let tail = match expr {
        Expr::Seq(items) => match items.last() {
            Some(last) => last,
            None => return false,
        },
        other => other,
    };
    let Expr::Object(entries) = tail else {
        return false;
    };
    entries
        .iter()
        .rev()
        .find(|(k, _)| k == rcgjs_object::ptr::WINDOW)
        .is_some_and(|(_, v)| is_non_undefined_window_val(v))
}

fn is_fresh_read_array_or_literal(expr: &Expr, window_locals: &HashSet<String>) -> bool {
    match expr {
        Expr::Array(_) => true,
        Expr::Seq(items) => matches!(items.last(), Some(Expr::Array(_))),
        Expr::Call(callee, args) => {
            args.len() == 2
                && rt_member(callee) == Some("read_array")
                && (is_window_slot_expr(&args[0])
                    || matches!(&args[0], Expr::Ident(id) if window_locals.contains(id)))
        }
        _ => false,
    }
}

/// Collects single-write local variables initialized exclusively to a window slot literal
/// (`{ $b, $o, $w: N }`) whose reads only appear as arg 0 of `__rt.read_array(w, N)`, so
/// `__rt.read_array(w, N).slice()` can strip `.slice()` even when `w` was not inlined.
fn collect_window_slot_locals(body: &[Stmt], local_names: &HashSet<String>) -> HashSet<String> {
    let has_read_array = any_local_expr_in_stmts(
        body,
        |e| matches!(e, Expr::Call(c, _) if rt_member(c) == Some("read_array")),
    );
    if !has_read_array || local_names.is_empty() {
        return HashSet::new();
    }
    let rw = scan_local_rw_usage(body, Some(local_names));
    if rw.has_raw {
        return HashSet::new();
    }
    let mut candidates: HashSet<String> = HashSet::new();
    visit_local_writes_stmts(body, |name, kind, ctx| {
        if ctx.in_closure {
            return;
        }
        let Some(u) = rw.usage.get(name) else {
            return;
        };
        if u.writes != 1 || u.reads == 0 || u.in_closure || u.shadowed {
            return;
        }
        let rhs = match kind {
            LocalWrite::Assign(e) | LocalWrite::LetInit(e) | LocalWrite::ConstInit(e) => e,
            _ => return,
        };
        if is_window_slot_expr(rhs) {
            candidates.insert(name.to_owned());
        }
    });
    if candidates.is_empty() {
        return candidates;
    }

    // Disqualify any candidate read anywhere other than arg 0 of `__rt.read_array(w, N)`
    // (guarantees nothing mutates `w.$w` or aliases `w`).
    struct OnlyReadArrayArg<'a> {
        candidates: &'a mut HashSet<String>,
    }
    impl Visit for OnlyReadArrayArg<'_> {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            if matches!(stmt, Stmt::FunctionDecl { .. }) {
                return;
            }
            jsast::walk_stmt(self, stmt);
        }
        fn visit_expr(&mut self, expr: &Expr) {
            match expr {
                Expr::Call(callee, args)
                    if args.len() == 2
                        && rt_member(callee) == Some("read_array")
                        && matches!(&args[0], Expr::Ident(id) if self.candidates.contains(id)) =>
                {
                    self.visit_expr(&args[1]);
                }
                Expr::Assign(lhs, rhs) => {
                    if !matches!(lhs.as_ref(), Expr::Ident(_)) {
                        self.visit_expr(lhs);
                    }
                    self.visit_expr(rhs);
                }
                Expr::Ident(id) => {
                    self.candidates.remove(id);
                }
                Expr::Arrow(..) => {}
                _ => jsast::walk_expr(self, expr),
            }
        }
    }
    OnlyReadArrayArg {
        candidates: &mut candidates,
    }
    .visit_stmts(body);
    candidates
}

fn indexed_reads_in_order(expr: &Expr, param: &str, reads: &mut Vec<usize>) -> bool {
    if let Expr::Index(obj, index) = expr {
        if matches!(obj.as_ref(), Expr::Ident(name) if name == param) {
            let Expr::Num(index) = index.as_ref() else {
                return false;
            };
            if *index < 0.0 || index.fract() != 0.0 {
                return false;
            }
            reads.push(*index as usize);
            return true;
        }
    }
    match expr {
        Expr::Ident(name) => name != param,
        Expr::Num(_)
        | Expr::RawNum(_)
        | Expr::BigInt(_)
        | Expr::Str(_)
        | Expr::Bool(_)
        | Expr::Undefined
        | Expr::Null => true,
        Expr::Member(obj, _) => indexed_reads_in_order(obj, param, reads),
        Expr::Index(obj, index) => {
            indexed_reads_in_order(obj, param, reads) && indexed_reads_in_order(index, param, reads)
        }
        Expr::Unary(_, operand) => indexed_reads_in_order(operand, param, reads),
        Expr::Binary(BinOp::And | BinOp::Or, ..) => false,
        Expr::Binary(_, lhs, rhs) => {
            indexed_reads_in_order(lhs, param, reads) && indexed_reads_in_order(rhs, param, reads)
        }
        Expr::Object(entries) => entries
            .iter()
            .all(|(_, value)| indexed_reads_in_order(value, param, reads)),
        Expr::Array(items) | Expr::Seq(items) => items
            .iter()
            .all(|item| indexed_reads_in_order(item, param, reads)),
        Expr::Call(..)
        | Expr::New(..)
        | Expr::Assign(..)
        | Expr::CompoundAssign(..)
        | Expr::Cond(..)
        | Expr::Arrow(..)
        | Expr::Spread(..)
        | Expr::Raw(_) => false,
    }
}

fn subst_indexed_param(expr: &mut Expr, param: &str, replacements: &mut [Option<Expr>]) {
    if let Expr::Index(obj, index) = expr {
        if matches!(obj.as_ref(), Expr::Ident(name) if name == param) {
            if let Expr::Num(index) = index.as_ref() {
                if let Some(replacement) =
                    replacements.get_mut(*index as usize).and_then(Option::take)
                {
                    *expr = replacement;
                    return;
                }
            }
        }
    }
    match expr {
        Expr::Member(obj, _) | Expr::Unary(_, obj) => subst_indexed_param(obj, param, replacements),
        Expr::Index(obj, index) | Expr::Binary(_, obj, index) => {
            subst_indexed_param(obj, param, replacements);
            subst_indexed_param(index, param, replacements);
        }
        Expr::Object(entries) => {
            for (_, value) in entries {
                subst_indexed_param(value, param, replacements);
            }
        }
        Expr::Array(items) | Expr::Seq(items) => {
            for item in items {
                subst_indexed_param(item, param, replacements);
            }
        }
        _ => {}
    }
}

fn try_fold_seq_array_iife(expr: &mut Expr) -> bool {
    let Expr::Call(callee, args) = expr else {
        return false;
    };
    let [arg] = args.as_slice() else {
        return false;
    };
    let Expr::Arrow(params, ArrowBody::Expr(body)) = callee.as_ref() else {
        return false;
    };
    let [param] = params.as_slice() else {
        return false;
    };
    let items_len = match arg {
        Expr::Array(items) => items.len(),
        Expr::Seq(seq_items) => match seq_items.last() {
            Some(Expr::Array(items)) => items.len(),
            _ => return false,
        },
        _ => return false,
    };
    let mut reads = Vec::with_capacity(items_len);
    if !indexed_reads_in_order(body, param, &mut reads)
        || reads.len() != items_len
        || reads.iter().copied().ne(0..items_len)
    {
        return false;
    }

    let taken = std::mem::replace(expr, Expr::Undefined);
    let Expr::Call(callee, mut args) = taken else {
        unreachable!()
    };
    let Expr::Arrow(params, ArrowBody::Expr(mut body)) = *callee else {
        unreachable!()
    };
    let param = params.into_iter().next().expect("1 param");
    let arg = args.pop().expect("1 arg");
    let (mut prefix, items) = match arg {
        Expr::Array(items) => (Vec::new(), items),
        Expr::Seq(mut seq_items) => {
            let Some(Expr::Array(items)) = seq_items.pop() else {
                unreachable!()
            };
            (seq_items, items)
        }
        _ => unreachable!(),
    };
    let mut replacements: Vec<Option<Expr>> = items.into_iter().map(Some).collect();
    subst_indexed_param(&mut body, &param, &mut replacements);
    *expr = if prefix.is_empty() {
        *body
    } else {
        prefix.push(*body);
        jsast::seq(prefix)
    };
    true
}

/// Strips redundant 0-arg `.slice()` calls on fresh detached arrays (`__rt.read_array(win, N)`
/// where `win` has a statically non-`undefined` `$w`, or fresh array literals including `Seq`-tailed
/// ones), and folds single-use `(b => ...)(... , [e0, e1, ...])` array-element IIFEs.
fn strip_redundant_read_array_slices(body: &mut [Stmt], local_names: &HashSet<String>) -> bool {
    let window_locals = collect_window_slot_locals(body, local_names);
    struct SliceStripper<'a> {
        window_locals: &'a HashSet<String>,
        changed: bool,
    }
    impl VisitMut for SliceStripper<'_> {
        fn visit_stmt_mut(&mut self, stmt: &mut Stmt) {
            if !matches!(stmt, Stmt::FunctionDecl { .. }) {
                jsast::walk_stmt_mut(self, stmt);
            }
        }
        fn visit_expr_mut(&mut self, expr: &mut Expr) {
            jsast::walk_expr_mut(self, expr);
            let strip_slice = matches!(
                expr,
                Expr::Call(callee, args)
                    if args.is_empty()
                        && matches!(
                            callee.as_ref(),
                            Expr::Member(recv, prop)
                                if prop == "slice"
                                    && is_fresh_read_array_or_literal(recv, self.window_locals)
                        )
            );
            if strip_slice {
                let taken = std::mem::replace(expr, Expr::Undefined);
                let Expr::Call(callee, _) = taken else {
                    unreachable!()
                };
                let Expr::Member(recv, _) = *callee else {
                    unreachable!()
                };
                *expr = *recv;
                self.changed = true;
            }
            if try_fold_seq_array_iife(expr) {
                self.changed = true;
            }
        }
    }
    let mut v = SliceStripper {
        window_locals: &window_locals,
        changed: false,
    };
    for stmt in body.iter_mut() {
        v.visit_stmt_mut(stmt);
    }
    v.changed
}

fn subst_straight_line_expr(expr: &mut Expr, env: &mut HashMap<String, SimpleLit>) {
    match expr {
        Expr::Ident(id) => {
            if let Some(lit) = env.get(id) {
                *expr = lit.to_expr();
            }
        }
        Expr::Assign(lhs, rhs) | Expr::CompoundAssign(_, lhs, rhs) => {
            subst_straight_line_expr(rhs, env);
            fold_expr(rhs);
            if let Expr::Ident(id) = lhs.as_ref() {
                env.remove(id);
            } else {
                subst_straight_line_expr(lhs, env);
                fold_lvalue_expr(lhs);
            }
        }
        Expr::Unary(_, e) | Expr::Member(e, _) => subst_straight_line_expr(e, env),
        Expr::Binary(BinOp::And | BinOp::Or, l, r) => {
            subst_straight_line_expr(l, env);
            let mut r_env = env.clone();
            subst_straight_line_expr(r, &mut r_env);
            env.retain(|k, v| r_env.get(k) == Some(v));
        }
        Expr::Binary(_, l, r) | Expr::Index(l, r) => {
            subst_straight_line_expr(l, env);
            subst_straight_line_expr(r, env);
        }
        Expr::Cond(c, t, e) => {
            subst_straight_line_expr(c, env);
            let mut t_env = env.clone();
            subst_straight_line_expr(t, &mut t_env);
            let mut e_env = env.clone();
            subst_straight_line_expr(e, &mut e_env);
            env.retain(|k, v| t_env.get(k) == Some(v) && e_env.get(k) == Some(v));
        }
        Expr::Call(c, args) | Expr::New(c, args) => {
            subst_straight_line_expr(c, env);
            for a in args {
                subst_straight_line_expr(a, env);
            }
        }
        Expr::Array(items) | Expr::Seq(items) => {
            for x in items {
                subst_straight_line_expr(x, env);
            }
        }
        Expr::Object(entries) => {
            for (_, v) in entries {
                subst_straight_line_expr(v, env);
            }
        }
        Expr::Arrow(..) => env.clear(),
        _ => {}
    }
    fold_expr(expr);
}

fn run_straight_line_block(
    stmts: &mut [Stmt],
    local_names: &HashSet<String>,
    env: &mut HashMap<String, SimpleLit>,
) {
    for stmt in stmts.iter_mut() {
        match stmt {
            Stmt::ExprStmt(Expr::Assign(lhs, rhs)) => {
                subst_straight_line_expr(rhs, env);
                if let Expr::Ident(id) = lhs.as_ref() {
                    if local_names.contains(id) {
                        if let Some(lit) = SimpleLit::from_expr(rhs) {
                            env.insert(id.clone(), lit);
                        } else {
                            env.remove(id);
                        }
                    } else {
                        env.remove(id);
                    }
                } else {
                    subst_straight_line_expr(lhs, env);
                }
            }
            Stmt::ExprStmt(e) => subst_straight_line_expr(e, env),
            Stmt::Throw(e) | Stmt::Return(Some(e)) => {
                subst_straight_line_expr(e, env);
                env.clear();
            }
            Stmt::Let(n, init) => {
                if let Some(e) = init {
                    subst_straight_line_expr(e, env);
                }
                env.remove(n);
            }
            Stmt::Const(n, e) => {
                subst_straight_line_expr(e, env);
                env.remove(n);
            }
            Stmt::Lets(decls) => {
                for (n, init) in decls {
                    if let Some(e) = init {
                        subst_straight_line_expr(e, env);
                    }
                    env.remove(n);
                }
            }
            Stmt::If(c, a, b) => {
                subst_straight_line_expr(c, env);
                let mut a_env = env.clone();
                run_straight_line_block(a, local_names, &mut a_env);
                if let Some(b) = b {
                    let mut b_env = env.clone();
                    run_straight_line_block(b, local_names, &mut b_env);
                    env.retain(|k, v| a_env.get(k) == Some(v) && b_env.get(k) == Some(v));
                } else if !stmts_definitely_diverge(a) {
                    env.retain(|k, v| a_env.get(k) == Some(v));
                }
            }
            Stmt::Block(b) => run_straight_line_block(b, local_names, env),
            Stmt::Labeled(_, inner) => {
                // A labeled block/loop can exit early via `break label;` with values written
                // prior to the break, so assignments after a conditional break inside `inner`
                // must NEVER leak past the labeled statement.
                let mut assigned = HashSet::new();
                collect_written_idents_stmt(inner, &mut assigned);
                let mut inner_env = env.clone();
                run_straight_line_block(
                    std::slice::from_mut(inner.as_mut()),
                    local_names,
                    &mut inner_env,
                );
                for a in assigned {
                    env.remove(&a);
                }
            }
            Stmt::Break(_) | Stmt::Continue(_) | Stmt::Return(None) => env.clear(),
            Stmt::LoopForever(_, b) | Stmt::While(_, b) => {
                env.clear();
                let mut b_env = HashMap::new();
                run_straight_line_block(b, local_names, &mut b_env);
            }
            Stmt::Switch(d, cases) => {
                subst_straight_line_expr(d, env);
                for c in cases {
                    let mut c_env = env.clone();
                    run_straight_line_block(&mut c.body, local_names, &mut c_env);
                }
                env.clear();
            }
            Stmt::TryCatch { body, handler, .. } => {
                let mut b_env = env.clone();
                run_straight_line_block(body, local_names, &mut b_env);
                env.clear();
                let mut h_env = HashMap::new();
                run_straight_line_block(handler, local_names, &mut h_env);
            }
            _ => {}
        }
    }
}

/// Forward straight-line constant propagation for unrolled loop bodies (where temp locals like
/// `s`, `H`, `t`, `o`, `z` are assigned multiple times across unrolled iterations).
pub(super) fn prop_straight_line_lits(body: &mut [Stmt], local_names: &HashSet<String>) {
    let mut env = HashMap::new();
    run_straight_line_block(body, local_names, &mut env);
}

// =============================================================================================
// Straight-line CSE for dominating `s.charCodeAt(idx)` loads
// =============================================================================================

/// Straight-line CSE for repeated pure `s.charCodeAt(idx)` loads dominated by an unconditional
/// first evaluation (e.g. `65 <= a.charCodeAt(A) && a.charCodeAt(A) <= 90` followed by
/// `97 <= a.charCodeAt(A)` in `marked`).
pub(super) fn cse_dominating_char_code_at(
    stmts: &mut Vec<Stmt>,
    local_names: &mut HashSet<String>,
    extra_decls: &mut Vec<(String, Option<Expr>)>,
) {
    struct ChildBlockDescender<'a> {
        local_names: &'a mut HashSet<String>,
        extra_decls: &'a mut Vec<(String, Option<Expr>)>,
    }
    impl VisitMut for ChildBlockDescender<'_> {
        fn visit_stmt_mut(&mut self, stmt: &mut Stmt) {
            if matches!(stmt, Stmt::FunctionDecl { .. }) {
                return;
            }
            jsast::walk_stmt_mut(self, stmt);
        }
        fn visit_expr_mut(&mut self, _expr: &mut Expr) {}
        fn visit_block_mut(&mut self, block: &mut Vec<Stmt>) {
            cse_dominating_char_code_at(block, self.local_names, self.extra_decls);
        }
    }

    let mut i = 0usize;
    while i < stmts.len() {
        // First recurse into nested blocks of `stmts[i]`.
        let mut child_walker = ChildBlockDescender {
            local_names: &mut *local_names,
            extra_decls: &mut *extra_decls,
        };
        jsast::walk_stmt_mut(&mut child_walker, &mut stmts[i]);

        i += try_cse_char_code_at_index(stmts, i, local_names, extra_decls);
    }
}

fn try_cse_char_code_at_index(
    stmts: &mut Vec<Stmt>,
    i: usize,
    local_names: &mut HashSet<String>,
    extra_decls: &mut Vec<(String, Option<Expr>)>,
) -> usize {
    // Look for an unconditional `s.charCodeAt(idx)` evaluated at the start of `stmts[i]`.
    let Some((recv, idx_expr)) = first_unconditional_char_code_at_stmt(&stmts[i]) else {
        return 1;
    };
    let mut deps = HashSet::new();
    deps.insert(recv.clone());
    collect_read_idents_pure_expr(&idx_expr, &mut deps);

    let target = jsast::method_call(jsast::id(recv), "charCodeAt", vec![idx_expr]);
    // Find maximal straight-line span `[i..end]` where no statement writes any dep in `deps`
    // (we may include the first statement that writes a dep only if the occurrences precede
    // the write — conservatively stop before any statement writing a dep, except `stmts[i]`
    // itself when `stmts[i]` is `Stmt::If(cond, ..)` whose condition does not write deps!).
    let mut end = i;
    let mut total = 0usize;
    while end < stmts.len() {
        let mut written = HashSet::new();
        collect_written_idents_stmt(&stmts[end], &mut written);
        if written.iter().any(|w| deps.contains(w)) {
            // Still allow CSE within `stmts[i]`'s own `if` condition if `cond` doesn't write deps.
            if end == i {
                if let Stmt::If(cond, _, _) = &stmts[i] {
                    let mut cond_w = HashSet::new();
                    collect_written_idents_expr(cond, &mut cond_w);
                    if !cond_w.iter().any(|w| deps.contains(w))
                        && count_expr_eq_in_expr(cond, &target) >= 2
                    {
                        let tmp = alloc_fresh_local(local_names, extra_decls, "$cc");
                        if let Stmt::If(cond_mut, _, _) = &mut stmts[i] {
                            replace_expr_eq_in_expr(cond_mut, &target, &Expr::Ident(tmp.clone()));
                        }
                        stmts.insert(i, jsast::assign_stmt(jsast::id(tmp), target));
                        return 2;
                    }
                }
            }
            break;
        }
        total += count_expr_eq_in_stmt(&stmts[end], &target);
        end += 1;
    }

    if total < 2 {
        return 1;
    }

    // If `stmts[i]` is already `v = s.charCodeAt(idx)` and `v` isn't written in `[i+1..end]`,
    // reuse `v` directly instead of allocating a fresh temp.
    let existing_local = match &stmts[i] {
        Stmt::ExprStmt(Expr::Assign(lhs, rhs)) if rhs.as_ref() == &target => {
            if let Expr::Ident(v) = lhs.as_ref() {
                let written_later = (i + 1..end).any(|k| {
                    let mut w = HashSet::new();
                    collect_written_idents_stmt(&stmts[k], &mut w);
                    w.contains(v)
                });
                (!written_later).then(|| v.clone())
            } else {
                None
            }
        }
        _ => None,
    };
    if let Some(v) = existing_local {
        let repl = Expr::Ident(v);
        for s in &mut stmts[i + 1..end] {
            replace_expr_eq_in_stmt(s, &target, &repl);
        }
        1
    } else {
        let tmp = alloc_fresh_local(local_names, extra_decls, "$cc");
        let repl = Expr::Ident(tmp.clone());
        for s in &mut stmts[i..end] {
            replace_expr_eq_in_stmt(s, &target, &repl);
        }
        stmts.insert(i, jsast::assign_stmt(jsast::id(tmp), target));
        2
    }
}

fn collect_read_idents_pure_expr(expr: &Expr, out: &mut HashSet<String>) {
    match expr {
        Expr::Ident(id) => {
            out.insert(id.clone());
        }
        Expr::Unary(_, inner) => collect_read_idents_pure_expr(inner, out),
        Expr::Binary(_, l, r) => {
            collect_read_idents_pure_expr(l, out);
            collect_read_idents_pure_expr(r, out);
        }
        _ => {}
    }
}

fn first_unconditional_char_code_at_expr(expr: &Expr) -> Option<(String, Expr)> {
    match expr {
        Expr::Call(callee, args) if args.len() == 1 => {
            if let Expr::Member(obj, prop) = callee.as_ref() {
                if prop == "charCodeAt" {
                    if let Expr::Ident(recv) = obj.as_ref() {
                        if is_pure_index_expr(&args[0]) {
                            return Some((recv.clone(), args[0].clone()));
                        }
                    }
                }
            }
            None
        }
        Expr::Unary(_, inner) => first_unconditional_char_code_at_expr(inner),
        Expr::Binary(BinOp::And | BinOp::Or, l, _) => first_unconditional_char_code_at_expr(l),
        Expr::Binary(_, l, r) => first_unconditional_char_code_at_expr(l).or_else(|| {
            if !expr_has_side_effect(l) {
                first_unconditional_char_code_at_expr(r)
            } else {
                None
            }
        }),
        Expr::Cond(c, _, _) => first_unconditional_char_code_at_expr(c),
        Expr::Assign(lhs, rhs) if matches!(lhs.as_ref(), Expr::Ident(_)) => {
            first_unconditional_char_code_at_expr(rhs)
        }
        _ => None,
    }
}

fn first_unconditional_char_code_at_stmt(stmt: &Stmt) -> Option<(String, Expr)> {
    match stmt {
        Stmt::If(cond, _, _) => first_unconditional_char_code_at_expr(cond),
        Stmt::ExprStmt(e) | Stmt::Return(Some(e)) => first_unconditional_char_code_at_expr(e),
        Stmt::Switch(scrut, _) => first_unconditional_char_code_at_expr(scrut),
        _ => None,
    }
}

struct ExprEqCounter<'a> {
    target: &'a Expr,
    count: usize,
}

impl Visit for ExprEqCounter<'_> {
    fn visit_stmt(&mut self, stmt: &Stmt) {
        match stmt {
            Stmt::ExprStmt(_)
            | Stmt::Return(Some(_))
            | Stmt::Throw(_)
            | Stmt::If(..)
            | Stmt::Block(_)
            | Stmt::Labeled(..)
            | Stmt::Switch(..) => jsast::walk_stmt(self, stmt),
            _ => {}
        }
    }

    fn visit_expr(&mut self, expr: &Expr) {
        if expr == self.target {
            self.count += 1;
            return;
        }
        if !matches!(expr, Expr::Arrow(..)) {
            jsast::walk_expr(self, expr);
        }
    }
}

fn count_expr_eq_in_expr(expr: &Expr, target: &Expr) -> usize {
    let mut v = ExprEqCounter { target, count: 0 };
    v.visit_expr(expr);
    v.count
}

fn count_expr_eq_in_stmt(stmt: &Stmt, target: &Expr) -> usize {
    let mut v = ExprEqCounter { target, count: 0 };
    v.visit_stmt(stmt);
    v.count
}

struct ExprEqReplacer<'a> {
    target: &'a Expr,
    repl: &'a Expr,
}

impl VisitMut for ExprEqReplacer<'_> {
    fn visit_stmt_mut(&mut self, stmt: &mut Stmt) {
        match stmt {
            Stmt::ExprStmt(_)
            | Stmt::Return(Some(_))
            | Stmt::Throw(_)
            | Stmt::If(..)
            | Stmt::Block(_)
            | Stmt::Labeled(..)
            | Stmt::Switch(..) => jsast::walk_stmt_mut(self, stmt),
            _ => {}
        }
    }

    fn visit_expr_mut(&mut self, expr: &mut Expr) {
        if expr == self.target {
            *expr = self.repl.clone();
            return;
        }
        if !matches!(expr, Expr::Arrow(..)) {
            jsast::walk_expr_mut(self, expr);
        }
    }
}

fn replace_expr_eq_in_expr(expr: &mut Expr, target: &Expr, repl: &Expr) {
    ExprEqReplacer { target, repl }.visit_expr_mut(expr);
}

fn replace_expr_eq_in_stmt(stmt: &mut Stmt, target: &Expr, repl: &Expr) {
    ExprEqReplacer { target, repl }.visit_stmt_mut(stmt);
}

struct ExprEqDeepReplacer<'a> {
    target: &'a Expr,
    repl: &'a Expr,
}

impl VisitMut for ExprEqDeepReplacer<'_> {
    fn visit_stmt_mut(&mut self, stmt: &mut Stmt) {
        if !matches!(stmt, Stmt::FunctionDecl { .. }) {
            jsast::walk_stmt_mut(self, stmt);
        }
    }

    fn visit_expr_mut(&mut self, expr: &mut Expr) {
        if expr == self.target {
            *expr = self.repl.clone();
            return;
        }
        if !matches!(expr, Expr::Arrow(..)) {
            jsast::walk_expr_mut(self, expr);
        }
    }
}

fn replace_expr_eq_deep_in_stmt(stmt: &mut Stmt, target: &Expr, repl: &Expr) {
    ExprEqDeepReplacer { target, repl }.visit_stmt_mut(stmt);
}

// =============================================================================================
// Spec-identical `Reflect.get(o, k)` fast-path + dominated object-guard CSE
// =============================================================================================

fn is_reflect_get_call(expr: &Expr) -> Option<(&Expr, &Expr)> {
    let Expr::Call(callee, args) = expr else {
        return None;
    };
    if args.len() != 2 {
        return None;
    }
    let Expr::Member(obj, prop) = callee.as_ref() else {
        return None;
    };
    if prop == "get" && matches!(obj.as_ref(), Expr::Ident(id) if id == "Reflect") {
        Some((&args[0], &args[1]))
    } else {
        None
    }
}

fn is_duplicable_key(expr: &Expr, obj_name: &str) -> bool {
    match expr {
        Expr::Str(_) | Expr::Num(_) | Expr::Bool(_) | Expr::Null | Expr::Undefined => true,
        Expr::Ident(k) => k != obj_name,
        _ => false,
    }
}

fn object_guard_expr(obj_name: &str) -> Expr {
    // `(o !== null && typeof o === "object") || typeof o === "function"`
    let obj_id = || Expr::Ident(obj_name.to_owned());
    let is_nonnull_obj = jsast::binary(
        BinOp::And,
        jsast::binary(BinOp::StrictNe, obj_id(), Expr::Null),
        jsast::binary(
            BinOp::StrictEq,
            Expr::Unary(UnOp::TypeOf, Box::new(obj_id())),
            Expr::Str("object".to_owned()),
        ),
    );
    let is_fn = jsast::binary(
        BinOp::StrictEq,
        Expr::Unary(UnOp::TypeOf, Box::new(obj_id())),
        Expr::Str("function".to_owned()),
    );
    jsast::binary(BinOp::Or, is_nonnull_obj, is_fn)
}

fn rewrite_reflect_expr(expr: &mut Expr, known: &mut HashSet<String>, unconditional: bool) {
    // Check `Reflect.get(o, k)` before descending into args (args are rewritten first so nested
    // `Reflect.get(Reflect.get(a, "b"), "c")` works cleanly).
    if let Some((Expr::Ident(obj_name), key)) = is_reflect_get_call(expr) {
        if is_duplicable_key(key, obj_name) {
            let obj_name = obj_name.clone();
            let key_expr = key.clone();
            let fast_access = jsast::index(Expr::Ident(obj_name.clone()), key_expr.clone());
            if known.contains(&obj_name) {
                *expr = fast_access;
            } else {
                let fallback = jsast::method_call(
                    jsast::id("Reflect"),
                    "get",
                    vec![Expr::Ident(obj_name.clone()), key_expr],
                );
                *expr = jsast::cond(object_guard_expr(&obj_name), fast_access, fallback);
                if unconditional {
                    known.insert(obj_name);
                }
            }
            return;
        }
    }

    match expr {
        Expr::Assign(lhs, rhs) => {
            // RHS evaluates before LHS assignment takes effect.
            rewrite_reflect_expr(rhs, known, unconditional);
            if let Expr::Ident(n) = lhs.as_ref() {
                known.remove(n);
            } else {
                rewrite_reflect_expr(lhs, known, unconditional);
            }
        }
        Expr::CompoundAssign(_, lhs, rhs) => {
            rewrite_reflect_expr(lhs, known, unconditional);
            rewrite_reflect_expr(rhs, known, unconditional);
            if let Expr::Ident(n) = lhs.as_ref() {
                known.remove(n);
            }
        }
        Expr::Member(o, _) => rewrite_reflect_expr(o, known, unconditional),
        Expr::Index(o, i) => {
            rewrite_reflect_expr(o, known, unconditional);
            rewrite_reflect_expr(i, known, unconditional);
        }
        Expr::Call(c, args) | Expr::New(c, args) => {
            rewrite_reflect_expr(c, known, unconditional);
            for a in args {
                rewrite_reflect_expr(a, known, unconditional);
            }
        }
        Expr::Unary(_, e) => rewrite_reflect_expr(e, known, unconditional),
        Expr::Binary(op, l, r) => {
            rewrite_reflect_expr(l, known, unconditional);
            let rhs_uncond = unconditional && !matches!(op, BinOp::And | BinOp::Or);
            rewrite_reflect_expr(r, known, rhs_uncond);
        }
        Expr::Cond(c, t, e) => {
            rewrite_reflect_expr(c, known, unconditional);
            let mut t_known = known.clone();
            let mut e_known = known.clone();
            rewrite_reflect_expr(t, &mut t_known, false);
            rewrite_reflect_expr(e, &mut e_known, false);
            // Drop any ident assigned in either branch.
            let mut assigned = HashSet::new();
            collect_written_idents_expr(t, &mut assigned);
            collect_written_idents_expr(e, &mut assigned);
            for a in assigned {
                known.remove(&a);
            }
        }
        Expr::Object(entries) => {
            for (_, v) in entries {
                rewrite_reflect_expr(v, known, unconditional);
            }
        }
        Expr::Array(items) | Expr::Seq(items) => {
            for it in items {
                rewrite_reflect_expr(it, known, unconditional);
            }
        }
        Expr::Arrow(_, ArrowBody::Expr(b)) => {
            let mut inner = HashSet::new();
            rewrite_reflect_expr(b, &mut inner, false);
        }
        Expr::Arrow(_, ArrowBody::Block(stmts)) => {
            let mut inner = HashSet::new();
            rewrite_reflect_stmts(stmts, &mut inner);
        }
        _ => {}
    }
}

fn rewrite_reflect_stmts(stmts: &mut [Stmt], known: &mut HashSet<String>) {
    for stmt in stmts {
        match stmt {
            Stmt::ExprStmt(e) | Stmt::Throw(e) | Stmt::Return(Some(e)) => {
                rewrite_reflect_expr(e, known, true);
            }
            Stmt::Let(n, init) => {
                if let Some(e) = init {
                    rewrite_reflect_expr(e, known, true);
                }
                known.remove(n);
            }
            Stmt::Const(n, e) => {
                rewrite_reflect_expr(e, known, true);
                known.remove(n);
            }
            Stmt::Lets(decls) => {
                for (n, init) in decls {
                    if let Some(e) = init {
                        rewrite_reflect_expr(e, known, true);
                    }
                    known.remove(n);
                }
            }
            Stmt::If(cond, then_b, else_b) => {
                rewrite_reflect_expr(cond, known, true);
                let mut t_known = known.clone();
                rewrite_reflect_stmts(then_b, &mut t_known);
                let mut assigned = HashSet::new();
                collect_written_idents_stmts(then_b, &mut assigned);
                if let Some(eb) = else_b {
                    let mut e_known = known.clone();
                    rewrite_reflect_stmts(eb, &mut e_known);
                    collect_written_idents_stmts(eb, &mut assigned);
                }
                for a in assigned {
                    known.remove(&a);
                }
            }
            Stmt::Switch(disc, cases) => {
                rewrite_reflect_expr(disc, known, true);
                let mut assigned = HashSet::new();
                for c in cases {
                    for t in &mut c.tests {
                        let mut tk = known.clone();
                        rewrite_reflect_expr(t, &mut tk, false);
                    }
                    let mut ck = known.clone();
                    rewrite_reflect_stmts(&mut c.body, &mut ck);
                    collect_written_idents_stmts(&c.body, &mut assigned);
                }
                for a in assigned {
                    known.remove(&a);
                }
            }
            Stmt::Labeled(_, inner) => {
                let mut assigned = HashSet::new();
                collect_written_idents_stmt(inner, &mut assigned);
                let mut ik = known.clone();
                rewrite_reflect_stmts(std::slice::from_mut(inner.as_mut()), &mut ik);
                for a in assigned {
                    known.remove(&a);
                }
            }
            Stmt::Block(b) => {
                rewrite_reflect_stmts(b, known);
            }
            Stmt::LoopForever(_, b) => {
                let mut assigned = HashSet::new();
                collect_written_idents_stmts(b, &mut assigned);
                for a in &assigned {
                    known.remove(a);
                }
                let mut lk = known.clone();
                rewrite_reflect_stmts(b, &mut lk);
            }
            Stmt::While(t, b) => {
                let mut assigned = HashSet::new();
                collect_written_idents_expr(t, &mut assigned);
                collect_written_idents_stmts(b, &mut assigned);
                for a in &assigned {
                    known.remove(a);
                }
                let mut lk = known.clone();
                rewrite_reflect_expr(t, &mut lk, true);
                rewrite_reflect_stmts(b, &mut lk);
            }
            Stmt::TryCatch { body, handler, .. } => {
                let mut assigned = HashSet::new();
                collect_written_idents_stmts(body, &mut assigned);
                collect_written_idents_stmts(handler, &mut assigned);
                let mut bk = known.clone();
                rewrite_reflect_stmts(body, &mut bk);
                let mut hk = known.clone();
                for a in &assigned {
                    hk.remove(a);
                }
                rewrite_reflect_stmts(handler, &mut hk);
                for a in assigned {
                    known.remove(&a);
                }
            }
            Stmt::FunctionDecl { body, .. } => {
                let mut inner = HashSet::new();
                rewrite_reflect_stmts(body, &mut inner);
            }
            _ => {}
        }
    }
}

pub(super) fn optimize_reflect_get(body: &mut [Stmt]) {
    let mut known = HashSet::new();
    rewrite_reflect_stmts(body, &mut known);
}

fn is_unwindow_member(expr: &Expr, ident: &str, prop: &str) -> bool {
    matches!(
        expr,
        Expr::Member(obj, p) if p == prop && matches!(obj.as_ref(), Expr::Ident(id) if id == ident)
    )
}

fn key_starts_with_unwindow_off(key: &Expr, t: &str) -> bool {
    is_unwindow_member(key, t, rcgjs_object::ptr::OFF)
        || matches!(
            key,
            Expr::Binary(BinOp::Add, l, r)
                if is_unwindow_member(l, t, rcgjs_object::ptr::OFF) && !expr_mentions_ident(r, t)
        )
}

fn build_unwindow_fast_check(target: &str) -> Expr {
    jsast::binary(
        BinOp::And,
        jsast::binary(
            BinOp::And,
            jsast::binary(BinOp::StrictNe, jsast::id(target), jsast::null()),
            jsast::binary(
                BinOp::StrictEq,
                jsast::unary(UnOp::TypeOf, jsast::id(target)),
                jsast::string("object"),
            ),
        ),
        jsast::binary(
            BinOp::StrictNe,
            jsast::member(jsast::id(target), rcgjs_object::ptr::WINDOW),
            jsast::undefined(),
        ),
    )
}

/// Rewrites `($t = __rt.unwindow(arg[, w]), $t.$b)` in place into a zero-alloc `$w` fast path.
/// Returns `true` if rewritten.
fn rewrite_unwindow_seq_fast(seq_expr: &mut Expr, expected_t: &str) -> bool {
    let Expr::Seq(items) = seq_expr else {
        return false;
    };
    if items.len() != 2 {
        return false;
    }
    if !is_unwindow_member(&items[1], expected_t, rcgjs_object::ptr::BUF) {
        return false;
    }
    let Expr::Assign(lhs, rhs) = &mut items[0] else {
        return false;
    };
    if !matches!(lhs.as_ref(), Expr::Ident(id) if id == expected_t) {
        return false;
    }
    let Some(("unwindow", args)) = super::super::ast_util::rt_call(rhs) else {
        return false;
    };
    if args.is_empty()
        || args.len() > 2
        || expr_mentions_ident(&args[0], expected_t)
        || (args.len() == 2
            && (expr_has_side_effect(&args[1]) || expr_mentions_ident(&args[1], expected_t)))
    {
        return false;
    }
    let is_pure_ident = matches!(&args[0], Expr::Ident(p) if p != expected_t);
    let orig_rhs = std::mem::replace(rhs.as_mut(), Expr::Undefined);
    let Expr::Call(callee, mut call_args) = orig_rhs else {
        unreachable!()
    };
    if is_pure_ident {
        let p_name = match &call_args[0] {
            Expr::Ident(p) => p.clone(),
            _ => unreachable!(),
        };
        let fallback = Expr::Call(callee, call_args);
        *rhs.as_mut() = jsast::cond(
            build_unwindow_fast_check(&p_name),
            jsast::id(&p_name),
            fallback,
        );
        true
    } else {
        let arg0 = std::mem::replace(&mut call_args[0], jsast::id(expected_t));
        let fallback = Expr::Call(callee, call_args);
        let init_assign = jsast::assign(jsast::id(expected_t), arg0);
        let check_assign = jsast::assign(
            jsast::id(expected_t),
            jsast::cond(
                build_unwindow_fast_check(expected_t),
                jsast::id(expected_t),
                fallback,
            ),
        );
        let buf_read = items.pop().expect("len == 2");
        items.clear();
        items.push(init_assign);
        items.push(check_assign);
        items.push(buf_read);
        true
    }
}

fn match_unwindow_seq_temp(expr: &Expr) -> Option<&str> {
    let Expr::Seq(items) = expr else {
        return None;
    };
    if items.len() != 2 {
        return None;
    }
    let Expr::Assign(lhs, rhs) = &items[0] else {
        return None;
    };
    let Expr::Ident(t) = lhs.as_ref() else {
        return None;
    };
    if !is_unwindow_member(&items[1], t, rcgjs_object::ptr::BUF) {
        return None;
    }
    let ("unwindow", args) = super::super::ast_util::rt_call(rhs)? else {
        return None;
    };
    if args.is_empty()
        || args.len() > 2
        || expr_mentions_ident(&args[0], t)
        || (args.len() == 2 && (expr_has_side_effect(&args[1]) || expr_mentions_ident(&args[1], t)))
    {
        return None;
    }
    Some(t.as_str())
}

/// Inline zero-allocation `$w !== void 0` fast-path for non-hoisted `($t = __rt.unwindow(p),
/// $t.$b)[$t.$o + idx]` element reads/writes and split compound-assignment pairs
/// (`d1 = ($t = __rt.unwindow(p), $t.$b); d2 = $t.$o + idx;`).
///
/// Safe because `$t` is proven to have exactly 2 reads across the entire function (`$t.$b` and
/// `$t.$o`, both evaluated immediately with no intervening `$b`/`$o` mutations), never escapes,
/// and `$w` is only ever present on compiler window-slot objects `{ $b, $o, $w }`.
pub(super) fn inline_unwindow_fast_path(body: &mut [Stmt]) {
    struct ReadCounter {
        reads: HashMap<String, usize>,
        has_raw: bool,
    }
    impl Visit for ReadCounter {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            if matches!(stmt, Stmt::Raw(_)) {
                self.has_raw = true;
                return;
            }
            jsast::walk_stmt(self, stmt);
        }
        fn visit_expr(&mut self, expr: &Expr) {
            match expr {
                Expr::Raw(_) => self.has_raw = true,
                Expr::Ident(id) => {
                    *self.reads.entry(id.clone()).or_default() += 1;
                }
                Expr::Assign(lhs, rhs) => {
                    if !matches!(lhs.as_ref(), Expr::Ident(_)) {
                        self.visit_expr(lhs);
                    }
                    self.visit_expr(rhs);
                }
                _ => jsast::walk_expr(self, expr),
            }
        }
    }
    let mut counter = ReadCounter {
        reads: HashMap::new(),
        has_raw: false,
    };
    counter.visit_stmts(body);
    if counter.has_raw {
        return;
    }

    struct Rewriter<'a> {
        reads: &'a HashMap<String, usize>,
    }
    impl Rewriter<'_> {
        fn rewrite_pair_assigns(&self, first: &mut Expr, second: &Expr) {
            let Expr::Assign(lhs1, rhs1) = first else {
                return;
            };
            let Expr::Ident(d1) = lhs1.as_ref() else {
                return;
            };
            let Some(t) = match_unwindow_seq_temp(rhs1).map(str::to_owned) else {
                return;
            };
            if d1 == &t || self.reads.get(&t).copied() != Some(2) {
                return;
            }
            let Expr::Assign(lhs2, rhs2) = second else {
                return;
            };
            if !matches!(lhs2.as_ref(), Expr::Ident(d2) if d2 != &t)
                || !key_starts_with_unwindow_off(rhs2, &t)
            {
                return;
            }
            rewrite_unwindow_seq_fast(rhs1, &t);
        }
        fn rewrite_stmt_slice(&mut self, stmts: &mut [Stmt]) {
            for i in 0..stmts.len() {
                if i + 1 < stmts.len() {
                    let (head, tail) = stmts.split_at_mut(i + 1);
                    if let (Stmt::ExprStmt(e1), Stmt::ExprStmt(e2)) = (&mut head[i], &tail[0]) {
                        self.rewrite_pair_assigns(e1, e2);
                    }
                }
                self.visit_stmt_mut(&mut stmts[i]);
            }
        }
    }
    impl VisitMut for Rewriter<'_> {
        fn visit_stmt_mut(&mut self, stmt: &mut Stmt) {
            match stmt {
                Stmt::FunctionDecl { .. } => {}
                Stmt::If(c, a, b) => {
                    self.visit_expr_mut(c);
                    self.rewrite_stmt_slice(a);
                    if let Some(eb) = b {
                        self.rewrite_stmt_slice(eb);
                    }
                }
                Stmt::Block(b) | Stmt::LoopForever(_, b) => {
                    self.rewrite_stmt_slice(b);
                }
                Stmt::While(c, b) => {
                    self.visit_expr_mut(c);
                    self.rewrite_stmt_slice(b);
                }
                Stmt::Switch(d, cases) => {
                    self.visit_expr_mut(d);
                    for c in cases {
                        for t in &mut c.tests {
                            self.visit_expr_mut(t);
                        }
                        self.rewrite_stmt_slice(&mut c.body);
                    }
                }
                Stmt::TryCatch { body, handler, .. } => {
                    self.rewrite_stmt_slice(body);
                    self.rewrite_stmt_slice(handler);
                }
                _ => jsast::walk_stmt_mut(self, stmt),
            }
        }
        fn visit_expr_mut(&mut self, expr: &mut Expr) {
            if matches!(expr, Expr::Arrow(..)) {
                return;
            }
            if let Expr::Seq(items) = expr {
                for i in 0..items.len() {
                    if i + 1 < items.len() {
                        let (head, tail) = items.split_at_mut(i + 1);
                        self.rewrite_pair_assigns(&mut head[i], &tail[0]);
                    }
                }
            }
            if let Expr::Index(base, key) = expr {
                if let Some(t) = match_unwindow_seq_temp(base).map(str::to_owned) {
                    if self.reads.get(&t).copied() == Some(2)
                        && key_starts_with_unwindow_off(key, &t)
                    {
                        rewrite_unwindow_seq_fast(base, &t);
                    }
                }
            }
            jsast::walk_expr_mut(self, expr);
        }
    }

    let mut rw = Rewriter {
        reads: &counter.reads,
    };
    rw.rewrite_stmt_slice(body);
}

/// Rewrites `raw_array_to_ref` fast-path `buf.subarray(off, off + N)` branches into
/// `off === 0 && buf.length === N ? buf : buf.subarray(off, off + N)` after inline pricing
/// (`PostOptMode::SizeFirst` and `SpeedFirst`), avoiding per-access TypedArray view allocations
/// on full-buffer `Box<[T; N]>` window slots (e.g. `flate2`'s 33 KB LZ77 dictionary) without
/// inflating inline probe costs (which would prevent `Zip::next` inlining in `encoding_rs`).
pub(super) fn elide_full_length_raw_array_subarray(body: &mut [Stmt]) {
    fn is_pure_slot_atom(expr: &Expr) -> bool {
        matches!(expr, Expr::Ident(_) | Expr::Num(_))
            || matches!(
                expr,
                Expr::Member(obj, prop)
                    if matches!(obj.as_ref(), Expr::Ident(_))
                        && (prop == rcgjs_object::ptr::BUF || prop == rcgjs_object::ptr::OFF)
            )
    }

    struct Rewriter;
    impl VisitMut for Rewriter {
        fn visit_stmt_mut(&mut self, stmt: &mut Stmt) {
            if !matches!(stmt, Stmt::FunctionDecl { .. }) {
                jsast::walk_stmt_mut(self, stmt);
            }
        }
        fn visit_expr_mut(&mut self, expr: &mut Expr) {
            if matches!(expr, Expr::Arrow(..)) {
                return;
            }
            if let Expr::Cond(_, then_e, else_e) = expr {
                if let Some(("array_ref", fb_args)) = super::super::ast_util::rt_call(else_e) {
                    if let Some(Expr::Num(len_f)) = fb_args.get(1) {
                        if len_f.is_finite() && *len_f >= 1.0 && len_f.fract() == 0.0 {
                            let len_val = *len_f;
                            if let Expr::Call(callee, sub_args) = then_e.as_ref() {
                                if sub_args.len() == 2 {
                                    if let Expr::Member(buf_expr, prop) = callee.as_ref() {
                                        let off_expr = &sub_args[0];
                                        let end_matches = matches!(
                                            &sub_args[1],
                                            Expr::Binary(BinOp::Add, l, r)
                                                if l.as_ref() == off_expr
                                                    && matches!(r.as_ref(), Expr::Num(n) if *n == len_val)
                                        ) || (matches!(off_expr, Expr::Num(n) if *n == 0.0)
                                            && matches!(&sub_args[1], Expr::Num(n) if *n == len_val));
                                        if prop == "subarray"
                                            && end_matches
                                            && is_pure_slot_atom(buf_expr)
                                            && is_pure_slot_atom(off_expr)
                                        {
                                            let buf_c = (**buf_expr).clone();
                                            let off_c = off_expr.clone();
                                            let orig_sub =
                                                std::mem::replace(then_e.as_mut(), Expr::Undefined);
                                            let guard = jsast::binary(
                                                BinOp::And,
                                                jsast::binary(
                                                    BinOp::StrictEq,
                                                    off_c,
                                                    jsast::num(0.0),
                                                ),
                                                jsast::binary(
                                                    BinOp::StrictEq,
                                                    jsast::member(buf_c.clone(), "length"),
                                                    jsast::num(len_val),
                                                ),
                                            );
                                            *then_e.as_mut() = jsast::cond(guard, buf_c, orig_sub);
                                            return;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            jsast::walk_expr_mut(self, expr);
        }
    }
    Rewriter.visit_stmts_mut(body);
}

// =============================================================================================
// Straight-line non-escaping slice-literal SROA & Copy-struct array-slot swap clone elision
// =============================================================================================

fn is_zero_literal(expr: &Expr) -> bool {
    matches!(expr, Expr::Num(n) if *n == 0.0 && n.is_sign_positive())
}

fn is_pure_slice_part_expr(expr: &Expr) -> bool {
    match expr {
        Expr::Ident(_) | Expr::Num(_) => true,
        Expr::Member(obj, _) => matches!(obj.as_ref(), Expr::Ident(_)),
        _ => false,
    }
}

fn collect_read_idents_expr(expr: &Expr, out: &mut HashSet<String>) {
    struct Reader<'a>(&'a mut HashSet<String>);
    impl Visit for Reader<'_> {
        fn visit_expr(&mut self, expr: &Expr) {
            if let Expr::Ident(id) = expr {
                self.0.insert(id.clone());
                return;
            }
            jsast::walk_expr(self, expr);
        }
    }
    Reader(out).visit_expr(expr);
}

/// Checks that every occurrence of `var` in `stmts` is strictly a read of `var.$b`, `var.$o`, or
/// `var.$l` (never written, never escaping bare, never accessed via any other property).
fn slice_var_only_reads_fields(stmts: &[Stmt], var: &str) -> Option<(usize, usize, usize)> {
    struct Checker<'a> {
        var: &'a str,
        b_reads: usize,
        o_reads: usize,
        l_reads: usize,
        invalid: bool,
    }
    impl Visit for Checker<'_> {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            if self.invalid {
                return;
            }
            if matches!(stmt, Stmt::FunctionDecl { .. }) {
                if count_ident_reads_stmts(std::slice::from_ref(stmt), self.var) > 0 {
                    self.invalid = true;
                }
                return;
            }
            jsast::walk_stmt(self, stmt);
        }
        fn visit_expr(&mut self, expr: &Expr) {
            if self.invalid {
                return;
            }
            match expr {
                Expr::Arrow(..) => {
                    if count_ident_reads_expr(expr, self.var) > 0 {
                        self.invalid = true;
                    }
                }
                Expr::Assign(lhs, rhs) | Expr::CompoundAssign(_, lhs, rhs) => {
                    if matches!(lhs.as_ref(), Expr::Ident(id) if id == self.var)
                        || matches!(lhs.as_ref(), Expr::Member(o, _) if matches!(o.as_ref(), Expr::Ident(id) if id == self.var))
                    {
                        self.invalid = true;
                        return;
                    }
                    self.visit_expr(lhs);
                    self.visit_expr(rhs);
                }
                Expr::Member(obj, prop) if matches!(obj.as_ref(), Expr::Ident(id) if id == self.var) => {
                    match prop.as_str() {
                        rcgjs_object::ptr::BUF => self.b_reads += 1,
                        rcgjs_object::ptr::OFF => self.o_reads += 1,
                        rcgjs_object::ptr::LEN => self.l_reads += 1,
                        _ => self.invalid = true,
                    }
                }
                Expr::Ident(id) if id == self.var => {
                    self.invalid = true;
                }
                _ => jsast::walk_expr(self, expr),
            }
        }
    }
    let mut c = Checker {
        var,
        b_reads: 0,
        o_reads: 0,
        l_reads: 0,
        invalid: false,
    };
    for s in stmts {
        c.visit_stmt(s);
        if c.invalid {
            return None;
        }
    }
    Some((c.b_reads, c.o_reads, c.l_reads))
}

fn is_pure_math_or_sfp_callee(callee: &Expr) -> bool {
    if matches!(rt_member(callee), Some("sfp" | "slice_from_parts")) {
        return true;
    }
    matches!(
        callee,
        Expr::Member(obj, prop)
            if matches!(obj.as_ref(), Expr::Ident(id) if id == "Math")
                && matches!(
                    prop.as_str(),
                    "max" | "min" | "sqrt" | "abs" | "imul" | "floor" | "ceil" | "round" | "trunc" | "fround"
                )
    )
}

/// Returns true if `stmts` contains a non-diverging call/new (excluding pure `Math.*` / `__rt.sfp`)
/// or writes any ident in `watch_idents` or property in `watch_props`.
fn stmts_clobber_slice_parts(
    stmts: &[Stmt],
    watch_idents: &HashSet<String>,
    watch_props: &HashSet<String>,
) -> bool {
    struct Clobber<'a> {
        idents: &'a HashSet<String>,
        props: &'a HashSet<String>,
        clobbered: bool,
    }
    impl Visit for Clobber<'_> {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            if self.clobbered {
                return;
            }
            match stmt {
                Stmt::If(cond, then_b, else_b) => {
                    self.visit_expr(cond);
                    if !stmts_definitely_diverge(then_b) {
                        for s in then_b {
                            self.visit_stmt(s);
                        }
                    }
                    if let Some(eb) = else_b {
                        if !stmts_definitely_diverge(eb) {
                            for s in eb {
                                self.visit_stmt(s);
                            }
                        }
                    }
                }
                Stmt::Throw(_) | Stmt::FunctionDecl { .. } => {}
                _ => jsast::walk_stmt(self, stmt),
            }
        }
        fn visit_expr(&mut self, expr: &Expr) {
            if self.clobbered {
                return;
            }
            match expr {
                Expr::Arrow(..) => {}
                Expr::Call(callee, args) => {
                    if !is_pure_math_or_sfp_callee(callee) {
                        self.clobbered = true;
                        return;
                    }
                    for a in args {
                        self.visit_expr(a);
                    }
                }
                Expr::New(..) | Expr::Raw(_) => {
                    self.clobbered = true;
                }
                Expr::Assign(lhs, rhs) | Expr::CompoundAssign(_, lhs, rhs) => {
                    match lhs.as_ref() {
                        Expr::Ident(id) if self.idents.contains(id) => {
                            self.clobbered = true;
                            return;
                        }
                        Expr::Member(obj, prop) => {
                            if self.props.contains(prop) {
                                self.clobbered = true;
                                return;
                            }
                            self.visit_expr(obj);
                        }
                        _ => self.visit_expr(lhs),
                    }
                    self.visit_expr(rhs);
                }
                _ => jsast::walk_expr(self, expr),
            }
        }
    }
    let mut cl = Clobber {
        idents: watch_idents,
        props: watch_props,
        clobbered: false,
    };
    for s in stmts {
        cl.visit_stmt(s);
        if cl.clobbered {
            return true;
        }
    }
    false
}

fn rewrite_slice_var_fields(stmts: &mut [Stmt], var: &str, o_expr: &Expr, l_expr: &Expr) {
    struct Rewriter<'a> {
        var: &'a str,
        o_expr: &'a Expr,
        l_expr: &'a Expr,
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
            if let Expr::Member(obj, prop) = expr {
                if matches!(obj.as_ref(), Expr::Ident(id) if id == self.var) {
                    match prop.as_str() {
                        rcgjs_object::ptr::BUF => {
                            *expr = Expr::Ident(self.var.to_owned());
                            return;
                        }
                        rcgjs_object::ptr::OFF => {
                            *expr = self.o_expr.clone();
                            return;
                        }
                        rcgjs_object::ptr::LEN => {
                            *expr = self.l_expr.clone();
                            return;
                        }
                        _ => {}
                    }
                }
            }
            jsast::walk_expr_mut(self, expr);
            // Simplify `0 + x` / `x + 0` exposed when `v.$o` was `0`.
            if let Expr::Binary(BinOp::Add, l, r) = expr {
                if is_zero_literal(l) && matches!(r.as_ref(), Expr::Ident(_) | Expr::Num(_)) {
                    let keep = (**r).clone();
                    *expr = keep;
                } else if is_zero_literal(r) && matches!(l.as_ref(), Expr::Ident(_) | Expr::Num(_))
                {
                    let keep = (**l).clone();
                    *expr = keep;
                }
            }
        }
    }
    let mut rw = Rewriter {
        var,
        o_expr,
        l_expr,
    };
    for s in stmts {
        rw.visit_stmt_mut(s);
    }
}

/// Scalarizes non-escaping single-block fat-slice literals `v = { $b: b, $o: o, $l: l }` whose
/// reads across the whole function lie strictly inside the trailing statements of the same block
/// and only project `v.$b`, `v.$o`, `v.$l` (e.g. `slice::swap` inside `d3-hierarchy/enclose` and
/// `prepare`). Reuses `v` directly to hold `b`, avoiding both the wrapper object allocation and
/// redundant `a.buf` loads.
pub(super) fn sroa_straight_line_slice_lits(body: &mut Vec<Stmt>, local_names: &HashSet<String>) {
    let read_counts = tally_ident_reads_stmts(body);
    visit_local_blocks_mut(body, false, |stmts| {
        let mut i = 0usize;
        while i + 1 < stmts.len() {
            let matched = if let Stmt::ExprStmt(Expr::Assign(lhs, rhs)) = &stmts[i] {
                if let (Expr::Ident(var), Expr::Object(entries)) = (lhs.as_ref(), rhs.as_ref()) {
                    if local_names.contains(var) && entries.len() == 3 {
                        let mut b_e = None;
                        let mut o_e = None;
                        let mut l_e = None;
                        for (k, v) in entries {
                            match k.as_str() {
                                rcgjs_object::ptr::BUF => b_e = Some(v),
                                rcgjs_object::ptr::OFF => o_e = Some(v),
                                rcgjs_object::ptr::LEN => l_e = Some(v),
                                _ => {}
                            }
                        }
                        match (b_e, o_e, l_e) {
                            (Some(b), Some(o), Some(l))
                                if is_pure_slice_part_expr(b)
                                    && is_pure_slice_part_expr(o)
                                    && is_pure_slice_part_expr(l) =>
                            {
                                Some((var.clone(), b.clone(), o.clone(), l.clone()))
                            }
                            _ => None,
                        }
                    } else {
                        None
                    }
                } else {
                    None
                }
            } else {
                None
            };

            let Some((var, b_expr, o_expr, l_expr)) = matched else {
                i += 1;
                continue;
            };
            let mut part_idents = HashSet::new();
            collect_read_idents_expr(&b_expr, &mut part_idents);
            collect_read_idents_expr(&o_expr, &mut part_idents);
            collect_read_idents_expr(&l_expr, &mut part_idents);
            if part_idents.contains(&var) {
                i += 1;
                continue;
            }
            let total_reads = read_counts.get(&var).copied().unwrap_or(0);
            if total_reads == 0 {
                i += 1;
                continue;
            }
            // Find the last statement in this block before `var` is overwritten.
            let mut end_excl = i + 1;
            let mut last_read_excl = i + 1;
            while end_excl < stmts.len() {
                let mut written = HashSet::new();
                collect_written_idents_stmt(&stmts[end_excl], &mut written);
                if written.contains(&var) {
                    break;
                }
                if count_ident_reads_stmts(&stmts[end_excl..=end_excl], &var) > 0 {
                    last_read_excl = end_excl + 1;
                }
                end_excl += 1;
            }
            let window = &stmts[i + 1..last_read_excl];
            if count_ident_reads_stmts(window, &var) != total_reads {
                i += 1;
                continue;
            }
            let Some((_, o_reads, l_reads)) = slice_var_only_reads_fields(window, &var) else {
                i += 1;
                continue;
            };
            // Never duplicate property loads like `a.len` or `a.off` multiple times.
            if (matches!(l_expr, Expr::Member(..)) && l_reads > 1)
                || (matches!(o_expr, Expr::Member(..)) && o_reads > 1)
            {
                i += 1;
                continue;
            }
            // `var = b_expr` evaluates `b_expr` immediately at `stmts[i]`, so only `o_expr` and
            // `l_expr` need to remain unclobbered up to the last statement reading `var.$o`/`var.$l`.
            let mut last_o_read_excl = i + 1;
            let mut last_l_read_excl = i + 1;
            for (rel, st) in window.iter().enumerate() {
                if let Some((_, o_r, l_r)) =
                    slice_var_only_reads_fields(std::slice::from_ref(st), &var)
                {
                    if o_r > 0 {
                        last_o_read_excl = i + 1 + rel + 1;
                    }
                    if l_r > 0 {
                        last_l_read_excl = i + 1 + rel + 1;
                    }
                }
            }
            let part_clobbered = |expr: &Expr, end: usize| -> bool {
                if end <= i + 1 {
                    return false;
                }
                let mut idents = HashSet::new();
                collect_read_idents_expr(expr, &mut idents);
                let mut props = HashSet::new();
                if let Expr::Member(_, p) = expr {
                    props.insert(p.clone());
                }
                if idents.is_empty() && props.is_empty() {
                    return false;
                }
                stmts_clobber_slice_parts(&stmts[i + 1..end], &idents, &props)
            };
            if part_clobbered(&o_expr, last_o_read_excl)
                || part_clobbered(&l_expr, last_l_read_excl)
            {
                i += 1;
                continue;
            }
            stmts[i] = jsast::assign_stmt(Expr::Ident(var.clone()), b_expr);
            rewrite_slice_var_fields(&mut stmts[i + 1..last_read_excl], &var, &o_expr, &l_expr);
            i += 1;
        }
    });
    sroa_straight_line_single_field_lits(body, local_names);
}

fn single_field_expr_only_reads_key(expr: &Expr, var: &str, key: &str) -> bool {
    struct Check<'a> {
        var: &'a str,
        key: &'a str,
        invalid: bool,
    }
    impl Visit for Check<'_> {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            if self.invalid {
                return;
            }
            if matches!(stmt, Stmt::FunctionDecl { .. }) {
                if count_ident_reads_stmts(std::slice::from_ref(stmt), self.var) > 0 {
                    self.invalid = true;
                }
                return;
            }
            jsast::walk_stmt(self, stmt);
        }
        fn visit_expr(&mut self, expr: &Expr) {
            if self.invalid {
                return;
            }
            match expr {
                Expr::Arrow(..) => {
                    if count_ident_reads_expr(expr, self.var) > 0 {
                        self.invalid = true;
                    }
                }
                Expr::Assign(lhs, rhs) | Expr::CompoundAssign(_, lhs, rhs) => {
                    if matches!(lhs.as_ref(), Expr::Ident(id) if id == self.var)
                        || matches!(lhs.as_ref(), Expr::Member(o, _) if matches!(o.as_ref(), Expr::Ident(id) if id == self.var))
                        || matches!(lhs.as_ref(), Expr::Index(o, _) if matches!(o.as_ref(), Expr::Ident(id) if id == self.var))
                    {
                        self.invalid = true;
                        return;
                    }
                    self.visit_expr(lhs);
                    self.visit_expr(rhs);
                }
                // Method calls `var.k(...)` bind `this = var` and must not be scalarized.
                Expr::Call(callee, args) => {
                    if matches!(
                        callee.as_ref(),
                        Expr::Member(obj, _) if matches!(obj.as_ref(), Expr::Ident(id) if id == self.var)
                    ) {
                        self.invalid = true;
                        return;
                    }
                    self.visit_expr(callee);
                    for arg in args {
                        self.visit_expr(arg);
                    }
                }
                Expr::Member(obj, prop) if matches!(obj.as_ref(), Expr::Ident(id) if id == self.var) => {
                    if prop != self.key {
                        self.invalid = true;
                    }
                }
                Expr::Ident(id) if id == self.var => {
                    self.invalid = true;
                }
                _ => jsast::walk_expr(self, expr),
            }
        }
    }
    let mut c = Check {
        var,
        key,
        invalid: false,
    };
    c.visit_expr(expr);
    !c.invalid
}

fn single_field_stmts_only_read_key(stmts: &[Stmt], var: &str, key: &str) -> bool {
    struct StmtCheck<'a> {
        var: &'a str,
        key: &'a str,
        invalid: bool,
    }
    impl Visit for StmtCheck<'_> {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            if self.invalid {
                return;
            }
            if matches!(stmt, Stmt::FunctionDecl { .. }) {
                if count_ident_reads_stmts(std::slice::from_ref(stmt), self.var) > 0 {
                    self.invalid = true;
                }
                return;
            }
            jsast::walk_stmt(self, stmt);
        }
        fn visit_expr(&mut self, expr: &Expr) {
            if !self.invalid && !single_field_expr_only_reads_key(expr, self.var, self.key) {
                self.invalid = true;
            }
        }
    }
    let mut c = StmtCheck {
        var,
        key,
        invalid: false,
    };
    for s in stmts {
        c.visit_stmt(s);
        if c.invalid {
            return false;
        }
    }
    true
}

fn replace_single_field_reads_expr(expr: &mut Expr, var: &str, key: &str, repl: &Expr) {
    struct Replacer<'a> {
        var: &'a str,
        key: &'a str,
        repl: &'a Expr,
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
            if let Expr::Member(obj, prop) = expr {
                if prop == self.key && matches!(obj.as_ref(), Expr::Ident(id) if id == self.var) {
                    *expr = self.repl.clone();
                    return;
                }
            }
            jsast::walk_expr_mut(self, expr);
        }
    }
    Replacer { var, key, repl }.visit_expr_mut(expr);
}

fn replace_single_field_reads_stmts(stmts: &mut [Stmt], var: &str, key: &str, repl: &Expr) {
    struct Replacer<'a> {
        var: &'a str,
        key: &'a str,
        repl: &'a Expr,
    }
    impl VisitMut for Replacer<'_> {
        fn visit_stmt_mut(&mut self, stmt: &mut Stmt) {
            if !matches!(stmt, Stmt::FunctionDecl { .. }) {
                jsast::walk_stmt_mut(self, stmt);
            }
        }
        fn visit_expr_mut(&mut self, expr: &mut Expr) {
            replace_single_field_reads_expr(expr, self.var, self.key, self.repl);
        }
    }
    let mut r = Replacer { var, key, repl };
    for s in stmts {
        r.visit_stmt_mut(s);
    }
}

fn visit_blocks_tracking_try_mut(
    stmts: &mut Vec<Stmt>,
    in_try: bool,
    f: &mut impl FnMut(&mut Vec<Stmt>, bool),
) {
    for stmt in stmts.iter_mut() {
        match stmt {
            Stmt::FunctionDecl { .. } => {}
            Stmt::If(_, tb, eb) => {
                visit_blocks_tracking_try_mut(tb, in_try, f);
                if let Some(e) = eb {
                    visit_blocks_tracking_try_mut(e, in_try, f);
                }
            }
            Stmt::Switch(_, cases) => {
                for c in cases {
                    visit_blocks_tracking_try_mut(&mut c.body, in_try, f);
                }
            }
            Stmt::Labeled(_, inner) => {
                let mut tmp = vec![std::mem::replace(inner.as_mut(), Stmt::Block(Vec::new()))];
                visit_blocks_tracking_try_mut(&mut tmp, in_try, f);
                **inner = tmp.pop().expect("labeled inner");
            }
            Stmt::LoopForever(_, b) | Stmt::While(_, b) | Stmt::Block(b) => {
                visit_blocks_tracking_try_mut(b, in_try, f);
            }
            Stmt::TryCatch { body, handler, .. } => {
                visit_blocks_tracking_try_mut(body, true, f);
                visit_blocks_tracking_try_mut(handler, in_try, f);
            }
            _ => {}
        }
    }
    f(stmts, in_try);
}

fn is_pure_single_field_forward_val(expr: &Expr) -> bool {
    is_pure_slice_part_expr(expr) || is_pure_atom(expr)
}

fn can_forward_single_field_into_stmt(
    stmts: &[Stmt],
    def_idx: usize,
    read_idx: usize,
    final_overwrite_reads_var: bool,
    val_expr: &Expr,
) -> bool {
    if stmts_have_any_loop(&stmts[read_idx..=read_idx]) {
        return false;
    }
    let mut idents = HashSet::new();
    collect_read_idents_expr(val_expr, &mut idents);
    let mut props = HashSet::new();
    if let Expr::Member(_, prop) = val_expr {
        props.insert(prop.clone());
    }
    if idents.is_empty() && props.is_empty() {
        return true;
    }
    if stmts_clobber_slice_parts(&stmts[def_idx + 1..read_idx], &idents, &props) {
        return false;
    }
    if final_overwrite_reads_var {
        if let Stmt::ExprStmt(Expr::Assign(_, rhs)) = &stmts[read_idx] {
            return !stmts_clobber_slice_parts(
                &[Stmt::ExprStmt(rhs.as_ref().clone())],
                &idents,
                &props,
            );
        }
        return false;
    }
    match &stmts[read_idx] {
        Stmt::ExprStmt(Expr::Assign(lhs, rhs)) if matches!(lhs.as_ref(), Expr::Ident(_)) => {
            !stmts_clobber_slice_parts(&[Stmt::ExprStmt(rhs.as_ref().clone())], &idents, &props)
        }
        _ => !stmts_clobber_slice_parts(&stmts[read_idx..=read_idx], &idents, &props),
    }
}

/// Scalarizes non-escaping single-field fresh object literals (`a2 = { _0: h._0 }` in `regex/$e3`,
/// newtype wrappers, etc.) when every use in the dominating window is strictly a non-callee
/// property read `a2._0` and `a2` is either dead outside the window or unconditionally overwritten
/// before any block exit. When `a2._0` is read once and `val` is a pure atom / `obj.prop`
/// unclobbered at the use site (outside loops), forwards `val` directly and deletes `a2 = ...`;
/// otherwise scalarizes `a2 = val;` in place so the wrapper allocation disappears unconditionally.
fn sroa_straight_line_single_field_lits(body: &mut Vec<Stmt>, local_names: &HashSet<String>) {
    if any_local_stmt(body, |s| matches!(s, Stmt::Raw(_)))
        || any_local_expr_in_stmts(body, |e| matches!(e, Expr::Raw(_)))
    {
        return;
    }
    let closure_captured =
        collect_closure_captured(body, local_names, ClosureShadowMode::Conservative);
    let mut read_counts = tally_ident_reads_stmts(body);

    visit_blocks_tracking_try_mut(body, false, &mut |stmts, in_try| {
        let mut i = 0usize;
        while i + 1 < stmts.len() {
            let matched = match &stmts[i] {
                Stmt::ExprStmt(Expr::Assign(lhs, rhs)) => match (lhs.as_ref(), rhs.as_ref()) {
                    (Expr::Ident(var), Expr::Object(entries))
                        if local_names.contains(var)
                            && !closure_captured.contains(var)
                            && entries.len() == 1
                            && entries[0].0 != "__proto__" =>
                    {
                        Some((var.clone(), entries[0].0.clone(), entries[0].1.clone()))
                    }
                    _ => None,
                },
                _ => None,
            };
            let Some((var, key, val_expr)) = matched else {
                i += 1;
                continue;
            };
            let mut end_excl = i + 1;
            let mut last_read_excl = i + 1;
            let mut window_reads = 0usize;
            let mut overwritten_at_end = false;
            let mut final_overwrite_reads_var = false;
            let mut has_non_throw_exit_before_end = false;
            while end_excl < stmts.len() {
                let mut written = HashSet::new();
                collect_written_idents_stmt(&stmts[end_excl], &mut written);
                if written.contains(&var) {
                    if let Stmt::ExprStmt(Expr::Assign(lhs, rhs)) = &stmts[end_excl] {
                        if matches!(lhs.as_ref(), Expr::Ident(id) if id == &var)
                            && !expr_writes_ident(rhs, &var)
                        {
                            let rhs_reads = count_ident_reads_expr(rhs, &var);
                            if rhs_reads == 0 {
                                overwritten_at_end = true;
                            } else if single_field_expr_only_reads_key(rhs, &var, &key) {
                                overwritten_at_end = true;
                                final_overwrite_reads_var = true;
                                window_reads += rhs_reads;
                            }
                        }
                    }
                    break;
                }
                let r = count_ident_reads_stmts(&stmts[end_excl..=end_excl], &var);
                if r > 0 {
                    window_reads += r;
                    last_read_excl = end_excl + 1;
                }
                if stmt_may_exit_non_throw(&stmts[end_excl]) {
                    has_non_throw_exit_before_end = true;
                }
                end_excl += 1;
            }
            let total_reads = read_counts.get(&var).copied().unwrap_or(0);
            if window_reads == 0 {
                i += 1;
                continue;
            }
            let all_fn_reads_in_window = window_reads == total_reads;
            let dead_at_overwrite = overwritten_at_end && !in_try && !has_non_throw_exit_before_end;
            if (!all_fn_reads_in_window && !dead_at_overwrite)
                || !single_field_stmts_only_read_key(&stmts[i + 1..last_read_excl], &var, &key)
            {
                i += 1;
                continue;
            }

            if window_reads == 1
                && !expr_mentions_ident(&val_expr, &var)
                && is_pure_single_field_forward_val(&val_expr)
            {
                let read_idx = if final_overwrite_reads_var {
                    end_excl
                } else {
                    last_read_excl - 1
                };
                if can_forward_single_field_into_stmt(
                    stmts,
                    i,
                    read_idx,
                    final_overwrite_reads_var,
                    &val_expr,
                ) {
                    if final_overwrite_reads_var {
                        if let Stmt::ExprStmt(Expr::Assign(_, rhs)) = &mut stmts[read_idx] {
                            replace_single_field_reads_expr(rhs, &var, &key, &val_expr);
                        }
                    } else {
                        replace_single_field_reads_stmts(
                            &mut stmts[read_idx..=read_idx],
                            &var,
                            &key,
                            &val_expr,
                        );
                    }
                    if let Some(c) = read_counts.get_mut(&var) {
                        *c = c.saturating_sub(1);
                    }
                    stmts.remove(i);
                    continue;
                }
            }

            let scalar_repl = Expr::Ident(var.clone());
            stmts[i] = jsast::assign_stmt(Expr::Ident(var.clone()), val_expr);
            replace_single_field_reads_stmts(
                &mut stmts[i + 1..last_read_excl],
                &var,
                &key,
                &scalar_repl,
            );
            if final_overwrite_reads_var {
                if let Stmt::ExprStmt(Expr::Assign(_, rhs)) = &mut stmts[end_excl] {
                    replace_single_field_reads_expr(rhs, &var, &key, &scalar_repl);
                }
            }
            i += 1;
        }
    });
}

fn match_index_read_assign(stmt: &Stmt) -> Option<(&str, &Expr, &Expr)> {
    let Stmt::ExprStmt(Expr::Assign(lhs, rhs)) = stmt else {
        return None;
    };
    let Expr::Ident(dst) = lhs.as_ref() else {
        return None;
    };
    let Expr::Index(buf, idx) = rhs.as_ref() else {
        return None;
    };
    if is_pure_slice_part_expr(buf) && is_pure_index_expr(idx) {
        Some((dst.as_str(), buf.as_ref(), idx.as_ref()))
    } else {
        None
    }
}

fn match_field_extract_assign(expr: &Expr, src_var: &str) -> Option<(String, String)> {
    let Expr::Assign(lhs, rhs) = expr else {
        return None;
    };
    let Expr::Ident(dst) = lhs.as_ref() else {
        return None;
    };
    let Expr::Member(obj, prop) = rhs.as_ref() else {
        return None;
    };
    if matches!(obj.as_ref(), Expr::Ident(id) if id == src_var) {
        Some((prop.clone(), dst.clone()))
    } else {
        None
    }
}

/// Elides redundant object-clone allocations in `Copy`-struct array-slot swaps:
/// ```js
/// T = buf[i];
/// f0 = T.k0, f1 = T.k1, ...;
/// U = buf[j];
/// buf[i] = { k0: U.k0, k1: U.k1, ... };
/// buf[j] = { k0: f0, k1: f1, ... };
/// ```
/// Rewrites to `T = buf[i]; U = buf[j]; buf[i] = U; buf[j] = T;` whenever `T`, `U`, and all `f_m`
/// have zero reads outside the swap window and both object literals share the exact extracted key
/// set. Preserves unique element ownership in `buf` (and handles `i === j` identically) with zero
/// heap allocations.
pub(super) fn elide_copy_struct_swap_clones(body: &mut Vec<Stmt>, local_names: &HashSet<String>) {
    let read_counts = tally_ident_reads_stmts(body);
    visit_local_blocks_mut(body, false, |stmts| {
        let mut i = 0usize;
        while i + 4 < stmts.len() {
            let Some((t_var, buf1, idx1)) = match_index_read_assign(&stmts[i]) else {
                i += 1;
                continue;
            };
            if !local_names.contains(t_var) {
                i += 1;
                continue;
            }
            // Collect `f_m = T.key_m` extractions (either one `Expr::Seq` or consecutive `ExprStmt`s).
            let mut extracted: HashMap<String, String> = HashMap::new();
            let mut temp_set: HashSet<String> = HashSet::new();
            let mut next_idx = i + 1;
            let mut ok = true;
            if let Stmt::ExprStmt(Expr::Seq(items)) = &stmts[next_idx] {
                if items.is_empty() {
                    ok = false;
                } else {
                    for it in items {
                        if let Some((prop, tmp)) = match_field_extract_assign(it, t_var) {
                            if !local_names.contains(&tmp)
                                || tmp == t_var
                                || extracted.contains_key(&prop)
                                || !temp_set.insert(tmp.clone())
                            {
                                ok = false;
                                break;
                            }
                            extracted.insert(prop, tmp);
                        } else {
                            ok = false;
                            break;
                        }
                    }
                    next_idx += 1;
                }
            } else {
                while next_idx + 3 <= stmts.len() {
                    if let Stmt::ExprStmt(e) = &stmts[next_idx] {
                        if let Some((prop, tmp)) = match_field_extract_assign(e, t_var) {
                            if !local_names.contains(&tmp)
                                || tmp == t_var
                                || extracted.contains_key(&prop)
                                || !temp_set.insert(tmp.clone())
                            {
                                ok = false;
                                break;
                            }
                            extracted.insert(prop, tmp);
                            next_idx += 1;
                            continue;
                        }
                    }
                    break;
                }
            }
            if !ok || extracted.is_empty() || next_idx + 2 >= stmts.len() {
                i += 1;
                continue;
            }
            let Some((u_var, buf2, idx2)) = match_index_read_assign(&stmts[next_idx]) else {
                i += 1;
                continue;
            };
            if !local_names.contains(u_var)
                || u_var == t_var
                || temp_set.contains(u_var)
                || buf2 != buf1
            {
                i += 1;
                continue;
            }
            // Verify `buf[idx1] = { k0: U.k0, ... }` and `buf[idx2] = { k0: f0, ... }`.
            let (
                Stmt::ExprStmt(Expr::Assign(w1_lhs, w1_rhs)),
                Stmt::ExprStmt(Expr::Assign(w2_lhs, w2_rhs)),
            ) = (&stmts[next_idx + 1], &stmts[next_idx + 2])
            else {
                i += 1;
                continue;
            };
            let (Expr::Index(wb1, wi1), Expr::Object(obj1)) = (w1_lhs.as_ref(), w1_rhs.as_ref())
            else {
                i += 1;
                continue;
            };
            let (Expr::Index(wb2, wi2), Expr::Object(obj2)) = (w2_lhs.as_ref(), w2_rhs.as_ref())
            else {
                i += 1;
                continue;
            };
            if wb1.as_ref() != buf1
                || wi1.as_ref() != idx1
                || wb2.as_ref() != buf1
                || wi2.as_ref() != idx2
                || obj1.len() != extracted.len()
                || obj2.len() != extracted.len()
            {
                i += 1;
                continue;
            }
            let obj1_ok = obj1.iter().all(|(k, v)| {
                extracted.contains_key(k)
                    && matches!(v, Expr::Member(o, p) if p == k && matches!(o.as_ref(), Expr::Ident(id) if id == u_var))
            });
            let obj2_ok = obj2.iter().all(|(k, v)| {
                extracted
                    .get(k)
                    .is_some_and(|tmp| matches!(v, Expr::Ident(id) if id == tmp))
            });
            if !obj1_ok || !obj2_ok {
                i += 1;
                continue;
            }
            // Ensure neither `buf`, `idx1`, nor `idx2` mentions `T`, `U`, or any `f_m`, and
            // `T`, `U`, and all `f_m` are dead outside this swap window.
            let mut addr_idents = HashSet::new();
            collect_read_idents_expr(buf1, &mut addr_idents);
            collect_read_idents_expr(idx1, &mut addr_idents);
            collect_read_idents_expr(idx2, &mut addr_idents);
            if addr_idents.contains(t_var)
                || addr_idents.contains(u_var)
                || temp_set.iter().any(|tmp| addr_idents.contains(tmp))
            {
                i += 1;
                continue;
            }
            let n_fields = extracted.len();
            if read_counts.get(t_var).copied().unwrap_or(0) != n_fields
                || read_counts.get(u_var).copied().unwrap_or(0) != n_fields
                || temp_set
                    .iter()
                    .any(|tmp| read_counts.get(tmp).copied().unwrap_or(0) != 1)
            {
                i += 1;
                continue;
            }

            let t_name = t_var.to_owned();
            let u_name = u_var.to_owned();
            let buf_c = buf1.clone();
            let idx1_c = idx1.clone();
            let idx2_c = idx2.clone();
            let repl = vec![
                jsast::assign_stmt(
                    Expr::Ident(t_name.clone()),
                    jsast::index(buf_c.clone(), idx1_c.clone()),
                ),
                jsast::assign_stmt(
                    Expr::Ident(u_name.clone()),
                    jsast::index(buf_c.clone(), idx2_c.clone()),
                ),
                jsast::assign_stmt(jsast::index(buf_c.clone(), idx1_c), Expr::Ident(u_name)),
                jsast::assign_stmt(jsast::index(buf_c, idx2_c), Expr::Ident(t_name)),
            ];
            stmts.splice(i..next_idx + 3, repl);
            i += 4;
        }
    });
}

// =============================================================================================
// Dominating `__rt.tail_ref(x).$p` CSE (halves `Rc<[T]>` clone/drop `tail_ref` + WeakMap cost)
// =============================================================================================

fn match_tail_ref_p(expr: &Expr) -> Option<&str> {
    let Expr::Member(obj, prop) = expr else {
        return None;
    };
    if prop != rcgjs_object::ptr::PTR {
        return None;
    }
    let Expr::Call(callee, args) = obj.as_ref() else {
        return None;
    };
    if rt_member(callee) == Some("tail_ref") && args.len() == 1 {
        if let Expr::Ident(x) = &args[0] {
            return Some(x.as_str());
        }
    }
    None
}

/// Finds the first `__rt.tail_ref(x).$p` evaluated unconditionally before any potentially
/// clobbering side effect in `expr`.
fn first_unconditional_tail_ref_p_expr(expr: &Expr) -> Option<String> {
    if let Some(x) = match_tail_ref_p(expr) {
        return Some(x.to_owned());
    }
    match expr {
        Expr::Assign(lhs, rhs) => match lhs.as_ref() {
            Expr::Ident(_) => first_unconditional_tail_ref_p_expr(rhs),
            Expr::Member(obj, _) => first_unconditional_tail_ref_p_expr(obj),
            _ => None,
        },
        Expr::Member(obj, _) | Expr::Unary(_, obj) => first_unconditional_tail_ref_p_expr(obj),
        Expr::Binary(op, l, r) => {
            if let Some(found) = first_unconditional_tail_ref_p_expr(l) {
                return Some(found);
            }
            if !matches!(op, BinOp::And | BinOp::Or) && !expr_has_side_effect(l) {
                return first_unconditional_tail_ref_p_expr(r);
            }
            None
        }
        Expr::Cond(c, _, _) => first_unconditional_tail_ref_p_expr(c),
        Expr::Object(entries) => {
            for (_, v) in entries {
                if let Some(found) = first_unconditional_tail_ref_p_expr(v) {
                    return Some(found);
                }
                if expr_has_side_effect(v) {
                    break;
                }
            }
            None
        }
        _ => None,
    }
}

fn expr_barriers_tail_ref(expr: &Expr, target_x: &str) -> bool {
    struct Barrier<'a> {
        x: &'a str,
        hit: bool,
    }
    impl Visit for Barrier<'_> {
        fn visit_expr(&mut self, expr: &Expr) {
            if self.hit {
                return;
            }
            if match_tail_ref_p(expr) == Some(self.x) {
                return;
            }
            match expr {
                Expr::Arrow(..) => {}
                Expr::Call(callee, args) => {
                    let pure_rt = matches!(
                        rt_member(callee),
                        Some("ptr_align_mask" | "addr" | "tail_ref")
                    );
                    if !pure_rt && !is_pure_math_or_sfp_callee(callee) {
                        self.hit = true;
                        return;
                    }
                    for a in args {
                        self.visit_expr(a);
                    }
                }
                Expr::New(..) | Expr::Raw(_) => {
                    self.hit = true;
                }
                Expr::Assign(lhs, rhs) | Expr::CompoundAssign(_, lhs, rhs) => {
                    match lhs.as_ref() {
                        Expr::Ident(id) if id == self.x => {
                            self.hit = true;
                            return;
                        }
                        Expr::Index(..) => {
                            self.hit = true;
                            return;
                        }
                        Expr::Member(obj, prop) => {
                            if matches!(
                                prop.as_str(),
                                rcgjs_object::ptr::PTR
                                    | rcgjs_object::ptr::BUF
                                    | rcgjs_object::ptr::OFF
                            ) {
                                self.hit = true;
                                return;
                            }
                            self.visit_expr(obj);
                        }
                        _ => {}
                    }
                    self.visit_expr(rhs);
                }
                _ => jsast::walk_expr(self, expr),
            }
        }
    }
    let mut b = Barrier {
        x: target_x,
        hit: false,
    };
    b.visit_expr(expr);
    b.hit
}

/// Reuses `b = __rt.tail_ref(c).$p` when `c` aliases `slot.$b[slot.$o]` or `obj.ptr`, eliminating
/// redundant `tail_ref` lookups on the aliased expression (e.g. `Rc::drop`).
fn reuse_slot_alias_tail_ref(body: &mut Vec<Stmt>) {
    visit_local_blocks_mut(body, false, |stmts| {
        let mut i = 0usize;
        while i + 2 < stmts.len() {
            let slot_alias = if let Stmt::ExprStmt(Expr::Assign(lhs, rhs)) = &stmts[i] {
                if let Expr::Ident(c_var) = lhs.as_ref() {
                    match rhs.as_ref() {
                        Expr::Index(b, o)
                            if matches!(
                                (b.as_ref(), o.as_ref()),
                                (Expr::Member(b_obj, bp), Expr::Member(o_obj, op))
                                    if bp == rcgjs_object::ptr::BUF
                                        && op == rcgjs_object::ptr::OFF
                                        && matches!(b_obj.as_ref(), Expr::Ident(_))
                                        && b_obj == o_obj
                            ) =>
                        {
                            let Expr::Member(b_obj, _) = b.as_ref() else {
                                unreachable!()
                            };
                            let Expr::Ident(base) = b_obj.as_ref() else {
                                unreachable!()
                            };
                            Some((c_var.clone(), base.clone(), rhs.as_ref().clone()))
                        }
                        Expr::Member(obj, prop) if prop == "ptr" => {
                            if let Expr::Ident(base) = obj.as_ref() {
                                Some((c_var.clone(), base.clone(), rhs.as_ref().clone()))
                            } else {
                                None
                            }
                        }
                        _ => None,
                    }
                } else {
                    None
                }
            } else {
                None
            };
            let Some((c_var, base_var, alias_expr)) = slot_alias else {
                i += 1;
                continue;
            };
            let tail_bind = if let Stmt::ExprStmt(Expr::Assign(lhs, rhs)) = &stmts[i + 1] {
                if let Expr::Ident(b_var) = lhs.as_ref() {
                    if match_tail_ref_p(rhs) == Some(c_var.as_str())
                        && b_var != &c_var
                        && b_var != &base_var
                    {
                        Some(b_var.clone())
                    } else {
                        None
                    }
                } else {
                    None
                }
            } else {
                None
            };
            let Some(b_var) = tail_bind else {
                i += 1;
                continue;
            };
            let t_alias = jsast::member(
                jsast::rt_call("tail_ref", vec![alias_expr]),
                rcgjs_object::ptr::PTR,
            );
            let t_c = jsast::member(
                jsast::rt_call("tail_ref", vec![jsast::id(&c_var)]),
                rcgjs_object::ptr::PTR,
            );
            let repl = Expr::Ident(b_var.clone());
            for stmt in &mut stmts[i + 2..] {
                match stmt {
                    Stmt::ExprStmt(e) => {
                        if expr_barriers_tail_ref(e, &c_var)
                            || expr_barriers_tail_ref(e, &base_var)
                            || expr_barriers_tail_ref(e, &b_var)
                        {
                            break;
                        }
                        replace_expr_eq_in_expr(e, &t_alias, &repl);
                        replace_expr_eq_in_expr(e, &t_c, &repl);
                        fold_expr(e);
                    }
                    Stmt::If(cond, _, _) => {
                        if !expr_barriers_tail_ref(cond, &c_var)
                            && !expr_barriers_tail_ref(cond, &base_var)
                            && !expr_barriers_tail_ref(cond, &b_var)
                        {
                            replace_expr_eq_in_expr(cond, &t_alias, &repl);
                            replace_expr_eq_in_expr(cond, &t_c, &repl);
                            fold_expr(cond);
                        }
                        break;
                    }
                    _ => break,
                }
            }
            i += 1;
        }
    });
}

/// Caches repeated `__rt.tail_ref(x).$p` calls on an unchanged identifier `x` (or aliased slot /
/// `.ptr` expression `a.$b[a.$o]` / `a.ptr`) across consecutive unbarriered statements, folds any
/// exposed constant field projections (`{ weak: { $b: _tr, $o: "weak" }, strong: ... }.weak`),
/// and scalarizes non-escaping single-block 2-field `{ $b: obj, $o: "prop" }` slot wrappers.
pub(super) fn cse_tail_ref_props(
    body: &mut Vec<Stmt>,
    local_names: &mut HashSet<String>,
    extra_decls: &mut Vec<(String, Option<Expr>)>,
) {
    let has_tail_ref = any_local_expr_in_stmts(
        body,
        |e| matches!(e, Expr::Call(c, _) if rt_member(c) == Some("tail_ref")),
    );
    if !has_tail_ref {
        return;
    }

    // Pre-pass A: `if ((_ap = __rt.tail_ref(a.ptr).$p, ...)) { c = a.ptr; ... __rt.tail_ref(c).$p ... }`
    // Reuse `_ap` inside the `then` block while `a` / `c` remain unmodified (eliminates redundant
    // `tail_ref` calls in `Weak::drop` after `lower_addr_nonaligned_const_eq`).
    visit_local_blocks_mut(body, false, |stmts| {
        for stmt in stmts.iter_mut() {
            let Stmt::If(Expr::Seq(arms), tb, _) = stmt else {
                continue;
            };
            let Some(Expr::Assign(lhs, rhs)) = arms.first() else {
                continue;
            };
            let Expr::Ident(ap_var) = lhs.as_ref() else {
                continue;
            };
            let Expr::Member(tr_call, ptr_p) = rhs.as_ref() else {
                continue;
            };
            if ptr_p != rcgjs_object::ptr::PTR {
                continue;
            }
            let Expr::Call(callee, args) = tr_call.as_ref() else {
                continue;
            };
            if rt_member(callee) != Some("tail_ref") || args.len() != 1 {
                continue;
            }
            let src_expr = args[0].clone();
            let mut src_idents = HashSet::new();
            collect_read_idents_expr(&src_expr, &mut src_idents);
            if src_idents.is_empty() || src_idents.contains(ap_var) {
                continue;
            }
            if arms[1..].iter().any(|a| {
                src_idents.iter().any(|id| expr_barriers_tail_ref(a, id))
                    || expr_barriers_tail_ref(a, ap_var)
            }) {
                continue;
            }
            let mut aliased_idents: Vec<String> = Vec::new();
            if let Expr::Ident(id) = &src_expr {
                aliased_idents.push(id.clone());
            }
            let repl = Expr::Ident(ap_var.clone());
            for inner in tb.iter_mut() {
                match inner {
                    Stmt::ExprStmt(e) => {
                        if let Expr::Assign(il, ir) = e {
                            if let Expr::Ident(alias) = il.as_ref() {
                                if ir.as_ref() == &src_expr && alias != ap_var {
                                    aliased_idents.push(alias.clone());
                                    continue;
                                }
                            }
                        }
                        if expr_barriers_tail_ref(e, ap_var)
                            || src_idents.iter().any(|id| expr_barriers_tail_ref(e, id))
                        {
                            break;
                        }
                        let t_src = jsast::member(
                            jsast::rt_call("tail_ref", vec![src_expr.clone()]),
                            rcgjs_object::ptr::PTR,
                        );
                        replace_expr_eq_in_expr(e, &t_src, &repl);
                        for alias in &aliased_idents {
                            let t_a = jsast::member(
                                jsast::rt_call("tail_ref", vec![jsast::id(alias)]),
                                rcgjs_object::ptr::PTR,
                            );
                            replace_expr_eq_in_expr(e, &t_a, &repl);
                        }
                        fold_expr(e);
                        let mut w = HashSet::new();
                        collect_written_idents_expr(e, &mut w);
                        aliased_idents.retain(|a| !w.contains(a));
                    }
                    _ => break,
                }
            }
        }
    });

    // Pre-pass B: `c = slot.$b[slot.$o]; b = __rt.tail_ref(c).$p; ... if (__rt.tail_ref(slot.$b[slot.$o]).$p...)`
    // Reuses `b` directly in `Rc::drop` (`$l`), cutting `tail_ref` calls in half with zero new locals.
    reuse_slot_alias_tail_ref(body);

    visit_local_blocks_mut(body, false, |stmts| {
        let mut i = 0usize;
        while i < stmts.len() {
            let Some(x) = (match &stmts[i] {
                Stmt::ExprStmt(e) => first_unconditional_tail_ref_p_expr(e),
                _ => None,
            }) else {
                i += 1;
                continue;
            };
            let target = jsast::member(
                jsast::rt_call("tail_ref", vec![jsast::id(x.clone())]),
                rcgjs_object::ptr::PTR,
            );
            let mut end_incl = i;
            let mut tail_if_cond_only = false;
            let mut total_hits = 0usize;
            for (j, stmt) in stmts.iter().enumerate().skip(i) {
                match stmt {
                    Stmt::ExprStmt(e) => {
                        if expr_barriers_tail_ref(e, &x) {
                            if j == i {
                                total_hits = 0;
                            }
                            break;
                        }
                        let hits = count_expr_eq_in_expr(e, &target);
                        if hits > 0 {
                            total_hits += hits;
                            end_incl = j;
                        }
                    }
                    Stmt::If(cond, _, _) if j > i => {
                        if !expr_barriers_tail_ref(cond, &x) {
                            let hits = count_expr_eq_in_expr(cond, &target);
                            if hits > 0 {
                                total_hits += hits;
                                end_incl = j;
                                tail_if_cond_only = true;
                            }
                        }
                        break;
                    }
                    _ => break,
                }
            }
            if total_hits < 2 {
                i += 1;
                continue;
            }
            let tmp = alloc_fresh_local(local_names, extra_decls, "_tr");
            let repl = Expr::Ident(tmp.clone());
            for (j, stmt) in stmts[i..=end_incl].iter_mut().enumerate() {
                let abs = i + j;
                if tail_if_cond_only && abs == end_incl {
                    if let Stmt::If(cond, _, _) = stmt {
                        replace_expr_eq_in_expr(cond, &target, &repl);
                        fold_expr(cond);
                    }
                } else {
                    replace_expr_eq_in_stmt(stmt, &target, &repl);
                    if let Stmt::ExprStmt(e) = stmt {
                        fold_expr(e);
                    }
                }
            }
            stmts.insert(i, jsast::assign_stmt(repl, target));
            i = end_incl + 2;
        }
    });

    // Post-pass: scalarize non-escaping single-block 2-field `{ $b: obj, $o: "prop" }` slot
    // wrappers exposed by `{ weak: { $b: _ap, $o: "weak" }, strong: ... }.weak` folding.
    let read_counts = tally_ident_reads_stmts(body);
    visit_local_blocks_mut(body, false, |stmts| {
        let mut i = 0usize;
        while i + 1 < stmts.len() {
            let slot_lit = if let Stmt::ExprStmt(Expr::Assign(lhs, rhs)) = &stmts[i] {
                if let (Expr::Ident(var), Expr::Object(entries)) = (lhs.as_ref(), rhs.as_ref()) {
                    if local_names.contains(var) && entries.len() == 2 {
                        let mut b_id = None;
                        let mut o_str = None;
                        for (k, v) in entries {
                            if k == rcgjs_object::ptr::BUF {
                                if let Expr::Ident(id) = v {
                                    b_id = Some(id.clone());
                                }
                            } else if k == rcgjs_object::ptr::OFF {
                                if let Expr::Str(s) = v {
                                    o_str = Some(s.clone());
                                }
                            }
                        }
                        match (b_id, o_str) {
                            (Some(b), Some(o)) if b != *var => Some((var.clone(), b, o)),
                            _ => None,
                        }
                    } else {
                        None
                    }
                } else {
                    None
                }
            } else {
                None
            };
            let Some((var, base, prop)) = slot_lit else {
                i += 1;
                continue;
            };
            let total_reads = read_counts.get(&var).copied().unwrap_or(0);
            if total_reads == 0 || total_reads % 2 != 0 {
                i += 1;
                continue;
            }
            let target = jsast::index(
                jsast::member(jsast::id(&var), rcgjs_object::ptr::BUF),
                jsast::member(jsast::id(&var), rcgjs_object::ptr::OFF),
            );
            let mut end_excl = i + 1;
            let mut last_read_excl = i + 1;
            let mut slot_hits = 0usize;
            let mut base_clobbered = false;
            while end_excl < stmts.len() {
                let mut written = HashSet::new();
                collect_written_idents_stmt(&stmts[end_excl], &mut written);
                if written.contains(&var) {
                    break;
                }
                let hits = count_expr_eq_in_stmt(&stmts[end_excl], &target);
                if hits > 0 {
                    if base_clobbered {
                        slot_hits = 0;
                        break;
                    }
                    slot_hits += hits;
                    last_read_excl = end_excl + 1;
                }
                if written.contains(&base) {
                    base_clobbered = true;
                }
                end_excl += 1;
            }
            if slot_hits * 2 != total_reads
                || count_ident_reads_stmts(&stmts[i + 1..last_read_excl], &var) != total_reads
            {
                i += 1;
                continue;
            }
            let repl = jsast::member(jsast::id(&base), prop);
            for st in &mut stmts[i + 1..last_read_excl] {
                replace_expr_eq_deep_in_stmt(st, &target, &repl);
            }
            stmts.remove(i);
        }
    });

    // Final alias pass: re-run slot-alias `tail_ref` reuse now that the main CSE + slot-SROA
    // passes have exposed `c = a.$b[a.$o]; b = __rt.tail_ref(c).$p; ... __rt.tail_ref(a.$b[a.$o]).$p`
    // in `Rc::drop` (`$l` / `$dm`).
    reuse_slot_alias_tail_ref(body);
}

// =============================================================================================
// Immutable SoA column-load hoisting & pure index-load sinking past short-circuit guards
// =============================================================================================

fn is_soa_col_prop(prop: &str) -> bool {
    prop.len() >= 2 && prop.starts_with('f') && prop.as_bytes()[1..].iter().all(u8::is_ascii_digit)
}

fn stmts_have_any_loop(stmts: &[Stmt]) -> bool {
    struct LoopFinder(bool);
    impl Visit for LoopFinder {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            if self.0 || matches!(stmt, Stmt::FunctionDecl { .. }) {
                return;
            }
            if stmt.as_loop().is_some() {
                self.0 = true;
                return;
            }
            jsast::walk_stmt(self, stmt);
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

/// Checks whether `stmts` contains any non-pure, non-diverging call/new or writes any SoA column
/// property `.f<N>`.
fn stmts_impure_or_writes_soa_prop(stmts: &[Stmt]) -> bool {
    struct Scan(bool);
    impl Visit for Scan {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            if self.0 || matches!(stmt, Stmt::FunctionDecl { .. }) {
                return;
            }
            if let Stmt::If(cond, tb, eb) = stmt {
                self.visit_expr(cond);
                if !stmts_definitely_diverge(tb) {
                    for s in tb {
                        self.visit_stmt(s);
                    }
                }
                if let Some(e) = eb {
                    if !stmts_definitely_diverge(e) {
                        for s in e {
                            self.visit_stmt(s);
                        }
                    }
                }
                return;
            }
            if matches!(stmt, Stmt::Throw(_)) {
                return;
            }
            jsast::walk_stmt(self, stmt);
        }
        fn visit_expr(&mut self, expr: &Expr) {
            if self.0 || matches!(expr, Expr::Arrow(..)) {
                return;
            }
            match expr {
                Expr::Call(callee, args) => {
                    if !is_pure_math_or_sfp_callee(callee) {
                        self.0 = true;
                        return;
                    }
                    for a in args {
                        self.visit_expr(a);
                    }
                }
                Expr::New(..) | Expr::Raw(_) => {
                    self.0 = true;
                }
                Expr::Assign(lhs, rhs) | Expr::CompoundAssign(_, lhs, rhs) => {
                    if let Expr::Member(_, prop) = lhs.as_ref() {
                        if is_soa_col_prop(prop) {
                            self.0 = true;
                            return;
                        }
                    }
                    self.visit_expr(lhs);
                    self.visit_expr(rhs);
                }
                _ => jsast::walk_expr(self, expr),
            }
        }
    }
    let mut s = Scan(false);
    for st in stmts {
        s.visit_stmt(st);
        if s.0 {
            return true;
        }
    }
    false
}

/// Collects `(obj, prop)` pairs for SoA column reads `obj.f<N>` inside `stmts`, tracking how many
/// occur inside a loop vs overall.
fn collect_soa_member_reads(
    stmts: &[Stmt],
    in_loop: bool,
    counts: &mut HashMap<(String, String), (usize, usize)>,
) {
    struct Collector<'a> {
        in_loop: bool,
        counts: &'a mut HashMap<(String, String), (usize, usize)>,
    }
    impl Visit for Collector<'_> {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            if matches!(stmt, Stmt::FunctionDecl { .. }) {
                return;
            }
            if stmt.as_loop().is_some() {
                let prev = self.in_loop;
                self.in_loop = true;
                jsast::walk_stmt(self, stmt);
                self.in_loop = prev;
                return;
            }
            jsast::walk_stmt(self, stmt);
        }
        fn visit_expr(&mut self, expr: &Expr) {
            if matches!(expr, Expr::Arrow(..)) {
                return;
            }
            if let Expr::Member(obj, prop) = expr {
                if is_soa_col_prop(prop) {
                    if let Expr::Ident(name) = obj.as_ref() {
                        let entry = self
                            .counts
                            .entry((name.clone(), prop.clone()))
                            .or_insert((0, 0));
                        entry.0 += 1;
                        if self.in_loop {
                            entry.1 += 1;
                        }
                        return;
                    }
                }
            }
            jsast::walk_expr(self, expr);
        }
    }
    let mut c = Collector { in_loop, counts };
    for s in stmts {
        c.visit_stmt(s);
    }
}

/// Hoists invariant SoA column loads (`obj.f0`, `obj.f1`, ..., `obj.f8`) out of call-free loops
/// (and to function entry for `immutable_slices` parameters in call-free leaf functions like
/// `earcut`'s `is_ear_hashed_sl` and `filter_points`), including columns read only once per loop
/// iteration (`a.f5`, `a.f6`, `a.f7`).
pub(super) fn hoist_immutable_soa_props(
    body: &mut Vec<Stmt>,
    immutable_slices: &HashSet<String>,
    local_names: &mut HashSet<String>,
    extra_decls: &mut Vec<(String, Option<Expr>)>,
) {
    if !stmts_have_any_loop(body) {
        return;
    }

    // Phase 1: Whole-function hoisting for `immutable_slices` parameters or identifiers already
    // unconditionally dereferenced via `.f<N>` at top-level function entry in pure call-free leaf
    // functions (unifies column loads across multiple sibling loops, e.g. `earcut` `is_ear_hashed_sl`).
    let mut fn_written = HashSet::new();
    collect_written_idents_stmts(body, &mut fn_written);
    let mut entry_deref_objs: HashSet<String> = immutable_slices.clone();
    for stmt in body.iter() {
        match stmt {
            Stmt::Lets(_) | Stmt::Let(_, None) => continue,
            Stmt::ExprStmt(e) => {
                struct EntryDeref<'a>(&'a mut HashSet<String>);
                impl Visit for EntryDeref<'_> {
                    fn visit_expr(&mut self, expr: &Expr) {
                        match expr {
                            Expr::Arrow(..) | Expr::Cond(..) => {}
                            Expr::Binary(BinOp::And | BinOp::Or, l, _) => self.visit_expr(l),
                            Expr::Member(obj, prop) => {
                                if is_soa_col_prop(prop) {
                                    if let Expr::Ident(id) = obj.as_ref() {
                                        self.0.insert(id.clone());
                                    }
                                }
                                self.visit_expr(obj);
                            }
                            _ => jsast::walk_expr(self, expr),
                        }
                    }
                }
                EntryDeref(&mut entry_deref_objs).visit_expr(e);
            }
            _ => break,
        }
    }
    if !entry_deref_objs.is_empty() && !stmts_impure_or_writes_soa_prop(body) {
        let mut counts = HashMap::new();
        collect_soa_member_reads(body, false, &mut counts);
        let mut to_hoist: Vec<(String, String)> = counts
            .into_iter()
            .filter_map(|((obj, prop), (total, loop_hits))| {
                if entry_deref_objs.contains(&obj)
                    && !fn_written.contains(&obj)
                    && (loop_hits >= 1 || total >= 2)
                {
                    Some((obj, prop))
                } else {
                    None
                }
            })
            .collect();
        to_hoist.sort();
        if !to_hoist.is_empty() {
            let insert_at = body
                .iter()
                .take_while(|s| matches!(s, Stmt::Lets(_) | Stmt::Let(_, None)))
                .count();
            let mut prefix = Vec::with_capacity(to_hoist.len());
            for (obj, prop) in to_hoist {
                let tmp = alloc_fresh_local(local_names, extra_decls, "_tr");
                let target = jsast::member(Expr::Ident(obj), prop);
                let repl = Expr::Ident(tmp);
                for stmt in &mut body[insert_at..] {
                    replace_expr_eq_deep_in_stmt(stmt, &target, &repl);
                }
                prefix.push(jsast::assign_stmt(repl, target));
            }
            body.splice(insert_at..insert_at, prefix);
        }
    }

    // Phase 2: Per-loop hoisting for any pure call-free loop whose SoA object `obj` is already
    // proven non-null (either in `immutable_slices` or dereferenced before the loop in the same
    // block) and invariant in the loop.
    visit_local_blocks_mut(body, false, |stmts| {
        let mut known_non_null: HashSet<String> = immutable_slices.clone();
        let mut i = 0usize;
        while i < stmts.len() {
            if stmts[i].as_loop().is_some() {
                let is_clean = match stmts[i].as_loop() {
                    Some(lr) => {
                        let cond_ok = lr.cond.is_none_or(|c| {
                            !stmts_impure_or_writes_soa_prop(&[Stmt::ExprStmt(c.clone())])
                        });
                        cond_ok && !stmts_impure_or_writes_soa_prop(lr.body)
                    }
                    None => false,
                };
                if is_clean {
                    let mut loop_written = HashSet::new();
                    collect_written_idents_stmt(&stmts[i], &mut loop_written);
                    let mut counts = HashMap::new();
                    collect_soa_member_reads(std::slice::from_ref(&stmts[i]), true, &mut counts);
                    let mut to_hoist: Vec<(String, String)> = counts
                        .into_iter()
                        .filter_map(|((obj, prop), (total, _))| {
                            if known_non_null.contains(&obj)
                                && !loop_written.contains(&obj)
                                && total >= 1
                            {
                                Some((obj, prop))
                            } else {
                                None
                            }
                        })
                        .collect();
                    to_hoist.sort();
                    if !to_hoist.is_empty() {
                        let mut prefix = Vec::with_capacity(to_hoist.len());
                        for (obj, prop) in to_hoist {
                            let tmp = alloc_fresh_local(local_names, extra_decls, "_tr");
                            let target = jsast::member(Expr::Ident(obj), prop);
                            let repl = Expr::Ident(tmp);
                            replace_expr_eq_deep_in_stmt(&mut stmts[i], &target, &repl);
                            prefix.push(jsast::assign_stmt(repl, target));
                        }
                        let added = prefix.len();
                        stmts.splice(i..i, prefix);
                        i += added + 1;
                        continue;
                    }
                }
                let mut written = HashSet::new();
                collect_written_idents_stmt(&stmts[i], &mut written);
                for w in written {
                    known_non_null.remove(&w);
                }
                i += 1;
                continue;
            }
            // Track objects already unconditionally dereferenced via `obj.f<N>` or `obj.buf`.
            if let Stmt::ExprStmt(e) = &stmts[i] {
                let mut deref_objs = HashSet::new();
                struct DerefCollector<'a>(&'a mut HashSet<String>);
                impl Visit for DerefCollector<'_> {
                    fn visit_expr(&mut self, expr: &Expr) {
                        match expr {
                            Expr::Arrow(..) | Expr::Cond(..) => {}
                            Expr::Binary(BinOp::And | BinOp::Or, l, _) => self.visit_expr(l),
                            Expr::Member(obj, prop) => {
                                if is_soa_col_prop(prop) || prop == "buf" {
                                    if let Expr::Ident(id) = obj.as_ref() {
                                        self.0.insert(id.clone());
                                    }
                                }
                                self.visit_expr(obj);
                            }
                            _ => jsast::walk_expr(self, expr),
                        }
                    }
                }
                DerefCollector(&mut deref_objs).visit_expr(e);
                let mut written = HashSet::new();
                collect_written_idents_stmt(&stmts[i], &mut written);
                for w in &written {
                    known_non_null.remove(w);
                }
                for obj in deref_objs {
                    if !written.contains(&obj) {
                        known_non_null.insert(obj);
                    }
                }
                // `x = v.buf` where `v` is dereferenced also proves `x` non-null if `x.fN` is used
                // later, and any `x.fN` read unconditionally marks `x`.
            } else {
                let mut written = HashSet::new();
                collect_written_idents_stmt(&stmts[i], &mut written);
                for w in written {
                    known_non_null.remove(&w);
                }
            }
            i += 1;
        }
    });
}

fn flatten_and_terms(expr: &Expr, out: &mut Vec<Expr>) {
    if let Expr::Binary(BinOp::And, l, r) = expr {
        flatten_and_terms(l, out);
        flatten_and_terms(r, out);
    } else {
        out.push(expr.clone());
    }
}

fn join_and_terms(terms: &[Expr]) -> Expr {
    let mut iter = terms.iter().cloned();
    let first = iter.next().expect("non-empty and terms");
    iter.fold(first, |acc, next| jsast::binary(BinOp::And, acc, next))
}

/// Sinks a pure array/TypedArray element load `l = arr[idx]` past the independent prefix of an
/// immediately following short-circuit conjunction guard:
/// ```js
/// l = arr[idx];
/// [label: {] if (C1 && C2) { B } [}]
/// ```
/// ->
/// ```js
/// if (C1) { l = arr[idx]; [label: {] if (C2) { B } [}] }
/// ```
/// when `l` is dead outside the guarded statement, `arr` is proven non-null (already indexed at
/// top-level entry of the function and never reassigned), and `C1` is pure and does not mention
/// `l` or mutate `arr`/`idx`. Eliminates ~85% of second-column `Float64Array` loads on bbox misses
/// in SoA loops (`earcut`'s `is_ear_hashed_sl`).
pub(super) fn sink_pure_index_load_past_guard(body: &mut Vec<Stmt>, local_names: &HashSet<String>) {
    let read_counts = tally_ident_reads_stmts(body);
    let mut fn_written = HashSet::new();
    collect_written_idents_stmts(body, &mut fn_written);

    // Collect identifiers guaranteed non-null because they are unconditionally indexed at top-level
    // function entry before the first loop/branch, and never reassigned afterwards.
    let mut entry_indexed: HashSet<String> = HashSet::new();
    let mut assigned_once_arrs: HashSet<String> = HashSet::new();
    let mut write_counts: HashMap<String, usize> = HashMap::new();
    visit_local_writes_stmts(body, |name, kind, _| {
        if !matches!(kind, LocalWrite::LetUninit) {
            *write_counts.entry(name.to_owned()).or_insert(0) += 1;
        }
    });
    for stmt in body.iter() {
        match stmt {
            Stmt::Lets(_) | Stmt::Let(_, None) => continue,
            Stmt::ExprStmt(e) => {
                struct IdxFinder<'a>(&'a mut HashSet<String>);
                impl Visit for IdxFinder<'_> {
                    fn visit_expr(&mut self, expr: &Expr) {
                        match expr {
                            Expr::Arrow(..) | Expr::Cond(..) => {}
                            Expr::Binary(BinOp::And | BinOp::Or, l, _) => self.visit_expr(l),
                            Expr::Index(arr, idx) => {
                                if let Expr::Ident(id) = arr.as_ref() {
                                    self.0.insert(id.clone());
                                }
                                self.visit_expr(arr);
                                self.visit_expr(idx);
                            }
                            _ => jsast::walk_expr(self, expr),
                        }
                    }
                }
                IdxFinder(&mut entry_indexed).visit_expr(e);
                if let Expr::Assign(lhs, rhs) = e {
                    if let (Expr::Ident(name), Expr::Member(_, prop)) = (lhs.as_ref(), rhs.as_ref())
                    {
                        if is_soa_col_prop(prop)
                            && write_counts.get(name).copied().unwrap_or(0) == 1
                        {
                            assigned_once_arrs.insert(name.clone());
                        }
                    }
                }
            }
            _ => break,
        }
    }
    let proven_non_null_arrs: HashSet<String> = entry_indexed
        .into_iter()
        .filter(|id| !fn_written.contains(id) || assigned_once_arrs.contains(id))
        .collect();
    if proven_non_null_arrs.is_empty() {
        return;
    }

    visit_local_blocks_mut(body, false, |stmts| {
        let mut i = 0usize;
        while i + 1 < stmts.len() {
            let load = if let Stmt::ExprStmt(Expr::Assign(lhs, rhs)) = &stmts[i] {
                if let (Expr::Ident(l_var), Expr::Index(arr, idx)) = (lhs.as_ref(), rhs.as_ref()) {
                    let idx_ok = match idx.as_ref() {
                        Expr::Ident(ix) => ix != l_var,
                        Expr::Binary(BinOp::UShr | BinOp::BitOr, inner, k) => {
                            matches!(inner.as_ref(), Expr::Ident(ix) if ix != l_var)
                                && matches!(k.as_ref(), Expr::Num(n) if *n == 0.0)
                        }
                        _ => false,
                    };
                    if local_names.contains(l_var)
                        && matches!(arr.as_ref(), Expr::Ident(a) if proven_non_null_arrs.contains(a) && a != l_var)
                        && idx_ok
                    {
                        Some((l_var.clone(), rhs.as_ref().clone()))
                    } else {
                        None
                    }
                } else {
                    None
                }
            } else {
                None
            };
            let Some((l_var, load_rhs)) = load else {
                i += 1;
                continue;
            };
            let total_reads = read_counts.get(&l_var).copied().unwrap_or(0);
            if total_reads == 0
                || count_ident_reads_stmts(&stmts[i + 1..=i + 1], &l_var) != total_reads
            {
                i += 1;
                continue;
            }
            // Match `if (cond) { then_b }` or `label: { if (cond) { then_b } }`.
            let (opt_label, cond_ref) = match &stmts[i + 1] {
                Stmt::If(cond, _, None) => (None, cond),
                Stmt::Labeled(lbl, inner) => match inner.as_ref() {
                    Stmt::Block(inner_stmts) => match inner_stmts.as_slice() {
                        [Stmt::If(cond, _, None)] => (Some(lbl.clone()), cond),
                        _ => {
                            i += 1;
                            continue;
                        }
                    },
                    _ => {
                        i += 1;
                        continue;
                    }
                },
                _ => {
                    i += 1;
                    continue;
                }
            };
            let mut terms = Vec::new();
            flatten_and_terms(cond_ref, &mut terms);
            let mut prefix_len = 0usize;
            while prefix_len < terms.len() {
                let t = &terms[prefix_len];
                if expr_has_side_effect(t) || count_ident_reads_expr(t, &l_var) > 0 {
                    break;
                }
                prefix_len += 1;
            }
            if prefix_len == 0 || prefix_len == terms.len() {
                i += 1;
                continue;
            }
            let prefix_cond = join_and_terms(&terms[..prefix_len]);
            let rest_cond = join_and_terms(&terms[prefix_len..]);
            let load_stmt = jsast::assign_stmt(Expr::Ident(l_var), load_rhs);
            let inner_guard = match opt_label {
                None => {
                    let Stmt::If(_, then_b, None) = stmts[i + 1].clone() else {
                        unreachable!()
                    };
                    Stmt::If(rest_cond, then_b, None)
                }
                Some(lbl) => {
                    let Stmt::Labeled(_, inner) = stmts[i + 1].clone() else {
                        unreachable!()
                    };
                    let Stmt::Block(mut inner_stmts) = *inner else {
                        unreachable!()
                    };
                    let Stmt::If(_, then_b, None) = inner_stmts.pop().expect("if") else {
                        unreachable!()
                    };
                    Stmt::Labeled(
                        lbl,
                        Box::new(Stmt::Block(vec![Stmt::If(rest_cond, then_b, None)])),
                    )
                }
            };
            stmts.splice(
                i..i + 2,
                std::iter::once(Stmt::If(prefix_cond, vec![load_stmt, inner_guard], None)),
            );
            i += 1;
        }
    });
}

// =============================================================================================
// D3: Post-loop-versioning dead local store & invariant copy cleanup
// =============================================================================================

fn is_trivially_pure_rhs(expr: &Expr) -> bool {
    matches!(
        expr,
        Expr::Ident(_) | Expr::Num(_) | Expr::Str(_) | Expr::Bool(_) | Expr::Null | Expr::Undefined
    )
}

fn stmts_have_nested_closure(stmts: &[Stmt]) -> bool {
    struct Finder(bool);
    impl Visit for Finder {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            if self.0 {
                return;
            }
            if matches!(stmt, Stmt::FunctionDecl { .. }) {
                self.0 = true;
                return;
            }
            jsast::walk_stmt(self, stmt);
        }
        fn visit_expr(&mut self, expr: &Expr) {
            if self.0 {
                return;
            }
            if matches!(expr, Expr::Arrow(..)) {
                self.0 = true;
                return;
            }
            jsast::walk_expr(self, expr);
        }
    }
    let mut f = Finder(false);
    for s in stmts {
        f.visit_stmt(s);
        if f.0 {
            return true;
        }
    }
    false
}

fn visit_in_loop_blocks_mut(
    stmts: &mut Vec<Stmt>,
    in_loop: bool,
    f: &mut impl FnMut(&mut Vec<Stmt>),
) {
    if in_loop {
        f(stmts);
    }
    for stmt in stmts.iter_mut() {
        match stmt {
            Stmt::FunctionDecl { .. } => {}
            Stmt::While(_, b) | Stmt::LoopForever(_, b) => visit_in_loop_blocks_mut(b, true, f),
            Stmt::If(_, tb, eb) => {
                visit_in_loop_blocks_mut(tb, in_loop, f);
                if let Some(e) = eb {
                    visit_in_loop_blocks_mut(e, in_loop, f);
                }
            }
            Stmt::Block(b) => visit_in_loop_blocks_mut(b, in_loop, f),
            Stmt::Labeled(_, inner) => {
                let mut tmp = vec![std::mem::replace(inner.as_mut(), Stmt::Block(Vec::new()))];
                visit_in_loop_blocks_mut(&mut tmp, in_loop, f);
                **inner = tmp.pop().expect("labeled inner");
            }
            Stmt::Switch(_, cases) => {
                for c in cases {
                    visit_in_loop_blocks_mut(&mut c.body, in_loop, f);
                }
            }
            Stmt::TryCatch { body, handler, .. } => {
                visit_in_loop_blocks_mut(body, in_loop, f);
                visit_in_loop_blocks_mut(handler, in_loop, f);
            }
            _ => {}
        }
    }
}

/// Removes dead trivially-pure local assignments inside loops (`aL = l; aR = 0; X = e;` left behind
/// after `version_checked_loops` strips bounds checks) and propagates single-assignment
fn match_single_write_local_copy(
    stmt: &Stmt,
    local_names: &HashSet<String>,
    writes: &HashMap<String, usize>,
) -> Option<(String, String)> {
    let Stmt::ExprStmt(Expr::Assign(lhs, rhs)) = stmt else {
        return None;
    };
    let (Expr::Ident(dst), Expr::Ident(src)) = (lhs.as_ref(), rhs.as_ref()) else {
        return None;
    };
    (dst != src
        && local_names.contains(dst)
        && local_names.contains(src)
        && writes.get(dst).copied().unwrap_or(0) == 1)
        .then(|| (dst.clone(), src.clone()))
}

/// Drops dead pure local assignments inside loops and propagates single-write
/// local-to-local copies (`W = k;`) across trailing statements where `k` is not rewritten.
pub(super) fn cleanup_dead_local_assigns_and_loop_copies(
    body: &mut Vec<Stmt>,
    local_names: &HashSet<String>,
) {
    if !stmts_have_any_loop(body) {
        return;
    }
    // Round 1-2: drop unread pure local assignments inside loops (including inside `Expr::Seq`).
    for _ in 0..2 {
        let read_counts = tally_ident_reads_stmts(body);
        let mut removed_any = false;
        visit_in_loop_blocks_mut(body, false, &mut |stmts| {
            let mut i = 0usize;
            while i < stmts.len() {
                match &mut stmts[i] {
                    Stmt::ExprStmt(Expr::Assign(lhs, rhs)) => {
                        if let Expr::Ident(name) = lhs.as_ref() {
                            if local_names.contains(name)
                                && read_counts.get(name).copied().unwrap_or(0) == 0
                                && is_trivially_pure_rhs(rhs)
                            {
                                stmts.remove(i);
                                removed_any = true;
                                continue;
                            }
                        }
                    }
                    Stmt::ExprStmt(Expr::Seq(arms)) => {
                        let before = arms.len();
                        arms.retain(|arm| {
                            if let Expr::Assign(lhs, rhs) = arm {
                                if let Expr::Ident(name) = lhs.as_ref() {
                                    if local_names.contains(name)
                                        && read_counts.get(name).copied().unwrap_or(0) == 0
                                        && is_trivially_pure_rhs(rhs)
                                    {
                                        return false;
                                    }
                                }
                            }
                            true
                        });
                        if arms.len() != before {
                            removed_any = true;
                            if arms.is_empty() {
                                stmts.remove(i);
                                continue;
                            } else if arms.len() == 1 {
                                let sole = arms.pop().expect("single arm");
                                stmts[i] = Stmt::ExprStmt(sole);
                            }
                        }
                    }
                    _ => {}
                }
                i += 1;
            }
        });
        if !removed_any {
            break;
        }
    }

    // Subpass 2: propagate single-assign local copy `dst = src;` within its block when `dst` is
    // written once globally, all reads lie in the trailing statements, and `src` is not rewritten
    // before the last read of `dst`.
    let mut write_counts: HashMap<String, usize> = HashMap::new();
    visit_local_writes_stmts(body, |name, kind, _| {
        if !matches!(kind, LocalWrite::LetUninit) {
            *write_counts.entry(name.to_owned()).or_insert(0) += 1;
        }
    });
    let read_counts = tally_ident_reads_stmts(body);
    visit_in_loop_blocks_mut(body, false, &mut |stmts| {
        let mut i = 0usize;
        while i + 1 < stmts.len() {
            let Some((dst, src)) =
                match_single_write_local_copy(&stmts[i], local_names, &write_counts)
            else {
                i += 1;
                continue;
            };
            let total_reads = read_counts.get(&dst).copied().unwrap_or(0);
            if total_reads == 0 {
                stmts.remove(i);
                continue;
            }
            let mut last_read_excl = i + 1;
            for j in i + 1..stmts.len() {
                if count_ident_reads_stmts(&stmts[j..=j], &dst) > 0 {
                    last_read_excl = j + 1;
                }
            }
            let window = &stmts[i + 1..last_read_excl];
            if count_ident_reads_stmts(window, &dst) != total_reads
                || stmts_have_nested_closure(window)
            {
                i += 1;
                continue;
            }
            let mut src_written = HashSet::new();
            collect_written_idents_stmts(window, &mut src_written);
            if src_written.contains(&src) {
                i += 1;
                continue;
            }
            let target = Expr::Ident(dst);
            let repl = Expr::Ident(src);
            for st in &mut stmts[i + 1..last_read_excl] {
                replace_expr_eq_deep_in_stmt(st, &target, &repl);
            }
            stmts.remove(i);
        }
    });

    // Subpass 3: Clean up dead stores and single-assign copies specific to the fast branch of
    // versioned loops (`if (guard) { FAST_LOOP } else { SLOW_LOOP }`): locals read ONLY inside
    // `SLOW_LOOP` (bounds-check temps like `U = N`, `W = e`) are dead inside `FAST_LOOP`, and
    // loop-invariant copies `V = k` written once inside `FAST_LOOP` can be replaced with `k`.
    let read_counts = tally_ident_reads_stmts(body);
    visit_local_blocks_mut(body, false, |stmts| {
        for stmt in stmts.iter_mut() {
            let Stmt::If(_, tb, Some(eb)) = stmt else {
                continue;
            };
            if !stmts_have_any_loop(tb) || !stmts_have_any_loop(eb) {
                continue;
            }
            let else_reads = tally_ident_reads_stmts(eb);
            let mut fast_writes: HashMap<String, usize> = HashMap::new();
            visit_local_writes_stmts(tb, |name, kind, _| {
                if !matches!(kind, LocalWrite::LetUninit) {
                    *fast_writes.entry(name.to_owned()).or_insert(0) += 1;
                }
            });
            // Drop assignments in `tb` whose target local is read ONLY inside `eb` (0 reads in
            // `tb` or anywhere outside `eb`).
            for _ in 0..2 {
                let fast_reads = tally_ident_reads_stmts(tb);
                let mut changed = false;
                visit_in_loop_blocks_mut(tb, false, &mut |blk| {
                    let mut i = 0usize;
                    while i < blk.len() {
                        let is_dead_in_fast = |name: &str, rhs: &Expr| -> bool {
                            local_names.contains(name)
                                && is_trivially_pure_rhs(rhs)
                                && fast_reads.get(name).copied().unwrap_or(0) == 0
                                && else_reads.get(name).copied().unwrap_or(0)
                                    == read_counts.get(name).copied().unwrap_or(0)
                        };
                        match &mut blk[i] {
                            Stmt::ExprStmt(Expr::Assign(lhs, rhs)) => {
                                if let Expr::Ident(name) = lhs.as_ref() {
                                    if is_dead_in_fast(name, rhs) {
                                        blk.remove(i);
                                        changed = true;
                                        continue;
                                    }
                                }
                            }
                            Stmt::ExprStmt(Expr::Seq(arms)) => {
                                let before = arms.len();
                                arms.retain(|arm| {
                                    if let Expr::Assign(lhs, rhs) = arm {
                                        if let Expr::Ident(name) = lhs.as_ref() {
                                            if is_dead_in_fast(name, rhs) {
                                                return false;
                                            }
                                        }
                                    }
                                    true
                                });
                                if arms.len() != before {
                                    changed = true;
                                    if arms.is_empty() {
                                        blk.remove(i);
                                        continue;
                                    } else if arms.len() == 1 {
                                        let sole = arms.pop().expect("single arm");
                                        blk[i] = Stmt::ExprStmt(sole);
                                    }
                                }
                            }
                            _ => {}
                        }
                        i += 1;
                    }
                });
                if !changed {
                    break;
                }
            }
            // Propagate single-write local copies `dst = src;` inside `tb` when all reads of
            // `dst` in `tb` lie in the trailing statements of the same block, all remaining reads
            // globally lie in `eb`, and `src` is never written before the last read of `dst`.
            let fast_reads = tally_ident_reads_stmts(tb);
            visit_in_loop_blocks_mut(tb, false, &mut |blk| {
                let mut i = 0usize;
                while i + 1 < blk.len() {
                    let Some((dst, src)) =
                        match_single_write_local_copy(&blk[i], local_names, &fast_writes)
                    else {
                        i += 1;
                        continue;
                    };
                    let fr = fast_reads.get(&dst).copied().unwrap_or(0);
                    let er = else_reads.get(&dst).copied().unwrap_or(0);
                    let tr = read_counts.get(&dst).copied().unwrap_or(0);
                    if fr == 0 || fr + er != tr {
                        i += 1;
                        continue;
                    }
                    let mut last_read_excl = i + 1;
                    for j in i + 1..blk.len() {
                        if count_ident_reads_stmts(&blk[j..=j], &dst) > 0 {
                            last_read_excl = j + 1;
                        }
                    }
                    let window = &blk[i + 1..last_read_excl];
                    if count_ident_reads_stmts(window, &dst) != fr
                        || stmts_have_nested_closure(window)
                    {
                        i += 1;
                        continue;
                    }
                    let mut src_written = HashSet::new();
                    collect_written_idents_stmts(window, &mut src_written);
                    if src_written.contains(&src) {
                        i += 1;
                        continue;
                    }
                    let target = Expr::Ident(dst);
                    let repl = Expr::Ident(src);
                    for st in &mut blk[i + 1..last_read_excl] {
                        replace_expr_eq_deep_in_stmt(st, &target, &repl);
                    }
                    blk.remove(i);
                }
            });
        }
    });
}

// =============================================================================================
// D4: Pre-reserved counted `Vec::push` loop hoisting & grow-check elimination
// =============================================================================================

fn is_nv_grow_helper(name: &str) -> bool {
    matches!(
        name,
        "nv_grow_u8"
            | "nv_grow_i8"
            | "nv_grow_u16"
            | "nv_grow_i16"
            | "nv_grow_u32"
            | "nv_grow_i32"
            | "nv_grow_f32"
            | "nv_grow_f64"
            | "nv_grow_one_arr"
            | "nv_grow_one_ta"
    )
}

/// Matches the 4-statement native-Vec push sequence at `stmts[pos..pos + 4]`:
/// ```js
/// q = vec.len;
/// if (q === vec.buf.length) __rt.nv_grow_*(vec, ...);
/// vec.buf[q] = val;
/// vec.len = q + 1;
/// ```
fn match_nv_push_at(stmts: &[Stmt], pos: usize) -> Option<(String, String, Expr)> {
    if pos + 4 > stmts.len() {
        return None;
    }
    let Stmt::ExprStmt(Expr::Assign(l0, r0)) = &stmts[pos] else {
        return None;
    };
    let (Expr::Ident(q), Expr::Member(v0, p0)) = (l0.as_ref(), r0.as_ref()) else {
        return None;
    };
    let Expr::Ident(vec) = v0.as_ref() else {
        return None;
    };
    if p0 != "len" || q == vec {
        return None;
    }

    let Stmt::If(cond, tb, None) = &stmts[pos + 1] else {
        return None;
    };
    let Expr::Binary(BinOp::StrictEq, cl, cr) = cond else {
        return None;
    };
    if !matches!(cl.as_ref(), Expr::Ident(id) if id == q) {
        return None;
    }
    let Expr::Member(buf_m, len_p) = cr.as_ref() else {
        return None;
    };
    if len_p != "length"
        || !matches!(buf_m.as_ref(), Expr::Member(vb, bp) if bp == "buf" && matches!(vb.as_ref(), Expr::Ident(v) if v == vec))
    {
        return None;
    }
    let [Stmt::ExprStmt(Expr::Call(callee, args))] = tb.as_slice() else {
        return None;
    };
    if !rt_member(callee).is_some_and(is_nv_grow_helper)
        || !matches!(args.first(), Some(Expr::Ident(v)) if v == vec)
    {
        return None;
    }

    let Stmt::ExprStmt(Expr::Assign(l2, r2)) = &stmts[pos + 2] else {
        return None;
    };
    let Expr::Index(b2, i2) = l2.as_ref() else {
        return None;
    };
    if !matches!(b2.as_ref(), Expr::Member(vb, bp) if bp == "buf" && matches!(vb.as_ref(), Expr::Ident(v) if v == vec))
        || !matches!(i2.as_ref(), Expr::Ident(id) if id == q)
    {
        return None;
    }

    let Stmt::ExprStmt(Expr::Assign(l3, r3)) = &stmts[pos + 3] else {
        return None;
    };
    if !matches!(l3.as_ref(), Expr::Member(vl, lp) if lp == "len" && matches!(vl.as_ref(), Expr::Ident(v) if v == vec))
    {
        return None;
    }
    let Expr::Binary(BinOp::Add, rl, rr) = r3.as_ref() else {
        return None;
    };
    if !matches!(rl.as_ref(), Expr::Ident(id) if id == q)
        || !matches!(rr.as_ref(), Expr::Num(n) if *n == 1.0)
    {
        return None;
    }

    Some((vec.clone(), q.clone(), r2.as_ref().clone()))
}

fn is_step_plus_one_expr(expr: &Expr, var: &str) -> bool {
    match expr {
        Expr::Binary(BinOp::UShr | BinOp::BitOr, inner, k) if matches!(k.as_ref(), Expr::Num(n) if *n == 0.0) => {
            is_step_plus_one_expr(inner, var)
        }
        Expr::Binary(BinOp::Add, l, r) => {
            (matches!(l.as_ref(), Expr::Ident(id) if id == var)
                && matches!(r.as_ref(), Expr::Num(n) if *n == 1.0))
                || (matches!(r.as_ref(), Expr::Ident(id) if id == var)
                    && matches!(l.as_ref(), Expr::Num(n) if *n == 1.0))
        }
        _ => false,
    }
}

/// Verifies `idx` is incremented unconditionally by `+ 1` exactly once at top-level of `stmts`
/// and written nowhere else inside `stmts`.
fn has_unconditional_unit_step(stmts: &[Stmt], idx: &str) -> bool {
    let mut step_stmt_idx: Option<usize> = None;
    for (k, st) in stmts.iter().enumerate() {
        let mut w = HashSet::new();
        collect_written_idents_stmt(st, &mut w);
        if !w.contains(idx) {
            continue;
        }
        if step_stmt_idx.is_some() {
            return false;
        }
        let Stmt::ExprStmt(Expr::Assign(lhs, rhs)) = st else {
            return false;
        };
        if !matches!(lhs.as_ref(), Expr::Ident(id) if id == idx) {
            return false;
        }
        let ok = if is_step_plus_one_expr(rhs, idx) {
            true
        } else if let Expr::Ident(tmp) = rhs.as_ref() {
            // Check any earlier `tmp = idx + 1 >>> 0;` (or `h = idx; tmp = h + 1 >>> 0;`) in
            // `stmts[0..k]` with no intervening overwrite of `tmp`.
            let mut found = false;
            for p_idx in (0..k).rev() {
                if let Stmt::ExprStmt(Expr::Assign(pl, pr)) = &stmts[p_idx] {
                    if matches!(pl.as_ref(), Expr::Ident(id) if id == tmp) {
                        if is_step_plus_one_expr(pr, idx) {
                            found = true;
                        } else if p_idx >= 1 {
                            if let Stmt::ExprStmt(Expr::Assign(hl, hr)) = &stmts[p_idx - 1] {
                                found = matches!(hl.as_ref(), Expr::Ident(h) if matches!(hr.as_ref(), Expr::Ident(id) if id == idx) && is_step_plus_one_expr(pr, h));
                            }
                        }
                        break;
                    }
                }
                let mut w_mid = HashSet::new();
                collect_written_idents_stmt(&stmts[p_idx], &mut w_mid);
                if w_mid.contains(tmp) {
                    break;
                }
            }
            found
        } else {
            false
        };
        if !ok {
            return false;
        }
        step_stmt_idx = Some(k);
    }
    step_stmt_idx.is_some()
}

fn stmt_safe_for_counted_vec_push(stmt: &Stmt, vec: &str) -> bool {
    struct Check<'a> {
        vec: &'a str,
        bad: bool,
    }
    impl Visit for Check<'_> {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            if self.bad {
                return;
            }
            if matches!(stmt, Stmt::FunctionDecl { .. } | Stmt::TryCatch { .. })
                || stmt.as_loop().is_some()
            {
                self.bad = true;
                return;
            }
            if let Stmt::If(cond, tb, eb) = stmt {
                self.visit_expr(cond);
                if !stmts_definitely_diverge(tb) {
                    for s in tb {
                        self.visit_stmt(s);
                    }
                }
                if let Some(e) = eb {
                    if !stmts_definitely_diverge(e) {
                        for s in e {
                            self.visit_stmt(s);
                        }
                    }
                }
                return;
            }
            if matches!(stmt, Stmt::Throw(_)) {
                return;
            }
            jsast::walk_stmt(self, stmt);
        }
        fn visit_expr(&mut self, expr: &Expr) {
            if self.bad {
                return;
            }
            match expr {
                Expr::Arrow(..) | Expr::New(..) | Expr::Raw(_) => {
                    self.bad = true;
                }
                Expr::Ident(id) if id == self.vec => {
                    self.bad = true;
                }
                Expr::Call(callee, args) => {
                    let is_char_code_at = matches!(
                        callee.as_ref(),
                        Expr::Member(_, m) if m == "charCodeAt"
                    ) && args.len() == 1;
                    if !is_pure_math_or_sfp_callee(callee) && !is_char_code_at {
                        self.bad = true;
                        return;
                    }
                    self.visit_expr(callee);
                    for a in args {
                        self.visit_expr(a);
                    }
                }
                Expr::Assign(lhs, rhs) | Expr::CompoundAssign(_, lhs, rhs) => {
                    if matches!(lhs.as_ref(), Expr::Member(..) | Expr::Index(..)) {
                        self.bad = true;
                        return;
                    }
                    self.visit_expr(lhs);
                    self.visit_expr(rhs);
                }
                _ => jsast::walk_expr(self, expr),
            }
        }
    }
    let mut c = Check { vec, bad: false };
    c.visit_stmt(stmt);
    !c.bad
}

fn sync_vec_len_on_exits(
    stmts: &mut Vec<Stmt>,
    vec: &str,
    vl: &str,
    outer_loop_depth: usize,
    inner_labels: &mut HashSet<String>,
) {
    let mut i = 0usize;
    while i < stmts.len() {
        let needs_sync = match &stmts[i] {
            Stmt::Return(_) | Stmt::Throw(_) => true,
            Stmt::Break(None) if outer_loop_depth == 0 => true,
            Stmt::Break(Some(lbl)) | Stmt::Continue(Some(lbl)) => !inner_labels.contains(lbl),
            _ => false,
        };
        if needs_sync {
            stmts.insert(
                i,
                jsast::assign_stmt(jsast::member(jsast::id(vec), "len"), jsast::id(vl)),
            );
            i += 2;
            continue;
        }
        match &mut stmts[i] {
            Stmt::If(_, tb, eb) => {
                sync_vec_len_on_exits(tb, vec, vl, outer_loop_depth, inner_labels);
                if let Some(e) = eb {
                    sync_vec_len_on_exits(e, vec, vl, outer_loop_depth, inner_labels);
                }
            }
            Stmt::Block(b) => sync_vec_len_on_exits(b, vec, vl, outer_loop_depth, inner_labels),
            Stmt::Labeled(lbl, inner) => {
                let inserted = inner_labels.insert(lbl.clone());
                if let Stmt::Block(b) = inner.as_mut() {
                    sync_vec_len_on_exits(b, vec, vl, outer_loop_depth + 1, inner_labels);
                }
                if inserted {
                    inner_labels.remove(lbl);
                }
            }
            Stmt::Switch(_, cases) => {
                for c in cases {
                    sync_vec_len_on_exits(&mut c.body, vec, vl, outer_loop_depth + 1, inner_labels);
                }
            }
            _ => {}
        }
        i += 1;
    }
}

/// Versions pure counted loops containing a single `Vec::push` (`nv_grow_*`) with a fast pre-check
/// `_vl + (bound - idx) <= _vb.length`, hoisting `vec.buf` and `vec.len` into local variables and
/// dropping the per-iteration grow check & property loads/stores (`minisearch/$T`, `$s`, `$R`).
#[allow(
    clippy::too_many_lines,
    reason = "single-pass pattern matcher + versioned counted Vec::push loop emitter"
)]
pub(super) fn hoist_counted_vec_push_loops(
    body: &mut Vec<Stmt>,
    local_names: &mut HashSet<String>,
    extra_decls: &mut Vec<(String, Option<Expr>)>,
) {
    // Skip very large functions (e.g. multi-op host dispatchers with many marshaling loops) so
    // duplicating loop bodies does not push the enclosing function over V8's TurboFan inline /
    // bytecode-size thresholds.
    if local_names.len() > 64 {
        return;
    }
    let has_grow = any_local_expr_in_stmts(
        body,
        |e| matches!(e, Expr::Call(c, _) if rt_member(c).is_some_and(is_nv_grow_helper)),
    );
    if !has_grow {
        return;
    }
    let read_counts = tally_ident_reads_stmts(body);

    // Collect local 1-element boxed-param aliases (`a = [a]; ... w = a;`) that are never written
    // via index or passed to a call, so `r = w[0]` inside a pure loop can be hoisted safely.
    let mut read_only_box_vars: HashSet<String> = HashSet::new();
    {
        let mut entry_boxes: HashSet<String> = HashSet::new();
        for stmt in body.iter() {
            match stmt {
                Stmt::Lets(_) | Stmt::Let(_, None) => continue,
                Stmt::ExprStmt(e) => {
                    let mut check_assign = |arm: &Expr| {
                        if let Expr::Assign(lhs, rhs) = arm {
                            if let Expr::Ident(id) = lhs.as_ref() {
                                if matches!(rhs.as_ref(), Expr::Array(elems) if elems.len() == 1) {
                                    entry_boxes.insert(id.clone());
                                } else if let Expr::Ident(src) = rhs.as_ref() {
                                    if entry_boxes.contains(src) {
                                        entry_boxes.insert(id.clone());
                                    }
                                }
                            }
                        }
                    };
                    if let Expr::Seq(arms) = e {
                        for arm in arms {
                            check_assign(arm);
                        }
                    } else {
                        check_assign(e);
                    }
                }
                _ => break,
            }
        }
        if !entry_boxes.is_empty() {
            struct EscapeCheck {
                boxes: HashSet<String>,
                escaped: HashSet<String>,
            }
            impl Visit for EscapeCheck {
                fn visit_stmt(&mut self, stmt: &Stmt) {
                    if !matches!(stmt, Stmt::FunctionDecl { .. }) {
                        jsast::walk_stmt(self, stmt);
                    }
                }
                fn visit_expr(&mut self, expr: &Expr) {
                    match expr {
                        Expr::Arrow(..) => {}
                        Expr::Index(arr, idx) => {
                            if let Expr::Ident(id) = arr.as_ref() {
                                if self.boxes.contains(id)
                                    && matches!(idx.as_ref(), Expr::Num(n) if *n == 0.0)
                                {
                                    return;
                                }
                            }
                            jsast::walk_expr(self, expr);
                        }
                        Expr::Assign(lhs, rhs) => {
                            if let Expr::Index(arr, _) = lhs.as_ref() {
                                if let Expr::Ident(id) = arr.as_ref() {
                                    self.escaped.insert(id.clone());
                                }
                            }
                            self.visit_expr(rhs);
                        }
                        Expr::Ident(id) => {
                            if self.boxes.contains(id) {
                                // Bare reference outside `id[0]` (e.g. passed to a call or aliased
                                // after entry) marks it escaped unless it was an entry alias.
                                self.escaped.insert(id.clone());
                            }
                        }
                        _ => jsast::walk_expr(self, expr),
                    }
                }
            }
            // Only keep `w` whose sole reads in the whole function (after entry) are `w[0]`.
            let mut ec = EscapeCheck {
                boxes: entry_boxes.clone(),
                escaped: HashSet::new(),
            };
            let mut past_entry = false;
            for stmt in body.iter() {
                if !past_entry
                    && matches!(stmt, Stmt::Lets(_) | Stmt::Let(_, None) | Stmt::ExprStmt(_))
                {
                    if let Stmt::ExprStmt(e) = stmt {
                        let mut simple = true;
                        let mut chk = |arm: &Expr| {
                            if let Expr::Assign(lhs, rhs) = arm {
                                if matches!(lhs.as_ref(), Expr::Ident(id) if entry_boxes.contains(id))
                                    && (matches!(rhs.as_ref(), Expr::Array(el) if el.len() == 1)
                                        || matches!(rhs.as_ref(), Expr::Ident(s) if entry_boxes.contains(s)))
                                {
                                    return;
                                }
                            }
                            simple = false;
                        };
                        if let Expr::Seq(arms) = e {
                            for arm in arms {
                                chk(arm);
                            }
                        } else {
                            chk(e);
                        }
                        if simple {
                            continue;
                        }
                    } else {
                        continue;
                    }
                }
                past_entry = true;
                ec.visit_stmt(stmt);
            }
            for b in entry_boxes {
                if !ec.escaped.contains(&b) {
                    read_only_box_vars.insert(b);
                }
            }
        }
    }

    visit_local_blocks_mut(body, false, |stmts| {
        let mut i = 0usize;
        while i < stmts.len() {
            // Identify either Shape 1 (`while (idx !== bound | idx < bound) { body }`) or
            // Shape 2 (`for (;;) { [p = idx < bound;] if (p | idx < bound) { then_b } else { else_b } }`).
            enum LoopShape {
                While {
                    idx: String,
                    bound: String,
                },
                ForIf {
                    idx: String,
                    bound: String,
                    cond_assign: bool,
                },
            }
            let shape = match &stmts[i] {
                Stmt::While(Expr::Binary(BinOp::StrictNe | BinOp::Lt, l, r), lbody) => {
                    if let (Expr::Ident(idx), Expr::Ident(bound)) = (l.as_ref(), r.as_ref()) {
                        if idx != bound && lbody.len() <= 25 {
                            Some(LoopShape::While {
                                idx: idx.clone(),
                                bound: bound.clone(),
                            })
                        } else {
                            None
                        }
                    } else {
                        None
                    }
                }
                Stmt::LoopForever(_, lbody) => match lbody.as_slice() {
                    [Stmt::ExprStmt(Expr::Assign(pl, pr)), Stmt::If(cond, tb, Some(eb))] => {
                        if let (Expr::Ident(p), Expr::Binary(BinOp::Lt, l, r), Expr::Ident(cp)) =
                            (pl.as_ref(), pr.as_ref(), cond)
                        {
                            if p == cp
                                && matches!(l.as_ref(), Expr::Ident(idx) if matches!(r.as_ref(), Expr::Ident(bound) if idx != bound))
                                && tb.len() <= 25
                                && matches!(
                                    eb.last(),
                                    Some(Stmt::Return(_) | Stmt::Break(None) | Stmt::Throw(_))
                                )
                            {
                                let (Expr::Ident(idx), Expr::Ident(bound)) =
                                    (l.as_ref(), r.as_ref())
                                else {
                                    unreachable!()
                                };
                                Some(LoopShape::ForIf {
                                    idx: idx.clone(),
                                    bound: bound.clone(),
                                    cond_assign: true,
                                })
                            } else {
                                None
                            }
                        } else {
                            None
                        }
                    }
                    [Stmt::If(Expr::Binary(BinOp::Lt, l, r), tb, Some(eb))] => {
                        if let (Expr::Ident(idx), Expr::Ident(bound)) = (l.as_ref(), r.as_ref()) {
                            if idx != bound
                                && tb.len() <= 25
                                && matches!(
                                    eb.last(),
                                    Some(Stmt::Return(_) | Stmt::Break(None) | Stmt::Throw(_))
                                )
                            {
                                Some(LoopShape::ForIf {
                                    idx: idx.clone(),
                                    bound: bound.clone(),
                                    cond_assign: false,
                                })
                            } else {
                                None
                            }
                        } else {
                            None
                        }
                    }
                    _ => None,
                },
                _ => None,
            };

            let Some(shape) = shape else {
                i += 1;
                continue;
            };
            let (idx, bound, active_body): (&str, &str, &[Stmt]) = match (&shape, &stmts[i]) {
                (LoopShape::While { idx, bound }, Stmt::While(_, lb)) => (idx, bound, lb),
                (
                    LoopShape::ForIf {
                        idx,
                        bound,
                        cond_assign,
                    },
                    Stmt::LoopForever(_, lb),
                ) => {
                    let if_idx = usize::from(*cond_assign);
                    let Stmt::If(_, tb, _) = &lb[if_idx] else {
                        unreachable!()
                    };
                    (idx, bound, tb)
                }
                _ => unreachable!(),
            };

            // Find the unique native-Vec push in `active_body`.
            let mut push_pos = None;
            for pos in 0..active_body.len() {
                if let Some((vec, q, val)) = match_nv_push_at(active_body, pos) {
                    if push_pos.is_some() {
                        push_pos = None;
                        break;
                    }
                    push_pos = Some((pos, vec, q, val));
                }
            }
            let Some((p_pos, vec, q, val)) = push_pos else {
                i += 1;
                continue;
            };
            if vec == idx || vec == bound || !has_unconditional_unit_step(active_body, idx) {
                i += 1;
                continue;
            }
            let mut body_written = HashSet::new();
            collect_written_idents_stmts(active_body, &mut body_written);
            if body_written.contains(bound) || body_written.contains(&vec) {
                i += 1;
                continue;
            }
            // Verify `q` is dead outside the 4 push statements, `val` does not mention `vec`, and
            // every other statement in `active_body` is pure & never touches `vec`.
            let q_push_reads = count_ident_reads_stmts(&active_body[p_pos..p_pos + 4], &q);
            if read_counts.get(&q).copied().unwrap_or(0) != q_push_reads
                || count_ident_reads_expr(&val, &vec) > 0
                || !stmt_safe_for_counted_vec_push(&Stmt::ExprStmt(val.clone()), &vec)
            {
                i += 1;
                continue;
            }
            let others_ok = active_body.iter().enumerate().all(|(k, st)| {
                (k >= p_pos && k < p_pos + 4) || stmt_safe_for_counted_vec_push(st, &vec)
            });
            if !others_ok {
                i += 1;
                continue;
            }

            // Build the fast loop with hoisted `_vb = vec.buf`, `_vl = vec.len`.
            let vb = alloc_fresh_local(local_names, extra_decls, "_vb");
            let vl = alloc_fresh_local(local_names, extra_decls, "_vl");
            let mut fast_loop = stmts[i].clone();
            let fast_active: &mut Vec<Stmt> = match (&shape, &mut fast_loop) {
                (LoopShape::While { .. }, Stmt::While(_, lb)) => lb,
                (LoopShape::ForIf { cond_assign, .. }, Stmt::LoopForever(_, lb)) => {
                    let if_idx = usize::from(*cond_assign);
                    let Stmt::If(_, tb, Some(eb)) = &mut lb[if_idx] else {
                        unreachable!()
                    };
                    eb.insert(
                        0,
                        jsast::assign_stmt(jsast::member(jsast::id(&vec), "len"), jsast::id(&vl)),
                    );
                    tb
                }
                _ => unreachable!(),
            };
            fast_active.splice(
                p_pos..p_pos + 4,
                [
                    jsast::assign_stmt(jsast::index(jsast::id(&vb), jsast::id(&vl)), val),
                    jsast::assign_stmt(
                        jsast::id(&vl),
                        jsast::binary(
                            BinOp::BitOr,
                            jsast::binary(BinOp::Add, jsast::id(&vl), jsast::num(1.0)),
                            jsast::num(0.0),
                        ),
                    ),
                ],
            );

            // Hoist any invariant read-only 1-element box access `w[0]` inside `fast_active`.
            let mut pre_fast_hoists: Vec<Stmt> = Vec::new();
            for bw in &read_only_box_vars {
                if bw != &vec && !body_written.contains(bw) {
                    let target = jsast::index(jsast::id(bw), jsast::num(0.0));
                    let hits: usize = fast_active
                        .iter()
                        .map(|s| count_expr_eq_in_stmt(s, &target))
                        .sum();
                    if hits > 0 {
                        let tmp = alloc_fresh_local(local_names, extra_decls, "_bx");
                        let repl = jsast::id(&tmp);
                        for st in fast_active.iter_mut() {
                            replace_expr_eq_deep_in_stmt(st, &target, &repl);
                        }
                        pre_fast_hoists.push(jsast::assign_stmt(repl, target));
                    }
                }
            }
            let mut inner_labels = HashSet::new();
            sync_vec_len_on_exits(fast_active, &vec, &vl, 0, &mut inner_labels);

            // Guard: `idx === (idx >>> 0) && bound === (bound >>> 0) && idx <= bound && _vl + (bound - idx) <= _vb.length`
            let guard = jsast::binary(
                BinOp::And,
                jsast::binary(
                    BinOp::And,
                    jsast::binary(
                        BinOp::StrictEq,
                        jsast::id(idx),
                        jsast::binary(BinOp::UShr, jsast::id(idx), jsast::num(0.0)),
                    ),
                    jsast::binary(
                        BinOp::StrictEq,
                        jsast::id(bound),
                        jsast::binary(BinOp::UShr, jsast::id(bound), jsast::num(0.0)),
                    ),
                ),
                jsast::binary(
                    BinOp::And,
                    jsast::binary(BinOp::Le, jsast::id(idx), jsast::id(bound)),
                    jsast::binary(
                        BinOp::Le,
                        jsast::binary(
                            BinOp::Add,
                            jsast::id(&vl),
                            jsast::binary(BinOp::Sub, jsast::id(bound), jsast::id(idx)),
                        ),
                        jsast::member(jsast::id(&vb), "length"),
                    ),
                ),
            );
            let mut then_branch = pre_fast_hoists;
            then_branch.push(fast_loop);
            if matches!(shape, LoopShape::While { .. }) {
                then_branch.push(jsast::assign_stmt(
                    jsast::member(jsast::id(&vec), "len"),
                    jsast::id(&vl),
                ));
            }
            let orig_loop = stmts[i].clone();
            stmts.splice(
                i..=i,
                [
                    jsast::assign_stmt(jsast::id(&vb), jsast::member(jsast::id(&vec), "buf")),
                    jsast::assign_stmt(jsast::id(&vl), jsast::member(jsast::id(&vec), "len")),
                    Stmt::If(guard, then_branch, Some(vec![orig_loop])),
                ],
            );
            i += 3;
        }
    });
}

// =============================================================================================
// D5: Inline zero-alloc integer TypedArray slice equality (`compare_bytes(scale(s1,K), scale(s2,K))`)
// =============================================================================================

/// Rewrites 4-statement `compare_bytes(__rt.scale(s1, K), __rt.scale(s2, K), Math.imul(len, K) >>> 0) === 0`
/// (or `!== 0`) for `K` in `{2, 4}` to a zero-alloc inline integer TypedArray comparison loop with
/// fallback to the original byte comparison when either slice is not a plain matching integer
/// TypedArray view. Eliminates per-comparison `Uint8Array` + `{ $b, $o }` allocations in
/// `minisearch`'s `[u16] == [u16]` hot paths.
#[allow(
    clippy::too_many_lines,
    reason = "single-pass pattern matcher + inline TypedArray compare_bytes equality emitter"
)]
pub(super) fn inline_typed_array_compare_bytes_eq(
    body: &mut Vec<Stmt>,
    local_names: &mut HashSet<String>,
    extra_decls: &mut Vec<(String, Option<Expr>)>,
) {
    let has_cmp = any_local_expr_in_stmts(
        body,
        |e| matches!(e, Expr::Call(c, _) if rt_member(c) == Some("compare_bytes")),
    );
    if !has_cmp {
        return;
    }
    let read_counts = tally_ident_reads_stmts(body);

    visit_local_blocks_mut(body, false, |stmts| {
        let mut i = 0usize;
        while i + 4 <= stmts.len() {
            // 1. `bj = Math.imul(len, K) >>> 0;`
            let step1 = match &stmts[i] {
                Stmt::ExprStmt(Expr::Assign(l, r)) => match (l.as_ref(), r.as_ref()) {
                    (Expr::Ident(bj), Expr::Binary(BinOp::UShr, inner, z)) if matches!(z.as_ref(), Expr::Num(n) if *n == 0.0) => {
                        match inner.as_ref() {
                            Expr::Call(callee, args)
                                if matches!(callee.as_ref(), Expr::Member(m, p) if p == "imul" && matches!(m.as_ref(), Expr::Ident(id) if id == "Math"))
                                    && args.len() == 2 =>
                            {
                                match (&args[0], &args[1]) {
                                    (Expr::Ident(len), Expr::Num(k)) if *k == 2.0 || *k == 4.0 => {
                                        Some((bj.clone(), len.clone(), *k as u8))
                                    }
                                    (Expr::Num(k), Expr::Ident(len)) if *k == 2.0 || *k == 4.0 => {
                                        Some((bj.clone(), len.clone(), *k as u8))
                                    }
                                    _ => None,
                                }
                            }
                            _ => None,
                        }
                    }
                    _ => None,
                },
                _ => None,
            };
            let Some((bj, len, scale_k)) = step1 else {
                i += 1;
                continue;
            };
            let (ta_u, ta_i) = if scale_k == 2 {
                ("Uint16Array", "Int16Array")
            } else {
                ("Uint32Array", "Int32Array")
            };
            if local_names.contains(ta_u) || local_names.contains(ta_i) {
                i += 1;
                continue;
            }
            // 2-3. `bk = __rt.scale(s1, K); bl = __rt.scale(s2, K);`
            let match_scale = |st: &Stmt| -> Option<(String, String)> {
                let Stmt::ExprStmt(Expr::Assign(l, r)) = st else {
                    return None;
                };
                let Expr::Ident(dst) = l.as_ref() else {
                    return None;
                };
                let Expr::Call(callee, args) = r.as_ref() else {
                    return None;
                };
                if rt_member(callee) != Some("scale") || args.len() != 2 {
                    return None;
                }
                if let (Expr::Ident(s), Expr::Num(k)) = (&args[0], &args[1]) {
                    if *k == f64::from(scale_k) {
                        return Some((dst.clone(), s.clone()));
                    }
                }
                None
            };
            let (Some((bk, s1)), Some((bl, s2))) =
                (match_scale(&stmts[i + 1]), match_scale(&stmts[i + 2]))
            else {
                i += 1;
                continue;
            };
            // 4. `dst = __rt.compare_bytes(bk, bl, bj) === 0` (or `!== 0`).
            let step4 = match &stmts[i + 3] {
                Stmt::ExprStmt(Expr::Assign(l, r)) => match (l.as_ref(), r.as_ref()) {
                    (Expr::Ident(dst), Expr::Binary(op, cl, cr))
                        if matches!(op, BinOp::StrictEq | BinOp::StrictNe)
                            && matches!(cr.as_ref(), Expr::Num(n) if *n == 0.0) =>
                    {
                        if let Expr::Call(callee, args) = cl.as_ref() {
                            if rt_member(callee) == Some("compare_bytes")
                                && args.len() == 3
                                && matches!(&args[0], Expr::Ident(a) if a == &bk)
                                && matches!(&args[1], Expr::Ident(b) if b == &bl)
                                && matches!(&args[2], Expr::Ident(c) if c == &bj)
                            {
                                Some((dst.clone(), *op == BinOp::StrictEq))
                            } else {
                                None
                            }
                        } else {
                            None
                        }
                    }
                    _ => None,
                },
                _ => None,
            };
            let Some((dst, is_eq)) = step4 else {
                i += 1;
                continue;
            };
            if bj == bk
                || bj == bl
                || bk == bl
                || read_counts.get(&bj).copied().unwrap_or(0) != 1
                || read_counts.get(&bk).copied().unwrap_or(0) != 1
                || read_counts.get(&bl).copied().unwrap_or(0) != 1
                || dst == len
                || dst == s1
                || dst == s2
                || s1 == bj
                || s2 == bj
                || s2 == bk
            {
                i += 1;
                continue;
            }

            let b1 = alloc_fresh_local(local_names, extra_decls, "_b1");
            let b2 = alloc_fresh_local(local_names, extra_decls, "_b2");
            let o1 = alloc_fresh_local(local_names, extra_decls, "_o1");
            let o2 = alloc_fresh_local(local_names, extra_decls, "_o2");
            let k_var = alloc_fresh_local(local_names, extra_decls, "_ek");

            let plain_slice = |s: &str| {
                let s_id = || jsast::id(s);
                let is_obj = jsast::binary(
                    BinOp::And,
                    jsast::binary(BinOp::StrictNe, s_id(), Expr::Null),
                    jsast::binary(
                        BinOp::StrictEq,
                        jsast::unary(UnOp::TypeOf, s_id()),
                        Expr::Str("object".to_owned()),
                    ),
                );
                let no_meta = jsast::binary(
                    BinOp::And,
                    jsast::binary(
                        BinOp::StrictEq,
                        jsast::member(s_id(), rcgjs_object::ptr::SCALE),
                        Expr::Undefined,
                    ),
                    jsast::binary(
                        BinOp::And,
                        jsast::binary(
                            BinOp::StrictEq,
                            jsast::member(s_id(), rcgjs_object::ptr::WINDOW),
                            Expr::Undefined,
                        ),
                        jsast::binary(
                            BinOp::StrictEq,
                            jsast::member(s_id(), "$pr"),
                            Expr::Undefined,
                        ),
                    ),
                );
                jsast::binary(BinOp::And, is_obj, no_meta)
            };

            let ta_check = jsast::binary(
                BinOp::And,
                jsast::binary(
                    BinOp::And,
                    jsast::binary(
                        BinOp::And,
                        jsast::binary(BinOp::StrictNe, jsast::id(&b1), Expr::Null),
                        jsast::binary(BinOp::StrictNe, jsast::id(&b1), Expr::Undefined),
                    ),
                    jsast::binary(
                        BinOp::And,
                        jsast::binary(BinOp::StrictNe, jsast::id(&b2), Expr::Null),
                        jsast::binary(BinOp::StrictNe, jsast::id(&b2), Expr::Undefined),
                    ),
                ),
                jsast::binary(
                    BinOp::And,
                    jsast::binary(
                        BinOp::Or,
                        jsast::binary(
                            BinOp::StrictEq,
                            jsast::member(jsast::id(&b1), "constructor"),
                            jsast::id(ta_u),
                        ),
                        jsast::binary(
                            BinOp::StrictEq,
                            jsast::member(jsast::id(&b1), "constructor"),
                            jsast::id(ta_i),
                        ),
                    ),
                    jsast::binary(
                        BinOp::StrictEq,
                        jsast::member(jsast::id(&b1), "constructor"),
                        jsast::member(jsast::id(&b2), "constructor"),
                    ),
                ),
            );
            let off_check = jsast::binary(
                BinOp::And,
                jsast::binary(
                    BinOp::And,
                    jsast::binary(
                        BinOp::StrictEq,
                        jsast::unary(UnOp::TypeOf, jsast::id(&o1)),
                        Expr::Str("number".to_owned()),
                    ),
                    jsast::binary(
                        BinOp::StrictEq,
                        jsast::unary(UnOp::TypeOf, jsast::id(&o2)),
                        Expr::Str("number".to_owned()),
                    ),
                ),
                jsast::binary(
                    BinOp::And,
                    jsast::binary(
                        BinOp::And,
                        jsast::binary(BinOp::Ge, jsast::id(&o1), jsast::num(0.0)),
                        jsast::binary(BinOp::Ge, jsast::id(&o2), jsast::num(0.0)),
                    ),
                    jsast::binary(
                        BinOp::And,
                        jsast::binary(
                            BinOp::Le,
                            jsast::binary(BinOp::Add, jsast::id(&o1), jsast::id(&len)),
                            jsast::member(jsast::id(&b1), "length"),
                        ),
                        jsast::binary(
                            BinOp::Le,
                            jsast::binary(BinOp::Add, jsast::id(&o2), jsast::id(&len)),
                            jsast::member(jsast::id(&b2), "length"),
                        ),
                    ),
                ),
            );
            let inner_cond = jsast::seq(vec![
                jsast::assign(
                    jsast::id(&b1),
                    jsast::member(jsast::id(&s1), rcgjs_object::ptr::BUF),
                ),
                jsast::assign(
                    jsast::id(&b2),
                    jsast::member(jsast::id(&s2), rcgjs_object::ptr::BUF),
                ),
                jsast::assign(
                    jsast::id(&o1),
                    jsast::member(jsast::id(&s1), rcgjs_object::ptr::OFF),
                ),
                jsast::assign(
                    jsast::id(&o2),
                    jsast::member(jsast::id(&s2), rcgjs_object::ptr::OFF),
                ),
                jsast::binary(BinOp::And, ta_check, off_check),
            ]);
            let guard = jsast::binary(
                BinOp::And,
                jsast::binary(BinOp::And, plain_slice(&s1), plain_slice(&s2)),
                inner_cond,
            );
            let fast_body = vec![
                jsast::assign_stmt(jsast::id(&dst), Expr::Bool(is_eq)),
                jsast::assign_stmt(jsast::id(&k_var), jsast::num(0.0)),
                Stmt::While(
                    jsast::binary(BinOp::Lt, jsast::id(&k_var), jsast::id(&len)),
                    vec![
                        Stmt::If(
                            jsast::binary(
                                BinOp::StrictNe,
                                jsast::index(
                                    jsast::id(&b1),
                                    jsast::binary(BinOp::Add, jsast::id(&o1), jsast::id(&k_var)),
                                ),
                                jsast::index(
                                    jsast::id(&b2),
                                    jsast::binary(BinOp::Add, jsast::id(&o2), jsast::id(&k_var)),
                                ),
                            ),
                            vec![
                                jsast::assign_stmt(jsast::id(&dst), Expr::Bool(!is_eq)),
                                Stmt::Break(None),
                            ],
                            None,
                        ),
                        jsast::assign_stmt(
                            jsast::id(&k_var),
                            jsast::binary(
                                BinOp::BitOr,
                                jsast::binary(BinOp::Add, jsast::id(&k_var), jsast::num(1.0)),
                                jsast::num(0.0),
                            ),
                        ),
                    ],
                ),
            ];
            let fallback = stmts[i..i + 4].to_vec();
            stmts.splice(
                i..i + 4,
                std::iter::once(Stmt::If(guard, fast_body, Some(fallback))),
            );
            i += 1;
        }
    });
}

// =============================================================================================
// D6a: Dead fresh-object shallow-clone & shallow-clone IIFE elision
// =============================================================================================

/// Checks whether `expr` is a pure shallow-clone IIFE `(p => ({ k0: p.k0, ... }))(arg)`
/// (recursively allowing nested shallow-clone IIFEs) and returns `(arg, keys)` if so.
fn match_shallow_clone_iife(expr: &Expr) -> Option<(&Expr, Vec<&str>)> {
    let Expr::Call(callee, args) = expr else {
        return None;
    };
    if args.len() != 1 {
        return None;
    }
    let Expr::Arrow(params, ArrowBody::Expr(body)) = callee.as_ref() else {
        return None;
    };
    if params.len() != 1 {
        return None;
    }
    let param = &params[0];
    let Expr::Object(entries) = body.as_ref() else {
        return None;
    };
    if entries.is_empty() {
        return None;
    }
    let mut keys = Vec::with_capacity(entries.len());
    for (k, v) in entries {
        let direct = matches!(
            v,
            Expr::Member(obj, prop) if prop == k && matches!(obj.as_ref(), Expr::Ident(id) if id == param)
        );
        let nested = !direct
            && match_shallow_clone_iife(v).is_some_and(|(arg, _)| {
                matches!(
                    arg,
                    Expr::Member(obj, prop) if prop == k && matches!(obj.as_ref(), Expr::Ident(id) if id == param)
                )
            });
        if !direct && !nested {
            return None;
        }
        keys.push(k.as_str());
    }
    Some((&args[0], keys))
}

/// Checks whether `expr` has no observable side effects other than allocating fresh JS arrays /
/// typed arrays via `__rt._nv_ea`, `__rt._nv_et`, `__rt.nv_with_cap_*`, or `new TypedArray(...)`.
fn expr_only_pure_or_fresh_alloc(expr: &Expr) -> bool {
    struct Check(bool);
    impl Visit for Check {
        fn visit_expr(&mut self, expr: &Expr) {
            if !self.0 {
                return;
            }
            match expr {
                Expr::Assign(..) | Expr::CompoundAssign(..) | Expr::Raw(_) => {
                    self.0 = false;
                }
                Expr::Arrow(..) => {}
                Expr::Call(callee, args) => {
                    let ok = is_pure_math_or_sfp_callee(callee)
                        || matches!(
                            rt_member(callee),
                            Some(
                                "_nv_ea"
                                    | "_nv_et"
                                    | "nv_with_cap_u8"
                                    | "nv_with_cap_u16"
                                    | "nv_with_cap_u32"
                                    | "nv_with_cap_i32"
                                    | "nv_with_cap_f32"
                                    | "nv_with_cap_f64"
                                    | "nv_with_cap_arr"
                            )
                        );
                    if !ok {
                        self.0 = false;
                        return;
                    }
                    for a in args {
                        self.visit_expr(a);
                    }
                }
                Expr::New(ctor, args) => {
                    let ok = matches!(
                        ctor.as_ref(),
                        Expr::Ident(id) if matches!(
                            id.as_str(),
                            "Uint8Array"
                                | "Int8Array"
                                | "Uint16Array"
                                | "Int16Array"
                                | "Uint32Array"
                                | "Int32Array"
                                | "Float32Array"
                                | "Float64Array"
                                | "Array"
                        )
                    );
                    if !ok {
                        self.0 = false;
                        return;
                    }
                    for a in args {
                        self.visit_expr(a);
                    }
                }
                _ => jsast::walk_expr(self, expr),
            }
        }
    }
    let mut c = Check(true);
    c.visit_expr(expr);
    c.0
}

/// Checks whether `expr` (or `var !== null ? obj : null`) is a pure recursive shallow object-shell
/// clone of `var` (every field is `var.k` or a pure shallow-clone IIFE on `var.k`).
fn is_pure_shallow_object_clone_of(expr: &Expr, var: &str) -> bool {
    let clone_obj = match expr {
        Expr::Cond(cond, then_e, else_e)
            if matches!(else_e.as_ref(), Expr::Null)
                && matches!(
                    cond.as_ref(),
                    Expr::Binary(BinOp::StrictNe, l, r)
                        if matches!(l.as_ref(), Expr::Ident(id) if id == var)
                            && matches!(r.as_ref(), Expr::Null)
                ) =>
        {
            then_e.as_ref()
        }
        other => other,
    };
    let Expr::Object(entries) = clone_obj else {
        return false;
    };
    if entries.is_empty() {
        return false;
    }
    entries.iter().all(|(k, v)| {
        matches!(
            v,
            Expr::Member(obj, prop) if prop == k && matches!(obj.as_ref(), Expr::Ident(id) if id == var)
        ) || match_shallow_clone_iife(v).is_some_and(|(arg, _)| {
            matches!(
                arg,
                Expr::Member(obj, prop) if prop == k && matches!(obj.as_ref(), Expr::Ident(id) if id == var)
            )
        })
    })
}

/// Matches a named property projection `obj["prop"]` or `obj.prop` on an identifier `obj`.
fn match_named_prop_place(expr: &Expr) -> Option<(&str, &str)> {
    match expr {
        Expr::Index(obj, key) => match (obj.as_ref(), key.as_ref()) {
            (Expr::Ident(id), Expr::Str(prop)) => Some((id.as_str(), prop.as_str())),
            _ => None,
        },
        Expr::Member(obj, prop) => match obj.as_ref() {
            Expr::Ident(id) => Some((id.as_str(), prop.as_str())),
            _ => None,
        },
        _ => None,
    }
}

/// Checks whether `expr` (or `m !== null ? clone_obj : null`) is an exact shallow clone of fresh
/// object `m` (whose own fields are `m_fields`, with `fresh_sub_objs` mapping single-use fresh
/// sub-object locals to their key sets).
fn is_exact_shallow_clone_of(
    expr: &Expr,
    m: &str,
    m_fields: &[(String, Expr)],
    fresh_sub_objs: &HashMap<String, Vec<String>>,
) -> bool {
    let clone_obj = match expr {
        Expr::Cond(cond, then_e, else_e)
            if matches!(else_e.as_ref(), Expr::Null)
                && matches!(
                    cond.as_ref(),
                    Expr::Binary(BinOp::StrictNe, l, r)
                        if matches!(l.as_ref(), Expr::Ident(id) if id == m)
                            && matches!(r.as_ref(), Expr::Null)
                ) =>
        {
            then_e.as_ref()
        }
        other => other,
    };
    let Expr::Object(entries) = clone_obj else {
        return false;
    };
    if entries.len() != m_fields.len() {
        return false;
    }
    for ((ck, cv), (mk, mv)) in entries.iter().zip(m_fields.iter()) {
        if ck != mk {
            return false;
        }
        if matches!(cv, Expr::Member(obj, prop) if prop == ck && matches!(obj.as_ref(), Expr::Ident(id) if id == m))
        {
            continue;
        }
        if let Some((arg, iife_keys)) = match_shallow_clone_iife(cv) {
            if matches!(arg, Expr::Member(obj, prop) if prop == ck && matches!(obj.as_ref(), Expr::Ident(id) if id == m))
            {
                let sub_keys: Option<Vec<&str>> = match mv {
                    Expr::Object(sub_entries) => {
                        Some(sub_entries.iter().map(|(k, _)| k.as_str()).collect())
                    }
                    Expr::Ident(sub_id) => fresh_sub_objs
                        .get(sub_id)
                        .map(|ks| ks.iter().map(String::as_str).collect()),
                    _ => None,
                };
                if sub_keys == Some(iife_keys) {
                    continue;
                }
            }
        }
        return false;
    }
    true
}

/// Counts reads of `m` inside `stmts` and checks whether EVERY read occurs inside at most one
/// exact shallow-clone RHS per mutually-exclusive control path.
fn find_sole_clone_sites_in_branch(
    stmts: &[Stmt],
    m: &str,
    m_fields: &[(String, Expr)],
    fresh_sub_objs: &HashMap<String, Vec<String>>,
) -> Option<(usize, usize)> {
    let mut clone_stmt_idx: Option<usize> = None;
    let mut clone_reads = 0usize;
    for (idx, st) in stmts.iter().enumerate() {
        let r = count_ident_reads_stmts(std::slice::from_ref(st), m);
        if r == 0 {
            continue;
        }
        if clone_stmt_idx.is_some() {
            return None;
        }
        let Stmt::ExprStmt(Expr::Assign(_, rhs)) = st else {
            return None;
        };
        if !is_exact_shallow_clone_of(rhs, m, m_fields, fresh_sub_objs) {
            return None;
        }
        clone_stmt_idx = Some(idx);
        clone_reads = r;
    }
    clone_stmt_idx.map(|idx| (idx, clone_reads))
}

/// Elides redundant shallow-clone object allocations + IIFE clones (`bC = m !== null ? { score:
/// m.score, terms: (i => ({ buf: i.buf, len: i.len }))(m.terms), ... } : null`) when:
/// 1. `m` and its cloned sub-objects are freshly allocated, never mutated, and dead outside the
///    clone site(s) (including mutually exclusive `if / else` insert arms in `minisearch/$aq`), OR
/// 2. `tmp = obj["prop"]; dst = CLONE(tmp); obj["prop"] = new_rhs;` moves ownership out of
///    `obj["prop"]` (`mem::replace` / `HostHashMap::remove` / `drop`) and `tmp` has no other reads.
pub(super) fn elide_dead_fresh_shallow_clones(
    body: &mut Vec<Stmt>,
    local_names: &HashSet<String>,
) -> bool {
    let mut changed = false;
    let read_counts = tally_ident_reads_stmts(body);

    visit_local_blocks_mut(body, false, |stmts| {
        // Track freshly allocated single-write object literals in this block.
        let mut fresh_objs: HashMap<String, Vec<(String, Expr)>> = HashMap::new();
        let mut fresh_sub_keys: HashMap<String, Vec<String>> = HashMap::new();

        for stmt in stmts.iter_mut() {
            // Check for straight-line `dst = clone(m)` or `h: { if (...) { ... clone(m) ... } else { ... clone(m) ... } }`.
            let mut candidate_m: Option<String> = None;
            if let Stmt::ExprStmt(Expr::Assign(_, rhs)) = &*stmt {
                for (m, m_fields) in &fresh_objs {
                    if is_exact_shallow_clone_of(rhs, m, m_fields, &fresh_sub_keys)
                        && count_ident_reads_expr(rhs, m)
                            == read_counts.get(m).copied().unwrap_or(0)
                    {
                        candidate_m = Some(m.clone());
                        break;
                    }
                }
            }
            if let Some(m) = candidate_m {
                if let Stmt::ExprStmt(Expr::Assign(_, rhs)) = stmt {
                    **rhs = Expr::Ident(m.clone());
                    changed = true;
                }
                fresh_objs.remove(&m);
                continue;
            }

            // Check labeled or plain `if (cond) { ... clone(m) ... } else { ... clone(m) ... }`.
            let if_branches: Option<(&mut Vec<Stmt>, &mut Vec<Stmt>)> = match stmt {
                Stmt::If(_, tb, Some(eb)) => Some((tb, eb)),
                Stmt::Labeled(_, inner) => match inner.as_mut() {
                    Stmt::Block(inner_stmts) => match inner_stmts.as_mut_slice() {
                        [Stmt::If(_, tb, Some(eb))] => Some((tb, eb)),
                        _ => None,
                    },
                    _ => None,
                },
                _ => None,
            };
            if let Some((tb, eb)) = if_branches {
                let mut matched_branch: Option<(String, usize, usize)> = None;
                for (m, m_fields) in &fresh_objs {
                    let total_reads = read_counts.get(m).copied().unwrap_or(0);
                    if total_reads == 0 {
                        continue;
                    }
                    if let (Some((ti, tr)), Some((ei, er))) = (
                        find_sole_clone_sites_in_branch(tb, m, m_fields, &fresh_sub_keys),
                        find_sole_clone_sites_in_branch(eb, m, m_fields, &fresh_sub_keys),
                    ) {
                        if tr + er == total_reads {
                            matched_branch = Some((m.clone(), ti, ei));
                            break;
                        }
                    }
                }
                if let Some((m, ti, ei)) = matched_branch {
                    if let Stmt::ExprStmt(Expr::Assign(_, rhs)) = &mut tb[ti] {
                        **rhs = Expr::Ident(m.clone());
                        changed = true;
                    }
                    if let Stmt::ExprStmt(Expr::Assign(_, rhs)) = &mut eb[ei] {
                        **rhs = Expr::Ident(m.clone());
                        changed = true;
                    }
                    fresh_objs.remove(&m);
                    continue;
                }
            }

            // Record fresh object assignment or invalidate mutated/escaped locals.
            if let Stmt::ExprStmt(Expr::Assign(lhs, rhs)) = &*stmt {
                if let (Expr::Ident(var), Expr::Object(entries)) = (lhs.as_ref(), rhs.as_ref()) {
                    if local_names.contains(var)
                        && !entries.is_empty()
                        && expr_only_pure_or_fresh_alloc(rhs)
                    {
                        if read_counts.get(var).copied().unwrap_or(0) == 1 {
                            fresh_sub_keys.insert(
                                var.clone(),
                                entries.iter().map(|(k, _)| k.clone()).collect(),
                            );
                        }
                        fresh_objs.insert(var.clone(), entries.clone());
                        continue;
                    }
                }
            }
            // Invalidate any fresh object that is read or written by an intervening statement
            // (so it could have escaped or been mutated).
            let mut written = HashSet::new();
            collect_written_idents_stmt(stmt, &mut written);
            fresh_objs.retain(|m, _| {
                !written.contains(m) && count_ident_reads_stmts(std::slice::from_ref(stmt), m) == 0
            });
            fresh_sub_keys.retain(|s, _| !written.contains(s));
        }
    });

    // Part 2: Move-out-and-overwrite shallow-clone elision (`mem::replace` / `HostHashMap::remove`
    // / `HostHashMap::drop` / `HostHashMap::insert` occupied arm):
    //   `tmp = obj["prop"]; dst = (tmp !== null ? SHALLOW_CLONE(tmp) : null); obj["prop"] = rhs;`
    // When `tmp` has no other reads and `rhs` is side-effect-free and independent of `tmp`/`dst`/
    // `obj`, ownership moves uniquely out of `obj["prop"]`, so `dst = tmp` is exact.
    let read_counts_2 = tally_ident_reads_stmts(body);
    visit_local_blocks_mut(body, false, |stmts| {
        let mut i = 0usize;
        while i + 2 < stmts.len() {
            let matched = (|| {
                let Stmt::ExprStmt(Expr::Assign(lhs0, rhs0)) = &stmts[i] else {
                    return None;
                };
                let Expr::Ident(tmp) = lhs0.as_ref() else {
                    return None;
                };
                if !local_names.contains(tmp) {
                    return None;
                }
                let (obj, prop) = match_named_prop_place(rhs0)?;
                if tmp == obj {
                    return None;
                }

                let Stmt::ExprStmt(Expr::Assign(lhs1, rhs1)) = &stmts[i + 1] else {
                    return None;
                };
                let Expr::Ident(dst) = lhs1.as_ref() else {
                    return None;
                };
                if !local_names.contains(dst) || dst == obj || dst == tmp {
                    return None;
                }
                if !is_pure_shallow_object_clone_of(rhs1, tmp) {
                    return None;
                }
                if count_ident_reads_expr(rhs1, tmp) != read_counts_2.get(tmp).copied().unwrap_or(0)
                {
                    return None;
                }

                let Stmt::ExprStmt(Expr::Assign(lhs2, rhs2)) = &stmts[i + 2] else {
                    return None;
                };
                let (obj2, prop2) = match_named_prop_place(lhs2)?;
                if obj2 != obj || prop2 != prop {
                    return None;
                }
                if expr_has_side_effect(rhs2)
                    || count_ident_reads_expr(rhs2, tmp) != 0
                    || count_ident_reads_expr(rhs2, dst) != 0
                    || count_ident_reads_expr(rhs2, obj) != 0
                {
                    return None;
                }
                Some(tmp.clone())
            })();

            if let Some(tmp) = matched {
                if let Stmt::ExprStmt(Expr::Assign(_, rhs1)) = &mut stmts[i + 1] {
                    **rhs1 = Expr::Ident(tmp);
                    changed = true;
                }
                i += 3;
            } else {
                i += 1;
            }
        }
    });

    changed
}

// =============================================================================================
// D6b: Dominated `Map.get(k)` CSE (eliminates duplicate `Map.get` in `get_mut` + `insert` pattern)
// =============================================================================================

/// Matches `res = (tmp = map_var.get(key_var), tmp === void 0 ? null : tmp)`.
fn match_map_get_assign(stmt: &Stmt) -> Option<(String, String, String, String)> {
    let Stmt::ExprStmt(Expr::Assign(lhs, rhs)) = stmt else {
        return None;
    };
    let Expr::Ident(res) = lhs.as_ref() else {
        return None;
    };
    let Expr::Seq(arms) = rhs.as_ref() else {
        return None;
    };
    let [Expr::Assign(tl, tr), Expr::Cond(cond, then_e, else_e)] = arms.as_slice() else {
        return None;
    };
    let Expr::Ident(tmp) = tl.as_ref() else {
        return None;
    };
    let Expr::Call(callee, args) = tr.as_ref() else {
        return None;
    };
    let Expr::Member(m_obj, prop) = callee.as_ref() else {
        return None;
    };
    if prop != "get" || args.len() != 1 {
        return None;
    }
    let (Expr::Ident(map_var), Expr::Ident(key_var)) = (m_obj.as_ref(), &args[0]) else {
        return None;
    };
    let cond_ok = matches!(
        cond.as_ref(),
        Expr::Binary(BinOp::StrictEq, l, r)
            if matches!(l.as_ref(), Expr::Ident(id) if id == tmp)
                && matches!(r.as_ref(), Expr::Undefined)
    );
    if !cond_ok
        || !matches!(then_e.as_ref(), Expr::Null)
        || !matches!(else_e.as_ref(), Expr::Ident(id) if id == tmp)
    {
        return None;
    }
    Some((res.clone(), tmp.clone(), map_var.clone(), key_var.clone()))
}

fn match_slot_load_assign(stmt: &Stmt) -> Option<(String, String, String)> {
    let Stmt::ExprStmt(Expr::Assign(lhs, rhs)) = stmt else {
        return None;
    };
    let Expr::Ident(dst) = lhs.as_ref() else {
        return None;
    };
    let Expr::Index(b, o) = rhs.as_ref() else {
        return None;
    };
    if let (Expr::Member(b_obj, bp), Expr::Member(o_obj, op)) = (b.as_ref(), o.as_ref()) {
        if bp == rcgjs_object::ptr::BUF
            && op == rcgjs_object::ptr::OFF
            && matches!(b_obj.as_ref(), Expr::Ident(_))
            && b_obj == o_obj
        {
            let Expr::Ident(slot) = b_obj.as_ref() else {
                unreachable!()
            };
            return Some((dst.clone(), slot.clone(), String::new()));
        }
    }
    None
}

fn expr_barriers_map_get(expr: &Expr, slot: &str, key: &str, res: &str) -> bool {
    struct Barrier<'a> {
        slot: &'a str,
        key: &'a str,
        res: &'a str,
        hit: bool,
    }
    impl Visit for Barrier<'_> {
        fn visit_expr(&mut self, expr: &Expr) {
            if self.hit {
                return;
            }
            match expr {
                Expr::Arrow(..) => {}
                Expr::Call(callee, args) => {
                    let safe_rt = rt_member(callee).is_some_and(|m| {
                        matches!(
                            m,
                            "tail_ref"
                                | "js_abort"
                                | "abort"
                                | "nv_with_cap_u8"
                                | "nv_with_cap_u16"
                                | "nv_with_cap_u32"
                                | "nv_with_cap_arr"
                                | "_nv_ea"
                                | "_nv_et"
                        )
                    });
                    if !safe_rt && !is_pure_math_or_sfp_callee(callee) {
                        self.hit = true;
                        return;
                    }
                    for a in args {
                        self.visit_expr(a);
                    }
                }
                Expr::New(ctor, args) => {
                    let safe_ta = matches!(
                        ctor.as_ref(),
                        Expr::Ident(id) if matches!(
                            id.as_str(),
                            "Uint8Array"
                                | "Int8Array"
                                | "Uint16Array"
                                | "Int16Array"
                                | "Uint32Array"
                                | "Int32Array"
                                | "Float32Array"
                                | "Float64Array"
                                | "Array"
                        )
                    );
                    if !safe_ta {
                        self.hit = true;
                        return;
                    }
                    for a in args {
                        self.visit_expr(a);
                    }
                }
                Expr::Raw(_) => {
                    self.hit = true;
                }
                Expr::Assign(lhs, rhs) | Expr::CompoundAssign(_, lhs, rhs) => {
                    match lhs.as_ref() {
                        Expr::Ident(id) if id == self.slot || id == self.key || id == self.res => {
                            self.hit = true;
                            return;
                        }
                        Expr::Index(..) => {
                            self.hit = true;
                            return;
                        }
                        Expr::Member(obj, prop) => {
                            if matches!(
                                prop.as_str(),
                                rcgjs_object::ptr::BUF
                                    | rcgjs_object::ptr::OFF
                                    | rcgjs_object::ptr::PTR
                            ) {
                                self.hit = true;
                                return;
                            }
                            self.visit_expr(obj);
                        }
                        _ => {}
                    }
                    self.visit_expr(rhs);
                }
                _ => jsast::walk_expr(self, expr),
            }
        }
    }
    let mut b = Barrier {
        slot,
        key,
        res,
        hit: false,
    };
    b.visit_expr(expr);
    b.hit
}

/// Checks whether any fallthrough path through `stmt` (not exiting `outer_label` or throwing /
/// returning) could barrier `(slot, key, res)`.
fn stmt_fallthrough_barriers_map_get(
    stmt: &Stmt,
    slot: &str,
    key: &str,
    res: &str,
    outer_label: Option<&str>,
) -> bool {
    match stmt {
        Stmt::ExprStmt(e) => expr_barriers_map_get(e, slot, key, res),
        Stmt::Throw(_) | Stmt::Return(_) => false,
        Stmt::Break(Some(lbl)) if outer_label == Some(lbl.as_str()) => false,
        Stmt::Break(_) | Stmt::Continue(_) => false,
        Stmt::Block(bs) => bs
            .iter()
            .any(|s| stmt_fallthrough_barriers_map_get(s, slot, key, res, outer_label)),
        Stmt::Labeled(_, inner) => {
            stmt_fallthrough_barriers_map_get(inner, slot, key, res, outer_label)
        }
        Stmt::If(cond, tb, eb) => {
            if expr_barriers_map_get(cond, slot, key, res) {
                return true;
            }
            let exits_outer = |branch: &[Stmt]| -> bool {
                stmts_definitely_diverge(branch)
                    || matches!(branch.last(), Some(Stmt::Break(Some(l))) if outer_label == Some(l.as_str()))
            };
            let tb_bad = !exits_outer(tb)
                && tb
                    .iter()
                    .any(|s| stmt_fallthrough_barriers_map_get(s, slot, key, res, outer_label));
            let eb_bad = eb.as_ref().is_some_and(|e| {
                !exits_outer(e)
                    && e.iter()
                        .any(|s| stmt_fallthrough_barriers_map_get(s, slot, key, res, outer_label))
            });
            tb_bad || eb_bad
        }
        _ => true,
    }
}

/// Eliminates a dominated redundant `Map.get(key)` lookup on the same unmodified `&mut Map` slot
/// (Rust's `if let Some(v) = map.get_mut(&k) { ... } else { map.insert(k, ...); }` idiom in
/// `minisearch/$ap`), reusing the dominating lookup result instead of hashing `key` twice.
pub(super) fn cse_dominating_map_get(body: &mut Vec<Stmt>) {
    let has_get = any_local_expr_in_stmts(
        body,
        |e| matches!(e, Expr::Call(c, a) if a.len() == 1 && matches!(c.as_ref(), Expr::Member(_, p) if p == "get")),
    );
    if !has_get {
        return;
    }
    let read_counts = tally_ident_reads_stmts(body);

    visit_local_blocks_mut(body, false, |stmts| {
        let mut i = 0usize;
        while i + 2 < stmts.len() {
            let Some((map_var, slot, _)) = match_slot_load_assign(&stmts[i]) else {
                i += 1;
                continue;
            };
            let Some((res_var, _, g_map, key_var)) = match_map_get_assign(&stmts[i + 1]) else {
                i += 1;
                continue;
            };
            if g_map != map_var {
                i += 1;
                continue;
            }
            // Look ahead inside the immediately following `outer_lbl: { ... }` (or straight-line
            // siblings), also descending into the non-diverging arm of `if (cond) { abort; throw } else { ... }`.
            fn rewrite_in_slice(
                slice: &mut [Stmt],
                slot: &str,
                key_var: &str,
                res_var: &str,
                outer_lbl: Option<&str>,
                read_counts: &HashMap<String, usize>,
            ) {
                let mut j = 0usize;
                while j < slice.len() {
                    if j + 1 < slice.len() {
                        if let Some((m2, s2, _)) = match_slot_load_assign(&slice[j]) {
                            if s2 == slot {
                                if let Some((res2, tmp2, g2, k2)) =
                                    match_map_get_assign(&slice[j + 1])
                                {
                                    if g2 == m2
                                        && k2 == key_var
                                        && read_counts.get(&tmp2).copied().unwrap_or(0) == 2
                                    {
                                        slice[j + 1] =
                                            jsast::assign_stmt(jsast::id(res2), jsast::id(res_var));
                                        return;
                                    }
                                }
                            }
                        }
                    }
                    // Descend into the sole non-diverging arm of a guard `if (c) { throw } else { ... }`.
                    if let Stmt::If(cond, tb, Some(eb)) = &mut slice[j] {
                        if !expr_barriers_map_get(cond, slot, key_var, res_var) {
                            if stmts_definitely_diverge(tb) {
                                rewrite_in_slice(
                                    eb,
                                    slot,
                                    key_var,
                                    res_var,
                                    outer_lbl,
                                    read_counts,
                                );
                                return;
                            } else if stmts_definitely_diverge(eb) {
                                rewrite_in_slice(
                                    tb,
                                    slot,
                                    key_var,
                                    res_var,
                                    outer_lbl,
                                    read_counts,
                                );
                                return;
                            }
                        }
                    }
                    if stmt_fallthrough_barriers_map_get(
                        &slice[j], slot, key_var, res_var, outer_lbl,
                    ) {
                        return;
                    }
                    j += 1;
                }
            }
            if let Stmt::Labeled(lbl, inner) = &mut stmts[i + 2] {
                let lbl_name = lbl.clone();
                if let Stmt::Block(inner_stmts) = inner.as_mut() {
                    rewrite_in_slice(
                        inner_stmts,
                        &slot,
                        &key_var,
                        &res_var,
                        Some(&lbl_name),
                        &read_counts,
                    );
                }
            } else {
                rewrite_in_slice(
                    &mut stmts[i + 2..],
                    &slot,
                    &key_var,
                    &res_var,
                    None,
                    &read_counts,
                );
            }
            i += 1;
        }
    });
}

// =============================================================================================
// D7: Straight-line closure-env `a[0]` & fat-slice `x.$b / x.$o / x.$l` projection CSE
// =============================================================================================

fn expr_barriers_pure_load(expr: &Expr, target_var: &str) -> bool {
    struct Barrier<'a> {
        var: &'a str,
        hit: bool,
    }
    impl Visit for Barrier<'_> {
        fn visit_expr(&mut self, expr: &Expr) {
            if self.hit {
                return;
            }
            match expr {
                Expr::Arrow(..) => {}
                Expr::Call(callee, args) => {
                    let pure_rt = matches!(rt_member(callee), Some("ptr_align_mask" | "addr"));
                    if !pure_rt && !is_pure_math_or_sfp_callee(callee) {
                        self.hit = true;
                        return;
                    }
                    for a in args {
                        self.visit_expr(a);
                    }
                }
                Expr::New(..) | Expr::Raw(_) => {
                    self.hit = true;
                }
                Expr::Assign(lhs, rhs) | Expr::CompoundAssign(_, lhs, rhs) => {
                    match lhs.as_ref() {
                        Expr::Ident(id) if id == self.var => {
                            self.hit = true;
                            return;
                        }
                        Expr::Index(..) | Expr::Member(..) => {
                            self.hit = true;
                            return;
                        }
                        _ => {}
                    }
                    self.visit_expr(rhs);
                }
                _ => jsast::walk_expr(self, expr),
            }
        }
    }
    let mut b = Barrier {
        var: target_var,
        hit: false,
    };
    b.visit_expr(expr);
    b.hit
}

fn first_unconditional_index0_ident(expr: &Expr) -> Option<String> {
    if let Expr::Index(arr, idx) = expr {
        if let (Expr::Ident(a), Expr::Num(n)) = (arr.as_ref(), idx.as_ref()) {
            if *n == 0.0 {
                return Some(a.clone());
            }
        }
    }
    match expr {
        Expr::Assign(lhs, rhs) => match lhs.as_ref() {
            Expr::Ident(_) => first_unconditional_index0_ident(rhs),
            _ => None,
        },
        Expr::Member(obj, _) | Expr::Unary(_, obj) => first_unconditional_index0_ident(obj),
        Expr::Index(arr, idx) => {
            first_unconditional_index0_ident(arr).or_else(|| first_unconditional_index0_ident(idx))
        }
        Expr::Binary(op, l, r) => {
            if let Some(found) = first_unconditional_index0_ident(l) {
                return Some(found);
            }
            if !matches!(op, BinOp::And | BinOp::Or) && !expr_has_side_effect(l) {
                return first_unconditional_index0_ident(r);
            }
            None
        }
        _ => None,
    }
}

fn first_unconditional_slice_prop(expr: &Expr) -> Option<(String, String)> {
    if let Expr::Member(obj, prop) = expr {
        if matches!(
            prop.as_str(),
            rcgjs_object::ptr::BUF | rcgjs_object::ptr::OFF | rcgjs_object::ptr::LEN
        ) {
            if let Expr::Ident(v) = obj.as_ref() {
                return Some((v.clone(), prop.clone()));
            }
        }
    }
    match expr {
        Expr::Assign(lhs, rhs) => match lhs.as_ref() {
            Expr::Ident(_) => first_unconditional_slice_prop(rhs),
            _ => None,
        },
        Expr::Index(arr, idx) => {
            first_unconditional_slice_prop(arr).or_else(|| first_unconditional_slice_prop(idx))
        }
        Expr::Member(obj, _) | Expr::Unary(_, obj) => first_unconditional_slice_prop(obj),
        Expr::Binary(op, l, r) => {
            if let Some(found) = first_unconditional_slice_prop(l) {
                return Some(found);
            }
            if !matches!(op, BinOp::And | BinOp::Or) && !expr_has_side_effect(l) {
                return first_unconditional_slice_prop(r);
            }
            None
        }
        _ => None,
    }
}

fn cse_straight_line_expr_runs<F>(
    body: &mut Vec<Stmt>,
    local_names: &mut HashSet<String>,
    extra_decls: &mut Vec<(String, Option<Expr>)>,
    prefix: &str,
    min_hits: usize,
    extract: F,
) where
    F: Fn(&Expr) -> Option<(String, Expr)>,
{
    visit_local_blocks_mut(body, false, |stmts| {
        let mut i = 0usize;
        while i < stmts.len() {
            let Some((base_var, target)) = (match &stmts[i] {
                Stmt::ExprStmt(e) => extract(e),
                _ => None,
            }) else {
                i += 1;
                continue;
            };
            let mut end_incl = i;
            let mut total_hits = 0usize;
            for (j, st) in stmts.iter().enumerate().skip(i) {
                match st {
                    Stmt::ExprStmt(e) => {
                        if expr_barriers_pure_load(e, &base_var) {
                            if j == i {
                                total_hits = 0;
                            }
                            break;
                        }
                        let hits = count_expr_eq_in_expr(e, &target);
                        if hits > 0 {
                            total_hits += hits;
                            end_incl = j;
                        }
                    }
                    Stmt::If(cond, tb, None) if stmts_definitely_diverge(tb) => {
                        if expr_barriers_pure_load(cond, &base_var) {
                            break;
                        }
                        let hits = count_expr_eq_in_expr(cond, &target);
                        if hits > 0 {
                            total_hits += hits;
                            end_incl = j;
                        }
                    }
                    Stmt::If(cond, _, _) => {
                        if !expr_barriers_pure_load(cond, &base_var) {
                            let hits = count_expr_eq_in_expr(cond, &target);
                            if hits > 0 {
                                total_hits += hits;
                                end_incl = j;
                            }
                        }
                        break;
                    }
                    _ => break,
                }
            }
            if total_hits < min_hits {
                i += 1;
                continue;
            }
            // If `stmts[i]` already binds `v = target` into a local `v` that isn't overwritten
            // across `stmts[i + 1..=end_incl]`, reuse `v` directly instead of allocating a new
            // temporary and emitting a redundant move (`d3-hierarchy` / `diff` frame pressure).
            let existing_local = match &stmts[i] {
                Stmt::ExprStmt(Expr::Assign(lhs, rhs)) if rhs.as_ref() == &target => {
                    if let Expr::Ident(v) = lhs.as_ref() {
                        if local_names.contains(v) && v != &base_var {
                            let written_later = (i + 1..=end_incl).any(|k| {
                                let mut w = HashSet::new();
                                collect_written_idents_stmt(&stmts[k], &mut w);
                                w.contains(v)
                            });
                            (!written_later).then(|| v.clone())
                        } else {
                            None
                        }
                    } else {
                        None
                    }
                }
                _ => None,
            };
            if let Some(v) = existing_local {
                let repl = Expr::Ident(v);
                for st in &mut stmts[i + 1..=end_incl] {
                    match st {
                        Stmt::ExprStmt(e) => replace_expr_eq_in_expr(e, &target, &repl),
                        Stmt::If(cond, _, _) => replace_expr_eq_in_expr(cond, &target, &repl),
                        _ => {}
                    }
                }
                i += 1;
                continue;
            }
            let tmp = alloc_fresh_local(local_names, extra_decls, prefix);
            let repl = Expr::Ident(tmp);
            for st in &mut stmts[i..=end_incl] {
                match st {
                    Stmt::ExprStmt(e) => replace_expr_eq_in_expr(e, &target, &repl),
                    Stmt::If(cond, _, _) => replace_expr_eq_in_expr(cond, &target, &repl),
                    _ => {}
                }
            }
            stmts.insert(i, jsast::assign_stmt(repl, target));
            i += 2;
        }
    });
}

fn is_pure_ident_slice_call(expr: &Expr) -> bool {
    let Expr::Call(callee, args) = expr else {
        return false;
    };
    let Expr::Member(recv, method) = callee.as_ref() else {
        return false;
    };
    method == "slice"
        && matches!(recv.as_ref(), Expr::Ident(_))
        && matches!(args.len(), 1 | 2)
        && args.iter().all(is_pure_index_expr)
}

/// Eliminates duplicate `d.slice(a[, b])` + `d.slice(a[, b]).length` within the same call's
/// argument list (e.g. `$am(d.slice(k), 0, d.slice(k).length, 16)` in `yaml-rust2`/`serde_json`),
/// rewriting in-place to `$am(_sc0 = d.slice(k), 0, _sc0.length, 16)` while preserving exact
/// left-to-right evaluation order.
fn cse_call_arg_slice_len(
    body: &mut [Stmt],
    local_names: &mut HashSet<String>,
    extra_decls: &mut Vec<(String, Option<Expr>)>,
) {
    struct CallSliceLenCse<'a> {
        local_names: &'a mut HashSet<String>,
        extra_decls: &'a mut Vec<(String, Option<Expr>)>,
    }
    impl VisitMut for CallSliceLenCse<'_> {
        fn visit_stmt_mut(&mut self, stmt: &mut Stmt) {
            if !matches!(stmt, Stmt::FunctionDecl { .. }) {
                jsast::walk_stmt_mut(self, stmt);
            }
        }
        fn visit_expr_mut(&mut self, expr: &mut Expr) {
            if matches!(expr, Expr::Arrow(..)) {
                return;
            }
            jsast::walk_expr_mut(self, expr);
            let Expr::Call(_, args) = expr else {
                return;
            };
            if args.len() < 2 {
                return;
            }
            let mut i = 0usize;
            while i + 1 < args.len() {
                if is_pure_ident_slice_call(&args[i]) {
                    let mut len_positions = Vec::new();
                    for (j, arg) in args.iter().enumerate().skip(i + 1) {
                        if let Expr::Member(inner, prop) = arg {
                            if prop == "length" && inner.as_ref() == &args[i] {
                                len_positions.push(j);
                                continue;
                            }
                        }
                        if expr_has_side_effect(arg) || matches!(arg, Expr::Spread(_)) {
                            break;
                        }
                    }
                    if !len_positions.is_empty() {
                        let tmp = alloc_fresh_local(self.local_names, self.extra_decls, "_sc");
                        let orig = std::mem::replace(&mut args[i], Expr::Undefined);
                        args[i] = jsast::assign(jsast::id(&tmp), orig);
                        for pos in len_positions {
                            args[pos] = jsast::member(jsast::id(&tmp), "length");
                        }
                    }
                } else if let Expr::Member(inner, prop) = &args[i] {
                    if prop == "length" && is_pure_ident_slice_call(inner) {
                        let mut slice_pos = None;
                        for (j, arg) in args.iter().enumerate().skip(i + 1) {
                            if arg == inner.as_ref() {
                                slice_pos = Some(j);
                                break;
                            }
                            if expr_has_side_effect(arg) || matches!(arg, Expr::Spread(_)) {
                                break;
                            }
                        }
                        if let Some(pos) = slice_pos {
                            let tmp = alloc_fresh_local(self.local_names, self.extra_decls, "_sc");
                            let orig = std::mem::replace(&mut args[pos], jsast::id(&tmp));
                            args[i] = jsast::member(jsast::assign(jsast::id(&tmp), orig), "length");
                        }
                    }
                }
                i += 1;
            }
        }
    }
    let mut pass = CallSliceLenCse {
        local_names,
        extra_decls,
    };
    for stmt in body.iter_mut() {
        pass.visit_stmt_mut(stmt);
    }
}

fn first_unconditional_ident_member(expr: &Expr) -> Option<(String, String)> {
    if let Expr::Member(obj, prop) = expr {
        if let Expr::Ident(v) = obj.as_ref() {
            if !is_soa_col_prop(prop)
                && !matches!(
                    prop.as_str(),
                    rcgjs_object::ptr::BUF
                        | rcgjs_object::ptr::OFF
                        | rcgjs_object::ptr::LEN
                        | "buf"
                        | "len"
                        | "off"
                )
            {
                return Some((v.clone(), prop.clone()));
            }
        }
        return first_unconditional_ident_member(obj);
    }
    match expr {
        Expr::Assign(lhs, rhs) => match lhs.as_ref() {
            Expr::Ident(_) => first_unconditional_ident_member(rhs),
            _ => None,
        },
        Expr::Index(arr, idx) => {
            first_unconditional_ident_member(arr).or_else(|| first_unconditional_ident_member(idx))
        }
        Expr::Unary(_, obj) => first_unconditional_ident_member(obj),
        Expr::Binary(op, l, r) => {
            if let Some(found) = first_unconditional_ident_member(l) {
                return Some(found);
            }
            if !matches!(op, BinOp::And | BinOp::Or) && !expr_has_side_effect(l) {
                return first_unconditional_ident_member(r);
            }
            None
        }
        _ => None,
    }
}

/// CSEs repeated straight-line closure-env `a[0]` loads (min 3 hits), repeated nested struct
/// property loads `d.label` (min 3 hits, e.g. `minisearch/$S`), fat-slice `v.$b`/`v.$o`/
/// `v.$l` loads (min 2 hits) across pure statements and diverging bounds guards (`minisearch/$bo`),
/// and duplicate `d.slice(...)` + `d.slice(...).length` call arguments.
pub(super) fn cse_straight_line_env_slice_loads(
    body: &mut Vec<Stmt>,
    local_names: &mut HashSet<String>,
    extra_decls: &mut Vec<(String, Option<Expr>)>,
) {
    cse_call_arg_slice_len(body, local_names, extra_decls);
    cse_straight_line_expr_runs(body, local_names, extra_decls, "_e0", 3, |e| {
        first_unconditional_index0_ident(e).map(|a| {
            let target = jsast::index(jsast::id(&a), jsast::num(0.0));
            (a, target)
        })
    });
    cse_straight_line_expr_runs(body, local_names, extra_decls, "_mp", 3, |e| {
        first_unconditional_ident_member(e).map(|(v, p)| {
            let target = jsast::member(jsast::id(&v), p);
            (v, target)
        })
    });
    cse_straight_line_expr_runs(body, local_names, extra_decls, "_sp", 2, |e| {
        first_unconditional_slice_prop(e).map(|(v, p)| {
            let target = jsast::member(jsast::id(&v), p);
            (v, target)
        })
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scalarizes_single_field_object_literals_and_guards_edges() {
        let local_names: HashSet<String> = [
            "a2", "bp", "A", "b", "y", "c", "r", "esc", "proto", "h", "a", "aq",
        ]
        .into_iter()
        .map(str::to_owned)
        .collect();
        let mut body = vec![
            // 1. Single-read forward + delete (`regex/$e3`):
            //    `a2 = { _0: h._0 }; bp = a.classes._0; A = (a2._0 & 134217727) + bp[aq] >>> 0;`
            jsast::assign_stmt(
                jsast::id("a2"),
                jsast::object_of(vec![("_0", jsast::member(jsast::id("h"), "_0"))]),
            ),
            jsast::assign_stmt(
                jsast::id("bp"),
                jsast::member(jsast::member(jsast::id("a"), "classes"), "_0"),
            ),
            jsast::assign_stmt(
                jsast::id("A"),
                jsast::binary(
                    BinOp::UShr,
                    jsast::binary(
                        BinOp::Add,
                        jsast::binary(
                            BinOp::BitAnd,
                            jsast::member(jsast::id("a2"), "_0"),
                            Expr::Num(134217727.0),
                        ),
                        jsast::index(jsast::id("bp"), jsast::id("aq")),
                    ),
                    Expr::Num(0.0),
                ),
            ),
            // 2. Multi-read / mutated-dep in-place scalarization:
            //    `b = { _0: h._0 }; h._0 = 9; y = b._0 + b._0;`
            jsast::assign_stmt(
                jsast::id("b"),
                jsast::object_of(vec![("_0", jsast::member(jsast::id("h"), "_0"))]),
            ),
            jsast::assign_stmt(jsast::member(jsast::id("h"), "_0"), Expr::Num(9.0)),
            jsast::assign_stmt(
                jsast::id("y"),
                jsast::binary(
                    BinOp::Add,
                    jsast::member(jsast::id("b"), "_0"),
                    jsast::member(jsast::id("b"), "_0"),
                ),
            ),
            // 3. Negative: method call `c.f()` binds `this = c` -> must NOT scalarize.
            jsast::assign_stmt(
                jsast::id("c"),
                jsast::object_of(vec![("f", jsast::id("a"))]),
            ),
            jsast::assign_stmt(
                jsast::id("r"),
                jsast::method_call(jsast::id("c"), "f", Vec::new()),
            ),
            // 4. Negative: `__proto__` key must NOT scalarize.
            jsast::assign_stmt(
                jsast::id("proto"),
                jsast::object_of(vec![("__proto__", Expr::Null)]),
            ),
            // 5. Negative: escaping `esc` must NOT scalarize.
            jsast::assign_stmt(
                jsast::id("esc"),
                jsast::object_of(vec![("_0", Expr::Num(1.0))]),
            ),
            Stmt::Return(Some(jsast::array(vec![
                jsast::id("A"),
                jsast::id("y"),
                jsast::id("r"),
                jsast::member(jsast::id("proto"), "__proto__"),
                jsast::id("esc"),
            ]))),
        ];

        sroa_straight_line_single_field_lits(&mut body, &local_names);
        let printed = jsast::stmt_to_string(&Stmt::Block(body));
        assert!(
            !printed.contains("a2 =") && printed.contains("(h._0 & 134217727)"),
            "expected single-read newtype forwarded & removed:\n{printed}"
        );
        assert!(
            printed.contains("b = h._0;") && printed.contains("y = b + b;"),
            "expected mutated-dep / multi-read newtype scalarized in place:\n{printed}"
        );
        assert!(
            printed.contains("c = { f: a };") && printed.contains("c.f()"),
            "method call receiver must not scalarize:\n{printed}"
        );
        assert!(
            printed.contains("proto = { [\"__proto__\"]: null };"),
            "__proto__ literal must not scalarize:\n{printed}"
        );
        assert!(
            printed.contains("esc = { _0: 1 };"),
            "escaping literal must not scalarize:\n{printed}"
        );
    }

    #[test]
    fn folds_ord_cmp_if_chains_and_cse_call_arg_slice_len() {
        let mut local_names: HashSet<String> = ["n", "o", "r", "l", "m", "x", "v", "d", "k"]
            .into_iter()
            .map(str::to_owned)
            .collect();
        let cmp_rhs = jsast::cond(
            jsast::binary(BinOp::Lt, jsast::id("l"), jsast::id("m")),
            Expr::Unary(UnOp::Neg, Box::new(Expr::Num(1.0))),
            jsast::cond(
                jsast::binary(BinOp::StrictEq, jsast::id("l"), jsast::id("m")),
                Expr::Num(0.0),
                Expr::Num(1.0),
            ),
        );
        let mut body = vec![
            jsast::assign_stmt(jsast::id("n"), cmp_rhs),
            Stmt::If(
                jsast::binary(BinOp::StrictEq, jsast::id("n"), Expr::Num(0.0)),
                vec![jsast::assign_stmt(jsast::id("r"), Expr::Num(0.0))],
                Some(vec![jsast::assign_stmt(jsast::id("o"), jsast::id("n"))]),
            ),
            // Duplicate `d.slice(k)` + `d.slice(k).length` in call args:
            Stmt::ExprStmt(jsast::call(
                jsast::id("$am"),
                vec![
                    jsast::method_call(jsast::id("d"), "slice", vec![jsast::id("k")]),
                    Expr::Num(0.0),
                    jsast::member(
                        jsast::method_call(jsast::id("d"), "slice", vec![jsast::id("k")]),
                        "length",
                    ),
                    Expr::Num(16.0),
                ],
            )),
            // Straight-line `x = v.$b; r = v.$b[0];` should reuse `x` without allocating `_sp0`.
            jsast::assign_stmt(
                jsast::id("x"),
                jsast::member(jsast::id("v"), rcgjs_object::ptr::BUF),
            ),
            jsast::assign_stmt(
                jsast::id("r"),
                jsast::index(
                    jsast::member(jsast::id("v"), rcgjs_object::ptr::BUF),
                    Expr::Num(0.0),
                ),
            ),
        ];

        assert!(fold_ord_cmp_if_chains(&mut body, &local_names));
        let mut extra_decls = Vec::new();
        cse_straight_line_env_slice_loads(&mut body, &mut local_names, &mut extra_decls);
        let printed = jsast::stmt_to_string(&Stmt::Block(body));
        assert!(
            !printed.contains("n =")
                && printed.contains("if (l === m)")
                && printed.contains("o = l < m ? -1 : 1;"),
            "expected Ord::cmp tie-break chain folded:\n{printed}"
        );
        assert_eq!(
            printed.matches("d.slice(k)").count(),
            1,
            "expected duplicate d.slice(k) CSEd to 1 call:\n{printed}"
        );
        assert!(
            printed.contains("_sc0 = d.slice(k)") && printed.contains("_sc0.length"),
            "expected inline _sc0 slice-len CSE:\n{printed}"
        );
        assert!(
            printed.contains("r = x[0];") && !printed.contains("_sp0"),
            "expected existing local `x = v.$b` reused without allocating `_sp0`:\n{printed}"
        );
    }
}
