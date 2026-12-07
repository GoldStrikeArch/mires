//! Post-SROA constant/switch folding, single-assign literal propagation, redundant fresh-array
//! `.slice()` / IIFE cleanup, and dead local assignment cleanup.

use std::collections::{HashMap, HashSet};

use jsc_runtime::rt_helper::ShimHelper;
use mires_jsast::jsast::{
    self, ArgOrElem, ArrowBody, AssignTarget, BinOp, Expr, Stmt, UnOp, Visit, VisitMut,
};

use super::super::ast_util::{
    any_local_expr_in_stmts, any_local_stmt, collect_written_idents_stmts, count_ident_reads_expr,
    count_ident_reads_stmts, exact_u32, expr_has_side_effect, expr_mentions_ident,
    has_unlabeled_switch_break, rt_shim_call, rt_shim_member, scan_local_rw_usage,
    subst_ident_stmts, tally_ident_reads_stmts, visit_local_blocks_mut, visit_local_writes_stmts,
    LocalWrite, TypedArrayKind,
};
use super::fold::{fold_stmt_list, is_guaranteed_int_expr, SimpleLit};

// =============================================================================================
// Single-assign literal propagation & constant / switch folding
// =============================================================================================

fn is_lit_worth_inlining(lit: &SimpleLit, total_reads: usize) -> bool {
    match lit {
        // `+0.0` is 1 byte (never larger than an identifier) and unlocks `0 + k -> k` and
        // `arr[0 + i] -> arr[i]` across unrolled offset tables.
        SimpleLit::Num(n) if *n == 0.0 && !n.is_sign_negative() => true,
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
        if let Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(name), rhs)) = &stmts[i] {
            if let Some(lit) = SimpleLit::from_expr(rhs) {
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
                if let Expr::Assign(AssignTarget::Ident(name), rhs) = item {
                    if let Some(lit) = SimpleLit::from_expr(rhs) {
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
                        let sole = items.pop().expect("single item");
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
        changed |= elide_dead_source_slices(body, local_names);
        changed |= fold_stmt_list(body, local_names);
        changed |= strip_dead_else_in_stmts(body);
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

// =============================================================================================
// Unwrapping redundant `else` blocks after unconditionally terminating `then` bodies
// =============================================================================================

/// Whether `stmt` (outside nested functions/arrows) contains `break <label>;` or verbatim `Raw`
/// code that could target `<label>`.
fn stmt_may_break_to_label(stmt: &Stmt, label: &str) -> bool {
    match stmt {
        Stmt::Break(Some(target)) => target == label,
        Stmt::Raw(_) => true,
        Stmt::FunctionDecl { .. } => false,
        Stmt::Block(b) | Stmt::LoopForever(b) | Stmt::While(_, b) => {
            b.iter().any(|s| stmt_may_break_to_label(s, label))
        }
        Stmt::If(_, then_b, else_b) => {
            then_b.iter().any(|s| stmt_may_break_to_label(s, label))
                || else_b
                    .as_ref()
                    .is_some_and(|eb| eb.iter().any(|s| stmt_may_break_to_label(s, label)))
        }
        Stmt::Switch(_, cases) => cases
            .iter()
            .any(|c| c.body().iter().any(|s| stmt_may_break_to_label(s, label))),
        Stmt::Labeled(inner_lbl, inner) => {
            if inner_lbl == label {
                false
            } else {
                stmt_may_break_to_label(inner, label)
            }
        }
        Stmt::TryCatch { body, handler, .. } => {
            body.iter().any(|s| stmt_may_break_to_label(s, label))
                || handler.iter().any(|s| stmt_may_break_to_label(s, label))
        }
        _ => false,
    }
}

/// Whether `stmt` unconditionally transfers control out of its enclosing block so normal
/// completion after `stmt` is unreachable.
fn stmt_unconditionally_terminates(stmt: &Stmt) -> bool {
    match stmt {
        Stmt::Return(_) | Stmt::Throw(_) | Stmt::Break(_) | Stmt::Continue(_) => true,
        Stmt::Block(b) => stmts_unconditionally_terminate(b),
        Stmt::If(_, then_b, Some(else_b)) => {
            stmts_unconditionally_terminate(then_b) && stmts_unconditionally_terminate(else_b)
        }
        Stmt::Switch(_, cases) => {
            let has_default = cases
                .iter()
                .any(|c| matches!(c, jsast::SwitchCase::Default { .. }));
            let Some(last) = cases.last() else {
                return false;
            };
            has_default
                && stmts_unconditionally_terminate(last.body())
                && cases.iter().all(|c| {
                    !has_unlabeled_switch_break(c.body())
                        && !any_local_stmt(c.body(), |s| matches!(s, Stmt::Raw(_)))
                })
        }
        Stmt::TryCatch { body, handler, .. } => {
            stmts_unconditionally_terminate(body) && stmts_unconditionally_terminate(handler)
        }
        Stmt::Labeled(lbl, inner) => {
            stmt_unconditionally_terminates(inner) && !stmt_may_break_to_label(inner, lbl)
        }
        _ => false,
    }
}

fn stmts_unconditionally_terminate(stmts: &[Stmt]) -> bool {
    stmts.iter().any(stmt_unconditionally_terminates)
}

/// Whether `stmts` introduces any block-scoped binding (`let`, `const`, `function`) or verbatim
/// `Raw` code at the top level of the block, which must NOT be hoisted into an enclosing scope.
fn stmts_have_top_level_decl_or_raw(stmts: &[Stmt]) -> bool {
    stmts.iter().any(|s| {
        matches!(
            s,
            Stmt::Let(..)
                | Stmt::Lets(..)
                | Stmt::Const(..)
                | Stmt::FunctionDecl { .. }
                | Stmt::Raw(_)
        )
    })
}

fn strip_dead_else_in_stmt_children(stmt: &mut Stmt) -> bool {
    match stmt {
        Stmt::FunctionDecl { .. } => false,
        Stmt::Block(b) | Stmt::LoopForever(b) | Stmt::While(_, b) => strip_dead_else_in_stmts(b),
        Stmt::If(_, then_b, else_b) => {
            let mut changed = strip_dead_else_in_stmts(then_b);
            if let Some(eb) = else_b {
                changed |= strip_dead_else_in_stmts(eb);
            }
            changed
        }
        // Recurse only into child statement lists inside `inner`; NEVER unwrap an `If` that is
        // the direct single body of a `Labeled` statement (would change `break label` scope).
        Stmt::Labeled(_, inner) => strip_dead_else_in_stmt_children(inner),
        Stmt::Switch(_, cases) => {
            let mut changed = false;
            for c in cases {
                changed |= strip_dead_else_in_stmts(c.body_mut());
            }
            changed
        }
        Stmt::TryCatch { body, handler, .. } => {
            let mut changed = strip_dead_else_in_stmts(body);
            changed |= strip_dead_else_in_stmts(handler);
            changed
        }
        _ => false,
    }
}

/// Unwraps `if (cond) { <terminates> } else { else_stmts }` into
/// `if (cond) { <terminates> } else_stmts...` whenever `then_body` unconditionally terminates and
/// `else_stmts` introduces no top-level block-scoped declarations.
fn strip_dead_else_in_stmts(stmts: &mut Vec<Stmt>) -> bool {
    let mut changed = false;
    let mut i = 0usize;
    while i < stmts.len() {
        changed |= strip_dead_else_in_stmt_children(&mut stmts[i]);
        let can_unwrap = match &stmts[i] {
            Stmt::If(_, then_b, Some(else_b)) => {
                stmts_unconditionally_terminate(then_b) && !stmts_have_top_level_decl_or_raw(else_b)
            }
            _ => false,
        };
        if can_unwrap {
            let Stmt::If(_, _, else_opt) = &mut stmts[i] else {
                unreachable!()
            };
            let else_stmts = else_opt.take().expect("checked Some");
            if !else_stmts.is_empty() {
                stmts.splice(i + 1..i + 1, else_stmts);
            }
            changed = true;
        }
        i += 1;
    }
    changed
}

// =============================================================================================
// Fresh-array `.slice()` stripping & single-use ordered-element IIFE folding
// =============================================================================================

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
        .find(|(k, _)| k == mires_jsast::ptr::WINDOW)
        .is_some_and(|(_, v)| is_non_undefined_window_val(v))
}

fn is_fresh_read_array_or_literal(expr: &Expr, window_locals: &HashSet<String>) -> bool {
    match expr {
        Expr::Array(_) => true,
        Expr::Seq(items) => matches!(items.last(), Some(Expr::Array(_))),
        Expr::Call(callee, args) => {
            rt_shim_member(callee) == Some(ShimHelper::ReadArray)
                && matches!(
                    args.as_slice(),
                    [ArgOrElem::Value(arg0), ArgOrElem::Value(_)]
                        if is_window_slot_expr(arg0)
                            || matches!(arg0, Expr::Ident(id) if window_locals.contains(id))
                )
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
        |e| matches!(e, Expr::Call(c, _) if rt_shim_member(c) == Some(ShimHelper::ReadArray)),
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
        if !ctx.scope.is_direct() {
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
                    if rt_shim_member(callee) == Some(ShimHelper::ReadArray) =>
                {
                    if let [ArgOrElem::Value(Expr::Ident(id)), ArgOrElem::Value(arg1)] =
                        args.as_slice()
                    {
                        if self.candidates.contains(id) {
                            self.visit_expr(arg1);
                            return;
                        }
                    }
                    jsast::walk_expr(self, expr);
                }
                Expr::Assign(lhs, rhs) => {
                    if !matches!(lhs, AssignTarget::Ident(_)) {
                        self.visit_assign_target(lhs);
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
        Expr::Array(items) => items.iter().all(|item| {
            item.as_value()
                .is_some_and(|e| indexed_reads_in_order(e, param, reads))
        }),
        Expr::Seq(items) => items
            .iter()
            .all(|item| indexed_reads_in_order(item, param, reads)),
        Expr::Call(..)
        | Expr::New(..)
        | Expr::Assign(..)
        | Expr::CompoundAssign(..)
        | Expr::Cond(..)
        | Expr::Arrow(..)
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
        Expr::Array(items) => {
            for item in items {
                subst_indexed_param(item.expr_mut(), param, replacements);
            }
        }
        Expr::Seq(items) => {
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
    let [ArgOrElem::Value(arg)] = args.as_slice() else {
        return false;
    };
    let Expr::Arrow(params, ArrowBody::Expr(body)) = callee.as_ref() else {
        return false;
    };
    let [param] = params.as_slice() else {
        return false;
    };
    let items_len = match arg {
        Expr::Array(items) if items.iter().all(|it| it.as_value().is_some()) => items.len(),
        Expr::Seq(seq_items) => match seq_items.last() {
            Some(Expr::Array(items)) if items.iter().all(|it| it.as_value().is_some()) => {
                items.len()
            }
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
    let Some(ArgOrElem::Value(arg)) = args.pop() else {
        unreachable!()
    };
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
    let mut replacements: Vec<Option<Expr>> = items
        .into_iter()
        .map(|it| match it {
            ArgOrElem::Value(e) => Some(e),
            ArgOrElem::Spread(_) => unreachable!(),
        })
        .collect();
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
/// ones), and folds single-use `(b => ...)(..., [e0, e1, ...])` array-element IIFEs.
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

fn is_fresh_unaliased_array_alloc(expr: &Expr, local_names: &HashSet<String>) -> bool {
    match expr {
        Expr::Array(_) => true,
        Expr::New(callee, args) => {
            let Expr::Ident(ctor) = callee.as_ref() else {
                return false;
            };
            if TypedArrayKind::from_ctor_name(ctor).is_none() || local_names.contains(ctor) {
                return false;
            }
            match args.as_slice() {
                [] => true,
                // Only accept guaranteed-numeric lengths or fresh array literals — never an
                // arbitrary identifier/expression that could be a shared `ArrayBuffer`!
                [ArgOrElem::Value(arg0)] => {
                    matches!(arg0, Expr::Array(_))
                        || exact_u32(arg0).is_some()
                        || is_guaranteed_int_expr(arg0)
                }
                _ => false,
            }
        }
        _ => false,
    }
}

fn is_zero_arg_ident_slice(expr: &Expr, ident: &str) -> bool {
    matches!(
        expr,
        Expr::Call(callee, args)
            if args.is_empty()
                && matches!(
                    callee.as_ref(),
                    Expr::Member(obj, prop)
                        if prop == "slice" && matches!(obj.as_ref(), Expr::Ident(id) if id == ident)
                )
    )
}

fn is_flat_non_looping_stmt(stmt: &Stmt) -> bool {
    matches!(
        stmt,
        Stmt::ExprStmt(_)
            | Stmt::Return(Some(_))
            | Stmt::Let(_, Some(_))
            | Stmt::Lets(_)
            | Stmt::Const(_, _)
            | Stmt::Throw(_)
    )
}

fn stmt_defines_fresh_alloc_local<'a>(
    stmt: &'a Stmt,
    candidates: &HashSet<String>,
    local_names: &HashSet<String>,
) -> Vec<&'a str> {
    let mut out = Vec::new();
    match stmt {
        Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(name), rhs))
            if candidates.contains(name) && is_fresh_unaliased_array_alloc(rhs, local_names) =>
        {
            out.push(name.as_str());
        }
        Stmt::Let(name, Some(rhs)) | Stmt::Const(name, rhs)
            if candidates.contains(name) && is_fresh_unaliased_array_alloc(rhs, local_names) =>
        {
            out.push(name.as_str());
        }
        Stmt::Lets(decls) => {
            for (name, init) in decls {
                if let Some(rhs) = init {
                    if candidates.contains(name) && is_fresh_unaliased_array_alloc(rhs, local_names)
                    {
                        out.push(name.as_str());
                    }
                }
            }
        }
        _ => {}
    }
    out
}

fn replace_ident_slice_in_stmt(stmt: &mut Stmt, target: &str) -> bool {
    struct Replacer<'a> {
        target: &'a str,
        replaced: bool,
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
            if is_zero_arg_ident_slice(expr, self.target) {
                *expr = Expr::Ident(self.target.to_owned());
                self.replaced = true;
                return;
            }
            jsast::walk_expr_mut(self, expr);
        }
    }
    let mut r = Replacer {
        target,
        replaced: false,
    };
    r.visit_stmt_mut(stmt);
    r.replaced
}

/// Elides 0-arg `.slice()` calls on freshly allocated local TypedArrays or Array literals
/// (`x = new Uint32Array(N); ... x[i] = v; ... y = x.slice();` -> `y = x;`) whenever `x` is
/// written once, never escapes before `.slice()`, and has no reads after `.slice()`.
fn elide_dead_source_slices(body: &mut Vec<Stmt>, local_names: &HashSet<String>) -> bool {
    if local_names.is_empty()
        || !any_local_expr_in_stmts(body, |e| {
            matches!(
                e,
                Expr::Call(callee, args)
                    if args.is_empty()
                        && matches!(
                            callee.as_ref(),
                            Expr::Member(obj, prop)
                                if prop == "slice" && matches!(obj.as_ref(), Expr::Ident(_))
                        )
            )
        })
    {
        return false;
    }

    let rw = scan_local_rw_usage(body, Some(local_names));
    if rw.has_raw {
        return false;
    }

    let mut candidates: HashSet<String> = HashSet::new();
    let mut total_decls: HashMap<String, usize> = HashMap::new();
    visit_local_writes_stmts(body, |name, kind, ctx| {
        if !ctx.scope.is_direct() {
            return;
        }
        if matches!(
            kind,
            LocalWrite::LetUninit | LocalWrite::LetInit(_) | LocalWrite::ConstInit(_)
        ) {
            *total_decls.entry(name.to_owned()).or_default() += 1;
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
        if is_fresh_unaliased_array_alloc(rhs, local_names) {
            candidates.insert(name.to_owned());
        }
    });
    candidates.retain(|n| total_decls.get(n).copied().unwrap_or(0) <= 1);
    if candidates.is_empty() {
        return false;
    }

    // Verify globally that every candidate is strictly non-escaping and has exactly one 0-arg
    // `.slice()` call across the entire function.
    struct EscapeCheck<'a> {
        candidates: &'a mut HashSet<String>,
        slice_calls: HashMap<String, usize>,
    }
    impl Visit for EscapeCheck<'_> {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            match stmt {
                Stmt::FunctionDecl { .. } => {}
                Stmt::ExprStmt(Expr::Call(callee, args))
                    if matches!(
                        callee.as_ref(),
                        Expr::Member(obj, prop)
                            if (prop == "fill" || prop == "set")
                                && matches!(obj.as_ref(), Expr::Ident(id) if self.candidates.contains(id))
                    ) =>
                {
                    for a in args {
                        self.visit_expr(a.expr());
                    }
                }
                _ => jsast::walk_stmt(self, stmt),
            }
        }
        fn visit_assign_target(&mut self, target: &AssignTarget) {
            match target {
                AssignTarget::Ident(_) => {}
                AssignTarget::Index(base, idx) if matches!(base.as_ref(), Expr::Ident(id) if self.candidates.contains(id)) =>
                {
                    self.visit_expr(idx);
                }
                _ => jsast::walk_assign_target(self, target),
            }
        }
        fn visit_expr(&mut self, expr: &Expr) {
            match expr {
                Expr::Arrow(..) => {}
                Expr::Assign(lhs, rhs) | Expr::CompoundAssign(_, lhs, rhs) => {
                    self.visit_assign_target(lhs);
                    self.visit_expr(rhs);
                }
                Expr::Index(base, idx) if matches!(base.as_ref(), Expr::Ident(id) if self.candidates.contains(id)) =>
                {
                    self.visit_expr(idx);
                }
                Expr::Member(obj, prop)
                    if (prop == "length" || prop == "byteLength")
                        && matches!(obj.as_ref(), Expr::Ident(id) if self.candidates.contains(id)) =>
                    {}
                Expr::Call(callee, args)
                    if args.is_empty()
                        && matches!(
                            callee.as_ref(),
                            Expr::Member(obj, prop)
                                if prop == "slice"
                                    && matches!(obj.as_ref(), Expr::Ident(id) if self.candidates.contains(id))
                        ) =>
                {
                    if let Expr::Member(obj, _) = callee.as_ref() {
                        if let Expr::Ident(id) = obj.as_ref() {
                            *self.slice_calls.entry(id.clone()).or_default() += 1;
                        }
                    }
                }
                Expr::Ident(id) => {
                    self.candidates.remove(id);
                }
                _ => jsast::walk_expr(self, expr),
            }
        }
    }
    let mut check = EscapeCheck {
        candidates: &mut candidates,
        slice_calls: HashMap::new(),
    };
    check.visit_stmts(body);
    let slice_calls = check.slice_calls;
    candidates.retain(|name| slice_calls.get(name).copied() == Some(1));
    if candidates.is_empty() {
        return false;
    }

    let mut changed = false;
    visit_local_blocks_mut(body, false, |stmts| {
        for i in 0..stmts.len() {
            let defined: Vec<String> =
                stmt_defines_fresh_alloc_local(&stmts[i], &candidates, local_names)
                    .into_iter()
                    .map(str::to_owned)
                    .collect();
            for name in defined {
                let total_reads = rw.usage[&name].reads;
                if count_ident_reads_stmts(&stmts[i..=i], &name) != 0 {
                    continue;
                }
                let Some(slice_j) = (i + 1..stmts.len()).find(|&j| {
                    is_flat_non_looping_stmt(&stmts[j])
                        && any_local_expr_in_stmts(&stmts[j..=j], |e| {
                            is_zero_arg_ident_slice(e, &name)
                        })
                }) else {
                    continue;
                };
                if count_ident_reads_stmts(&stmts[slice_j..=slice_j], &name) != 1 {
                    continue;
                }
                let mid_reads = count_ident_reads_stmts(&stmts[i + 1..slice_j], &name);
                if mid_reads + 1 != total_reads {
                    continue;
                }
                if replace_ident_slice_in_stmt(&mut stmts[slice_j], &name) {
                    changed = true;
                }
            }
        }
    });
    changed
}

// =============================================================================================
// Dead local assignment & single-write local copy cleanup inside loops
// =============================================================================================

fn is_trivially_pure_rhs(expr: &Expr) -> bool {
    matches!(
        expr,
        Expr::Ident(_) | Expr::Num(_) | Expr::Str(_) | Expr::Bool(_) | Expr::Null | Expr::Undefined
    )
}

fn stmts_have_any_loop(stmts: &[Stmt]) -> bool {
    any_local_stmt(stmts, |s| {
        matches!(s, Stmt::While(..) | Stmt::LoopForever(..))
    })
}

fn stmts_have_nested_closure(stmts: &[Stmt]) -> bool {
    any_local_stmt(stmts, |s| matches!(s, Stmt::FunctionDecl { .. }))
        || any_local_expr_in_stmts(stmts, |e| matches!(e, Expr::Arrow(..)))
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
            Stmt::While(_, b) | Stmt::LoopForever(b) => visit_in_loop_blocks_mut(b, true, f),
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
                    visit_in_loop_blocks_mut(c.body_mut(), in_loop, f);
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

/// Drops dead trivially-pure local assignments inside loops and propagates single-write
/// local-to-local copies (`dst = src;`) across trailing statements where `src` is not rewritten.
pub(super) fn cleanup_dead_local_assigns(body: &mut Vec<Stmt>, local_names: &HashSet<String>) {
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
                    Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(name), rhs)) => {
                        if local_names.contains(name)
                            && read_counts.get(name).copied().unwrap_or(0) == 0
                            && is_trivially_pure_rhs(rhs)
                        {
                            stmts.remove(i);
                            removed_any = true;
                            continue;
                        }
                    }
                    Stmt::ExprStmt(Expr::Seq(arms)) => {
                        let before = arms.len();
                        arms.retain(|arm| {
                            if let Expr::Assign(AssignTarget::Ident(name), rhs) = arm {
                                if local_names.contains(name)
                                    && read_counts.get(name).copied().unwrap_or(0) == 0
                                    && is_trivially_pure_rhs(rhs)
                                {
                                    return false;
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

    // Propagate single-write local copy `dst = src;` within its block when `dst` is written once
    // globally, all reads lie in the trailing statements, and `src` is not rewritten before the
    // last read of `dst`.
    let rw = scan_local_rw_usage(body, Some(local_names));
    if rw.has_raw {
        return;
    }
    visit_in_loop_blocks_mut(body, false, &mut |stmts| {
        let mut i = 0usize;
        while i + 1 < stmts.len() {
            let matched = match &stmts[i] {
                Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(dst), rhs)) => match rhs.as_ref() {
                    Expr::Ident(src)
                        if dst != src
                            && local_names.contains(dst)
                            && local_names.contains(src)
                            && rw
                                .usage
                                .get(dst)
                                .is_some_and(|u| u.writes == 1 && !u.in_closure && !u.shadowed) =>
                    {
                        Some((dst.clone(), src.clone(), rw.usage[dst].reads))
                    }
                    _ => None,
                },
                _ => None,
            };
            let Some((dst, src, total_reads)) = matched else {
                i += 1;
                continue;
            };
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
            subst_ident_stmts(&mut stmts[i + 1..last_read_excl], &dst, &Expr::Ident(src));
            stmts.remove(i);
        }
    });
}

// =============================================================================================
// Full-buffer `raw_array_to_ref` subarray elision & inline `$w` unwindow fast path
// =============================================================================================

/// Rewrites `raw_array_to_ref` fast-path `buf.subarray(off, off + N)` branches into
/// `off === 0 && buf.length === N ? buf : buf.subarray(off, off + N)` after inline pricing
/// (`PostOptMode::SizeFirst` and `SpeedFirst`), avoiding per-access TypedArray view allocations
/// on full-buffer window slots without inflating inline probe costs.
pub(super) fn elide_full_length_raw_array_subarray(body: &mut [Stmt]) {
    fn is_pure_member_chain(mut expr: &Expr) -> bool {
        for _ in 0..8 {
            match expr {
                Expr::Ident(_) => return true,
                Expr::Member(obj, _) => expr = obj,
                _ => return false,
            }
        }
        false
    }

    fn is_pure_slot_atom(expr: &Expr) -> bool {
        matches!(expr, Expr::Ident(_) | Expr::Num(_))
            || matches!(
                expr,
                Expr::Member(obj, prop)
                    if (prop == mires_jsast::ptr::BUF || prop == mires_jsast::ptr::OFF)
                        && is_pure_member_chain(obj)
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
            if let Expr::Cond(cond, then_e, else_e) = expr {
                if let Some((ShimHelper::ArrayRef, fb_args)) = rt_shim_call(else_e) {
                    if let Some(ArgOrElem::Value(Expr::Num(len_f))) = fb_args.get(1) {
                        if len_f.is_finite() && *len_f >= 1.0 && len_f.fract() == 0.0 {
                            let len_val = *len_f;
                            if let Expr::Call(callee, sub_args) = then_e.as_ref() {
                                if let [ArgOrElem::Value(off_expr), ArgOrElem::Value(end_expr)] =
                                    sub_args.as_slice()
                                {
                                    if let Expr::Member(buf_expr, prop) = callee.as_ref() {
                                        let end_matches = matches!(
                                            end_expr,
                                            Expr::Binary(BinOp::Add, l, r)
                                                if l.as_ref() == off_expr
                                                    && matches!(r.as_ref(), Expr::Num(n) if *n == len_val)
                                        ) || (matches!(off_expr, Expr::Num(n) if *n == 0.0)
                                            && matches!(end_expr, Expr::Num(n) if *n == len_val));
                                        if prop == "subarray"
                                            && end_matches
                                            && is_pure_slot_atom(buf_expr)
                                            && is_pure_slot_atom(off_expr)
                                        {
                                            let buf_c = (**buf_expr).clone();
                                            let off_c = off_expr.clone();
                                            let orig_sub =
                                                std::mem::replace(then_e.as_mut(), Expr::Undefined);
                                            let len_check = jsast::binary(
                                                BinOp::StrictEq,
                                                jsast::member(buf_c.clone(), "length"),
                                                jsast::num(len_val),
                                            );
                                            let guard = if matches!(off_c, Expr::Num(n) if n == 0.0)
                                            {
                                                len_check
                                            } else {
                                                jsast::binary(
                                                    BinOp::And,
                                                    jsast::binary(
                                                        BinOp::StrictEq,
                                                        off_c,
                                                        jsast::num(0.0),
                                                    ),
                                                    len_check,
                                                )
                                            };
                                            *then_e.as_mut() = jsast::cond(guard, buf_c, orig_sub);
                                            self.visit_expr_mut(cond);
                                            self.visit_expr_mut(else_e);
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

fn is_unwindow_member(expr: &Expr, ident: &str, prop: &str) -> bool {
    matches!(
        expr,
        Expr::Member(obj, p) if p == prop && matches!(obj.as_ref(), Expr::Ident(id) if id == ident)
    )
}

fn key_starts_with_unwindow_off(key: &Expr, t: &str) -> bool {
    is_unwindow_member(key, t, mires_jsast::ptr::OFF)
        || matches!(
            key,
            Expr::Binary(BinOp::Add, l, r)
                if is_unwindow_member(l, t, mires_jsast::ptr::OFF) && !expr_mentions_ident(r, t)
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
            jsast::member(jsast::id(target), mires_jsast::ptr::WINDOW),
            jsast::undefined(),
        ),
    )
}

fn match_unwindow_seq_temp(expr: &Expr) -> Option<&str> {
    let Expr::Seq(items) = expr else {
        return None;
    };
    if items.len() != 2 {
        return None;
    }
    let Expr::Assign(AssignTarget::Ident(t), rhs) = &items[0] else {
        return None;
    };
    if !is_unwindow_member(&items[1], t, mires_jsast::ptr::BUF) {
        return None;
    }
    let (ShimHelper::Unwindow, args) = rt_shim_call(rhs)? else {
        return None;
    };
    let valid_args = match args {
        [ArgOrElem::Value(a0)] => !expr_mentions_ident(a0, t),
        [ArgOrElem::Value(a0), ArgOrElem::Value(a1)] => {
            !expr_mentions_ident(a0, t) && !expr_has_side_effect(a1) && !expr_mentions_ident(a1, t)
        }
        _ => false,
    };
    if !valid_args {
        return None;
    }
    Some(t.as_str())
}

fn rewrite_unwindow_seq_fast(seq_expr: &mut Expr, expected_t: &str) {
    let Expr::Seq(items) = seq_expr else {
        return;
    };
    let Expr::Assign(_, rhs) = &mut items[0] else {
        return;
    };
    let orig_rhs = std::mem::replace(rhs.as_mut(), Expr::Undefined);
    let Expr::Call(callee, mut call_args) = orig_rhs else {
        unreachable!()
    };
    if let ArgOrElem::Value(Expr::Ident(p_name)) = &call_args[0] {
        let p_name = p_name.clone();
        let fallback = Expr::Call(callee, call_args);
        *rhs.as_mut() = jsast::cond(
            build_unwindow_fast_check(&p_name),
            jsast::id(&p_name),
            fallback,
        );
    } else {
        let ArgOrElem::Value(arg0) =
            std::mem::replace(&mut call_args[0], ArgOrElem::Value(jsast::id(expected_t)))
        else {
            unreachable!()
        };
        let fallback = Expr::Call(callee, call_args);
        let init_assign = jsast::assign(jsast::AssignTarget::ident(expected_t), arg0);
        let check_assign = jsast::assign(
            jsast::AssignTarget::ident(expected_t),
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
    }
}

/// Inline zero-allocation `$w !== void 0` fast path for non-hoisted `($t = __rt.unwindow(p),
/// $t.$b)[$t.$o + idx]` element accesses and split pair assignments (`d1 = ($t = __rt.unwindow(p),
/// $t.$b); d2 = $t.$o + idx;`).
pub(super) fn inline_unwindow_fast_path(body: &mut [Stmt]) {
    let has_unwindow = any_local_expr_in_stmts(
        body,
        |e| matches!(e, Expr::Call(c, _) if rt_shim_member(c) == Some(ShimHelper::Unwindow)),
    );
    if !has_unwindow
        || any_local_stmt(body, |s| matches!(s, Stmt::Raw(_)))
        || any_local_expr_in_stmts(body, |e| matches!(e, Expr::Raw(_)))
    {
        return;
    }
    let reads = tally_ident_reads_stmts(body);

    struct Rewriter<'a> {
        reads: &'a HashMap<String, usize>,
    }
    impl Rewriter<'_> {
        fn rewrite_pair_assigns(&self, first: &mut Expr, second: &Expr) {
            let (
                Expr::Assign(AssignTarget::Ident(d1), rhs1),
                Expr::Assign(AssignTarget::Ident(d2), rhs2),
            ) = (first, second)
            else {
                return;
            };
            let Some(t) = match_unwindow_seq_temp(rhs1).map(str::to_owned) else {
                return;
            };
            if d1 != &t
                && d2 != &t
                && self.reads.get(&t).copied() == Some(2)
                && key_starts_with_unwindow_off(rhs2, &t)
            {
                rewrite_unwindow_seq_fast(rhs1, &t);
            }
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
                Stmt::Block(b) | Stmt::LoopForever(b) => self.rewrite_stmt_slice(b),
                Stmt::While(c, b) => {
                    self.visit_expr_mut(c);
                    self.rewrite_stmt_slice(b);
                }
                Stmt::Switch(d, cases) => {
                    self.visit_expr_mut(d);
                    for c in cases {
                        for t in c.tests_mut() {
                            self.visit_expr_mut(t);
                        }
                        self.rewrite_stmt_slice(c.body_mut());
                    }
                }
                Stmt::TryCatch { body, handler, .. } => {
                    self.rewrite_stmt_slice(body);
                    self.rewrite_stmt_slice(handler);
                }
                _ => jsast::walk_stmt_mut(self, stmt),
            }
        }
        fn visit_assign_target_mut(&mut self, target: &mut AssignTarget) {
            if let AssignTarget::Index(base, key) = target {
                if let Some(t) = match_unwindow_seq_temp(base).map(str::to_owned) {
                    if self.reads.get(&t).copied() == Some(2)
                        && key_starts_with_unwindow_off(key, &t)
                    {
                        rewrite_unwindow_seq_fast(base, &t);
                    }
                }
            }
            jsast::walk_assign_target_mut(self, target);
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

    let mut rw = Rewriter { reads: &reads };
    rw.rewrite_stmt_slice(body);
}
