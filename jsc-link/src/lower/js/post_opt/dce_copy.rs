//! Post-SROA constant/switch folding, single-assign literal propagation, redundant fresh-array
//! `.slice()` / IIFE cleanup, and dead local assignment cleanup.

use std::collections::{BTreeMap, HashMap, HashSet};

use jsc_runtime::rt_helper::ShimHelper;
use mires_jsast::jsast::{
    self, ArgOrElem, ArrowBody, AssignTarget, BinOp, Expr, Stmt, UnOp, Visit, VisitMut,
};

use super::super::ast_util::{
    any_local_expr_in_stmts, any_local_stmt, count_ident_reads_expr, count_ident_reads_stmts,
    exact_u32, expr_has_side_effect, expr_mentions_ident, has_unlabeled_switch_break,
    is_pure_math_callee, rt_shim_call, rt_shim_member, scan_local_rw_usage, subst_ident_stmts,
    tally_ident_reads_stmts, visit_local_blocks_mut, visit_local_writes_stmts,
    visit_local_writes_stmts_with, LocalWrite, TypedArrayKind, WriteScanMode,
};
use super::fold::{
    fold_stmt_list_with_hint, is_guaranteed_int_expr, is_modular_int_typed_array_ctor, SimpleLit,
};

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

fn is_simple_lit_expr(expr: &Expr) -> bool {
    match expr {
        Expr::Num(n) => n.is_finite(),
        Expr::Unary(UnOp::Neg, inner) => {
            matches!(inner.as_ref(), Expr::Num(n) if n.is_finite())
        }
        Expr::Str(s) => s.len() <= 32,
        Expr::Bool(_) | Expr::Null | Expr::Undefined => true,
        _ => false,
    }
}

fn copy_or_neg_ident(expr: &Expr) -> Option<&str> {
    match expr {
        Expr::Ident(id) => Some(id.as_str()),
        Expr::Unary(UnOp::Neg, inner) => match inner.as_ref() {
            Expr::Ident(id) => Some(id.as_str()),
            _ => None,
        },
        _ => None,
    }
}

/// Collects the closed set of `uninit_locals` that could possibly be propagated by
/// `prop_local_lits_in_block` (single-direct-write literal assignments at non-last block
/// positions, plus transitive single-write copy/negation chains rooted at them).
fn collect_prop_lit_candidates(body: &[Stmt], uninit_locals: &HashSet<String>) -> HashSet<String> {
    struct Scan<'a> {
        uninit_locals: &'a HashSet<String>,
        direct_writes: HashMap<&'a str, u8>,
        lit_seeds: Vec<&'a str>,
        copy_edges: Vec<(&'a str, &'a str)>,
    }

    impl<'a> Scan<'a> {
        fn record_assign(&mut self, name: &'a str, rhs: &'a Expr, has_trailing: bool) {
            if !self.uninit_locals.contains(name) {
                return;
            }
            let count = self.direct_writes.entry(name).or_insert(0);
            *count = count.saturating_add(1);
            if has_trailing {
                if is_simple_lit_expr(rhs) {
                    self.lit_seeds.push(name);
                } else if let Some(src) = copy_or_neg_ident(rhs) {
                    if self.uninit_locals.contains(src) {
                        self.copy_edges.push((src, name));
                    }
                }
            }
        }

        fn scan_block(&mut self, stmts: &'a [Stmt]) {
            let last = stmts.len().saturating_sub(1);
            for (i, stmt) in stmts.iter().enumerate() {
                self.scan_stmt(stmt, i < last);
            }
        }

        fn scan_stmt(&mut self, stmt: &'a Stmt, has_trailing: bool) {
            match stmt {
                Stmt::FunctionDecl { .. } => {}
                Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(name), rhs)) => {
                    self.record_assign(name.as_str(), rhs, has_trailing);
                }
                Stmt::ExprStmt(Expr::Seq(items)) => {
                    for item in items {
                        if let Expr::Assign(AssignTarget::Ident(name), rhs) = item {
                            self.record_assign(name.as_str(), rhs, has_trailing);
                        }
                    }
                }
                Stmt::Block(b) | Stmt::While(_, b) | Stmt::LoopForever(b) => self.scan_block(b),
                Stmt::If(_, tb, eb) => {
                    self.scan_block(tb);
                    if let Some(e) = eb {
                        self.scan_block(e);
                    }
                }
                Stmt::Labeled(_, inner) => self.scan_stmt(inner, false),
                Stmt::Switch(_, cases) => {
                    for c in cases {
                        self.scan_block(c.body());
                    }
                }
                Stmt::TryCatch { body, handler, .. } => {
                    self.scan_block(body);
                    self.scan_block(handler);
                }
                _ => {}
            }
        }
    }

    let mut scan = Scan {
        uninit_locals,
        direct_writes: HashMap::new(),
        lit_seeds: Vec::new(),
        copy_edges: Vec::new(),
    };
    scan.scan_block(body);

    let mut worklist: Vec<&str> = Vec::new();
    let mut visited: HashSet<&str> = HashSet::new();
    for seed in scan.lit_seeds {
        if scan.direct_writes.get(seed).copied() == Some(1) && visited.insert(seed) {
            worklist.push(seed);
        }
    }
    if worklist.is_empty() {
        return HashSet::new();
    }

    if !scan.copy_edges.is_empty() {
        let mut adj: HashMap<&str, Vec<&str>> = HashMap::new();
        for (src, dst) in scan.copy_edges {
            if scan.direct_writes.get(dst).copied() == Some(1) {
                adj.entry(src).or_default().push(dst);
            }
        }
        let mut idx = 0usize;
        while idx < worklist.len() {
            let cur = worklist[idx];
            idx += 1;
            if let Some(nexts) = adj.get(cur) {
                for &dst in nexts {
                    if visited.insert(dst) {
                        worklist.push(dst);
                    }
                }
            }
        }
    }

    visited.into_iter().map(str::to_owned).collect()
}

fn prop_local_lits_in_single_block(
    stmts: &mut Vec<Stmt>,
    single_write_reads: &HashMap<String, usize>,
) -> bool {
    let mut changed = false;
    let mut i = 0;
    while i + 1 < stmts.len() {
        // Handle both standalone `x = lit;` and comma-sequence `a = lit1, b = lit2;`
        if let Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(name), rhs)) = &stmts[i] {
            if let Some(&total_reads) = single_write_reads.get(name) {
                if let Some(lit) = SimpleLit::from_expr(rhs) {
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
                    if let Some(&total_reads) = single_write_reads.get(name) {
                        if let Some(lit) = SimpleLit::from_expr(rhs) {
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

#[derive(Default)]
struct FoldPreScan {
    has_any_zero_arg_slice: bool,
    has_arrow_iife: bool,
    has_read_array_ident_arg: bool,
    has_local_ident_slice: bool,
    has_if_else: bool,
    has_unwindow: bool,
    has_int_typed_array_new: bool,
    has_uninit_lit_assign: bool,
}

/// Zero-allocation single-pass presence scan gating `.slice()`, arrow-IIFE, dead-`else`,
/// TypedArray store simplification, and single-assign literal propagation sub-passes in
/// [`fold_constants_and_switches`].
fn prescan_fold_targets(
    body: &[Stmt],
    local_names: &HashSet<String>,
    uninit_locals: &HashSet<String>,
) -> FoldPreScan {
    struct Scanner<'a> {
        local_names: &'a HashSet<String>,
        uninit_locals: &'a HashSet<String>,
        in_arrow: bool,
        out: FoldPreScan,
    }
    impl Scanner<'_> {
        fn check_uninit_lit_stmt(&mut self, stmt: &Stmt) {
            match stmt {
                Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(name), rhs)) => {
                    if self.uninit_locals.contains(name) && is_simple_lit_expr(rhs) {
                        self.out.has_uninit_lit_assign = true;
                    }
                }
                Stmt::ExprStmt(Expr::Seq(items)) => {
                    for item in items {
                        if let Expr::Assign(AssignTarget::Ident(name), rhs) = item {
                            if self.uninit_locals.contains(name) && is_simple_lit_expr(rhs) {
                                self.out.has_uninit_lit_assign = true;
                                break;
                            }
                        }
                    }
                }
                _ => {}
            }
        }
    }
    impl Visit for Scanner<'_> {
        fn visit_stmts(&mut self, stmts: &[Stmt]) {
            let last = stmts.len().saturating_sub(1);
            for (i, stmt) in stmts.iter().enumerate() {
                if i < last
                    && !self.in_arrow
                    && !self.out.has_uninit_lit_assign
                    && !self.uninit_locals.is_empty()
                {
                    self.check_uninit_lit_stmt(stmt);
                }
                self.visit_stmt(stmt);
            }
        }

        fn visit_stmt(&mut self, stmt: &Stmt) {
            if matches!(stmt, Stmt::FunctionDecl { .. }) {
                return;
            }
            if !self.in_arrow && matches!(stmt, Stmt::If(_, _, Some(_))) {
                self.out.has_if_else = true;
            }
            jsast::walk_stmt(self, stmt);
        }

        fn visit_expr(&mut self, expr: &Expr) {
            match expr {
                Expr::Arrow(..) => {
                    let prev = self.in_arrow;
                    self.in_arrow = true;
                    jsast::walk_expr(self, expr);
                    self.in_arrow = prev;
                }
                Expr::New(callee, _) => {
                    if !self.in_arrow
                        && !self.out.has_int_typed_array_new
                        && matches!(
                            callee.as_ref(),
                            Expr::Ident(id) if is_modular_int_typed_array_ctor(id)
                        )
                    {
                        self.out.has_int_typed_array_new = true;
                    }
                    jsast::walk_expr(self, expr);
                }
                Expr::Call(callee, args) => {
                    if !self.in_arrow
                        && !self.out.has_unwindow
                        && rt_shim_member(callee) == Some(ShimHelper::Unwindow)
                    {
                        self.out.has_unwindow = true;
                    }
                    if args.is_empty() {
                        if let Expr::Member(recv, prop) = callee.as_ref() {
                            if prop == "slice" {
                                self.out.has_any_zero_arg_slice = true;
                                if !self.in_arrow
                                    && matches!(recv.as_ref(), Expr::Ident(id) if self.local_names.contains(id))
                                {
                                    self.out.has_local_ident_slice = true;
                                }
                            }
                        }
                    } else if args.len() == 1 {
                        if matches!(
                            callee.as_ref(),
                            Expr::Arrow(params, ArrowBody::Expr(_)) if params.len() == 1
                        ) {
                            self.out.has_arrow_iife = true;
                        }
                    } else if !self.in_arrow
                        && !self.out.has_read_array_ident_arg
                        && !self.local_names.is_empty()
                        && rt_shim_member(callee) == Some(ShimHelper::ReadArray)
                        && matches!(
                            args.as_slice(),
                            [ArgOrElem::Value(Expr::Ident(id)), ArgOrElem::Value(_)]
                                if self.local_names.contains(id)
                        )
                    {
                        self.out.has_read_array_ident_arg = true;
                    }
                    jsast::walk_expr(self, expr);
                }
                _ => jsast::walk_expr(self, expr),
            }
        }
    }

    let mut scanner = Scanner {
        local_names,
        uninit_locals,
        in_arrow: false,
        out: FoldPreScan::default(),
    };
    scanner.visit_stmts(body);
    scanner.out
}

pub(super) fn fold_constants_and_switches(
    body: &mut Vec<Stmt>,
    uninit_locals: &HashSet<String>,
    local_names: &HashSet<String>,
) {
    for _ in 0..3 {
        let pre = prescan_fold_targets(body, local_names, uninit_locals);
        let strip_changed = if pre.has_any_zero_arg_slice || pre.has_arrow_iife {
            strip_redundant_read_array_slices(
                body,
                local_names,
                pre.has_any_zero_arg_slice && pre.has_read_array_ident_arg,
            )
        } else {
            false
        };
        let mut changed = strip_changed;
        if pre.has_unwindow {
            changed |= cse_straight_line_unwindow(body, local_names);
        }
        if !local_names.is_empty() && (pre.has_local_ident_slice || strip_changed) {
            changed |= elide_dead_source_slices(body, local_names);
        }
        changed |= fold_stmt_list_with_hint(body, local_names, Some(pre.has_int_typed_array_new));
        if pre.has_if_else {
            changed |= strip_dead_else_in_stmts(body);
        }
        if !uninit_locals.is_empty() && (pre.has_uninit_lit_assign || changed) {
            let lit_candidates = collect_prop_lit_candidates(body, uninit_locals);
            if !lit_candidates.is_empty() {
                let rw = scan_local_rw_usage(body, Some(&lit_candidates));
                if !rw.has_raw {
                    let single_write_reads: HashMap<String, usize> = rw
                        .usage
                        .into_iter()
                        .filter(|(_, u)| {
                            u.writes == 1 && u.reads >= 1 && !u.in_closure && !u.shadowed
                        })
                        .map(|(n, u)| (n, u.reads))
                        .collect();
                    if !single_write_reads.is_empty() {
                        changed |= prop_local_lits_in_block(body, &single_write_reads);
                    }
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
                && cases.iter().all(|c| !has_unlabeled_switch_break(c.body()))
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
            Stmt::Let(..) | Stmt::Lets(..) | Stmt::Const(..) | Stmt::FunctionDecl { .. }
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
        Expr::Num(_) | Expr::Bool(_) | Expr::Str(_) | Expr::Null | Expr::BigInt(_)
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
    if local_names.is_empty() {
        return HashSet::new();
    }
    struct ReadArrayArgCollector<'a> {
        local_names: &'a HashSet<String>,
        args: HashSet<String>,
    }
    impl Visit for ReadArrayArgCollector<'_> {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            if !matches!(stmt, Stmt::FunctionDecl { .. }) {
                jsast::walk_stmt(self, stmt);
            }
        }
        fn visit_expr(&mut self, expr: &Expr) {
            if matches!(expr, Expr::Arrow(..)) {
                return;
            }
            if let Expr::Call(callee, args) = expr {
                if rt_shim_member(callee) == Some(ShimHelper::ReadArray) {
                    if let [ArgOrElem::Value(Expr::Ident(id)), ArgOrElem::Value(_)] =
                        args.as_slice()
                    {
                        if self.local_names.contains(id) && !self.args.contains(id) {
                            self.args.insert(id.clone());
                        }
                    }
                }
            }
            jsast::walk_expr(self, expr);
        }
    }
    let mut arg_scan = ReadArrayArgCollector {
        local_names,
        args: HashSet::new(),
    };
    arg_scan.visit_stmts(body);
    if arg_scan.args.is_empty() {
        return HashSet::new();
    }
    let rw = scan_local_rw_usage(body, Some(&arg_scan.args));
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
fn strip_redundant_read_array_slices(
    body: &mut [Stmt],
    local_names: &HashSet<String>,
    check_window_locals: bool,
) -> bool {
    let window_locals = if check_window_locals {
        collect_window_slot_locals(body, local_names)
    } else {
        HashSet::new()
    };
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
    if local_names.is_empty() {
        return false;
    }
    struct SlicedLocalCollector<'a> {
        local_names: &'a HashSet<String>,
        sliced: HashSet<String>,
    }
    impl Visit for SlicedLocalCollector<'_> {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            if !matches!(stmt, Stmt::FunctionDecl { .. }) {
                jsast::walk_stmt(self, stmt);
            }
        }
        fn visit_expr(&mut self, expr: &Expr) {
            if matches!(expr, Expr::Arrow(..)) {
                return;
            }
            if let Expr::Call(callee, args) = expr {
                if args.is_empty() {
                    if let Expr::Member(obj, prop) = callee.as_ref() {
                        if prop == "slice" {
                            if let Expr::Ident(id) = obj.as_ref() {
                                if self.local_names.contains(id) && !self.sliced.contains(id) {
                                    self.sliced.insert(id.clone());
                                }
                            }
                        }
                    }
                }
            }
            jsast::walk_expr(self, expr);
        }
    }
    let mut slice_scan = SlicedLocalCollector {
        local_names,
        sliced: HashSet::new(),
    };
    slice_scan.visit_stmts(body);
    let sliced_locals = slice_scan.sliced;
    if sliced_locals.is_empty() {
        return false;
    }

    let rw = scan_local_rw_usage(body, Some(&sliced_locals));
    if rw.has_raw {
        return false;
    }

    let mut candidates: HashSet<String> = HashSet::new();
    let mut total_decls: HashMap<String, usize> = HashMap::new();
    visit_local_writes_stmts(body, |name, kind, ctx| {
        if !ctx.scope.is_direct() || !sliced_locals.contains(name) {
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

fn collect_unread_in_loop_pure_assigns(
    body: &[Stmt],
    local_names: &HashSet<String>,
) -> HashSet<String> {
    fn scan_loop_cands<'a>(
        stmts: &'a [Stmt],
        in_loop: bool,
        local_names: &HashSet<String>,
        cands: &mut HashSet<&'a str>,
    ) {
        if in_loop {
            for stmt in stmts {
                match stmt {
                    Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(name), rhs)) => {
                        if local_names.contains(name) && is_trivially_pure_rhs(rhs) {
                            cands.insert(name.as_str());
                        }
                    }
                    Stmt::ExprStmt(Expr::Seq(arms)) => {
                        for arm in arms {
                            if let Expr::Assign(AssignTarget::Ident(name), rhs) = arm {
                                if local_names.contains(name) && is_trivially_pure_rhs(rhs) {
                                    cands.insert(name.as_str());
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        for stmt in stmts {
            match stmt {
                Stmt::FunctionDecl { .. } => {}
                Stmt::While(_, b) | Stmt::LoopForever(b) => {
                    scan_loop_cands(b, true, local_names, cands);
                }
                Stmt::If(_, tb, eb) => {
                    scan_loop_cands(tb, in_loop, local_names, cands);
                    if let Some(e) = eb {
                        scan_loop_cands(e, in_loop, local_names, cands);
                    }
                }
                Stmt::Block(b) => scan_loop_cands(b, in_loop, local_names, cands),
                Stmt::Labeled(_, inner) => {
                    scan_loop_cands(std::slice::from_ref(inner), in_loop, local_names, cands);
                }
                Stmt::Switch(_, cases) => {
                    for c in cases {
                        scan_loop_cands(c.body(), in_loop, local_names, cands);
                    }
                }
                Stmt::TryCatch { body, handler, .. } => {
                    scan_loop_cands(body, in_loop, local_names, cands);
                    scan_loop_cands(handler, in_loop, local_names, cands);
                }
                _ => {}
            }
        }
    }

    let mut unread: HashSet<&str> = HashSet::new();
    scan_loop_cands(body, false, local_names, &mut unread);
    if unread.is_empty() {
        return HashSet::new();
    }

    struct ReadEliminator<'a, 'b> {
        unread: &'a mut HashSet<&'b str>,
    }
    impl Visit for ReadEliminator<'_, '_> {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            if !self.unread.is_empty() {
                jsast::walk_stmt(self, stmt);
            }
        }
        fn visit_expr(&mut self, expr: &Expr) {
            if self.unread.is_empty() {
                return;
            }
            match expr {
                Expr::Ident(id) => {
                    self.unread.remove(id.as_str());
                }
                Expr::Assign(lhs, rhs) => {
                    jsast::walk_assign_target(self, lhs);
                    self.visit_expr(rhs);
                }
                Expr::CompoundAssign(_, lhs, rhs) => {
                    if let AssignTarget::Ident(id) = lhs {
                        self.unread.remove(id.as_str());
                    } else {
                        jsast::walk_assign_target(self, lhs);
                    }
                    self.visit_expr(rhs);
                }
                _ => jsast::walk_expr(self, expr),
            }
        }
    }
    ReadEliminator {
        unread: &mut unread,
    }
    .visit_stmts(body);
    unread.into_iter().map(str::to_owned).collect()
}

/// Drops dead trivially-pure local assignments inside loops and propagates single-write
/// local-to-local copies (`dst = src;`) across trailing statements where `src` is not rewritten.
pub(super) fn cleanup_dead_local_assigns(body: &mut Vec<Stmt>, local_names: &HashSet<String>) {
    if !stmts_have_any_loop(body) {
        return;
    }
    // Round 1-2: drop unread pure local assignments inside loops (including inside `Expr::Seq`).
    for _ in 0..2 {
        let unread_locals = collect_unread_in_loop_pure_assigns(body, local_names);
        if unread_locals.is_empty() {
            break;
        }
        let mut removed_any = false;
        visit_in_loop_blocks_mut(body, false, &mut |stmts| {
            let mut i = 0usize;
            while i < stmts.len() {
                match &mut stmts[i] {
                    Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(name), rhs)) => {
                        if unread_locals.contains(name) && is_trivially_pure_rhs(rhs) {
                            stmts.remove(i);
                            removed_any = true;
                            continue;
                        }
                    }
                    Stmt::ExprStmt(Expr::Seq(arms)) => {
                        let before = arms.len();
                        arms.retain(|arm| {
                            if let Expr::Assign(AssignTarget::Ident(name), rhs) = arm {
                                if unread_locals.contains(name) && is_trivially_pure_rhs(rhs) {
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
    let mut copy_candidates: HashSet<String> = HashSet::new();
    visit_in_loop_blocks_mut(body, false, &mut |stmts| {
        for stmt in stmts.iter().take(stmts.len().saturating_sub(1)) {
            if let Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(dst), rhs)) = stmt {
                if let Expr::Ident(src) = rhs.as_ref() {
                    if dst != src
                        && local_names.contains(dst)
                        && local_names.contains(src)
                        && !copy_candidates.contains(dst)
                    {
                        copy_candidates.insert(dst.clone());
                    }
                }
            }
        }
    });
    if copy_candidates.is_empty() {
        return;
    }
    let rw = scan_local_rw_usage(body, Some(&copy_candidates));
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
            let mut window_reads = 0usize;
            for j in i + 1..stmts.len() {
                let r = count_ident_reads_stmts(&stmts[j..=j], &dst);
                if r > 0 {
                    last_read_excl = j + 1;
                    window_reads += r;
                }
            }
            let window = &stmts[i + 1..last_read_excl];
            if window_reads != total_reads || stmts_have_nested_closure(window) {
                i += 1;
                continue;
            }
            let mut src_written = false;
            visit_local_writes_stmts_with(window, WriteScanMode::ALL, |name, _kind, ctx| {
                if ctx.scope.targets_outer() && name == src {
                    src_written = true;
                }
            });
            if src_written {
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
    if !has_unwindow || any_local_expr_in_stmts(body, |e| matches!(e, Expr::Raw(_))) {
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

// =============================================================================================
// Straight-line duplicate `__rt.unwindow(ident[, const_width])` CSE
// =============================================================================================

type UnwindowKey = (String, Option<u32>);

fn match_unwindow_ident_key(expr: &Expr) -> Option<UnwindowKey> {
    let (ShimHelper::Unwindow, args) = rt_shim_call(expr)? else {
        return None;
    };
    match args {
        [ArgOrElem::Value(Expr::Ident(arg))] => Some((arg.clone(), None)),
        [ArgOrElem::Value(Expr::Ident(arg)), ArgOrElem::Value(w)] => {
            exact_u32(w).map(|width| (arg.clone(), Some(width)))
        }
        _ => None,
    }
}

fn invalidate_unwindow_ident(avail: &mut BTreeMap<UnwindowKey, String>, ident: &str) {
    avail.retain(|(arg, _), bound| arg != ident && bound != ident);
}

fn cse_unwindow_expr(expr: &mut Expr, avail: &mut BTreeMap<UnwindowKey, String>) -> bool {
    if let Some(key) = match_unwindow_ident_key(expr) {
        if let Some(bound) = avail.get(&key) {
            *expr = Expr::Ident(bound.clone());
            return true;
        }
    }
    match expr {
        Expr::Arrow(..)
        | Expr::Ident(_)
        | Expr::Num(_)
        | Expr::BigInt(_)
        | Expr::Str(_)
        | Expr::Bool(_)
        | Expr::Null
        | Expr::Undefined => false,
        Expr::Raw(_) => {
            avail.clear();
            false
        }
        Expr::Unary(_, inner) | Expr::Member(inner, _) => cse_unwindow_expr(inner, avail),
        Expr::Index(obj, key) => {
            let c1 = cse_unwindow_expr(obj, avail);
            let c2 = cse_unwindow_expr(key, avail);
            c1 || c2
        }
        Expr::Binary(BinOp::And | BinOp::Or, lhs, rhs) => {
            let c1 = cse_unwindow_expr(lhs, avail);
            let mut rhs_avail = avail.clone();
            let c2 = cse_unwindow_expr(rhs, &mut rhs_avail);
            avail.retain(|k, v| rhs_avail.get(k) == Some(v));
            c1 || c2
        }
        Expr::Binary(_, lhs, rhs) => {
            let c1 = cse_unwindow_expr(lhs, avail);
            let c2 = cse_unwindow_expr(rhs, avail);
            c1 || c2
        }
        Expr::Cond(cond, then_e, else_e) => {
            let c0 = cse_unwindow_expr(cond, avail);
            let mut at = avail.clone();
            let mut ae = avail.clone();
            let c1 = cse_unwindow_expr(then_e, &mut at);
            let c2 = cse_unwindow_expr(else_e, &mut ae);
            avail.retain(|k, v| at.get(k) == Some(v) && ae.get(k) == Some(v));
            c0 || c1 || c2
        }
        Expr::Object(entries) => {
            let mut changed = false;
            for (_, v) in entries {
                changed |= cse_unwindow_expr(v, avail);
            }
            changed
        }
        Expr::Array(items) => {
            let mut changed = false;
            for item in items {
                changed |= cse_unwindow_expr(item.expr_mut(), avail);
            }
            changed
        }
        Expr::Seq(items) => {
            let mut changed = false;
            for item in items {
                changed |= cse_unwindow_expr(item, avail);
            }
            changed
        }
        Expr::Assign(lhs, rhs) | Expr::CompoundAssign(_, lhs, rhs) => match lhs {
            AssignTarget::Ident(name) => {
                let changed = cse_unwindow_expr(rhs, avail);
                invalidate_unwindow_ident(avail, name);
                changed
            }
            AssignTarget::Member(obj, _) => {
                let c1 = cse_unwindow_expr(obj, avail);
                let c2 = cse_unwindow_expr(rhs, avail);
                // Property writes can mutate the container holding an array slot (`p.$b[p.$o]`).
                avail.clear();
                c1 || c2
            }
            AssignTarget::Index(obj, key) => {
                let c1 = cse_unwindow_expr(obj, avail);
                let c2 = cse_unwindow_expr(key, avail);
                let c3 = cse_unwindow_expr(rhs, avail);
                // Element writes can mutate boxed/slice-of-arrays backing slots.
                avail.clear();
                c1 || c2 || c3
            }
        },
        Expr::Call(callee, args) => {
            let mut changed = cse_unwindow_expr(callee, avail);
            for arg in args {
                changed |= cse_unwindow_expr(arg.expr_mut(), avail);
            }
            // Only pure math helpers and idempotent `__rt.unwindow` calls are guaranteed not to
            // mutate heap slots or pointer fields read by `unwindow`.
            let non_mutating =
                is_pure_math_callee(callee) || rt_shim_member(callee) == Some(ShimHelper::Unwindow);
            if !non_mutating {
                avail.clear();
            }
            changed
        }
        Expr::New(callee, args) => {
            let mut changed = cse_unwindow_expr(callee, avail);
            for arg in args {
                changed |= cse_unwindow_expr(arg.expr_mut(), avail);
            }
            avail.clear();
            changed
        }
    }
}

fn cse_unwindow_stmt_children(
    stmt: &mut Stmt,
    local_names: &HashSet<String>,
    dup_targets: &mut HashSet<String>,
) -> bool {
    match stmt {
        Stmt::FunctionDecl { .. } => false,
        Stmt::Block(b) | Stmt::While(_, b) | Stmt::LoopForever(b) => {
            cse_unwindow_block(b, local_names, dup_targets)
        }
        Stmt::If(_, tb, eb) => {
            let mut changed = cse_unwindow_block(tb, local_names, dup_targets);
            if let Some(e) = eb {
                changed |= cse_unwindow_block(e, local_names, dup_targets);
            }
            changed
        }
        Stmt::Labeled(_, inner) => cse_unwindow_stmt_children(inner, local_names, dup_targets),
        Stmt::Switch(_, cases) => {
            let mut changed = false;
            for c in cases {
                changed |= cse_unwindow_block(c.body_mut(), local_names, dup_targets);
            }
            changed
        }
        Stmt::TryCatch { body, handler, .. } => {
            let mut changed = cse_unwindow_block(body, local_names, dup_targets);
            changed |= cse_unwindow_block(handler, local_names, dup_targets);
            changed
        }
        _ => false,
    }
}

fn cse_unwindow_block(
    stmts: &mut Vec<Stmt>,
    local_names: &HashSet<String>,
    dup_targets: &mut HashSet<String>,
) -> bool {
    let mut avail: BTreeMap<UnwindowKey, String> = BTreeMap::new();
    let mut changed = false;
    let mut i = 0usize;
    while i < stmts.len() {
        let mut drop_stmt = false;
        match &mut stmts[i] {
            Stmt::Const(dst, rhs) | Stmt::Let(dst, Some(rhs)) => {
                if let Some(key) = match_unwindow_ident_key(rhs) {
                    if let Some(bound) = avail.get(&key) {
                        *rhs = Expr::Ident(bound.clone());
                        dup_targets.insert(dst.clone());
                        changed = true;
                        invalidate_unwindow_ident(&mut avail, dst);
                    } else {
                        invalidate_unwindow_ident(&mut avail, dst);
                        if dst != &key.0 {
                            avail.insert(key, dst.clone());
                        }
                    }
                } else {
                    changed |= cse_unwindow_expr(rhs, &mut avail);
                    invalidate_unwindow_ident(&mut avail, dst);
                }
            }
            Stmt::Let(dst, None) => {
                invalidate_unwindow_ident(&mut avail, dst);
            }
            Stmt::Lets(decls) => {
                for (dst, init) in decls {
                    if let Some(rhs) = init {
                        if let Some(key) = match_unwindow_ident_key(rhs) {
                            if let Some(bound) = avail.get(&key) {
                                *rhs = Expr::Ident(bound.clone());
                                dup_targets.insert(dst.clone());
                                changed = true;
                                invalidate_unwindow_ident(&mut avail, dst);
                            } else {
                                invalidate_unwindow_ident(&mut avail, dst);
                                if dst != &key.0 {
                                    avail.insert(key, dst.clone());
                                }
                            }
                        } else {
                            changed |= cse_unwindow_expr(rhs, &mut avail);
                            invalidate_unwindow_ident(&mut avail, dst);
                        }
                    } else {
                        invalidate_unwindow_ident(&mut avail, dst);
                    }
                }
            }
            Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(dst), rhs)) => {
                if let Some(key) = match_unwindow_ident_key(rhs) {
                    if let Some(bound) = avail.get(&key).cloned() {
                        if *dst == bound {
                            drop_stmt = true;
                            changed = true;
                        } else {
                            **rhs = Expr::Ident(bound);
                            if local_names.contains(dst) {
                                dup_targets.insert(dst.clone());
                            }
                            changed = true;
                            invalidate_unwindow_ident(&mut avail, dst);
                        }
                    } else {
                        invalidate_unwindow_ident(&mut avail, dst);
                        if dst != &key.0 && local_names.contains(dst) {
                            avail.insert(key, dst.clone());
                        }
                    }
                } else {
                    changed |= cse_unwindow_expr(rhs, &mut avail);
                    invalidate_unwindow_ident(&mut avail, dst);
                }
            }
            Stmt::ExprStmt(expr) => {
                changed |= cse_unwindow_expr(expr, &mut avail);
            }
            Stmt::Return(opt) => {
                if let Some(expr) = opt {
                    changed |= cse_unwindow_expr(expr, &mut avail);
                }
                avail.clear();
            }
            Stmt::Throw(expr) => {
                changed |= cse_unwindow_expr(expr, &mut avail);
                avail.clear();
            }
            Stmt::If(cond, tb, eb) => {
                changed |= cse_unwindow_expr(cond, &mut avail);
                avail.clear();
                changed |= cse_unwindow_block(tb, local_names, dup_targets);
                if let Some(e) = eb {
                    changed |= cse_unwindow_block(e, local_names, dup_targets);
                }
            }
            Stmt::Switch(disc, cases) => {
                changed |= cse_unwindow_expr(disc, &mut avail);
                avail.clear();
                for c in cases {
                    changed |= cse_unwindow_block(c.body_mut(), local_names, dup_targets);
                }
            }
            Stmt::While(_, b) | Stmt::LoopForever(b) | Stmt::Block(b) => {
                avail.clear();
                changed |= cse_unwindow_block(b, local_names, dup_targets);
            }
            Stmt::Labeled(_, inner) => {
                avail.clear();
                changed |= cse_unwindow_stmt_children(inner, local_names, dup_targets);
            }
            Stmt::TryCatch { body, handler, .. } => {
                avail.clear();
                changed |= cse_unwindow_block(body, local_names, dup_targets);
                changed |= cse_unwindow_block(handler, local_names, dup_targets);
            }
            Stmt::Comment(_) | Stmt::Loc(_) => {}
            Stmt::FunctionDecl { .. }
            | Stmt::Import { .. }
            | Stmt::Break(_)
            | Stmt::Continue(_) => {
                avail.clear();
            }
        }
        if drop_stmt {
            stmts.remove(i);
        } else {
            i += 1;
        }
    }
    changed
}

fn drop_dead_unwindow_dup_copies(
    stmts: &mut Vec<Stmt>,
    dead_assigns: &HashSet<String>,
    dead_decls: &HashSet<String>,
) -> bool {
    let mut changed = false;
    visit_local_blocks_mut(stmts, false, |block| {
        let mut i = 0usize;
        while i < block.len() {
            let remove = match &block[i] {
                Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(dst), rhs)) => {
                    dead_assigns.contains(dst) && matches!(rhs.as_ref(), Expr::Ident(_))
                }
                Stmt::Const(dst, Expr::Ident(_)) | Stmt::Let(dst, Some(Expr::Ident(_))) => {
                    dead_decls.contains(dst)
                }
                _ => false,
            };
            if remove {
                block.remove(i);
                changed = true;
                continue;
            }
            i += 1;
        }
    });
    changed
}

/// Straight-line CSE for duplicate `__rt.unwindow(ident[, const_width])` calls dominated by an
/// earlier standalone binding in the same basic block with no intervening writes to the argument,
/// heap/property mutations, or potentially mutating calls.
///
/// First calls are NEVER eliminated (even if unused) because `__rt.unwindow` aborts on null or
/// non-object pointers; duplicate calls after an already-succeeded call cannot throw and yield an
/// equivalent `{ $b, $o }` projection.
fn cse_straight_line_unwindow(body: &mut Vec<Stmt>, local_names: &HashSet<String>) -> bool {
    if any_local_expr_in_stmts(body, |e| matches!(e, Expr::Raw(_))) {
        return false;
    }
    let mut dup_targets: HashSet<String> = HashSet::new();
    let mut changed = cse_unwindow_block(body, local_names, &mut dup_targets);
    if !dup_targets.is_empty() {
        let rw = scan_local_rw_usage(body, Some(&dup_targets));
        if !rw.has_raw {
            let dead_assigns: HashSet<String> = dup_targets
                .iter()
                .filter(|name| {
                    local_names.contains(*name)
                        && rw
                            .usage
                            .get(*name)
                            .is_some_and(|u| u.reads == 0 && !u.in_closure && !u.shadowed)
                })
                .cloned()
                .collect();
            let dead_decls: HashSet<String> = dup_targets
                .iter()
                .filter(|name| {
                    rw.usage.get(*name).is_some_and(|u| {
                        u.reads == 0 && u.writes == 1 && !u.in_closure && !u.shadowed
                    })
                })
                .cloned()
                .collect();
            if !dead_assigns.is_empty() || !dead_decls.is_empty() {
                changed |= drop_dead_unwindow_dup_copies(body, &dead_assigns, &dead_decls);
            }
        }
    }
    changed
}

#[cfg(test)]
mod tests {
    use super::*;
    use mires_jsast::ptr;

    #[test]
    fn fold_const_preserves_transitive_literal_chains_and_skips_multi_write_locals() {
        let mut body = vec![
            jsast::lets(vec![
                ("a".into(), None),
                ("b".into(), None),
                ("c".into(), None),
                ("d".into(), None),
                ("s".into(), None),
            ]),
            jsast::assign_stmt(AssignTarget::ident("a"), Expr::Num(7.0)),
            jsast::assign_stmt(AssignTarget::ident("b"), jsast::id("a")),
            jsast::assign_stmt(AssignTarget::ident("c"), jsast::id("b")),
            jsast::assign_stmt(AssignTarget::ident("d"), jsast::id("c")),
            jsast::assign_stmt(AssignTarget::ident("s"), Expr::Num(1.0)),
            jsast::assign_stmt(AssignTarget::ident("s"), Expr::Num(2.0)),
            Stmt::Return(Some(jsast::binary(
                BinOp::Add,
                jsast::id("d"),
                jsast::id("s"),
            ))),
        ];
        let locals: HashSet<String> = ["a", "b", "c", "d", "s"]
            .into_iter()
            .map(str::to_owned)
            .collect();
        fold_constants_and_switches(&mut body, &locals, &locals);
        let js = jsast::stmt_to_string(&jsast::function("f", vec![], body));
        assert!(
            js.contains("return 7 + s;") && !js.contains("a = 7") && !js.contains("d = "),
            "4-step copy-of-literal chain must propagate completely while multi-write `s` stays:\n{js}"
        );
    }

    #[test]
    fn fold_const_gated_slice_stripping_and_dead_source_slice_elision() {
        let mut body = vec![
            jsast::lets(vec![("w".into(), None), ("arr".into(), None)]),
            jsast::assign_stmt(
                AssignTarget::ident("w"),
                jsast::object_of(vec![
                    (ptr::BUF, jsast::id("buf")),
                    (ptr::OFF, Expr::Num(0.0)),
                    (ptr::WINDOW, Expr::Num(4.0)),
                ]),
            ),
            jsast::assign_stmt(
                AssignTarget::ident("arr"),
                jsast::new(jsast::id("Uint32Array"), vec![Expr::Num(4.0)]),
            ),
            jsast::assign_stmt(
                AssignTarget::index(jsast::id("arr"), Expr::Num(0.0)),
                Expr::Num(42.0),
            ),
            Stmt::If(
                jsast::id("cond"),
                vec![Stmt::Return(Some(jsast::method_call(
                    jsast::call(
                        jsast::member(jsast::id("__rt"), ShimHelper::ReadArray.name()),
                        vec![jsast::id("w"), Expr::Num(4.0)],
                    ),
                    "slice",
                    vec![],
                )))],
                Some(vec![Stmt::Return(Some(jsast::method_call(
                    jsast::id("arr"),
                    "slice",
                    vec![],
                )))]),
            ),
        ];
        let uninit: HashSet<String> = ["w", "arr"].into_iter().map(str::to_owned).collect();
        let mut locals = uninit.clone();
        locals.insert("buf".into());
        locals.insert("cond".into());
        fold_constants_and_switches(&mut body, &uninit, &locals);
        let js = jsast::stmt_to_string(&jsast::function(
            "f",
            vec!["buf".into(), "cond".into()],
            body,
        ));
        assert!(
            !js.contains(".slice()") && !js.contains("else"),
            "window read_array `.slice()`, dead fresh TypedArray `.slice()`, and dead `else` must all fold:\n{js}"
        );
    }

    #[test]
    fn straight_line_unwindow_cse_dedups_and_fails_closed_on_mutations_and_first_dead_call() {
        let call_uw = |arg: &str, width: Option<f64>| {
            let mut args = vec![jsast::id(arg)];
            if let Some(w) = width {
                args.push(Expr::Num(w));
            }
            jsast::call(
                jsast::member(jsast::id("__rt"), ShimHelper::Unwindow.name()),
                args,
            )
        };

        // 1. Duplicate straight-line unwindow (used + dead duplicate + nested + width mismatch).
        let mut body1 = vec![
            jsast::const_("x", call_uw("c", None)),
            jsast::const_("y", call_uw("c", None)),
            jsast::const_("dead_dup", call_uw("c", None)),
            jsast::const_("w4", call_uw("c", Some(4.0))),
            jsast::const_("w4_dup", call_uw("c", Some(4.0))),
            Stmt::Return(Some(jsast::array(vec![
                jsast::member(jsast::id("x"), ptr::BUF),
                jsast::member(jsast::id("y"), ptr::OFF),
                jsast::member(call_uw("c", None), ptr::BUF),
                jsast::member(jsast::id("w4"), ptr::BUF),
                jsast::member(jsast::id("w4_dup"), ptr::OFF),
            ]))),
        ];
        let locals1: HashSet<String> = ["c"].into_iter().map(str::to_owned).collect();
        fold_constants_and_switches(&mut body1, &HashSet::new(), &locals1);
        let js1 = jsast::stmt_to_string(&jsast::function("f1", vec!["c".into()], body1));
        assert_eq!(
            js1.matches("__rt.unwindow(").count(),
            2,
            "expected only 1-arg and 2-arg(4) first calls to remain:\n{js1}"
        );
        assert!(
            js1.contains("const y = x;")
                && js1.contains("const w4_dup = w4;")
                && !js1.contains("dead_dup"),
            "duplicate unwindow should CSE to `x`/`w4` and drop unread duplicate `dead_dup`:\n{js1}"
        );

        // 2. Dead FIRST unwindow call must NOT be DCE'd because `__rt.unwindow` throws on null.
        let mut body2 = vec![
            jsast::const_("dead_first", call_uw("c", None)),
            Stmt::Return(Some(Expr::Num(1.0))),
        ];
        let locals2: HashSet<String> = ["c"].into_iter().map(str::to_owned).collect();
        fold_constants_and_switches(&mut body2, &HashSet::new(), &locals2);
        let js2 = jsast::stmt_to_string(&jsast::function("f2", vec!["c".into()], body2));
        assert_eq!(
            js2.matches("__rt.unwindow(").count(),
            1,
            "dead first `__rt.unwindow(c)` must be preserved because it may throw:\n{js2}"
        );

        // 3. Intervening arg reassignment, property write, and unknown call must all invalidate CSE.
        let mut body3 = vec![
            jsast::lets(vec![
                ("a".into(), None),
                ("b".into(), None),
                ("d".into(), None),
                ("e".into(), None),
            ]),
            jsast::assign_stmt(AssignTarget::ident("a"), call_uw("c", None)),
            jsast::assign_stmt(
                AssignTarget::member(jsast::id("obj"), "arr"),
                jsast::array(vec![]),
            ),
            jsast::assign_stmt(AssignTarget::ident("b"), call_uw("c", None)),
            jsast::expr_stmt(jsast::call(jsast::id("mutate"), vec![])),
            jsast::assign_stmt(AssignTarget::ident("d"), call_uw("c", None)),
            jsast::assign_stmt(AssignTarget::ident("c"), jsast::id("other")),
            jsast::assign_stmt(AssignTarget::ident("e"), call_uw("c", None)),
            Stmt::Return(Some(jsast::array(vec![
                jsast::id("a"),
                jsast::id("b"),
                jsast::id("d"),
                jsast::id("e"),
            ]))),
        ];
        let locals3: HashSet<String> = ["c", "obj", "other", "a", "b", "d", "e"]
            .into_iter()
            .map(str::to_owned)
            .collect();
        fold_constants_and_switches(&mut body3, &HashSet::new(), &locals3);
        let js3 = jsast::stmt_to_string(&jsast::function(
            "f3",
            vec!["c".into(), "obj".into(), "other".into()],
            body3,
        ));
        assert_eq!(
            js3.matches("__rt.unwindow(").count(),
            4,
            "property write, unknown call, and arg overwrite must each invalidate unwindow CSE:\n{js3}"
        );
    }
}
