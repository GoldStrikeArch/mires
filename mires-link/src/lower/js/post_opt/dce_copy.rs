//! Post-SROA constant/switch folding, single-assign literal propagation, redundant fresh-array
//! `.slice()` / IIFE cleanup, and dead local assignment cleanup.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use mires_jsast::jsast::{
    self, ArgOrElem, ArrowBody, AssignTarget, BinOp, CompoundOp, Expr, Stmt, UnOp, Visit, VisitMut,
};
use mires_runtime::rt_helper::ShimHelper;

use super::super::ast_util::{
    any_local_expr_in_stmts, any_local_stmt, exact_f64_lit, exact_int_lit, exact_u32,
    expr_has_call, expr_has_side_effect, expr_mentions_ident, expr_reads_ident,
    has_unlabeled_switch_break, is_pure_math_callee, negate_bool_expr, rt_shim_call,
    rt_shim_member, scan_local_rw_usage, subst_ident_stmts, visit_local_blocks_mut,
    visit_local_writes_expr_with, visit_local_writes_stmts, LocalRwSummary, LocalRwUsage,
    LocalWrite, TypedArrayKind, WriteScanMode,
};
use super::fold::{
    fold_stmt_list_with_hint, is_already_i32_expr, is_guaranteed_int_expr,
    is_modular_int_typed_array_ctor, is_pure_repeatable_eq_expr, SimpleLit,
};

// =============================================================================================
// Single-assign literal propagation & constant / switch folding
// =============================================================================================

fn is_lit_worth_inlining(lit: &SimpleLit, total_reads: usize) -> bool {
    match lit {
        // Non-negative single-digit integers `0..=9` are 1 byte (never larger than a minified
        // identifier), exclude `-0.0`, and unlock algebraic/offset folding.
        SimpleLit::Num(n)
            if *n >= 0.0 && *n <= 9.0 && n.fract() == 0.0 && !n.is_sign_negative() =>
        {
            true
        }
        // Two-digit non-negative integers `10..=99` avoid spilling hot constants while keeping
        // bundle size bounded when heavily repeated.
        SimpleLit::Num(n) if *n >= 10.0 && *n <= 99.0 && n.fract() == 0.0 => total_reads <= 10,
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

fn apply_active_subst_stmt(stmt: &mut Stmt, repls: &HashMap<String, Expr>) {
    match repls.len() {
        0 => {}
        1 => {
            let (k, v) = repls.iter().next().expect("single entry");
            subst_ident_stmts(std::slice::from_mut(stmt), k, v);
        }
        _ => MultiIdentSubst { repls }.visit_stmt_mut(stmt),
    }
}

/// Replaces read occurrences of any identifier in `repls` with its mapped `Expr`,
/// matching `ast_util::subst_ident_stmts` (skipping plain assignment LHS and nested
/// functions/arrows).
struct MultiIdentSubst<'a> {
    repls: &'a HashMap<String, Expr>,
}

impl VisitMut for MultiIdentSubst<'_> {
    fn visit_stmt_mut(&mut self, stmt: &mut Stmt) {
        if matches!(stmt, Stmt::FunctionDecl { .. }) {
            return;
        }
        jsast::walk_stmt_mut(self, stmt);
    }

    fn visit_expr_mut(&mut self, expr: &mut Expr) {
        if let Expr::Ident(n) = expr {
            if let Some(repl) = self.repls.get(n) {
                *expr = repl.clone();
            }
            return;
        }
        if !matches!(expr, Expr::Arrow(..)) {
            jsast::walk_expr_mut(self, expr);
        }
    }
}

/// Visits every read occurrence of an identifier in `stmt` (excluding plain assignment LHS),
/// matching `ast_util::count_ident_reads_stmts`.
fn visit_ident_reads_stmt(stmt: &Stmt, mut f: impl FnMut(&str)) {
    struct ReadVisit<F>(F);
    impl<F: FnMut(&str)> Visit for ReadVisit<F> {
        fn visit_expr(&mut self, expr: &Expr) {
            match expr {
                Expr::Ident(id) => (self.0)(id),
                Expr::Assign(lhs, rhs) => {
                    jsast::walk_assign_target(self, lhs);
                    self.visit_expr(rhs);
                }
                Expr::CompoundAssign(_, lhs, rhs) => {
                    if let AssignTarget::Ident(id) = lhs {
                        (self.0)(id);
                    } else {
                        jsast::walk_assign_target(self, lhs);
                    }
                    self.visit_expr(rhs);
                }
                _ => jsast::walk_expr(self, expr),
            }
        }
    }
    ReadVisit(&mut f).visit_stmt(stmt);
}

fn prop_local_lits_in_single_block(
    stmts: &mut Vec<Stmt>,
    single_write_reads: &HashMap<String, usize>,
) -> bool {
    let n = stmts.len();
    if n < 2 || single_write_reads.is_empty() {
        return false;
    }

    // Pre-scan top-level assignments in `stmts[..n - 1]` to index candidate locals in this block.
    // Every key in `single_write_reads` has `writes == 1` globally, so each appears at most once;
    // guard duplicates defensively in case a caller passes synthetic counts.
    let mut cand_id: HashMap<String, usize> = HashMap::new();
    let mut cand_totals: Vec<usize> = Vec::new();
    let mut def_stmts: Vec<(usize, Vec<usize>)> = Vec::new();
    for (i, stmt) in stmts[..n - 1].iter().enumerate() {
        let mut ids_here: Vec<usize> = Vec::new();
        let mut register = |name: &str| {
            if let Some(&total) = single_write_reads.get(name) {
                if !cand_id.contains_key(name) {
                    let id = cand_totals.len();
                    cand_id.insert(name.to_owned(), id);
                    cand_totals.push(total);
                    ids_here.push(id);
                }
            }
        };
        match stmt {
            Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(name), _)) => register(name),
            Stmt::ExprStmt(Expr::Seq(items)) => {
                for item in items {
                    if let Expr::Assign(AssignTarget::Ident(name), _) = item {
                        register(name);
                    }
                }
            }
            _ => {}
        }
        if !ids_here.is_empty() {
            def_stmts.push((i, ids_here));
        }
    }
    if cand_id.is_empty() {
        return false;
    }

    // Pass 1 (linear backward scan): determine for every candidate def whether 100% of its reads
    // occur strictly in `stmts[i + 1..]` and 0 occur within `stmts[i]` itself. Since propagating
    // a `SimpleLit` replaces an ident with a literal (0 ident reads), this set is invariant across
    // all substitutions in Pass 2.
    let mut suffix_reads = vec![0usize; cand_totals.len()];
    let mut all_reads_strictly_after = vec![false; cand_totals.len()];
    let mut def_cursor = def_stmts.len();
    let mut any_eligible = false;
    for j in (0..n).rev() {
        let defs_here = if def_cursor > 0 && def_stmts[def_cursor - 1].0 == j {
            def_cursor -= 1;
            Some(&def_stmts[def_cursor].1)
        } else {
            None
        };
        let snapshots: Vec<(usize, usize)> = defs_here
            .map(|ids| ids.iter().map(|&id| (id, suffix_reads[id])).collect())
            .unwrap_or_default();
        visit_ident_reads_stmt(&stmts[j], |name| {
            if let Some(&id) = cand_id.get(name) {
                suffix_reads[id] += 1;
            }
        });
        for (id, after) in snapshots {
            if after == cand_totals[id] && suffix_reads[id] == after {
                all_reads_strictly_after[id] = true;
                any_eligible = true;
            }
        }
    }
    if !any_eligible {
        return false;
    }

    // Pass 2 (linear forward scan + in-place compaction): apply accumulated literal substitutions
    // to each statement (enabling transitive `a = 7; b = a; c = -b;` chains in one pass), then
    // extract newly-qualifying literal assignments.
    let mut active_subst: HashMap<String, Expr> = HashMap::new();
    let mut changed = false;
    let mut write_idx = 0usize;
    for read_idx in 0..n {
        apply_active_subst_stmt(&mut stmts[read_idx], &active_subst);
        let mut drop_stmt = false;
        if read_idx + 1 < n {
            match &mut stmts[read_idx] {
                Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(name), rhs)) => {
                    if let Some(&id) = cand_id.get(name.as_str()) {
                        if all_reads_strictly_after[id] {
                            if let Some(lit) = SimpleLit::from_expr(rhs) {
                                if is_lit_worth_inlining(&lit, cand_totals[id]) {
                                    active_subst.insert(name.clone(), lit.to_expr());
                                    drop_stmt = true;
                                    changed = true;
                                }
                            }
                        }
                    }
                }
                Stmt::ExprStmt(Expr::Seq(items)) => {
                    let mut remove_mask: Vec<bool> = Vec::new();
                    let mut any_extracted = false;
                    for item in items.iter() {
                        let mut extracted = false;
                        if let Expr::Assign(AssignTarget::Ident(name), rhs) = item {
                            if let Some(&id) = cand_id.get(name.as_str()) {
                                if all_reads_strictly_after[id] {
                                    if let Some(lit) = SimpleLit::from_expr(rhs) {
                                        if is_lit_worth_inlining(&lit, cand_totals[id]) {
                                            active_subst.insert(name.clone(), lit.to_expr());
                                            extracted = true;
                                            any_extracted = true;
                                        }
                                    }
                                }
                            }
                        }
                        remove_mask.push(extracted);
                    }
                    if any_extracted {
                        let mut idx = 0usize;
                        items.retain(|_| {
                            let keep = !remove_mask[idx];
                            idx += 1;
                            keep
                        });
                        changed = true;
                        if items.is_empty() {
                            drop_stmt = true;
                        } else if items.len() == 1 {
                            let sole = items.pop().expect("single item");
                            stmts[read_idx] = Stmt::ExprStmt(sole);
                        }
                    }
                }
                _ => {}
            }
        }
        if !drop_stmt {
            if write_idx != read_idx {
                stmts.swap(write_idx, read_idx);
            }
            write_idx += 1;
        }
    }
    stmts.truncate(write_idx);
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
    has_local_obj_lit: bool,
    has_local_array_lit: bool,
    has_loop: bool,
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
            if !self.in_arrow {
                match stmt {
                    Stmt::If(_, _, Some(_)) => self.out.has_if_else = true,
                    Stmt::While(..) | Stmt::LoopForever(..) => self.out.has_loop = true,
                    Stmt::Let(name, Some(rhs)) | Stmt::Const(name, rhs)
                        if self.local_names.contains(name) =>
                    {
                        match rhs {
                            Expr::Object(_) => self.out.has_local_obj_lit = true,
                            Expr::Array(_) => self.out.has_local_array_lit = true,
                            _ => {}
                        }
                    }
                    Stmt::Lets(decls)
                        if !self.out.has_local_obj_lit || !self.out.has_local_array_lit =>
                    {
                        for (name, init) in decls {
                            if self.local_names.contains(name) {
                                match init {
                                    Some(Expr::Object(_)) => self.out.has_local_obj_lit = true,
                                    Some(Expr::Array(_)) => self.out.has_local_array_lit = true,
                                    _ => {}
                                }
                            }
                        }
                    }
                    Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(name), rhs))
                        if self.local_names.contains(name) =>
                    {
                        match rhs.as_ref() {
                            Expr::Object(_) => self.out.has_local_obj_lit = true,
                            Expr::Array(_) => self.out.has_local_array_lit = true,
                            _ => {}
                        }
                    }
                    Stmt::ExprStmt(Expr::Seq(items))
                        if !self.out.has_local_obj_lit || !self.out.has_local_array_lit =>
                    {
                        for item in items {
                            if let Expr::Assign(AssignTarget::Ident(name), rhs) = item {
                                if self.local_names.contains(name) {
                                    match rhs.as_ref() {
                                        Expr::Object(_) => self.out.has_local_obj_lit = true,
                                        Expr::Array(_) => self.out.has_local_array_lit = true,
                                        _ => {}
                                    }
                                }
                            }
                        }
                    }
                    _ => {}
                }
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
) -> bool {
    let mut any_changed = false;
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
        if !local_names.is_empty() && pre.has_local_obj_lit {
            changed |= remove_dead_write_only_obj_fields(body, local_names);
        }
        if !local_names.is_empty() && pre.has_local_array_lit {
            changed |= remove_dead_write_only_cell_arrays(body, local_names);
        }
        if !local_names.is_empty() && pre.has_loop && pre.has_int_typed_array_new {
            changed |= elide_fresh_typed_array_zero_fill_loops(body, local_names);
        }
        if !local_names.is_empty() && (pre.has_local_ident_slice || strip_changed) {
            changed |= elide_dead_source_slices(body, local_names);
        }
        if !local_names.is_empty() && pre.has_local_obj_lit {
            changed |= unwrap_single_field_read_obj_lits(body, local_names);
            changed |= elide_redundant_native_vec_rewraps(body, local_names);
        }
        if !local_names.is_empty() && pre.has_if_else {
            changed |= fold_duplicate_strict_eq_with_temp(body, local_names);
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
        any_changed = true;
    }
    any_changed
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
        let unwrap_kind = match &stmts[i] {
            Stmt::If(_, then_b, Some(else_b))
                if stmts_unconditionally_terminate(then_b)
                    && !stmts_have_top_level_decl_or_raw(else_b) =>
            {
                1u8
            }
            Stmt::If(_, then_b, Some(else_b))
                if matches!(else_b.as_slice(), [Stmt::Throw(_)])
                    && !stmts_have_top_level_decl_or_raw(then_b) =>
            {
                2u8
            }
            _ => 0u8,
        };
        if unwrap_kind == 1 {
            let Stmt::If(_, _, else_opt) = &mut stmts[i] else {
                unreachable!()
            };
            let else_stmts = else_opt.take().expect("checked Some");
            if !else_stmts.is_empty() {
                stmts.splice(i + 1..i + 1, else_stmts);
            }
            changed = true;
        } else if unwrap_kind == 2 {
            let Stmt::If(cond, then_b, else_opt) = &mut stmts[i] else {
                unreachable!()
            };
            let else_stmts = else_opt.take().expect("checked Some");
            let orig_then = std::mem::replace(then_b, else_stmts);
            *cond = negate_bool_expr(cond);
            if !orig_then.is_empty() {
                stmts.splice(i + 1..i + 1, orig_then);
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

// =============================================================================================
// Dead write-only object literal fields & fresh zero-initialized TypedArray fill loop elision
// =============================================================================================

fn static_ident_prop_expr(expr: &Expr) -> Option<(&str, &str)> {
    match expr {
        Expr::Member(obj, prop) if prop != "__proto__" => match obj.as_ref() {
            Expr::Ident(id) => Some((id.as_str(), prop.as_str())),
            _ => None,
        },
        Expr::Index(obj, key) => match (obj.as_ref(), key.as_ref()) {
            (Expr::Ident(id), Expr::Str(prop)) if prop != "__proto__" => {
                Some((id.as_str(), prop.as_str()))
            }
            _ => None,
        },
        _ => None,
    }
}

fn static_ident_prop_target(target: &AssignTarget) -> Option<(&str, &str)> {
    match target {
        AssignTarget::Member(obj, prop) if prop != "__proto__" => match obj.as_ref() {
            Expr::Ident(id) => Some((id.as_str(), prop.as_str())),
            _ => None,
        },
        AssignTarget::Index(obj, key) => match (obj.as_ref(), key.as_ref()) {
            (Expr::Ident(id), Expr::Str(prop)) if prop != "__proto__" => {
                Some((id.as_str(), prop.as_str()))
            }
            _ => None,
        },
        _ => None,
    }
}

fn is_valid_plain_obj_lit(entries: &[(String, Expr)]) -> bool {
    let mut seen: BTreeSet<&str> = BTreeSet::new();
    for (k, _) in entries {
        if k == "__proto__" || !seen.insert(k.as_str()) {
            return false;
        }
    }
    true
}

fn extract_obj_lit_defs(
    stmt: &Stmt,
    allowed: impl Fn(&str) -> bool,
) -> Vec<(&str, &[(String, Expr)])> {
    let mut out = Vec::new();
    match stmt {
        Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(name), rhs)) => {
            if allowed(name) {
                if let Expr::Object(entries) = rhs.as_ref() {
                    if is_valid_plain_obj_lit(entries) {
                        out.push((name.as_str(), entries.as_slice()));
                    }
                }
            }
        }
        Stmt::ExprStmt(Expr::Seq(arms)) => {
            for arm in arms {
                if let Expr::Assign(AssignTarget::Ident(name), rhs) = arm {
                    if allowed(name) {
                        if let Expr::Object(entries) = rhs.as_ref() {
                            if is_valid_plain_obj_lit(entries) {
                                out.push((name.as_str(), entries.as_slice()));
                            }
                        }
                    }
                }
            }
        }
        Stmt::Let(name, Some(Expr::Object(entries))) | Stmt::Const(name, Expr::Object(entries)) => {
            if allowed(name) && is_valid_plain_obj_lit(entries) {
                out.push((name.as_str(), entries.as_slice()));
            }
        }
        Stmt::Lets(decls) => {
            for (name, init) in decls {
                if allowed(name) {
                    if let Some(Expr::Object(entries)) = init {
                        if is_valid_plain_obj_lit(entries) {
                            out.push((name.as_str(), entries.as_slice()));
                        }
                    }
                }
            }
        }
        _ => {}
    }
    out
}

fn is_finite_num_lit(expr: &Expr) -> bool {
    exact_f64_lit(expr).is_some_and(f64::is_finite)
}

fn is_numeric_compound_op(op: CompoundOp) -> bool {
    matches!(
        op,
        CompoundOp::Add
            | CompoundOp::Sub
            | CompoundOp::Mul
            | CompoundOp::Div
            | CompoundOp::Rem
            | CompoundOp::BitAnd
            | CompoundOp::BitOr
            | CompoundOp::BitXor
            | CompoundOp::Shl
            | CompoundOp::Shr
            | CompoundOp::UShr
    )
}

/// Returns `true` iff `expr` consists solely of finite numeric literals, pure numeric/bitwise
/// unary and binary operators, and optional reads of `self_read` (either a local `Ident` or a
/// static property `obj.prop`). When `self_read` holds a JS `Number`, evaluating `expr` is pure
/// and cannot throw.
fn is_pure_numeric_expr(expr: &Expr, self_read: Option<(&str, Option<&str>)>) -> bool {
    let mut stack = vec![expr];
    while let Some(cur) = stack.pop() {
        if is_finite_num_lit(cur) {
            continue;
        }
        match (self_read, cur) {
            (Some((var, None)), Expr::Ident(id)) if id == var => continue,
            (Some((obj, Some(prop))), _) if static_ident_prop_expr(cur) == Some((obj, prop)) => {
                continue;
            }
            _ => {}
        }
        match cur {
            Expr::Unary(UnOp::Neg | UnOp::Pos | UnOp::BitNot, inner) => stack.push(inner),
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
                lhs,
                rhs,
            ) => {
                stack.push(lhs);
                stack.push(rhs);
            }
            _ => return false,
        }
    }
    true
}

fn expr_reads_static_prop_in_num_tree(expr: &Expr, obj: &str, prop: &str) -> bool {
    let mut stack = vec![expr];
    while let Some(cur) = stack.pop() {
        if static_ident_prop_expr(cur) == Some((obj, prop)) {
            return true;
        }
        match cur {
            Expr::Unary(_, inner) => stack.push(inner),
            Expr::Binary(_, lhs, rhs) => {
                stack.push(lhs);
                stack.push(rhs);
            }
            _ => {}
        }
    }
    false
}

/// Matches `new <IntTypedArray>(N)` for spec-guaranteed zero-initialized integer TypedArrays
/// (`Uint8Array`..`Int32Array`, excluding float TypedArrays for `-0.0` exactness) with exact
/// `0 <= N <= i32::MAX`.
fn fresh_zero_int_typed_array_len(expr: &Expr, local_names: &HashSet<String>) -> Option<u32> {
    let Expr::New(callee, args) = expr else {
        return None;
    };
    let Expr::Ident(ctor) = callee.as_ref() else {
        return None;
    };
    if local_names.contains(ctor) {
        return None;
    }
    let kind = TypedArrayKind::from_ctor_name(ctor)?;
    if !matches!(
        kind,
        TypedArrayKind::U8
            | TypedArrayKind::I8
            | TypedArrayKind::U16
            | TypedArrayKind::I16
            | TypedArrayKind::U32
            | TypedArrayKind::I32
    ) {
        return None;
    }
    let [ArgOrElem::Value(len_expr)] = args.as_slice() else {
        return None;
    };
    let len = exact_u32(len_expr)?;
    (len <= i32::MAX as u32).then_some(len)
}

fn visit_local_blocks<'a>(root: &'a [Stmt], mut f: impl FnMut(&'a [Stmt])) {
    let mut stack: Vec<&'a [Stmt]> = vec![root];
    while let Some(stmts) = stack.pop() {
        f(stmts);
        for stmt in stmts.iter().rev() {
            match stmt {
                Stmt::FunctionDecl { .. } => {}
                Stmt::Block(b) | Stmt::While(_, b) | Stmt::LoopForever(b) => stack.push(b),
                Stmt::If(_, tb, eb) => {
                    if let Some(e) = eb {
                        stack.push(e);
                    }
                    stack.push(tb);
                }
                Stmt::Labeled(_, inner) => stack.push(std::slice::from_ref(inner.as_ref())),
                Stmt::Switch(_, cases) => {
                    for c in cases.iter().rev() {
                        stack.push(c.body());
                    }
                }
                Stmt::TryCatch { body, handler, .. } => {
                    stack.push(handler);
                    stack.push(body);
                }
                _ => {}
            }
        }
    }
}

struct ObjLitProps {
    own_props: BTreeSet<String>,
    num_init_props: BTreeSet<String>,
}

fn collect_non_escaping_obj_lit_candidates(
    body: &[Stmt],
    local_names: &HashSet<String>,
    rw: &LocalRwSummary,
) -> (BTreeMap<String, ObjLitProps>, HashSet<String>) {
    let mut total_decls: HashMap<String, usize> = HashMap::new();
    let mut init_decl_names: HashSet<String> = HashSet::new();
    let mut raw_cands: HashSet<String> = HashSet::new();
    visit_local_writes_stmts(body, |name, kind, ctx| {
        if !ctx.scope.is_direct() {
            return;
        }
        match kind {
            LocalWrite::LetUninit => {
                *total_decls.entry(name.to_owned()).or_default() += 1;
            }
            LocalWrite::LetInit(_) | LocalWrite::ConstInit(_) => {
                *total_decls.entry(name.to_owned()).or_default() += 1;
                init_decl_names.insert(name.to_owned());
            }
            _ => {}
        }
        if !local_names.contains(name) {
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
        if let Expr::Object(entries) = rhs {
            if is_valid_plain_obj_lit(entries) {
                raw_cands.insert(name.to_owned());
            }
        }
    });
    // Require explicit local declaration (`total_decls == 1`) so function parameters are excluded.
    raw_cands.retain(|n| total_decls.get(n).copied() == Some(1));

    let safe_no_tdz: HashSet<String> = local_names
        .iter()
        .filter(|n| {
            !init_decl_names.contains(*n)
                && rw
                    .usage
                    .get(*n)
                    .is_none_or(|u| !u.shadowed && !u.in_closure)
        })
        .cloned()
        .collect();

    if raw_cands.is_empty() {
        return (BTreeMap::new(), safe_no_tdz);
    }

    let mut dominated: BTreeMap<String, ObjLitProps> = BTreeMap::new();
    visit_local_blocks(body, |stmts| {
        for (i, stmt) in stmts.iter().enumerate() {
            if let Stmt::ExprStmt(Expr::Seq(arms)) = stmt {
                for (arm_idx, arm) in arms.iter().enumerate() {
                    let Expr::Assign(AssignTarget::Ident(name), rhs) = arm else {
                        continue;
                    };
                    if !raw_cands.contains(name.as_str()) {
                        continue;
                    }
                    let Expr::Object(entries) = rhs.as_ref() else {
                        continue;
                    };
                    if !is_valid_plain_obj_lit(entries) {
                        continue;
                    }
                    let mut reads_before_or_in_def = 0usize;
                    for prefix in &arms[..=arm_idx] {
                        visit_ident_reads_expr(prefix, |id| {
                            if id == name {
                                reads_before_or_in_def += 1;
                            }
                        });
                    }
                    if reads_before_or_in_def != 0 {
                        continue;
                    }
                    let mut reads_after = 0usize;
                    for trailing_arm in &arms[arm_idx + 1..] {
                        visit_ident_reads_expr(trailing_arm, |id| {
                            if id == name {
                                reads_after += 1;
                            }
                        });
                    }
                    for trailing in &stmts[i + 1..] {
                        visit_ident_reads_stmt(trailing, |id| {
                            if id == name {
                                reads_after += 1;
                            }
                        });
                    }
                    let total_reads = rw.usage.get(name.as_str()).map_or(0, |u| u.reads);
                    if reads_after == total_reads {
                        let mut own_props = BTreeSet::new();
                        let mut num_init_props = BTreeSet::new();
                        for (k, v) in entries {
                            own_props.insert(k.clone());
                            if is_finite_num_lit(v) {
                                num_init_props.insert(k.clone());
                            }
                        }
                        dominated.insert(
                            name.clone(),
                            ObjLitProps {
                                own_props,
                                num_init_props,
                            },
                        );
                    }
                }
                continue;
            }
            for (name, entries) in extract_obj_lit_defs(stmt, |n| raw_cands.contains(n)) {
                let mut reads_in_def = 0usize;
                visit_ident_reads_stmt(stmt, |id| {
                    if id == name {
                        reads_in_def += 1;
                    }
                });
                if reads_in_def != 0 {
                    continue;
                }
                let mut reads_after = 0usize;
                for trailing in &stmts[i + 1..] {
                    visit_ident_reads_stmt(trailing, |id| {
                        if id == name {
                            reads_after += 1;
                        }
                    });
                }
                let total_reads = rw.usage.get(name).map_or(0, |u| u.reads);
                if reads_after == total_reads {
                    let mut own_props = BTreeSet::new();
                    let mut num_init_props = BTreeSet::new();
                    for (k, v) in entries {
                        own_props.insert(k.clone());
                        if is_finite_num_lit(v) {
                            num_init_props.insert(k.clone());
                        }
                    }
                    dominated.insert(
                        name.to_owned(),
                        ObjLitProps {
                            own_props,
                            num_init_props,
                        },
                    );
                }
            }
        }
    });
    (dominated, safe_no_tdz)
}

fn is_pure_non_throwing_overwrite_rhs(
    rhs: &Expr,
    obj_name: &str,
    safe_no_tdz: &HashSet<String>,
    cands: &BTreeMap<String, ObjLitProps>,
) -> bool {
    match rhs {
        Expr::Num(n) => n.is_finite(),
        Expr::Unary(UnOp::Neg, inner) => matches!(inner.as_ref(), Expr::Num(n) if n.is_finite()),
        Expr::Bool(_) | Expr::Str(_) | Expr::Null | Expr::Undefined | Expr::BigInt(_) => true,
        Expr::Ident(v) => v != obj_name && safe_no_tdz.contains(v) && !cands.contains_key(v),
        _ => is_pure_numeric_expr(rhs, None),
    }
}

struct ObjFieldAudit {
    dead_writes: BTreeSet<(String, String)>,
    single_read_fields: BTreeMap<String, String>,
}

fn audit_obj_fields(
    body: &[Stmt],
    cands: &mut BTreeMap<String, ObjLitProps>,
    safe_no_tdz: &HashSet<String>,
) -> ObjFieldAudit {
    struct Audit<'a> {
        cands: &'a mut BTreeMap<String, ObjLitProps>,
        safe_no_tdz: &'a HashSet<String>,
        externally_read: BTreeSet<(String, String)>,
        pure_written: BTreeSet<(String, String)>,
        self_read_written: BTreeSet<(String, String)>,
        non_num_pure_written: BTreeSet<(String, String)>,
        unsafe_written: BTreeSet<(String, String)>,
    }

    impl Audit<'_> {
        fn check_standalone_write(&mut self, expr: &Expr) -> bool {
            match expr {
                Expr::Assign(lhs, rhs) => {
                    let Some((obj, prop)) = static_ident_prop_target(lhs) else {
                        return false;
                    };
                    let Some(props) = self.cands.get(obj) else {
                        return false;
                    };
                    let key = (obj.to_owned(), prop.to_owned());
                    if !props.own_props.contains(prop) {
                        self.unsafe_written.insert(key);
                        self.visit_expr(rhs);
                        return true;
                    }
                    if is_pure_numeric_expr(rhs, Some((obj, Some(prop)))) {
                        let reads_self = expr_reads_static_prop_in_num_tree(rhs, obj, prop);
                        if reads_self {
                            if props.num_init_props.contains(prop) {
                                self.self_read_written.insert(key.clone());
                                self.pure_written.insert(key);
                            } else {
                                self.unsafe_written.insert(key);
                            }
                        } else {
                            self.pure_written.insert(key);
                        }
                        return true;
                    }
                    if is_pure_non_throwing_overwrite_rhs(rhs, obj, self.safe_no_tdz, self.cands) {
                        self.non_num_pure_written.insert(key.clone());
                        self.pure_written.insert(key);
                        return true;
                    }
                    self.unsafe_written.insert(key);
                    self.visit_expr(rhs);
                    true
                }
                Expr::CompoundAssign(op, lhs, rhs) => {
                    let Some((obj, prop)) = static_ident_prop_target(lhs) else {
                        return false;
                    };
                    let Some(props) = self.cands.get(obj) else {
                        return false;
                    };
                    let key = (obj.to_owned(), prop.to_owned());
                    if props.own_props.contains(prop)
                        && props.num_init_props.contains(prop)
                        && is_numeric_compound_op(*op)
                        && is_pure_numeric_expr(rhs, Some((obj, Some(prop))))
                    {
                        self.self_read_written.insert(key.clone());
                        self.pure_written.insert(key);
                        return true;
                    }
                    self.unsafe_written.insert(key);
                    self.visit_expr(rhs);
                    true
                }
                _ => false,
            }
        }
    }

    impl Visit for Audit<'_> {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            match stmt {
                Stmt::FunctionDecl { .. } => {}
                Stmt::ExprStmt(Expr::Seq(arms)) => {
                    for arm in arms {
                        if !self.check_standalone_write(arm) {
                            self.visit_expr(arm);
                        }
                    }
                }
                Stmt::ExprStmt(expr) => {
                    if !self.check_standalone_write(expr) {
                        self.visit_expr(expr);
                    }
                }
                _ => jsast::walk_stmt(self, stmt),
            }
        }

        fn visit_expr(&mut self, expr: &Expr) {
            match expr {
                Expr::Arrow(..) => {}
                Expr::Call(callee, args) | Expr::New(callee, args) => {
                    // Method call `g.m(...)` passes `g` as `this`, escaping `g`.
                    if let Some((obj, _)) = static_ident_prop_expr(callee) {
                        self.cands.remove(obj);
                    }
                    self.visit_expr(callee);
                    for arg in args {
                        self.visit_expr(arg.expr());
                    }
                }
                Expr::Assign(lhs, rhs) => {
                    if let Some((obj, prop)) = static_ident_prop_target(lhs) {
                        if self.cands.contains_key(obj) {
                            self.unsafe_written
                                .insert((obj.to_owned(), prop.to_owned()));
                            self.visit_expr(rhs);
                            return;
                        }
                    }
                    if !matches!(lhs, AssignTarget::Ident(_)) {
                        self.visit_assign_target(lhs);
                    }
                    self.visit_expr(rhs);
                }
                Expr::CompoundAssign(_, lhs, rhs) => {
                    if let Some((obj, prop)) = static_ident_prop_target(lhs) {
                        if self.cands.contains_key(obj) {
                            let key = (obj.to_owned(), prop.to_owned());
                            self.unsafe_written.insert(key.clone());
                            self.externally_read.insert(key);
                            self.visit_expr(rhs);
                            return;
                        }
                    }
                    if let AssignTarget::Ident(id) = lhs {
                        self.cands.remove(id);
                    } else {
                        self.visit_assign_target(lhs);
                    }
                    self.visit_expr(rhs);
                }
                Expr::Member(obj, prop) => {
                    if let Expr::Ident(id) = obj.as_ref() {
                        if self.cands.contains_key(id) {
                            if prop == "__proto__" {
                                self.cands.remove(id);
                            } else {
                                self.externally_read.insert((id.clone(), prop.clone()));
                            }
                            return;
                        }
                    }
                    self.visit_expr(obj);
                }
                Expr::Index(obj, key) => {
                    if let Expr::Ident(id) = obj.as_ref() {
                        if self.cands.contains_key(id) {
                            if let Expr::Str(prop) = key.as_ref() {
                                if prop != "__proto__" {
                                    self.externally_read.insert((id.clone(), prop.clone()));
                                    return;
                                }
                            }
                            self.cands.remove(id);
                        }
                    }
                    self.visit_expr(obj);
                    self.visit_expr(key);
                }
                Expr::Ident(id) => {
                    self.cands.remove(id);
                }
                _ => jsast::walk_expr(self, expr),
            }
        }
    }

    let mut audit = Audit {
        cands,
        safe_no_tdz,
        externally_read: BTreeSet::new(),
        pure_written: BTreeSet::new(),
        self_read_written: BTreeSet::new(),
        non_num_pure_written: BTreeSet::new(),
        unsafe_written: BTreeSet::new(),
    };
    audit.visit_stmts(body);

    let mut dead_writes = BTreeSet::new();
    for key in &audit.pure_written {
        if audit.cands.contains_key(&key.0)
            && !audit.externally_read.contains(key)
            && !audit.unsafe_written.contains(key)
            && !(audit.self_read_written.contains(key) && audit.non_num_pure_written.contains(key))
        {
            dead_writes.insert(key.clone());
        }
    }

    let mut written_objs: BTreeSet<&str> = BTreeSet::new();
    for (obj, _) in audit.pure_written.iter().chain(audit.unsafe_written.iter()) {
        written_objs.insert(obj.as_str());
    }
    let mut read_fields_by_obj: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
    for (obj, prop) in &audit.externally_read {
        if audit.cands.contains_key(obj) && !written_objs.contains(obj.as_str()) {
            read_fields_by_obj
                .entry(obj.as_str())
                .or_default()
                .push(prop.as_str());
        }
    }
    let mut single_read_fields = BTreeMap::new();
    for (obj, props) in read_fields_by_obj {
        if let [sole] = props.as_slice() {
            if audit
                .cands
                .get(obj)
                .is_some_and(|p| p.own_props.contains(*sole))
            {
                single_read_fields.insert(obj.to_owned(), (*sole).to_owned());
            }
        }
    }

    ObjFieldAudit {
        dead_writes,
        single_read_fields,
    }
}

fn is_dead_obj_field_write(expr: &Expr, dead: &BTreeSet<(String, String)>) -> bool {
    let target = match expr {
        Expr::Assign(lhs, _) | Expr::CompoundAssign(_, lhs, _) => lhs,
        _ => return false,
    };
    let Some((obj, prop)) = static_ident_prop_target(target) else {
        return false;
    };
    dead.contains(&(obj.to_owned(), prop.to_owned()))
}

fn strip_dead_obj_field_writes(body: &mut Vec<Stmt>, dead: &BTreeSet<(String, String)>) -> bool {
    let mut changed = false;
    visit_local_blocks_mut(body, false, |stmts| {
        let mut write_idx = 0usize;
        for read_idx in 0..stmts.len() {
            let mut drop_stmt = false;
            match &mut stmts[read_idx] {
                Stmt::ExprStmt(Expr::Seq(arms)) => {
                    let before = arms.len();
                    arms.retain(|arm| !is_dead_obj_field_write(arm, dead));
                    if arms.len() != before {
                        changed = true;
                        if arms.is_empty() {
                            drop_stmt = true;
                        } else if arms.len() == 1 {
                            let sole = arms.pop().expect("single arm");
                            stmts[read_idx] = Stmt::ExprStmt(sole);
                        }
                    }
                }
                Stmt::ExprStmt(expr) if is_dead_obj_field_write(expr, dead) => {
                    drop_stmt = true;
                    changed = true;
                }
                _ => {}
            }
            if !drop_stmt {
                if write_idx != read_idx {
                    stmts.swap(write_idx, read_idx);
                }
                write_idx += 1;
            }
        }
        stmts.truncate(write_idx);
    });
    changed
}

/// Removes pure standalone writes (`g.p = ...` / `g["p"] = ...` / `g.p op= ...`) to write-only
/// fields of non-escaping local object literals whose values are never observed outside their own
/// pure numeric self-updates.
fn remove_dead_write_only_obj_fields(body: &mut Vec<Stmt>, local_names: &HashSet<String>) -> bool {
    let rw = scan_local_rw_usage(body, None);
    if rw.has_raw {
        return false;
    }
    let (mut cands, safe_no_tdz) = collect_non_escaping_obj_lit_candidates(body, local_names, &rw);
    if cands.is_empty() {
        return false;
    }
    let audit = audit_obj_fields(body, &mut cands, &safe_no_tdz);
    if audit.dead_writes.is_empty() {
        return false;
    }
    strip_dead_obj_field_writes(body, &audit.dead_writes)
}

/// Unwraps non-escaping, never-mutated local object literals (`g = { used: expr, other: 0 }`)
/// when every read of `g` accesses the same single own property `used` and all other property
/// initializers are strictly pure, replacing `g = { ... }` with `g = expr` and `g.used` with `g`.
fn unwrap_single_field_read_obj_lits(body: &mut [Stmt], local_names: &HashSet<String>) -> bool {
    let rw = scan_local_rw_usage(body, None);
    if rw.has_raw {
        return false;
    }
    let (mut cands, safe_no_tdz) = collect_non_escaping_obj_lit_candidates(body, local_names, &rw);
    if cands.is_empty() {
        return false;
    }
    let audit = audit_obj_fields(body, &mut cands, &safe_no_tdz);
    if audit.single_read_fields.is_empty() {
        return false;
    }

    // Verify all dropped sibling initializers are strictly pure and non-throwing.
    let mut approved: BTreeMap<String, String> = BTreeMap::new();
    visit_local_blocks(body, |stmts| {
        for stmt in stmts {
            for (name, entries) in
                extract_obj_lit_defs(stmt, |n| audit.single_read_fields.contains_key(n))
            {
                let sole = &audit.single_read_fields[name];
                let mut found_sole = false;
                let mut others_pure = true;
                for (k, v) in entries {
                    if k == sole {
                        found_sole = true;
                    } else if !is_pure_non_throwing_overwrite_rhs(v, name, &safe_no_tdz, &cands) {
                        others_pure = false;
                        break;
                    }
                }
                if found_sole && others_pure {
                    approved.insert(name.to_owned(), sole.clone());
                }
            }
        }
    });
    if approved.is_empty() {
        return false;
    }

    fn take_sole_field(rhs: &mut Expr, sole: &str) -> bool {
        let Expr::Object(entries) = rhs else {
            return false;
        };
        let Some(pos) = entries.iter().position(|(k, _)| k == sole) else {
            return false;
        };
        let (_, val) = entries.swap_remove(pos);
        *rhs = val;
        true
    }

    struct Unwrapper<'a> {
        approved: &'a BTreeMap<String, String>,
        changed: bool,
    }
    impl VisitMut for Unwrapper<'_> {
        fn visit_stmt_mut(&mut self, stmt: &mut Stmt) {
            match stmt {
                Stmt::FunctionDecl { .. } => return,
                Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(name), rhs)) => {
                    if let Some(sole) = self.approved.get(name.as_str()) {
                        if take_sole_field(rhs, sole) {
                            self.changed = true;
                        }
                    }
                }
                Stmt::ExprStmt(Expr::Seq(arms)) => {
                    for arm in arms {
                        if let Expr::Assign(AssignTarget::Ident(name), rhs) = arm {
                            if let Some(sole) = self.approved.get(name.as_str()) {
                                if take_sole_field(rhs, sole) {
                                    self.changed = true;
                                }
                            }
                        }
                    }
                }
                Stmt::Let(name, Some(rhs)) | Stmt::Const(name, rhs) => {
                    if let Some(sole) = self.approved.get(name.as_str()) {
                        if take_sole_field(rhs, sole) {
                            self.changed = true;
                        }
                    }
                }
                Stmt::Lets(decls) => {
                    for (name, init) in decls {
                        if let Some(rhs) = init {
                            if let Some(sole) = self.approved.get(name.as_str()) {
                                if take_sole_field(rhs, sole) {
                                    self.changed = true;
                                }
                            }
                        }
                    }
                }
                _ => {}
            }
            jsast::walk_stmt_mut(self, stmt);
        }
        fn visit_expr_mut(&mut self, expr: &mut Expr) {
            if matches!(expr, Expr::Arrow(..)) {
                return;
            }
            if let Some((obj, prop)) = static_ident_prop_expr(expr) {
                if self.approved.get(obj).is_some_and(|sole| sole == prop) {
                    *expr = Expr::Ident(obj.to_owned());
                    self.changed = true;
                    return;
                }
            }
            jsast::walk_expr_mut(self, expr);
        }
    }
    let mut unwrapper = Unwrapper {
        approved: &approved,
        changed: false,
    };
    for stmt in body.iter_mut() {
        unwrapper.visit_stmt_mut(stmt);
    }
    unwrapper.changed
}

// =============================================================================================
// Dead write-only local cell arrays (`H = []; H[0] = n;`)
// =============================================================================================

fn is_pure_array_lit(items: &[ArgOrElem]) -> bool {
    items
        .iter()
        .all(|it| it.as_value().is_some_and(|e| !expr_has_side_effect(e)))
}

/// Removes non-escaping, write-only local cell arrays initialized by a single dominating pure
/// array literal (`H = []` / `let H = []`) whose only other occurrences are standalone constant
/// index stores `H[0] = rhs` (preserving `rhs` whenever it may have side effects).
#[expect(
    clippy::too_many_lines,
    reason = "dominance check, escape audit, and write-only cell stripping share local state"
)]
fn remove_dead_write_only_cell_arrays(body: &mut Vec<Stmt>, local_names: &HashSet<String>) -> bool {
    let rw = scan_local_rw_usage(body, None);
    if rw.has_raw {
        return false;
    }
    let mut total_decls: HashMap<String, usize> = HashMap::new();
    let mut raw_cands: HashSet<String> = HashSet::new();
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
        if !local_names.contains(name) {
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
        if let Expr::Array(items) = rhs {
            if is_pure_array_lit(items) {
                raw_cands.insert(name.to_owned());
            }
        }
    });
    raw_cands.retain(|n| total_decls.get(n).copied() == Some(1));
    if raw_cands.is_empty() {
        return false;
    }

    // Prove the sole `H = [...]` definition dominates every read of `H` in the function.
    let mut cands: BTreeSet<String> = BTreeSet::new();
    visit_local_blocks(body, |stmts| {
        for (i, stmt) in stmts.iter().enumerate() {
            let check_def = |name: &str, items: &[ArgOrElem], reads_after_in_stmt: usize| -> bool {
                if !raw_cands.contains(name) || !is_pure_array_lit(items) {
                    return false;
                }
                let mut reads_in_def = 0usize;
                for it in items {
                    visit_ident_reads_expr(it.expr(), |id| {
                        if id == name {
                            reads_in_def += 1;
                        }
                    });
                }
                if reads_in_def != 0 {
                    return false;
                }
                let mut reads_after = reads_after_in_stmt;
                for trailing in &stmts[i + 1..] {
                    visit_ident_reads_stmt(trailing, |id| {
                        if id == name {
                            reads_after += 1;
                        }
                    });
                }
                let total_reads = rw.usage.get(name).map_or(0, |u| u.reads);
                reads_after == total_reads
            };
            match stmt {
                Stmt::Let(name, Some(Expr::Array(items)))
                | Stmt::Const(name, Expr::Array(items)) => {
                    if check_def(name, items, 0) {
                        cands.insert(name.clone());
                    }
                }
                Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(name), rhs)) => {
                    if let Expr::Array(items) = rhs.as_ref() {
                        if check_def(name, items, 0) {
                            cands.insert(name.clone());
                        }
                    }
                }
                Stmt::Lets(decls) => {
                    for (idx, (name, init)) in decls.iter().enumerate() {
                        if let Some(Expr::Array(items)) = init {
                            let mut reads_before = 0usize;
                            for (_, prev_init) in &decls[..idx] {
                                if let Some(e) = prev_init {
                                    visit_ident_reads_expr(e, |id| {
                                        if id == name {
                                            reads_before += 1;
                                        }
                                    });
                                }
                            }
                            if reads_before != 0 {
                                continue;
                            }
                            let mut reads_after_decl = 0usize;
                            for (_, next_init) in &decls[idx + 1..] {
                                if let Some(e) = next_init {
                                    visit_ident_reads_expr(e, |id| {
                                        if id == name {
                                            reads_after_decl += 1;
                                        }
                                    });
                                }
                            }
                            if check_def(name, items, reads_after_decl) {
                                cands.insert(name.clone());
                            }
                        }
                    }
                }
                Stmt::ExprStmt(Expr::Seq(arms)) => {
                    for (arm_idx, arm) in arms.iter().enumerate() {
                        let Expr::Assign(AssignTarget::Ident(name), rhs) = arm else {
                            continue;
                        };
                        let Expr::Array(items) = rhs.as_ref() else {
                            continue;
                        };
                        let mut reads_before = 0usize;
                        for prefix in &arms[..=arm_idx] {
                            visit_ident_reads_expr(prefix, |id| {
                                if id == name {
                                    reads_before += 1;
                                }
                            });
                        }
                        if reads_before != 0 {
                            continue;
                        }
                        let mut reads_after_arm = 0usize;
                        for trailing_arm in &arms[arm_idx + 1..] {
                            visit_ident_reads_expr(trailing_arm, |id| {
                                if id == name {
                                    reads_after_arm += 1;
                                }
                            });
                        }
                        if check_def(name, items, reads_after_arm) {
                            cands.insert(name.clone());
                        }
                    }
                }
                _ => {}
            }
        }
    });
    if cands.is_empty() {
        return false;
    }

    // Audit every reference: only standalone `H[u32_lit] = rhs` stores are allowed.
    struct CellAudit<'a> {
        cands: &'a mut BTreeSet<String>,
    }
    impl CellAudit<'_> {
        fn check_standalone_store(&mut self, expr: &Expr) -> bool {
            let Expr::Assign(AssignTarget::Index(arr, idx), rhs) = expr else {
                return false;
            };
            let Expr::Ident(name) = arr.as_ref() else {
                return false;
            };
            if !self.cands.contains(name) {
                return false;
            }
            if exact_u32(idx).is_none() {
                self.cands.remove(name);
                self.visit_expr(idx);
                self.visit_expr(rhs);
                return true;
            }
            // Visit RHS so any mention/escape of `name` inside `rhs` disqualifies it.
            self.visit_expr(rhs);
            true
        }
    }
    impl Visit for CellAudit<'_> {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            match stmt {
                Stmt::FunctionDecl { .. } => {}
                Stmt::ExprStmt(Expr::Seq(arms)) => {
                    for arm in arms {
                        if !self.check_standalone_store(arm) {
                            self.visit_expr(arm);
                        }
                    }
                }
                Stmt::ExprStmt(expr) => {
                    if !self.check_standalone_store(expr) {
                        self.visit_expr(expr);
                    }
                }
                _ => jsast::walk_stmt(self, stmt),
            }
        }
        fn visit_expr(&mut self, expr: &Expr) {
            match expr {
                Expr::Arrow(..) => {}
                Expr::Assign(AssignTarget::Ident(_), rhs) => self.visit_expr(rhs),
                Expr::CompoundAssign(_, lhs, rhs) => {
                    if let AssignTarget::Ident(id) = lhs {
                        self.cands.remove(id);
                    } else {
                        self.visit_assign_target(lhs);
                    }
                    self.visit_expr(rhs);
                }
                Expr::Ident(id) => {
                    self.cands.remove(id);
                }
                _ => jsast::walk_expr(self, expr),
            }
        }
    }
    let mut audit = CellAudit { cands: &mut cands };
    audit.visit_stmts(body);
    if cands.is_empty() {
        return false;
    }

    // Rewrite surviving dead cell arrays: drop `H = [...]` and strip `H[k] = rhs` (keeping
    // side-effecting `rhs` expressions).
    let mut changed = false;
    let rewrite_arm = |arm: &mut Expr, cands: &BTreeSet<String>| -> Option<bool> {
        match arm {
            Expr::Assign(AssignTarget::Ident(name), _) if cands.contains(name) => Some(true),
            Expr::Assign(AssignTarget::Index(arr, _), rhs) if matches!(arr.as_ref(), Expr::Ident(name) if cands.contains(name)) => {
                if expr_has_side_effect(rhs) {
                    let taken = std::mem::replace(rhs.as_mut(), Expr::Undefined);
                    *arm = taken;
                    Some(false)
                } else {
                    Some(true)
                }
            }
            _ => None,
        }
    };
    visit_local_blocks_mut(body, false, |stmts| {
        let mut write_idx = 0usize;
        for read_idx in 0..stmts.len() {
            let mut drop_stmt = false;
            match &mut stmts[read_idx] {
                Stmt::Let(name, init) if cands.contains(name) && init.is_some() => {
                    *init = None;
                    changed = true;
                }
                Stmt::Const(name, _) if cands.contains(name) => {
                    drop_stmt = true;
                    changed = true;
                }
                Stmt::Lets(decls) => {
                    for (name, init) in decls.iter_mut() {
                        if cands.contains(name) && init.is_some() {
                            *init = None;
                            changed = true;
                        }
                    }
                }
                Stmt::ExprStmt(Expr::Seq(arms)) => {
                    let mut arm_write = 0usize;
                    let orig_len = arms.len();
                    for arm_read in 0..orig_len {
                        let mut drop_arm = false;
                        if let Some(should_drop) = rewrite_arm(&mut arms[arm_read], &cands) {
                            changed = true;
                            drop_arm = should_drop;
                        }
                        if !drop_arm {
                            if arm_write != arm_read {
                                arms.swap(arm_write, arm_read);
                            }
                            arm_write += 1;
                        }
                    }
                    arms.truncate(arm_write);
                    if arms.is_empty() {
                        drop_stmt = true;
                    } else if arms.len() == 1 && orig_len != 1 {
                        let sole = arms.pop().expect("single arm");
                        stmts[read_idx] = Stmt::ExprStmt(sole);
                    }
                }
                Stmt::ExprStmt(expr) => {
                    if let Some(should_drop) = rewrite_arm(expr, &cands) {
                        changed = true;
                        drop_stmt = should_drop;
                    }
                }
                _ => {}
            }
            if !drop_stmt {
                if write_idx != read_idx {
                    stmts.swap(write_idx, read_idx);
                }
                write_idx += 1;
            }
        }
        stmts.truncate(write_idx);
    });
    changed
}

// =============================================================================================
// Redundant unaliased `{ buf: v.buf, len: v.len }` NativeVec wrapper elision
// =============================================================================================

fn is_native_vec_obj_lit(entries: &[(String, Expr)]) -> bool {
    entries.len() == 2 && entries[0].0 == "buf" && entries[1].0 == "len"
}

fn match_native_vec_rewrap(expr: &Expr) -> Option<&str> {
    let Expr::Object(entries) = expr else {
        return None;
    };
    if !is_native_vec_obj_lit(entries) {
        return None;
    }
    let Expr::Member(b_obj, b_prop) = &entries[0].1 else {
        return None;
    };
    let Expr::Member(l_obj, l_prop) = &entries[1].1 else {
        return None;
    };
    if b_prop != "buf" || l_prop != "len" {
        return None;
    }
    match (b_obj.as_ref(), l_obj.as_ref()) {
        (Expr::Ident(a), Expr::Ident(b)) if a == b => Some(a.as_str()),
        _ => None,
    }
}

fn match_self_rewrap_stmt(stmt: &Stmt) -> Option<&str> {
    let Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(name), rhs)) = stmt else {
        return None;
    };
    (match_native_vec_rewrap(rhs) == Some(name.as_str())).then_some(name.as_str())
}

fn extract_native_vec_def_name(stmt: &Stmt) -> Option<&str> {
    match stmt {
        Stmt::Let(name, Some(Expr::Object(entries))) | Stmt::Const(name, Expr::Object(entries))
            if is_native_vec_obj_lit(entries) =>
        {
            Some(name.as_str())
        }
        Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(name), rhs)) => {
            if let Expr::Object(entries) = rhs.as_ref() {
                if is_native_vec_obj_lit(entries) {
                    return Some(name.as_str());
                }
            }
            None
        }
        _ => None,
    }
}

/// Returns `true` iff `stmt` uses `target` in any way that could alias/escape the `{ buf, len }`
/// wrapper object itself (i.e. anything other than reading/writing `.buf` or `.len` properties).
fn stmt_escapes_native_vec_ident(stmt: &Stmt, target: &str) -> bool {
    struct EscapeScan<'a> {
        target: &'a str,
        escaped: bool,
    }
    impl Visit for EscapeScan<'_> {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            if self.escaped || matches!(stmt, Stmt::FunctionDecl { .. }) {
                return;
            }
            jsast::walk_stmt(self, stmt);
        }
        fn visit_expr(&mut self, expr: &Expr) {
            if self.escaped || matches!(expr, Expr::Arrow(..)) {
                return;
            }
            match expr {
                Expr::Call(callee, args) | Expr::New(callee, args) => {
                    if let Expr::Member(obj, _) = callee.as_ref() {
                        if matches!(obj.as_ref(), Expr::Ident(id) if id == self.target) {
                            self.escaped = true;
                            return;
                        }
                    }
                    self.visit_expr(callee);
                    for a in args {
                        self.visit_expr(a.expr());
                    }
                }
                Expr::Member(obj, prop) if matches!(obj.as_ref(), Expr::Ident(id) if id == self.target) => {
                    if prop != "buf" && prop != "len" {
                        self.escaped = true;
                    }
                }
                Expr::Assign(lhs, rhs) => {
                    match lhs {
                        AssignTarget::Ident(_) => {}
                        AssignTarget::Member(obj, prop) if matches!(obj.as_ref(), Expr::Ident(id) if id == self.target) => {
                            if prop != "buf" && prop != "len" {
                                self.escaped = true;
                                return;
                            }
                        }
                        _ => self.visit_assign_target(lhs),
                    }
                    self.visit_expr(rhs);
                }
                Expr::CompoundAssign(_, lhs, rhs) => {
                    match lhs {
                        AssignTarget::Ident(id) if id == self.target => {
                            self.escaped = true;
                            return;
                        }
                        AssignTarget::Ident(_) => {}
                        AssignTarget::Member(obj, prop) if matches!(obj.as_ref(), Expr::Ident(id) if id == self.target) => {
                            if prop != "buf" && prop != "len" {
                                self.escaped = true;
                                return;
                            }
                        }
                        _ => self.visit_assign_target(lhs),
                    }
                    self.visit_expr(rhs);
                }
                Expr::Ident(id) if id == self.target => {
                    self.escaped = true;
                }
                _ => jsast::walk_expr(self, expr),
            }
        }
    }
    let mut scan = EscapeScan {
        target,
        escaped: false,
    };
    scan.visit_stmt(stmt);
    scan.escaped
}

/// Counts `{ buf: target.buf, len: target.len }` literals in `stmt` outside loops/closures,
/// reporting `None` if any occurrence appears inside a loop or closure (where replacing with
/// `target` could alias across iterations/invocations) or if `stmt` writes to `target` or its
/// properties.
fn count_non_loop_rewraps_in_stmt(stmt: &Stmt, target: &str) -> Option<(usize, usize)> {
    struct Scan<'a> {
        target: &'a str,
        in_loop_or_closure: bool,
        rewraps: usize,
        total_reads: usize,
        invalid: bool,
    }
    impl Visit for Scan<'_> {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            if self.invalid {
                return;
            }
            match stmt {
                Stmt::FunctionDecl { .. } => {
                    self.in_loop_or_closure = true;
                    jsast::walk_stmt(self, stmt);
                    self.in_loop_or_closure = false;
                }
                Stmt::While(..) | Stmt::LoopForever(..) => {
                    let prev = self.in_loop_or_closure;
                    self.in_loop_or_closure = true;
                    jsast::walk_stmt(self, stmt);
                    self.in_loop_or_closure = prev;
                }
                _ => jsast::walk_stmt(self, stmt),
            }
        }
        fn visit_expr(&mut self, expr: &Expr) {
            if self.invalid {
                return;
            }
            match expr {
                Expr::Arrow(..) => {
                    let prev = self.in_loop_or_closure;
                    self.in_loop_or_closure = true;
                    jsast::walk_expr(self, expr);
                    self.in_loop_or_closure = prev;
                }
                Expr::Assign(lhs, rhs) | Expr::CompoundAssign(_, lhs, rhs) => {
                    match lhs {
                        AssignTarget::Ident(id) if id == self.target => {
                            self.invalid = true;
                            return;
                        }
                        AssignTarget::Member(obj, _) if matches!(obj.as_ref(), Expr::Ident(id) if id == self.target) =>
                        {
                            self.invalid = true;
                            return;
                        }
                        AssignTarget::Index(obj, _) if matches!(obj.as_ref(), Expr::Ident(id) if id == self.target) =>
                        {
                            self.invalid = true;
                            return;
                        }
                        _ => self.visit_assign_target(lhs),
                    }
                    self.visit_expr(rhs);
                }
                Expr::Object(_) if match_native_vec_rewrap(expr) == Some(self.target) => {
                    if self.in_loop_or_closure {
                        self.invalid = true;
                        return;
                    }
                    self.rewraps += 1;
                    self.total_reads += 2;
                }
                Expr::Ident(id) if id == self.target => {
                    self.total_reads += 1;
                }
                _ => jsast::walk_expr(self, expr),
            }
        }
    }
    let mut scan = Scan {
        target,
        in_loop_or_closure: false,
        rewraps: 0,
        total_reads: 0,
        invalid: false,
    };
    scan.visit_stmt(stmt);
    (!scan.invalid).then_some((scan.rewraps, scan.total_reads))
}

fn replace_native_vec_rewrap_in_stmt(stmt: &mut Stmt, target: &str) -> bool {
    struct Replacer<'a> {
        target: &'a str,
        replaced: bool,
    }
    impl VisitMut for Replacer<'_> {
        fn visit_stmt_mut(&mut self, stmt: &mut Stmt) {
            if matches!(
                stmt,
                Stmt::FunctionDecl { .. } | Stmt::While(..) | Stmt::LoopForever(..)
            ) {
                return;
            }
            jsast::walk_stmt_mut(self, stmt);
        }
        fn visit_expr_mut(&mut self, expr: &mut Expr) {
            if matches!(expr, Expr::Arrow(..)) {
                return;
            }
            if match_native_vec_rewrap(expr) == Some(self.target) {
                *expr = Expr::Ident(self.target.to_owned());
                self.replaced = true;
                return;
            }
            jsast::walk_expr_mut(self, expr);
        }
    }
    let mut repl = Replacer {
        target,
        replaced: false,
    };
    repl.visit_stmt_mut(stmt);
    repl.replaced
}

/// Eliminates redundant `{ buf: v.buf, len: v.len }` NativeVec wrapper allocations when `v` is a
/// fresh, uniquely-owned local `{ buf, len }` object that has not yet escaped:
/// 1. Deletes self-rewrap `v = { buf: v.buf, len: v.len };` before any escape of `v`.
/// 2. Replaces a terminal move-rewrap `{ buf: v.buf, len: v.len }` (e.g. `terms: { buf: g.buf,
///    len: g.len }`) with `v` when `v` has no remaining uses afterwards and the rewrap is not
///    inside a loop or closure.
fn elide_redundant_native_vec_rewraps(body: &mut Vec<Stmt>, local_names: &HashSet<String>) -> bool {
    let rw = scan_local_rw_usage(body, None);
    if rw.has_raw {
        return false;
    }
    let mut total_decls: HashMap<String, usize> = HashMap::new();
    let mut fresh_defs: HashMap<String, usize> = HashMap::new();
    let mut invalid_writes: HashSet<String> = HashSet::new();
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
        if !local_names.contains(name) {
            return;
        }
        match kind {
            LocalWrite::LetUninit => {}
            LocalWrite::Assign(rhs) if match_native_vec_rewrap(rhs) == Some(name) => {}
            LocalWrite::Assign(rhs) | LocalWrite::LetInit(rhs) | LocalWrite::ConstInit(rhs) => {
                if let Expr::Object(entries) = rhs {
                    if is_native_vec_obj_lit(entries) && !expr_reads_ident(rhs, name) {
                        *fresh_defs.entry(name.to_owned()).or_default() += 1;
                        return;
                    }
                }
                invalid_writes.insert(name.to_owned());
            }
            _ => {
                invalid_writes.insert(name.to_owned());
            }
        }
    });

    let mut cands: HashSet<String> = fresh_defs
        .into_iter()
        .filter_map(|(name, defs)| {
            let u = rw.usage.get(&name)?;
            (defs == 1
                && !invalid_writes.contains(&name)
                && total_decls.get(&name).copied() == Some(1)
                && !u.in_closure
                && !u.shadowed
                && u.reads >= 2)
                .then_some(name)
        })
        .collect();
    if cands.is_empty() {
        return false;
    }

    // Disqualify any candidate that receives a non-`buf`/`len` property write or dynamic index
    // write anywhere in the function (which would mean `{ buf: v.buf, len: v.len }` drops keys).
    struct PropWriteAudit<'a> {
        cands: &'a mut HashSet<String>,
    }
    impl Visit for PropWriteAudit<'_> {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            if matches!(stmt, Stmt::FunctionDecl { .. }) {
                return;
            }
            jsast::walk_stmt(self, stmt);
        }
        fn visit_expr(&mut self, expr: &Expr) {
            if matches!(expr, Expr::Arrow(..)) {
                return;
            }
            if let Expr::Assign(lhs, _) | Expr::CompoundAssign(_, lhs, _) = expr {
                match lhs {
                    AssignTarget::Member(obj, prop) if prop != "buf" && prop != "len" => {
                        if let Expr::Ident(id) = obj.as_ref() {
                            self.cands.remove(id);
                        }
                    }
                    AssignTarget::Index(obj, _) => {
                        if let Expr::Ident(id) = obj.as_ref() {
                            self.cands.remove(id);
                        }
                    }
                    _ => {}
                }
            }
            jsast::walk_expr(self, expr);
        }
    }
    let mut prop_audit = PropWriteAudit { cands: &mut cands };
    prop_audit.visit_stmts(body);
    if cands.is_empty() {
        return false;
    }

    let mut changed = false;
    visit_local_blocks_mut(body, false, |stmts| {
        let mut drop_indices: BTreeSet<usize> = BTreeSet::new();
        for def_idx in 0..stmts.len() {
            if drop_indices.contains(&def_idx) {
                continue;
            }
            let Some(cand_name) = extract_native_vec_def_name(&stmts[def_idx]).map(str::to_owned)
            else {
                continue;
            };
            if !cands.contains(&cand_name) {
                continue;
            }
            let Some(u) = rw.usage.get(&cand_name) else {
                continue;
            };
            // Verify every read and every remaining write of `cand_name` lies strictly inside
            // `stmts[def_idx + 1..]` (proving dominance and zero uses outside this block tail).
            let mut reads_after = 0usize;
            for trailing in &stmts[def_idx + 1..] {
                visit_ident_reads_stmt(trailing, |id| {
                    if id == cand_name {
                        reads_after += 1;
                    }
                });
            }
            if reads_after != u.reads {
                continue;
            }
            let mut writes_after = 0usize;
            visit_local_writes_stmts(&stmts[def_idx + 1..], |w_name, kind, ctx| {
                if ctx.scope.is_direct()
                    && w_name == cand_name
                    && !matches!(kind, LocalWrite::LetUninit)
                {
                    writes_after += 1;
                }
            });
            if writes_after + 1 != u.writes {
                continue;
            }

            let mut escaped = false;
            for k in (def_idx + 1)..stmts.len() {
                if drop_indices.contains(&k) {
                    continue;
                }
                if !escaped {
                    if match_self_rewrap_stmt(&stmts[k]) == Some(cand_name.as_str()) {
                        drop_indices.insert(k);
                        changed = true;
                        continue;
                    }
                    if let Some((1, 2)) = count_non_loop_rewraps_in_stmt(&stmts[k], &cand_name) {
                        let mut uses_after_k = 0usize;
                        for after in &stmts[k + 1..] {
                            visit_ident_reads_stmt(after, |id| {
                                if id == cand_name {
                                    uses_after_k += 1;
                                }
                            });
                        }
                        if uses_after_k == 0 {
                            let mut writes_after_k = 0usize;
                            visit_local_writes_stmts(&stmts[k + 1..], |w_name, kind, ctx| {
                                if ctx.scope.is_direct()
                                    && w_name == cand_name
                                    && !matches!(kind, LocalWrite::LetUninit)
                                {
                                    writes_after_k += 1;
                                }
                            });
                            if writes_after_k == 0
                                && replace_native_vec_rewrap_in_stmt(&mut stmts[k], &cand_name)
                            {
                                escaped = true;
                                changed = true;
                                continue;
                            }
                        }
                    }
                }
                if stmt_escapes_native_vec_ident(&stmts[k], &cand_name) {
                    escaped = true;
                }
            }
        }
        if !drop_indices.is_empty() {
            let mut idx = 0usize;
            stmts.retain(|_| {
                let keep = !drop_indices.contains(&idx);
                idx += 1;
                keep
            });
        }
    });
    changed
}

// =============================================================================================
// Duplicate strict-equality `if/else` folding with dead temporary copy
// =============================================================================================

type TempCmpArm<'a> = (&'a str, &'a Expr, bool, &'a str, BinOp, &'a Expr, &'a Expr);

fn extract_temp_cmp_arm(arm: &[Stmt]) -> Option<TempCmpArm<'_>> {
    let (temp_name, init_expr, is_block_local, p_name, cmp_rhs) = match arm {
        [def_stmt, Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(p), cmp_rhs))] => {
            let (n, init, block_local) = match def_stmt {
                Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(n), init)) => {
                    (n.as_str(), init.as_ref(), false)
                }
                Stmt::Let(n, Some(init)) | Stmt::Const(n, init) => (n.as_str(), init, true),
                _ => return None,
            };
            (n, init, block_local, p.as_str(), cmp_rhs.as_ref())
        }
        [Stmt::ExprStmt(Expr::Seq(seq))] => {
            let [Expr::Assign(AssignTarget::Ident(n), init), Expr::Assign(AssignTarget::Ident(p), cmp_rhs)] =
                seq.as_slice()
            else {
                return None;
            };
            (
                n.as_str(),
                init.as_ref(),
                false,
                p.as_str(),
                cmp_rhs.as_ref(),
            )
        }
        _ => return None,
    };
    let Expr::Binary(else_op @ (BinOp::StrictEq | BinOp::StrictNe), e1, e2) = cmp_rhs else {
        return None;
    };
    Some((
        temp_name,
        init_expr,
        is_block_local,
        p_name,
        *else_op,
        e1.as_ref(),
        e2.as_ref(),
    ))
}

fn try_match_temp_strict_eq_if(
    stmt: &Stmt,
    local_names: &HashSet<String>,
    dead_temp_locals: Option<&HashSet<String>>,
) -> Option<Stmt> {
    let Stmt::If(cond, then_b, Some(else_b)) = stmt else {
        return None;
    };
    let Expr::Binary(cond_op @ (BinOp::StrictEq | BinOp::StrictNe), c1, c2) = cond else {
        return None;
    };
    if !is_pure_repeatable_eq_expr(c1) || !is_pure_repeatable_eq_expr(c2) {
        return None;
    }
    let check_arms =
        |bool_arm: &[Stmt], cmp_arm: &[Stmt], effective_cond_op: BinOp| -> Option<Stmt> {
            let [Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(p1), then_rhs))] = bool_arm else {
                return None;
            };
            let Expr::Bool(then_bool) = then_rhs.as_ref() else {
                return None;
            };
            let (temp_name, init_expr, is_block_local, p2, else_op, e1, e2) =
                extract_temp_cmp_arm(cmp_arm)?;
            if p1 != p2 || !local_names.contains(p1) || temp_name == p1 {
                return None;
            }
            if *then_bool != (effective_cond_op == else_op) {
                return None;
            }
            if expr_reads_ident(c1, temp_name) || expr_reads_ident(c2, temp_name) {
                return None;
            }
            let matches_temp_cmp = |other: &Expr| -> bool {
                (matches!(e1, Expr::Ident(id) if id == temp_name) && e2 == other)
                    || (matches!(e2, Expr::Ident(id) if id == temp_name) && e1 == other)
            };
            let operands_ok = (init_expr == c1.as_ref() && matches_temp_cmp(c2.as_ref()))
                || (init_expr == c2.as_ref() && matches_temp_cmp(c1.as_ref()));
            if !operands_ok {
                return None;
            }
            if !is_block_local {
                if !local_names.contains(temp_name) {
                    return None;
                }
                if let Some(dead) = dead_temp_locals {
                    if !dead.contains(temp_name) {
                        return None;
                    }
                }
            }
            Some(Stmt::ExprStmt(Expr::Assign(
                AssignTarget::Ident(p1.clone()),
                Box::new(Expr::Binary(else_op, c1.clone(), c2.clone())),
            )))
        };
    let flipped_cond = if *cond_op == BinOp::StrictEq {
        BinOp::StrictNe
    } else {
        BinOp::StrictEq
    };
    check_arms(then_b, else_b, *cond_op).or_else(|| check_arms(else_b, then_b, flipped_cond))
}

/// Folds `if (E1 === E2) { p = true; } else { n = E1; p = n === E2; }` (and `!==`/commuted/swapped
/// variants) into `p = E1 === E2;` when `E1`/`E2` are pure repeatable expressions and `n` is dead
/// outside that single comparison.
fn fold_duplicate_strict_eq_with_temp(body: &mut Vec<Stmt>, local_names: &HashSet<String>) -> bool {
    let mut has_cand = false;
    visit_local_blocks(body, |stmts| {
        if has_cand {
            return;
        }
        for stmt in stmts {
            if try_match_temp_strict_eq_if(stmt, local_names, None).is_some() {
                has_cand = true;
                return;
            }
        }
    });
    if !has_cand {
        return false;
    }

    let rw = scan_local_rw_usage(body, None);
    if rw.has_raw {
        return false;
    }
    let dead_temp_locals: HashSet<String> = rw
        .usage
        .into_iter()
        .filter(|(name, u)| {
            local_names.contains(name) && u.reads == 1 && !u.in_closure && !u.shadowed
        })
        .map(|(name, _)| name)
        .collect();

    let mut changed = false;
    visit_local_blocks_mut(body, false, |stmts| {
        for stmt in stmts.iter_mut() {
            if let Some(folded) =
                try_match_temp_strict_eq_if(stmt, local_names, Some(&dead_temp_locals))
            {
                *stmt = folded;
                changed = true;
            }
        }
    });
    changed
}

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
        let match_slot_obj =
            |entries: &[(String, Expr)], allow_len: bool| -> Option<(Option<FreshTaSource>, u32)> {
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
                                .insert((dst.to_owned(), k.clone()), len);
                        } else if self.expr_is_known_zero(v) {
                            self.known_zero_obj_field
                                .insert((dst.to_owned(), k.clone()));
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

fn visit_ident_reads_expr(expr: &Expr, mut f: impl FnMut(&str)) {
    struct ReadVisit<F>(F);
    impl<F: FnMut(&str)> Visit for ReadVisit<F> {
        fn visit_expr(&mut self, expr: &Expr) {
            match expr {
                Expr::Ident(id) => (self.0)(id),
                Expr::Assign(lhs, rhs) => {
                    jsast::walk_assign_target(self, lhs);
                    self.visit_expr(rhs);
                }
                Expr::CompoundAssign(_, lhs, rhs) => {
                    if let AssignTarget::Ident(id) = lhs {
                        (self.0)(id);
                    } else {
                        jsast::walk_assign_target(self, lhs);
                    }
                    self.visit_expr(rhs);
                }
                _ => jsast::walk_expr(self, expr),
            }
        }
    }
    ReadVisit(&mut f).visit_expr(expr);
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
fn elide_fresh_typed_array_zero_fill_loops(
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

fn is_array_buffer_is_view(expr: &Expr, target: &Expr) -> bool {
    let Expr::Call(callee, args) = expr else {
        return false;
    };
    matches!(
        (callee.as_ref(), args.as_slice()),
        (
            Expr::Member(obj, prop),
            [ArgOrElem::Value(arg)]
        ) if prop == "isView"
            && matches!(obj.as_ref(), Expr::Ident(id) if id == "ArrayBuffer")
            && arg == target
    )
}

fn is_typed_array_ctor_ident(expr: &Expr, local_names: &HashSet<String>) -> bool {
    matches!(
        expr,
        Expr::Ident(ctor)
            if TypedArrayKind::from_ctor_name(ctor).is_some() && !local_names.contains(ctor)
    )
}

fn is_buf_ctor_eq_typed_array(expr: &Expr, buf: &Expr, local_names: &HashSet<String>) -> bool {
    let Expr::Binary(BinOp::StrictEq, lhs, rhs) = expr else {
        return false;
    };
    let is_ctor_prop = |e: &Expr| matches!(e, Expr::Member(obj, prop) if prop == "constructor" && obj.as_ref() == buf);
    (is_ctor_prop(lhs) && is_typed_array_ctor_ident(rhs, local_names))
        || (is_ctor_prop(rhs) && is_typed_array_ctor_ident(lhs, local_names))
}

fn cond_proves_typed_array(cond: &Expr, buf: &Expr, local_names: &HashSet<String>) -> bool {
    let mut has_is_view = false;
    let mut has_ta_ctor = false;
    let mut stack = vec![cond];
    while let Some(cur) = stack.pop() {
        if let Expr::Binary(BinOp::And, lhs, rhs) = cur {
            stack.push(lhs);
            stack.push(rhs);
            continue;
        }
        if is_array_buffer_is_view(cur, buf) {
            has_is_view = true;
        } else if is_buf_ctor_eq_typed_array(cur, buf, local_names) {
            has_ta_ctor = true;
        }
        if has_is_view && has_ta_ctor {
            return true;
        }
    }
    false
}

fn slice_call_receiver(expr: &Expr) -> Option<&Expr> {
    let Expr::Call(callee, args) = expr else {
        return None;
    };
    if !args.is_empty() && args.len() != 2 {
        return None;
    }
    if let Expr::Member(recv, prop) = callee.as_ref() {
        if prop == "slice" {
            return Some(recv.as_ref());
        }
    }
    None
}

/// Matches `(k = __rt.read_array(...), ArrayBuffer.isView(k) ? k : new <TA>(k))` (when
/// `require_slice_on_view == false`) or `... ? k.slice() : new <TA>(k)` (when `true`).
fn is_coerced_pod_flat_read(
    expr: &Expr,
    local_names: &HashSet<String>,
    require_slice_on_view: bool,
) -> bool {
    let Expr::Seq(items) = expr else {
        return false;
    };
    let [Expr::Assign(AssignTarget::Ident(tmp), rhs), Expr::Cond(cond, then_e, else_e)] =
        items.as_slice()
    else {
        return false;
    };
    if !matches!(rt_shim_call(rhs), Some((ShimHelper::ReadArray, _))) {
        return false;
    }
    let tmp_expr = Expr::Ident(tmp.clone());
    if !is_array_buffer_is_view(cond, &tmp_expr) {
        return false;
    }
    let then_ok = if require_slice_on_view {
        zero_arg_slice_ident(then_e) == Some(tmp.as_str())
    } else {
        then_e.as_ref() == &tmp_expr
    };
    let else_ok = matches!(
        else_e.as_ref(),
        Expr::New(callee, args)
            if is_typed_array_ctor_ident(callee, local_names)
                && matches!(args.as_slice(), [ArgOrElem::Value(a)] if a == &tmp_expr)
    );
    then_ok && else_ok
}

/// Returns `true` iff the fallback branch of a guarded `PodFlat` window read is ALSO guaranteed
/// to return a fresh, detached, non-`undefined` TypedArray (failing closed on uncloned
/// `read_array` results that may alias a plain slot `{ $b, $o }`).
fn is_detached_pod_flat_cond_else(
    else_e: &Expr,
    then_buf: &Expr,
    local_names: &HashSet<String>,
) -> bool {
    if is_fresh_unaliased_array_alloc(else_e, local_names) {
        return true;
    }
    // `emit_pod_flat_slice`: `new <TA>(buf.slice(o, e))` matching the same `buf` as `then_e`.
    if let Expr::New(callee, args) = else_e {
        if is_typed_array_ctor_ident(callee, local_names) {
            if let [ArgOrElem::Value(arg0)] = args.as_slice() {
                if slice_call_receiver(arg0) == Some(then_buf) {
                    return true;
                }
            }
        }
    }
    // `deref_read_copy_pod_flat`: `(k = __rt.read_array(...), ArrayBuffer.isView(k) ? k : new <TA>(k)).slice()`.
    if let Expr::Call(callee, args) = else_e {
        if args.is_empty() {
            if let Expr::Member(recv, prop) = callee.as_ref() {
                if prop == "slice" && is_coerced_pod_flat_read(recv, local_names, false) {
                    return true;
                }
            }
        }
    }
    is_coerced_pod_flat_read(else_e, local_names, true)
}

fn is_fresh_unaliased_array_alloc(expr: &Expr, local_names: &HashSet<String>) -> bool {
    match expr {
        Expr::Array(_) => true,
        Expr::Seq(items) => items
            .last()
            .is_some_and(|last| is_fresh_unaliased_array_alloc(last, local_names)),
        Expr::New(callee, args) => {
            if !is_typed_array_ctor_ident(callee, local_names) {
                return false;
            }
            match args.as_slice() {
                [] => true,
                // Only accept guaranteed-numeric lengths, fresh array literals, or
                // `__rt.read_array(...)` (never an arbitrary expression that could be a shared
                // `ArrayBuffer`!).
                [ArgOrElem::Value(arg0)] => {
                    matches!(arg0, Expr::Array(_))
                        || exact_u32(arg0).is_some()
                        || is_guaranteed_int_expr(arg0)
                        || matches!(rt_shim_call(arg0), Some((ShimHelper::ReadArray, _)))
                }
                _ => false,
            }
        }
        Expr::Cond(cond, then_e, else_e) => slice_call_receiver(then_e).is_some_and(|buf| {
            cond_proves_typed_array(cond, buf, local_names)
                && is_detached_pod_flat_cond_else(else_e, buf, local_names)
        }),
        Expr::Call(callee, args) if args.is_empty() => matches!(
            callee.as_ref(),
            Expr::Member(recv, prop)
                if prop == "slice" && is_coerced_pod_flat_read(recv, local_names, false)
        ),
        _ => false,
    }
}

fn zero_arg_slice_ident(expr: &Expr) -> Option<&str> {
    if let Expr::Call(callee, args) = expr {
        if args.is_empty() {
            if let Expr::Member(obj, prop) = callee.as_ref() {
                if prop == "slice" {
                    if let Expr::Ident(id) = obj.as_ref() {
                        return Some(id.as_str());
                    }
                }
            }
        }
    }
    None
}

fn is_zero_arg_ident_slice(expr: &Expr, ident: &str) -> bool {
    zero_arg_slice_ident(expr) == Some(ident)
}

/// Matches the `MaybeUninit<PodFlat>` clone idiom `n !== void 0 ? n.slice() : void 0` (and
/// symmetric `void 0 !== n` / `n === void 0 ? void 0 : n.slice()` forms).
fn maybe_uninit_slice_ident(expr: &Expr) -> Option<&str> {
    let Expr::Cond(cond, then_e, else_e) = expr else {
        return None;
    };
    let Expr::Binary(op, lhs, rhs) = cond.as_ref() else {
        return None;
    };
    let cmp_ident = match (lhs.as_ref(), rhs.as_ref()) {
        (Expr::Ident(id), Expr::Undefined) | (Expr::Undefined, Expr::Ident(id)) => id.as_str(),
        _ => return None,
    };
    match op {
        BinOp::StrictNe | BinOp::Ne
            if matches!(else_e.as_ref(), Expr::Undefined)
                && zero_arg_slice_ident(then_e) == Some(cmp_ident) =>
        {
            Some(cmp_ident)
        }
        BinOp::StrictEq | BinOp::Eq
            if matches!(then_e.as_ref(), Expr::Undefined)
                && zero_arg_slice_ident(else_e) == Some(cmp_ident) =>
        {
            Some(cmp_ident)
        }
        _ => None,
    }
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

struct ObjFieldSource {
    obj: String,
    field: String,
    aliases: Vec<String>,
    total_field_reads: usize,
}

fn stmt_defines_fresh_alloc_local<'a>(
    stmt: &'a Stmt,
    candidates: &HashSet<String>,
    obj_sources: &BTreeMap<String, ObjFieldSource>,
    local_names: &HashSet<String>,
) -> Vec<&'a str> {
    let matches_rhs = |name: &str, rhs: &Expr| -> bool {
        if !candidates.contains(name) {
            return false;
        }
        if let Some(src) = obj_sources.get(name) {
            static_ident_prop_expr(rhs) == Some((src.obj.as_str(), src.field.as_str()))
        } else {
            is_fresh_unaliased_array_alloc(rhs, local_names)
        }
    };
    let mut out = Vec::new();
    match stmt {
        Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(name), rhs)) if matches_rhs(name, rhs) => {
            out.push(name.as_str());
        }
        Stmt::Let(name, Some(rhs)) | Stmt::Const(name, rhs) if matches_rhs(name, rhs) => {
            out.push(name.as_str());
        }
        Stmt::Lets(decls) => {
            for (name, init) in decls {
                if let Some(rhs) = init {
                    if matches_rhs(name, rhs) {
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
            if maybe_uninit_slice_ident(expr) == Some(self.target)
                || is_zero_arg_ident_slice(expr, self.target)
            {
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

/// Verifies globally that each identifier in `candidates` is strictly non-escaping (only indexed,
/// length-checked, `.fill`/`.set`-mutated, or 0-arg `.slice()`'d) and counts its `.slice()` calls
/// (including `n !== void 0 ? n.slice() : void 0`).
fn run_slice_escape_check(
    body: &[Stmt],
    candidates: &mut HashSet<String>,
) -> HashMap<String, usize> {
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
            if let Some(id) = maybe_uninit_slice_ident(expr) {
                if self.candidates.contains(id) {
                    *self.slice_calls.entry(id.to_owned()).or_default() += 1;
                    return;
                }
            }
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
        candidates,
        slice_calls: HashMap::new(),
    };
    check.visit_stmts(body);
    check.slice_calls
}

struct ObjFieldAuditResult {
    valid_objs: BTreeSet<String>,
    valid_fields: BTreeSet<(String, String)>,
    field_aliases: BTreeMap<(String, String), BTreeSet<String>>,
    field_reads: BTreeMap<(String, String), usize>,
}

fn audit_obj_field_sources(
    body: &[Stmt],
    valid_objs: BTreeSet<String>,
    valid_fields: BTreeSet<(String, String)>,
    local_names: &HashSet<String>,
    total_decls: &HashMap<String, usize>,
    usage: &HashMap<String, LocalRwUsage>,
) -> ObjFieldAuditResult {
    struct Audit<'a> {
        local_names: &'a HashSet<String>,
        total_decls: &'a HashMap<String, usize>,
        usage: &'a HashMap<String, LocalRwUsage>,
        valid_objs: BTreeSet<String>,
        valid_fields: BTreeSet<(String, String)>,
        field_aliases: BTreeMap<(String, String), BTreeSet<String>>,
        field_reads: BTreeMap<(String, String), usize>,
    }

    impl Audit<'_> {
        fn check_alias_def(&mut self, alias: &str, rhs: &Expr) {
            if let Some((g, field)) = static_ident_prop_expr(rhs) {
                let key = (g.to_owned(), field.to_owned());
                if self.valid_fields.contains(&key) {
                    let alias_ok = alias != g
                        && self.local_names.contains(alias)
                        && self.total_decls.get(alias).copied().unwrap_or(0) <= 1
                        && self
                            .usage
                            .get(alias)
                            .is_some_and(|u| u.writes == 1 && !u.in_closure && !u.shadowed);
                    if alias_ok {
                        *self.field_reads.entry(key.clone()).or_default() += 1;
                        self.field_aliases
                            .entry(key)
                            .or_default()
                            .insert(alias.to_owned());
                    } else {
                        self.valid_fields.remove(&key);
                    }
                    return;
                }
            }
            self.visit_expr(rhs);
        }
    }

    impl Visit for Audit<'_> {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            match stmt {
                Stmt::FunctionDecl { .. } => {}
                Stmt::Let(alias, Some(rhs)) | Stmt::Const(alias, rhs) => {
                    self.check_alias_def(alias, rhs);
                }
                Stmt::Lets(decls) => {
                    for (alias, init) in decls {
                        if let Some(rhs) = init {
                            self.check_alias_def(alias, rhs);
                        }
                    }
                }
                Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(alias), rhs)) => {
                    self.check_alias_def(alias, rhs);
                }
                Stmt::ExprStmt(Expr::Call(callee, args))
                    if matches!(
                        callee.as_ref(),
                        Expr::Member(obj, prop)
                            if (prop == "fill" || prop == "set")
                                && static_ident_prop_expr(obj).is_some_and(|(g, f)| {
                                    self.valid_fields.contains(&(g.to_owned(), f.to_owned()))
                                })
                    ) =>
                {
                    if let Expr::Member(obj, _) = callee.as_ref() {
                        if let Some((g, f)) = static_ident_prop_expr(obj) {
                            *self
                                .field_reads
                                .entry((g.to_owned(), f.to_owned()))
                                .or_default() += 1;
                        }
                    }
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
                AssignTarget::Index(base, idx)
                    if static_ident_prop_expr(base).is_some_and(|(g, f)| {
                        self.valid_fields.contains(&(g.to_owned(), f.to_owned()))
                    }) =>
                {
                    if let Some((g, f)) = static_ident_prop_expr(base) {
                        *self
                            .field_reads
                            .entry((g.to_owned(), f.to_owned()))
                            .or_default() += 1;
                    }
                    self.visit_expr(idx);
                }
                _ => {
                    if let Some((g, prop)) = static_ident_prop_target(target) {
                        if self.valid_objs.contains(g) {
                            self.valid_fields.remove(&(g.to_owned(), prop.to_owned()));
                            return;
                        }
                    }
                    jsast::walk_assign_target(self, target);
                }
            }
        }

        fn visit_expr(&mut self, expr: &Expr) {
            match expr {
                Expr::Arrow(..) => {}
                Expr::Call(callee, args) | Expr::New(callee, args) => {
                    if let Some((g, _)) = static_ident_prop_expr(callee) {
                        self.valid_objs.remove(g);
                    }
                    self.visit_expr(callee);
                    for a in args {
                        self.visit_expr(a.expr());
                    }
                }
                Expr::Assign(lhs, rhs) => {
                    self.visit_assign_target(lhs);
                    self.visit_expr(rhs);
                }
                Expr::CompoundAssign(_, lhs, rhs) => {
                    if let AssignTarget::Ident(id) = lhs {
                        self.valid_objs.remove(id);
                    } else {
                        self.visit_assign_target(lhs);
                    }
                    self.visit_expr(rhs);
                }
                Expr::Index(base, idx)
                    if static_ident_prop_expr(base).is_some_and(|(g, f)| {
                        self.valid_fields.contains(&(g.to_owned(), f.to_owned()))
                    }) =>
                {
                    if let Some((g, f)) = static_ident_prop_expr(base) {
                        *self
                            .field_reads
                            .entry((g.to_owned(), f.to_owned()))
                            .or_default() += 1;
                    }
                    self.visit_expr(idx);
                }
                Expr::Member(base, prop)
                    if (prop == "length" || prop == "byteLength")
                        && static_ident_prop_expr(base).is_some_and(|(g, f)| {
                            self.valid_fields.contains(&(g.to_owned(), f.to_owned()))
                        }) =>
                {
                    if let Some((g, f)) = static_ident_prop_expr(base) {
                        *self
                            .field_reads
                            .entry((g.to_owned(), f.to_owned()))
                            .or_default() += 1;
                    }
                }
                Expr::Member(..) | Expr::Index(..)
                    if static_ident_prop_expr(expr)
                        .is_some_and(|(g, _)| self.valid_objs.contains(g)) =>
                {
                    if let Some((g, prop)) = static_ident_prop_expr(expr) {
                        self.valid_fields.remove(&(g.to_owned(), prop.to_owned()));
                    }
                }
                Expr::Ident(id) => {
                    self.valid_objs.remove(id);
                }
                _ => jsast::walk_expr(self, expr),
            }
        }
    }

    let mut audit = Audit {
        local_names,
        total_decls,
        usage,
        valid_objs,
        valid_fields,
        field_aliases: BTreeMap::new(),
        field_reads: BTreeMap::new(),
    };
    audit.visit_stmts(body);
    ObjFieldAuditResult {
        valid_objs: audit.valid_objs,
        valid_fields: audit.valid_fields,
        field_aliases: audit.field_aliases,
        field_reads: audit.field_reads,
    }
}

fn collect_obj_field_slice_sources(
    body: &[Stmt],
    prop_slice_defs: &BTreeMap<String, (String, String)>,
    local_names: &HashSet<String>,
) -> Option<(
    BTreeMap<String, ObjFieldSource>,
    HashMap<String, LocalRwUsage>,
)> {
    let rw_all = scan_local_rw_usage(body, None);
    if rw_all.has_raw {
        return None;
    }

    let mut total_decls: HashMap<String, usize> = HashMap::new();
    let mut obj_fields_init: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let wanted_objs: BTreeSet<&str> = prop_slice_defs.values().map(|(g, _)| g.as_str()).collect();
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
        if !wanted_objs.contains(name) {
            return;
        }
        let Some(u) = rw_all.usage.get(name) else {
            return;
        };
        if u.writes != 1 || u.in_closure || u.shadowed {
            return;
        }
        let rhs = match kind {
            LocalWrite::Assign(e) | LocalWrite::LetInit(e) | LocalWrite::ConstInit(e) => e,
            _ => return,
        };
        if let Expr::Object(entries) = rhs {
            if is_valid_plain_obj_lit(entries) {
                let mut fresh_fields = BTreeSet::new();
                for (k, v) in entries {
                    if is_fresh_unaliased_array_alloc(v, local_names) {
                        fresh_fields.insert(k.clone());
                    }
                }
                obj_fields_init.insert(name.to_owned(), fresh_fields);
            }
        }
    });

    let mut valid_fields: BTreeSet<(String, String)> = BTreeSet::new();
    let mut valid_objs: BTreeSet<String> = BTreeSet::new();
    for (g, field) in prop_slice_defs.values() {
        if total_decls.get(g).copied() == Some(1)
            && obj_fields_init.get(g).is_some_and(|fs| fs.contains(field))
        {
            valid_objs.insert(g.clone());
            valid_fields.insert((g.clone(), field.clone()));
        }
    }
    if valid_fields.is_empty() {
        return None;
    }

    let audit = audit_obj_field_sources(
        body,
        valid_objs,
        valid_fields,
        local_names,
        &total_decls,
        &rw_all.usage,
    );

    let mut alias_pool: HashSet<String> = HashSet::new();
    for (key, aliases) in &audit.field_aliases {
        if audit.valid_objs.contains(&key.0) && audit.valid_fields.contains(key) {
            alias_pool.extend(aliases.iter().cloned());
        }
    }
    if alias_pool.is_empty() {
        return None;
    }
    let slice_calls = run_slice_escape_check(body, &mut alias_pool);

    let mut sources: BTreeMap<String, ObjFieldSource> = BTreeMap::new();
    for (cand, key) in prop_slice_defs {
        if !audit.valid_objs.contains(&key.0) || !audit.valid_fields.contains(key) {
            continue;
        }
        if !alias_pool.contains(cand) || slice_calls.get(cand).copied() != Some(1) {
            continue;
        }
        let Some(all_aliases) = audit.field_aliases.get(key) else {
            continue;
        };
        let mut sibling_aliases = Vec::new();
        let mut all_siblings_ok = true;
        for alias in all_aliases {
            if alias == cand {
                continue;
            }
            if !alias_pool.contains(alias) || slice_calls.get(alias).copied().unwrap_or(0) != 0 {
                all_siblings_ok = false;
                break;
            }
            sibling_aliases.push(alias.clone());
        }
        if all_siblings_ok {
            sources.insert(
                cand.clone(),
                ObjFieldSource {
                    obj: key.0.clone(),
                    field: key.1.clone(),
                    aliases: sibling_aliases,
                    total_field_reads: audit.field_reads.get(key).copied().unwrap_or(0),
                },
            );
        }
    }
    if sources.is_empty() {
        None
    } else {
        Some((sources, rw_all.usage))
    }
}

fn count_static_prop_reads_stmts(stmts: &[Stmt], obj: &str, field: &str) -> usize {
    struct Counter<'a> {
        obj: &'a str,
        field: &'a str,
        count: usize,
    }
    impl Visit for Counter<'_> {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            if !matches!(stmt, Stmt::FunctionDecl { .. }) {
                jsast::walk_stmt(self, stmt);
            }
        }
        fn visit_expr(&mut self, expr: &Expr) {
            if matches!(expr, Expr::Arrow(..)) {
                return;
            }
            if static_ident_prop_expr(expr) == Some((self.obj, self.field)) {
                self.count += 1;
                return;
            }
            jsast::walk_expr(self, expr);
        }
    }
    let mut c = Counter {
        obj,
        field,
        count: 0,
    };
    c.visit_stmts(stmts);
    c.count
}

fn stmt_defines_obj_field_alias(stmt: &Stmt, alias: &str, obj: &str, field: &str) -> bool {
    match stmt {
        Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(name), rhs))
            if name == alias && static_ident_prop_expr(rhs) == Some((obj, field)) =>
        {
            true
        }
        Stmt::Let(name, Some(rhs)) | Stmt::Const(name, rhs)
            if name == alias && static_ident_prop_expr(rhs) == Some((obj, field)) =>
        {
            true
        }
        Stmt::Lets(decls) => decls.iter().any(|(name, init)| {
            name == alias
                && init
                    .as_ref()
                    .is_some_and(|rhs| static_ident_prop_expr(rhs) == Some((obj, field)))
        }),
        _ => false,
    }
}

fn verify_obj_field_source_dead_before_slice(
    stmts: &[Stmt],
    n_def_i: usize,
    slice_j: usize,
    src: &ObjFieldSource,
    usage: &HashMap<String, LocalRwUsage>,
) -> bool {
    let Some(g_def_i) =
        (0..n_def_i).find(|&i| !extract_obj_lit_defs(&stmts[i], |name| name == src.obj).is_empty())
    else {
        return false;
    };
    let mut g_reads_in_def = 0usize;
    visit_ident_reads_stmt(&stmts[g_def_i], |id| {
        if id == src.obj {
            g_reads_in_def += 1;
        }
    });
    if g_reads_in_def != 0 {
        return false;
    }

    let field_reads_in_range =
        count_static_prop_reads_stmts(&stmts[g_def_i + 1..slice_j], &src.obj, &src.field);
    if field_reads_in_range != src.total_field_reads {
        return false;
    }

    for alias in &src.aliases {
        let Some(a_def_i) = ((g_def_i + 1)..slice_j)
            .find(|&i| stmt_defines_obj_field_alias(&stmts[i], alias, &src.obj, &src.field))
        else {
            return false;
        };
        let mut reads_in_def = 0usize;
        visit_ident_reads_stmt(&stmts[a_def_i], |id| {
            if id == alias {
                reads_in_def += 1;
            }
        });
        if reads_in_def != 0 {
            return false;
        }
        let mut reads_in_range = 0usize;
        for s in &stmts[a_def_i + 1..slice_j] {
            visit_ident_reads_stmt(s, |id| {
                if id == alias {
                    reads_in_range += 1;
                }
            });
        }
        let total_alias_reads = usage.get(alias).map_or(0, |u| u.reads);
        if reads_in_range != total_alias_reads {
            return false;
        }
    }
    true
}

/// Elides 0-arg `.slice()` calls (and `n !== void 0 ? n.slice() : void 0`) on freshly allocated or
/// detached local TypedArrays / Array literals — including non-escaping local object literal fields
/// (`g = { array: new Uint8Array(N) }; ... n = g.array; p = n.slice();`) — whenever the source and
/// all its aliases never escape and have no reads or writes at or after `.slice()`.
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
            if let Some(id) = zero_arg_slice_ident(expr) {
                if self.local_names.contains(id) && !self.sliced.contains(id) {
                    self.sliced.insert(id.to_owned());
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

    let mut direct_candidates: HashSet<String> = HashSet::new();
    let mut prop_slice_defs: BTreeMap<String, (String, String)> = BTreeMap::new();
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
            direct_candidates.insert(name.to_owned());
        } else if let Some((g, field)) = static_ident_prop_expr(rhs) {
            if g != name && local_names.contains(g) {
                prop_slice_defs.insert(name.to_owned(), (g.to_owned(), field.to_owned()));
            }
        }
    });
    direct_candidates.retain(|n| total_decls.get(n).copied().unwrap_or(0) <= 1);
    prop_slice_defs.retain(|n, _| total_decls.get(n).copied().unwrap_or(0) <= 1);

    let (obj_sources, all_usage) = if prop_slice_defs.is_empty() {
        (BTreeMap::new(), None)
    } else {
        match collect_obj_field_slice_sources(body, &prop_slice_defs, local_names) {
            Some((srcs, usage)) => (srcs, Some(usage)),
            None => (BTreeMap::new(), None),
        }
    };

    if !direct_candidates.is_empty() {
        let slice_calls = run_slice_escape_check(body, &mut direct_candidates);
        direct_candidates.retain(|name| slice_calls.get(name).copied() == Some(1));
    }

    let mut candidates = direct_candidates;
    candidates.extend(obj_sources.keys().cloned());
    if candidates.is_empty() {
        return false;
    }

    let usage_map = all_usage.as_ref().unwrap_or(&rw.usage);
    let mut changed = false;
    visit_local_blocks_mut(body, false, |stmts| {
        changed |= elide_dead_source_slices_in_block(
            stmts,
            &candidates,
            &obj_sources,
            local_names,
            usage_map,
        );
    });
    changed
}

fn elide_dead_source_slices_in_block(
    stmts: &mut [Stmt],
    candidates: &HashSet<String>,
    obj_sources: &BTreeMap<String, ObjFieldSource>,
    local_names: &HashSet<String>,
    usage: &HashMap<String, LocalRwUsage>,
) -> bool {
    struct SliceTrack {
        name: String,
        def_idx: usize,
        reads_in_def: usize,
        reads_between: usize,
        slice_j: Option<usize>,
        reads_in_slice: usize,
        slice_expected_reads: u8,
    }
    let mut tracks: Vec<SliceTrack> = Vec::new();
    let mut def_id: HashMap<String, usize> = HashMap::new();
    for (i, stmt) in stmts.iter().enumerate() {
        for name in stmt_defines_fresh_alloc_local(stmt, candidates, obj_sources, local_names) {
            if !def_id.contains_key(name) {
                let id = tracks.len();
                def_id.insert(name.to_owned(), id);
                tracks.push(SliceTrack {
                    name: name.to_owned(),
                    def_idx: i,
                    reads_in_def: 0,
                    reads_between: 0,
                    slice_j: None,
                    reads_in_slice: 0,
                    slice_expected_reads: 0,
                });
            }
        }
    }
    if tracks.is_empty() {
        return false;
    }
    let mut stmt_reads = vec![0usize; tracks.len()];
    let mut stmt_slice_reads = vec![0u8; tracks.len()];
    let mut touched: Vec<usize> = Vec::new();
    for (j, stmt) in stmts.iter().enumerate() {
        let flat = is_flat_non_looping_stmt(stmt);
        struct StmtScan<'a> {
            def_id: &'a HashMap<String, usize>,
            flat: bool,
            in_closure: bool,
            stmt_reads: &'a mut [usize],
            stmt_slice_reads: &'a mut [u8],
            touched: &'a mut Vec<usize>,
        }
        impl StmtScan<'_> {
            fn mark_read(&mut self, name: &str) {
                if let Some(&id) = self.def_id.get(name) {
                    if self.stmt_reads[id] == 0 && self.stmt_slice_reads[id] == 0 {
                        self.touched.push(id);
                    }
                    self.stmt_reads[id] += 1;
                }
            }
        }
        impl Visit for StmtScan<'_> {
            fn visit_stmt(&mut self, s: &Stmt) {
                if matches!(s, Stmt::FunctionDecl { .. }) {
                    let prev = self.in_closure;
                    self.in_closure = true;
                    jsast::walk_stmt(self, s);
                    self.in_closure = prev;
                } else {
                    jsast::walk_stmt(self, s);
                }
            }
            fn visit_expr(&mut self, expr: &Expr) {
                if self.flat && !self.in_closure {
                    if let Some(name) = maybe_uninit_slice_ident(expr) {
                        if let Some(&id) = self.def_id.get(name) {
                            if self.stmt_reads[id] == 0 && self.stmt_slice_reads[id] == 0 {
                                self.touched.push(id);
                            }
                            self.stmt_slice_reads[id] = 2;
                            self.stmt_reads[id] += 2;
                            return;
                        }
                    }
                    if let Some(name) = zero_arg_slice_ident(expr) {
                        if let Some(&id) = self.def_id.get(name) {
                            if self.stmt_reads[id] == 0 && self.stmt_slice_reads[id] == 0 {
                                self.touched.push(id);
                            }
                            self.stmt_slice_reads[id] = 1;
                        }
                    }
                }
                match expr {
                    Expr::Arrow(..) => {
                        let prev = self.in_closure;
                        self.in_closure = true;
                        jsast::walk_expr(self, expr);
                        self.in_closure = prev;
                    }
                    Expr::Ident(id) => self.mark_read(id),
                    Expr::Assign(lhs, rhs) => {
                        jsast::walk_assign_target(self, lhs);
                        self.visit_expr(rhs);
                    }
                    Expr::CompoundAssign(_, lhs, rhs) => {
                        if let AssignTarget::Ident(id) = lhs {
                            self.mark_read(id);
                        } else {
                            jsast::walk_assign_target(self, lhs);
                        }
                        self.visit_expr(rhs);
                    }
                    _ => jsast::walk_expr(self, expr),
                }
            }
        }
        StmtScan {
            def_id: &def_id,
            flat,
            in_closure: false,
            stmt_reads: &mut stmt_reads,
            stmt_slice_reads: &mut stmt_slice_reads,
            touched: &mut touched,
        }
        .visit_stmt(stmt);
        for id in touched.drain(..) {
            let reads = stmt_reads[id];
            let slice_expected = stmt_slice_reads[id];
            stmt_reads[id] = 0;
            stmt_slice_reads[id] = 0;
            let tr = &mut tracks[id];
            if j == tr.def_idx {
                tr.reads_in_def += reads;
            } else if j > tr.def_idx && tr.slice_j.is_none() {
                if slice_expected > 0 {
                    tr.slice_j = Some(j);
                    tr.reads_in_slice = reads;
                    tr.slice_expected_reads = slice_expected;
                } else {
                    tr.reads_between += reads;
                }
            }
        }
    }
    let mut changed = false;
    for tr in tracks {
        let expected = usize::from(tr.slice_expected_reads);
        let total_reads = usage[&tr.name].reads;
        if expected > 0
            && tr.reads_in_def == 0
            && tr.reads_in_slice == expected
            && tr.reads_between + expected == total_reads
        {
            if let Some(slice_j) = tr.slice_j {
                let obj_ok = obj_sources.get(&tr.name).is_none_or(|src| {
                    verify_obj_field_source_dead_before_slice(
                        stmts, tr.def_idx, slice_j, src, usage,
                    )
                });
                if obj_ok && replace_ident_slice_in_stmt(&mut stmts[slice_j], &tr.name) {
                    changed = true;
                }
            }
        }
    }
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
    use mires_jsast::jsast::TryVisit;
    use std::ops::ControlFlow;
    struct Finder;
    impl TryVisit for Finder {
        type Break = ();
        fn visit_stmt(&mut self, stmt: &Stmt) -> ControlFlow<()> {
            if matches!(stmt, Stmt::FunctionDecl { .. }) {
                return ControlFlow::Break(());
            }
            jsast::try_walk_stmt(self, stmt)
        }
        fn visit_expr(&mut self, expr: &Expr) -> ControlFlow<()> {
            if matches!(expr, Expr::Arrow(..)) {
                return ControlFlow::Break(());
            }
            jsast::try_walk_expr(self, expr)
        }
    }
    Finder.visit_stmts(stmts).is_break()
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
pub(super) fn cleanup_dead_local_assigns(
    body: &mut Vec<Stmt>,
    local_names: &HashSet<String>,
) -> bool {
    if !stmts_have_any_loop(body) {
        return false;
    }
    let mut changed = false;
    // Round 1-2: drop unread pure local assignments inside loops (including inside `Expr::Seq`).
    for _ in 0..2 {
        let unread_locals = collect_unread_in_loop_pure_assigns(body, local_names);
        if unread_locals.is_empty() {
            break;
        }
        let mut removed_any = false;
        visit_in_loop_blocks_mut(body, false, &mut |stmts| {
            let mut write_idx = 0usize;
            for read_idx in 0..stmts.len() {
                let mut drop_stmt = false;
                match &mut stmts[read_idx] {
                    Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(name), rhs)) => {
                        if unread_locals.contains(name) && is_trivially_pure_rhs(rhs) {
                            drop_stmt = true;
                            removed_any = true;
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
                                drop_stmt = true;
                            } else if arms.len() == 1 {
                                let sole = arms.pop().expect("single arm");
                                stmts[read_idx] = Stmt::ExprStmt(sole);
                            }
                        }
                    }
                    _ => {}
                }
                if !drop_stmt {
                    if write_idx != read_idx {
                        stmts.swap(write_idx, read_idx);
                    }
                    write_idx += 1;
                }
            }
            stmts.truncate(write_idx);
        });
        if !removed_any {
            break;
        }
        changed = true;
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
        return changed;
    }
    let rw = scan_local_rw_usage(body, Some(&copy_candidates));
    if rw.has_raw {
        return changed;
    }
    visit_in_loop_blocks_mut(body, false, &mut |stmts| {
        let n = stmts.len();
        if n < 2 {
            return;
        }
        // Pre-scan `stmts[..n - 1]` to index candidate copy destinations and sources in this block.
        let mut cand_id: HashMap<String, usize> = HashMap::new();
        let mut def_idx: Vec<usize> = Vec::new();
        let mut total_reads_vec: Vec<usize> = Vec::new();
        let mut block_srcs: HashSet<String> = HashSet::new();
        for (i, stmt) in stmts[..n - 1].iter().enumerate() {
            if let Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(dst), rhs)) = stmt {
                if let Expr::Ident(src) = rhs.as_ref() {
                    if dst != src
                        && local_names.contains(dst)
                        && local_names.contains(src)
                        && !cand_id.contains_key(dst)
                    {
                        if let Some(u) = rw.usage.get(dst) {
                            if u.writes == 1 && !u.in_closure && !u.shadowed {
                                let id = def_idx.len();
                                cand_id.insert(dst.clone(), id);
                                def_idx.push(i);
                                total_reads_vec.push(u.reads);
                                block_srcs.insert(src.clone());
                            }
                        }
                    }
                }
            }
        }
        if cand_id.is_empty() {
            return;
        }

        // Pass 1 (linear scan `0..n`): compute closure prefix sums, per-candidate trailing read
        // counts + `last_read_excl`, and sorted per-source write positions in this block.
        let mut has_closure_prefix = Vec::with_capacity(n + 1);
        has_closure_prefix.push(0usize);
        let mut reads_after = vec![0usize; def_idx.len()];
        let mut last_read_excl: Vec<usize> = def_idx.iter().map(|&i| i + 1).collect();
        let mut write_positions: HashMap<String, Vec<usize>> = HashMap::new();
        for (j, stmt) in stmts.iter().enumerate() {
            let has_cl = stmts_have_nested_closure(std::slice::from_ref(stmt));
            has_closure_prefix.push(has_closure_prefix[j] + usize::from(has_cl));
            visit_ident_reads_stmt(stmt, |name| {
                if let Some(&id) = cand_id.get(name) {
                    if j > def_idx[id] {
                        reads_after[id] += 1;
                        last_read_excl[id] = j + 1;
                    }
                }
            });
            visit_local_writes_stmts(std::slice::from_ref(stmt), |name, _kind, ctx| {
                if ctx.scope.targets_outer() && block_srcs.contains(name) {
                    let entry = write_positions.entry(name.to_owned()).or_default();
                    if entry.last().copied() != Some(j) {
                        entry.push(j);
                    }
                }
            });
        }

        // Pass 2 (linear forward scan + in-place compaction): apply active copy substitutions
        // (resolving chains like `b = a; c = b;` so `c` checks `a`'s write window) and expire
        // each copy at its `last_read_excl`.
        let mut active_subst: HashMap<String, Expr> = HashMap::new();
        let mut expire_at: Vec<Vec<String>> = vec![Vec::new(); n + 1];
        let mut write_idx = 0usize;
        for read_idx in 0..n {
            for expired in std::mem::take(&mut expire_at[read_idx]) {
                active_subst.remove(&expired);
            }
            apply_active_subst_stmt(&mut stmts[read_idx], &active_subst);
            let mut drop_stmt = false;
            if read_idx + 1 < n {
                if let Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(dst), rhs)) =
                    &stmts[read_idx]
                {
                    if let Expr::Ident(src) = rhs.as_ref() {
                        if let Some(&id) = cand_id.get(dst.as_str()) {
                            if def_idx[id] == read_idx && dst != src {
                                let total_reads = total_reads_vec[id];
                                if total_reads == 0 {
                                    drop_stmt = true;
                                    changed = true;
                                } else {
                                    let end = last_read_excl[id];
                                    let no_closure =
                                        has_closure_prefix[end] == has_closure_prefix[read_idx + 1];
                                    let src_written =
                                        write_positions.get(src.as_str()).is_some_and(|pos| {
                                            let k = pos.partition_point(|&p| p <= read_idx);
                                            k < pos.len() && pos[k] < end
                                        });
                                    if reads_after[id] == total_reads && no_closure && !src_written
                                    {
                                        active_subst.insert(dst.clone(), Expr::Ident(src.clone()));
                                        expire_at[end].push(dst.clone());
                                        drop_stmt = true;
                                        changed = true;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            if !drop_stmt {
                if write_idx != read_idx {
                    stmts.swap(write_idx, read_idx);
                }
                write_idx += 1;
            }
        }
        stmts.truncate(write_idx);
    });
    changed
}

// =============================================================================================
// Full-buffer `raw_array_to_ref` subarray elision & inline `$w` unwindow fast path
// =============================================================================================

fn is_pure_slot_member_chain(mut expr: &Expr) -> bool {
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
                    && is_pure_slot_member_chain(obj)
        )
}

fn is_typed_array_ctor_name(name: &str) -> bool {
    matches!(
        name,
        "Uint8Array"
            | "Int8Array"
            | "Uint16Array"
            | "Int16Array"
            | "Uint32Array"
            | "Int32Array"
            | "Float32Array"
            | "Float64Array"
            | "Uint8ClampedArray"
            | "BigInt64Array"
            | "BigUint64Array"
    )
}

fn subarray_end_matches(end: &Expr, off: &Expr, len: u32) -> bool {
    let len_f = f64::from(len);
    matches!(
        end,
        Expr::Binary(BinOp::Add, l, r)
            if (l.as_ref() == off && matches!(r.as_ref(), Expr::Num(n) if *n == len_f))
                || (r.as_ref() == off && matches!(l.as_ref(), Expr::Num(n) if *n == len_f))
    ) || exact_u32(off)
        .zip(exact_u32(end))
        .is_some_and(|(o, e)| u64::from(o) + u64::from(len) == u64::from(e))
}

fn collect_and_conjuncts<'a>(expr: &'a Expr, out: &mut Vec<&'a Expr>) {
    if let Expr::Binary(BinOp::And, l, r) = expr {
        collect_and_conjuncts(l, out);
        collect_and_conjuncts(r, out);
    } else {
        out.push(expr);
    }
}

struct GuardedSubarrayParts<'a> {
    prefix: &'a [Expr],
    cond: &'a Expr,
    buf: &'a Expr,
    off: &'a Expr,
    len: u32,
    fb: &'a Expr,
    /// When `off` is an `Ident` unconditionally assigned inside a top-level `&&` conjunct of
    /// `cond` (e.g. `($t0 = p.$o + c * p.$w) >= 0`), holds that identifier name.
    cond_assigned_off: Option<&'a str>,
}

fn match_subarray_then(then_e: &Expr, len: u32) -> Option<(&Expr, &Expr)> {
    let sub_call = match then_e {
        Expr::Call(..) => then_e,
        // Also accept the already-wrapped `off === 0 && buf.length === N ? buf : buf.subarray(...)`.
        Expr::Cond(_, _, else_arm) => else_arm.as_ref(),
        _ => return None,
    };
    let Expr::Call(callee, sub_args) = sub_call else {
        return None;
    };
    let [ArgOrElem::Value(off_expr), ArgOrElem::Value(end_expr)] = sub_args.as_slice() else {
        return None;
    };
    let Expr::Member(buf_expr, prop) = callee.as_ref() else {
        return None;
    };
    if prop == "subarray"
        && subarray_end_matches(end_expr, off_expr, len)
        && is_pure_slot_atom(buf_expr)
        && is_pure_slot_atom(off_expr)
    {
        Some((buf_expr.as_ref(), off_expr))
    } else {
        None
    }
}

fn cond_proves_bounded_typed_array_subarray<'a>(
    cond: &'a Expr,
    buf: &Expr,
    off: &'a Expr,
    len: u32,
) -> Option<Option<&'a str>> {
    let mut conjuncts = Vec::new();
    collect_and_conjuncts(cond, &mut conjuncts);

    let mut has_is_view = false;
    let mut has_ta_ctor = false;
    let mut has_nonneg_off = exact_u32(off).is_some();
    let mut has_upper_bound = false;
    let mut cond_assigned_off: Option<&'a str> = None;

    for c in conjuncts {
        match c {
            Expr::Call(callee, args) => {
                if let (Expr::Member(obj, prop), [ArgOrElem::Value(arg0)]) =
                    (callee.as_ref(), args.as_slice())
                {
                    if prop == "isView"
                        && matches!(obj.as_ref(), Expr::Ident(id) if id == "ArrayBuffer")
                        && arg0 == buf
                    {
                        has_is_view = true;
                    }
                }
            }
            Expr::Binary(BinOp::StrictEq, l, r) => {
                let is_ctor_eq = |lhs: &Expr, rhs: &Expr| {
                    matches!(lhs, Expr::Member(obj, prop) if prop == "constructor" && obj.as_ref() == buf)
                        && matches!(rhs, Expr::Ident(id) if is_typed_array_ctor_name(id))
                };
                if is_ctor_eq(l, r) || is_ctor_eq(r, l) {
                    has_ta_ctor = true;
                }
            }
            Expr::Binary(BinOp::Ge, l, r) if matches!(r.as_ref(), Expr::Num(n) if *n == 0.0) => {
                if l.as_ref() == off {
                    has_nonneg_off = true;
                } else if let (
                    Expr::Assign(AssignTarget::Ident(assigned), _),
                    Expr::Ident(off_id),
                ) = (l.as_ref(), off)
                {
                    if assigned == off_id {
                        has_nonneg_off = true;
                        cond_assigned_off = Some(assigned.as_str());
                    }
                }
            }
            Expr::Binary(BinOp::Le, l, r) => {
                if matches!(l.as_ref(), Expr::Num(n) if *n == 0.0) && r.as_ref() == off {
                    has_nonneg_off = true;
                }
                if subarray_end_matches(l, off, len)
                    && matches!(r.as_ref(), Expr::Member(obj, prop) if prop == "length" && obj.as_ref() == buf)
                {
                    has_upper_bound = true;
                }
            }
            Expr::Binary(BinOp::Ge, l, r)
                if subarray_end_matches(r, off, len)
                    && matches!(l.as_ref(), Expr::Member(obj, prop) if prop == "length" && obj.as_ref() == buf) =>
            {
                has_upper_bound = true;
            }
            _ => {}
        }
    }

    if has_is_view && has_ta_ctor && has_nonneg_off && has_upper_bound {
        Some(cond_assigned_off)
    } else {
        None
    }
}

fn match_guarded_raw_array_subarray(expr: &Expr) -> Option<GuardedSubarrayParts<'_>> {
    let (prefix, tail) = match expr {
        Expr::Seq(items) if !items.is_empty() => (&items[..items.len() - 1], items.last()?),
        other => (&[][..], other),
    };
    let Expr::Cond(cond, then_e, else_e) = tail else {
        return None;
    };
    let (ShimHelper::ArrayRef, fb_args) = rt_shim_call(else_e)? else {
        return None;
    };
    let ArgOrElem::Value(len_expr) = fb_args.get(1)? else {
        return None;
    };
    let len = exact_u32(len_expr)?;
    if len == 0 {
        return None;
    }
    let (buf, off) = match_subarray_then(then_e, len)?;
    let cond_assigned_off = cond_proves_bounded_typed_array_subarray(cond, buf, off, len)?;
    Some(GuardedSubarrayParts {
        prefix,
        cond,
        buf,
        off,
        len,
        fb: else_e,
        cond_assigned_off,
    })
}

fn offset_plus_const(off: Expr, k: u32) -> Expr {
    if k == 0 {
        off
    } else if let Some(o) = exact_u32(&off) {
        jsast::num((u64::from(o) + u64::from(k)) as f64)
    } else {
        jsast::binary(BinOp::Add, off, jsast::num(f64::from(k)))
    }
}

fn collect_declared_and_all_idents(body: &[Stmt]) -> (HashSet<String>, HashSet<String>) {
    struct Scan {
        declared: HashSet<String>,
        all: HashSet<String>,
        in_nested_fn: bool,
    }
    impl Visit for Scan {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            match stmt {
                Stmt::Let(n, init) => {
                    self.all.insert(n.clone());
                    if !self.in_nested_fn {
                        self.declared.insert(n.clone());
                    }
                    if let Some(e) = init {
                        self.visit_expr(e);
                    }
                }
                Stmt::Lets(decls) => {
                    for (n, init) in decls {
                        self.all.insert(n.clone());
                        if !self.in_nested_fn {
                            self.declared.insert(n.clone());
                        }
                        if let Some(e) = init {
                            self.visit_expr(e);
                        }
                    }
                }
                Stmt::Const(n, init) => {
                    self.all.insert(n.clone());
                    self.visit_expr(init);
                }
                Stmt::TryCatch {
                    body,
                    binding,
                    handler,
                } => {
                    self.all.insert(binding.clone());
                    self.visit_stmts(body);
                    self.visit_stmts(handler);
                }
                Stmt::FunctionDecl { name, params, body } => {
                    self.all.insert(name.clone());
                    for p in params {
                        self.all.insert(p.clone());
                    }
                    let prev = self.in_nested_fn;
                    self.in_nested_fn = true;
                    self.visit_stmts(body);
                    self.in_nested_fn = prev;
                }
                _ => jsast::walk_stmt(self, stmt),
            }
        }
        fn visit_expr(&mut self, expr: &Expr) {
            match expr {
                Expr::Ident(n) => {
                    self.all.insert(n.clone());
                }
                Expr::Arrow(params, body) => {
                    for p in params {
                        self.all.insert(p.clone());
                    }
                    let prev = self.in_nested_fn;
                    self.in_nested_fn = true;
                    match body {
                        ArrowBody::Expr(e) => self.visit_expr(e),
                        ArrowBody::Block(b) => self.visit_stmts(b),
                    }
                    self.in_nested_fn = prev;
                }
                _ => jsast::walk_expr(self, expr),
            }
        }
        fn visit_assign_target(&mut self, target: &AssignTarget) {
            if let AssignTarget::Ident(n) = target {
                self.all.insert(n.clone());
            }
            jsast::walk_assign_target(self, target);
        }
    }
    let mut scan = Scan {
        declared: HashSet::new(),
        all: HashSet::new(),
        in_nested_fn: false,
    };
    scan.visit_stmts(body);
    (scan.declared, scan.all)
}

/// Checks that every reference to `name` in `stmts` is strictly a read-only, non-callee
/// `Expr::Index(Ident(name), const_k)` with `0 <= const_k < len`, and counts those reads.
fn count_strict_const_index_reads(stmts: &[Stmt], name: &str, len: u32) -> Option<usize> {
    struct Checker<'a> {
        name: &'a str,
        len: u32,
        count: usize,
        ok: bool,
    }
    impl Visit for Checker<'_> {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            if !self.ok || matches!(stmt, Stmt::FunctionDecl { .. }) {
                return;
            }
            jsast::walk_stmt(self, stmt);
        }
        fn visit_assign_target(&mut self, target: &AssignTarget) {
            if !self.ok {
                return;
            }
            match target {
                AssignTarget::Ident(id) if id == self.name => {
                    self.ok = false;
                }
                AssignTarget::Index(obj, key) => {
                    if matches!(obj.as_ref(), Expr::Ident(id) if id == self.name) {
                        self.ok = false;
                        return;
                    }
                    self.visit_expr(obj);
                    self.visit_expr(key);
                }
                AssignTarget::Member(obj, _) => {
                    if matches!(obj.as_ref(), Expr::Ident(id) if id == self.name) {
                        self.ok = false;
                        return;
                    }
                    self.visit_expr(obj);
                }
                AssignTarget::Ident(_) => {}
            }
        }
        fn visit_expr(&mut self, expr: &Expr) {
            if !self.ok || matches!(expr, Expr::Arrow(..)) {
                return;
            }
            match expr {
                Expr::Ident(id) if id == self.name => {
                    self.ok = false;
                }
                Expr::Call(callee, args) | Expr::New(callee, args) => {
                    // Reject `n[0]()` because method calls bind `this = n`.
                    if matches!(
                        callee.as_ref(),
                        Expr::Index(obj, _) if matches!(obj.as_ref(), Expr::Ident(id) if id == self.name)
                    ) {
                        self.ok = false;
                        return;
                    }
                    self.visit_expr(callee);
                    for arg in args {
                        self.visit_expr(arg.expr());
                    }
                }
                Expr::Index(obj, key) => {
                    if matches!(obj.as_ref(), Expr::Ident(id) if id == self.name) {
                        if exact_u32(key).is_some_and(|k| k < self.len) {
                            self.count += 1;
                        } else {
                            self.ok = false;
                        }
                        return;
                    }
                    self.visit_expr(obj);
                    self.visit_expr(key);
                }
                _ => jsast::walk_expr(self, expr),
            }
        }
    }
    let mut checker = Checker {
        name,
        len,
        count: 0,
        ok: true,
    };
    checker.visit_stmts(stmts);
    checker.ok.then_some(checker.count)
}

fn rewrite_const_index_reads(stmts: &mut [Stmt], name: &str, off_ident: &str) {
    struct Rewriter<'a> {
        name: &'a str,
        off_ident: &'a str,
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
            if let Expr::Index(obj, key) = expr {
                if matches!(obj.as_ref(), Expr::Ident(id) if id == self.name) {
                    if let Some(k) = exact_u32(key) {
                        **key = offset_plus_const(jsast::id(self.off_ident), k);
                        return;
                    }
                }
            }
            jsast::walk_expr_mut(self, expr);
        }
    }
    Rewriter { name, off_ident }.visit_stmts_mut(stmts);
}

fn count_reads_of_ident_in_stmt(stmt: &Stmt, target: &str) -> usize {
    let mut n = 0usize;
    visit_ident_reads_stmt(stmt, |id| {
        if id == target {
            n += 1;
        }
    });
    n
}

fn prefix_unconditionally_assigns(prefix: &[Expr], target: &str) -> bool {
    prefix.iter().any(|e| match e {
        Expr::Assign(AssignTarget::Ident(id), _) => id == target,
        Expr::Seq(items) => prefix_unconditionally_assigns(items, target),
        _ => false,
    })
}

fn alloc_ao_temp(all_idents: &mut HashSet<String>, counter: &mut usize) -> String {
    loop {
        let cand = format!("$ao{}", *counter);
        *counter += 1;
        if all_idents.insert(cand.clone()) {
            return cand;
        }
    }
}

struct DirectSubarrayIndexFuse {
    changed: bool,
}

impl VisitMut for DirectSubarrayIndexFuse {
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
        let rewrite = if let Expr::Index(base, key) = expr {
            exact_u32(key).and_then(|k| {
                let parts = match_guarded_raw_array_subarray(base)?;
                if k >= parts.len {
                    return None;
                }
                let prefix = parts.prefix.to_vec();
                let cond = parts.cond.clone();
                let buf = parts.buf.clone();
                let off = parts.off.clone();
                let fb = parts.fb.clone();
                let fast_elem = Expr::Index(Box::new(buf), Box::new(offset_plus_const(off, k)));
                let slow_elem = Expr::Index(Box::new(fb), Box::new(jsast::num(f64::from(k))));
                let mut seq = prefix;
                seq.push(jsast::cond(cond, fast_elem, slow_elem));
                Some(if seq.len() == 1 {
                    seq.pop().expect("single item")
                } else {
                    jsast::seq(seq)
                })
            })
        } else {
            None
        };
        if let Some(new_expr) = rewrite {
            *expr = new_expr;
            self.changed = true;
        }
    }
}

enum SubarrayOffsetReuse {
    Zero,
    ReuseDeadTemp(String),
    FreshTemp { name: String, emit_block_let: bool },
}

struct SubarrayFuseCx<'a> {
    rw: &'a HashMap<String, LocalRwUsage>,
    declared_locals: &'a HashSet<String>,
    all_idents: &'a mut HashSet<String>,
    has_top_lets: bool,
    extra_top_lets: &'a mut Vec<String>,
    ao_counter: &'a mut usize,
    changed: bool,
}

impl SubarrayFuseCx<'_> {
    fn try_fuse_stmt_at(
        &mut self,
        stmts: &mut [Stmt],
        i: usize,
        can_splice: bool,
    ) -> Option<Vec<Stmt>> {
        let (var_name, is_let_decl, rhs) = match &stmts[i] {
            Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(n), rhs)) => {
                (n.as_str(), false, rhs.as_ref())
            }
            Stmt::Let(n, Some(rhs)) => (n.as_str(), true, rhs),
            _ => return None,
        };
        if !self.declared_locals.contains(var_name) {
            return None;
        }
        let usage = self.rw.get(var_name)?;
        if usage.writes != 1 || usage.reads == 0 || usage.in_closure || usage.shadowed {
            return None;
        }
        if count_reads_of_ident_in_stmt(&stmts[i], var_name) != 0 {
            return None;
        }
        let parts = match_guarded_raw_array_subarray(rhs)?;
        let tail_reads = count_strict_const_index_reads(&stmts[i + 1..], var_name, parts.len)?;
        if tail_reads != usage.reads {
            return None;
        }

        let strategy = if exact_u32(parts.off) == Some(0) {
            SubarrayOffsetReuse::Zero
        } else {
            if is_let_decl && !can_splice {
                return None;
            }
            if let Expr::Ident(o_name) = parts.off {
                let assigned_in_stmt = parts.cond_assigned_off == Some(o_name.as_str())
                    || prefix_unconditionally_assigns(parts.prefix, o_name);
                let can_reuse = o_name != var_name
                    && assigned_in_stmt
                    && self.declared_locals.contains(o_name)
                    && !expr_reads_ident(parts.fb, o_name)
                    && self.rw.get(o_name).is_some_and(|ou| {
                        ou.writes == 1
                            && !ou.in_closure
                            && !ou.shadowed
                            && ou.reads == count_reads_of_ident_in_stmt(&stmts[i], o_name)
                    });
                if can_reuse {
                    SubarrayOffsetReuse::ReuseDeadTemp(o_name.clone())
                } else if self.has_top_lets {
                    let fresh = alloc_ao_temp(self.all_idents, self.ao_counter);
                    self.extra_top_lets.push(fresh.clone());
                    SubarrayOffsetReuse::FreshTemp {
                        name: fresh,
                        emit_block_let: false,
                    }
                } else if can_splice {
                    let fresh = alloc_ao_temp(self.all_idents, self.ao_counter);
                    SubarrayOffsetReuse::FreshTemp {
                        name: fresh,
                        emit_block_let: true,
                    }
                } else {
                    return None;
                }
            } else if self.has_top_lets {
                let fresh = alloc_ao_temp(self.all_idents, self.ao_counter);
                self.extra_top_lets.push(fresh.clone());
                SubarrayOffsetReuse::FreshTemp {
                    name: fresh,
                    emit_block_let: false,
                }
            } else if can_splice {
                let fresh = alloc_ao_temp(self.all_idents, self.ao_counter);
                SubarrayOffsetReuse::FreshTemp {
                    name: fresh,
                    emit_block_let: true,
                }
            } else {
                return None;
            }
        };

        let var_owned = var_name.to_owned();
        let prefix = parts.prefix.to_vec();
        let cond = parts.cond.clone();
        let buf = parts.buf.clone();
        let off = parts.off.clone();
        let fb = parts.fb.clone();

        match strategy {
            SubarrayOffsetReuse::Zero => {
                let mut seq = prefix;
                seq.push(jsast::cond(cond, buf, fb));
                let new_rhs = if seq.len() == 1 {
                    seq.pop().expect("single item")
                } else {
                    jsast::seq(seq)
                };
                let stmt = if is_let_decl {
                    Stmt::Let(var_owned, Some(new_rhs))
                } else {
                    jsast::assign_stmt(AssignTarget::ident(var_owned), new_rhs)
                };
                Some(vec![stmt])
            }
            SubarrayOffsetReuse::ReuseDeadTemp(o_name) => {
                rewrite_const_index_reads(&mut stmts[i + 1..], &var_owned, &o_name);
                let mut out = Vec::with_capacity(prefix.len() + 2);
                if is_let_decl {
                    out.push(Stmt::Let(var_owned.clone(), None));
                }
                for p in prefix {
                    out.push(Stmt::ExprStmt(p));
                }
                out.push(Stmt::If(
                    cond,
                    vec![jsast::assign_stmt(
                        AssignTarget::ident(var_owned.clone()),
                        buf,
                    )],
                    Some(vec![
                        jsast::assign_stmt(AssignTarget::ident(var_owned), fb),
                        jsast::assign_stmt(AssignTarget::ident(o_name), jsast::num(0.0)),
                    ]),
                ));
                Some(out)
            }
            SubarrayOffsetReuse::FreshTemp {
                name: ao_name,
                emit_block_let,
            } => {
                rewrite_const_index_reads(&mut stmts[i + 1..], &var_owned, &ao_name);
                let mut out = Vec::with_capacity(prefix.len() + 3);
                if is_let_decl {
                    out.push(Stmt::Let(var_owned.clone(), None));
                }
                if emit_block_let {
                    out.push(Stmt::Let(ao_name.clone(), None));
                }
                for p in prefix {
                    out.push(Stmt::ExprStmt(p));
                }
                out.push(Stmt::If(
                    cond,
                    vec![
                        jsast::assign_stmt(AssignTarget::ident(var_owned.clone()), buf),
                        jsast::assign_stmt(AssignTarget::ident(ao_name.clone()), off),
                    ],
                    Some(vec![
                        jsast::assign_stmt(AssignTarget::ident(var_owned), fb),
                        jsast::assign_stmt(AssignTarget::ident(ao_name), jsast::num(0.0)),
                    ]),
                ));
                Some(out)
            }
        }
    }

    fn process_slice(&mut self, stmts: &mut [Stmt]) {
        for i in 0..stmts.len() {
            if i + 1 < stmts.len() {
                if let Some(mut repl) = self.try_fuse_stmt_at(stmts, i, false) {
                    stmts[i] = if repl.len() == 1 {
                        repl.pop().expect("single item")
                    } else {
                        Stmt::Block(repl)
                    };
                    self.changed = true;
                    continue;
                }
            }
            self.process_nested(&mut stmts[i]);
        }
    }

    fn process_vec(&mut self, stmts: &mut Vec<Stmt>) {
        let mut i = 0usize;
        while i < stmts.len() {
            if i + 1 < stmts.len() {
                if let Some(repl) = self.try_fuse_stmt_at(stmts.as_mut_slice(), i, true) {
                    let added = repl.len();
                    stmts.splice(i..=i, repl);
                    self.changed = true;
                    i += added;
                    continue;
                }
            }
            self.process_nested(&mut stmts[i]);
            i += 1;
        }
    }

    fn process_nested(&mut self, stmt: &mut Stmt) {
        match stmt {
            Stmt::FunctionDecl { .. } => {}
            Stmt::Block(b) | Stmt::LoopForever(b) | Stmt::While(_, b) => self.process_vec(b),
            Stmt::If(_, tb, eb) => {
                self.process_vec(tb);
                if let Some(e) = eb {
                    self.process_vec(e);
                }
            }
            Stmt::Labeled(_, inner) => self.process_nested(inner),
            Stmt::Switch(_, cases) => {
                for c in cases {
                    self.process_vec(c.body_mut());
                }
            }
            Stmt::TryCatch { body, handler, .. } => {
                self.process_vec(body);
                self.process_vec(handler);
            }
            _ => {}
        }
    }
}

/// Fuses non-escaping `raw_array_to_ref` `.subarray(off, off + N)` views into direct
/// `buf[off + k]` element reads on the fast path while preserving the exact `__rt.array_ref`
/// fallback on guard failure.
fn fuse_non_escaping_raw_array_subarray_reads(body: &mut [Stmt]) -> bool {
    let rw = scan_local_rw_usage(body, None);
    if rw.has_raw {
        return false;
    }
    let (declared_locals, mut all_idents) = collect_declared_and_all_idents(body);
    if declared_locals.contains("ArrayBuffer") {
        return false;
    }
    let has_top_lets = matches!(body.first(), Some(Stmt::Lets(_)));
    let mut extra_top_lets: Vec<String> = Vec::new();
    let mut ao_counter = 0usize;

    let mut direct = DirectSubarrayIndexFuse { changed: false };
    direct.visit_stmts_mut(body);

    let mut cx = SubarrayFuseCx {
        rw: &rw.usage,
        declared_locals: &declared_locals,
        all_idents: &mut all_idents,
        has_top_lets,
        extra_top_lets: &mut extra_top_lets,
        ao_counter: &mut ao_counter,
        changed: false,
    };
    cx.process_slice(body);
    let cx_changed = cx.changed;
    if !extra_top_lets.is_empty() {
        if let Some(Stmt::Lets(decls)) = body.first_mut() {
            for name in extra_top_lets {
                decls.push((name, None));
            }
        }
    }
    direct.changed || cx_changed
}

/// Rewrites non-escaping `raw_array_to_ref` `.subarray(off, off + N)` views consumed only by
/// constant-index reads into direct `buf[off + k]` loads, and rewrites remaining full-buffer
/// `raw_array_to_ref` `buf.subarray(off, off + N)` branches into
/// `off === 0 && buf.length === N ? buf : buf.subarray(off, off + N)` after inline pricing
/// (`PostOptMode::SizeFirst` and `SpeedFirst`), avoiding per-access TypedArray view allocations
/// without inflating inline probe costs.
pub(super) fn elide_full_length_raw_array_subarray(body: &mut [Stmt]) -> bool {
    let fused_changed = fuse_non_escaping_raw_array_subarray_reads(body);

    struct Rewriter {
        changed: bool,
    }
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
                                            self.changed = true;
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
    let mut rw = Rewriter { changed: false };
    rw.visit_stmts_mut(body);
    fused_changed || rw.changed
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

/// Returns local variable names in `local_names` that are never shadowed, never captured in a
/// nested closure/arrow, and whose every read in `body` is strictly a non-callee `.$b` or `.$o`
/// property access.
fn collect_buf_off_only_locals(body: &[Stmt], local_names: &HashSet<String>) -> HashSet<String> {
    let rw = scan_local_rw_usage(body, Some(local_names));
    if rw.has_raw {
        return HashSet::new();
    }
    struct BufOffCounter<'a> {
        local_names: &'a HashSet<String>,
        counts: HashMap<String, usize>,
    }
    impl Visit for BufOffCounter<'_> {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            if matches!(stmt, Stmt::FunctionDecl { .. }) {
                return;
            }
            jsast::walk_stmt(self, stmt);
        }
        fn visit_expr(&mut self, expr: &Expr) {
            match expr {
                Expr::Arrow(..) => {}
                Expr::Call(callee, args) | Expr::New(callee, args) => {
                    // Skip counting `t.$b` when called as a method (`t.$b()`), since that passes
                    // `t` as `this`.
                    if !matches!(
                        callee.as_ref(),
                        Expr::Member(obj, prop)
                            if (prop == mires_jsast::ptr::BUF || prop == mires_jsast::ptr::OFF)
                                && matches!(obj.as_ref(), Expr::Ident(id) if self.local_names.contains(id))
                    ) {
                        self.visit_expr(callee);
                    }
                    for arg in args {
                        self.visit_expr(arg.expr());
                    }
                }
                Expr::Member(obj, prop)
                    if prop == mires_jsast::ptr::BUF || prop == mires_jsast::ptr::OFF =>
                {
                    if let Expr::Ident(id) = obj.as_ref() {
                        if self.local_names.contains(id) {
                            *self.counts.entry(id.clone()).or_insert(0) += 1;
                            return;
                        }
                    }
                    self.visit_expr(obj);
                }
                _ => jsast::walk_expr(self, expr),
            }
        }
    }
    let mut counter = BufOffCounter {
        local_names,
        counts: HashMap::new(),
    };
    counter.visit_stmts(body);
    rw.usage
        .into_iter()
        .filter(|(name, u)| {
            u.reads >= 2
                && !u.in_closure
                && !u.shadowed
                && counter.counts.get(name) == Some(&u.reads)
        })
        .map(|(name, _)| name)
        .collect()
}

/// Inline zero-allocation `$w !== void 0` fast path for non-hoisted `($t = __rt.unwindow(p),
/// $t.$b)[$t.$o + idx]` element accesses and split pair assignments (`d1 = ($t = __rt.unwindow(p),
/// $t.$b); d2 = $t.$o + idx;`).
pub(super) fn inline_unwindow_fast_path(body: &mut [Stmt], local_names: &HashSet<String>) -> bool {
    let has_unwindow = any_local_expr_in_stmts(
        body,
        |e| matches!(e, Expr::Call(c, _) if rt_shim_member(c) == Some(ShimHelper::Unwindow)),
    );
    if !has_unwindow || any_local_expr_in_stmts(body, |e| matches!(e, Expr::Raw(_))) {
        return false;
    }
    let buf_off_only = collect_buf_off_only_locals(body, local_names);
    if buf_off_only.is_empty() {
        return false;
    }

    struct Rewriter<'a> {
        buf_off_only: &'a HashSet<String>,
        changed: bool,
    }
    impl Rewriter<'_> {
        fn rewrite_pair_assigns(&mut self, first: &mut Expr, second: &Expr) {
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
                && self.buf_off_only.contains(&t)
                && key_starts_with_unwindow_off(rhs2, &t)
            {
                rewrite_unwindow_seq_fast(rhs1, &t);
                self.changed = true;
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
                    if self.buf_off_only.contains(&t) && key_starts_with_unwindow_off(key, &t) {
                        rewrite_unwindow_seq_fast(base, &t);
                        self.changed = true;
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
                    if self.buf_off_only.contains(&t) && key_starts_with_unwindow_off(key, &t) {
                        rewrite_unwindow_seq_fast(base, &t);
                        self.changed = true;
                    }
                }
            }
            jsast::walk_expr_mut(self, expr);
        }
    }

    let mut rw = Rewriter {
        buf_off_only: &buf_off_only,
        changed: false,
    };
    rw.rewrite_stmt_slice(body);
    rw.changed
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

fn match_unwindow_seq_ident_key(expr: &Expr) -> Option<(&str, UnwindowKey)> {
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
    let key = match_unwindow_ident_key(rhs)?;
    Some((t.as_str(), key))
}

fn replace_unwindow_key_off<'a>(
    key: &'a mut Expr,
    old_t: &str,
    new_bound: &str,
) -> Option<&'a mut Expr> {
    if is_unwindow_member(key, old_t, mires_jsast::ptr::OFF) {
        *key = jsast::member(jsast::id(new_bound), mires_jsast::ptr::OFF);
        return None;
    }
    if let Expr::Binary(BinOp::Add, l, r) = key {
        if is_unwindow_member(l, old_t, mires_jsast::ptr::OFF) {
            **l = jsast::member(jsast::id(new_bound), mires_jsast::ptr::OFF);
            return Some(r.as_mut());
        }
    }
    None
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct AvailUnwindow {
    name: String,
    /// True when `name` was bound in an inline `(t = __rt.unwindow(p), t.$b)` sequence whose reads
    /// are strictly `.$b`/`.$o`, so `inline_unwindow_fast_path` can later rewrite `t` to the
    /// zero-alloc `$w` fast path. Reusing such a binding is restricted to direct `.$b`/`.$o`
    /// index-pair substitutions so we never poison `t`'s fast path or leak `$w` into an escaping
    /// binding.
    buf_off_only_seq: bool,
}

fn invalidate_unwindow_ident(avail: &mut BTreeMap<UnwindowKey, AvailUnwindow>, ident: &str) {
    avail.retain(|(arg, _), bound| arg != ident && bound.name != ident);
}

struct UnwindowCseCtx<'a> {
    local_names: &'a HashSet<String>,
    buf_off_only: &'a HashSet<String>,
    two_read_locals: &'a HashSet<String>,
    dup_targets: &'a mut HashSet<String>,
}

fn try_cse_unwindow_index_pair(
    base: &mut Expr,
    key: &mut Expr,
    avail: &mut BTreeMap<UnwindowKey, AvailUnwindow>,
    ctx: &mut UnwindowCseCtx<'_>,
) -> Option<bool> {
    let (tmp, uw_key) = match_unwindow_seq_ident_key(base)?;
    if !ctx.two_read_locals.contains(tmp) || !key_starts_with_unwindow_off(key, tmp) {
        return None;
    }
    let bound = avail.get(&uw_key)?.name.clone();
    let tmp = tmp.to_owned();
    *base = jsast::member(jsast::id(&bound), mires_jsast::ptr::BUF);
    if let Some(tail_rhs) = replace_unwindow_key_off(key, &tmp, &bound) {
        let _ = cse_unwindow_expr(tail_rhs, avail, ctx);
    }
    Some(true)
}

fn cse_unwindow_expr(
    expr: &mut Expr,
    avail: &mut BTreeMap<UnwindowKey, AvailUnwindow>,
    ctx: &mut UnwindowCseCtx<'_>,
) -> bool {
    if let Some(key) = match_unwindow_ident_key(expr) {
        if let Some(bound) = avail.get(&key).filter(|b| !b.buf_off_only_seq) {
            *expr = Expr::Ident(bound.name.clone());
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
        Expr::Unary(_, inner) | Expr::Member(inner, _) => cse_unwindow_expr(inner, avail, ctx),
        Expr::Index(obj, key) => {
            if let Some(changed) = try_cse_unwindow_index_pair(obj, key, avail, ctx) {
                return changed;
            }
            let c1 = cse_unwindow_expr(obj, avail, ctx);
            let c2 = cse_unwindow_expr(key, avail, ctx);
            c1 || c2
        }
        Expr::Binary(BinOp::And | BinOp::Or, lhs, rhs) => {
            let c1 = cse_unwindow_expr(lhs, avail, ctx);
            let mut rhs_avail = avail.clone();
            let c2 = cse_unwindow_expr(rhs, &mut rhs_avail, ctx);
            avail.retain(|k, v| rhs_avail.get(k) == Some(v));
            c1 || c2
        }
        Expr::Binary(_, lhs, rhs) => {
            let c1 = cse_unwindow_expr(lhs, avail, ctx);
            let c2 = cse_unwindow_expr(rhs, avail, ctx);
            c1 || c2
        }
        Expr::Cond(cond, then_e, else_e) => {
            let c0 = cse_unwindow_expr(cond, avail, ctx);
            let mut at = avail.clone();
            let mut ae = avail.clone();
            let c1 = cse_unwindow_expr(then_e, &mut at, ctx);
            let c2 = cse_unwindow_expr(else_e, &mut ae, ctx);
            avail.retain(|k, v| at.get(k) == Some(v) && ae.get(k) == Some(v));
            c0 || c1 || c2
        }
        Expr::Object(entries) => {
            let mut changed = false;
            for (_, v) in entries {
                changed |= cse_unwindow_expr(v, avail, ctx);
            }
            changed
        }
        Expr::Array(items) => {
            let mut changed = false;
            for item in items {
                changed |= cse_unwindow_expr(item.expr_mut(), avail, ctx);
            }
            changed
        }
        Expr::Seq(items) => {
            let mut changed = false;
            let mut i = 0usize;
            while i < items.len() {
                let drop_noop = i + 1 < items.len()
                    && matches!(
                        &items[i],
                        Expr::Assign(AssignTarget::Ident(name), rhs)
                            if match_unwindow_ident_key(rhs)
                                .and_then(|k| avail.get(&k))
                                .is_some_and(|b| b.name == *name)
                    );
                if drop_noop {
                    items.remove(i);
                    changed = true;
                    continue;
                }
                changed |= cse_unwindow_expr(&mut items[i], avail, ctx);
                i += 1;
            }
            if items.len() == 1 {
                *expr = items.pop().expect("len == 1");
                changed = true;
            }
            changed
        }
        Expr::Assign(lhs, rhs) => match lhs {
            AssignTarget::Ident(name) => {
                if let Some(key) = match_unwindow_ident_key(rhs) {
                    if let Some(bound) = avail.get(&key).filter(|b| !b.buf_off_only_seq).cloned() {
                        **rhs = Expr::Ident(bound.name.clone());
                        if *name != bound.name {
                            if ctx.local_names.contains(name) {
                                ctx.dup_targets.insert(name.clone());
                            }
                            invalidate_unwindow_ident(avail, name);
                        }
                        true
                    } else if avail.contains_key(&key) {
                        // Existing entry is `buf_off_only_seq`; keep it intact if this binding is
                        // unrelated, or upgrade if this non-buf-off binding will always call
                        // `__rt.unwindow`.
                        invalidate_unwindow_ident(avail, name);
                        if name != &key.0
                            && ctx.local_names.contains(name)
                            && !ctx.buf_off_only.contains(name)
                        {
                            avail.insert(
                                key,
                                AvailUnwindow {
                                    name: name.clone(),
                                    buf_off_only_seq: false,
                                },
                            );
                        }
                        false
                    } else {
                        invalidate_unwindow_ident(avail, name);
                        if name != &key.0 && ctx.local_names.contains(name) {
                            avail.insert(
                                key,
                                AvailUnwindow {
                                    name: name.clone(),
                                    buf_off_only_seq: ctx.buf_off_only.contains(name),
                                },
                            );
                        }
                        false
                    }
                } else {
                    let changed = cse_unwindow_expr(rhs, avail, ctx);
                    invalidate_unwindow_ident(avail, name);
                    changed
                }
            }
            AssignTarget::Member(obj, _) => {
                let c1 = cse_unwindow_expr(obj, avail, ctx);
                let c2 = cse_unwindow_expr(rhs, avail, ctx);
                // Property writes can mutate the container holding an array slot (`p.$b[p.$o]`).
                avail.clear();
                c1 || c2
            }
            AssignTarget::Index(obj, key) => {
                let c12 = if let Some(c) = try_cse_unwindow_index_pair(obj, key, avail, ctx) {
                    c
                } else {
                    let c1 = cse_unwindow_expr(obj, avail, ctx);
                    let c2 = cse_unwindow_expr(key, avail, ctx);
                    c1 || c2
                };
                let c3 = cse_unwindow_expr(rhs, avail, ctx);
                // Element writes can mutate boxed/slice-of-arrays backing slots.
                avail.clear();
                c12 || c3
            }
        },
        Expr::CompoundAssign(_, lhs, rhs) => match lhs {
            AssignTarget::Ident(name) => {
                let changed = cse_unwindow_expr(rhs, avail, ctx);
                invalidate_unwindow_ident(avail, name);
                changed
            }
            AssignTarget::Member(obj, _) => {
                let c1 = cse_unwindow_expr(obj, avail, ctx);
                let c2 = cse_unwindow_expr(rhs, avail, ctx);
                avail.clear();
                c1 || c2
            }
            AssignTarget::Index(obj, key) => {
                let c12 = if let Some(c) = try_cse_unwindow_index_pair(obj, key, avail, ctx) {
                    c
                } else {
                    let c1 = cse_unwindow_expr(obj, avail, ctx);
                    let c2 = cse_unwindow_expr(key, avail, ctx);
                    c1 || c2
                };
                let c3 = cse_unwindow_expr(rhs, avail, ctx);
                avail.clear();
                c12 || c3
            }
        },
        Expr::Call(callee, args) => {
            let mut changed = cse_unwindow_expr(callee, avail, ctx);
            for arg in args {
                changed |= cse_unwindow_expr(arg.expr_mut(), avail, ctx);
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
            let mut changed = cse_unwindow_expr(callee, avail, ctx);
            for arg in args {
                changed |= cse_unwindow_expr(arg.expr_mut(), avail, ctx);
            }
            avail.clear();
            changed
        }
    }
}

fn cse_unwindow_stmt_children(stmt: &mut Stmt, ctx: &mut UnwindowCseCtx<'_>) -> bool {
    match stmt {
        Stmt::FunctionDecl { .. } => false,
        Stmt::Block(b) | Stmt::While(_, b) | Stmt::LoopForever(b) => cse_unwindow_block(b, ctx),
        Stmt::If(_, tb, eb) => {
            let mut changed = cse_unwindow_block(tb, ctx);
            if let Some(e) = eb {
                changed |= cse_unwindow_block(e, ctx);
            }
            changed
        }
        Stmt::Labeled(_, inner) => cse_unwindow_stmt_children(inner, ctx),
        Stmt::Switch(_, cases) => {
            let mut changed = false;
            for c in cases {
                changed |= cse_unwindow_block(c.body_mut(), ctx);
            }
            changed
        }
        Stmt::TryCatch { body, handler, .. } => {
            let mut changed = cse_unwindow_block(body, ctx);
            changed |= cse_unwindow_block(handler, ctx);
            changed
        }
        _ => false,
    }
}

fn cse_unwindow_block(stmts: &mut Vec<Stmt>, ctx: &mut UnwindowCseCtx<'_>) -> bool {
    let mut avail: BTreeMap<UnwindowKey, AvailUnwindow> = BTreeMap::new();
    let mut changed = false;
    let mut i = 0usize;
    while i < stmts.len() {
        let mut drop_stmt = false;
        match &mut stmts[i] {
            Stmt::Const(dst, rhs) | Stmt::Let(dst, Some(rhs)) => {
                if let Some(key) = match_unwindow_ident_key(rhs) {
                    if let Some(bound) = avail.get(&key).filter(|b| !b.buf_off_only_seq) {
                        *rhs = Expr::Ident(bound.name.clone());
                        ctx.dup_targets.insert(dst.clone());
                        changed = true;
                        invalidate_unwindow_ident(&mut avail, dst);
                    } else {
                        invalidate_unwindow_ident(&mut avail, dst);
                        if dst != &key.0 {
                            avail.insert(
                                key,
                                AvailUnwindow {
                                    name: dst.clone(),
                                    buf_off_only_seq: false,
                                },
                            );
                        }
                    }
                } else {
                    changed |= cse_unwindow_expr(rhs, &mut avail, ctx);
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
                            if let Some(bound) = avail.get(&key).filter(|b| !b.buf_off_only_seq) {
                                *rhs = Expr::Ident(bound.name.clone());
                                ctx.dup_targets.insert(dst.clone());
                                changed = true;
                                invalidate_unwindow_ident(&mut avail, dst);
                            } else {
                                invalidate_unwindow_ident(&mut avail, dst);
                                if dst != &key.0 {
                                    avail.insert(
                                        key,
                                        AvailUnwindow {
                                            name: dst.clone(),
                                            buf_off_only_seq: false,
                                        },
                                    );
                                }
                            }
                        } else {
                            changed |= cse_unwindow_expr(rhs, &mut avail, ctx);
                            invalidate_unwindow_ident(&mut avail, dst);
                        }
                    } else {
                        invalidate_unwindow_ident(&mut avail, dst);
                    }
                }
            }
            Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(dst), rhs)) => {
                if let Some(key) = match_unwindow_ident_key(rhs) {
                    if let Some(bound) = avail.get(&key).filter(|b| !b.buf_off_only_seq).cloned() {
                        if *dst == bound.name {
                            drop_stmt = true;
                            changed = true;
                        } else {
                            **rhs = Expr::Ident(bound.name);
                            if ctx.local_names.contains(dst) {
                                ctx.dup_targets.insert(dst.clone());
                            }
                            changed = true;
                            invalidate_unwindow_ident(&mut avail, dst);
                        }
                    } else {
                        invalidate_unwindow_ident(&mut avail, dst);
                        if dst != &key.0 && ctx.local_names.contains(dst) {
                            avail.insert(
                                key,
                                AvailUnwindow {
                                    name: dst.clone(),
                                    buf_off_only_seq: false,
                                },
                            );
                        }
                    }
                } else {
                    changed |= cse_unwindow_expr(rhs, &mut avail, ctx);
                    invalidate_unwindow_ident(&mut avail, dst);
                }
            }
            Stmt::ExprStmt(expr) => {
                changed |= cse_unwindow_expr(expr, &mut avail, ctx);
            }
            Stmt::Return(opt) => {
                if let Some(expr) = opt {
                    changed |= cse_unwindow_expr(expr, &mut avail, ctx);
                }
                avail.clear();
            }
            Stmt::Throw(expr) => {
                changed |= cse_unwindow_expr(expr, &mut avail, ctx);
                avail.clear();
            }
            Stmt::If(cond, tb, eb) => {
                changed |= cse_unwindow_expr(cond, &mut avail, ctx);
                avail.clear();
                changed |= cse_unwindow_block(tb, ctx);
                if let Some(e) = eb {
                    changed |= cse_unwindow_block(e, ctx);
                }
            }
            Stmt::Switch(disc, cases) => {
                changed |= cse_unwindow_expr(disc, &mut avail, ctx);
                avail.clear();
                for c in cases {
                    changed |= cse_unwindow_block(c.body_mut(), ctx);
                }
            }
            Stmt::While(_, b) | Stmt::LoopForever(b) | Stmt::Block(b) => {
                avail.clear();
                changed |= cse_unwindow_block(b, ctx);
            }
            Stmt::Labeled(_, inner) => {
                avail.clear();
                changed |= cse_unwindow_stmt_children(inner, ctx);
            }
            Stmt::TryCatch { body, handler, .. } => {
                avail.clear();
                changed |= cse_unwindow_block(body, ctx);
                changed |= cse_unwindow_block(handler, ctx);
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
/// earlier binding (standalone or unconditional sequence temp) in the same basic block with no
/// intervening writes to the argument, heap/property mutations, or potentially mutating calls.
///
/// First calls are NEVER eliminated (even if unused) because `__rt.unwindow` aborts on null or
/// non-object pointers; duplicate calls after an already-succeeded call cannot throw and yield an
/// equivalent `{ $b, $o }` projection.
fn cse_straight_line_unwindow(body: &mut Vec<Stmt>, local_names: &HashSet<String>) -> bool {
    if any_local_expr_in_stmts(body, |e| matches!(e, Expr::Raw(_))) {
        return false;
    }
    let buf_off_only = collect_buf_off_only_locals(body, local_names);
    let pre_rw = scan_local_rw_usage(body, Some(local_names));
    let two_read_locals: HashSet<String> = if pre_rw.has_raw {
        HashSet::new()
    } else {
        pre_rw
            .usage
            .into_iter()
            .filter(|(_, u)| u.reads == 2 && !u.in_closure && !u.shadowed)
            .map(|(n, _)| n)
            .collect()
    };
    let mut dup_targets: HashSet<String> = HashSet::new();
    let mut ctx = UnwindowCseCtx {
        local_names,
        buf_off_only: &buf_off_only,
        two_read_locals: &two_read_locals,
        dup_targets: &mut dup_targets,
    };
    let mut changed = cse_unwindow_block(body, &mut ctx);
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

// =============================================================================================
// Sinking single-use 1-byte pointer-offset allocations into guarded byte-op `else` fallbacks
// =============================================================================================

struct MatchedOffsetRhs {
    base: Expr,
    base_root: String,
    base_is_member: bool,
    delta: Expr,
    delta_ident: Option<String>,
    keep_scale: bool,
}

fn match_offset_base(expr: &Expr) -> Option<(String, bool)> {
    match expr {
        Expr::Ident(id) => Some((id.clone(), false)),
        Expr::Member(obj, _) => match obj.as_ref() {
            Expr::Ident(id) => Some((id.clone(), true)),
            _ => None,
        },
        _ => None,
    }
}

fn match_offset_obj_lit<'a>(
    fields: &'a [(String, Expr)],
    expected_base: Option<&Expr>,
    expected_delta: Option<&Expr>,
) -> Option<(&'a Expr, &'a Expr, bool)> {
    use mires_jsast::ptr;
    let keep_scale = match fields.len() {
        2 => false,
        3 => true,
        _ => return None,
    };
    let buf = fields.iter().find(|(k, _)| k == ptr::BUF).map(|(_, v)| v)?;
    let off = fields.iter().find(|(k, _)| k == ptr::OFF).map(|(_, v)| v)?;
    let Expr::Member(base, b_prop) = buf else {
        return None;
    };
    if b_prop != ptr::BUF {
        return None;
    }
    if let Some(exp) = expected_base {
        if base.as_ref() != exp {
            return None;
        }
    }
    let Expr::Binary(BinOp::Add, off_lhs, delta) = off else {
        return None;
    };
    if !matches!(off_lhs.as_ref(), Expr::Member(o_base, o_prop) if o_prop == ptr::OFF && o_base == base)
    {
        return None;
    }
    if let Some(exp_d) = expected_delta {
        if delta.as_ref() != exp_d {
            return None;
        }
    } else if !matches!(delta.as_ref(), Expr::Num(n) if n.is_finite() && *n != 0.0) {
        return None;
    }
    if keep_scale {
        let scale = fields
            .iter()
            .find(|(k, _)| k == ptr::SCALE)
            .map(|(_, v)| v)?;
        if !matches!(scale, Expr::Member(s_base, s_prop) if s_prop == ptr::SCALE && s_base == base)
        {
            return None;
        }
    }
    Some((base.as_ref(), delta.as_ref(), keep_scale))
}

fn match_byte_offset_rhs(rhs: &Expr, k: &str) -> Option<MatchedOffsetRhs> {
    let (base, delta, keep_scale) = match rhs {
        Expr::Cond(cond, then_e, else_e) => {
            let Expr::Binary(BinOp::StrictEq, delta_cond, zero) = cond.as_ref() else {
                return None;
            };
            if !matches!(zero.as_ref(), Expr::Num(n) if *n == 0.0) {
                return None;
            }
            let Expr::Object(fields) = else_e.as_ref() else {
                return None;
            };
            match_offset_obj_lit(fields, Some(then_e), Some(delta_cond))?
        }
        Expr::Object(fields) => match_offset_obj_lit(fields, None, None)?,
        _ => return None,
    };
    let (base_root, base_is_member) = match_offset_base(base)?;
    if base_root == k {
        return None;
    }
    let delta_ident = match delta {
        Expr::Ident(id) if id != k => Some(id.clone()),
        Expr::Num(n) if n.is_finite() => None,
        _ => return None,
    };
    Some(MatchedOffsetRhs {
        base: base.clone(),
        base_root,
        base_is_member,
        delta: delta.clone(),
        delta_ident,
        keep_scale,
    })
}

fn materialize_offset_expr(slot_name: &str, delta: &Expr, keep_scale: bool) -> Expr {
    use mires_jsast::ptr;
    let base = jsast::id(slot_name);
    let mut fields = vec![
        (ptr::BUF, jsast::member(base.clone(), ptr::BUF)),
        (
            ptr::OFF,
            jsast::binary(
                BinOp::Add,
                jsast::member(base.clone(), ptr::OFF),
                delta.clone(),
            ),
        ),
    ];
    if keep_scale {
        fields.push((ptr::SCALE, jsast::member(base.clone(), ptr::SCALE)));
    }
    let obj = jsast::object_of(fields);
    if matches!(delta, Expr::Num(n) if *n != 0.0) {
        obj
    } else {
        jsast::cond(
            jsast::binary(BinOp::StrictEq, delta.clone(), jsast::num(0)),
            base,
            obj,
        )
    }
}

fn is_safe_offset_intervening_stmt(
    stmt: &Stmt,
    k: &str,
    base_root: &str,
    delta_ident: Option<&str>,
) -> bool {
    let is_safe_call = |expr: &Expr| -> bool {
        if !expr_has_call(expr) {
            return !expr_has_side_effect(expr);
        }
        matches!(
            rt_shim_call(expr),
            Some((ShimHelper::SliceFromParts | ShimHelper::Sfp, args))
                if args.iter().all(|a| !expr_has_call(a.expr()) && !expr_has_side_effect(a.expr()))
        )
    };
    match stmt {
        Stmt::Comment(_) | Stmt::Loc(_) => true,
        Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(dst), rhs)) => {
            dst != k
                && dst != base_root
                && delta_ident != Some(dst.as_str())
                && !expr_mentions_ident(rhs, k)
                && is_safe_call(rhs)
        }
        Stmt::ExprStmt(expr) => !expr_mentions_ident(expr, k) && is_safe_call(expr),
        _ => false,
    }
}

fn flatten_and_refs<'a>(expr: &'a Expr, out: &mut Vec<&'a Expr>) {
    if let Expr::Binary(BinOp::And, lhs, rhs) = expr {
        flatten_and_refs(lhs, out);
        flatten_and_refs(rhs, out);
    } else {
        out.push(expr);
    }
}

fn flatten_and_owned(expr: Expr, out: &mut Vec<Expr>) {
    if let Expr::Binary(BinOp::And, lhs, rhs) = expr {
        flatten_and_owned(*lhs, out);
        flatten_and_owned(*rhs, out);
    } else {
        out.push(expr);
    }
}

fn fold_and_chain(terms: Vec<Expr>) -> Expr {
    terms
        .into_iter()
        .reduce(|acc, e| jsast::binary(BinOp::And, acc, e))
        .expect("non-empty && chain")
}

fn is_typeof_eq_str(expr: &Expr, ident: &str, ty: &str) -> bool {
    matches!(
        expr,
        Expr::Binary(BinOp::StrictEq, lhs, rhs)
            if matches!(lhs.as_ref(), Expr::Unary(UnOp::TypeOf, inner) if matches!(inner.as_ref(), Expr::Ident(id) if id == ident))
                && matches!(rhs.as_ref(), Expr::Str(s) if s == ty)
    )
}

fn is_guarded_tag_undef_check(expr: &Expr, k: &str) -> Option<&'static str> {
    use mires_jsast::ptr;
    let Expr::Binary(BinOp::StrictEq, lhs, rhs) = expr else {
        return None;
    };
    if !matches!(rhs.as_ref(), Expr::Undefined) {
        return None;
    }
    let Expr::Member(obj, prop) = lhs.as_ref() else {
        return None;
    };
    if !matches!(obj.as_ref(), Expr::Ident(id) if id == k) {
        return None;
    }
    match prop.as_str() {
        p if p == ptr::SCALE => Some(ptr::SCALE),
        p if p == ptr::WINDOW => Some(ptr::WINDOW),
        "$es" => Some("$es"),
        "$f" => Some("$f"),
        "$pv" => Some("$pv"),
        "$pr" => Some("$pr"),
        _ => None,
    }
}

fn validate_guarded_offset_cond(
    cond: &Expr,
    k: &str,
    slot_name: &str,
    delta_ident: Option<&str>,
) -> bool {
    use mires_jsast::ptr;
    let mut writes_protected = false;
    visit_local_writes_expr_with(cond, WriteScanMode::ALL, |name, _, _| {
        if name == slot_name || delta_ident == Some(name) {
            writes_protected = true;
        }
    });
    if writes_protected {
        return false;
    }

    let mut terms = Vec::new();
    flatten_and_refs(cond, &mut terms);

    let mut has_not_null = false;
    let mut has_typeof_obj = false;
    let mut has_scale_undef = false;
    let mut buf_count = 0usize;
    let mut off_count = 0usize;

    for term in terms {
        if !expr_mentions_ident(term, k) {
            continue;
        }
        if matches!(
            term,
            Expr::Binary(BinOp::StrictNe, lhs, rhs)
                if matches!(lhs.as_ref(), Expr::Ident(id) if id == k)
                    && matches!(rhs.as_ref(), Expr::Null)
        ) {
            has_not_null = true;
            continue;
        }
        if is_typeof_eq_str(term, k, "object") {
            has_typeof_obj = true;
            continue;
        }
        if let Some(tag) = is_guarded_tag_undef_check(term, k) {
            if tag == ptr::SCALE {
                has_scale_undef = true;
            }
            continue;
        }
        if let Expr::Seq(items) = term {
            if items.len() == 2 {
                if let Expr::Assign(AssignTarget::Ident(var), rhs) = &items[0] {
                    if let Expr::Member(obj, prop) = rhs.as_ref() {
                        if matches!(obj.as_ref(), Expr::Ident(id) if id == k)
                            && var != k
                            && var != slot_name
                            && delta_ident != Some(var.as_str())
                        {
                            if prop == ptr::BUF && !expr_mentions_ident(&items[1], k) {
                                buf_count += 1;
                                continue;
                            }
                            if prop == ptr::OFF && !expr_mentions_ident(&items[1], k) {
                                let mut off_terms = Vec::new();
                                flatten_and_refs(&items[1], &mut off_terms);
                                if off_terms.len() >= 2
                                    && is_typeof_eq_str(off_terms[0], var, "number")
                                {
                                    off_count += 1;
                                    continue;
                                }
                            }
                        }
                    }
                }
            }
        }
        return false;
    }

    has_not_null && has_typeof_obj && has_scale_undef && buf_count == 1 && off_count == 1
}

fn rewrite_guarded_offset_cond(cond: &mut Expr, k: &str, slot_name: &str, delta: &Expr) {
    use mires_jsast::ptr;
    fn walk(expr: &mut Expr, k: &str, slot_name: &str, delta: &Expr) {
        if let Expr::Binary(BinOp::And, lhs, rhs) = expr {
            walk(lhs, k, slot_name, delta);
            walk(rhs, k, slot_name, delta);
            return;
        }
        if !expr_mentions_ident(expr, k) {
            return;
        }
        match expr {
            Expr::Binary(BinOp::StrictNe, lhs, _) => {
                if let Expr::Ident(id) = lhs.as_mut() {
                    if id == k {
                        *id = slot_name.to_owned();
                    }
                }
            }
            Expr::Binary(BinOp::StrictEq, lhs, _) => match lhs.as_mut() {
                Expr::Unary(UnOp::TypeOf, inner) => {
                    if let Expr::Ident(id) = inner.as_mut() {
                        if id == k {
                            *id = slot_name.to_owned();
                        }
                    }
                }
                Expr::Member(obj, _) => {
                    if let Expr::Ident(id) = obj.as_mut() {
                        if id == k {
                            *id = slot_name.to_owned();
                        }
                    }
                }
                _ => {}
            },
            Expr::Seq(items) if items.len() == 2 => {
                let mut is_off_var: Option<String> = None;
                if let Expr::Assign(AssignTarget::Ident(var), rhs) = &mut items[0] {
                    if let Expr::Member(obj, prop) = rhs.as_mut() {
                        if let Expr::Ident(id) = obj.as_mut() {
                            if id == k {
                                *id = slot_name.to_owned();
                                if prop == ptr::OFF {
                                    is_off_var = Some(var.clone());
                                }
                            }
                        }
                    }
                }
                if let Some(off_var) = is_off_var {
                    let old_tail = std::mem::replace(&mut items[1], Expr::Undefined);
                    let mut parts = Vec::new();
                    flatten_and_owned(old_tail, &mut parts);
                    let typeof_off = parts.remove(0);
                    let rest = fold_and_chain(parts);
                    let add_and_rest = jsast::seq(vec![
                        jsast::assign(
                            AssignTarget::ident(off_var.clone()),
                            jsast::binary(BinOp::Add, jsast::id(off_var), delta.clone()),
                        ),
                        rest,
                    ]);
                    let check = if matches!(delta, Expr::Num(_)) {
                        jsast::binary(BinOp::And, typeof_off, add_and_rest)
                    } else {
                        let typeof_delta = jsast::binary(
                            BinOp::StrictEq,
                            jsast::unary(UnOp::TypeOf, delta.clone()),
                            jsast::string("number"),
                        );
                        jsast::binary(
                            BinOp::And,
                            typeof_off,
                            jsast::binary(BinOp::And, typeof_delta, add_and_rest),
                        )
                    };
                    items[1] = check;
                }
            }
            _ => {}
        }
    }
    walk(cond, k, slot_name, delta);
}

fn count_ident_reads_expr_local(expr: &Expr, target: &str) -> usize {
    let mut count = 0usize;
    struct Counter<'a> {
        target: &'a str,
        count: &'a mut usize,
    }
    impl Visit for Counter<'_> {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            if matches!(stmt, Stmt::FunctionDecl { .. }) {
                return;
            }
            jsast::walk_stmt(self, stmt);
        }
        fn visit_expr(&mut self, expr: &Expr) {
            match expr {
                Expr::Arrow(..) => {}
                Expr::Ident(id) if id == self.target => *self.count += 1,
                Expr::Assign(AssignTarget::Ident(_), rhs) => self.visit_expr(rhs),
                _ => jsast::walk_expr(self, expr),
            }
        }
    }
    Counter {
        target,
        count: &mut count,
    }
    .visit_expr(expr);
    count
}

fn count_ident_reads_stmts_local(stmts: &[Stmt], target: &str) -> usize {
    let mut count = 0usize;
    struct Counter<'a> {
        target: &'a str,
        count: &'a mut usize,
    }
    impl Visit for Counter<'_> {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            if matches!(stmt, Stmt::FunctionDecl { .. }) {
                return;
            }
            jsast::walk_stmt(self, stmt);
        }
        fn visit_expr(&mut self, expr: &Expr) {
            match expr {
                Expr::Arrow(..) => {}
                Expr::Ident(id) if id == self.target => *self.count += 1,
                Expr::Assign(AssignTarget::Ident(_), rhs) => self.visit_expr(rhs),
                _ => jsast::walk_expr(self, expr),
            }
        }
    }
    Counter {
        target,
        count: &mut count,
    }
    .visit_stmts(stmts);
    count
}

/// Sinks single-write 1-byte pointer-offset allocations (`k = d === 0 ? p : { $b: p.$b, $o: p.$o +
/// d [, $s: p.$s] }`) into the cold `else` fallback of an immediately following guarded byte
/// `copy_nonoverlapping` / `read_unaligned` `if`, validating `p` directly in the guard and
/// computing `p.$o + d` in place after checking `typeof p.$o === "number"` (and `typeof d ===
/// "number"` for non-constant `d`).
pub(super) fn sink_guarded_byte_offset_allocs(
    body: &mut Vec<Stmt>,
    local_names: &HashSet<String>,
) -> bool {
    let has_slot_obj = any_local_expr_in_stmts(body, |e| {
        matches!(
            e,
            Expr::Object(entries)
                if (entries.len() == 2 || entries.len() == 3)
                    && entries.iter().any(|(k, _)| k == mires_jsast::ptr::BUF)
                    && entries.iter().any(|(k, _)| k == mires_jsast::ptr::OFF)
        )
    });
    if !has_slot_obj {
        return false;
    }
    let rw = scan_local_rw_usage(body, Some(local_names));
    if rw.has_raw {
        return false;
    }

    let mut changed = false;
    visit_local_blocks_mut(body, false, |block| {
        let mut idx = 0usize;
        while idx < block.len() {
            let Some((k, matched)) = (match &block[idx] {
                Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(k), rhs))
                    if local_names.contains(k)
                        && rw.usage.get(k).is_some_and(|u| {
                            u.writes == 1 && u.reads > 0 && !u.in_closure && !u.shadowed
                        }) =>
                {
                    match_byte_offset_rhs(rhs, k).map(|m| (k.clone(), m))
                }
                _ => None,
            }) else {
                idx += 1;
                continue;
            };

            let total_reads = rw.usage[&k].reads;
            let mut target_if: Option<usize> = None;
            let scan_end = block.len().min(idx + 5);
            for (j, stmt) in block.iter().enumerate().take(scan_end).skip(idx + 1) {
                if matches!(stmt, Stmt::If(_, _, Some(_))) {
                    target_if = Some(j);
                    break;
                }
                if !is_safe_offset_intervening_stmt(
                    stmt,
                    &k,
                    &matched.base_root,
                    matched.delta_ident.as_deref(),
                ) {
                    break;
                }
            }
            let Some(if_idx) = target_if else {
                idx += 1;
                continue;
            };

            let slot_name = if matched.base_is_member {
                k.as_str()
            } else {
                matched.base_root.as_str()
            };

            let can_sink = match &block[if_idx] {
                Stmt::If(cond, then_b, Some(else_b)) => {
                    let cond_reads = count_ident_reads_expr_local(cond, &k);
                    let else_reads = count_ident_reads_stmts_local(else_b, &k);
                    cond_reads > 0
                        && cond_reads + else_reads == total_reads
                        && count_ident_reads_stmts_local(then_b, &k) == 0
                        && validate_guarded_offset_cond(
                            cond,
                            &k,
                            slot_name,
                            matched.delta_ident.as_deref(),
                        )
                }
                _ => false,
            };
            if !can_sink {
                idx += 1;
                continue;
            }

            if let Stmt::If(cond, _, Some(else_b)) = &mut block[if_idx] {
                rewrite_guarded_offset_cond(cond, &k, slot_name, &matched.delta);
                if count_ident_reads_stmts_local(else_b, &k) > 0 {
                    let mat =
                        materialize_offset_expr(slot_name, &matched.delta, matched.keep_scale);
                    else_b.insert(0, jsast::assign_stmt(AssignTarget::ident(k.clone()), mat));
                }
            }
            if matched.base_is_member {
                block[idx] = jsast::assign_stmt(AssignTarget::ident(k), matched.base);
                idx += 1;
            } else {
                block.remove(idx);
            }
            changed = true;
        }
    });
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

    #[test]
    fn linear_prop_local_lits_handles_chains_seq_and_soundness_barriers() {
        // 1. Transitive literal chain + Seq extraction + self-read inside Seq stays intact.
        let mut body = vec![
            jsast::lets(vec![
                ("a".into(), None),
                ("b".into(), None),
                ("c".into(), None),
                ("s1".into(), None),
                ("s2".into(), None),
                ("seq_used".into(), None),
                ("shadowed".into(), None),
                ("captured".into(), None),
            ]),
            jsast::assign_stmt(AssignTarget::ident("a"), Expr::Num(7.0)),
            jsast::assign_stmt(AssignTarget::ident("b"), jsast::id("a")),
            jsast::assign_stmt(
                AssignTarget::ident("c"),
                jsast::unary(UnOp::Neg, jsast::id("b")),
            ),
            // Seq with two independent literals + one self-read in same Seq (must keep `seq_used`).
            Stmt::ExprStmt(jsast::seq(vec![
                jsast::assign(AssignTarget::ident("s1"), Expr::Num(10.0)),
                jsast::assign(AssignTarget::ident("seq_used"), Expr::Num(20.0)),
                jsast::call(jsast::id("sink"), vec![jsast::id("seq_used")]),
                jsast::assign(AssignTarget::ident("s2"), Expr::Num(30.0)),
            ])),
            // Catch-shadowed local and closure-captured local must NOT propagate.
            jsast::assign_stmt(AssignTarget::ident("shadowed"), Expr::Num(42.0)),
            Stmt::TryCatch {
                body: vec![jsast::expr_stmt(jsast::call(
                    jsast::id("sink"),
                    vec![jsast::id("shadowed")],
                ))],
                binding: "shadowed".to_owned(),
                handler: vec![jsast::expr_stmt(jsast::call(
                    jsast::id("sink"),
                    vec![jsast::id("shadowed")],
                ))],
            },
            jsast::assign_stmt(AssignTarget::ident("captured"), Expr::Num(99.0)),
            jsast::expr_stmt(jsast::call(
                jsast::id("sink"),
                vec![Expr::Arrow(
                    vec![],
                    ArrowBody::Expr(Box::new(jsast::id("captured"))),
                )],
            )),
            Stmt::Return(Some(jsast::array(vec![
                jsast::id("c"),
                jsast::id("s1"),
                jsast::id("s2"),
                jsast::id("seq_used"),
            ]))),
        ];
        let uninit: HashSet<String> = [
            "a", "b", "c", "s1", "s2", "seq_used", "shadowed", "captured",
        ]
        .into_iter()
        .map(str::to_owned)
        .collect();
        let changed = fold_constants_and_switches(&mut body, &uninit, &uninit);
        assert!(changed);
        let js = jsast::stmt_to_string(&jsast::function("lit_linear", vec![], body));
        assert!(
            js.contains("return [-7, 10, 30, seq_used];"),
            "transitive literal chain & independent Seq literals must fold:\n{js}"
        );
        assert!(
            !js.contains("a =")
                && !js.contains("b =")
                && !js.contains("c =")
                && !js.contains("s1 =")
                && !js.contains("s2 ="),
            "propagated literal assigns must be removed:\n{js}"
        );
        assert!(
            js.contains("shadowed = 42;") && js.contains("captured = 99;"),
            "catch-shadowed and closure-captured locals must NOT be propagated:\n{js}"
        );
    }

    #[test]
    fn linear_cleanup_dead_local_assigns_preserves_chains_overwrites_closures_and_try_catch() {
        let mut body = vec![
            jsast::lets(vec![
                ("a".into(), None),
                ("b".into(), None),
                ("c".into(), None),
                ("d".into(), None),
                ("e".into(), None),
                ("f".into(), None),
                ("g".into(), None),
                ("h".into(), None),
                ("k".into(), None),
                ("dead".into(), None),
            ]),
            jsast::loop_forever(
                "L0",
                vec![
                    // 0. Dead pure assign dropped in Round 1.
                    jsast::assign_stmt(AssignTarget::ident("dead"), Expr::Num(123.0)),
                    // 1. Clean transitive chain `b = a; c = b; sink(c);` -> `sink(a);`.
                    jsast::assign_stmt(AssignTarget::ident("b"), jsast::id("a")),
                    jsast::assign_stmt(AssignTarget::ident("c"), jsast::id("b")),
                    jsast::expr_stmt(jsast::call(jsast::id("sink"), vec![jsast::id("c")])),
                    // 2. Chained copy where original source `a` is overwritten BEFORE final read:
                    //    `d = a; e = d; a = 99; sink(e);` -> `d` propagates into `e = a`,
                    //    then `e = a` MUST stay because `a = 99` occurs before `sink(e)`!
                    jsast::assign_stmt(AssignTarget::ident("d"), jsast::id("a")),
                    jsast::assign_stmt(AssignTarget::ident("e"), jsast::id("d")),
                    jsast::assign_stmt(AssignTarget::ident("a"), Expr::Num(99.0)),
                    jsast::expr_stmt(jsast::call(jsast::id("sink"), vec![jsast::id("e")])),
                    // 3. Copy across a nested arrow must NOT propagate (`f = a; mk(() => {}); sink(f);`).
                    jsast::assign_stmt(AssignTarget::ident("f"), jsast::id("a")),
                    jsast::expr_stmt(jsast::call(
                        jsast::id("mk"),
                        vec![Expr::Arrow(
                            vec![],
                            ArrowBody::Expr(Box::new(Expr::Num(1.0))),
                        )],
                    )),
                    jsast::expr_stmt(jsast::call(jsast::id("sink"), vec![jsast::id("f")])),
                    // 4. Copy whose source is shadowed by `catch (a)` in the window must NOT propagate.
                    jsast::assign_stmt(AssignTarget::ident("g"), jsast::id("a")),
                    Stmt::TryCatch {
                        body: vec![jsast::expr_stmt(jsast::call(
                            jsast::id("may_throw"),
                            vec![],
                        ))],
                        binding: "a".to_owned(),
                        handler: vec![jsast::expr_stmt(jsast::call(
                            jsast::id("sink"),
                            vec![jsast::id("g")],
                        ))],
                    },
                    // 5. Copy whose source is overwritten inside a nested loop in the window must NOT propagate.
                    jsast::assign_stmt(AssignTarget::ident("h"), jsast::id("a")),
                    jsast::while_(
                        jsast::id("cond"),
                        vec![
                            jsast::expr_stmt(jsast::call(jsast::id("sink"), vec![jsast::id("h")])),
                            jsast::assign_stmt(AssignTarget::ident("a"), Expr::Num(0.0)),
                        ],
                    ),
                    // 6. Copy whose source is overwritten AFTER `last_read_excl` DOES propagate.
                    jsast::assign_stmt(AssignTarget::ident("k"), jsast::id("a")),
                    jsast::expr_stmt(jsast::call(jsast::id("sink"), vec![jsast::id("k")])),
                    jsast::assign_stmt(AssignTarget::ident("a"), Expr::Num(5.0)),
                    jsast::break_("L0"),
                ],
            ),
        ];
        let locals: HashSet<String> = ["a", "b", "c", "d", "e", "f", "g", "h", "k", "dead", "cond"]
            .into_iter()
            .map(str::to_owned)
            .collect();
        let changed = cleanup_dead_local_assigns(&mut body, &locals);
        assert!(changed);
        let js = jsast::stmt_to_string(&jsast::function("copy_linear", vec!["cond".into()], body));
        assert!(
            !js.contains("dead ="),
            "dead pure assign must be removed:\n{js}"
        );
        assert!(
            !js.contains("b =")
                && !js.contains("c =")
                && !js.contains("d =")
                && !js.contains("k ="),
            "valid single-write copies (including expired k) must propagate:\n{js}"
        );
        assert!(
            js.contains("e = a;") && js.contains("sink(e);"),
            "chained copy before overwrite of root source `a` must keep `e = a;`:\n{js}"
        );
        assert!(
            js.contains("f = a;") && js.contains("sink(f);"),
            "copy across nested arrow must not propagate:\n{js}"
        );
        assert!(
            js.contains("g = a;") && js.contains("sink(g);"),
            "copy across catch-shadowed source must not propagate:\n{js}"
        );
        assert!(
            js.contains("h = a;") && js.contains("sink(h);"),
            "copy whose source is written in inner loop must not propagate:\n{js}"
        );
    }

    #[test]
    fn literal_inlining_thresholds_exempt_single_digit_and_bound_two_digit_and_neg_zero() {
        for n in 0..=9 {
            assert!(
                is_lit_worth_inlining(&SimpleLit::Num(f64::from(n)), 50),
                "single-digit {n} must inline regardless of read count"
            );
        }
        assert!(
            !is_lit_worth_inlining(&SimpleLit::Num(-0.0), 7),
            "-0.0 must not bypass the default read-count threshold"
        );
        assert!(is_lit_worth_inlining(&SimpleLit::Num(12.0), 10));
        assert!(!is_lit_worth_inlining(&SimpleLit::Num(12.0), 11));
        assert!(is_lit_worth_inlining(&SimpleLit::Num(99.0), 10));
        assert!(!is_lit_worth_inlining(&SimpleLit::Num(100.0), 7));

        let mut body = vec![
            jsast::lets(vec![
                ("d1".into(), None),
                ("d2".into(), None),
                ("d2_many".into(), None),
            ]),
            jsast::assign_stmt(AssignTarget::ident("d1"), Expr::Num(4.0)),
            jsast::assign_stmt(AssignTarget::ident("d2"), Expr::Num(12.0)),
            jsast::assign_stmt(AssignTarget::ident("d2_many"), Expr::Num(16.0)),
        ];
        for _ in 0..11 {
            body.push(jsast::expr_stmt(jsast::call(
                jsast::id("use"),
                vec![jsast::id("d1"), jsast::id("d2_many")],
            )));
        }
        for _ in 0..10 {
            body.push(jsast::expr_stmt(jsast::call(
                jsast::id("use2"),
                vec![jsast::id("d2")],
            )));
        }
        let uninit: HashSet<String> = ["d1", "d2", "d2_many"]
            .into_iter()
            .map(str::to_owned)
            .collect();
        fold_constants_and_switches(&mut body, &uninit, &uninit);
        let js = jsast::stmt_to_string(&jsast::function("lit_thresh", vec![], body));
        assert!(
            !js.contains("d1 = 4") && !js.contains("d2 = 12"),
            "single-digit (11 reads) and 2-digit (10 reads) should propagate:\n{js}"
        );
        assert!(
            js.contains("d2_many = 16"),
            "2-digit literal with 11 reads must stay hoisted:\n{js}"
        );
    }

    #[test]
    fn pass_a_removes_dead_write_only_obj_fields_and_fails_closed_on_escapes_and_reads() {
        // Positive: dead self-updating `position` and pure overwrite `flag` removed; `array` kept.
        let mut body = vec![
            jsast::lets(vec![("g".into(), None), ("h".into(), None)]),
            jsast::assign_stmt(
                AssignTarget::ident("g"),
                jsast::object_of(vec![
                    (
                        "array",
                        jsast::new(jsast::id("Uint8Array"), vec![Expr::Num(64.0)]),
                    ),
                    ("position", Expr::Num(0.0)),
                    ("flag", Expr::Bool(false)),
                ]),
            ),
            jsast::assign_stmt(AssignTarget::ident("h"), Expr::Num(0.0)),
            jsast::while_(
                jsast::binary(BinOp::StrictNe, jsast::id("h"), Expr::Num(64.0)),
                vec![
                    jsast::assign_stmt(
                        AssignTarget::Index(
                            Box::new(jsast::id("g")),
                            Box::new(jsast::string("position")),
                        ),
                        jsast::binary(
                            BinOp::UShr,
                            jsast::binary(
                                BinOp::Add,
                                Expr::Index(
                                    Box::new(jsast::id("g")),
                                    Box::new(jsast::string("position")),
                                ),
                                Expr::Num(1.0),
                            ),
                            Expr::Num(0.0),
                        ),
                    ),
                    jsast::assign_stmt(
                        AssignTarget::member(jsast::id("g"), "flag"),
                        Expr::Bool(true),
                    ),
                    jsast::assign_stmt(
                        AssignTarget::ident("h"),
                        jsast::binary(
                            BinOp::UShr,
                            jsast::binary(BinOp::Add, jsast::id("h"), Expr::Num(1.0)),
                            Expr::Num(0.0),
                        ),
                    ),
                ],
            ),
            Stmt::Return(Some(jsast::member(jsast::id("g"), "array"))),
        ];
        let locals: HashSet<String> = ["g", "h"].into_iter().map(str::to_owned).collect();
        assert!(remove_dead_write_only_obj_fields(&mut body, &locals));
        let js = jsast::stmt_to_string(&jsast::function("pass_a_pos", vec![], body));
        assert!(
            !js.contains("g[\"position\"] =")
                && !js.contains("g.position =")
                && !js.contains("g.flag ="),
            "dead write-only fields must be stripped:\n{js}"
        );
        assert!(
            js.contains("return g.array;"),
            "live `g.array` read must stay intact:\n{js}"
        );

        // Negative: escaping `g`, method call `g.fn()`, live read, and impure RHS fail closed.
        let mut neg = vec![
            jsast::lets(vec![
                ("esc".into(), None),
                ("meth".into(), None),
                ("impure".into(), None),
                ("nonnum".into(), None),
            ]),
            jsast::assign_stmt(
                AssignTarget::ident("esc"),
                jsast::object_of(vec![("p", Expr::Num(0.0))]),
            ),
            jsast::assign_stmt(AssignTarget::member(jsast::id("esc"), "p"), Expr::Num(1.0)),
            jsast::expr_stmt(jsast::call(jsast::id("sink"), vec![jsast::id("esc")])),
            jsast::assign_stmt(
                AssignTarget::ident("meth"),
                jsast::object_of(vec![("p", Expr::Num(0.0)), ("f", jsast::id("cb"))]),
            ),
            jsast::assign_stmt(AssignTarget::member(jsast::id("meth"), "p"), Expr::Num(1.0)),
            jsast::expr_stmt(jsast::method_call(jsast::id("meth"), "f", vec![])),
            jsast::assign_stmt(
                AssignTarget::ident("impure"),
                jsast::object_of(vec![("p", Expr::Num(0.0))]),
            ),
            jsast::assign_stmt(
                AssignTarget::member(jsast::id("impure"), "p"),
                jsast::call(jsast::id("side_effect"), vec![]),
            ),
            jsast::assign_stmt(
                AssignTarget::ident("nonnum"),
                jsast::object_of(vec![("p", jsast::id("unk"))]),
            ),
            jsast::assign_stmt(
                AssignTarget::member(jsast::id("nonnum"), "p"),
                jsast::binary(
                    BinOp::Add,
                    jsast::member(jsast::id("nonnum"), "p"),
                    Expr::Num(1.0),
                ),
            ),
        ];
        let neg_locals: HashSet<String> = ["esc", "meth", "impure", "nonnum", "cb", "unk"]
            .into_iter()
            .map(str::to_owned)
            .collect();
        assert!(
            !remove_dead_write_only_obj_fields(&mut neg, &neg_locals),
            "escaping, method-called, impure-RHS, and non-numeric self-updating fields must fail closed"
        );
    }

    #[test]
    fn pass_b_elides_fresh_typed_array_zero_fill_loops_and_consecutive_loops() {
        let mk_zero_loop = |arr: &str, idx: &str, sec: Option<&str>, len: f64| {
            let mut stmts = vec![
                jsast::assign_stmt(
                    AssignTarget::index(jsast::id(arr), jsast::id(idx)),
                    Expr::Num(0.0),
                ),
                jsast::assign_stmt(
                    AssignTarget::ident(idx),
                    jsast::binary(
                        BinOp::UShr,
                        jsast::binary(BinOp::Add, jsast::id(idx), Expr::Num(1.0)),
                        Expr::Num(0.0),
                    ),
                ),
            ];
            if let Some(m) = sec {
                stmts.push(jsast::assign_stmt(
                    AssignTarget::ident(m),
                    jsast::binary(
                        BinOp::BitOr,
                        jsast::binary(BinOp::Add, jsast::id(m), Expr::Num(1.0)),
                        Expr::Num(0.0),
                    ),
                ));
            }
            jsast::while_(
                jsast::binary(BinOp::StrictNe, jsast::id(idx), Expr::Num(len)),
                stmts,
            )
        };

        // 1. Two consecutive zero-fill loops sharing `h` and dead secondary `m` (one labeled `for(;;)`).
        let mut body = vec![
            jsast::lets(vec![
                ("g1".into(), None),
                ("g2".into(), None),
                ("t1".into(), None),
                ("t2".into(), None),
                ("h".into(), None),
                ("m".into(), None),
            ]),
            jsast::assign_stmt(
                AssignTarget::ident("g1"),
                jsast::object_of(vec![(
                    "array",
                    jsast::new(jsast::id("Uint8Array"), vec![Expr::Num(64.0)]),
                )]),
            ),
            jsast::assign_stmt(
                AssignTarget::ident("t1"),
                jsast::member(jsast::id("g1"), "array"),
            ),
            jsast::assign_stmt(AssignTarget::ident("h"), Expr::Num(0.0)),
            jsast::assign_stmt(AssignTarget::ident("m"), Expr::Num(0.0)),
            mk_zero_loop("t1", "h", Some("m"), 64.0),
            jsast::assign_stmt(
                AssignTarget::ident("g2"),
                jsast::object_of(vec![(
                    "array",
                    jsast::new(jsast::id("Uint8Array"), vec![Expr::Num(64.0)]),
                )]),
            ),
            jsast::assign_stmt(
                AssignTarget::ident("t2"),
                jsast::member(jsast::id("g2"), "array"),
            ),
            jsast::assign_stmt(AssignTarget::ident("h"), Expr::Num(0.0)),
            jsast::assign_stmt(AssignTarget::ident("m"), Expr::Num(0.0)),
            jsast::loop_forever(
                "L0",
                vec![jsast::if_else(
                    jsast::binary(BinOp::StrictNe, jsast::id("h"), Expr::Num(64.0)),
                    vec![
                        jsast::assign_stmt(
                            AssignTarget::index(jsast::id("t2"), jsast::id("h")),
                            Expr::Num(0.0),
                        ),
                        jsast::assign_stmt(
                            AssignTarget::ident("h"),
                            jsast::binary(
                                BinOp::UShr,
                                jsast::binary(BinOp::Add, jsast::id("h"), Expr::Num(1.0)),
                                Expr::Num(0.0),
                            ),
                        ),
                        jsast::assign_stmt(
                            AssignTarget::ident("m"),
                            jsast::binary(
                                BinOp::BitOr,
                                jsast::binary(BinOp::Add, jsast::id("m"), Expr::Num(1.0)),
                                Expr::Num(0.0),
                            ),
                        ),
                    ],
                    vec![jsast::break_("L0")],
                )],
            ),
            Stmt::Return(Some(jsast::array(vec![
                jsast::member(jsast::id("g1"), "array"),
                jsast::member(jsast::id("g2"), "array"),
            ]))),
        ];
        let locals: HashSet<String> = ["g1", "g2", "t1", "t2", "h", "m"]
            .into_iter()
            .map(str::to_owned)
            .collect();
        assert!(elide_fresh_typed_array_zero_fill_loops(&mut body, &locals));
        let js = jsast::stmt_to_string(&jsast::function("pass_b_two_loops", vec![], body));
        assert!(
            !js.contains("while") && !js.contains("for (;;)"),
            "both redundant zero-fill loops must be deleted:\n{js}"
        );

        // 2. Live induction variable `h` -> loop replaced with `h = 32;`.
        let mut live_idx = vec![
            jsast::lets(vec![("arr".into(), None), ("h".into(), None)]),
            jsast::assign_stmt(
                AssignTarget::ident("arr"),
                jsast::new(jsast::id("Uint32Array"), vec![Expr::Num(32.0)]),
            ),
            jsast::assign_stmt(AssignTarget::ident("h"), Expr::Num(0.0)),
            mk_zero_loop("arr", "h", None, 32.0),
            Stmt::Return(Some(jsast::array(vec![jsast::id("arr"), jsast::id("h")]))),
        ];
        let live_locals: HashSet<String> = ["arr", "h"].into_iter().map(str::to_owned).collect();
        assert!(elide_fresh_typed_array_zero_fill_loops(
            &mut live_idx,
            &live_locals
        ));
        let js_live = jsast::stmt_to_string(&jsast::function("pass_b_live_idx", vec![], live_idx));
        assert!(
            !js_live.contains("while") && js_live.contains("h = 32;"),
            "loop with live `h` must be replaced with `h = 32;`:\n{js_live}"
        );
    }

    #[test]
    fn pass_b_fails_closed_on_nonzero_fill_float_typed_array_mutation_and_live_secondary() {
        let mk_loop = |arr: &str, fill_val: f64, bound: f64| {
            jsast::while_(
                jsast::binary(BinOp::StrictNe, jsast::id("h"), Expr::Num(bound)),
                vec![
                    jsast::assign_stmt(
                        AssignTarget::index(jsast::id(arr), jsast::id("h")),
                        Expr::Num(fill_val),
                    ),
                    jsast::assign_stmt(
                        AssignTarget::ident("h"),
                        jsast::binary(
                            BinOp::UShr,
                            jsast::binary(BinOp::Add, jsast::id("h"), Expr::Num(1.0)),
                            Expr::Num(0.0),
                        ),
                    ),
                ],
            )
        };
        let locals: HashSet<String> = ["arr", "h", "m"].into_iter().map(str::to_owned).collect();

        // Non-zero fill value `1`.
        let mut nonzero = vec![
            jsast::lets(vec![("arr".into(), None), ("h".into(), None)]),
            jsast::assign_stmt(
                AssignTarget::ident("arr"),
                jsast::new(jsast::id("Uint8Array"), vec![Expr::Num(16.0)]),
            ),
            jsast::assign_stmt(AssignTarget::ident("h"), Expr::Num(0.0)),
            mk_loop("arr", 1.0, 16.0),
            Stmt::Return(Some(jsast::id("arr"))),
        ];
        assert!(!elide_fresh_typed_array_zero_fill_loops(
            &mut nonzero,
            &locals
        ));

        // `Float64Array` excluded for `-0.0` safety.
        let mut f64_arr = vec![
            jsast::lets(vec![("arr".into(), None), ("h".into(), None)]),
            jsast::assign_stmt(
                AssignTarget::ident("arr"),
                jsast::new(jsast::id("Float64Array"), vec![Expr::Num(16.0)]),
            ),
            jsast::assign_stmt(AssignTarget::ident("h"), Expr::Num(0.0)),
            mk_loop("arr", 0.0, 16.0),
            Stmt::Return(Some(jsast::id("arr"))),
        ];
        assert!(!elide_fresh_typed_array_zero_fill_loops(
            &mut f64_arr,
            &locals
        ));

        // Array mutated before loop.
        let mut pre_mut = vec![
            jsast::lets(vec![("arr".into(), None), ("h".into(), None)]),
            jsast::assign_stmt(
                AssignTarget::ident("arr"),
                jsast::new(jsast::id("Uint8Array"), vec![Expr::Num(16.0)]),
            ),
            jsast::assign_stmt(
                AssignTarget::index(jsast::id("arr"), Expr::Num(0.0)),
                Expr::Num(7.0),
            ),
            jsast::assign_stmt(AssignTarget::ident("h"), Expr::Num(0.0)),
            mk_loop("arr", 0.0, 16.0),
            Stmt::Return(Some(jsast::id("arr"))),
        ];
        assert!(!elide_fresh_typed_array_zero_fill_loops(
            &mut pre_mut,
            &locals
        ));

        // Live secondary counter `m`.
        let mut live_sec = vec![
            jsast::lets(vec![
                ("arr".into(), None),
                ("h".into(), None),
                ("m".into(), None),
            ]),
            jsast::assign_stmt(
                AssignTarget::ident("arr"),
                jsast::new(jsast::id("Uint8Array"), vec![Expr::Num(16.0)]),
            ),
            jsast::assign_stmt(AssignTarget::ident("h"), Expr::Num(0.0)),
            jsast::assign_stmt(AssignTarget::ident("m"), Expr::Num(0.0)),
            jsast::while_(
                jsast::binary(BinOp::StrictNe, jsast::id("h"), Expr::Num(16.0)),
                vec![
                    jsast::assign_stmt(
                        AssignTarget::index(jsast::id("arr"), jsast::id("h")),
                        Expr::Num(0.0),
                    ),
                    jsast::assign_stmt(
                        AssignTarget::ident("h"),
                        jsast::binary(
                            BinOp::UShr,
                            jsast::binary(BinOp::Add, jsast::id("h"), Expr::Num(1.0)),
                            Expr::Num(0.0),
                        ),
                    ),
                    jsast::assign_stmt(
                        AssignTarget::ident("m"),
                        jsast::binary(
                            BinOp::BitOr,
                            jsast::binary(BinOp::Add, jsast::id("m"), Expr::Num(1.0)),
                            Expr::Num(0.0),
                        ),
                    ),
                ],
            ),
            Stmt::Return(Some(jsast::id("m"))),
        ];
        assert!(!elide_fresh_typed_array_zero_fill_loops(
            &mut live_sec,
            &locals
        ));
    }

    #[test]
    fn pass_c_and_combined_pipeline_elide_obj_field_guarded_pod_flat_and_maybe_uninit_slices() {
        let mk_maybe_uninit_slice = |var: &str| {
            jsast::cond(
                jsast::binary(BinOp::StrictNe, jsast::id(var), jsast::undefined()),
                jsast::method_call(jsast::id(var), "slice", vec![]),
                jsast::undefined(),
            )
        };
        let mk_ta_guard = |buf: Expr| {
            jsast::binary(
                BinOp::And,
                jsast::call(
                    jsast::member(jsast::id("ArrayBuffer"), "isView"),
                    vec![buf.clone()],
                ),
                jsast::binary(
                    BinOp::StrictEq,
                    jsast::member(buf, "constructor"),
                    jsast::id("Uint8Array"),
                ),
            )
        };

        // 1. Full end-to-end Pass A + B + C: dead `g["position"]` + zero-fill loop + `n !== void 0 ? n.slice() : void 0`.
        let mut combined = vec![
            jsast::lets(vec![
                ("g".into(), None),
                ("t".into(), None),
                ("h".into(), None),
                ("m".into(), None),
                ("n".into(), None),
                ("p".into(), None),
            ]),
            jsast::assign_stmt(
                AssignTarget::ident("g"),
                jsast::object_of(vec![
                    (
                        "array",
                        jsast::new(jsast::id("Uint8Array"), vec![Expr::Num(64.0)]),
                    ),
                    ("position", Expr::Num(0.0)),
                ]),
            ),
            jsast::assign_stmt(
                AssignTarget::ident("t"),
                jsast::member(jsast::id("g"), "array"),
            ),
            jsast::assign_stmt(AssignTarget::ident("h"), Expr::Num(0.0)),
            jsast::assign_stmt(AssignTarget::ident("m"), Expr::Num(0.0)),
            jsast::while_(
                jsast::binary(BinOp::StrictNe, jsast::id("h"), Expr::Num(64.0)),
                vec![
                    jsast::assign_stmt(
                        AssignTarget::index(jsast::id("t"), jsast::id("h")),
                        Expr::Num(0.0),
                    ),
                    jsast::assign_stmt(
                        AssignTarget::Index(
                            Box::new(jsast::id("g")),
                            Box::new(jsast::string("position")),
                        ),
                        jsast::binary(
                            BinOp::UShr,
                            jsast::binary(
                                BinOp::Add,
                                Expr::Index(
                                    Box::new(jsast::id("g")),
                                    Box::new(jsast::string("position")),
                                ),
                                Expr::Num(1.0),
                            ),
                            Expr::Num(0.0),
                        ),
                    ),
                    jsast::assign_stmt(
                        AssignTarget::ident("h"),
                        jsast::binary(
                            BinOp::UShr,
                            jsast::binary(BinOp::Add, jsast::id("h"), Expr::Num(1.0)),
                            Expr::Num(0.0),
                        ),
                    ),
                    jsast::assign_stmt(
                        AssignTarget::ident("m"),
                        jsast::binary(
                            BinOp::BitOr,
                            jsast::binary(BinOp::Add, jsast::id("m"), Expr::Num(1.0)),
                            Expr::Num(0.0),
                        ),
                    ),
                ],
            ),
            jsast::assign_stmt(
                AssignTarget::ident("n"),
                jsast::member(jsast::id("g"), "array"),
            ),
            jsast::assign_stmt(AssignTarget::ident("p"), mk_maybe_uninit_slice("n")),
            Stmt::Return(Some(jsast::id("p"))),
        ];
        let comb_locals: HashSet<String> = ["g", "t", "h", "m", "n", "p"]
            .into_iter()
            .map(str::to_owned)
            .collect();
        fold_constants_and_switches(&mut combined, &comb_locals, &comb_locals);
        let js_comb = jsast::stmt_to_string(&jsast::function("combined_abc", vec![], combined));
        assert!(
            !js_comb.contains("while")
                && !js_comb.contains(".slice()")
                && !js_comb.contains("position\" =")
                && !js_comb.contains("g.position =")
                && js_comb.contains("p = n;"),
            "Pass A + B + C must remove position writes, zero-fill loop, and MaybeUninit slice:\n{js_comb}"
        );

        // 2. Guarded PodFlat window read (`new Uint8Array(__rt.read_array(...))` slow branch) + MaybeUninit slice.
        let p_buf = jsast::member(jsast::id("ptr"), ptr::BUF);
        let p_off = jsast::member(jsast::id("ptr"), ptr::OFF);
        let guarded_detached = jsast::cond(
            mk_ta_guard(p_buf.clone()),
            jsast::method_call(
                p_buf,
                "slice",
                vec![
                    p_off.clone(),
                    jsast::binary(BinOp::Add, p_off, Expr::Num(64.0)),
                ],
            ),
            jsast::new(
                jsast::id("Uint8Array"),
                vec![jsast::call(
                    jsast::member(jsast::id("__rt"), ShimHelper::ReadArray.name()),
                    vec![jsast::id("ptr"), Expr::Num(64.0)],
                )],
            ),
        );
        let mut pod_body = vec![
            jsast::lets(vec![("n".into(), None), ("q".into(), None)]),
            jsast::assign_stmt(AssignTarget::ident("n"), guarded_detached),
            jsast::assign_stmt(AssignTarget::ident("q"), mk_maybe_uninit_slice("n")),
            Stmt::Return(Some(jsast::id("q"))),
        ];
        let pod_locals: HashSet<String> =
            ["ptr", "n", "q"].into_iter().map(str::to_owned).collect();
        assert!(elide_dead_source_slices(&mut pod_body, &pod_locals));
        let js_pod = jsast::stmt_to_string(&jsast::function(
            "pod_flat_slice",
            vec!["ptr".into()],
            pod_body,
        ));
        assert!(
            js_pod.contains("q = n;") && !js_pod.contains("n.slice()"),
            "guarded detached PodFlat window read should elide MaybeUninit slice:\n{js_pod}"
        );
    }

    #[test]
    fn pass_c_fails_closed_on_alias_mutation_escape_maybe_undefined_and_uncloned_read_array() {
        let mk_maybe_uninit_slice = |var: &str| {
            jsast::cond(
                jsast::binary(BinOp::StrictNe, jsast::id(var), jsast::undefined()),
                jsast::method_call(jsast::id(var), "slice", vec![]),
                jsast::undefined(),
            )
        };
        let locals: HashSet<String> = ["g", "t", "n", "p", "c", "ptr", "k"]
            .into_iter()
            .map(str::to_owned)
            .collect();

        // 1. Alias `t = g.array` mutated AFTER `p = n.slice()`.
        let mut alias_mut = vec![
            jsast::lets(vec![
                ("g".into(), None),
                ("t".into(), None),
                ("n".into(), None),
                ("p".into(), None),
            ]),
            jsast::assign_stmt(
                AssignTarget::ident("g"),
                jsast::object_of(vec![(
                    "array",
                    jsast::new(jsast::id("Uint8Array"), vec![Expr::Num(64.0)]),
                )]),
            ),
            jsast::assign_stmt(
                AssignTarget::ident("t"),
                jsast::member(jsast::id("g"), "array"),
            ),
            jsast::assign_stmt(
                AssignTarget::ident("n"),
                jsast::member(jsast::id("g"), "array"),
            ),
            jsast::assign_stmt(
                AssignTarget::ident("p"),
                jsast::method_call(jsast::id("n"), "slice", vec![]),
            ),
            jsast::assign_stmt(
                AssignTarget::index(jsast::id("t"), Expr::Num(0.0)),
                Expr::Num(99.0),
            ),
            Stmt::Return(Some(jsast::id("p"))),
        ];
        assert!(
            !elide_dead_source_slices(&mut alias_mut, &locals),
            "mutation of sibling alias `t` after `.slice()` must preserve `.slice()`"
        );

        // 2. `g` escapes after `.slice()`.
        let mut obj_esc = vec![
            jsast::lets(vec![
                ("g".into(), None),
                ("n".into(), None),
                ("p".into(), None),
            ]),
            jsast::assign_stmt(
                AssignTarget::ident("g"),
                jsast::object_of(vec![(
                    "array",
                    jsast::new(jsast::id("Uint8Array"), vec![Expr::Num(64.0)]),
                )]),
            ),
            jsast::assign_stmt(
                AssignTarget::ident("n"),
                jsast::member(jsast::id("g"), "array"),
            ),
            jsast::assign_stmt(
                AssignTarget::ident("p"),
                jsast::method_call(jsast::id("n"), "slice", vec![]),
            ),
            Stmt::Return(Some(jsast::array(vec![jsast::id("p"), jsast::id("g")]))),
        ];
        assert!(
            !elide_dead_source_slices(&mut obj_esc, &locals),
            "escaping owning object literal `g` must preserve `.slice()`"
        );

        // 3. `n` conditionally initialized (potentially `undefined` at ternary).
        let mut maybe_undef = vec![
            jsast::lets(vec![("n".into(), None), ("p".into(), None)]),
            jsast::if_(
                jsast::id("c"),
                vec![jsast::assign_stmt(
                    AssignTarget::ident("n"),
                    jsast::new(jsast::id("Uint8Array"), vec![Expr::Num(64.0)]),
                )],
            ),
            jsast::assign_stmt(AssignTarget::ident("p"), mk_maybe_uninit_slice("n")),
            Stmt::Return(Some(jsast::id("p"))),
        ];
        assert!(
            !elide_dead_source_slices(&mut maybe_undef, &locals),
            "conditionally initialized `n` may be undefined and must not drop the guard"
        );

        // 4. Guarded read whose slow branch returns uncloned `read_array` (aliases plain slots!).
        let p_buf = jsast::member(jsast::id("ptr"), ptr::BUF);
        let p_off = jsast::member(jsast::id("ptr"), ptr::OFF);
        let uncloned_slow = jsast::seq(vec![
            jsast::assign(
                AssignTarget::ident("k"),
                jsast::call(
                    jsast::member(jsast::id("__rt"), ShimHelper::ReadArray.name()),
                    vec![jsast::id("ptr"), Expr::Num(64.0)],
                ),
            ),
            jsast::cond(
                jsast::call(
                    jsast::member(jsast::id("ArrayBuffer"), "isView"),
                    vec![jsast::id("k")],
                ),
                jsast::id("k"),
                jsast::new(jsast::id("Uint8Array"), vec![jsast::id("k")]),
            ),
        ]);
        let guarded_aliased = jsast::cond(
            jsast::binary(
                BinOp::And,
                jsast::call(
                    jsast::member(jsast::id("ArrayBuffer"), "isView"),
                    vec![p_buf.clone()],
                ),
                jsast::binary(
                    BinOp::StrictEq,
                    jsast::member(p_buf.clone(), "constructor"),
                    jsast::id("Uint8Array"),
                ),
            ),
            jsast::method_call(
                p_buf,
                "slice",
                vec![
                    p_off.clone(),
                    jsast::binary(BinOp::Add, p_off, Expr::Num(64.0)),
                ],
            ),
            uncloned_slow,
        );
        let mut aliased_body = vec![
            jsast::lets(vec![
                ("n".into(), None),
                ("p".into(), None),
                ("k".into(), None),
            ]),
            jsast::assign_stmt(AssignTarget::ident("n"), guarded_aliased),
            jsast::assign_stmt(
                AssignTarget::ident("p"),
                jsast::method_call(jsast::id("n"), "slice", vec![]),
            ),
            Stmt::Return(Some(jsast::id("p"))),
        ];
        assert!(
            !elide_dead_source_slices(&mut aliased_body, &locals),
            "uncloned read_array slow branch may alias plain slots and must preserve `.slice()`"
        );
    }

    #[test]
    fn zero_fill_elision_handles_loc_zero_offset_and_return_exit_plus_single_field_unwrap() {
        let loc = || {
            Stmt::Loc(mires_jsast::jsast::Loc {
                file: std::sync::Arc::from("test.rs"),
                line: 1,
                col: 0,
            })
        };
        let locals: HashSet<String> = ["g", "t", "z", "h", "m", "n", "p"]
            .into_iter()
            .map(str::to_owned)
            .collect();

        // 1. Source-mapped (`Stmt::Loc`) zero-fill loop with `z + h` index (`z = 0`) and
        //    unconditional `Return` exit tail inside `LoopForever`, plus wrapper object unwrap.
        let mut body = vec![
            jsast::lets(vec![
                ("g".into(), None),
                ("t".into(), None),
                ("z".into(), None),
                ("h".into(), None),
                ("m".into(), None),
                ("n".into(), None),
            ]),
            loc(),
            jsast::assign_stmt(
                AssignTarget::ident("g"),
                jsast::object_of(vec![
                    (
                        "array",
                        jsast::new(jsast::id("Uint8Array"), vec![Expr::Num(16.0)]),
                    ),
                    ("position", Expr::Num(0.0)),
                ]),
            ),
            loc(),
            Stmt::ExprStmt(Expr::Seq(vec![
                jsast::assign(
                    AssignTarget::ident("t"),
                    jsast::member(jsast::id("g"), "array"),
                ),
                jsast::assign(AssignTarget::ident("z"), Expr::Num(0.0)),
            ])),
            jsast::assign_stmt(AssignTarget::ident("h"), Expr::Num(0.0)),
            jsast::assign_stmt(AssignTarget::ident("m"), Expr::Num(0.0)),
            loc(),
            Stmt::LoopForever(vec![
                loc(),
                jsast::if_else(
                    jsast::binary(BinOp::StrictNe, jsast::id("h"), Expr::Num(16.0)),
                    vec![
                        loc(),
                        jsast::assign_stmt(
                            AssignTarget::index(
                                jsast::id("t"),
                                jsast::binary(BinOp::Add, jsast::id("z"), jsast::id("h")),
                            ),
                            Expr::Num(0.0),
                        ),
                        jsast::assign_stmt(
                            AssignTarget::ident("h"),
                            jsast::binary(
                                BinOp::UShr,
                                jsast::binary(BinOp::Add, jsast::id("h"), Expr::Num(1.0)),
                                Expr::Num(0.0),
                            ),
                        ),
                        jsast::assign_stmt(
                            AssignTarget::ident("m"),
                            jsast::binary(
                                BinOp::BitOr,
                                jsast::binary(BinOp::Add, jsast::id("m"), Expr::Num(1.0)),
                                Expr::Num(0.0),
                            ),
                        ),
                    ],
                    vec![
                        loc(),
                        jsast::assign_stmt(
                            AssignTarget::ident("n"),
                            jsast::member(jsast::id("g"), "array"),
                        ),
                        Stmt::Return(Some(jsast::id("n"))),
                    ],
                ),
            ]),
        ];
        let uninit = locals.clone();
        fold_constants_and_switches(&mut body, &uninit, &locals);
        let js = jsast::stmt_to_string(&jsast::function("ret_exit_zero_fill", vec![], body));
        assert!(
            !js.contains("for (;;)")
                && !js.contains("position")
                && js.contains("g = new Uint8Array(16)"),
            "zero-fill loop with Stmt::Loc, zero offset, return exit, and wrapper object must collapse:\n{js}"
        );

        // 2. Fail closed when the zero-offset local `z` is mutated inside the loop.
        let mut mut_zero = vec![
            jsast::lets(vec![
                ("t".into(), None),
                ("z".into(), None),
                ("h".into(), None),
            ]),
            jsast::assign_stmt(
                AssignTarget::ident("t"),
                jsast::new(jsast::id("Uint8Array"), vec![Expr::Num(16.0)]),
            ),
            jsast::assign_stmt(AssignTarget::ident("z"), Expr::Num(0.0)),
            jsast::assign_stmt(AssignTarget::ident("h"), Expr::Num(0.0)),
            jsast::while_(
                jsast::binary(BinOp::StrictNe, jsast::id("h"), Expr::Num(16.0)),
                vec![
                    jsast::assign_stmt(
                        AssignTarget::index(
                            jsast::id("t"),
                            jsast::binary(BinOp::Add, jsast::id("z"), jsast::id("h")),
                        ),
                        Expr::Num(0.0),
                    ),
                    jsast::assign_stmt(
                        AssignTarget::ident("h"),
                        jsast::binary(BinOp::Add, jsast::id("h"), Expr::Num(1.0)),
                    ),
                    jsast::assign_stmt(
                        AssignTarget::ident("z"),
                        jsast::binary(
                            BinOp::BitOr,
                            jsast::binary(BinOp::Add, jsast::id("z"), Expr::Num(1.0)),
                            Expr::Num(0.0),
                        ),
                    ),
                ],
            ),
            Stmt::Return(Some(jsast::id("t"))),
        ];
        assert!(
            !elide_fresh_typed_array_zero_fill_loops(&mut mut_zero, &locals),
            "mutating zero-offset local `z` in loop must fail closed"
        );

        // 3. Preserve `h = 16;` when the `Return` exit tail reads the induction variable `h`.
        let mut live_idx_exit = vec![
            jsast::lets(vec![("t".into(), None), ("h".into(), None)]),
            jsast::assign_stmt(
                AssignTarget::ident("t"),
                jsast::new(jsast::id("Uint8Array"), vec![Expr::Num(16.0)]),
            ),
            jsast::assign_stmt(AssignTarget::ident("h"), Expr::Num(0.0)),
            Stmt::LoopForever(vec![jsast::if_else(
                jsast::binary(BinOp::StrictNe, jsast::id("h"), Expr::Num(16.0)),
                vec![
                    jsast::assign_stmt(
                        AssignTarget::index(jsast::id("t"), jsast::id("h")),
                        Expr::Num(0.0),
                    ),
                    jsast::assign_stmt(
                        AssignTarget::ident("h"),
                        jsast::binary(BinOp::Add, jsast::id("h"), Expr::Num(1.0)),
                    ),
                ],
                vec![Stmt::Return(Some(jsast::id("h")))],
            )]),
        ];
        assert!(elide_fresh_typed_array_zero_fill_loops(
            &mut live_idx_exit,
            &locals
        ));
        let js_live = jsast::stmt_to_string(&jsast::function("live_idx", vec![], live_idx_exit));
        assert!(
            !js_live.contains("for (;;)") && js_live.contains("h = 16;"),
            "live induction variable read in exit tail must emit `h = 16;`:\n{js_live}"
        );
    }

    #[test]
    fn zero_fill_elision_handles_slot_wrappers_and_sfp() {
        let mk_maybe_uninit_slice = |var: &str| {
            jsast::cond(
                jsast::binary(BinOp::StrictNe, jsast::id(var), Expr::Undefined),
                jsast::method_call(jsast::id(var), "slice", vec![]),
                Expr::Undefined,
            )
        };

        // 1. Slot-wrapped fresh TA (`chacha20poly1305` `$bl`/`$Y`/`$P`):
        //    `c = new Uint8Array(64); e = { $b: c, $o: 0 }; ... e.$b[e.$o + b] = 0 ...`
        //    Full cascade deletes loop, removes dead `e = { $b: c, $o: 0 }`, and elides `.slice()`.
        let mut slot_wrap = vec![
            jsast::lets(vec![
                ("c".into(), None),
                ("e".into(), None),
                ("b".into(), None),
                ("d".into(), None),
            ]),
            jsast::assign_stmt(
                AssignTarget::ident("c"),
                jsast::new(jsast::id("Uint8Array"), vec![Expr::Num(64.0)]),
            ),
            jsast::assign_stmt(
                AssignTarget::ident("e"),
                jsast::object_of(vec![
                    (mires_jsast::ptr::BUF, jsast::id("c")),
                    (mires_jsast::ptr::OFF, Expr::Num(0.0)),
                ]),
            ),
            jsast::assign_stmt(AssignTarget::ident("b"), Expr::Num(0.0)),
            jsast::assign_stmt(AssignTarget::ident("d"), Expr::Num(0.0)),
            Stmt::LoopForever(vec![jsast::if_else(
                jsast::binary(BinOp::StrictNe, jsast::id("b"), Expr::Num(64.0)),
                vec![
                    jsast::assign_stmt(
                        AssignTarget::index(
                            jsast::member(jsast::id("e"), mires_jsast::ptr::BUF),
                            jsast::binary(
                                BinOp::Add,
                                jsast::member(jsast::id("e"), mires_jsast::ptr::OFF),
                                jsast::id("b"),
                            ),
                        ),
                        Expr::Num(0.0),
                    ),
                    jsast::assign_stmt(
                        AssignTarget::ident("b"),
                        jsast::binary(
                            BinOp::UShr,
                            jsast::binary(BinOp::Add, jsast::id("b"), Expr::Num(1.0)),
                            Expr::Num(0.0),
                        ),
                    ),
                    jsast::assign_stmt(
                        AssignTarget::ident("d"),
                        jsast::binary(
                            BinOp::BitOr,
                            jsast::binary(BinOp::Add, jsast::id("d"), Expr::Num(1.0)),
                            Expr::Num(0.0),
                        ),
                    ),
                ],
                vec![Stmt::Return(Some(mk_maybe_uninit_slice("c")))],
            )]),
        ];
        let slot_locals: HashSet<String> = ["c", "e", "b", "d"]
            .into_iter()
            .map(str::to_owned)
            .collect();
        fold_constants_and_switches(&mut slot_wrap, &slot_locals, &slot_locals);
        let js_slot = jsast::stmt_to_string(&jsast::function("slot_wrap", vec![], slot_wrap));
        assert!(
            !js_slot.contains("for (;;)")
                && !js_slot.contains("$b:")
                && !js_slot.contains(".slice()")
                && js_slot.contains("return c;"),
            "slot-wrapped fresh TA loop + dead slot + MaybeUninit slice must collapse:\n{js_slot}"
        );

        // 2. `ArrayBuilder` + `__rt.sfp` inside `Expr::Seq` (`chacha20poly1305` `$al`):
        let mut sfp_builder = vec![
            jsast::lets(vec![
                ("i".into(), None),
                ("o".into(), None),
                ("j".into(), None),
                ("p".into(), None),
                ("q".into(), None),
                ("t".into(), None),
            ]),
            jsast::expr_stmt(jsast::seq(vec![
                jsast::assign(
                    AssignTarget::ident("i"),
                    jsast::object_of(vec![
                        (
                            "array",
                            jsast::new(jsast::id("Uint8Array"), vec![Expr::Num(64.0)]),
                        ),
                        ("position", Expr::Num(0.0)),
                    ]),
                ),
                jsast::assign(AssignTarget::ident("j"), Expr::Num(0.0)),
            ])),
            jsast::assign_stmt(
                AssignTarget::ident("o"),
                jsast::rt_call(
                    ShimHelper::Sfp.name(),
                    vec![
                        jsast::object_of(vec![
                            (
                                mires_jsast::ptr::BUF,
                                jsast::member(jsast::id("i"), "array"),
                            ),
                            (mires_jsast::ptr::OFF, Expr::Num(0.0)),
                        ]),
                        Expr::Num(64.0),
                    ],
                ),
            ),
            jsast::assign_stmt(AssignTarget::ident("p"), Expr::Num(0.0)),
            jsast::while_(
                jsast::binary(BinOp::StrictNe, jsast::id("j"), Expr::Num(64.0)),
                vec![
                    jsast::assign_stmt(
                        AssignTarget::index(
                            jsast::member(jsast::id("o"), mires_jsast::ptr::BUF),
                            jsast::binary(
                                BinOp::Add,
                                jsast::member(jsast::id("o"), mires_jsast::ptr::OFF),
                                jsast::id("j"),
                            ),
                        ),
                        Expr::Num(0.0),
                    ),
                    jsast::assign_stmt(
                        AssignTarget::Index(
                            Box::new(jsast::id("i")),
                            Box::new(jsast::string("position")),
                        ),
                        jsast::binary(
                            BinOp::UShr,
                            jsast::binary(
                                BinOp::Add,
                                Expr::Index(
                                    Box::new(jsast::id("i")),
                                    Box::new(jsast::string("position")),
                                ),
                                Expr::Num(1.0),
                            ),
                            Expr::Num(0.0),
                        ),
                    ),
                    jsast::assign_stmt(
                        AssignTarget::ident("j"),
                        jsast::binary(
                            BinOp::UShr,
                            jsast::binary(BinOp::Add, jsast::id("j"), Expr::Num(1.0)),
                            Expr::Num(0.0),
                        ),
                    ),
                    jsast::assign_stmt(
                        AssignTarget::ident("p"),
                        jsast::binary(
                            BinOp::BitOr,
                            jsast::binary(BinOp::Add, jsast::id("p"), Expr::Num(1.0)),
                            Expr::Num(0.0),
                        ),
                    ),
                ],
            ),
            jsast::assign_stmt(
                AssignTarget::ident("q"),
                jsast::member(jsast::id("i"), "array"),
            ),
            jsast::assign_stmt(AssignTarget::ident("t"), mk_maybe_uninit_slice("q")),
            Stmt::Return(Some(jsast::id("t"))),
        ];
        let sfp_locals: HashSet<String> = ["i", "o", "j", "p", "q", "t"]
            .into_iter()
            .map(str::to_owned)
            .collect();
        fold_constants_and_switches(&mut sfp_builder, &sfp_locals, &sfp_locals);
        let js_sfp = jsast::stmt_to_string(&jsast::function("sfp_builder", vec![], sfp_builder));
        assert!(
            !js_sfp.contains("while")
                && !js_sfp.contains("position")
                && !js_sfp.contains("sfp(")
                && !js_sfp.contains(".slice()")
                && js_sfp.contains("i = new Uint8Array(64)"),
            "ArrayBuilder + __rt.sfp + Seq init must collapse completely:\n{js_sfp}"
        );
    }

    #[test]
    fn zero_fill_elision_handles_sha2_saturating_inc_and_fails_closed() {
        // 1. `sha2` shape: const bound local `g = 32`, leading header copy `d = c`,
        //    and saturating `u32` increment `b = c + 1; c = b > 4294967295 ? 4294967295 : b < 0 ? 0 : b`.
        let mk_sha2_body = |max_clamp: f64, return_expr: Expr| {
            vec![
                jsast::lets(vec![
                    ("b".into(), None),
                    ("c".into(), None),
                    ("d".into(), None),
                    ("e".into(), None),
                    ("g".into(), None),
                    ("h".into(), None),
                ]),
                jsast::assign_stmt(
                    AssignTarget::ident("e"),
                    jsast::new(jsast::id("Uint8Array"), vec![Expr::Num(32.0)]),
                ),
                jsast::expr_stmt(jsast::seq(vec![
                    jsast::seq(vec![
                        jsast::assign(AssignTarget::ident("h"), Expr::Num(0.0)),
                        jsast::assign(AssignTarget::ident("g"), Expr::Num(32.0)),
                    ]),
                    jsast::assign(AssignTarget::ident("c"), Expr::Num(0.0)),
                ])),
                Stmt::LoopForever(vec![
                    jsast::assign_stmt(AssignTarget::ident("d"), jsast::id("c")),
                    jsast::if_else(
                        jsast::binary(BinOp::Lt, jsast::id("d"), jsast::id("g")),
                        vec![
                            jsast::assign_stmt(
                                AssignTarget::index(
                                    jsast::id("e"),
                                    jsast::binary(BinOp::Add, jsast::id("h"), jsast::id("d")),
                                ),
                                Expr::Num(0.0),
                            ),
                            jsast::assign_stmt(
                                AssignTarget::ident("b"),
                                jsast::binary(BinOp::Add, jsast::id("c"), Expr::Num(1.0)),
                            ),
                            jsast::assign_stmt(
                                AssignTarget::ident("c"),
                                jsast::cond(
                                    jsast::binary(BinOp::Gt, jsast::id("b"), Expr::Num(max_clamp)),
                                    Expr::Num(max_clamp),
                                    jsast::cond(
                                        jsast::binary(BinOp::Lt, jsast::id("b"), Expr::Num(0.0)),
                                        Expr::Num(0.0),
                                        jsast::id("b"),
                                    ),
                                ),
                            ),
                        ],
                        vec![Stmt::Return(Some(return_expr))],
                    ),
                ]),
            ]
        };
        let sha2_locals: HashSet<String> = ["b", "c", "d", "e", "g", "h"]
            .into_iter()
            .map(str::to_owned)
            .collect();
        let mut sha2_ok = mk_sha2_body(4_294_967_295.0, jsast::id("e"));
        assert!(elide_fresh_typed_array_zero_fill_loops(
            &mut sha2_ok,
            &sha2_locals
        ));
        let js_sha2 = jsast::stmt_to_string(&jsast::function("sha2_ok", vec![], sha2_ok));
        assert!(
            !js_sha2.contains("for (;;)") && js_sha2.contains("return e;"),
            "sha2 saturating zero-fill loop must elide cleanly:\n{js_sha2}"
        );

        // 4. Fail-closed negatives:
        //    (a) Clamp max < bound (`16 < 32`) -> saturates mid-loop, MUST fail closed.
        let mut sha2_sat = mk_sha2_body(16.0, jsast::id("e"));
        assert!(!elide_fresh_typed_array_zero_fill_loops(
            &mut sha2_sat,
            &sha2_locals
        ));
        //    (b) Live header copy `d` read in exit tail -> MUST fail closed.
        let mut sha2_live_d = mk_sha2_body(4_294_967_295.0, jsast::id("d"));
        assert!(!elide_fresh_typed_array_zero_fill_loops(
            &mut sha2_live_d,
            &sha2_locals
        ));
        //    (c) Live saturating temp `b` read in exit tail -> MUST fail closed.
        let mut sha2_live_b = mk_sha2_body(4_294_967_295.0, jsast::id("b"));
        assert!(!elide_fresh_typed_array_zero_fill_loops(
            &mut sha2_live_b,
            &sha2_locals
        ));
        let slot_locals: HashSet<String> = ["b", "c", "e"].into_iter().map(str::to_owned).collect();
        //    (d) Non-zero slot offset `$o: 1` or pre-mutated backing TA -> MUST fail closed.
        let mut nonzero_off = vec![
            jsast::lets(vec![
                ("c".into(), None),
                ("e".into(), None),
                ("b".into(), None),
            ]),
            jsast::assign_stmt(
                AssignTarget::ident("c"),
                jsast::new(jsast::id("Uint8Array"), vec![Expr::Num(16.0)]),
            ),
            jsast::assign_stmt(
                AssignTarget::ident("e"),
                jsast::object_of(vec![
                    (mires_jsast::ptr::BUF, jsast::id("c")),
                    (mires_jsast::ptr::OFF, Expr::Num(1.0)),
                ]),
            ),
            jsast::assign_stmt(AssignTarget::ident("b"), Expr::Num(0.0)),
            jsast::while_(
                jsast::binary(BinOp::StrictNe, jsast::id("b"), Expr::Num(16.0)),
                vec![
                    jsast::assign_stmt(
                        AssignTarget::index(
                            jsast::member(jsast::id("e"), mires_jsast::ptr::BUF),
                            jsast::binary(
                                BinOp::Add,
                                jsast::member(jsast::id("e"), mires_jsast::ptr::OFF),
                                jsast::id("b"),
                            ),
                        ),
                        Expr::Num(0.0),
                    ),
                    jsast::assign_stmt(
                        AssignTarget::ident("b"),
                        jsast::binary(BinOp::Add, jsast::id("b"), Expr::Num(1.0)),
                    ),
                ],
            ),
            Stmt::Return(Some(jsast::id("c"))),
        ];
        assert!(!elide_fresh_typed_array_zero_fill_loops(
            &mut nonzero_off,
            &slot_locals
        ));
        //    (e) Backing TA mutated via `c[0] = 7` after slot wrapper creation -> MUST fail closed.
        let mut aliased_mut = vec![
            jsast::lets(vec![
                ("c".into(), None),
                ("e".into(), None),
                ("b".into(), None),
            ]),
            jsast::assign_stmt(
                AssignTarget::ident("c"),
                jsast::new(jsast::id("Uint8Array"), vec![Expr::Num(16.0)]),
            ),
            jsast::assign_stmt(
                AssignTarget::ident("e"),
                jsast::object_of(vec![
                    (mires_jsast::ptr::BUF, jsast::id("c")),
                    (mires_jsast::ptr::OFF, Expr::Num(0.0)),
                ]),
            ),
            jsast::assign_stmt(
                AssignTarget::index(jsast::id("c"), Expr::Num(0.0)),
                Expr::Num(7.0),
            ),
            jsast::assign_stmt(AssignTarget::ident("b"), Expr::Num(0.0)),
            jsast::while_(
                jsast::binary(BinOp::StrictNe, jsast::id("b"), Expr::Num(16.0)),
                vec![
                    jsast::assign_stmt(
                        AssignTarget::index(
                            jsast::member(jsast::id("e"), mires_jsast::ptr::BUF),
                            jsast::binary(
                                BinOp::Add,
                                jsast::member(jsast::id("e"), mires_jsast::ptr::OFF),
                                jsast::id("b"),
                            ),
                        ),
                        Expr::Num(0.0),
                    ),
                    jsast::assign_stmt(
                        AssignTarget::ident("b"),
                        jsast::binary(BinOp::Add, jsast::id("b"), Expr::Num(1.0)),
                    ),
                ],
            ),
            Stmt::Return(Some(jsast::id("c"))),
        ];
        assert!(!elide_fresh_typed_array_zero_fill_loops(
            &mut aliased_mut,
            &slot_locals
        ));
        //    (f) 3-arg `__rt.slice_from_parts(..., true)` (byte-view mode) -> MUST fail closed.
        let mut three_arg_sfp = vec![
            jsast::lets(vec![
                ("c".into(), None),
                ("e".into(), None),
                ("b".into(), None),
            ]),
            jsast::assign_stmt(
                AssignTarget::ident("c"),
                jsast::new(jsast::id("Uint8Array"), vec![Expr::Num(16.0)]),
            ),
            jsast::assign_stmt(
                AssignTarget::ident("e"),
                jsast::rt_call(
                    ShimHelper::SliceFromParts.name(),
                    vec![
                        jsast::object_of(vec![
                            (mires_jsast::ptr::BUF, jsast::id("c")),
                            (mires_jsast::ptr::OFF, Expr::Num(0.0)),
                        ]),
                        Expr::Num(16.0),
                        Expr::Bool(true),
                    ],
                ),
            ),
            jsast::assign_stmt(AssignTarget::ident("b"), Expr::Num(0.0)),
            jsast::while_(
                jsast::binary(BinOp::StrictNe, jsast::id("b"), Expr::Num(16.0)),
                vec![
                    jsast::assign_stmt(
                        AssignTarget::index(
                            jsast::member(jsast::id("e"), mires_jsast::ptr::BUF),
                            jsast::binary(
                                BinOp::Add,
                                jsast::member(jsast::id("e"), mires_jsast::ptr::OFF),
                                jsast::id("b"),
                            ),
                        ),
                        Expr::Num(0.0),
                    ),
                    jsast::assign_stmt(
                        AssignTarget::ident("b"),
                        jsast::binary(BinOp::Add, jsast::id("b"), Expr::Num(1.0)),
                    ),
                ],
            ),
            Stmt::Return(Some(jsast::id("c"))),
        ];
        assert!(!elide_fresh_typed_array_zero_fill_loops(
            &mut three_arg_sfp,
            &slot_locals
        ));
    }

    #[test]
    fn cse_unwindow_fuses_seq_index_reads_while_preserving_fast_path_and_barriers() {
        let mk_idx = |tmp: &str, arg: &str, off: f64| {
            let key = if off == 0.0 {
                jsast::member(jsast::id(tmp), ptr::OFF)
            } else {
                jsast::binary(
                    BinOp::Add,
                    jsast::member(jsast::id(tmp), ptr::OFF),
                    Expr::Num(off),
                )
            };
            jsast::index(
                jsast::seq(vec![
                    jsast::assign(
                        AssignTarget::ident(tmp),
                        jsast::rt_call(
                            ShimHelper::Unwindow.name(),
                            vec![jsast::id(arg), Expr::Num(4.0)],
                        ),
                    ),
                    jsast::member(jsast::id(tmp), ptr::BUF),
                ]),
                key,
            )
        };

        let mut decl = Stmt::FunctionDecl {
            name: "seed_reads".into(),
            params: vec!["e".into(), "cond".into()],
            body: vec![
                jsast::lets(vec![
                    ("t0".into(), None),
                    ("t1".into(), None),
                    ("t2".into(), None),
                    ("t3".into(), None),
                    ("a".into(), None),
                    ("b".into(), None),
                    ("c".into(), None),
                    ("d".into(), None),
                ]),
                jsast::assign_stmt(AssignTarget::ident("a"), mk_idx("t0", "e", 0.0)),
                jsast::assign_stmt(AssignTarget::ident("b"), mk_idx("t1", "e", 1.0)),
                // Short-circuit branch must NOT leak a new binding out, and a property write must
                // clear `avail` so `t3` stays un-CSE'd.
                jsast::assign_stmt(
                    AssignTarget::ident("c"),
                    jsast::binary(BinOp::And, jsast::id("cond"), mk_idx("t2", "e", 2.0)),
                ),
                jsast::assign_stmt(
                    AssignTarget::member(jsast::id("e"), "mutated"),
                    Expr::Num(1.0),
                ),
                jsast::assign_stmt(AssignTarget::ident("d"), mk_idx("t3", "e", 3.0)),
                Stmt::Return(Some(jsast::array(vec![
                    jsast::id("a"),
                    jsast::id("b"),
                    jsast::id("c"),
                    jsast::id("d"),
                ]))),
            ],
        };
        super::super::run_speed_post_opts(&mut decl);
        let js = jsast::stmt_to_string(&decl);
        assert!(
            js.contains("b = t0.$b[t0.$o + 1]"),
            "second seq index read must reuse t0 directly:\n{js}"
        );
        assert!(
            js.contains("t0.$b[t0.$o + 2]"),
            "short-circuit rhs dominated by t0 must reuse t0:\n{js}"
        );
        assert!(
            js.contains("t0 = e !== null && typeof e === \"object\" && e.$w !== undefined ? e : __rt.unwindow(e, 4)"),
            "t0 must retain the zero-alloc $w fast path after seq-index CSE:\n{js}"
        );
        assert_eq!(
            js.matches("__rt.unwindow(").count(),
            2,
            "t0 (before write) and t3 (after write barrier) must remain; t1 and t2 must be elided:\n{js}"
        );
    }

    #[test]
    fn sink_guarded_byte_offset_allocs_sinks_ident_and_member_and_fails_closed() {
        let mk_offset_rhs = |base: Expr, delta: Expr| {
            jsast::cond(
                jsast::binary(BinOp::StrictEq, delta.clone(), Expr::Num(0.0)),
                base.clone(),
                jsast::object_of(vec![
                    (ptr::BUF, jsast::member(base.clone(), ptr::BUF)),
                    (
                        ptr::OFF,
                        jsast::binary(BinOp::Add, jsast::member(base.clone(), ptr::OFF), delta),
                    ),
                    (ptr::SCALE, jsast::member(base, ptr::SCALE)),
                ]),
            )
        };
        let mk_guard = |k: &str, buf: &str, off: &str, include_scale: bool| {
            let mut cond = jsast::binary(
                BinOp::And,
                jsast::binary(BinOp::StrictNe, jsast::id(k), Expr::Null),
                jsast::binary(
                    BinOp::StrictEq,
                    jsast::unary(UnOp::TypeOf, jsast::id(k)),
                    jsast::string("object"),
                ),
            );
            if include_scale {
                cond = jsast::binary(
                    BinOp::And,
                    cond,
                    jsast::binary(
                        BinOp::StrictEq,
                        jsast::member(jsast::id(k), ptr::SCALE),
                        Expr::Undefined,
                    ),
                );
            }
            cond = jsast::binary(
                BinOp::And,
                cond,
                jsast::seq(vec![
                    jsast::assign(
                        AssignTarget::ident(buf),
                        jsast::member(jsast::id(k), ptr::BUF),
                    ),
                    jsast::method_call(jsast::id("ArrayBuffer"), "isView", vec![jsast::id(buf)]),
                ]),
            );
            jsast::binary(
                BinOp::And,
                cond,
                jsast::seq(vec![
                    jsast::assign(
                        AssignTarget::ident(off),
                        jsast::member(jsast::id(k), ptr::OFF),
                    ),
                    jsast::binary(
                        BinOp::And,
                        jsast::binary(
                            BinOp::StrictEq,
                            jsast::unary(UnOp::TypeOf, jsast::id(off)),
                            jsast::string("number"),
                        ),
                        jsast::binary(
                            BinOp::And,
                            jsast::binary(BinOp::Ge, jsast::id(off), Expr::Num(0.0)),
                            jsast::binary(
                                BinOp::Le,
                                jsast::binary(BinOp::Add, jsast::id(off), Expr::Num(4.0)),
                                jsast::member(jsast::id(buf), "length"),
                            ),
                        ),
                    ),
                ]),
            )
        };

        let locals: HashSet<String> = ["k1", "k2", "k3", "k4", "b", "o", "r"]
            .into_iter()
            .map(str::to_owned)
            .collect();

        // 1. Positive: `base` is an `Ident` (`f`) and `Member` (`d.ptr`).
        let mut body = vec![
            jsast::lets(vec![
                ("k1".into(), None),
                ("k2".into(), None),
                ("b".into(), None),
                ("o".into(), None),
            ]),
            jsast::assign_stmt(
                AssignTarget::ident("k1"),
                mk_offset_rhs(jsast::id("f"), jsast::id("p")),
            ),
            jsast::if_else(
                mk_guard("k1", "b", "o", true),
                vec![jsast::assign_stmt(
                    AssignTarget::index(jsast::id("b"), jsast::id("o")),
                    Expr::Num(1.0),
                )],
                vec![jsast::expr_stmt(jsast::call(
                    jsast::id("fb"),
                    vec![jsast::id("k1")],
                ))],
            ),
            jsast::assign_stmt(
                AssignTarget::ident("k2"),
                mk_offset_rhs(jsast::member(jsast::id("d"), "ptr"), jsast::id("g")),
            ),
            jsast::if_else(
                mk_guard("k2", "b", "o", true),
                vec![jsast::assign_stmt(
                    AssignTarget::index(jsast::id("b"), jsast::id("o")),
                    Expr::Num(2.0),
                )],
                vec![jsast::expr_stmt(jsast::call(
                    jsast::id("fb"),
                    vec![jsast::id("k2")],
                ))],
            ),
        ];
        assert!(sink_guarded_byte_offset_allocs(&mut body, &locals));
        let js = jsast::stmt_to_string(&jsast::function(
            "sink_ok",
            vec!["f".into(), "p".into(), "d".into(), "g".into()],
            body,
        ));
        assert!(
            js.contains("if (f !== null")
                && js.contains("typeof p === \"number\"")
                && js.contains("o = o + p"),
            "ident-based offset must validate f directly and add p after typeof checks:\n{js}"
        );
        assert!(
            js.contains("k2 = d.ptr;") && js.contains("typeof g === \"number\""),
            "member-based offset must read d.ptr once into k2 and sink allocation to else:\n{js}"
        );

        // 2. Negative: missing `k.$s === undefined` or `k` read in `then` branch MUST fail closed.
        let mut neg_no_scale = vec![
            jsast::lets(vec![
                ("k3".into(), None),
                ("b".into(), None),
                ("o".into(), None),
            ]),
            jsast::assign_stmt(
                AssignTarget::ident("k3"),
                mk_offset_rhs(jsast::id("f"), jsast::id("p")),
            ),
            jsast::if_else(
                mk_guard("k3", "b", "o", false),
                vec![],
                vec![jsast::expr_stmt(jsast::call(
                    jsast::id("fb"),
                    vec![jsast::id("k3")],
                ))],
            ),
        ];
        assert!(!sink_guarded_byte_offset_allocs(&mut neg_no_scale, &locals));

        let mut neg_then_reads = vec![
            jsast::lets(vec![
                ("k4".into(), None),
                ("b".into(), None),
                ("o".into(), None),
                ("r".into(), None),
            ]),
            jsast::assign_stmt(
                AssignTarget::ident("k4"),
                mk_offset_rhs(jsast::id("f"), jsast::id("p")),
            ),
            jsast::if_else(
                mk_guard("k4", "b", "o", true),
                vec![jsast::assign_stmt(
                    AssignTarget::ident("r"),
                    jsast::id("k4"),
                )],
                vec![jsast::expr_stmt(jsast::call(
                    jsast::id("fb"),
                    vec![jsast::id("k4")],
                ))],
            ),
        ];
        assert!(!sink_guarded_byte_offset_allocs(
            &mut neg_then_reads,
            &locals
        ));
    }

    #[test]
    fn post_step3_refold_elides_loop_copied_array_builder_zero_fill() {
        let mut decl = Stmt::FunctionDecl {
            name: "array_builder_in_loop".into(),
            params: vec!["n".into()],
            body: vec![
                jsast::lets(vec![
                    ("k".into(), None),
                    ("l".into(), None),
                    ("o".into(), None),
                    ("p".into(), None),
                    ("q".into(), None),
                    ("j".into(), None),
                ]),
                jsast::assign_stmt(AssignTarget::ident("k"), Expr::Num(0.0)),
                jsast::while_(
                    jsast::binary(BinOp::Lt, jsast::id("k"), jsast::id("n")),
                    vec![
                        jsast::assign_stmt(
                            AssignTarget::ident("l"),
                            jsast::object_of(vec![
                                (
                                    "array",
                                    jsast::new(jsast::id("Uint8Array"), vec![Expr::Num(64.0)]),
                                ),
                                ("position", Expr::Num(0.0)),
                            ]),
                        ),
                        jsast::assign_stmt(
                            AssignTarget::ident("o"),
                            jsast::rt_call(
                                ShimHelper::SliceFromParts.name(),
                                vec![
                                    jsast::object_of(vec![
                                        (ptr::BUF, jsast::member(jsast::id("l"), "array")),
                                        (ptr::OFF, Expr::Num(0.0)),
                                    ]),
                                    Expr::Num(64.0),
                                ],
                            ),
                        ),
                        jsast::assign_stmt(AssignTarget::ident("p"), jsast::id("l")),
                        jsast::assign_stmt(AssignTarget::ident("q"), jsast::string("position")),
                        jsast::assign_stmt(AssignTarget::ident("j"), Expr::Num(0.0)),
                        jsast::while_(
                            jsast::binary(BinOp::StrictNe, jsast::id("j"), Expr::Num(64.0)),
                            vec![
                                jsast::assign_stmt(
                                    AssignTarget::index(
                                        jsast::member(jsast::id("o"), ptr::BUF),
                                        jsast::binary(
                                            BinOp::Add,
                                            jsast::member(jsast::id("o"), ptr::OFF),
                                            jsast::id("j"),
                                        ),
                                    ),
                                    Expr::Num(0.0),
                                ),
                                jsast::assign_stmt(
                                    AssignTarget::index(jsast::id("p"), jsast::id("q")),
                                    jsast::binary(
                                        BinOp::UShr,
                                        jsast::binary(
                                            BinOp::Add,
                                            jsast::index(jsast::id("p"), jsast::id("q")),
                                            Expr::Num(1.0),
                                        ),
                                        Expr::Num(0.0),
                                    ),
                                ),
                                jsast::assign_stmt(
                                    AssignTarget::ident("j"),
                                    jsast::binary(BinOp::Add, jsast::id("j"), Expr::Num(1.0)),
                                ),
                            ],
                        ),
                        jsast::expr_stmt(jsast::call(
                            jsast::id("sink"),
                            vec![jsast::member(jsast::id("l"), "array")],
                        )),
                        jsast::assign_stmt(
                            AssignTarget::ident("k"),
                            jsast::binary(BinOp::Add, jsast::id("k"), Expr::Num(1.0)),
                        ),
                    ],
                ),
            ],
        };
        super::super::run_speed_post_opts(&mut decl);
        let js = jsast::stmt_to_string(&decl);
        assert!(
            !js.contains("position") && !js.contains("j !== 64") && !js.contains("slice_from_parts"),
            "post-Step-3 refold must eliminate dead position field, zero-fill loop, and object wrapper:\n{js}"
        );
    }

    fn mk_u8_raw_array_ref_cond(p: &str, off_assign_tmp: Option<&str>, len: f64) -> (Expr, Expr) {
        let p_id = jsast::id(p);
        let p_b = jsast::member(p_id.clone(), ptr::BUF);
        let p_o = jsast::member(p_id.clone(), ptr::OFF);
        let p_w = jsast::member(p_id.clone(), ptr::WINDOW);
        let and = |a: Expr, b: Expr| jsast::binary(BinOp::And, a, b);
        let (off_expr, nonneg_guard, typeof_guards) = if let Some(tmp) = off_assign_tmp {
            let off_calc = jsast::binary(
                BinOp::Add,
                p_o.clone(),
                jsast::binary(BinOp::Mul, jsast::id("q"), p_w.clone()),
            );
            let assign = jsast::assign(AssignTarget::ident(tmp), off_calc);
            (
                jsast::id(tmp),
                jsast::binary(BinOp::Ge, assign, jsast::num(0.0)),
                and(
                    jsast::binary(
                        BinOp::StrictEq,
                        jsast::unary(UnOp::TypeOf, p_o),
                        jsast::string("number"),
                    ),
                    jsast::binary(
                        BinOp::StrictEq,
                        jsast::unary(UnOp::TypeOf, p_w.clone()),
                        jsast::string("number"),
                    ),
                ),
            )
        } else {
            (
                p_o.clone(),
                jsast::binary(BinOp::Ge, p_o.clone(), jsast::num(0.0)),
                jsast::binary(
                    BinOp::StrictEq,
                    jsast::unary(UnOp::TypeOf, p_o),
                    jsast::string("number"),
                ),
            )
        };
        let cond = and(
            and(
                and(
                    jsast::binary(BinOp::StrictNe, p_id, jsast::null()),
                    jsast::binary(
                        BinOp::StrictEq,
                        jsast::unary(UnOp::TypeOf, jsast::id(p)),
                        jsast::string("object"),
                    ),
                ),
                jsast::binary(BinOp::StrictNe, p_w, jsast::undefined()),
            ),
            and(
                and(
                    and(
                        jsast::method_call(jsast::id("ArrayBuffer"), "isView", vec![p_b.clone()]),
                        jsast::binary(
                            BinOp::StrictEq,
                            jsast::member(p_b.clone(), "constructor"),
                            jsast::id("Uint8Array"),
                        ),
                    ),
                    typeof_guards,
                ),
                and(
                    nonneg_guard,
                    jsast::binary(
                        BinOp::Le,
                        jsast::binary(BinOp::Add, off_expr.clone(), jsast::num(len)),
                        jsast::member(p_b, "length"),
                    ),
                ),
            ),
        );
        (cond, off_expr)
    }

    #[test]
    fn fuses_non_escaping_window_subarray_reads_in_loop_and_preserves_all_edge_cases_in_node() {
        let (cond, off_id) = mk_u8_raw_array_ref_cond("i", Some("$t0"), 4.0);
        let fallback_slot = jsast::cond(
            jsast::binary(BinOp::StrictEq, jsast::id("q"), jsast::num(0.0)),
            jsast::id("i"),
            jsast::cond(
                jsast::binary(
                    BinOp::StrictNe,
                    jsast::member(jsast::id("i"), ptr::WINDOW),
                    jsast::undefined(),
                ),
                jsast::object_of(vec![
                    (ptr::BUF, jsast::member(jsast::id("i"), ptr::BUF)),
                    (
                        ptr::OFF,
                        jsast::binary(
                            BinOp::Add,
                            jsast::member(jsast::id("i"), ptr::OFF),
                            jsast::binary(
                                BinOp::Mul,
                                jsast::id("q"),
                                jsast::member(jsast::id("i"), ptr::WINDOW),
                            ),
                        ),
                    ),
                    (ptr::WINDOW, jsast::member(jsast::id("i"), ptr::WINDOW)),
                ]),
                jsast::object_of(vec![
                    (ptr::BUF, jsast::member(jsast::id("i"), ptr::BUF)),
                    (
                        ptr::OFF,
                        jsast::binary(
                            BinOp::Add,
                            jsast::member(jsast::id("i"), ptr::OFF),
                            jsast::id("q"),
                        ),
                    ),
                ]),
            ),
        );
        let raw_arr_rhs = jsast::seq(vec![
            jsast::assign(AssignTarget::ident("q"), jsast::id("l")),
            jsast::cond(
                cond,
                jsast::method_call(
                    jsast::member(jsast::id("i"), ptr::BUF),
                    "subarray",
                    vec![
                        off_id.clone(),
                        jsast::binary(BinOp::Add, off_id, jsast::num(4.0)),
                    ],
                ),
                jsast::rt_call(
                    ShimHelper::ArrayRef.name(),
                    vec![fallback_slot, jsast::num(4.0), jsast::num(1.0)],
                ),
            ),
        ]);
        let le_word = jsast::binary(
            BinOp::BitOr,
            jsast::binary(
                BinOp::BitOr,
                jsast::index(jsast::id("n"), jsast::num(0.0)),
                jsast::binary(
                    BinOp::Shl,
                    jsast::index(jsast::id("n"), jsast::num(1.0)),
                    jsast::num(8.0),
                ),
            ),
            jsast::binary(
                BinOp::BitOr,
                jsast::binary(
                    BinOp::Shl,
                    jsast::index(jsast::id("n"), jsast::num(2.0)),
                    jsast::num(16.0),
                ),
                jsast::binary(
                    BinOp::Shl,
                    jsast::index(jsast::id("n"), jsast::num(3.0)),
                    jsast::num(24.0),
                ),
            ),
        );
        let orig_decl = Stmt::FunctionDecl {
            name: "read_chunks".to_owned(),
            params: vec!["i".to_owned(), "count".to_owned(), "out".to_owned()],
            body: vec![
                jsast::lets(vec![
                    ("l".to_owned(), None),
                    ("q".to_owned(), None),
                    ("n".to_owned(), None),
                    ("$t0".to_owned(), None),
                ]),
                jsast::assign_stmt(AssignTarget::ident("l"), jsast::num(0.0)),
                Stmt::Labeled(
                    "outer".to_owned(),
                    Box::new(Stmt::While(
                        jsast::binary(BinOp::Lt, jsast::id("l"), jsast::id("count")),
                        vec![
                            jsast::assign_stmt(AssignTarget::ident("n"), raw_arr_rhs),
                            jsast::assign_stmt(
                                AssignTarget::index(jsast::id("out"), jsast::id("l")),
                                jsast::binary(BinOp::UShr, le_word, jsast::num(0.0)),
                            ),
                            jsast::assign_stmt(
                                AssignTarget::ident("l"),
                                jsast::binary(BinOp::Add, jsast::id("l"), jsast::num(1.0)),
                            ),
                        ],
                    )),
                ),
                Stmt::Return(Some(jsast::id("out"))),
            ],
        };

        let mut opt_decl = orig_decl.clone();
        super::super::run_speed_post_opts(&mut opt_decl);
        let opt_js = jsast::stmt_to_string(&opt_decl);
        assert!(
            !opt_js.contains(".subarray("),
            "non-escaping fixed-array reads must emit 0 subarray() calls:\n{opt_js}"
        );
        assert!(
            opt_js.contains("n[$t0]") && opt_js.contains("n[$t0 + 3]"),
            "expected direct indexed loads reusing $t0:\n{opt_js}"
        );

        let orig_js = jsast::stmt_to_string(&orig_decl)
            .replace("function read_chunks", "function orig_chunks");
        let script = format!(
            r#"
let fbCalls = 0;
const __rt = {{
  array_ref(p, len) {{
    fbCalls++;
    const out = [];
    for (let k = 0; k < len; k++) out.push(p.$b[p.$o + k] | 0);
    return out;
  }}
}};
{orig_js}
{opt_js}
function runBoth(slot, count) {{
  const a = new Uint32Array(count), b = new Uint32Array(count);
  orig_chunks(slot, count, a);
  const fbBefore = fbCalls;
  read_chunks(slot, count, b);
  const fbOpt = fbCalls - fbBefore;
  if (a.join(",") !== b.join(",")) throw new Error(`mismatch: ${{a}} vs ${{b}}`);
  return fbOpt;
}}
const bytes = new Uint8Array(32);
for (let k = 0; k < bytes.length; k++) bytes[k] = (k * 37 + 11) & 255;
// Non-zero offset fast path (0 fallback calls).
if (runBoth({{ $b: bytes, $o: 7, $w: 4 }}, 5) !== 0) throw new Error("expected fast path");
// Bounds failure fallback (partial tail past length -> calls __rt.array_ref).
if (runBoth({{ $b: bytes, $o: 26, $w: 4 }}, 2) === 0) throw new Error("expected bounds fallback");
// Plain JS Array (non-Uint8Array) fallback.
if (runBoth({{ $b: Array.from(bytes), $o: 4, $w: 4 }}, 3) === 0) throw new Error("expected plain array fallback");
// Missing $w fallback.
if (runBoth({{ $b: bytes, $o: 2 }}, 2) === 0) throw new Error("expected non-window fallback");
"#
        );
        let out = std::process::Command::new("node")
            .arg("-e")
            .arg(&script)
            .output()
            .expect("node must run");
        assert!(
            out.status.success(),
            "Node differential test failed:\n{}\n{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
    }

    #[test]
    fn subarray_read_fusion_preserves_aliasing_waw_and_rejects_escaping_or_mutated_views() {
        // 1. WAW/mutation between view creation and read: mutating `f.$o` after `n = ...` must
        //    still read the original offset; mutating `f.$b[orig_off]` must remain observable.
        let (cond, off_expr) = mk_u8_raw_array_ref_cond("f", None, 4.0);
        let mk_sub = |c: Expr, o: Expr| {
            jsast::cond(
                c,
                jsast::method_call(
                    jsast::member(jsast::id("f"), ptr::BUF),
                    "subarray",
                    vec![o.clone(), jsast::binary(BinOp::Add, o, jsast::num(4.0))],
                ),
                jsast::rt_call(
                    ShimHelper::ArrayRef.name(),
                    vec![jsast::id("f"), jsast::num(4.0), jsast::num(1.0)],
                ),
            )
        };
        let orig_waw = Stmt::FunctionDecl {
            name: "waw_test".to_owned(),
            params: vec!["f".to_owned()],
            body: vec![
                jsast::lets(vec![("n".to_owned(), None), ("a".to_owned(), None)]),
                jsast::assign_stmt(
                    AssignTarget::ident("n"),
                    mk_sub(cond.clone(), off_expr.clone()),
                ),
                jsast::assign_stmt(
                    AssignTarget::member(jsast::id("f"), ptr::OFF),
                    jsast::num(20.0),
                ),
                jsast::assign_stmt(
                    AssignTarget::index(jsast::member(jsast::id("f"), ptr::BUF), jsast::num(5.0)),
                    jsast::num(99.0),
                ),
                jsast::assign_stmt(
                    AssignTarget::ident("a"),
                    jsast::binary(
                        BinOp::Add,
                        jsast::index(jsast::id("n"), jsast::num(0.0)),
                        jsast::index(jsast::id("n"), jsast::num(1.0)),
                    ),
                ),
                Stmt::Return(Some(jsast::id("a"))),
            ],
        };
        let mut opt_waw = orig_waw.clone();
        super::super::run_speed_post_opts(&mut opt_waw);
        let opt_waw_js = jsast::stmt_to_string(&opt_waw);
        assert!(
            !opt_waw_js.contains(".subarray("),
            "general f.$o view must fuse without subarray():\n{opt_waw_js}"
        );
        let orig_waw_js =
            jsast::stmt_to_string(&orig_waw).replace("function waw_test", "function orig_waw");
        let script = format!(
            r#"
const __rt = {{ array_ref(p, len) {{ return Array.from({{ length: len }}, (_, k) => p.$b[p.$o + k]); }} }};
{orig_waw_js}
{opt_waw_js}
const b1 = new Uint8Array(32); for (let i = 0; i < 32; i++) b1[i] = i;
const b2 = new Uint8Array(b1);
const r1 = orig_waw({{ $b: b1, $o: 4, $w: 4 }});
const r2 = waw_test({{ $b: b2, $o: 4, $w: 4 }});
if (r1 !== 103 || r2 !== 103) throw new Error(`expected 4+99=103, got ${{r1}} vs ${{r2}}`);
"#
        );
        let out = std::process::Command::new("node")
            .arg("-e")
            .arg(&script)
            .output()
            .expect("node must run");
        assert!(
            out.status.success(),
            "WAW/aliasing Node test failed:\n{}\n{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );

        // 2. Negative: escaping view (`return n`), dynamic index (`n[k]`), or element write
        //    (`n[0] = 1`) must NOT drop `.subarray(`.
        for bad_use in [
            Stmt::Return(Some(jsast::id("n"))),
            Stmt::Return(Some(jsast::index(jsast::id("n"), jsast::id("k")))),
            jsast::assign_stmt(
                AssignTarget::index(jsast::id("n"), jsast::num(0.0)),
                jsast::num(1.0),
            ),
            Stmt::Return(Some(jsast::member(jsast::id("n"), "length"))),
        ] {
            let mut decl = Stmt::FunctionDecl {
                name: "neg".to_owned(),
                params: vec!["f".to_owned(), "k".to_owned()],
                body: vec![
                    jsast::lets(vec![("n".to_owned(), None)]),
                    jsast::assign_stmt(
                        AssignTarget::ident("n"),
                        mk_sub(cond.clone(), off_expr.clone()),
                    ),
                    bad_use,
                ],
            };
            super::super::run_speed_post_opts(&mut decl);
            let js = jsast::stmt_to_string(&decl);
            assert!(
                js.contains(".subarray("),
                "escaping/dynamic/mutated view must retain subarray():\n{js}"
            );
        }
    }
}
