//! Post-SROA constant/switch folding, single-assign literal propagation, redundant fresh-array
//! `.slice()` / IIFE cleanup, and dead local assignment cleanup.

mod dce;
mod obj_fields;
mod same_key;
mod sink_offset;
mod slice_elision;
mod slot_deref;
mod subarray;
mod unwindow;
mod zero_fill;

#[cfg(test)]
mod tests;

use std::collections::{BTreeSet, HashMap, HashSet};

use mires_jsast::jsast::{
    self, ArgOrElem, ArrowBody, AssignTarget, BinOp, CompoundOp, Expr, Stmt, UnOp, Visit, VisitMut,
};
use mires_runtime::rt_helper::ShimHelper;

use super::super::ast_util::{
    exact_f64_lit, exact_u32, expr_reads_ident, has_unlabeled_switch_break, negate_bool_expr,
    rt_shim_member, scan_local_rw_usage, subst_ident_stmts, visit_local_blocks_mut, TypedArrayKind,
};
use super::fold::{
    fold_stmt_list_with_slices, is_modular_int_typed_array_ctor, is_pure_repeatable_eq_expr,
    SimpleLit,
};

pub(super) use dce::{
    cleanup_dead_local_assigns, collapse_overwritten_ephemeral_rt_box, drop_dead_pure_expr_stmts,
    drop_redundant_entry_undef_assigns, propagate_straight_line_copy_chains,
};
pub(super) use same_key::{cse_straight_line_index_loads, fold_identical_key_member_access};
pub(super) use sink_offset::sink_guarded_byte_offset_allocs;
pub(super) use slot_deref::{
    fuse_local_slot_offset_derefs_with_slices, fuse_nullable_field_ref_slots, sink_cold_slot_allocs,
};
pub(super) use subarray::elide_full_length_raw_array_subarray;
pub(super) use unwindow::inline_unwindow_fast_path;

use obj_fields::{
    elide_redundant_native_vec_rewraps, remove_dead_write_only_cell_arrays,
    remove_dead_write_only_obj_fields, unbox_single_slot_cell_arrays,
    unwrap_single_field_read_obj_lits,
};
use slice_elision::{
    elide_dead_source_slices, elide_non_escaping_str_slices,
    fold_char_code_linear_search_to_index_of, strip_redundant_read_array_slices,
};
use unwindow::cse_straight_line_unwindow;
use zero_fill::elide_fresh_typed_array_zero_fill_loops;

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

/// Compact bitset of AST patterns discovered during [`prescan_fold_targets`].
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
struct FoldPreScan(u16);

impl FoldPreScan {
    const ANY_ZERO_ARG_SLICE: u16 = 1 << 0;
    const ARROW_IIFE: u16 = 1 << 1;
    const READ_ARRAY_IDENT_ARG: u16 = 1 << 2;
    const LOCAL_IDENT_SLICE: u16 = 1 << 3;
    const IF_ELSE: u16 = 1 << 4;
    const UNWINDOW: u16 = 1 << 5;
    const INT_TYPED_ARRAY_NEW: u16 = 1 << 6;
    const UNINIT_LIT_ASSIGN: u16 = 1 << 7;
    const LOCAL_OBJ_LIT: u16 = 1 << 8;
    const LOCAL_ARRAY_LIT: u16 = 1 << 9;
    const LOOP: u16 = 1 << 10;
    const CHAR_CODE_AT: u16 = 1 << 11;
    const LOCAL_RANGE_SLICE: u16 = 1 << 12;

    #[inline]
    fn set(&mut self, bit: u16) {
        self.0 |= bit;
    }

    #[inline]
    const fn has(self, bit: u16) -> bool {
        (self.0 & bit) != 0
    }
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
                        self.out.set(FoldPreScan::UNINIT_LIT_ASSIGN);
                    }
                }
                Stmt::ExprStmt(Expr::Seq(items)) => {
                    for item in items {
                        if let Expr::Assign(AssignTarget::Ident(name), rhs) = item {
                            if self.uninit_locals.contains(name) && is_simple_lit_expr(rhs) {
                                self.out.set(FoldPreScan::UNINIT_LIT_ASSIGN);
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
                    && !self.out.has(FoldPreScan::UNINIT_LIT_ASSIGN)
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
                    Stmt::If(_, _, Some(_)) => self.out.set(FoldPreScan::IF_ELSE),
                    Stmt::While(..) | Stmt::LoopForever(..) => self.out.set(FoldPreScan::LOOP),
                    Stmt::Let(name, Some(rhs)) | Stmt::Const(name, rhs)
                        if self.local_names.contains(name) =>
                    {
                        match rhs {
                            Expr::Object(_) => self.out.set(FoldPreScan::LOCAL_OBJ_LIT),
                            Expr::Array(_) => self.out.set(FoldPreScan::LOCAL_ARRAY_LIT),
                            _ => {}
                        }
                    }
                    Stmt::Lets(decls)
                        if !self.out.has(FoldPreScan::LOCAL_OBJ_LIT)
                            || !self.out.has(FoldPreScan::LOCAL_ARRAY_LIT) =>
                    {
                        for (name, init) in decls {
                            if self.local_names.contains(name) {
                                match init {
                                    Some(Expr::Object(_)) => {
                                        self.out.set(FoldPreScan::LOCAL_OBJ_LIT);
                                    }
                                    Some(Expr::Array(_)) => {
                                        self.out.set(FoldPreScan::LOCAL_ARRAY_LIT);
                                    }
                                    _ => {}
                                }
                            }
                        }
                    }
                    Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(name), rhs))
                        if self.local_names.contains(name) =>
                    {
                        match rhs.as_ref() {
                            Expr::Object(_) => self.out.set(FoldPreScan::LOCAL_OBJ_LIT),
                            Expr::Array(_) => self.out.set(FoldPreScan::LOCAL_ARRAY_LIT),
                            _ => {}
                        }
                    }
                    Stmt::ExprStmt(Expr::Seq(items))
                        if !self.out.has(FoldPreScan::LOCAL_OBJ_LIT)
                            || !self.out.has(FoldPreScan::LOCAL_ARRAY_LIT) =>
                    {
                        for item in items {
                            if let Expr::Assign(AssignTarget::Ident(name), rhs) = item {
                                if self.local_names.contains(name) {
                                    match rhs.as_ref() {
                                        Expr::Object(_) => {
                                            self.out.set(FoldPreScan::LOCAL_OBJ_LIT);
                                        }
                                        Expr::Array(_) => {
                                            self.out.set(FoldPreScan::LOCAL_ARRAY_LIT);
                                        }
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
                        && !self.out.has(FoldPreScan::INT_TYPED_ARRAY_NEW)
                        && matches!(
                            callee.as_ref(),
                            Expr::Ident(id) if is_modular_int_typed_array_ctor(id)
                        )
                    {
                        self.out.set(FoldPreScan::INT_TYPED_ARRAY_NEW);
                    }
                    jsast::walk_expr(self, expr);
                }
                Expr::Call(callee, args) => {
                    if !self.in_arrow
                        && !self.out.has(FoldPreScan::UNWINDOW)
                        && rt_shim_member(callee) == Some(ShimHelper::Unwindow)
                    {
                        self.out.set(FoldPreScan::UNWINDOW);
                    }
                    if !self.in_arrow {
                        if let Expr::Member(recv, prop) = callee.as_ref() {
                            if prop == "charCodeAt" && args.len() == 1 {
                                self.out.set(FoldPreScan::CHAR_CODE_AT);
                            } else if prop == "slice"
                                && (args.len() == 1 || args.len() == 2)
                                && matches!(recv.as_ref(), Expr::Ident(id) if self.local_names.contains(id))
                            {
                                self.out.set(FoldPreScan::LOCAL_RANGE_SLICE);
                            }
                        }
                    }
                    if args.is_empty() {
                        if let Expr::Member(recv, prop) = callee.as_ref() {
                            if prop == "slice" {
                                self.out.set(FoldPreScan::ANY_ZERO_ARG_SLICE);
                                if !self.in_arrow
                                    && matches!(recv.as_ref(), Expr::Ident(id) if self.local_names.contains(id))
                                {
                                    self.out.set(FoldPreScan::LOCAL_IDENT_SLICE);
                                }
                            }
                        }
                    } else if args.len() == 1 {
                        if matches!(
                            callee.as_ref(),
                            Expr::Arrow(params, ArrowBody::Expr(_)) if params.len() == 1
                        ) {
                            self.out.set(FoldPreScan::ARROW_IIFE);
                        }
                    } else if !self.in_arrow
                        && !self.out.has(FoldPreScan::READ_ARRAY_IDENT_ARG)
                        && !self.local_names.is_empty()
                        && rt_shim_member(callee) == Some(ShimHelper::ReadArray)
                        && matches!(
                            args.as_slice(),
                            [ArgOrElem::Value(Expr::Ident(id)), ArgOrElem::Value(_)]
                                if self.local_names.contains(id)
                        )
                    {
                        self.out.set(FoldPreScan::READ_ARRAY_IDENT_ARG);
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

#[cfg(test)]
pub(super) fn fold_constants_and_switches(
    body: &mut Vec<Stmt>,
    uninit_locals: &HashSet<String>,
    local_names: &HashSet<String>,
) -> bool {
    let empty = HashSet::new();
    fold_constants_and_switches_with_slices(body, uninit_locals, local_names, &empty)
}

pub(super) fn fold_constants_and_switches_with_slices(
    body: &mut Vec<Stmt>,
    uninit_locals: &HashSet<String>,
    local_names: &HashSet<String>,
    immutable_slices: &HashSet<String>,
) -> bool {
    fold_constants_and_switches_with_slices_bounded(
        body,
        uninit_locals,
        local_names,
        immutable_slices,
        3,
    )
}

fn fold_constants_and_switches_with_slices_bounded(
    body: &mut Vec<Stmt>,
    uninit_locals: &HashSet<String>,
    local_names: &HashSet<String>,
    immutable_slices: &HashSet<String>,
    max_rounds: usize,
) -> bool {
    let mut any_changed = false;
    for _ in 0..max_rounds {
        let pre = prescan_fold_targets(body, local_names, uninit_locals);
        let strip_changed =
            if pre.has(FoldPreScan::ANY_ZERO_ARG_SLICE) || pre.has(FoldPreScan::ARROW_IIFE) {
                strip_redundant_read_array_slices(
                    body,
                    local_names,
                    pre.has(FoldPreScan::ANY_ZERO_ARG_SLICE)
                        && pre.has(FoldPreScan::READ_ARRAY_IDENT_ARG),
                )
            } else {
                false
            };
        let mut changed = strip_changed;
        if pre.has(FoldPreScan::UNWINDOW) {
            changed |= cse_straight_line_unwindow(body, local_names);
        }
        if !local_names.is_empty() && pre.has(FoldPreScan::LOCAL_OBJ_LIT) {
            changed |= remove_dead_write_only_obj_fields(body, local_names);
        }
        if !local_names.is_empty() && pre.has(FoldPreScan::LOCAL_ARRAY_LIT) {
            changed |= remove_dead_write_only_cell_arrays(body, local_names);
            changed |= unbox_single_slot_cell_arrays(body, local_names);
        }
        if !local_names.is_empty()
            && pre.has(FoldPreScan::LOOP)
            && pre.has(FoldPreScan::INT_TYPED_ARRAY_NEW)
        {
            changed |= elide_fresh_typed_array_zero_fill_loops(body, local_names);
        }
        if !local_names.is_empty() && (pre.has(FoldPreScan::LOCAL_IDENT_SLICE) || strip_changed) {
            changed |= elide_dead_source_slices(body, local_names);
        }
        if !local_names.is_empty()
            && pre.has(FoldPreScan::CHAR_CODE_AT)
            && pre.has(FoldPreScan::LOCAL_RANGE_SLICE)
        {
            changed |= elide_non_escaping_str_slices(body, local_names);
        }
        if !local_names.is_empty()
            && pre.has(FoldPreScan::LOOP)
            && pre.has(FoldPreScan::CHAR_CODE_AT)
        {
            changed |= fold_char_code_linear_search_to_index_of(body, local_names);
        }
        if !local_names.is_empty() && pre.has(FoldPreScan::LOCAL_OBJ_LIT) {
            changed |= unwrap_single_field_read_obj_lits(body, local_names);
            changed |= elide_redundant_native_vec_rewraps(body, local_names);
        }
        if !local_names.is_empty() && pre.has(FoldPreScan::IF_ELSE) {
            changed |= fold_duplicate_strict_eq_with_temp(body, local_names);
        }
        changed |= fold_stmt_list_with_slices(
            body,
            local_names,
            Some(pre.has(FoldPreScan::INT_TYPED_ARRAY_NEW)),
            immutable_slices,
        );
        if pre.has(FoldPreScan::IF_ELSE) {
            changed |= strip_dead_else_in_stmts(body);
        }
        if !uninit_locals.is_empty() && (pre.has(FoldPreScan::UNINIT_LIT_ASSIGN) || changed) {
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
        AssignTarget::Member { object: obj, prop } => match obj.as_ref() {
            Expr::Ident(id) => Some((id.as_str(), prop.as_str())),
            _ => None,
        },
        AssignTarget::Index(obj, key) => match (obj.as_ref(), key.as_ref()) {
            (Expr::Ident(id), Expr::Str(prop)) if prop != jsast::PROTO_KEY => {
                Some((id.as_str(), prop.as_str()))
            }
            _ => None,
        },
        _ => None,
    }
}

fn is_valid_plain_obj_lit(entries: &[(jsast::PropKey, Expr)]) -> bool {
    let mut seen: BTreeSet<&str> = BTreeSet::new();
    for (k, _) in entries {
        let Some(name) = k.as_plain() else {
            return false;
        };
        if !seen.insert(name.as_str()) {
            return false;
        }
    }
    true
}

fn extract_obj_lit_defs(
    stmt: &Stmt,
    allowed: impl Fn(&str) -> bool,
) -> Vec<(&str, &[(jsast::PropKey, Expr)])> {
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
