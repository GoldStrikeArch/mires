//! Dead trivially-pure local assignment cleanup and single-write copy propagation inside loops.

use std::collections::{HashMap, HashSet};

use mires_jsast::jsast::{self, AssignTarget, Expr, Stmt, Visit};

use super::super::super::ast_util::{
    any_local_stmt, scan_local_rw_usage, visit_local_writes_stmts,
};
use super::{apply_active_subst_stmt, visit_ident_reads_stmt};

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

/// Drops unread trivially-pure local assignments inside loops (including inside `Expr::Seq`).
fn drop_unread_in_loop_assigns(body: &mut Vec<Stmt>, local_names: &HashSet<String>) -> bool {
    let mut changed = false;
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
    changed
}

/// Propagates single-write local copies (`dst = src;`) inside loop blocks when `dst` is written
/// once globally, all reads lie in the trailing statements, and `src` is not rewritten before the
/// last read of `dst`.
fn propagate_in_loop_copies(body: &mut Vec<Stmt>, local_names: &HashSet<String>) -> bool {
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
        return false;
    }
    let rw = scan_local_rw_usage(body, Some(&copy_candidates));
    if rw.has_raw {
        return false;
    }
    let mut changed = false;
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

/// Drops dead trivially-pure local assignments inside loops and propagates single-write
/// local-to-local copies (`dst = src;`) across trailing statements where `src` is not rewritten.
pub(in super::super) fn cleanup_dead_local_assigns(
    body: &mut Vec<Stmt>,
    local_names: &HashSet<String>,
) -> bool {
    if !stmts_have_any_loop(body) {
        return false;
    }
    let dropped = drop_unread_in_loop_assigns(body, local_names);
    let propagated = propagate_in_loop_copies(body, local_names);
    dropped || propagated
}
