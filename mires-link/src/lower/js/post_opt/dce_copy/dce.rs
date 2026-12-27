//! Dead trivially-pure local assignment cleanup and single-write copy propagation inside loops.

use std::collections::{HashMap, HashSet};

use mires_jsast::jsast::{self, ArgOrElem, AssignTarget, BinOp, Expr, Stmt, UnOp, Visit, VisitMut};
use mires_jsast::ptr;
use mires_runtime::rt_helper::ShimHelper;

use super::super::super::ast_util::{
    any_local_stmt, rt_shim_member, scan_local_rw_usage, visit_local_writes_stmts, LocalWrite,
};
use super::{apply_active_subst_stmt, visit_ident_reads_stmt};

// =============================================================================================
// Dead local assignment & single-write local copy cleanup inside loops
// =============================================================================================

/// True iff `expr` is a pure, non-throwing constant zero-length dangling slice call
/// (`__rt.sfp(align, 0)` or `__rt.slice_from_parts(align, 0[, ±1])` with finite integer
/// `1 <= align < 4096` and `len === 0`). Verified against `runtime/shim/01_slots_boxes.js`:
/// when `len === 0` and `0 < p < 4096`, neither helper can ever throw or mutate observable state.
fn is_pure_const_empty_slice_call(expr: &Expr) -> bool {
    let Expr::Call(callee, args) = expr else {
        return false;
    };
    if !matches!(
        rt_shim_member(callee),
        Some(ShimHelper::Sfp | ShimHelper::SliceFromParts)
    ) {
        return false;
    }
    let valid_align = |e: &Expr| {
        matches!(
            e,
            Expr::Num(a)
                if a.is_finite()
                    && a.fract() == 0.0
                    && !a.is_sign_negative()
                    && *a >= 1.0
                    && *a < 4096.0
        )
    };
    let is_zero = |e: &Expr| matches!(e, Expr::Num(n) if *n == 0.0 && !n.is_sign_negative());
    match args.as_slice() {
        [ArgOrElem::Value(a), ArgOrElem::Value(len)] => valid_align(a) && is_zero(len),
        [ArgOrElem::Value(a), ArgOrElem::Value(len), ArgOrElem::Value(byte)] => {
            valid_align(a)
                && is_zero(len)
                && matches!(
                    byte,
                    Expr::Num(b) if *b == 1.0 || *b == -1.0
                )
        }
        _ => false,
    }
}

fn is_trivially_pure_rhs(expr: &Expr) -> bool {
    matches!(
        expr,
        Expr::Ident(_) | Expr::Num(_) | Expr::Str(_) | Expr::Bool(_) | Expr::Null | Expr::Undefined
    ) || is_pure_const_empty_slice_call(expr)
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

// =============================================================================================
// Dead pure expression statements & redundant entry `x = void 0;` cleanup
// =============================================================================================

/// True iff `expr` is a pure value expression allowed inside a compiler-emitted Mires slice/slot
/// descriptor literal `{ $b, $o [, $l] }` (no calls, assigns, `new`, spreads, or global idents).
fn is_pure_slot_desc_val(expr: &Expr, local_names: &HashSet<String>) -> bool {
    match expr {
        Expr::Num(_)
        | Expr::BigInt(_)
        | Expr::Str(_)
        | Expr::Bool(_)
        | Expr::Null
        | Expr::Undefined => true,
        Expr::Ident(id) => local_names.contains(id),
        Expr::Member(obj, _) => matches!(obj.as_ref(), Expr::Ident(id) if local_names.contains(id)),
        Expr::Unary(UnOp::Neg | UnOp::BitNot | UnOp::Pos, inner) => {
            is_pure_slot_desc_val(inner, local_names)
        }
        Expr::Binary(
            BinOp::Add
            | BinOp::Sub
            | BinOp::Mul
            | BinOp::BitOr
            | BinOp::BitAnd
            | BinOp::BitXor
            | BinOp::Shl
            | BinOp::Shr
            | BinOp::UShr,
            l,
            r,
        ) => is_pure_slot_desc_val(l, local_names) && is_pure_slot_desc_val(r, local_names),
        _ => false,
    }
}

/// True iff `entries` is a compiler-emitted 2- or 3-field Mires slot/slice descriptor literal
/// (`{ $b, $o }` or `{ $b, $o, $l }`) with strictly pure, side-effect-free field initializers.
fn is_pure_slot_or_slice_desc_literal(
    entries: &[(jsast::PropKey, Expr)],
    local_names: &HashSet<String>,
) -> bool {
    if entries.len() != 2 && entries.len() != 3 {
        return false;
    }
    let mut has_b = false;
    let mut has_o = false;
    let mut has_l = false;
    for (k, v) in entries {
        if k == ptr::BUF && !has_b {
            has_b = true;
        } else if k == ptr::OFF && !has_o {
            has_o = true;
        } else if k == ptr::LEN && !has_l {
            has_l = true;
        } else {
            return false;
        }
        if !is_pure_slot_desc_val(v, local_names) {
            return false;
        }
    }
    has_b && has_o && (entries.len() == 2 || has_l)
}

/// True iff a bare `Stmt::ExprStmt(expr)` is guaranteed side-effect-free and non-throwing.
fn is_droppable_pure_expr_stmt(
    expr: &Expr,
    local_names: &HashSet<String>,
    non_null_locals: &HashSet<String>,
) -> bool {
    match expr {
        Expr::Num(_)
        | Expr::BigInt(_)
        | Expr::Str(_)
        | Expr::Bool(_)
        | Expr::Null
        | Expr::Undefined
        | Expr::Arrow(..) => true,
        Expr::Ident(id) => local_names.contains(id),
        Expr::Unary(UnOp::Not | UnOp::Void | UnOp::TypeOf, inner) => {
            is_droppable_pure_expr_stmt(inner, local_names, non_null_locals)
        }
        Expr::Member(obj, _) => match obj.as_ref() {
            Expr::Object(_) | Expr::Array(_) | Expr::Str(_) | Expr::Num(_) | Expr::Bool(_) => {
                is_droppable_pure_expr_stmt(obj, local_names, non_null_locals)
            }
            Expr::Ident(id) => non_null_locals.contains(id),
            _ => false,
        },
        Expr::Object(entries) => {
            is_pure_slot_or_slice_desc_literal(entries, local_names)
                || entries
                    .iter()
                    .all(|(_, v)| is_droppable_pure_expr_stmt(v, local_names, non_null_locals))
        }
        Expr::Array(items) => items.iter().all(|it| {
            it.as_value()
                .is_some_and(|v| is_droppable_pure_expr_stmt(v, local_names, non_null_locals))
        }),
        Expr::Call(..) => is_pure_const_empty_slice_call(expr),
        _ => false,
    }
}

/// Records local identifiers unconditionally dereferenced via `id.prop` or `id[k]` on the entry
/// evaluation spine of `expr` (before any short-circuit / conditional branch), proving `id` is
/// non-nullish if `expr` completes normally.
fn collect_uncond_member_derefs(
    expr: &Expr,
    local_names: &HashSet<String>,
    out: &mut HashSet<String>,
) {
    match expr {
        Expr::Member(obj, _) => {
            if let Expr::Ident(id) = obj.as_ref() {
                if local_names.contains(id) {
                    out.insert(id.clone());
                }
            } else {
                collect_uncond_member_derefs(obj, local_names, out);
            }
        }
        Expr::Index(obj, idx) => {
            if let Expr::Ident(id) = obj.as_ref() {
                if local_names.contains(id) {
                    out.insert(id.clone());
                }
            } else {
                collect_uncond_member_derefs(obj, local_names, out);
            }
            collect_uncond_member_derefs(idx, local_names, out);
        }
        Expr::Assign(AssignTarget::Ident(_), rhs) => {
            collect_uncond_member_derefs(rhs, local_names, out);
        }
        Expr::Assign(AssignTarget::Member { object, .. }, rhs) => {
            if let Expr::Ident(id) = object.as_ref() {
                if local_names.contains(id) {
                    out.insert(id.clone());
                }
            } else {
                collect_uncond_member_derefs(object, local_names, out);
            }
            collect_uncond_member_derefs(rhs, local_names, out);
        }
        Expr::Assign(AssignTarget::Index(obj, idx), rhs) => {
            if let Expr::Ident(id) = obj.as_ref() {
                if local_names.contains(id) {
                    out.insert(id.clone());
                }
            } else {
                collect_uncond_member_derefs(obj, local_names, out);
            }
            collect_uncond_member_derefs(idx, local_names, out);
            collect_uncond_member_derefs(rhs, local_names, out);
        }
        Expr::Unary(_, inner) => collect_uncond_member_derefs(inner, local_names, out),
        Expr::Binary(op, l, r) => {
            collect_uncond_member_derefs(l, local_names, out);
            if !matches!(op, BinOp::And | BinOp::Or) {
                collect_uncond_member_derefs(r, local_names, out);
            }
        }
        Expr::Call(callee, args) => {
            collect_uncond_member_derefs(callee, local_names, out);
            for a in args {
                collect_uncond_member_derefs(a.expr(), local_names, out);
            }
        }
        _ => {}
    }
}

fn update_non_null_locals_for_stmt(
    stmt: &Stmt,
    local_names: &HashSet<String>,
    non_null: &mut HashSet<String>,
) {
    // First record unconditional property reads from top-level expressions before any writes.
    match stmt {
        Stmt::ExprStmt(e) => collect_uncond_member_derefs(e, local_names, non_null),
        Stmt::Let(_, Some(e)) | Stmt::Const(_, e) => {
            collect_uncond_member_derefs(e, local_names, non_null);
        }
        Stmt::Lets(decls) => {
            for (_, init) in decls {
                if let Some(e) = init {
                    collect_uncond_member_derefs(e, local_names, non_null);
                }
            }
        }
        Stmt::If(cond, _, _) => collect_uncond_member_derefs(cond, local_names, non_null),
        _ => {}
    }
    // Invalidate any local written by `stmt` (then re-mark direct non-null literal assignments).
    let res = visit_local_writes_stmts(std::slice::from_ref(stmt), |name, kind, ctx| {
        if !ctx.scope.targets_outer() {
            return;
        }
        non_null.remove(name);
        if ctx.scope.is_direct() && local_names.contains(name) {
            if let LocalWrite::Assign(rhs) | LocalWrite::LetInit(rhs) | LocalWrite::ConstInit(rhs) =
                kind
            {
                if matches!(
                    rhs,
                    Expr::Object(_)
                        | Expr::Array(_)
                        | Expr::New(..)
                        | Expr::Str(_)
                        | Expr::Num(_)
                        | Expr::Bool(_)
                ) {
                    non_null.insert(name.to_owned());
                }
            }
        }
    });
    if res.has_raw {
        non_null.clear();
    }
}

fn drop_dead_pure_expr_stmts_in_block(
    stmts: &mut Vec<Stmt>,
    local_names: &HashSet<String>,
    incoming_non_null: &HashSet<String>,
) -> bool {
    let mut changed = false;
    let mut non_null = incoming_non_null.clone();
    let mut write_idx = 0usize;
    for read_idx in 0..stmts.len() {
        let mut drop_stmt = false;
        match &mut stmts[read_idx] {
            Stmt::FunctionDecl { .. } => {}
            Stmt::ExprStmt(expr) if is_droppable_pure_expr_stmt(expr, local_names, &non_null) => {
                drop_stmt = true;
                changed = true;
            }
            Stmt::ExprStmt(Expr::Seq(arms)) => {
                let before = arms.len();
                arms.retain(|arm| !is_droppable_pure_expr_stmt(arm, local_names, &non_null));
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
            Stmt::Block(inner) => {
                changed |= drop_dead_pure_expr_stmts_in_block(inner, local_names, &non_null);
            }
            Stmt::Labeled(_, inner) => {
                let mut tmp = vec![std::mem::replace(inner.as_mut(), Stmt::Block(Vec::new()))];
                changed |= drop_dead_pure_expr_stmts_in_block(&mut tmp, local_names, &non_null);
                **inner = tmp.pop().unwrap_or_else(|| Stmt::Block(Vec::new()));
            }
            Stmt::If(_, then_b, else_b) => {
                changed |= drop_dead_pure_expr_stmts_in_block(then_b, local_names, &non_null);
                if let Some(eb) = else_b {
                    changed |= drop_dead_pure_expr_stmts_in_block(eb, local_names, &non_null);
                }
            }
            Stmt::While(_, inner) | Stmt::LoopForever(inner) => {
                let empty = HashSet::new();
                changed |= drop_dead_pure_expr_stmts_in_block(inner, local_names, &empty);
            }
            Stmt::Switch(_, cases) => {
                let empty = HashSet::new();
                for c in cases {
                    changed |=
                        drop_dead_pure_expr_stmts_in_block(c.body_mut(), local_names, &empty);
                }
            }
            Stmt::TryCatch { body, handler, .. } => {
                let empty = HashSet::new();
                changed |= drop_dead_pure_expr_stmts_in_block(body, local_names, &empty);
                changed |= drop_dead_pure_expr_stmts_in_block(handler, local_names, &empty);
            }
            _ => {}
        }
        if !drop_stmt {
            update_non_null_locals_for_stmt(&stmts[read_idx], local_names, &mut non_null);
            if write_idx != read_idx {
                stmts.swap(write_idx, read_idx);
            }
            write_idx += 1;
        }
    }
    stmts.truncate(write_idx);
    changed
}

/// Drops bare side-effect-free expression statements (`({ $b: q.buf, $o: 0, $l: q.len });`,
/// dead `i.s;` after proven non-null deref, dead literals/local idents/pure object & array
/// literals).
pub(in super::super) fn drop_dead_pure_expr_stmts(
    body: &mut Vec<Stmt>,
    local_names: &HashSet<String>,
) -> bool {
    let empty = HashSet::new();
    drop_dead_pure_expr_stmts_in_block(body, local_names, &empty)
}

fn stmt_contains_loop_or_try(stmt: &Stmt) -> bool {
    any_local_stmt(std::slice::from_ref(stmt), |s| {
        matches!(
            s,
            Stmt::While(..) | Stmt::LoopForever(..) | Stmt::TryCatch { .. }
        )
    })
}

/// Drops redundant `x = void 0;` assignments in the straight-line entry prefix of a function body
/// when `x` is a non-captured, non-shadowed uninitialized `let x;` binding that has not yet been
/// assigned any non-`undefined` value.
pub(in super::super) fn drop_redundant_entry_undef_assigns(
    body: &mut Vec<Stmt>,
    uninit_locals: &HashSet<String>,
) -> bool {
    if uninit_locals.is_empty() || body.is_empty() {
        return false;
    }
    // Fast pre-check: require at least one top-level `x = void 0;` in the entry prefix before
    // running `scan_local_rw_usage`.
    let mut has_cand = false;
    for stmt in body.iter() {
        if stmt_contains_loop_or_try(stmt) {
            break;
        }
        match stmt {
            Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(x), rhs))
                if matches!(rhs.as_ref(), Expr::Undefined) && uninit_locals.contains(x) =>
            {
                has_cand = true;
                break;
            }
            Stmt::ExprStmt(Expr::Seq(arms))
                if arms.iter().any(|arm| {
                    matches!(
                        arm,
                        Expr::Assign(AssignTarget::Ident(x), rhs)
                            if matches!(rhs.as_ref(), Expr::Undefined) && uninit_locals.contains(x)
                    )
                }) =>
            {
                has_cand = true;
                break;
            }
            _ => {}
        }
    }
    if !has_cand {
        return false;
    }

    let rw = scan_local_rw_usage(body, Some(uninit_locals));
    if rw.has_raw {
        return false;
    }
    let mut still_undef: HashSet<String> = uninit_locals
        .iter()
        .filter(|name| {
            rw.usage
                .get(*name)
                .is_some_and(|u| !u.in_closure && !u.shadowed)
        })
        .cloned()
        .collect();
    if still_undef.is_empty() {
        return false;
    }

    let mut changed = false;
    let mut write_idx = 0usize;
    let mut stopped = false;
    for read_idx in 0..body.len() {
        let mut drop_stmt = false;
        if !stopped && !still_undef.is_empty() {
            if stmt_contains_loop_or_try(&body[read_idx]) {
                stopped = true;
            } else {
                match &mut body[read_idx] {
                    Stmt::Let(_, None) | Stmt::Comment(_) | Stmt::Loc(_) => {}
                    Stmt::Lets(decls) => {
                        for (name, init) in decls.iter() {
                            if let Some(rhs) = init {
                                still_undef.remove(name);
                                let _ = visit_local_writes_stmts(
                                    &[Stmt::ExprStmt(rhs.clone())],
                                    |w, _, _| {
                                        still_undef.remove(w);
                                    },
                                );
                            }
                        }
                    }
                    Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(name), rhs)) => {
                        if matches!(rhs.as_ref(), Expr::Undefined) && still_undef.contains(name) {
                            drop_stmt = true;
                            changed = true;
                        } else {
                            still_undef.remove(name);
                            let res = visit_local_writes_stmts(
                                std::slice::from_ref(&body[read_idx]),
                                |w, _, _| {
                                    still_undef.remove(w);
                                },
                            );
                            if res.has_raw {
                                stopped = true;
                            }
                        }
                    }
                    Stmt::ExprStmt(Expr::Seq(arms)) => {
                        let mut keep_mask = Vec::with_capacity(arms.len());
                        let mut removed_any = false;
                        for arm in arms.iter() {
                            if let Expr::Assign(AssignTarget::Ident(name), rhs) = arm {
                                if matches!(rhs.as_ref(), Expr::Undefined)
                                    && still_undef.contains(name)
                                {
                                    keep_mask.push(false);
                                    removed_any = true;
                                    continue;
                                }
                            }
                            let res = visit_local_writes_stmts(
                                &[Stmt::ExprStmt(arm.clone())],
                                |w, _, _| {
                                    still_undef.remove(w);
                                },
                            );
                            if res.has_raw {
                                stopped = true;
                            }
                            keep_mask.push(true);
                        }
                        if removed_any {
                            let mut k = 0usize;
                            arms.retain(|_| {
                                let keep = keep_mask[k];
                                k += 1;
                                keep
                            });
                            changed = true;
                            if arms.is_empty() {
                                drop_stmt = true;
                            } else if arms.len() == 1 {
                                let sole = arms.pop().expect("single arm");
                                body[read_idx] = Stmt::ExprStmt(sole);
                            }
                        }
                    }
                    other => {
                        let res =
                            visit_local_writes_stmts(std::slice::from_ref(other), |w, _, _| {
                                still_undef.remove(w);
                            });
                        if res.has_raw {
                            stopped = true;
                        }
                    }
                }
            }
        }
        if !drop_stmt {
            if write_idx != read_idx {
                body.swap(write_idx, read_idx);
            }
            write_idx += 1;
        }
    }
    body.truncate(write_idx);
    changed
}

// =============================================================================================
// Post-coalescing & post-opt ephemeral `__rt.box` deref collapse
// =============================================================================================

fn match_rt_box_single_arg(expr: &Expr) -> Option<&Expr> {
    let Expr::Call(callee, args) = expr else {
        return None;
    };
    let Expr::Member(recv, prop) = callee.as_ref() else {
        return None;
    };
    if !matches!(recv.as_ref(), Expr::Ident(id) if id == "__rt")
        || prop != mires_runtime::rt_helper::ShimHelper::Box.name()
    {
        return None;
    }
    match args.as_slice() {
        [jsast::ArgOrElem::Value(inner)] => Some(inner),
        _ => None,
    }
}

fn match_box_slot_deref_ident(expr: &Expr) -> Option<&str> {
    let Expr::Index(buf, off) = expr else {
        return None;
    };
    let (Expr::Member(b_obj, b_prop), Expr::Member(o_obj, o_prop)) = (buf.as_ref(), off.as_ref())
    else {
        return None;
    };
    if b_prop != ptr::BUF || o_prop != ptr::OFF {
        return None;
    }
    match (b_obj.as_ref(), o_obj.as_ref()) {
        (Expr::Ident(a), Expr::Ident(b)) if a == b => Some(a.as_str()),
        _ => None,
    }
}

fn match_ephemeral_box_seq_tail(expr: &Expr) -> Option<(&str, &Expr)> {
    let Expr::Seq(items) = expr else {
        return None;
    };
    if items.len() < 2 {
        return None;
    }
    let n = items.len();
    let Expr::Assign(AssignTarget::Ident(tmp), rhs) = &items[n - 2] else {
        return None;
    };
    let inner = match_rt_box_single_arg(rhs)?;
    if match_box_slot_deref_ident(&items[n - 1]) != Some(tmp.as_str()) {
        return None;
    }
    Some((tmp.as_str(), inner))
}

fn try_collapse_ephemeral_box_seq(expr: &mut Expr, expected_tmp: Option<&str>) -> bool {
    let Some((tmp, _)) = match_ephemeral_box_seq_tail(expr) else {
        return false;
    };
    if expected_tmp.is_some_and(|e| e != tmp) {
        return false;
    }
    let Expr::Seq(items) = expr else {
        return false;
    };
    items.pop();
    if let Some(Expr::Assign(_, rhs)) = items.pop() {
        if let Expr::Call(_, mut args) = *rhs {
            if let Some(jsast::ArgOrElem::Value(arg)) = args.pop() {
                items.push(arg);
            }
        }
    }
    if items.len() == 1 {
        *expr = items.pop().expect("single");
    }
    true
}

fn collapse_overwritten_box_in_expr(
    expr: &mut Expr,
    lhs: &str,
    lhs_read_later: &mut bool,
    changed: &mut bool,
) {
    match expr {
        Expr::Object(entries) => {
            for (_, val) in entries.iter_mut().rev() {
                collapse_overwritten_box_in_expr(val, lhs, lhs_read_later, changed);
            }
        }
        Expr::Array(items) => {
            for item in items.iter_mut().rev() {
                match item {
                    jsast::ArgOrElem::Value(val) => {
                        collapse_overwritten_box_in_expr(val, lhs, lhs_read_later, changed);
                    }
                    jsast::ArgOrElem::Spread(val) => {
                        if super::super::super::ast_util::expr_mentions_ident(val, lhs) {
                            *lhs_read_later = true;
                        }
                    }
                }
            }
        }
        Expr::Call(callee, args) | Expr::New(callee, args) => {
            for arg in args.iter_mut().rev() {
                match arg {
                    jsast::ArgOrElem::Value(val) => {
                        collapse_overwritten_box_in_expr(val, lhs, lhs_read_later, changed);
                    }
                    jsast::ArgOrElem::Spread(val) => {
                        if super::super::super::ast_util::expr_mentions_ident(val, lhs) {
                            *lhs_read_later = true;
                        }
                    }
                }
            }
            if super::super::super::ast_util::expr_mentions_ident(callee, lhs) {
                *lhs_read_later = true;
            }
        }
        Expr::Seq(_) => {
            if !*lhs_read_later && try_collapse_ephemeral_box_seq(expr, Some(lhs)) {
                *changed = true;
                if super::super::super::ast_util::expr_mentions_ident(expr, lhs) {
                    *lhs_read_later = true;
                }
            } else if let Expr::Seq(items) = expr {
                for item in items.iter_mut().rev() {
                    collapse_overwritten_box_in_expr(item, lhs, lhs_read_later, changed);
                }
            }
        }
        other => {
            if super::super::super::ast_util::expr_mentions_ident(other, lhs) {
                *lhs_read_later = true;
            }
        }
    }
}

fn fold_single_use_ephemeral_boxes(
    body: &mut [Stmt],
    all_locals: &HashSet<String>,
    blocked: &HashSet<String>,
    ephemeral_sites: &HashMap<String, usize>,
) -> bool {
    if ephemeral_sites.is_empty() {
        return false;
    }
    let cands: HashSet<String> = ephemeral_sites
        .keys()
        .filter(|name| all_locals.contains(*name) && !blocked.contains(*name))
        .cloned()
        .collect();
    if cands.is_empty() {
        return false;
    }
    let rw = scan_local_rw_usage(body, Some(&cands));
    if rw.has_raw {
        return false;
    }
    let single_use_tmps: HashSet<String> = cands
        .into_iter()
        .filter(|name| {
            let sites = ephemeral_sites.get(name).copied().unwrap_or(0);
            sites > 0
                && rw.usage.get(name).is_some_and(|u| {
                    !u.in_closure && !u.shadowed && u.reads == sites.saturating_mul(2)
                })
        })
        .collect();
    if single_use_tmps.is_empty() {
        return false;
    }

    struct SingleUseFolder<'a> {
        tmps: &'a HashSet<String>,
        changed: bool,
    }
    impl SingleUseFolder<'_> {
        fn try_fold(&mut self, expr: &mut Expr) {
            let Some((tmp, inner)) = match_ephemeral_box_seq_tail(expr) else {
                return;
            };
            if !self.tmps.contains(tmp)
                || super::super::super::ast_util::expr_mentions_ident(inner, tmp)
            {
                return;
            }
            if try_collapse_ephemeral_box_seq(expr, None) {
                self.changed = true;
            }
        }
    }
    impl VisitMut for SingleUseFolder<'_> {
        fn visit_stmt_mut(&mut self, stmt: &mut Stmt) {
            if matches!(stmt, Stmt::FunctionDecl { .. }) {
                return;
            }
            jsast::walk_stmt_mut(self, stmt);
        }
        fn visit_expr_mut(&mut self, expr: &mut Expr) {
            match expr {
                Expr::Arrow(..) => {}
                Expr::Call(callee, args) | Expr::New(callee, args) => {
                    // Preserve detached `this` binding if a direct call callee is an
                    // ephemeral seq wrapping a member/index expression.
                    let preserve_callee_seq =
                        match_ephemeral_box_seq_tail(callee).is_some_and(|(_, inner)| {
                            matches!(inner, Expr::Member(..) | Expr::Index(..))
                        });
                    if preserve_callee_seq {
                        jsast::walk_expr_mut(self, callee);
                    } else {
                        self.visit_expr_mut(callee);
                    }
                    for arg in args {
                        self.visit_expr_mut(arg.expr_mut());
                    }
                }
                _ => {
                    jsast::walk_expr_mut(self, expr);
                    self.try_fold(expr);
                }
            }
        }
    }

    let mut folder = SingleUseFolder {
        tmps: &single_use_tmps,
        changed: false,
    };
    folder.visit_stmts_mut(body);
    folder.changed
}

fn walk_overwritten_box_stmts(
    stmts: &mut [Stmt],
    all_locals: &HashSet<String>,
    blocked: &HashSet<String>,
    in_try: bool,
    changed: &mut bool,
) {
    for stmt in stmts.iter_mut() {
        match stmt {
            Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(lhs), rhs))
                if !in_try
                    && all_locals.contains(lhs.as_str())
                    && !blocked.contains(lhs.as_str()) =>
            {
                let mut lhs_read_later = false;
                collapse_overwritten_box_in_expr(rhs, lhs.as_str(), &mut lhs_read_later, changed);
            }
            Stmt::Block(b) | Stmt::While(_, b) | Stmt::LoopForever(b) => {
                walk_overwritten_box_stmts(b, all_locals, blocked, in_try, changed);
            }
            Stmt::If(_, tb, eb) => {
                walk_overwritten_box_stmts(tb, all_locals, blocked, in_try, changed);
                if let Some(eb) = eb {
                    walk_overwritten_box_stmts(eb, all_locals, blocked, in_try, changed);
                }
            }
            Stmt::Switch(_, cases) => {
                for case in cases {
                    walk_overwritten_box_stmts(
                        case.body_mut(),
                        all_locals,
                        blocked,
                        in_try,
                        changed,
                    );
                }
            }
            Stmt::Labeled(_, inner) => match inner.as_mut() {
                Stmt::Block(b) | Stmt::While(_, b) | Stmt::LoopForever(b) => {
                    walk_overwritten_box_stmts(b, all_locals, blocked, in_try, changed);
                }
                Stmt::Switch(_, cases) => {
                    for case in cases {
                        walk_overwritten_box_stmts(
                            case.body_mut(),
                            all_locals,
                            blocked,
                            in_try,
                            changed,
                        );
                    }
                }
                _ => {}
            },
            Stmt::TryCatch { body, handler, .. } => {
                walk_overwritten_box_stmts(body, all_locals, blocked, true, changed);
                walk_overwritten_box_stmts(handler, all_locals, blocked, in_try, changed);
            }
            _ => {}
        }
    }
}

/// Collapses immediately-dereferenced ephemeral `__rt.box` patterns exposed by post-opt or local
/// coalescing:
/// 1. Any nested single-use `(tmp = __rt.box(expr), tmp.$b[tmp.$o])` -> `expr` (e.g. inside
///    object literals, array literals, call arguments, or returns) whenever `tmp` is a local with
///    zero reads outside its own immediate deref(s), outside closures and `Expr::Raw`.
/// 2. Overwritten-LHS patterns (`d = { $p: (d = __rt.box(d), d.$b[d.$o]), $m: $r }`) whenever the
///    enclosing assignment unconditionally overwrites `lhs` with no intervening read, outside `try`
///    bodies and closures, and with zero `Expr::Raw(_)`.
pub(in super::super) fn collapse_overwritten_ephemeral_rt_box(
    params: &[String],
    body: &mut [Stmt],
) -> bool {
    let has_box = jsast::any_expr_in_stmts(body, |e| match_rt_box_single_arg(e).is_some());
    if !has_box {
        return false;
    }

    struct Scan {
        all_locals: HashSet<String>,
        decls: HashMap<String, usize>,
        blocked: HashSet<String>,
        ephemeral_sites: HashMap<String, usize>,
        in_closure: bool,
        has_raw: bool,
    }
    impl Scan {
        fn note_decl(&mut self, name: &str) {
            if self.in_closure {
                self.blocked.insert(name.to_owned());
                return;
            }
            self.all_locals.insert(name.to_owned());
            let c = self.decls.entry(name.to_owned()).or_default();
            *c += 1;
            if *c > 1 {
                self.blocked.insert(name.to_owned());
            }
        }
    }
    impl Visit for Scan {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            if self.has_raw {
                return;
            }
            match stmt {
                Stmt::Let(n, init) => {
                    self.note_decl(n);
                    if let Some(e) = init {
                        self.visit_expr(e);
                    }
                }
                Stmt::Const(n, e) => {
                    self.note_decl(n);
                    self.visit_expr(e);
                }
                Stmt::Lets(decls) => {
                    for (n, init) in decls {
                        self.note_decl(n);
                        if let Some(e) = init {
                            self.visit_expr(e);
                        }
                    }
                }
                Stmt::TryCatch {
                    body,
                    binding,
                    handler,
                } => {
                    self.blocked.insert(binding.clone());
                    self.visit_stmts(body);
                    self.visit_stmts(handler);
                }
                Stmt::FunctionDecl { name, params, body } => {
                    self.blocked.insert(name.clone());
                    for p in params {
                        self.blocked.insert(p.clone());
                    }
                    let prev = self.in_closure;
                    self.in_closure = true;
                    self.visit_stmts(body);
                    self.in_closure = prev;
                }
                _ => jsast::walk_stmt(self, stmt),
            }
        }
        fn visit_expr(&mut self, expr: &Expr) {
            if self.has_raw {
                return;
            }
            if !self.in_closure {
                if let Some((tmp, inner)) = match_ephemeral_box_seq_tail(expr) {
                    if !super::super::super::ast_util::expr_mentions_ident(inner, tmp) {
                        *self.ephemeral_sites.entry(tmp.to_owned()).or_default() += 1;
                    }
                }
            }
            match expr {
                Expr::Raw(_) => self.has_raw = true,
                Expr::Ident(id) if self.in_closure => {
                    self.blocked.insert(id.clone());
                }
                Expr::Assign(AssignTarget::Ident(id), rhs)
                | Expr::CompoundAssign(_, AssignTarget::Ident(id), rhs)
                    if self.in_closure =>
                {
                    self.blocked.insert(id.clone());
                    self.visit_expr(rhs);
                }
                Expr::Arrow(params, arrow_body) => {
                    for p in params {
                        self.blocked.insert(p.clone());
                    }
                    let prev = self.in_closure;
                    self.in_closure = true;
                    match arrow_body {
                        jsast::ArrowBody::Expr(e) => self.visit_expr(e),
                        jsast::ArrowBody::Block(stmts) => self.visit_stmts(stmts),
                    }
                    self.in_closure = prev;
                }
                _ => jsast::walk_expr(self, expr),
            }
        }
    }

    let mut scan = Scan {
        all_locals: params.iter().cloned().collect(),
        decls: params.iter().map(|p| (p.clone(), 1usize)).collect(),
        blocked: HashSet::new(),
        ephemeral_sites: HashMap::new(),
        in_closure: false,
        has_raw: false,
    };
    scan.visit_stmts(body);
    if scan.has_raw {
        return false;
    }

    let mut changed = fold_single_use_ephemeral_boxes(
        body,
        &scan.all_locals,
        &scan.blocked,
        &scan.ephemeral_sites,
    );
    walk_overwritten_box_stmts(body, &scan.all_locals, &scan.blocked, false, &mut changed);
    changed
}

// =================================================================================================
// Straight-line copy-chain propagation & dead pure copy cleanup (`select_unpredictable` chains)
// =================================================================================================

#[derive(Clone, Debug, Eq, PartialEq)]
struct CopyEntry {
    root: String,
    /// `1` for direct `k = f`; `>= 2` for chained `p = k` (where `k -> f`).
    depth: u8,
}

type CopyMap = HashMap<String, CopyEntry>;

fn invalidate_copy_ident(copies: &mut CopyMap, ident: &str) {
    copies.remove(ident);
    copies.retain(|_, entry| entry.root != ident);
}

fn intersect_copy_maps(a: &CopyMap, b: &CopyMap) -> CopyMap {
    let mut out = CopyMap::new();
    for (k, v) in a {
        if let Some(bv) = b.get(k) {
            if bv.root == v.root {
                out.insert(
                    k.clone(),
                    CopyEntry {
                        root: v.root.clone(),
                        depth: v.depth.min(bv.depth),
                    },
                );
            }
        }
    }
    out
}

fn copy_stmts_always_exit(stmts: &[Stmt]) -> bool {
    matches!(
        stmts.last(),
        Some(Stmt::Return(_) | Stmt::Throw(_) | Stmt::Break(_) | Stmt::Continue(_))
    )
}

struct CopyChainProp<'a> {
    trackable: &'a HashSet<String>,
    changed: bool,
}

impl CopyChainProp<'_> {
    fn record_assign(&mut self, lhs: &str, rhs: &mut Expr, copies: &mut CopyMap, in_loop: bool) {
        let chained_entry = if let Expr::Ident(src) = rhs {
            if let Some(entry) = copies.get(src).cloned() {
                if self.trackable.contains(lhs) && entry.root != lhs {
                    *src = entry.root.clone();
                    self.changed = true;
                    Some(CopyEntry {
                        root: entry.root,
                        depth: entry.depth.saturating_add(1),
                    })
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            self.rewrite_expr(rhs, copies, in_loop);
            None
        };
        invalidate_copy_ident(copies, lhs);
        if let Some(entry) = chained_entry {
            copies.insert(lhs.to_owned(), entry);
        } else if self.trackable.contains(lhs) {
            if let Expr::Ident(src) = rhs {
                if src != lhs && self.trackable.contains(src) {
                    copies.insert(
                        lhs.to_owned(),
                        CopyEntry {
                            root: src.clone(),
                            depth: 1,
                        },
                    );
                }
            }
        }
    }

    fn rewrite_expr(&mut self, expr: &mut Expr, copies: &mut CopyMap, in_loop: bool) {
        match expr {
            Expr::Ident(id) => {
                // Inside loops, propagate all straight-line copies (`depth >= 1`). Outside loops,
                // propagate multi-hop copy chains (`depth >= 2`, e.g. `k = f; p = k; r = o ? p : q`)
                // while leaving deliberate single-hop bindings (`y = x; return [y, acc]`) intact.
                if let Some(entry) = copies.get(id) {
                    if in_loop || entry.depth >= 2 {
                        *id = entry.root.clone();
                        self.changed = true;
                    }
                }
            }
            Expr::Num(_)
            | Expr::Str(_)
            | Expr::Bool(_)
            | Expr::Null
            | Expr::Undefined
            | Expr::BigInt(_)
            | Expr::Arrow(..) => {}
            Expr::Raw(_) => {
                copies.clear();
            }
            Expr::Unary(_, inner) => self.rewrite_expr(inner, copies, in_loop),
            Expr::Member(obj, _) => self.rewrite_expr(obj, copies, in_loop),
            Expr::Index(obj, idx) => {
                self.rewrite_expr(obj, copies, in_loop);
                self.rewrite_expr(idx, copies, in_loop);
            }
            Expr::Binary(BinOp::And | BinOp::Or, l, r) => {
                self.rewrite_expr(l, copies, in_loop);
                let mut r_copies = copies.clone();
                self.rewrite_expr(r, &mut r_copies, in_loop);
                *copies = intersect_copy_maps(copies, &r_copies);
            }
            Expr::Binary(_, l, r) => {
                self.rewrite_expr(l, copies, in_loop);
                self.rewrite_expr(r, copies, in_loop);
            }
            Expr::Cond(c, t, e) => {
                self.rewrite_expr(c, copies, in_loop);
                let mut t_copies = copies.clone();
                let mut e_copies = copies.clone();
                self.rewrite_expr(t, &mut t_copies, in_loop);
                self.rewrite_expr(e, &mut e_copies, in_loop);
                *copies = intersect_copy_maps(&t_copies, &e_copies);
            }
            Expr::Assign(lhs, rhs) => match lhs {
                AssignTarget::Ident(dst) => {
                    self.record_assign(dst.as_str(), rhs, copies, in_loop);
                }
                AssignTarget::Member { object, .. } => {
                    self.rewrite_expr(object, copies, in_loop);
                    self.rewrite_expr(rhs, copies, in_loop);
                }
                AssignTarget::Index(obj, idx) => {
                    self.rewrite_expr(obj, copies, in_loop);
                    self.rewrite_expr(idx, copies, in_loop);
                    self.rewrite_expr(rhs, copies, in_loop);
                }
            },
            Expr::CompoundAssign(_, lhs, rhs) => match lhs {
                AssignTarget::Ident(dst) => {
                    self.rewrite_expr(rhs, copies, in_loop);
                    invalidate_copy_ident(copies, dst);
                }
                AssignTarget::Member { object, .. } => {
                    self.rewrite_expr(object, copies, in_loop);
                    self.rewrite_expr(rhs, copies, in_loop);
                }
                AssignTarget::Index(obj, idx) => {
                    self.rewrite_expr(obj, copies, in_loop);
                    self.rewrite_expr(idx, copies, in_loop);
                    self.rewrite_expr(rhs, copies, in_loop);
                }
            },
            Expr::Seq(items) => {
                for it in items {
                    self.rewrite_expr(it, copies, in_loop);
                }
            }
            Expr::Call(callee, args) | Expr::New(callee, args) => {
                self.rewrite_expr(callee, copies, in_loop);
                for arg in args {
                    match arg {
                        jsast::ArgOrElem::Value(e) | jsast::ArgOrElem::Spread(e) => {
                            self.rewrite_expr(e, copies, in_loop);
                        }
                    }
                }
            }
            Expr::Array(items) => {
                for it in items {
                    match it {
                        jsast::ArgOrElem::Value(e) | jsast::ArgOrElem::Spread(e) => {
                            self.rewrite_expr(e, copies, in_loop);
                        }
                    }
                }
            }
            Expr::Object(entries) => {
                for (_, v) in entries {
                    self.rewrite_expr(v, copies, in_loop);
                }
            }
        }
    }

    fn rewrite_stmts(&mut self, stmts: &mut [Stmt], copies: &mut CopyMap, in_loop: bool) {
        for stmt in stmts {
            match stmt {
                Stmt::FunctionDecl { .. }
                | Stmt::Import { .. }
                | Stmt::Comment(_)
                | Stmt::Loc(_) => {}
                Stmt::ExprStmt(e) => self.rewrite_expr(e, copies, in_loop),
                Stmt::Return(opt) => {
                    if let Some(e) = opt {
                        self.rewrite_expr(e, copies, in_loop);
                    }
                    copies.clear();
                }
                Stmt::Throw(e) => {
                    self.rewrite_expr(e, copies, in_loop);
                    copies.clear();
                }
                Stmt::Break(_) | Stmt::Continue(_) => copies.clear(),
                Stmt::Let(n, Some(rhs)) | Stmt::Const(n, rhs) => {
                    self.record_assign(n.as_str(), rhs, copies, in_loop);
                }
                Stmt::Let(n, None) => invalidate_copy_ident(copies, n),
                Stmt::Lets(decls) => {
                    for (n, init) in decls {
                        if let Some(rhs) = init {
                            self.record_assign(n.as_str(), rhs, copies, in_loop);
                        } else {
                            invalidate_copy_ident(copies, n);
                        }
                    }
                }
                Stmt::Block(b) => self.rewrite_stmts(b, copies, in_loop),
                Stmt::If(cond, tb, eb) => {
                    self.rewrite_expr(cond, copies, in_loop);
                    let mut t_copies = copies.clone();
                    let mut e_copies = copies.clone();
                    self.rewrite_stmts(tb, &mut t_copies, in_loop);
                    if let Some(e) = eb {
                        self.rewrite_stmts(e, &mut e_copies, in_loop);
                    }
                    let t_exits = copy_stmts_always_exit(tb);
                    let e_exits = eb.as_deref().is_some_and(copy_stmts_always_exit);
                    *copies = match (t_exits, e_exits) {
                        (true, true) => CopyMap::new(),
                        (true, false) => e_copies,
                        (false, true) => t_copies,
                        (false, false) => intersect_copy_maps(&t_copies, &e_copies),
                    };
                }
                Stmt::While(cond, b) => {
                    copies.clear();
                    let mut cond_c = CopyMap::new();
                    self.rewrite_expr(cond, &mut cond_c, true);
                    let mut body_c = CopyMap::new();
                    self.rewrite_stmts(b, &mut body_c, true);
                    copies.clear();
                }
                Stmt::LoopForever(b) => {
                    copies.clear();
                    let mut body_c = CopyMap::new();
                    self.rewrite_stmts(b, &mut body_c, true);
                    copies.clear();
                }
                Stmt::Labeled(_, inner) => {
                    copies.clear();
                    let mut inner_c = CopyMap::new();
                    self.rewrite_stmts(std::slice::from_mut(inner.as_mut()), &mut inner_c, in_loop);
                    copies.clear();
                }
                Stmt::Switch(disc, cases) => {
                    self.rewrite_expr(disc, copies, in_loop);
                    for case in cases {
                        let mut case_c = CopyMap::new();
                        self.rewrite_stmts(case.body_mut(), &mut case_c, in_loop);
                    }
                    copies.clear();
                }
                Stmt::TryCatch { body, handler, .. } => {
                    copies.clear();
                    let mut b_c = CopyMap::new();
                    self.rewrite_stmts(body, &mut b_c, in_loop);
                    let mut h_c = CopyMap::new();
                    self.rewrite_stmts(handler, &mut h_c, in_loop);
                    copies.clear();
                }
            }
        }
    }
}

fn visit_ident_reads_expr(expr: &Expr, mut f: impl FnMut(&str)) {
    struct Reader<F>(F);
    impl<F: FnMut(&str)> Visit for Reader<F> {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            if !matches!(stmt, Stmt::FunctionDecl { .. }) {
                jsast::walk_stmt(self, stmt);
            }
        }
        fn visit_expr(&mut self, expr: &Expr) {
            match expr {
                Expr::Arrow(..) => {}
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
    Reader(&mut f).visit_expr(expr);
}

fn strip_dead_pure_copy_assigns_in_block(
    stmts: &mut Vec<Stmt>,
    dead_locals: &HashSet<String>,
    trackable: &HashSet<String>,
    in_try_body: bool,
) -> bool {
    let mut changed = false;
    // Recurse into child blocks first.
    for stmt in stmts.iter_mut() {
        match stmt {
            Stmt::FunctionDecl { .. } => {}
            Stmt::Block(b) | Stmt::While(_, b) | Stmt::LoopForever(b) => {
                changed |=
                    strip_dead_pure_copy_assigns_in_block(b, dead_locals, trackable, in_try_body);
            }
            Stmt::If(_, tb, eb) => {
                changed |=
                    strip_dead_pure_copy_assigns_in_block(tb, dead_locals, trackable, in_try_body);
                if let Some(e) = eb {
                    changed |= strip_dead_pure_copy_assigns_in_block(
                        e,
                        dead_locals,
                        trackable,
                        in_try_body,
                    );
                }
            }
            Stmt::Labeled(_, inner) => {
                let mut tmp = vec![std::mem::replace(inner.as_mut(), Stmt::Block(Vec::new()))];
                changed |= strip_dead_pure_copy_assigns_in_block(
                    &mut tmp,
                    dead_locals,
                    trackable,
                    in_try_body,
                );
                **inner = if tmp.len() == 1 {
                    tmp.pop().expect("single inner")
                } else {
                    Stmt::Block(tmp)
                };
            }
            Stmt::Switch(_, cases) => {
                for c in cases {
                    changed |= strip_dead_pure_copy_assigns_in_block(
                        c.body_mut(),
                        dead_locals,
                        trackable,
                        in_try_body,
                    );
                }
            }
            Stmt::TryCatch { body, handler, .. } => {
                changed |=
                    strip_dead_pure_copy_assigns_in_block(body, dead_locals, trackable, true);
                changed |= strip_dead_pure_copy_assigns_in_block(
                    handler,
                    dead_locals,
                    trackable,
                    in_try_body,
                );
            }
            _ => {}
        }
    }

    // Backwards straight-line dead-overwrite + global-0-read + self-assign cleanup.
    // Inside a `try` body, never drop overwritten-before-read assignments because an intervening
    // throwing statement could transfer control to `catch` where the earlier value is live.
    let mut overwritten: HashSet<String> = HashSet::new();
    let mut keep = vec![true; stmts.len()];
    for i in (0..stmts.len()).rev() {
        let is_pure_dead_item = |expr: &Expr, overwritten: &HashSet<String>| -> bool {
            let Expr::Assign(AssignTarget::Ident(dst), rhs) = expr else {
                return false;
            };
            if !trackable.contains(dst) || !is_trivially_pure_rhs(rhs) {
                return false;
            }
            if let Expr::Ident(src) = rhs.as_ref() {
                if src == dst {
                    return true;
                }
            }
            dead_locals.contains(dst) || (!in_try_body && overwritten.contains(dst))
        };
        let update_overwritten_expr = |expr: &Expr, overwritten: &mut HashSet<String>| {
            if let Expr::Assign(AssignTarget::Ident(dst), rhs) = expr {
                if trackable.contains(dst) {
                    overwritten.insert(dst.clone());
                }
                visit_ident_reads_expr(rhs, |r| {
                    overwritten.remove(r);
                });
            } else {
                visit_ident_reads_expr(expr, |r| {
                    overwritten.remove(r);
                });
            }
        };
        match &mut stmts[i] {
            Stmt::ExprStmt(e @ Expr::Assign(AssignTarget::Ident(_), _)) => {
                if is_pure_dead_item(e, &overwritten) {
                    keep[i] = false;
                    changed = true;
                } else {
                    update_overwritten_expr(e, &mut overwritten);
                }
            }
            Stmt::ExprStmt(Expr::Seq(items)) => {
                let mut item_keep = vec![true; items.len()];
                let mut dropped_any = false;
                for j in (0..items.len()).rev() {
                    if is_pure_dead_item(&items[j], &overwritten) {
                        item_keep[j] = false;
                        dropped_any = true;
                    } else {
                        update_overwritten_expr(&items[j], &mut overwritten);
                    }
                }
                if dropped_any {
                    changed = true;
                    let mut kept_items = Vec::with_capacity(items.len());
                    for (it, k) in std::mem::take(items).into_iter().zip(item_keep) {
                        if k {
                            kept_items.push(it);
                        }
                    }
                    if kept_items.is_empty() {
                        keep[i] = false;
                    } else if kept_items.len() == 1 {
                        stmts[i] = Stmt::ExprStmt(kept_items.pop().expect("sole item"));
                    } else {
                        *items = kept_items;
                    }
                }
            }
            Stmt::ExprStmt(e) => {
                if matches!(e, Expr::Raw(_)) {
                    overwritten.clear();
                } else {
                    visit_ident_reads_stmt(&stmts[i], |r| {
                        overwritten.remove(r);
                    });
                }
            }
            _ => {
                overwritten.clear();
            }
        }
    }
    if keep.iter().any(|&k| !k) {
        let mut out = Vec::with_capacity(stmts.len());
        for (s, k) in std::mem::take(stmts).into_iter().zip(keep) {
            if k {
                out.push(s);
            }
        }
        *stmts = out;
    }
    changed
}

/// Propagates straight-line local-to-local copy chains (`k = f; l = j; p = k; q = l; r = o ? p : q`
/// -> `r = o ? f : j`) across statements, `Expr::Seq`, and `if/else` joins (both inside and
/// outside loops, including multi-write locals), then removes newly dead pure copy assignments.
pub(in super::super) fn propagate_straight_line_copy_chains(
    body: &mut Vec<Stmt>,
    local_names: &HashSet<String>,
) -> bool {
    if local_names.is_empty() {
        return false;
    }
    let rw = scan_local_rw_usage(body, Some(local_names));
    if rw.has_raw {
        return false;
    }
    let trackable: HashSet<String> = local_names
        .iter()
        .filter(|name| {
            *name != "arguments"
                && rw
                    .usage
                    .get(*name)
                    .is_none_or(|u| !u.in_closure && !u.shadowed)
        })
        .cloned()
        .collect();
    if trackable.is_empty() {
        return false;
    }
    let mut prop = CopyChainProp {
        trackable: &trackable,
        changed: false,
    };
    let mut copies = CopyMap::new();
    prop.rewrite_stmts(body, &mut copies, false);
    if !prop.changed {
        return false;
    }

    let post_rw = scan_local_rw_usage(body, Some(&trackable));
    if !post_rw.has_raw {
        let dead_locals: HashSet<String> = post_rw
            .usage
            .iter()
            .filter(|(_, u)| u.reads == 0 && u.writes > 0 && !u.in_closure && !u.shadowed)
            .map(|(n, _)| n.clone())
            .collect();
        strip_dead_pure_copy_assigns_in_block(body, &dead_locals, &trackable, false);
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_box_deref(var: &str, arg: Expr) -> Expr {
        let rt_box = jsast::call(jsast::member(jsast::id("__rt"), "box"), vec![arg]);
        jsast::seq(vec![
            jsast::assign(AssignTarget::ident(var), rt_box),
            jsast::index(
                jsast::member(jsast::id(var), "$b"),
                jsast::member(jsast::id(var), "$o"),
            ),
        ])
    }

    #[test]
    fn folds_nested_single_use_ephemeral_rt_box_in_object_and_call_args() {
        // `let tmp; return callee({ $p: (tmp = __rt.box(x), tmp.$b[tmp.$o]), $m: m }, (tmp2 = __rt.box(y), tmp2.$b[tmp2.$o]));`
        let params = vec!["x".to_owned(), "y".to_owned(), "m".to_owned()];
        let mut body = vec![
            jsast::lets(vec![("tmp".to_owned(), None), ("tmp2".to_owned(), None)]),
            Stmt::Return(Some(jsast::call(
                jsast::id("callee"),
                vec![
                    jsast::object_of(vec![
                        ("$p", mk_box_deref("tmp", jsast::id("x"))),
                        ("$m", jsast::id("m")),
                    ]),
                    mk_box_deref("tmp2", jsast::id("y")),
                ],
            ))),
        ];
        assert!(collapse_overwritten_ephemeral_rt_box(&params, &mut body));
        let rendered = jsast::stmt_to_string(&Stmt::FunctionDecl {
            name: "f".to_owned(),
            params,
            body,
        });
        assert!(
            !rendered.contains("__rt.box")
                && rendered.contains("$p: x")
                && rendered.contains("callee({ $p: x, $m: m }, y)"),
            "expected nested single-use ephemeral boxes in object literal and call args to fold:\n{rendered}"
        );
    }

    #[test]
    fn folds_overwritten_lhs_ephemeral_box_inside_call_arg() {
        // `d = wrap({ $p: (d = __rt.box(d), d.$b[d.$o]), $m: m }); return d;`
        let params = vec!["d".to_owned(), "m".to_owned()];
        let mut body = vec![
            jsast::assign_stmt(
                AssignTarget::ident("d"),
                jsast::call(
                    jsast::id("wrap"),
                    vec![jsast::object_of(vec![
                        ("$p", mk_box_deref("d", jsast::id("d"))),
                        ("$m", jsast::id("m")),
                    ])],
                ),
            ),
            Stmt::Return(Some(jsast::id("d"))),
        ];
        assert!(collapse_overwritten_ephemeral_rt_box(&params, &mut body));
        let rendered = jsast::stmt_to_string(&Stmt::FunctionDecl {
            name: "f".to_owned(),
            params,
            body,
        });
        assert!(
            !rendered.contains("__rt.box") && rendered.contains("$p: d"),
            "expected overwritten lhs ephemeral box inside call arg to fold:\n{rendered}"
        );
    }

    #[test]
    fn single_use_ephemeral_box_fails_closed_when_tmp_has_other_reads() {
        // `let tmp; callee((tmp = __rt.box(x), tmp.$b[tmp.$o]), tmp);` -> `tmp` is read again!
        let params = vec!["x".to_owned()];
        let mut body = vec![
            Stmt::Let("tmp".to_owned(), None),
            Stmt::ExprStmt(jsast::call(
                jsast::id("callee"),
                vec![mk_box_deref("tmp", jsast::id("x")), jsast::id("tmp")],
            )),
        ];
        assert!(!collapse_overwritten_ephemeral_rt_box(&params, &mut body));

        // Self-referential `(tmp = __rt.box(tmp), tmp.$b[tmp.$o])` inside a loop without
        // an enclosing overwrite of `tmp` MUST fail closed!
        let params_loop = vec!["tmp".to_owned(), "cond".to_owned()];
        let mut body_loop = vec![Stmt::While(
            jsast::id("cond"),
            vec![Stmt::ExprStmt(jsast::call(
                jsast::id("sink"),
                vec![mk_box_deref("tmp", jsast::id("tmp"))],
            ))],
        )];
        assert!(!collapse_overwritten_ephemeral_rt_box(
            &params_loop,
            &mut body_loop
        ));

        // Detached method callee `(tmp = __rt.box(obj.m), tmp.$b[tmp.$o])()` must not change `this`.
        let params_this = vec!["obj".to_owned()];
        let mut body_this = vec![
            Stmt::Let("tmp".to_owned(), None),
            Stmt::Return(Some(jsast::call(
                mk_box_deref("tmp", jsast::member(jsast::id("obj"), "m")),
                Vec::new(),
            ))),
        ];
        assert!(!collapse_overwritten_ephemeral_rt_box(
            &params_this,
            &mut body_this
        ));
    }

    #[test]
    fn propagate_straight_line_copy_chains_collapses_select_and_fails_closed() {
        let run_prop = |params: &[&str], body: Vec<Stmt>| -> String {
            let mut decl = Stmt::FunctionDecl {
                name: "f".to_owned(),
                params: params.iter().map(|s| (*s).to_owned()).collect(),
                body,
            };
            if let Stmt::FunctionDecl { params, body, .. } = &mut decl {
                let (locals, _) = crate::lower::js::ast_util::collect_fn_locals(params, body);
                propagate_straight_line_copy_chains(body, &locals);
            }
            jsast::stmt_to_string(&decl)
        };

        // 1. Positive: `k=f; l=j; p=k; q=l; r=o?p:q;` -> `r = o ? f : j;` with dead copies removed.
        let js_chain = run_prop(
            &["f", "j", "o"],
            vec![
                jsast::lets(vec![
                    ("k".to_owned(), None),
                    ("l".to_owned(), None),
                    ("p".to_owned(), None),
                    ("q".to_owned(), None),
                    ("r".to_owned(), None),
                ]),
                jsast::assign_stmt(AssignTarget::ident("k"), jsast::id("f")),
                jsast::assign_stmt(AssignTarget::ident("l"), jsast::id("j")),
                jsast::assign_stmt(AssignTarget::ident("p"), jsast::id("k")),
                jsast::assign_stmt(AssignTarget::ident("q"), jsast::id("l")),
                jsast::assign_stmt(
                    AssignTarget::ident("r"),
                    jsast::cond(jsast::id("o"), jsast::id("p"), jsast::id("q")),
                ),
                Stmt::Return(Some(jsast::id("r"))),
            ],
        );
        assert!(
            js_chain.contains("r = o ? f : j;")
                && !js_chain.contains("p =")
                && !js_chain.contains("q =")
                && !js_chain.contains("k =")
                && !js_chain.contains("l ="),
            "expected select_unpredictable copy chain collapsed cleanly:\n{js_chain}"
        );

        // 2. Positive: works inside `Expr::Seq` AND with multi-write locals inside a loop.
        let js_seq = run_prop(
            &["f", "j", "o", "cond"],
            vec![
                jsast::lets(vec![
                    ("k".to_owned(), None),
                    ("p".to_owned(), None),
                    ("r".to_owned(), None),
                ]),
                Stmt::While(
                    jsast::id("cond"),
                    vec![
                        Stmt::ExprStmt(jsast::seq(vec![
                            jsast::assign(AssignTarget::ident("k"), jsast::id("f")),
                            jsast::assign(AssignTarget::ident("p"), jsast::id("k")),
                            jsast::assign(
                                AssignTarget::ident("r"),
                                jsast::cond(jsast::id("o"), jsast::id("p"), jsast::id("j")),
                            ),
                        ])),
                        jsast::assign_stmt(AssignTarget::ident("k"), jsast::id("r")),
                        Stmt::Return(Some(jsast::id("k"))),
                    ],
                ),
            ],
        );
        assert!(
            js_seq.contains("r = o ? f : j") && !js_seq.contains("p ="),
            "expected Expr::Seq + multi-write copy chain collapsed:\n{js_seq}"
        );

        // 3. Negative: overwriting root source `f` before reading `k` MUST keep `k`.
        let js_overwrite = run_prop(
            &["f", "x"],
            vec![
                jsast::lets(vec![("k".to_owned(), None)]),
                jsast::assign_stmt(AssignTarget::ident("k"), jsast::id("f")),
                jsast::assign_stmt(AssignTarget::ident("f"), jsast::id("x")),
                Stmt::Return(Some(jsast::id("k"))),
            ],
        );
        assert!(
            js_overwrite.contains("return k;") && js_overwrite.contains("k = f;"),
            "overwriting source `f` must invalidate `k -> f` copy:\n{js_overwrite}"
        );

        // 4. Negative: inside a `try` body, an assignment overwritten after a throwing call MUST
        //    NOT be dropped because `catch` observes the earlier value!
        let js_try = run_prop(
            &["f", "g", "o"],
            vec![
                jsast::lets(vec![
                    ("k".to_owned(), None),
                    ("p".to_owned(), None),
                    ("r".to_owned(), None),
                ]),
                Stmt::TryCatch {
                    body: vec![
                        jsast::assign_stmt(AssignTarget::ident("k"), jsast::id("f")),
                        jsast::assign_stmt(AssignTarget::ident("p"), jsast::id("k")),
                        jsast::assign_stmt(
                            AssignTarget::ident("r"),
                            jsast::cond(jsast::id("o"), jsast::id("p"), jsast::id("g")),
                        ),
                        jsast::expr_stmt(jsast::call(jsast::id("may_throw"), vec![])),
                        jsast::assign_stmt(AssignTarget::ident("k"), jsast::id("g")),
                    ],
                    binding: "e".to_owned(),
                    handler: vec![Stmt::Return(Some(jsast::id("k")))],
                },
                Stmt::Return(Some(jsast::id("r"))),
            ],
        );
        assert!(
            js_try.contains("k = f;") && js_try.contains("k = g;"),
            "SOUNDNESS: assignment before throwing call in try body must NOT be dropped:\n{js_try}"
        );
    }
}
