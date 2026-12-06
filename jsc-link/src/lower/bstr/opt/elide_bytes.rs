//! Elides read-only `__rt.bstr_bytes(S)` allocations when only `.len`, `.off`,
//! `.buf[v.off + idx]`, `.buf[idx]`, or read-only local buffer aliases `b = v.buf; b[idx]`
//! (such as scalarized `str::as_bytes().iter()` loops) are read.

use std::collections::{BTreeMap, BTreeSet};

use jsc_runtime::rt_helper::ShimHelper;
use mires_jsast::ptr;

use crate::jsast::{
    self, walk_assign_target, walk_expr, walk_expr_mut, walk_stmt, walk_stmt_mut, AssignTarget,
    BinOp, Expr, Stmt, Visit, VisitMut,
};

use super::super::super::js::ast_util::ident_member;
use super::unwrap_rt_unary;

#[derive(Default)]
struct Usage {
    bstr_writes: usize,
    safe_reads: usize,
    slice_bad: bool,
    buf_from_slice: Vec<String>,
    buf_from_buf: Vec<String>,
    buf_bad: bool,
}

/// Matches `v.$b[idx]`, simplifying `v.$o` -> `None` (offset 0) and `v.$o + e` / `e + v.$o` -> `Some(e)`.
fn match_slice_buf_read(expr: &Expr) -> Option<(&str, Option<&Expr>)> {
    let Expr::Index(obj, idx) = expr else {
        return None;
    };
    let name = ident_member(obj, ptr::BUF)?;
    if ident_member(idx, ptr::OFF) == Some(name) {
        return Some((name, None));
    }
    if let Expr::Binary(BinOp::Add, l, r) = idx.as_ref() {
        if ident_member(l, ptr::OFF) == Some(name) {
            return Some((name, Some(r.as_ref())));
        }
        if ident_member(r, ptr::OFF) == Some(name) {
            return Some((name, Some(l.as_ref())));
        }
    }
    Some((name, Some(idx.as_ref())))
}

struct BytesScan<'a> {
    locals: &'a BTreeSet<String>,
    in_closure: bool,
    usage: BTreeMap<String, Usage>,
}

impl BytesScan<'_> {
    fn mark_bad_expr(&mut self, expr: &Expr) {
        let prev = self.in_closure;
        self.in_closure = true;
        self.visit_expr(expr);
        self.in_closure = prev;
    }

    fn mark_bad_target(&mut self, target: &AssignTarget) {
        let prev = self.in_closure;
        self.in_closure = true;
        self.visit_assign_target(target);
        self.in_closure = prev;
    }

    fn record_write(&mut self, n: &str, init: &Expr) {
        if let Some(arg) = unwrap_rt_unary(init, ShimHelper::BstrBytes) {
            let u = self.usage.entry(n.to_owned()).or_default();
            u.bstr_writes += 1;
            u.buf_bad = true;
            self.visit_expr(arg);
            return;
        }
        if let Some(src) = ident_member(init, ptr::BUF) {
            if self.locals.contains(src) && src != n {
                let dst_u = self.usage.entry(n.to_owned()).or_default();
                dst_u.buf_from_slice.push(src.to_owned());
                dst_u.slice_bad = true;
                let src_u = self.usage.entry(src.to_owned()).or_default();
                src_u.safe_reads += 1;
                src_u.buf_bad = true;
                return;
            }
        }
        if let Expr::Ident(src) = init {
            if self.locals.contains(src) && src != n {
                let dst_u = self.usage.entry(n.to_owned()).or_default();
                dst_u.buf_from_buf.push(src.clone());
                dst_u.slice_bad = true;
                self.usage.entry(src.clone()).or_default().slice_bad = true;
                return;
            }
        }
        let u = self.usage.entry(n.to_owned()).or_default();
        u.slice_bad = true;
        u.buf_bad = true;
        self.visit_expr(init);
    }

    fn visit_decl_init(&mut self, n: &str, init: &Expr) {
        if !self.in_closure && self.locals.contains(n) {
            self.record_write(n, init);
        } else {
            self.visit_expr(init);
        }
    }

    fn visit_discarded_expr(&mut self, expr: &Expr) {
        if !self.in_closure {
            match expr {
                Expr::Assign(lhs, rhs) => {
                    if let AssignTarget::Ident(n) = lhs {
                        if self.locals.contains(n) {
                            self.record_write(n, rhs);
                            return;
                        }
                    }
                    self.mark_bad_target(lhs);
                    self.visit_expr(rhs);
                    return;
                }
                Expr::Seq(items) => {
                    for item in items {
                        self.visit_discarded_expr(item);
                    }
                    return;
                }
                _ => {}
            }
        }
        self.visit_expr(expr);
    }
}

impl Visit for BytesScan<'_> {
    fn visit_stmt(&mut self, stmt: &Stmt) {
        match stmt {
            Stmt::ExprStmt(expr) => self.visit_discarded_expr(expr),
            Stmt::Let(n, Some(init)) | Stmt::Const(n, init) => self.visit_decl_init(n, init),
            Stmt::Lets(decls) => {
                for (n, init) in decls {
                    if let Some(init) = init {
                        self.visit_decl_init(n, init);
                    }
                }
            }
            Stmt::TryCatch {
                body,
                binding,
                handler,
            } => {
                if self.locals.contains(binding) {
                    let u = self.usage.entry(binding.clone()).or_default();
                    u.slice_bad = true;
                    u.buf_bad = true;
                }
                self.visit_stmts(body);
                self.visit_stmts(handler);
            }
            Stmt::FunctionDecl { body, .. } => {
                let prev = self.in_closure;
                self.in_closure = true;
                self.visit_stmts(body);
                self.in_closure = prev;
            }
            _ => walk_stmt(self, stmt),
        }
    }

    fn visit_assign_target(&mut self, target: &AssignTarget) {
        if let AssignTarget::Ident(n) = target {
            if self.locals.contains(n) {
                let u = self.usage.entry(n.clone()).or_default();
                u.slice_bad = true;
                u.buf_bad = true;
            }
        }
        walk_assign_target(self, target);
    }

    fn visit_expr(&mut self, expr: &Expr) {
        if !self.in_closure {
            if let Some((name, idx_opt)) = match_slice_buf_read(expr) {
                if self.locals.contains(name) {
                    let u = self.usage.entry(name.to_owned()).or_default();
                    u.safe_reads += 1;
                    u.buf_bad = true;
                    if let Some(idx) = idx_opt {
                        self.visit_expr(idx);
                    }
                    return;
                }
            }
            if let Some(name) =
                ident_member(expr, ptr::LEN).or_else(|| ident_member(expr, ptr::OFF))
            {
                if self.locals.contains(name) {
                    let u = self.usage.entry(name.to_owned()).or_default();
                    u.safe_reads += 1;
                    u.buf_bad = true;
                    return;
                }
            }
            if let Expr::Index(obj, idx) = expr {
                if let Expr::Ident(name) = obj.as_ref() {
                    if self.locals.contains(name) {
                        self.usage.entry(name.clone()).or_default().slice_bad = true;
                        self.visit_expr(idx);
                        return;
                    }
                }
            }
        }
        match expr {
            Expr::Ident(n) if self.locals.contains(n) => {
                let u = self.usage.entry(n.clone()).or_default();
                u.slice_bad = true;
                u.buf_bad = true;
            }
            Expr::Seq(items) if !self.in_closure => {
                if let Some((last, prefix)) = items.split_last() {
                    for item in prefix {
                        self.visit_discarded_expr(item);
                    }
                    self.visit_expr(last);
                }
            }
            Expr::Assign(lhs, rhs) if !self.in_closure => {
                // Value-producing assignment (e.g. `foo(b = v.$b)`): result escapes.
                self.mark_bad_target(lhs);
                self.mark_bad_expr(rhs);
            }
            Expr::CompoundAssign(_, lhs, rhs) if !self.in_closure => {
                self.mark_bad_target(lhs);
                self.visit_expr(rhs);
            }
            Expr::Arrow(_, _) => {
                let prev = self.in_closure;
                self.in_closure = true;
                walk_expr(self, expr);
                self.in_closure = prev;
            }
            _ => walk_expr(self, expr),
        }
    }
}

fn solve_elidable_sets(usage: &BTreeMap<String, Usage>) -> (BTreeSet<String>, BTreeSet<String>) {
    let mut slices: BTreeSet<String> = usage
        .iter()
        .filter(|(_, u)| !u.slice_bad && u.bstr_writes >= 1 && u.safe_reads >= 1)
        .map(|(n, _)| n.clone())
        .collect();

    // Only buffer aliases grounded in at least one `v.$b` write (transitively through `b2 = b1`)
    // can participate; pure cycles with no slice source are excluded.
    let mut bufs: BTreeSet<String> = usage
        .iter()
        .filter(|(n, u)| !u.buf_bad && !slices.contains(*n) && !u.buf_from_slice.is_empty())
        .map(|(n, _)| n.clone())
        .collect();
    while {
        let mut grew = false;
        for (n, u) in usage {
            if !u.buf_bad
                && !slices.contains(n)
                && !bufs.contains(n)
                && u.buf_from_buf.iter().any(|src| bufs.contains(src))
            {
                bufs.insert(n.clone());
                grew = true;
            }
        }
        grew
    } {}

    // Bidirectional fixed point between elidable slices and their buffer aliases.
    while {
        let mut changed = false;
        for (n, u) in usage {
            if !bufs.contains(n) {
                for src_slice in &u.buf_from_slice {
                    changed |= slices.remove(src_slice);
                }
                for src_buf in &u.buf_from_buf {
                    changed |= bufs.remove(src_buf);
                }
            }
        }
        let drop_bufs: Vec<String> = bufs
            .iter()
            .filter(|b| {
                let u = &usage[b.as_str()];
                u.buf_from_slice.iter().any(|s| !slices.contains(s))
                    || u.buf_from_buf.iter().any(|src| !bufs.contains(src))
            })
            .cloned()
            .collect();
        for b in drop_bufs {
            changed |= bufs.remove(&b);
        }
        changed
    } {}

    (slices, bufs)
}

struct BytesRewriter<'a> {
    slices: &'a BTreeSet<String>,
    bufs: &'a BTreeSet<String>,
}

impl BytesRewriter<'_> {
    fn rewrite_init(&mut self, name: &str, init: &mut Expr) {
        if self.slices.contains(name) {
            if let Some(mut arg) = unwrap_rt_unary(init, ShimHelper::BstrBytes).cloned() {
                self.visit_expr_mut(&mut arg);
                *init = arg;
                return;
            }
        } else if self.bufs.contains(name) {
            if let Some(src) = ident_member(init, ptr::BUF) {
                if self.slices.contains(src) {
                    *init = jsast::id(src.to_owned());
                    return;
                }
            }
        }
        self.visit_expr_mut(init);
    }
}

impl VisitMut for BytesRewriter<'_> {
    fn visit_stmt_mut(&mut self, stmt: &mut Stmt) {
        match stmt {
            Stmt::Let(n, Some(init)) | Stmt::Const(n, init) => self.rewrite_init(n, init),
            Stmt::Lets(decls) => {
                for (n, init) in decls {
                    if let Some(init) = init {
                        self.rewrite_init(n, init);
                    }
                }
            }
            Stmt::FunctionDecl { .. } => {}
            _ => walk_stmt_mut(self, stmt),
        }
    }

    fn visit_expr_mut(&mut self, expr: &mut Expr) {
        if let Some((name, idx_opt)) = match_slice_buf_read(expr) {
            if self.slices.contains(name) {
                let name = name.to_owned();
                let mut idx_expr = idx_opt.cloned().unwrap_or_else(|| jsast::num(0));
                self.visit_expr_mut(&mut idx_expr);
                *expr = jsast::method_call(jsast::id(name), "charCodeAt", vec![idx_expr]);
                return;
            }
        }
        if let Some(name) = ident_member(expr, ptr::LEN) {
            if self.slices.contains(name) {
                *expr = jsast::member(jsast::id(name.to_owned()), "length");
                return;
            }
        }
        if let Some(name) = ident_member(expr, ptr::OFF) {
            if self.slices.contains(name) {
                *expr = jsast::num(0.0);
                return;
            }
        }
        if let Expr::Index(obj, idx) = expr {
            if let Expr::Ident(name) = obj.as_ref() {
                if self.bufs.contains(name) {
                    let name = name.clone();
                    let mut idx_expr = (**idx).clone();
                    self.visit_expr_mut(&mut idx_expr);
                    *expr = jsast::method_call(jsast::id(name), "charCodeAt", vec![idx_expr]);
                    return;
                }
            }
        }
        match expr {
            Expr::Assign(lhs, rhs) => {
                if let AssignTarget::Ident(n) = lhs {
                    if self.slices.contains(n) || self.bufs.contains(n) {
                        self.rewrite_init(n, rhs);
                        return;
                    }
                }
                self.visit_assign_target_mut(lhs);
                self.visit_expr_mut(rhs);
            }
            Expr::Arrow(_, _) => {}
            _ => walk_expr_mut(self, expr),
        }
    }
}

/// Elides `__rt.bstr_bytes(S)` for local variables whose every assignment is `__rt.bstr_bytes(...)`
/// and whose every read is strictly `.len`, `.off`, `.buf[v.off]`, `.buf[v.off + idx]`,
/// `.buf[idx]`, or a read-only buffer alias `b = v.buf` only indexed as `b[idx]`.
pub(super) fn elide_readonly_bstr_bytes_in(body: &mut [Stmt], locals: &BTreeSet<String>) {
    if locals.is_empty() {
        return;
    }
    let mut scan = BytesScan {
        locals,
        in_closure: false,
        usage: BTreeMap::new(),
    };
    scan.visit_stmts(body);
    let (elided_slices, elided_bufs) = solve_elidable_sets(&scan.usage);
    if !elided_slices.is_empty() {
        BytesRewriter {
            slices: &elided_slices,
            bufs: &elided_bufs,
        }
        .visit_stmts_mut(body);
    }
}

#[cfg(test)]
pub(in crate::lower::bstr) fn elide_readonly_bstr_bytes(body: &mut [Stmt]) {
    let mut locals = BTreeSet::new();
    super::collect_fn_locals(body, &mut locals);
    elide_readonly_bstr_bytes_in(body, &locals);
}
