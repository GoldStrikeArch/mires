//! Elides read-only `__rt.bstr_bytes(S)` allocations when only `.len`, `.off`,
//! `.buf[v.off + idx]`, `.buf[idx]`, or read-only local buffer aliases `b = v.buf; b[idx]`
//! (such as scalarized `str::as_bytes().iter()` loops) are read.

use std::collections::{BTreeMap, BTreeSet};

use jsc_runtime::rt_helper::ShimHelper;
use mires_jsast::ptr;

use crate::jsast::{
    self, walk_assign_target, walk_expr, walk_expr_mut, walk_stmt, walk_stmt_mut, AssignTarget,
    BinOp, Expr, Stmt, UnOp, Visit, VisitMut,
};

use super::super::super::js::ast_util::{expr_has_side_effect, ident_member, is_zero_num};
use super::{rt_shim_call, unwrap_rt_unary};

#[derive(Default)]
struct Usage {
    bstr_writes: usize,
    safe_reads: usize,
    slice_bad: bool,
    buf_from_slice: Vec<String>,
    buf_from_buf: Vec<String>,
    buf_bad: bool,
}

fn is_undefined_expr(expr: &Expr) -> bool {
    match expr {
        Expr::Undefined => true,
        Expr::Ident(name) => name == "undefined",
        Expr::Unary(UnOp::Void, inner) => is_zero_num(inner),
        _ => false,
    }
}

/// Simplifies an index expression relative to `name.$o`:
/// `name.$o` -> `None` (offset 0), `name.$o + e` / `e + name.$o` -> `Some(e)`, else `Some(idx)`.
fn strip_slice_off<'a>(idx: &'a Expr, name: &str) -> Option<&'a Expr> {
    if ident_member(idx, ptr::OFF) == Some(name) {
        return None;
    }
    if let Expr::Binary(BinOp::Add, l, r) = idx {
        if ident_member(l, ptr::OFF) == Some(name) {
            return Some(r.as_ref());
        }
        if ident_member(r, ptr::OFF) == Some(name) {
            return Some(l.as_ref());
        }
    }
    Some(idx)
}

fn same_slice_idx(a: Option<&Expr>, b: Option<&Expr>) -> bool {
    match (a, b) {
        (None, None) => true,
        (Some(x), None) | (None, Some(x)) => is_zero_num(x),
        (Some(x), Some(y)) => x == y,
    }
}

/// Matches `{ $b: v.$b, $o: off[, $s: v.$s] }`, returning `(v, simplified_idx)`.
fn match_slice_offset_obj(expr: &Expr) -> Option<(&str, Option<&Expr>)> {
    let Expr::Object(entries) = expr else {
        return None;
    };
    if !(2..=3).contains(&entries.len()) || entries[0].0 != ptr::BUF || entries[1].0 != ptr::OFF {
        return None;
    }
    let name = ident_member(&entries[0].1, ptr::BUF)?;
    if entries.len() == 3
        && (entries[2].0 != ptr::SCALE
            || (ident_member(&entries[2].1, ptr::SCALE) != Some(name)
                && !is_undefined_expr(&entries[2].1)))
    {
        return None;
    }
    Some((name, strip_slice_off(&entries[1].1, name)))
}

/// Matches a byte pointer derived from slice `v`:
/// - `v` (offset 0);
/// - `{ $b: v.$b, $o: v.$o + idx[, $s: v.$s] }`;
/// - `idx === 0 ? v : { $b: v.$b, $o: v.$o + idx[, $s: v.$s] }` (with side-effect-free `idx`).
fn match_slice_offset_ptr(expr: &Expr) -> Option<(&str, Option<&Expr>)> {
    if let Expr::Ident(name) = expr {
        return Some((name.as_str(), None));
    }
    if let Expr::Cond(cond, then_e, else_e) = expr {
        let Expr::Ident(name) = then_e.as_ref() else {
            return None;
        };
        let Expr::Binary(BinOp::StrictEq, l, r) = cond.as_ref() else {
            return None;
        };
        let cond_idx = if is_zero_num(r) {
            l.as_ref()
        } else if is_zero_num(l) {
            r.as_ref()
        } else {
            return None;
        };
        if expr_has_side_effect(cond_idx) {
            return None;
        }
        let (obj_name, obj_idx) = match_slice_offset_obj(else_e)?;
        if obj_name == name && obj_idx == Some(cond_idx) {
            return Some((name.as_str(), Some(cond_idx)));
        }
        return None;
    }
    match_slice_offset_obj(expr)
}

/// Matches `v.$s === undefined`, `undefined === v.$s`, `v.$s !== undefined`, or
/// `undefined !== v.$s` (including `void 0`), returning `(v, then_is_unscaled)`.
fn match_scale_undef_cond(expr: &Expr) -> Option<(&str, bool)> {
    let Expr::Binary(op @ (BinOp::StrictEq | BinOp::StrictNe), l, r) = expr else {
        return None;
    };
    let then_is_unscaled = *op == BinOp::StrictEq;
    if is_undefined_expr(r) {
        ident_member(l, ptr::SCALE).map(|name| (name, then_is_unscaled))
    } else if is_undefined_expr(l) {
        ident_member(r, ptr::SCALE).map(|name| (name, then_is_unscaled))
    } else {
        None
    }
}

struct SliceByteRead<'a> {
    slice: &'a str,
    idx: Option<&'a Expr>,
    signed: bool,
}

struct BufByteRead<'a> {
    buf: &'a str,
    idx: &'a Expr,
    signed: bool,
}

fn match_slice_direct_read(expr: &Expr) -> Option<SliceByteRead<'_>> {
    if let Expr::Index(obj, idx) = expr {
        let name = ident_member(obj, ptr::BUF)?;
        return Some(SliceByteRead {
            slice: name,
            idx: strip_slice_off(idx, name),
            signed: false,
        });
    }
    match rt_shim_call(expr)? {
        (ShimHelper::ReadByte, args) => {
            let (ptr_expr, signed) = match args {
                [jsast::ArgOrElem::Value(p)] => (p, false),
                [jsast::ArgOrElem::Value(p), jsast::ArgOrElem::Value(Expr::Bool(s))] => (p, *s),
                _ => return None,
            };
            let (slice, idx) = match_slice_offset_ptr(ptr_expr)?;
            Some(SliceByteRead { slice, idx, signed })
        }
        (ShimHelper::ReadByteAt, args) => {
            let (buf, idx, signed) = match args {
                [jsast::ArgOrElem::Value(b), jsast::ArgOrElem::Value(i)] => (b, i, false),
                [jsast::ArgOrElem::Value(b), jsast::ArgOrElem::Value(i), jsast::ArgOrElem::Value(Expr::Bool(s))] => {
                    (b, i, *s)
                }
                _ => return None,
            };
            let slice = ident_member(buf, ptr::BUF)?;
            Some(SliceByteRead {
                slice,
                idx: strip_slice_off(idx, slice),
                signed,
            })
        }
        _ => None,
    }
}

/// Matches a read-only byte load from slice `v`:
/// - `v.$b[idx]` (with `v.$o` / `v.$o + e` simplification);
/// - `__rt.read_byte(ptr[, signed])` where `ptr` is `v`, `{ $b: v.$b, $o: ..., $s: v.$s }`,
///   or `idx === 0 ? v : { $b: v.$b, $o: v.$o + idx, $s: v.$s }`;
/// - `__rt.read_byte_at(v.$b, idx[, signed])`;
/// - `v.$s === undefined ? __rt.read_byte_at(v.$b, idx[, signed]) : __rt.read_byte(ptr[, signed])`
///   (and `void 0` / reversed / `!==` forms) where both branches read the same `(v, idx, signed)`.
fn match_slice_buf_read(expr: &Expr) -> Option<SliceByteRead<'_>> {
    if let Expr::Cond(cond, then_e, else_e) = expr {
        let (cond_name, then_is_unscaled) = match_scale_undef_cond(cond)?;
        let (unscaled_arm, scaled_arm) = if then_is_unscaled {
            (then_e.as_ref(), else_e.as_ref())
        } else {
            (else_e.as_ref(), then_e.as_ref())
        };
        let unscaled = match_slice_direct_read(unscaled_arm)?;
        let scaled = match_slice_direct_read(scaled_arm)?;
        if unscaled.slice == cond_name
            && scaled.slice == cond_name
            && unscaled.signed == scaled.signed
            && same_slice_idx(unscaled.idx, scaled.idx)
        {
            return Some(SliceByteRead {
                slice: cond_name,
                idx: unscaled.idx.or(scaled.idx),
                signed: unscaled.signed,
            });
        }
        return None;
    }
    match_slice_direct_read(expr)
}

/// Matches a read-only byte load from a local buffer alias `b`:
/// `b[idx]` or `__rt.read_byte_at(b, idx[, signed])`.
fn match_buf_read(expr: &Expr) -> Option<BufByteRead<'_>> {
    if let Expr::Index(obj, idx) = expr {
        if let Expr::Ident(name) = obj.as_ref() {
            return Some(BufByteRead {
                buf: name.as_str(),
                idx: idx.as_ref(),
                signed: false,
            });
        }
    }
    if let Some((ShimHelper::ReadByteAt, args)) = rt_shim_call(expr) {
        let (buf_expr, idx, signed) = match args {
            [jsast::ArgOrElem::Value(b), jsast::ArgOrElem::Value(i)] => (b, i, false),
            [jsast::ArgOrElem::Value(b), jsast::ArgOrElem::Value(i), jsast::ArgOrElem::Value(Expr::Bool(s))] => {
                (b, i, *s)
            }
            _ => return None,
        };
        if let Expr::Ident(name) = buf_expr {
            return Some(BufByteRead {
                buf: name.as_str(),
                idx,
                signed,
            });
        }
    }
    None
}

fn emit_char_code_read(recv: String, idx: Expr, signed: bool) -> Expr {
    let raw = jsast::method_call(jsast::id(recv), "charCodeAt", vec![idx]);
    if signed {
        jsast::binary(
            BinOp::Shr,
            jsast::binary(BinOp::Shl, raw, jsast::num(24)),
            jsast::num(24),
        )
    } else {
        raw
    }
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
            if let Some(read) = match_slice_buf_read(expr) {
                if self.locals.contains(read.slice) {
                    let u = self.usage.entry(read.slice.to_owned()).or_default();
                    u.safe_reads += 1;
                    u.buf_bad = true;
                    if let Some(idx) = read.idx {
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
            if let Some(read) = match_buf_read(expr) {
                if self.locals.contains(read.buf) {
                    self.usage.entry(read.buf.to_owned()).or_default().slice_bad = true;
                    self.visit_expr(read.idx);
                    return;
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
        if let Some(read) = match_slice_buf_read(expr) {
            if self.slices.contains(read.slice) {
                let name = read.slice.to_owned();
                let signed = read.signed;
                let mut idx_expr = read.idx.cloned().unwrap_or_else(|| jsast::num(0));
                self.visit_expr_mut(&mut idx_expr);
                *expr = emit_char_code_read(name, idx_expr, signed);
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
        if let Some(read) = match_buf_read(expr) {
            if self.bufs.contains(read.buf) {
                let name = read.buf.to_owned();
                let signed = read.signed;
                let mut idx_expr = read.idx.clone();
                self.visit_expr_mut(&mut idx_expr);
                *expr = emit_char_code_read(name, idx_expr, signed);
                return;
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
pub(super) fn elide_readonly_bstr_bytes_in(body: &mut [Stmt], locals: &BTreeSet<String>) -> bool {
    if locals.is_empty() {
        return false;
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
        return true;
    }
    false
}

#[cfg(test)]
pub(in crate::lower::bstr) fn elide_readonly_bstr_bytes(body: &mut [Stmt]) {
    let mut locals = BTreeSet::new();
    super::collect_fn_locals(body, &mut locals);
    elide_readonly_bstr_bytes_in(body, &locals);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lower::bstr::opt::rt_member_expr;

    fn call_rt(helper: ShimHelper, args: Vec<Expr>) -> Expr {
        jsast::call(rt_member_expr(helper), args)
    }

    #[test]
    fn elides_bstr_bytes_under_raw_byte_derefs_read_byte_and_read_byte_at() {
        let off_ptr = |var: &str, idx: Expr| {
            jsast::cond(
                jsast::binary(BinOp::StrictEq, idx.clone(), jsast::num(0.0)),
                jsast::id(var),
                jsast::object_of(vec![
                    (ptr::BUF, jsast::member(jsast::id(var), ptr::BUF)),
                    (
                        ptr::OFF,
                        jsast::binary(BinOp::Add, jsast::member(jsast::id(var), ptr::OFF), idx),
                    ),
                    (ptr::SCALE, jsast::member(jsast::id(var), ptr::SCALE)),
                ]),
            )
        };
        let mut body = vec![
            Stmt::Let(
                "v".to_owned(),
                Some(call_rt(ShimHelper::BstrBytes, vec![jsast::id("s")])),
            ),
            Stmt::Let(
                "b".to_owned(),
                Some(jsast::member(jsast::id("v"), ptr::BUF)),
            ),
            Stmt::Let(
                "a".to_owned(),
                Some(call_rt(
                    ShimHelper::ReadByte,
                    vec![off_ptr("v", jsast::id("i"))],
                )),
            ),
            Stmt::Let(
                "c".to_owned(),
                Some(call_rt(
                    ShimHelper::ReadByte,
                    vec![jsast::id("v"), Expr::Bool(true)],
                )),
            ),
            Stmt::Let(
                "d".to_owned(),
                Some(call_rt(
                    ShimHelper::ReadByteAt,
                    vec![jsast::id("b"), jsast::id("j")],
                )),
            ),
            Stmt::Return(Some(jsast::binary(
                BinOp::Add,
                jsast::binary(BinOp::Add, jsast::id("a"), jsast::id("c")),
                jsast::id("d"),
            ))),
        ];
        elide_readonly_bstr_bytes(&mut body);
        let printed = jsast::program_to_string(&body);
        assert!(
            !printed.contains("bstr_bytes")
                && !printed.contains("read_byte")
                && printed.contains("v.charCodeAt(i)")
                && printed.contains("v.charCodeAt(0) << 24 >> 24")
                && printed.contains("b.charCodeAt(j)"),
            "expected RawByteDerefs read_byte/read_byte_at to fold to charCodeAt:\n{printed}"
        );
    }

    #[test]
    fn keeps_bstr_bytes_when_read_byte_ternary_index_has_side_effect() {
        let side_idx = jsast::call(jsast::id("next_idx"), Vec::new());
        let ptr_expr = jsast::cond(
            jsast::binary(BinOp::StrictEq, side_idx.clone(), jsast::num(0.0)),
            jsast::id("v"),
            jsast::object_of(vec![
                (ptr::BUF, jsast::member(jsast::id("v"), ptr::BUF)),
                (
                    ptr::OFF,
                    jsast::binary(
                        BinOp::Add,
                        jsast::member(jsast::id("v"), ptr::OFF),
                        side_idx,
                    ),
                ),
                (ptr::SCALE, jsast::member(jsast::id("v"), ptr::SCALE)),
            ]),
        );
        let mut body = vec![
            Stmt::Let(
                "v".to_owned(),
                Some(call_rt(ShimHelper::BstrBytes, vec![jsast::id("s")])),
            ),
            Stmt::Return(Some(call_rt(ShimHelper::ReadByte, vec![ptr_expr]))),
        ];
        elide_readonly_bstr_bytes(&mut body);
        let printed = jsast::program_to_string(&body);
        assert!(
            printed.contains("bstr_bytes") && printed.contains("read_byte"),
            "side-effecting ternary index must not be elided:\n{printed}"
        );
    }
}
