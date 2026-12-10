//! General post-lowering JavaScript AST cleanup passes:
//! - local `bytes_str` round-trip fusion (`fuse_local_bytes_str_with`);
//! - `str_bytes(bstr_in(x))` / `bstr_bytes(bstr_in(x))` folding (`fold_bstr_in_bytes_*`);
//! - unread local write & pure bare expression elimination (`eliminate_dead_local_writes`);
//! - ephemeral `__rt.box` deref collapse (`collapse_ephemeral_rt_box_deref`);
//! - single-slot array cell unboxing (`unbox_single_slot_array_locals*`).

use std::collections::{HashMap, HashSet};

use jsc_runtime::rt_helper::ShimHelper;
use mires_jsast::jsast::{
    self, walk_assign_target, walk_assign_target_mut, walk_expr, walk_expr_mut, walk_stmt,
    walk_stmt_mut, ArgOrElem, AssignTarget, Expr, Stmt, Visit, VisitMut,
};
use mires_jsast::ptr;

use super::super::ast_util::{
    self, call_rt, rt_shim_call, rt_shim_member, ClosureShadowMode, LocalUseMatch, LocalUsePolicy,
    LocalWrite, TypedArrayKind,
};

// ---------------------------------------------------------------------------
// Local `bytes_str` + `str_bytes` / `str_len` round-trip fusion
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Eq, PartialEq)]
enum StrViewCall {
    StrBytes,
    StrLen,
}

fn str_view_call_target(expr: &Expr) -> Option<(StrViewCall, &str)> {
    if let Some((
        ShimHelper::BstrBytes | ShimHelper::BstrBytesConst,
        [ArgOrElem::Value(Expr::Ident(arg))],
    )) = rt_shim_call(expr)
    {
        return Some((StrViewCall::StrBytes, arg.as_str()));
    }
    if let Expr::Member(obj, prop) = expr {
        if prop == "length" {
            if let Expr::Ident(arg) = obj.as_ref() {
                return Some((StrViewCall::StrLen, arg.as_str()));
            }
        }
    }
    None
}

fn is_bytes_str_rhs(expr: &Expr) -> bool {
    let tail = match expr {
        Expr::Seq(items) => items.last(),
        other => Some(other),
    };
    tail.is_some_and(|t| {
        matches!(
            rt_shim_call(t),
            Some((
                ShimHelper::BstrOf,
                [
                    ArgOrElem::Value(_),
                    ArgOrElem::Value(_),
                    ArgOrElem::Value(_)
                ]
            ))
        )
    })
}

fn count_str_view_reads(stmts: &[Stmt], target: &str) -> usize {
    struct Counter<'a>(&'a str, usize);
    impl Visit for Counter<'_> {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            if !matches!(stmt, Stmt::FunctionDecl { .. }) {
                walk_stmt(self, stmt);
            }
        }
        fn visit_expr(&mut self, expr: &Expr) {
            if let Some((_, arg)) = str_view_call_target(expr) {
                self.1 += usize::from(arg == self.0);
            } else if !matches!(expr, Expr::Arrow(..)) {
                walk_expr(self, expr);
            }
        }
    }
    let mut c = Counter(target, 0);
    c.visit_stmts(stmts);
    c.1
}

fn expr_pure_until(expr: &Expr, target: &str, rem: &mut usize) -> bool {
    if *rem == 0 {
        return true;
    }
    if let Some((m, arg)) = str_view_call_target(expr) {
        if arg == target {
            if m == StrViewCall::StrBytes {
                *rem -= 1;
            }
            return true;
        }
    }
    match expr {
        Expr::Num(_)
        | Expr::BigInt(_)
        | Expr::Str(_)
        | Expr::Bool(_)
        | Expr::Undefined
        | Expr::Null
        | Expr::Ident(_)
        | Expr::Arrow(..) => true,
        Expr::Member(o, _) | Expr::Unary(_, o) => expr_pure_until(o, target, rem),
        Expr::Index(a, b) | Expr::Binary(_, a, b) => {
            expr_pure_until(a, target, rem) && expr_pure_until(b, target, rem)
        }
        Expr::Cond(c, t, e) => {
            if !expr_pure_until(c, target, rem) {
                return false;
            }
            if *rem == 0 {
                return true;
            }
            let (mut rt, mut re) = (*rem, *rem);
            let ok = expr_pure_until(t, target, &mut rt) && expr_pure_until(e, target, &mut re);
            *rem = (*rem).saturating_sub((*rem - rt) + (*rem - re));
            ok && *rem == 0
        }
        Expr::Assign(lhs, rhs) | Expr::CompoundAssign(_, lhs, rhs) => {
            let lhs_ok = match lhs {
                AssignTarget::Ident(_) => true,
                AssignTarget::Member(o, _) => expr_pure_until(o, target, rem),
                AssignTarget::Index(o, i) => {
                    expr_pure_until(o, target, rem) && expr_pure_until(i, target, rem)
                }
            };
            lhs_ok
                && expr_pure_until(rhs, target, rem)
                && (!matches!(lhs, AssignTarget::Member(..) | AssignTarget::Index(..)) || *rem == 0)
        }
        Expr::Call(c, args) | Expr::New(c, args) => {
            expr_pure_until(c, target, rem)
                && args.iter().all(|a| {
                    a.as_value()
                        .is_some_and(|e| expr_pure_until(e, target, rem))
                })
                && *rem == 0
        }
        Expr::Object(es) => es.iter().all(|(_, v)| expr_pure_until(v, target, rem)),
        Expr::Array(xs) => xs.iter().all(|x| {
            x.as_value()
                .is_some_and(|e| expr_pure_until(e, target, rem))
        }),
        Expr::Seq(xs) => xs.iter().all(|x| expr_pure_until(x, target, rem)),
        Expr::Raw(_) => false,
    }
}

fn stmts_pure_until(stmts: &[Stmt], target: &str, rem: &mut usize) -> bool {
    for stmt in stmts {
        if *rem == 0 {
            return true;
        }
        let ok = match stmt {
            Stmt::ExprStmt(e)
            | Stmt::Const(_, e)
            | Stmt::Let(_, Some(e))
            | Stmt::Throw(e)
            | Stmt::Return(Some(e)) => expr_pure_until(e, target, rem),
            Stmt::Let(_, None)
            | Stmt::Return(None)
            | Stmt::Break(_)
            | Stmt::Continue(_)
            | Stmt::Import { .. }
            | Stmt::Comment(_)
            | Stmt::Loc(_) => true,
            Stmt::Lets(ds) => ds.iter().all(|(_, init)| {
                init.as_ref()
                    .is_none_or(|e| expr_pure_until(e, target, rem))
            }),
            Stmt::Block(b) => stmts_pure_until(b, target, rem),
            Stmt::Labeled(_, inner) => stmts_pure_until(std::slice::from_ref(inner), target, rem),
            _ => false,
        };
        if !ok {
            return false;
        }
    }
    *rem == 0
}

fn bytes_str_write_dominates(
    stmts: &[Stmt],
    target: &str,
    total_reads: usize,
    str_bytes_reads: usize,
) -> Option<bool> {
    for (idx, stmt) in stmts.iter().enumerate() {
        let writes = match stmt {
            Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(n), rhs)) => {
                n == target && is_bytes_str_rhs(rhs)
            }
            Stmt::Let(n, Some(init)) => n == target && is_bytes_str_rhs(init),
            Stmt::Lets(ds) => ds
                .iter()
                .any(|(n, init)| n == target && init.as_ref().is_some_and(is_bytes_str_rhs)),
            _ => false,
        };
        if writes {
            let tail = &stmts[idx + 1..];
            if count_str_view_reads(tail, target) != total_reads {
                return Some(false);
            }
            if str_bytes_reads == 0 {
                return Some(true);
            }
            let mut rem = str_bytes_reads;
            return Some(stmts_pure_until(tail, target, &mut rem));
        }
        let nested = match stmt {
            Stmt::If(_, a, b) => bytes_str_write_dominates(a, target, total_reads, str_bytes_reads)
                .or_else(|| {
                    b.as_deref().and_then(|s| {
                        bytes_str_write_dominates(s, target, total_reads, str_bytes_reads)
                    })
                }),
            Stmt::Switch(_, cs) => cs.iter().find_map(|c| {
                bytes_str_write_dominates(c.body(), target, total_reads, str_bytes_reads)
            }),
            Stmt::Labeled(_, i) => bytes_str_write_dominates(
                std::slice::from_ref(i),
                target,
                total_reads,
                str_bytes_reads,
            ),
            Stmt::LoopForever(b) | Stmt::Block(b) | Stmt::While(_, b) => {
                bytes_str_write_dominates(b, target, total_reads, str_bytes_reads)
            }
            Stmt::TryCatch { body, handler, .. } => {
                bytes_str_write_dominates(body, target, total_reads, str_bytes_reads).or_else(
                    || bytes_str_write_dominates(handler, target, total_reads, str_bytes_reads),
                )
            }
            _ => None,
        };
        if nested.is_some() {
            return nested;
        }
    }
    None
}

fn rewrite_bytes_str_rhs(expr: &mut Expr) {
    let (mut pre, tail) = match std::mem::replace(expr, Expr::Undefined) {
        Expr::Seq(mut items) if !items.is_empty() => {
            let tail = items.pop().expect("non-empty seq");
            (items, tail)
        }
        other => (Vec::new(), other),
    };
    let slice = match super::super::ptr::bstr_of_args(tail) {
        Ok((b, o, l)) => ptr::fat_slice(b, o, l),
        Err(other) => other,
    };
    *expr = if pre.is_empty() {
        slice
    } else {
        pre.push(slice);
        jsast::seq(pre)
    };
}

/// Eliminates intra-function `let x; x = (..., __rt.bytes_str(b, o, l))` round-trips when every
/// read of `x` is `__rt.str_bytes(x)` or `__rt.str_len(x)`.
#[cfg(test)]
pub(in super::super) fn fuse_local_bytes_str(body: &mut [Stmt], locals: &HashSet<String>) {
    fuse_local_bytes_str_with(body, locals, true);
}

pub(in super::super) fn fuse_local_bytes_str_with(
    body: &mut [Stmt],
    locals: &HashSet<String>,
    wrap_byte_slice_ref: bool,
) {
    struct Scan<'a> {
        usage: HashMap<&'a str, (usize, usize, usize, bool)>,
        has_raw: bool,
    }
    impl Scan<'_> {
        #[inline]
        fn entry(&mut self, name: &str) -> Option<&mut (usize, usize, usize, bool)> {
            self.usage.get_mut(name)
        }
    }
    impl LocalUsePolicy for Scan<'_> {
        const SHADOW_MODE: ClosureShadowMode = ClosureShadowMode::RespectShadowing;
        fn on_stmt_write(&mut self, name: &str, rhs: &Expr) -> bool {
            if let Some(u) = self.entry(name) {
                if is_bytes_str_rhs(rhs) {
                    u.0 += 1;
                } else {
                    u.3 = true;
                }
            }
            true
        }
        fn on_decl_binding(&mut self, name: &str, kind: LocalWrite<'_>, in_closure: bool) {
            if in_closure
                || matches!(
                    kind,
                    LocalWrite::CatchBinding | LocalWrite::ConstInit(_) | LocalWrite::FunctionDecl
                )
            {
                if let Some(u) = self.entry(name) {
                    u.3 = true;
                }
            }
        }
        fn match_expr<'a>(
            &mut self,
            expr: &'a Expr,
            _locals: &HashSet<String>,
        ) -> LocalUseMatch<'a> {
            if let Some((m, arg)) = str_view_call_target(expr) {
                if let Some(u) = self.entry(arg) {
                    u.1 += 1;
                    u.2 += usize::from(m == StrViewCall::StrBytes);
                    return LocalUseMatch::Consumed;
                }
            }
            LocalUseMatch::NoMatch
        }
        fn on_other_use(&mut self, name: &str, _in_closure: bool) {
            if let Some(u) = self.entry(name) {
                u.3 = true;
            }
        }
        fn on_raw(&mut self) {
            self.has_raw = true;
        }
    }

    let mut usage: HashMap<&str, (usize, usize, usize, bool)> =
        HashMap::with_capacity(locals.len());
    for name in locals {
        usage.insert(name.as_str(), (0, 0, 0, false));
    }
    let mut scan = Scan {
        usage,
        has_raw: false,
    };
    ast_util::scan_local_uses(body, locals, &mut scan);
    if scan.has_raw {
        return;
    }
    let eligible: HashSet<&str> = scan
        .usage
        .into_iter()
        .filter(|(name, (w, r, sb, disq))| {
            !*disq
                && *w == 1
                && *r > 0
                && bytes_str_write_dominates(body, name, *r, *sb) == Some(true)
        })
        .map(|(name, _)| name)
        .collect();
    if eligible.is_empty() {
        return;
    }

    struct Rewriter<'a>(&'a HashSet<&'a str>, bool);
    impl VisitMut for Rewriter<'_> {
        fn visit_stmt_mut(&mut self, stmt: &mut Stmt) {
            match stmt {
                Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(n), rhs))
                    if self.0.contains(n.as_str()) =>
                {
                    self.visit_expr_mut(rhs);
                    rewrite_bytes_str_rhs(rhs);
                }
                Stmt::Let(n, Some(init)) if self.0.contains(n.as_str()) => {
                    self.visit_expr_mut(init);
                    rewrite_bytes_str_rhs(init);
                }
                Stmt::Lets(ds) => {
                    for (n, init) in ds {
                        if let Some(init) = init {
                            self.visit_expr_mut(init);
                            if self.0.contains(n.as_str()) {
                                rewrite_bytes_str_rhs(init);
                            }
                        }
                    }
                }
                Stmt::FunctionDecl { .. } => {}
                _ => walk_stmt_mut(self, stmt),
            }
        }
        fn visit_expr_mut(&mut self, expr: &mut Expr) {
            if let Some((m, arg)) = str_view_call_target(expr) {
                if self.0.contains(arg) {
                    let arg = arg.to_owned();
                    *expr = match m {
                        StrViewCall::StrBytes => {
                            if self.1 {
                                call_rt(ShimHelper::ByteSliceRef, vec![Expr::Ident(arg)])
                            } else {
                                Expr::Ident(arg)
                            }
                        }
                        StrViewCall::StrLen => ptr::slot_len(Expr::Ident(arg)),
                    };
                    return;
                }
            }
            if !matches!(expr, Expr::Arrow(..)) {
                walk_expr_mut(self, expr);
            }
        }
    }
    Rewriter(&eligible, wrap_byte_slice_ref).visit_stmts_mut(body);
}

// ---------------------------------------------------------------------------
// `__rt.str_bytes(__rt.bstr_in(x))` / `__rt.bstr_bytes(__rt.bstr_in(x))` fold
// ---------------------------------------------------------------------------

/// Folds nested `__rt.str_bytes(__rt.bstr_in(x))` and `__rt.bstr_bytes(__rt.bstr_in(x))` into
/// `__rt.bstr_utf8_bytes(x)` under `js-str=bytes`. Returns `true` iff any expression was folded.
pub(crate) fn fold_bstr_in_bytes_decl(decl: &mut Stmt) -> bool {
    match decl {
        Stmt::FunctionDecl { body, .. } | Stmt::Block(body) => fold_bstr_in_bytes_stmts(body),
        _ => false,
    }
}

pub(crate) fn fold_bstr_in_bytes_stmts(stmts: &mut [Stmt]) -> bool {
    struct Folder {
        changed: bool,
    }
    impl VisitMut for Folder {
        fn visit_expr_mut(&mut self, expr: &mut Expr) {
            walk_expr_mut(self, expr);
            if !matches!(
                rt_shim_call(expr),
                Some((
                    ShimHelper::BstrBytes | ShimHelper::BstrBytesConst,
                    [ArgOrElem::Value(_)]
                ))
            ) {
                return;
            }
            let Expr::Call(_, args) = expr else { return };
            let ArgOrElem::Value(slot) = &mut args[0] else {
                return;
            };
            let inner = std::mem::replace(slot, Expr::Undefined);
            match inner {
                Expr::Call(ref c, ref inner_args)
                    if matches!(inner_args.as_slice(), [ArgOrElem::Value(_)])
                        && rt_shim_member(c) == Some(ShimHelper::BstrIn) =>
                {
                    let Expr::Call(_, mut a) = inner else {
                        unreachable!()
                    };
                    let ArgOrElem::Value(arg) = a.swap_remove(0) else {
                        unreachable!()
                    };
                    *expr = call_rt(ShimHelper::BstrUtf8Bytes, vec![arg]);
                    self.changed = true;
                }
                Expr::Seq(mut items) => {
                    if let Some(last) = items.pop() {
                        if let Some((ShimHelper::BstrIn, [ArgOrElem::Value(arg)])) =
                            rt_shim_call(&last)
                        {
                            items.push(call_rt(ShimHelper::BstrUtf8Bytes, vec![arg.clone()]));
                            *expr = jsast::seq(items);
                            self.changed = true;
                            return;
                        }
                        items.push(last);
                    }
                    *slot = Expr::Seq(items);
                }
                other => *slot = other,
            }
        }
    }
    let mut folder = Folder { changed: false };
    folder.visit_stmts_mut(stmts);
    folder.changed
}

// ---------------------------------------------------------------------------
// Unread local write & pure bare expression elimination
// ---------------------------------------------------------------------------

const MAX_DROPPABLE_ARRAY_LEN: u32 = 65536;

fn is_strictly_pure_expr(expr: &Expr) -> bool {
    match expr {
        Expr::Num(_)
        | Expr::BigInt(_)
        | Expr::Str(_)
        | Expr::Bool(_)
        | Expr::Undefined
        | Expr::Null
        | Expr::Ident(_)
        | Expr::Arrow(..) => true,
        Expr::Unary(_, inner) => is_strictly_pure_expr(inner),
        Expr::Binary(_, l, r) => is_strictly_pure_expr(l) && is_strictly_pure_expr(r),
        Expr::Cond(c, t, e) => {
            is_strictly_pure_expr(c) && is_strictly_pure_expr(t) && is_strictly_pure_expr(e)
        }
        Expr::Array(xs) => xs
            .iter()
            .all(|x| x.as_value().is_some_and(is_strictly_pure_expr)),
        Expr::Seq(xs) => xs.iter().all(is_strictly_pure_expr),
        Expr::Object(es) => es.iter().all(|(_, v)| is_strictly_pure_expr(v)),
        _ => false,
    }
}

pub(super) trait LocalSet {
    fn contains_local(&self, name: &str) -> bool;
}

impl LocalSet for HashSet<String> {
    #[inline]
    fn contains_local(&self, name: &str) -> bool {
        self.contains(name)
    }
}

impl<V> LocalSet for HashMap<&str, V> {
    #[inline]
    fn contains_local(&self, name: &str) -> bool {
        self.contains_key(name)
    }
}

pub(super) fn is_droppable_ctor_name(name: &str) -> bool {
    name == "Array" || TypedArrayKind::from_ctor_name(name).is_some()
}

fn match_droppable_array_alloc<L: LocalSet>(expr: &Expr, locals: &L) -> Option<bool> {
    match expr {
        Expr::Array(xs)
            if xs
                .iter()
                .all(|x| x.as_value().is_some_and(is_strictly_pure_expr)) =>
        {
            Some(false)
        }
        Expr::New(ctor, args) => {
            let [ArgOrElem::Value(arg)] = args.as_slice() else {
                return None;
            };
            let Expr::Ident(name) = ctor.as_ref() else {
                return None;
            };
            if locals.contains_local(name)
                || ast_util::exact_u32(arg).is_none_or(|n| n > MAX_DROPPABLE_ARRAY_LEN)
            {
                return None;
            }
            (name == "Array").then_some(false).or_else(|| {
                TypedArrayKind::from_ctor_name(name)
                    .is_some()
                    .then_some(true)
            })
        }
        Expr::Call(callee, fill_args) => {
            let [ArgOrElem::Value(fill_arg)] = fill_args.as_slice() else {
                return None;
            };
            let Expr::Member(obj, m) = callee.as_ref() else {
                return None;
            };
            let is_ta = (m == "fill")
                .then(|| match_droppable_array_alloc(obj, locals))
                .flatten()?;
            let ok = if is_ta {
                ast_util::exact_f64_lit(fill_arg).is_some()
            } else {
                is_strictly_pure_expr(fill_arg)
            };
            ok.then_some(is_ta)
        }
        _ => None,
    }
}

pub(super) fn is_droppable_for_dce<L: LocalSet>(expr: &Expr, locals: &L) -> bool {
    is_strictly_pure_expr(expr)
        || match_droppable_array_alloc(expr, locals).is_some()
        || match expr {
            Expr::Array(xs) => xs.iter().all(|x| {
                x.as_value()
                    .is_some_and(|e| is_droppable_for_dce(e, locals))
            }),
            Expr::Seq(xs) => xs.iter().all(|x| is_droppable_for_dce(x, locals)),
            Expr::Object(es) => es.iter().all(|(_, v)| is_droppable_for_dce(v, locals)),
            _ => false,
        }
}

struct DeadWriteScan<'a> {
    /// Pre-populated per-local `(total_mentions, simple_writes)` keyed by borrowed `&str`.
    counts: HashMap<&'a str, (u32, u32)>,
    has_droppable: bool,
    count_writes: bool,
    can_remove: bool,
}

impl DeadWriteScan<'_> {
    fn visit_expr_stmt(&mut self, expr: &Expr) {
        match expr {
            Expr::Assign(AssignTarget::Ident(n), rhs) => {
                if let Some(c) = self.counts.get_mut(n.as_str()) {
                    c.0 += 1;
                    if self.count_writes {
                        c.1 += 1;
                    }
                }
                self.visit_expr(rhs);
            }
            Expr::Seq(items) => {
                if self.can_remove && !self.has_droppable && items.len() <= 1 {
                    self.has_droppable = true;
                }
                for item in items {
                    self.visit_expr_stmt(item);
                }
            }
            other => {
                if self.can_remove
                    && !self.has_droppable
                    && is_droppable_for_dce(other, &self.counts)
                {
                    self.has_droppable = true;
                }
                self.visit_expr(other);
            }
        }
    }

    fn visit_sub_block(&mut self, stmts: &[Stmt], count_writes: bool, can_remove: bool) {
        let prev_cw = self.count_writes;
        let prev_cr = self.can_remove;
        self.count_writes = count_writes;
        self.can_remove = can_remove;
        self.visit_stmts(stmts);
        self.count_writes = prev_cw;
        self.can_remove = prev_cr;
    }
}

impl Visit for DeadWriteScan<'_> {
    fn visit_stmt(&mut self, stmt: &Stmt) {
        match stmt {
            Stmt::ExprStmt(e) => self.visit_expr_stmt(e),
            Stmt::If(test, a, b) => {
                self.visit_expr(test);
                let (cw, cr) = (self.count_writes, self.can_remove);
                self.visit_sub_block(a, cw, cr);
                if let Some(b) = b {
                    self.visit_sub_block(b, cw, cr);
                }
            }
            Stmt::Switch(disc, cs) => {
                self.visit_expr(disc);
                let (cw, cr) = (self.count_writes, self.can_remove);
                for c in cs {
                    for t in c.tests() {
                        self.visit_expr(t);
                    }
                    self.visit_sub_block(c.body(), cw, cr);
                }
            }
            Stmt::Labeled(_, inner) => {
                let cr = self.can_remove
                    && matches!(
                        inner.as_ref(),
                        Stmt::Block(_) | Stmt::LoopForever(_) | Stmt::While(..)
                    );
                let prev_cr = self.can_remove;
                self.can_remove = cr;
                self.visit_stmt(inner);
                self.can_remove = prev_cr;
            }
            Stmt::LoopForever(b) | Stmt::Block(b) => {
                let (cw, cr) = (self.count_writes, self.can_remove);
                self.visit_sub_block(b, cw, cr);
            }
            Stmt::While(test, b) => {
                self.visit_expr(test);
                let (cw, cr) = (self.count_writes, self.can_remove);
                self.visit_sub_block(b, cw, cr);
            }
            Stmt::TryCatch { body, handler, .. } => {
                let cr = self.can_remove;
                self.visit_sub_block(body, false, cr);
                self.visit_sub_block(handler, false, cr);
            }
            Stmt::FunctionDecl { body, .. } => {
                self.visit_sub_block(body, false, false);
            }
            _ => {
                let prev_cw = self.count_writes;
                let prev_cr = self.can_remove;
                self.count_writes = false;
                self.can_remove = false;
                walk_stmt(self, stmt);
                self.count_writes = prev_cw;
                self.can_remove = prev_cr;
            }
        }
    }

    fn visit_expr(&mut self, expr: &Expr) {
        match expr {
            Expr::Ident(name) => {
                if let Some(c) = self.counts.get_mut(name.as_str()) {
                    c.0 += 1;
                }
            }
            Expr::Arrow(_, _) => {
                let prev_cw = self.count_writes;
                let prev_cr = self.can_remove;
                self.count_writes = false;
                self.can_remove = false;
                walk_expr(self, expr);
                self.count_writes = prev_cw;
                self.can_remove = prev_cr;
            }
            _ => walk_expr(self, expr),
        }
    }

    fn visit_assign_target(&mut self, target: &AssignTarget) {
        if let AssignTarget::Ident(name) = target {
            if let Some(c) = self.counts.get_mut(name.as_str()) {
                c.0 += 1;
            }
        } else {
            walk_assign_target(self, target);
        }
    }
}

fn strip_unread_expr_mut<U: LocalSet, L: LocalSet>(
    expr: &mut Expr,
    unread: &U,
    locals: &L,
    changed: &mut bool,
) -> bool {
    match expr {
        Expr::Assign(AssignTarget::Ident(n), _) if unread.contains_local(n.as_str()) => {
            *changed = true;
            let Expr::Assign(_, v) = std::mem::replace(expr, Expr::Undefined) else {
                unreachable!()
            };
            if jsast::is_droppable(&v) || is_droppable_for_dce(&v, locals) {
                false
            } else {
                *expr = *v;
                true
            }
        }
        Expr::Seq(items) => {
            let mut write = 0usize;
            for read in 0..items.len() {
                if strip_unread_expr_mut(&mut items[read], unread, locals, changed) {
                    if write != read {
                        items.swap(write, read);
                    }
                    write += 1;
                }
            }
            items.truncate(write);
            match items.len() {
                0 => false,
                1 => {
                    *expr = items.pop().expect("single item");
                    true
                }
                _ => true,
            }
        }
        other if is_droppable_for_dce(other, locals) => {
            *changed = true;
            false
        }
        _ => true,
    }
}

pub(super) fn remove_unread_writes<U: LocalSet, L: LocalSet>(
    body: &mut Vec<Stmt>,
    unread: &U,
    locals: &L,
) -> bool {
    let mut changed = false;
    let mut write = 0usize;
    for read in 0..body.len() {
        let keep = match &mut body[read] {
            Stmt::If(_, a, b) => {
                changed |= remove_unread_writes(a, unread, locals);
                if let Some(b) = b {
                    changed |= remove_unread_writes(b, unread, locals);
                }
                true
            }
            Stmt::Switch(_, cs) => {
                for c in cs {
                    changed |= remove_unread_writes(c.body_mut(), unread, locals);
                }
                true
            }
            Stmt::Labeled(_, i) => {
                match i.as_mut() {
                    Stmt::Block(b) | Stmt::LoopForever(b) | Stmt::While(_, b) => {
                        changed |= remove_unread_writes(b, unread, locals);
                    }
                    _ => {}
                }
                true
            }
            Stmt::LoopForever(b) | Stmt::While(_, b) | Stmt::Block(b) => {
                changed |= remove_unread_writes(b, unread, locals);
                true
            }
            Stmt::TryCatch { body, handler, .. } => {
                changed |= remove_unread_writes(body, unread, locals);
                changed |= remove_unread_writes(handler, unread, locals);
                true
            }
            Stmt::ExprStmt(e) => strip_unread_expr_mut(e, unread, locals, &mut changed),
            _ => true,
        };
        if keep {
            if write != read {
                body.swap(write, read);
            }
            write += 1;
        }
    }
    body.truncate(write);
    changed
}

impl LocalSet for HashSet<&str> {
    #[inline]
    fn contains_local(&self, name: &str) -> bool {
        self.contains(name)
    }
}

/// Removes assignments to unread compiler locals and strictly-pure / droppable bare expressions.
pub(super) fn eliminate_dead_local_writes(body: &mut Vec<Stmt>, locals: &HashSet<String>) {
    let mut counts: HashMap<&str, (u32, u32)> = HashMap::with_capacity(locals.len());
    for name in locals {
        counts.insert(name.as_str(), (0, 0));
    }
    let mut first = true;
    loop {
        if !first {
            for c in counts.values_mut() {
                *c = (0, 0);
            }
        }
        first = false;
        let mut scan = DeadWriteScan {
            counts,
            has_droppable: false,
            count_writes: true,
            can_remove: true,
        };
        scan.visit_stmts(body);
        counts = scan.counts;
        let mut unread: HashSet<&str> = HashSet::new();
        for (&n, &(mentions, writes)) in &counts {
            if writes > 0 && mentions == writes {
                unread.insert(n);
            }
        }
        if unread.is_empty() && !scan.has_droppable {
            return;
        }
        if !remove_unread_writes(body, &unread, locals) {
            return;
        }
    }
}

/// Collects leading top-level local names (borrowing from `params` and `body`) into `counts`.
pub(super) fn collect_borrowed_top_locals<'a>(
    params: &'a [String],
    body: &'a [Stmt],
    counts: &mut HashMap<&'a str, (u32, u32)>,
) {
    for p in params {
        counts.insert(p.as_str(), (0, 0));
    }
    for stmt in body {
        match stmt {
            Stmt::Let(n, _) | Stmt::Const(n, _) => {
                counts.insert(n.as_str(), (0, 0));
            }
            Stmt::Lets(decls) => {
                for (n, _) in decls {
                    counts.insert(n.as_str(), (0, 0));
                }
            }
            _ => break,
        }
    }
}

/// Zero-clone variant of [`eliminate_dead_local_writes`] for post-SROA bodies where leading
/// declarations are already in `body`.
pub(super) fn eliminate_dead_local_writes_in_body(params: &[String], body: &mut Vec<Stmt>) {
    loop {
        let (unread, shadowed_ctors, has_droppable) = {
            let mut counts: HashMap<&str, (u32, u32)> = HashMap::with_capacity(params.len() + 8);
            collect_borrowed_top_locals(params, body, &mut counts);
            let mut scan = DeadWriteScan {
                counts,
                has_droppable: false,
                count_writes: true,
                can_remove: true,
            };
            scan.visit_stmts(body);
            let mut unread: HashSet<String> = HashSet::new();
            for (&n, &(mentions, writes)) in &scan.counts {
                if writes > 0 && mentions == writes {
                    unread.insert(n.to_owned());
                }
            }
            if unread.is_empty() && !scan.has_droppable {
                return;
            }
            let mut shadowed_ctors: HashSet<String> = HashSet::new();
            for &n in scan.counts.keys() {
                if is_droppable_ctor_name(n) {
                    shadowed_ctors.insert(n.to_owned());
                }
            }
            (unread, shadowed_ctors, scan.has_droppable)
        };
        let _ = has_droppable;
        if !remove_unread_writes(body, &unread, &shadowed_ctors) {
            return;
        }
    }
}

// ---------------------------------------------------------------------------
// Ephemeral `__rt.box` deref collapse
// ---------------------------------------------------------------------------

fn tally_local_ident_mentions<'a>(
    stmts: &[Stmt],
    locals: &'a HashSet<String>,
) -> HashMap<&'a str, usize> {
    let mut mentions: HashMap<&str, usize> = HashMap::with_capacity(locals.len());
    for name in locals {
        mentions.insert(name.as_str(), 0);
    }
    for stmt in stmts {
        jsast::visit_idents(stmt, &mut |name| {
            if let Some(slot) = mentions.get_mut(name) {
                *slot += 1;
            }
        });
    }
    mentions
}

/// Collapses ephemeral `(tmp = __rt.box(inner), tmp.$b[tmp.$o])` expressions into `inner`.
pub(super) fn collapse_ephemeral_rt_box_deref(body: &mut [Stmt], locals: &HashSet<String>) {
    let mentions = tally_local_ident_mentions(body, locals);
    if !mentions.values().any(|&c| c == 3) {
        return;
    }
    struct Collapser<'a>(&'a HashMap<&'a str, usize>);
    impl VisitMut for Collapser<'_> {
        fn visit_stmt_mut(&mut self, stmt: &mut Stmt) {
            if !matches!(stmt, Stmt::FunctionDecl { .. }) {
                walk_stmt_mut(self, stmt);
            }
        }
        fn visit_expr_mut(&mut self, expr: &mut Expr) {
            walk_expr_mut(self, expr);
            let Expr::Seq(items) = expr else { return };
            if items.len() < 2 {
                return;
            }
            let n = items.len();
            let ok = matches!(
                (&items[n - 2], &items[n - 1]),
                (Expr::Assign(AssignTarget::Ident(tmp), rhs), Expr::Index(buf, off))
                    if self.0.get(tmp.as_str()).copied() == Some(3)
                        && matches!(
                            rt_shim_call(rhs),
                            Some((ShimHelper::Box, [ArgOrElem::Value(_)]))
                        )
                        && ast_util::ident_member(buf, ptr::BUF) == Some(tmp.as_str())
                        && ast_util::ident_member(off, ptr::OFF) == Some(tmp.as_str())
            );
            if ok {
                items.pop();
                if let Some(Expr::Assign(_, rhs)) = items.pop() {
                    if let Expr::Call(_, mut args) = *rhs {
                        if let Some(ArgOrElem::Value(arg)) = args.pop() {
                            items.push(arg);
                        }
                    }
                }
                if items.len() == 1 {
                    *expr = items.pop().expect("single");
                }
            }
        }
    }
    Collapser(&mentions).visit_stmts_mut(body);
}

// ---------------------------------------------------------------------------
// Single-slot array cell unboxing (`let m = []` / `let m = [v]` -> scalar `m`)
// ---------------------------------------------------------------------------

fn visit_expr_idents(expr: &Expr, f: &mut impl FnMut(&str)) {
    struct ExprIdentVisitor<'a, F>(&'a mut F);
    impl<F: FnMut(&str)> Visit for ExprIdentVisitor<'_, F> {
        fn visit_expr(&mut self, expr: &Expr) {
            if let Expr::Ident(name) = expr {
                (self.0)(name);
            } else {
                walk_expr(self, expr);
            }
        }
        fn visit_assign_target(&mut self, target: &AssignTarget) {
            if let AssignTarget::Ident(name) = target {
                (self.0)(name);
            } else {
                walk_assign_target(self, target);
            }
        }
    }
    ExprIdentVisitor(f).visit_expr(expr);
}

pub(super) fn is_single_slot_array_init(expr: &Expr) -> bool {
    matches!(
        expr,
        Expr::Array(xs) if matches!(xs.as_slice(), [] | [ArgOrElem::Value(_)])
    )
}

fn unwrap_single_slot_decl_init(init: &mut Option<Expr>) {
    if let Some(Expr::Array(items)) = init {
        *init = match items.pop() {
            Some(ArgOrElem::Value(e)) if items.is_empty() => Some(e),
            _ => None,
        };
    }
}

const UNBOX_EMPTY: u8 = 1 << 0;
const UNBOX_USED: u8 = 1 << 1;
const UNBOX_DISQ: u8 = 1 << 2;

/// Single-pass conservative scanner for single-slot array unboxing: tracks borrowed candidate
/// names in one flat `HashMap<&str, u8>` with zero `String` clones during scanning.
fn scan_unbox_eligible(stmts: &[Stmt], mut states: HashMap<&str, u8>) -> HashSet<String> {
    struct UnboxScan<'a> {
        states: HashMap<&'a str, u8>,
        in_closure: bool,
        has_raw: bool,
    }
    impl UnboxScan<'_> {
        #[inline]
        fn mark_disq(&mut self, name: &str) {
            if let Some(st) = self.states.get_mut(name) {
                *st |= UNBOX_DISQ;
            }
        }
        #[inline]
        fn mark_use(&mut self, name: &str) -> bool {
            if let Some(st) = self.states.get_mut(name) {
                *st |= UNBOX_USED;
                true
            } else {
                false
            }
        }
    }
    impl Visit for UnboxScan<'_> {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            match stmt {
                Stmt::Let(name, init) => {
                    self.mark_disq(name);
                    if let Some(rhs) = init {
                        self.visit_expr(rhs);
                    }
                }
                Stmt::Const(name, rhs) => {
                    self.mark_disq(name);
                    self.visit_expr(rhs);
                }
                Stmt::Lets(decls) => {
                    for (name, init) in decls {
                        self.mark_disq(name);
                        if let Some(rhs) = init {
                            self.visit_expr(rhs);
                        }
                    }
                }
                Stmt::TryCatch {
                    body,
                    binding,
                    handler,
                } => {
                    self.mark_disq(binding);
                    self.visit_stmts(body);
                    self.visit_stmts(handler);
                }
                Stmt::FunctionDecl { name, body, .. } => {
                    self.mark_disq(name);
                    let prev = self.in_closure;
                    self.in_closure = true;
                    self.visit_stmts(body);
                    self.in_closure = prev;
                }
                _ => walk_stmt(self, stmt),
            }
        }

        fn visit_assign_target(&mut self, target: &AssignTarget) {
            if let AssignTarget::Ident(name) = target {
                self.mark_disq(name);
                return;
            }
            walk_assign_target(self, target);
        }

        fn visit_expr(&mut self, expr: &Expr) {
            if matches!(expr, Expr::Raw(_)) {
                self.has_raw = true;
                return;
            }
            if !self.in_closure {
                match expr {
                    Expr::Call(callee, _) => {
                        if let Expr::Index(obj, idx) = callee.as_ref() {
                            if let Expr::Ident(n) = obj.as_ref() {
                                if ast_util::is_zero_num(idx) {
                                    self.mark_disq(n);
                                }
                            }
                        }
                    }
                    Expr::Index(obj, idx) => {
                        if let Expr::Ident(n) = obj.as_ref() {
                            if ast_util::is_zero_num(idx) && self.mark_use(n) {
                                return;
                            }
                        }
                    }
                    _ => {}
                }
            }
            match expr {
                Expr::Ident(name) => self.mark_disq(name),
                Expr::Assign(lhs, rhs) | Expr::CompoundAssign(_, lhs, rhs) => {
                    let consumed_lhs = !self.in_closure
                        && matches!(
                            lhs,
                            AssignTarget::Index(obj, idx)
                                if matches!(obj.as_ref(), Expr::Ident(n)
                                    if ast_util::is_zero_num(idx) && self.mark_use(n))
                        );
                    if !consumed_lhs {
                        self.visit_assign_target(lhs);
                    }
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

    if states.is_empty() {
        return HashSet::new();
    }
    let mut scan = UnboxScan {
        states,
        in_closure: false,
        has_raw: false,
    };
    scan.visit_stmts(stmts);
    if scan.has_raw {
        return HashSet::new();
    }
    states = scan.states;
    states
        .into_iter()
        .filter(|&(_, st)| (st & UNBOX_DISQ) == 0 && (st & (UNBOX_USED | UNBOX_EMPTY)) != 0)
        .map(|(n, _)| n.to_owned())
        .collect()
}

fn rewrite_unboxed_single_slot_cells(stmts: &mut [Stmt], unbox: &HashSet<String>) {
    if unbox.is_empty() {
        return;
    }
    struct Rewriter<'a>(&'a HashSet<String>);
    impl VisitMut for Rewriter<'_> {
        fn visit_stmt_mut(&mut self, stmt: &mut Stmt) {
            if !matches!(stmt, Stmt::FunctionDecl { .. }) {
                walk_stmt_mut(self, stmt);
            }
        }
        fn visit_assign_target_mut(&mut self, target: &mut AssignTarget) {
            if let AssignTarget::Index(obj, idx) = target {
                if let Expr::Ident(n) = obj.as_ref() {
                    if self.0.contains(n) && ast_util::is_zero_num(idx) {
                        *target = AssignTarget::Ident(n.clone());
                        return;
                    }
                }
            }
            walk_assign_target_mut(self, target);
        }
        fn visit_expr_mut(&mut self, expr: &mut Expr) {
            if let Expr::Index(obj, idx) = expr {
                if let Expr::Ident(n) = obj.as_ref() {
                    if self.0.contains(n) && ast_util::is_zero_num(idx) {
                        *expr = Expr::Ident(n.clone());
                        return;
                    }
                }
            }
            if !matches!(expr, Expr::Arrow(..)) {
                walk_expr_mut(self, expr);
            }
        }
    }
    Rewriter(unbox).visit_stmts_mut(stmts);
}

/// Unboxes compiler-declared single-slot array cells (`let m = [];` / `let m = [v];`) into plain
/// scalars when every mention of `m` in `body` is strictly `m[0]` outside any closure.
pub(super) fn unbox_single_slot_array_locals(
    body: &mut [Stmt],
    declarations: &mut [(String, Option<Expr>)],
) {
    let unbox = {
        let mut states: HashMap<&str, u8> = HashMap::new();
        for (n, init) in declarations.iter() {
            if let Some(expr) = init {
                if is_single_slot_array_init(expr) {
                    let flags = if matches!(expr, Expr::Array(xs) if xs.is_empty()) {
                        UNBOX_EMPTY
                    } else {
                        0
                    };
                    states.insert(n.as_str(), flags);
                }
            }
        }
        if states.is_empty() {
            return;
        }
        for (_, init) in declarations.iter() {
            if let Some(expr) = init {
                visit_expr_idents(expr, &mut |id| {
                    states.remove(id);
                });
                if states.is_empty() {
                    return;
                }
            }
        }
        scan_unbox_eligible(body, states)
    };
    if unbox.is_empty() {
        return;
    }
    rewrite_unboxed_single_slot_cells(body, &unbox);
    for (n, init) in declarations.iter_mut() {
        if unbox.contains(n) {
            unwrap_single_slot_decl_init(init);
        }
    }
}

/// Post-SROA counterpart of [`unbox_single_slot_array_locals`] operating on leading `Let`/`Lets`.
pub(super) fn unbox_single_slot_array_locals_in_body(body: &mut [Stmt], params: &[String]) {
    let decl_end = body
        .iter()
        .take_while(|s| matches!(s, Stmt::Let(..) | Stmt::Lets(_) | Stmt::Const(..)))
        .count();
    if decl_end == 0 {
        return;
    }
    let has_any = body[..decl_end].iter().any(|stmt| match stmt {
        Stmt::Let(_, Some(expr)) => is_single_slot_array_init(expr),
        Stmt::Lets(ds) => ds
            .iter()
            .any(|(_, init)| init.as_ref().is_some_and(is_single_slot_array_init)),
        _ => false,
    });
    if !has_any {
        return;
    }
    let unbox = {
        let mut decl_counts: HashMap<&str, usize> = HashMap::new();
        let mut states: HashMap<&str, u8> = HashMap::new();
        for stmt in &body[..decl_end] {
            match stmt {
                Stmt::Let(n, init) => {
                    *decl_counts.entry(n.as_str()).or_default() += 1;
                    if let Some(expr) = init {
                        if is_single_slot_array_init(expr) {
                            let flags = if matches!(expr, Expr::Array(xs) if xs.is_empty()) {
                                UNBOX_EMPTY
                            } else {
                                0
                            };
                            states.insert(n.as_str(), flags);
                        }
                    }
                }
                Stmt::Lets(ds) => {
                    for (n, init) in ds {
                        *decl_counts.entry(n.as_str()).or_default() += 1;
                        if let Some(expr) = init {
                            if is_single_slot_array_init(expr) {
                                let flags = if matches!(expr, Expr::Array(xs) if xs.is_empty()) {
                                    UNBOX_EMPTY
                                } else {
                                    0
                                };
                                states.insert(n.as_str(), flags);
                            }
                        }
                    }
                }
                Stmt::Const(n, _) => {
                    *decl_counts.entry(n.as_str()).or_default() += 1;
                }
                _ => {}
            }
        }
        states.retain(|&n, _| {
            !params.iter().any(|p| p == n) && decl_counts.get(n).copied() == Some(1)
        });
        if states.is_empty() {
            return;
        }
        for stmt in &body[..decl_end] {
            match stmt {
                Stmt::Let(_, Some(expr)) | Stmt::Const(_, expr) => {
                    visit_expr_idents(expr, &mut |id| {
                        states.remove(id);
                    });
                }
                Stmt::Lets(ds) => {
                    for (_, init) in ds {
                        if let Some(expr) = init {
                            visit_expr_idents(expr, &mut |id| {
                                states.remove(id);
                            });
                        }
                    }
                }
                _ => {}
            }
            if states.is_empty() {
                return;
            }
        }
        scan_unbox_eligible(&body[decl_end..], states)
    };
    if unbox.is_empty() {
        return;
    }
    rewrite_unboxed_single_slot_cells(&mut body[decl_end..], &unbox);
    for stmt in &mut body[..decl_end] {
        match stmt {
            Stmt::Let(n, init) if unbox.contains(n) => unwrap_single_slot_decl_init(init),
            Stmt::Lets(ds) => {
                for (n, init) in ds {
                    if unbox.contains(n) {
                        unwrap_single_slot_decl_init(init);
                    }
                }
            }
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dead_writes_box_collapse_unbox_and_bstr_fold() {
        let mut dead_body = vec![
            jsast::assign_stmt(
                jsast::AssignTarget::ident("dead"),
                jsast::object(Vec::new()),
            ),
            jsast::assign_stmt(
                jsast::AssignTarget::ident("effect"),
                jsast::call(jsast::id("host"), Vec::new()),
            ),
            Stmt::ExprStmt(Expr::Seq(vec![
                Expr::Assign(AssignTarget::ident("dead"), Box::new(jsast::num(1.0))),
                Expr::Assign(AssignTarget::ident("live"), Box::new(jsast::num(2.0))),
            ])),
            Stmt::Return(Some(jsast::id("live"))),
        ];
        let locals: HashSet<String> = ["dead", "effect", "live"]
            .into_iter()
            .map(str::to_owned)
            .collect();
        eliminate_dead_local_writes(&mut dead_body, &locals);
        let djs = jsast::stmt_to_string(&Stmt::Block(dead_body));
        assert!(!djs.contains("dead") && !djs.contains("effect =") && djs.contains("host();"));

        let mut box_body = vec![
            jsast::assign_stmt(
                jsast::AssignTarget::ident("g"),
                Expr::Seq(vec![
                    Expr::Assign(
                        AssignTarget::ident("f"),
                        Box::new(call_rt(
                            ShimHelper::Box,
                            vec![jsast::member(jsast::id("obj"), "v")],
                        )),
                    ),
                    ptr::slot_element(jsast::id("f")),
                ]),
            ),
            Stmt::Return(Some(jsast::id("g"))),
        ];
        collapse_ephemeral_rt_box_deref(&mut box_body, &["f".to_owned()].into_iter().collect());
        assert!(jsast::stmt_to_string(&Stmt::Block(box_body)).contains("g = obj.v;"));

        let mut unbox_body = vec![
            jsast::lets(vec![
                ("m".to_owned(), Some(jsast::array(Vec::new()))),
                ("esc".to_owned(), Some(jsast::array(Vec::new()))),
            ]),
            jsast::assign_stmt(
                jsast::AssignTarget::index(jsast::id("m"), jsast::num(0.0)),
                jsast::id("a1"),
            ),
            Stmt::Return(Some(jsast::array(vec![
                jsast::index(jsast::id("m"), jsast::num(0.0)),
                jsast::id("esc"),
            ]))),
        ];
        unbox_single_slot_array_locals_in_body(&mut unbox_body, &["a1".to_owned()]);
        let ujs = jsast::stmt_to_string(&Stmt::Block(unbox_body));
        assert!(ujs.contains("m = a1;") && !ujs.contains("m[0]") && ujs.contains("esc = []"));

        for helper in [ShimHelper::BstrBytes, ShimHelper::BstrBytesConst] {
            let mut decl = Stmt::FunctionDecl {
                name: "f".to_owned(),
                params: vec!["x".to_owned()],
                body: vec![Stmt::Return(Some(call_rt(
                    helper,
                    vec![call_rt(ShimHelper::BstrIn, vec![jsast::id("x")])],
                )))],
            };
            fold_bstr_in_bytes_decl(&mut decl);
            assert!(jsast::stmt_to_string(&decl).contains("__rt.bstr_utf8_bytes(x)"));
        }
    }
}
