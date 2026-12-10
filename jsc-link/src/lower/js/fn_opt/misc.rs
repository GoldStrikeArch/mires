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
        locals: &'a HashSet<String>,
        usage: HashMap<&'a str, (usize, usize, usize, bool)>,
        has_raw: bool,
    }
    impl Scan<'_> {
        #[inline]
        fn entry(&mut self, name: &str) -> Option<&mut (usize, usize, usize, bool)> {
            let key = self.locals.get(name)?.as_str();
            Some(self.usage.entry(key).or_default())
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

    let mut scan = Scan {
        locals,
        usage: HashMap::new(),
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

fn match_droppable_array_alloc(expr: &Expr, locals: &HashSet<String>) -> Option<bool> {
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
            if locals.contains(name)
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

fn is_droppable_for_dce(expr: &Expr, locals: &HashSet<String>) -> bool {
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

fn expr_has_droppable_item(expr: &Expr, locals: &HashSet<String>) -> bool {
    match expr {
        Expr::Seq(items) => {
            items.len() <= 1
                || items
                    .iter()
                    .any(|item| expr_has_droppable_item(item, locals))
        }
        other => is_droppable_for_dce(other, locals),
    }
}

struct DeadWriteScan<'a> {
    locals: &'a HashSet<String>,
    /// Per-local `(total_mentions, simple_writes)` keyed by `&str` borrowed from `locals`.
    counts: HashMap<&'a str, (usize, usize)>,
    has_droppable: bool,
    count_writes: bool,
    can_remove: bool,
}

impl DeadWriteScan<'_> {
    fn tally_simple_writes(&mut self, expr: &Expr) {
        match expr {
            Expr::Assign(AssignTarget::Ident(n), _) => {
                if let Some(key) = self.locals.get(n.as_str()) {
                    self.counts.entry(key.as_str()).or_default().1 += 1;
                }
            }
            Expr::Seq(xs) => {
                for x in xs {
                    self.tally_simple_writes(x);
                }
            }
            _ => {}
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
            Stmt::ExprStmt(e) => {
                if self.count_writes {
                    self.tally_simple_writes(e);
                }
                if self.can_remove && !self.has_droppable && expr_has_droppable_item(e, self.locals)
                {
                    self.has_droppable = true;
                }
                self.visit_expr(e);
            }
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
                if let Some(key) = self.locals.get(name.as_str()) {
                    self.counts.entry(key.as_str()).or_default().0 += 1;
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
            if let Some(key) = self.locals.get(name.as_str()) {
                self.counts.entry(key.as_str()).or_default().0 += 1;
            }
        } else {
            walk_assign_target(self, target);
        }
    }
}

fn strip_unread_expr(
    expr: Expr,
    unread: &HashSet<&str>,
    locals: &HashSet<String>,
    changed: &mut bool,
) -> Option<Expr> {
    match expr {
        Expr::Assign(AssignTarget::Ident(n), v) if unread.contains(n.as_str()) => {
            *changed = true;
            (!(jsast::is_droppable(&v) || is_droppable_for_dce(&v, locals))).then_some(*v)
        }
        Expr::Seq(items) => {
            let mut out: Vec<Expr> = items
                .into_iter()
                .filter_map(|it| strip_unread_expr(it, unread, locals, changed))
                .collect();
            match out.len() {
                0 => None,
                1 => out.pop(),
                _ => Some(Expr::Seq(out)),
            }
        }
        other if is_droppable_for_dce(&other, locals) => {
            *changed = true;
            None
        }
        other => Some(other),
    }
}

fn remove_unread_writes(
    body: &mut Vec<Stmt>,
    unread: &HashSet<&str>,
    locals: &HashSet<String>,
) -> bool {
    let mut changed = false;
    let mut kept = Vec::with_capacity(body.len());
    for mut stmt in std::mem::take(body) {
        match &mut stmt {
            Stmt::If(_, a, b) => {
                changed |= remove_unread_writes(a, unread, locals);
                if let Some(b) = b {
                    changed |= remove_unread_writes(b, unread, locals);
                }
            }
            Stmt::Switch(_, cs) => {
                for c in cs {
                    changed |= remove_unread_writes(c.body_mut(), unread, locals);
                }
            }
            Stmt::Labeled(_, i) => match i.as_mut() {
                Stmt::Block(b) | Stmt::LoopForever(b) | Stmt::While(_, b) => {
                    changed |= remove_unread_writes(b, unread, locals);
                }
                _ => {}
            },
            Stmt::LoopForever(b) | Stmt::While(_, b) | Stmt::Block(b) => {
                changed |= remove_unread_writes(b, unread, locals);
            }
            Stmt::TryCatch { body, handler, .. } => {
                changed |= remove_unread_writes(body, unread, locals);
                changed |= remove_unread_writes(handler, unread, locals);
            }
            _ => {}
        }
        let repl = match stmt {
            Stmt::ExprStmt(e) => {
                strip_unread_expr(e, unread, locals, &mut changed).map(Stmt::ExprStmt)
            }
            other => Some(other),
        };
        if let Some(s) = repl {
            kept.push(s);
        }
    }
    *body = kept;
    changed
}

/// Removes assignments to unread compiler locals and strictly-pure / droppable bare expressions.
pub(super) fn eliminate_dead_local_writes(body: &mut Vec<Stmt>, locals: &HashSet<String>) {
    loop {
        let mut scan = DeadWriteScan {
            locals,
            counts: HashMap::new(),
            has_droppable: false,
            count_writes: true,
            can_remove: true,
        };
        scan.visit_stmts(body);
        let unread: HashSet<&str> = scan
            .counts
            .into_iter()
            .filter(|&(_, (mentions, writes))| writes > 0 && mentions == writes)
            .map(|(n, _)| n)
            .collect();
        if unread.is_empty() && !scan.has_droppable {
            return;
        }
        if !remove_unread_writes(body, &unread, locals) {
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
    let mut mentions = HashMap::new();
    for stmt in stmts {
        jsast::visit_idents(stmt, &mut |name| {
            if let Some(key) = locals.get(name) {
                *mentions.entry(key.as_str()).or_default() += 1;
            }
        });
    }
    mentions
}

/// Collapses ephemeral `(tmp = __rt.box(inner), tmp.$b[tmp.$o])` expressions into `inner`.
pub(super) fn collapse_ephemeral_rt_box_deref(body: &mut [Stmt], locals: &HashSet<String>) {
    let mentions = tally_local_ident_mentions(body, locals);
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

fn unbox_eligible_single_slot_cells(
    stmts: &mut [Stmt],
    candidates: HashMap<String, bool>,
) -> HashSet<String> {
    if candidates.is_empty() {
        return HashSet::new();
    }
    struct Scan<'a> {
        cand_keys: &'a HashSet<String>,
        disq: HashSet<&'a str>,
        uses: HashSet<&'a str>,
        has_raw: bool,
    }
    impl Scan<'_> {
        #[inline]
        fn mark_disq(&mut self, name: &str) {
            if let Some(key) = self.cand_keys.get(name) {
                self.disq.insert(key.as_str());
            }
        }
        #[inline]
        fn mark_use(&mut self, name: &str) -> bool {
            if let Some(key) = self.cand_keys.get(name) {
                self.uses.insert(key.as_str());
                true
            } else {
                false
            }
        }
    }
    impl LocalUsePolicy for Scan<'_> {
        fn on_stmt_write(&mut self, name: &str, _rhs: &Expr) -> bool {
            self.mark_disq(name);
            true
        }
        fn on_decl_binding(&mut self, name: &str, _kind: LocalWrite<'_>, _in_closure: bool) {
            self.mark_disq(name);
        }
        fn match_expr<'a>(
            &mut self,
            expr: &'a Expr,
            locals: &HashSet<String>,
        ) -> LocalUseMatch<'a> {
            if let Expr::Call(callee, _) = expr {
                if let Expr::Index(obj, idx) = callee.as_ref() {
                    if let Expr::Ident(n) = obj.as_ref() {
                        if locals.contains(n) && ast_util::is_zero_num(idx) {
                            self.mark_disq(n);
                            return LocalUseMatch::NoMatch;
                        }
                    }
                }
            }
            if let Expr::Index(obj, idx) = expr {
                if let Expr::Ident(n) = obj.as_ref() {
                    if ast_util::is_zero_num(idx) && self.mark_use(n) {
                        return LocalUseMatch::Consumed;
                    }
                }
            }
            LocalUseMatch::NoMatch
        }
        fn match_assign_lhs<'a>(
            &mut self,
            lhs: &'a AssignTarget,
            _locals: &HashSet<String>,
        ) -> LocalUseMatch<'a> {
            if let AssignTarget::Index(obj, idx) = lhs {
                if let Expr::Ident(n) = obj.as_ref() {
                    if ast_util::is_zero_num(idx) && self.mark_use(n) {
                        return LocalUseMatch::Consumed;
                    }
                }
            }
            LocalUseMatch::NoMatch
        }
        fn on_other_use(&mut self, name: &str, _in_closure: bool) {
            self.mark_disq(name);
        }
        fn on_raw(&mut self) {
            self.has_raw = true;
        }
    }

    let cand_keys: HashSet<String> = candidates.keys().cloned().collect();
    let unbox: HashSet<String> = {
        let mut scan = Scan {
            cand_keys: &cand_keys,
            disq: HashSet::new(),
            uses: HashSet::new(),
            has_raw: false,
        };
        ast_util::scan_local_uses(stmts, &cand_keys, &mut scan);
        if scan.has_raw {
            return HashSet::new();
        }
        ast_util::visit_local_writes_stmts(stmts, |name, kind, _| {
            if matches!(
                kind,
                LocalWrite::LetUninit
                    | LocalWrite::LetInit(_)
                    | LocalWrite::ConstInit(_)
                    | LocalWrite::FunctionDecl
            ) {
                scan.mark_disq(name);
            }
        });
        candidates
            .into_iter()
            .filter(|(n, is_empty)| {
                !scan.disq.contains(n.as_str()) && (scan.uses.contains(n.as_str()) || *is_empty)
            })
            .map(|(n, _)| n)
            .collect()
    };
    if unbox.is_empty() {
        return unbox;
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
    Rewriter(&unbox).visit_stmts_mut(stmts);
    unbox
}

/// Unboxes compiler-declared single-slot array cells (`let m = [];` / `let m = [v];`) into plain
/// scalars when every mention of `m` in `body` is strictly `m[0]` outside any closure.
pub(super) fn unbox_single_slot_array_locals(
    body: &mut [Stmt],
    declarations: &mut [(String, Option<Expr>)],
) {
    let mut candidates: HashMap<String, bool> = declarations
        .iter()
        .filter(|(_, init)| init.as_ref().is_some_and(is_single_slot_array_init))
        .map(|(n, init)| {
            (
                n.clone(),
                matches!(init, Some(Expr::Array(xs)) if xs.is_empty()),
            )
        })
        .collect();
    if candidates.is_empty() {
        return;
    }
    for (_, init) in declarations.iter() {
        if let Some(expr) = init {
            visit_expr_idents(expr, &mut |id| {
                candidates.remove(id);
            });
            if candidates.is_empty() {
                return;
            }
        }
    }
    let unbox = unbox_eligible_single_slot_cells(body, candidates);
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
    let candidates: HashMap<String, bool> = {
        let param_set: HashSet<&str> = params.iter().map(String::as_str).collect();
        let mut decl_counts: HashMap<&str, usize> = HashMap::new();
        let mut raw_candidates: HashMap<&str, bool> = HashMap::new();
        for stmt in &body[..decl_end] {
            match stmt {
                Stmt::Let(n, init) => {
                    *decl_counts.entry(n.as_str()).or_default() += 1;
                    if let Some(expr) = init {
                        if is_single_slot_array_init(expr) {
                            raw_candidates.insert(
                                n.as_str(),
                                matches!(expr, Expr::Array(xs) if xs.is_empty()),
                            );
                        }
                    }
                }
                Stmt::Lets(ds) => {
                    for (n, init) in ds {
                        *decl_counts.entry(n.as_str()).or_default() += 1;
                        if let Some(expr) = init {
                            if is_single_slot_array_init(expr) {
                                raw_candidates.insert(
                                    n.as_str(),
                                    matches!(expr, Expr::Array(xs) if xs.is_empty()),
                                );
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
        raw_candidates
            .retain(|&n, _| !param_set.contains(n) && decl_counts.get(n).copied() == Some(1));
        if raw_candidates.is_empty() {
            return;
        }
        for stmt in &body[..decl_end] {
            match stmt {
                Stmt::Let(_, Some(expr)) | Stmt::Const(_, expr) => {
                    visit_expr_idents(expr, &mut |id| {
                        raw_candidates.remove(id);
                    });
                }
                Stmt::Lets(ds) => {
                    for (_, init) in ds {
                        if let Some(expr) = init {
                            visit_expr_idents(expr, &mut |id| {
                                raw_candidates.remove(id);
                            });
                        }
                    }
                }
                _ => {}
            }
            if raw_candidates.is_empty() {
                return;
            }
        }
        raw_candidates
            .into_iter()
            .map(|(n, is_empty)| (n.to_owned(), is_empty))
            .collect()
    };
    let unbox = unbox_eligible_single_slot_cells(&mut body[decl_end..], candidates);
    if unbox.is_empty() {
        return;
    }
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
