//! General post-lowering JavaScript AST cleanup passes:
//! - local `bytes_str` round-trip fusion (`fuse_local_bytes_str_with`);
//! - `str_bytes(bstr_in(x))` / `bstr_bytes(bstr_in(x))` folding (`fold_bstr_in_bytes_*`);
//! - unread local write & pure bare expression elimination (`eliminate_dead_local_writes`);
//! - ephemeral `__rt.box` deref collapse (`collapse_ephemeral_rt_box_deref`);
//! - single-slot array cell unboxing (`unbox_single_slot_array_locals*`).

use std::collections::{HashMap, HashSet};

use mires_jsast::jsast::{
    self, walk_expr, walk_expr_mut, walk_stmt, walk_stmt_mut, Expr, Stmt, Visit, VisitMut,
};
use mires_jsast::ptr;

use super::super::ast_util::{self, ClosureShadowMode, LocalUseMatch, LocalUsePolicy, LocalWrite};

// ---------------------------------------------------------------------------
// Local `bytes_str` + `str_bytes` / `str_len` round-trip fusion
// ---------------------------------------------------------------------------

fn str_view_call_target(expr: &Expr) -> Option<(&'static str, &str)> {
    match ast_util::rt_call(expr) {
        Some(("str_bytes", [Expr::Ident(arg)])) => Some(("str_bytes", arg.as_str())),
        Some(("str_len", [Expr::Ident(arg)])) => Some(("str_len", arg.as_str())),
        _ => None,
    }
}

fn is_bytes_str_rhs(expr: &Expr) -> bool {
    let tail = match expr {
        Expr::Seq(items) => items.last(),
        other => Some(other),
    };
    tail.is_some_and(|t| matches!(ast_util::rt_call(t), Some(("bytes_str", [_, _, _]))))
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
            if m == "str_bytes" {
                *rem -= 1;
            }
            return true;
        }
    }
    match expr {
        Expr::Num(_)
        | Expr::RawNum(_)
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
            let lhs_ok = match lhs.as_ref() {
                Expr::Ident(_) => true,
                Expr::Member(o, _) => expr_pure_until(o, target, rem),
                Expr::Index(o, i) => {
                    expr_pure_until(o, target, rem) && expr_pure_until(i, target, rem)
                }
                _ => false,
            };
            lhs_ok
                && expr_pure_until(rhs, target, rem)
                && (!matches!(lhs.as_ref(), Expr::Member(..) | Expr::Index(..)) || *rem == 0)
        }
        Expr::Call(c, args) | Expr::New(c, args) => {
            expr_pure_until(c, target, rem)
                && args.iter().all(|a| expr_pure_until(a, target, rem))
                && *rem == 0
        }
        Expr::Object(es) => es.iter().all(|(_, v)| expr_pure_until(v, target, rem)),
        Expr::Array(xs) | Expr::Seq(xs) => xs.iter().all(|x| expr_pure_until(x, target, rem)),
        Expr::Spread(_) | Expr::Raw(_) => false,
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
            Stmt::ExprStmt(Expr::Assign(lhs, rhs)) => {
                matches!(lhs.as_ref(), Expr::Ident(n) if n == target) && is_bytes_str_rhs(rhs)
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
                bytes_str_write_dominates(&c.body, target, total_reads, str_bytes_reads)
            }),
            Stmt::Labeled(_, i) => bytes_str_write_dominates(
                std::slice::from_ref(i),
                target,
                total_reads,
                str_bytes_reads,
            ),
            Stmt::LoopForever(_, b) | Stmt::Block(b) | Stmt::While(_, b) => {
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
    let slice = match super::super::ptr::bytes_str_args(tail) {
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
    #[derive(Default)]
    struct Scan {
        usage: HashMap<String, (usize, usize, usize, bool)>,
        has_raw: bool,
    }
    impl LocalUsePolicy for Scan {
        const SHADOW_MODE: ClosureShadowMode = ClosureShadowMode::RespectShadowing;
        fn on_stmt_write(&mut self, name: &str, rhs: &Expr) -> bool {
            let u = self.usage.entry(name.to_owned()).or_default();
            if is_bytes_str_rhs(rhs) {
                u.0 += 1;
            } else {
                u.3 = true;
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
                self.usage.entry(name.to_owned()).or_default().3 = true;
            }
        }
        fn match_expr<'a>(
            &mut self,
            expr: &'a Expr,
            locals: &HashSet<String>,
        ) -> LocalUseMatch<'a> {
            if let Some((m, arg)) = str_view_call_target(expr) {
                if locals.contains(arg) {
                    let u = self.usage.entry(arg.to_owned()).or_default();
                    u.1 += 1;
                    u.2 += usize::from(m == "str_bytes");
                    return LocalUseMatch::Consumed;
                }
            }
            LocalUseMatch::NoMatch
        }
        fn on_other_use(&mut self, name: &str, _in_closure: bool) {
            self.usage.entry(name.to_owned()).or_default().3 = true;
        }
        fn on_raw(&mut self) {
            self.has_raw = true;
        }
    }

    let mut scan = Scan::default();
    ast_util::scan_local_uses(body, locals, &mut scan);
    if scan.has_raw {
        return;
    }
    let eligible: HashSet<String> = scan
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

    struct Rewriter<'a>(&'a HashSet<String>, bool);
    impl VisitMut for Rewriter<'_> {
        fn visit_stmt_mut(&mut self, stmt: &mut Stmt) {
            match stmt {
                Stmt::ExprStmt(Expr::Assign(lhs, rhs)) if matches!(lhs.as_ref(), Expr::Ident(n) if self.0.contains(n)) =>
                {
                    self.visit_expr_mut(rhs);
                    rewrite_bytes_str_rhs(rhs);
                }
                Stmt::Let(n, Some(init)) if self.0.contains(n) => {
                    self.visit_expr_mut(init);
                    rewrite_bytes_str_rhs(init);
                }
                Stmt::Lets(ds) => {
                    for (n, init) in ds {
                        if let Some(init) = init {
                            self.visit_expr_mut(init);
                            if self.0.contains(n) {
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
                    *expr = if m == "str_bytes" {
                        if self.1 {
                            jsast::rt_call("byte_slice_ref", vec![Expr::Ident(arg)])
                        } else {
                            Expr::Ident(arg)
                        }
                    } else {
                        ptr::slot_len(Expr::Ident(arg))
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
/// `__rt.bstr_utf8_bytes(x)` under `js-str=bytes`.
pub(crate) fn fold_bstr_in_bytes_decl(decl: &mut Stmt) {
    match decl {
        Stmt::FunctionDecl { body, .. } | Stmt::Block(body) => fold_bstr_in_bytes_stmts(body),
        _ => {}
    }
}

pub(crate) fn fold_bstr_in_bytes_stmts(stmts: &mut [Stmt]) {
    struct Folder;
    impl VisitMut for Folder {
        fn visit_expr_mut(&mut self, expr: &mut Expr) {
            walk_expr_mut(self, expr);
            if !matches!(
                ast_util::rt_call(expr),
                Some(("str_bytes" | "bstr_bytes", [_]))
            ) {
                return;
            }
            let Expr::Call(_, args) = expr else { return };
            let inner = std::mem::replace(&mut args[0], Expr::Undefined);
            match inner {
                Expr::Call(ref c, ref inner_args)
                    if inner_args.len() == 1 && ast_util::rt_member(c) == Some("bstr_in") =>
                {
                    let Expr::Call(_, mut a) = inner else {
                        unreachable!()
                    };
                    *expr = jsast::rt_call("bstr_utf8_bytes", vec![a.swap_remove(0)]);
                }
                Expr::Seq(mut items) => {
                    if let Some(last) = items.pop() {
                        if let Some(("bstr_in", [arg])) = ast_util::rt_call(&last) {
                            items.push(jsast::rt_call("bstr_utf8_bytes", vec![arg.clone()]));
                            *expr = jsast::seq(items);
                            return;
                        }
                        items.push(last);
                    }
                    args[0] = Expr::Seq(items);
                }
                other => args[0] = other,
            }
        }
    }
    Folder.visit_stmts_mut(stmts);
}

// ---------------------------------------------------------------------------
// Unread local write & pure bare expression elimination
// ---------------------------------------------------------------------------

const MAX_DROPPABLE_ARRAY_LEN: u32 = 65536;

fn is_strictly_pure_expr(expr: &Expr) -> bool {
    match expr {
        Expr::Num(_)
        | Expr::RawNum(_)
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
        Expr::Array(xs) | Expr::Seq(xs) => xs.iter().all(is_strictly_pure_expr),
        Expr::Object(es) => es.iter().all(|(_, v)| is_strictly_pure_expr(v)),
        _ => false,
    }
}

fn match_droppable_array_alloc(expr: &Expr, locals: &HashSet<String>) -> Option<bool> {
    match expr {
        Expr::Array(xs) if xs.iter().all(is_strictly_pure_expr) => Some(false),
        Expr::New(ctor, args) if args.len() == 1 => {
            let Expr::Ident(name) = ctor.as_ref() else {
                return None;
            };
            if locals.contains(name)
                || ast_util::exact_u32(&args[0]).is_none_or(|n| n > MAX_DROPPABLE_ARRAY_LEN)
            {
                return None;
            }
            (name == "Array")
                .then_some(false)
                .or_else(|| ast_util::TA_CTORS.contains(&name.as_str()).then_some(true))
        }
        Expr::Call(callee, fill_args) if fill_args.len() == 1 => {
            let Expr::Member(obj, m) = callee.as_ref() else {
                return None;
            };
            let is_ta = (m == "fill")
                .then(|| match_droppable_array_alloc(obj, locals))
                .flatten()?;
            let ok = if is_ta {
                ast_util::exact_f64_lit(&fill_args[0]).is_some()
            } else {
                is_strictly_pure_expr(&fill_args[0])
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
            Expr::Array(xs) | Expr::Seq(xs) => xs.iter().all(|x| is_droppable_for_dce(x, locals)),
            Expr::Object(es) => es.iter().all(|(_, v)| is_droppable_for_dce(v, locals)),
            _ => false,
        }
}

fn count_simple_writes(body: &[Stmt], writes: &mut HashMap<String, usize>) {
    fn count_expr(expr: &Expr, writes: &mut HashMap<String, usize>) {
        match expr {
            Expr::Assign(t, _) => {
                if let Expr::Ident(n) = t.as_ref() {
                    *writes.entry(n.clone()).or_default() += 1;
                }
            }
            Expr::Seq(xs) => xs.iter().for_each(|x| count_expr(x, writes)),
            _ => {}
        }
    }
    for stmt in body {
        match stmt {
            Stmt::ExprStmt(e) => count_expr(e, writes),
            Stmt::If(_, a, b) => {
                count_simple_writes(a, writes);
                if let Some(b) = b {
                    count_simple_writes(b, writes);
                }
            }
            Stmt::Switch(_, cs) => cs.iter().for_each(|c| count_simple_writes(&c.body, writes)),
            Stmt::Labeled(_, i) => count_simple_writes(std::slice::from_ref(i), writes),
            Stmt::LoopForever(_, b) | Stmt::While(_, b) | Stmt::Block(b) => {
                count_simple_writes(b, writes);
            }
            _ => {}
        }
    }
}

fn strip_unread_expr(
    expr: Expr,
    unread: &HashSet<String>,
    locals: &HashSet<String>,
    changed: &mut bool,
) -> Option<Expr> {
    match expr {
        Expr::Assign(t, v) if matches!(t.as_ref(), Expr::Ident(n) if unread.contains(n)) => {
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
    unread: &HashSet<String>,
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
                    changed |= remove_unread_writes(&mut c.body, unread, locals);
                }
            }
            Stmt::Labeled(_, i) => {
                if let Stmt::Block(b) = i.as_mut() {
                    changed |= remove_unread_writes(b, unread, locals);
                }
            }
            Stmt::LoopForever(_, b) | Stmt::While(_, b) | Stmt::Block(b) => {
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
        let mentions = ast_util::tally_ident_mentions(body);
        let mut writes: HashMap<String, usize> = HashMap::new();
        count_simple_writes(body, &mut writes);
        let unread: HashSet<String> = writes
            .into_iter()
            .filter(|(n, c)| locals.contains(n) && mentions.get(n).copied().unwrap_or(0) == *c)
            .map(|(n, _)| n)
            .collect();
        if !remove_unread_writes(body, &unread, locals) {
            return;
        }
    }
}

// ---------------------------------------------------------------------------
// Ephemeral `__rt.box` deref collapse
// ---------------------------------------------------------------------------

/// Collapses ephemeral `(tmp = __rt.box(inner), tmp.$b[tmp.$o])` expressions into `inner`.
pub(super) fn collapse_ephemeral_rt_box_deref(body: &mut [Stmt], locals: &HashSet<String>) {
    let mentions = ast_util::tally_ident_mentions(body);
    struct Collapser<'a>(&'a HashSet<String>, &'a HashMap<String, usize>);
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
                (Expr::Assign(lhs, rhs), Expr::Index(buf, off))
                    if matches!(
                        lhs.as_ref(),
                        Expr::Ident(tmp)
                            if self.0.contains(tmp)
                                && self.1.get(tmp).copied() == Some(3)
                                && matches!(ast_util::rt_call(rhs), Some(("box", [_])))
                                && ast_util::ident_member(buf, ptr::BUF) == Some(tmp.as_str())
                                && ast_util::ident_member(off, ptr::OFF) == Some(tmp.as_str())
                    )
            );
            if ok {
                items.pop();
                if let Some(Expr::Assign(_, rhs)) = items.pop() {
                    if let Expr::Call(_, mut args) = *rhs {
                        items.push(args.pop().expect("1 arg"));
                    }
                }
                if items.len() == 1 {
                    *expr = items.pop().expect("single");
                }
            }
        }
    }
    Collapser(locals, &mentions).visit_stmts_mut(body);
}

// ---------------------------------------------------------------------------
// Single-slot array cell unboxing (`let m = []` / `let m = [v]` -> scalar `m`)
// ---------------------------------------------------------------------------

fn is_single_slot_array_init(expr: &Expr) -> bool {
    matches!(
        expr,
        Expr::Array(xs) if xs.is_empty() || (xs.len() == 1 && !matches!(xs[0], Expr::Spread(_)))
    )
}

fn unwrap_single_slot_decl_init(init: &mut Option<Expr>) {
    if let Some(Expr::Array(items)) = init {
        *init = if items.len() == 1 { items.pop() } else { None };
    }
}

fn unbox_eligible_single_slot_cells(
    stmts: &mut [Stmt],
    candidates: HashMap<String, bool>,
) -> HashSet<String> {
    if candidates.is_empty() {
        return HashSet::new();
    }
    #[derive(Default)]
    struct Scan {
        disq: HashSet<String>,
        uses: HashSet<String>,
        has_raw: bool,
    }
    impl LocalUsePolicy for Scan {
        fn on_stmt_write(&mut self, name: &str, _rhs: &Expr) -> bool {
            self.disq.insert(name.to_owned());
            true
        }
        fn on_decl_binding(&mut self, name: &str, _kind: LocalWrite<'_>, _in_closure: bool) {
            self.disq.insert(name.to_owned());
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
                            self.disq.insert(n.clone());
                            return LocalUseMatch::NoMatch;
                        }
                    }
                }
            }
            if let Expr::Index(obj, idx) = expr {
                if let Expr::Ident(n) = obj.as_ref() {
                    if locals.contains(n) && ast_util::is_zero_num(idx) {
                        self.uses.insert(n.clone());
                        return LocalUseMatch::Consumed;
                    }
                }
            }
            LocalUseMatch::NoMatch
        }
        fn match_assign_lhs<'a>(
            &mut self,
            lhs: &'a Expr,
            locals: &HashSet<String>,
        ) -> LocalUseMatch<'a> {
            self.match_expr(lhs, locals)
        }
        fn on_other_use(&mut self, name: &str, _in_closure: bool) {
            self.disq.insert(name.to_owned());
        }
        fn on_raw(&mut self) {
            self.has_raw = true;
        }
    }

    let cand_keys: HashSet<String> = candidates.keys().cloned().collect();
    let mut scan = Scan::default();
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
            scan.disq.insert(name.to_owned());
        }
    });

    let unbox: HashSet<String> = candidates
        .into_iter()
        .filter(|(n, is_empty)| !scan.disq.contains(n) && (scan.uses.contains(n) || *is_empty))
        .map(|(n, _)| n)
        .collect();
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
    let mut init_mentions = HashSet::new();
    for (_, init) in declarations.iter() {
        if let Some(expr) = init {
            jsast::visit_idents(&Stmt::ExprStmt(expr.clone()), &mut |id| {
                init_mentions.insert(id.to_owned());
            });
        }
    }
    let candidates: HashMap<String, bool> = declarations
        .iter()
        .filter(|(n, init)| {
            !init_mentions.contains(n) && init.as_ref().is_some_and(is_single_slot_array_init)
        })
        .map(|(n, init)| {
            (
                n.clone(),
                matches!(init, Some(Expr::Array(xs)) if xs.is_empty()),
            )
        })
        .collect();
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
    let param_set: HashSet<&str> = params.iter().map(String::as_str).collect();
    let mut decl_counts: HashMap<String, usize> = HashMap::new();
    let mut decl_mentions: HashSet<String> = HashSet::new();
    let mut candidates: HashMap<String, bool> = HashMap::new();
    let mut record = |name: &str, init: Option<&Expr>, is_let: bool| {
        *decl_counts.entry(name.to_owned()).or_default() += 1;
        if let Some(expr) = init {
            jsast::visit_idents(&Stmt::ExprStmt(expr.clone()), &mut |id| {
                decl_mentions.insert(id.to_owned());
            });
            if is_let && is_single_slot_array_init(expr) {
                candidates.insert(
                    name.to_owned(),
                    matches!(expr, Expr::Array(xs) if xs.is_empty()),
                );
            }
        }
    };
    for stmt in &body[..decl_end] {
        match stmt {
            Stmt::Let(n, init) => record(n, init.as_ref(), true),
            Stmt::Lets(ds) => ds.iter().for_each(|(n, i)| record(n, i.as_ref(), true)),
            Stmt::Const(n, expr) => record(n, Some(expr), false),
            _ => {}
        }
    }
    candidates.retain(|n, _| {
        !param_set.contains(n.as_str())
            && decl_counts.get(n).copied() == Some(1)
            && !decl_mentions.contains(n)
    });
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
            jsast::assign_stmt(jsast::id("dead"), jsast::object(Vec::new())),
            jsast::assign_stmt(
                jsast::id("effect"),
                jsast::call(jsast::id("host"), Vec::new()),
            ),
            Stmt::ExprStmt(Expr::Seq(vec![
                Expr::Assign(Box::new(jsast::id("dead")), Box::new(jsast::num(1.0))),
                Expr::Assign(Box::new(jsast::id("live")), Box::new(jsast::num(2.0))),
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
                jsast::id("g"),
                Expr::Seq(vec![
                    Expr::Assign(
                        Box::new(jsast::id("f")),
                        Box::new(jsast::rt_call(
                            "box",
                            vec![jsast::member(jsast::id("obj"), "v")],
                        )),
                    ),
                    jsast::index(
                        jsast::member(jsast::id("f"), "$b"),
                        jsast::member(jsast::id("f"), "$o"),
                    ),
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
                jsast::index(jsast::id("m"), jsast::num(0.0)),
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

        let mut decl = Stmt::FunctionDecl {
            name: "f".to_owned(),
            params: vec!["x".to_owned()],
            body: vec![Stmt::Return(Some(jsast::rt_call(
                "str_bytes",
                vec![jsast::rt_call("bstr_in", vec![jsast::id("x")])],
            )))],
        };
        fold_bstr_in_bytes_decl(&mut decl);
        assert!(jsast::stmt_to_string(&decl).contains("__rt.bstr_utf8_bytes(x)"));
    }
}
