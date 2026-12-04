//! Miscellaneous post-lowering JavaScript AST cleanup passes:
//! - local `bytes_str` / `bstr_in` round-trip fusion and folding;
//! - unread local write elimination;
//! - ephemeral `__rt.box` deref collapse;
//! - single-slot array cell unboxing.

use std::collections::{HashMap, HashSet};

use rcgjs_object::jsast::{
    self, walk_expr, walk_expr_mut, walk_stmt, walk_stmt_mut, Expr, Stmt, Visit, VisitMut,
};
use rcgjs_object::ptr;

use super::super::ast_util::{self, ClosureShadowMode, LocalUseMatch, LocalUsePolicy, LocalWrite};

fn seq_tail(expr: &Expr) -> Option<&Expr> {
    match expr {
        Expr::Seq(items) => items.last(),
        other => Some(other),
    }
}

fn rt_unary_call<'a>(expr: &'a Expr, method: &str) -> Option<&'a Expr> {
    match ast_util::rt_call(expr) {
        Some((m, [arg])) if m == method => Some(arg),
        _ => None,
    }
}

fn str_view_call_target(expr: &Expr) -> Option<(&'static str, &str)> {
    match ast_util::rt_call(expr) {
        Some(("str_bytes", [Expr::Ident(arg)])) => Some(("str_bytes", arg.as_str())),
        Some(("str_len", [Expr::Ident(arg)])) => Some(("str_len", arg.as_str())),
        _ => None,
    }
}

fn str_bytes_call_target(expr: &Expr) -> Option<(&'static str, &str)> {
    let Expr::Ident(arg) = rt_unary_call(expr, "str_bytes")? else {
        return None;
    };
    Some(("str_bytes", arg.as_str()))
}

struct LocalFusePolicy {
    peel_rhs: fn(&Expr) -> bool,
    read_call: fn(&Expr) -> Option<(&'static str, &str)>,
    allow_early_exit: bool,
}

struct FuseReadCounter<'a> {
    target: &'a str,
    policy: &'a LocalFusePolicy,
    total: usize,
}

impl Visit for FuseReadCounter<'_> {
    fn visit_stmt(&mut self, stmt: &Stmt) {
        if matches!(stmt, Stmt::FunctionDecl { .. }) {
            return;
        }
        walk_stmt(self, stmt);
    }

    fn visit_expr(&mut self, expr: &Expr) {
        if let Some((_, arg)) = (self.policy.read_call)(expr) {
            self.total += usize::from(arg == self.target);
            return;
        }
        if matches!(expr, Expr::Arrow(_, _)) {
            return;
        }
        walk_expr(self, expr);
    }
}

fn count_reads_in_expr(expr: &Expr, target: &str, policy: &LocalFusePolicy) -> usize {
    let mut c = FuseReadCounter {
        target,
        policy,
        total: 0,
    };
    c.visit_expr(expr);
    c.total
}

fn count_reads_in_stmts(stmts: &[Stmt], target: &str, policy: &LocalFusePolicy) -> usize {
    let mut c = FuseReadCounter {
        target,
        policy,
        total: 0,
    };
    c.visit_stmts(stmts);
    c.total
}

fn stmt_writes_target(stmt: &Stmt, target: &str, policy: &LocalFusePolicy) -> bool {
    match stmt {
        Stmt::ExprStmt(Expr::Assign(lhs, rhs)) => {
            matches!(lhs.as_ref(), Expr::Ident(n) if n == target) && (policy.peel_rhs)(rhs)
        }
        Stmt::Let(name, Some(init)) => name == target && (policy.peel_rhs)(init),
        Stmt::Lets(decls) => decls
            .iter()
            .any(|(name, init)| name == target && init.as_ref().is_some_and(policy.peel_rhs)),
        _ => false,
    }
}

fn expr_is_pure_until_last_str_bytes(
    expr: &Expr,
    target: &str,
    remaining: &mut usize,
    policy: &LocalFusePolicy,
) -> bool {
    if *remaining == 0 {
        return true;
    }
    if let Some((method, arg)) = (policy.read_call)(expr) {
        if arg == target {
            if method == "str_bytes" {
                *remaining = remaining.saturating_sub(1);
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
        Expr::Member(obj, _) | Expr::Unary(_, obj) => {
            expr_is_pure_until_last_str_bytes(obj, target, remaining, policy)
        }
        Expr::Index(obj, idx) => {
            expr_is_pure_until_last_str_bytes(obj, target, remaining, policy)
                && expr_is_pure_until_last_str_bytes(idx, target, remaining, policy)
        }
        Expr::Binary(op, obj, idx) => {
            if !expr_is_pure_until_last_str_bytes(obj, target, remaining, policy) {
                return false;
            }
            if *remaining == 0 {
                return true;
            }
            if !policy.allow_early_exit && matches!(op, jsast::BinOp::And | jsast::BinOp::Or) {
                // Short-circuit RHS is not guaranteed to run `bstr_utf8_bytes`'s TypeError check.
                let before = *remaining;
                return expr_is_pure_until_last_str_bytes(idx, target, remaining, policy)
                    && *remaining == before;
            }
            expr_is_pure_until_last_str_bytes(idx, target, remaining, policy)
        }
        Expr::Cond(c, t, e) => {
            if !expr_is_pure_until_last_str_bytes(c, target, remaining, policy) {
                return false;
            }
            if *remaining == 0 {
                return true;
            }
            // Disallow impure calls/writes on either arm while str_bytes reads remain.
            let mut rem_t = *remaining;
            let mut rem_e = *remaining;
            let ok_t = expr_is_pure_until_last_str_bytes(t, target, &mut rem_t, policy);
            let ok_e = expr_is_pure_until_last_str_bytes(e, target, &mut rem_e, policy);
            if !policy.allow_early_exit {
                // With strict validation preservation, neither arm may conditionally consume the
                // target read before it runs unconditionally later.
                return ok_t && ok_e && rem_t == *remaining && rem_e == *remaining;
            }
            *remaining = (*remaining).saturating_sub((*remaining - rem_t) + (*remaining - rem_e));
            ok_t && ok_e && *remaining == 0
        }
        Expr::Assign(lhs, rhs) | Expr::CompoundAssign(_, lhs, rhs) => {
            let lhs_pure = match lhs.as_ref() {
                Expr::Ident(_) => true,
                Expr::Member(obj, _) => {
                    expr_is_pure_until_last_str_bytes(obj, target, remaining, policy)
                }
                Expr::Index(obj, idx) => {
                    expr_is_pure_until_last_str_bytes(obj, target, remaining, policy)
                        && expr_is_pure_until_last_str_bytes(idx, target, remaining, policy)
                }
                _ => false,
            };
            if !lhs_pure || !expr_is_pure_until_last_str_bytes(rhs, target, remaining, policy) {
                return false;
            }
            // A Member/Index store executes after evaluating lhs and rhs; unsafe if any
            // str_bytes(target) still runs later.
            !matches!(lhs.as_ref(), Expr::Member(..) | Expr::Index(..)) || *remaining == 0
        }
        Expr::Call(callee, args) | Expr::New(callee, args) => {
            if !expr_is_pure_until_last_str_bytes(callee, target, remaining, policy) {
                return false;
            }
            for a in args {
                if !expr_is_pure_until_last_str_bytes(a, target, remaining, policy) {
                    return false;
                }
            }
            *remaining == 0
        }
        Expr::Object(entries) => entries
            .iter()
            .all(|(_, v)| expr_is_pure_until_last_str_bytes(v, target, remaining, policy)),
        Expr::Array(items) | Expr::Seq(items) => items
            .iter()
            .all(|x| expr_is_pure_until_last_str_bytes(x, target, remaining, policy)),
        Expr::Spread(_) | Expr::Raw(_) => false,
    }
}

fn stmts_is_pure_until_last_str_bytes(
    stmts: &[Stmt],
    target: &str,
    remaining: &mut usize,
    policy: &LocalFusePolicy,
) -> bool {
    for stmt in stmts {
        if *remaining == 0 {
            return true;
        }
        let ok = match stmt {
            Stmt::ExprStmt(e) | Stmt::Const(_, e) | Stmt::Let(_, Some(e)) => {
                expr_is_pure_until_last_str_bytes(e, target, remaining, policy)
            }
            Stmt::Throw(e) | Stmt::Return(Some(e)) => {
                expr_is_pure_until_last_str_bytes(e, target, remaining, policy)
                    && (policy.allow_early_exit || *remaining == 0)
            }
            Stmt::Let(_, None) | Stmt::Import { .. } | Stmt::Comment(_) | Stmt::Loc(_) => true,
            Stmt::Return(None) | Stmt::Break(_) | Stmt::Continue(_) => policy.allow_early_exit,
            Stmt::Lets(decls) => decls.iter().all(|(_, init)| {
                init.as_ref()
                    .is_none_or(|e| expr_is_pure_until_last_str_bytes(e, target, remaining, policy))
            }),
            Stmt::Block(b) => stmts_is_pure_until_last_str_bytes(b, target, remaining, policy),
            Stmt::Labeled(_, inner) => stmts_is_pure_until_last_str_bytes(
                std::slice::from_ref(inner.as_ref()),
                target,
                remaining,
                policy,
            ),
            Stmt::If(..)
            | Stmt::Switch(..)
            | Stmt::LoopForever(..)
            | Stmt::While(..)
            | Stmt::TryCatch { .. }
            | Stmt::FunctionDecl { .. }
            | Stmt::Raw(_) => false,
        };
        if !ok {
            return false;
        }
    }
    *remaining == 0
}

fn write_dominates_and_safe(
    stmts: &[Stmt],
    target: &str,
    total_reads: usize,
    str_bytes_reads: usize,
    policy: &LocalFusePolicy,
) -> Option<bool> {
    for (idx, stmt) in stmts.iter().enumerate() {
        if stmt_writes_target(stmt, target, policy) {
            let mut remaining = str_bytes_reads;
            let mut pre_reads = 0usize;
            if !policy.allow_early_exit {
                if let Stmt::Lets(decls) = stmt {
                    if let Some(pos) = decls.iter().position(|(name, init)| {
                        name == target && init.as_ref().is_some_and(policy.peel_rhs)
                    }) {
                        for (_, init) in &decls[pos + 1..] {
                            if let Some(init_expr) = init {
                                pre_reads += count_reads_in_expr(init_expr, target, policy);
                                if !expr_is_pure_until_last_str_bytes(
                                    init_expr,
                                    target,
                                    &mut remaining,
                                    policy,
                                ) {
                                    return Some(false);
                                }
                            }
                        }
                    }
                }
            }
            let tail = &stmts[idx + 1..];
            if pre_reads + count_reads_in_stmts(tail, target, policy) != total_reads {
                return Some(false);
            }
            if str_bytes_reads == 0 {
                return Some(true);
            }
            return Some(stmts_is_pure_until_last_str_bytes(
                tail,
                target,
                &mut remaining,
                policy,
            ));
        }
        let nested = match stmt {
            Stmt::If(_, a, b) => write_dominates_and_safe(
                a,
                target,
                total_reads,
                str_bytes_reads,
                policy,
            )
            .or_else(|| {
                b.as_deref().and_then(|s| {
                    write_dominates_and_safe(s, target, total_reads, str_bytes_reads, policy)
                })
            }),
            Stmt::Switch(_, cases) => cases.iter().find_map(|c| {
                write_dominates_and_safe(&c.body, target, total_reads, str_bytes_reads, policy)
            }),
            Stmt::Labeled(_, inner) => write_dominates_and_safe(
                std::slice::from_ref(inner.as_ref()),
                target,
                total_reads,
                str_bytes_reads,
                policy,
            ),
            Stmt::LoopForever(_, b) | Stmt::Block(b) | Stmt::While(_, b) => {
                write_dominates_and_safe(b, target, total_reads, str_bytes_reads, policy)
            }
            Stmt::TryCatch { body, handler, .. } => {
                write_dominates_and_safe(body, target, total_reads, str_bytes_reads, policy)
                    .or_else(|| {
                        write_dominates_and_safe(
                            handler,
                            target,
                            total_reads,
                            str_bytes_reads,
                            policy,
                        )
                    })
            }
            _ => None,
        };
        if nested.is_some() {
            return nested;
        }
    }
    None
}

#[derive(Default)]
struct LocalFuseUsage {
    writes: usize,
    reads: usize,
    str_bytes_reads: usize,
    disqualified: bool,
}

struct LocalFuseScan<'a> {
    policy: &'a LocalFusePolicy,
    usage: HashMap<String, LocalFuseUsage>,
    has_raw: bool,
}

impl LocalUsePolicy for LocalFuseScan<'_> {
    const SHADOW_MODE: ClosureShadowMode = ClosureShadowMode::RespectShadowing;

    fn on_stmt_write(&mut self, name: &str, rhs: &Expr) -> bool {
        let entry = self.usage.entry(name.to_owned()).or_default();
        if (self.policy.peel_rhs)(rhs) {
            entry.writes += 1;
        } else {
            entry.disqualified = true;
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
            self.usage.entry(name.to_owned()).or_default().disqualified = true;
        }
    }

    fn match_expr<'a>(&mut self, expr: &'a Expr, locals: &HashSet<String>) -> LocalUseMatch<'a> {
        if let Some((method, arg)) = (self.policy.read_call)(expr) {
            if locals.contains(arg) {
                let entry = self.usage.entry(arg.to_owned()).or_default();
                entry.reads += 1;
                if method == "str_bytes" {
                    entry.str_bytes_reads += 1;
                }
                return LocalUseMatch::Consumed;
            }
        }
        LocalUseMatch::NoMatch
    }

    fn on_other_use(&mut self, name: &str, _in_closure: bool) {
        self.usage.entry(name.to_owned()).or_default().disqualified = true;
    }

    fn on_raw(&mut self) {
        self.has_raw = true;
    }
}

fn scan_local_fuse_usage(
    stmts: &[Stmt],
    locals: &HashSet<String>,
    policy: &LocalFusePolicy,
) -> HashMap<String, LocalFuseUsage> {
    let mut scan = LocalFuseScan {
        policy,
        usage: HashMap::new(),
        has_raw: false,
    };
    ast_util::scan_local_uses(stmts, locals, &mut scan);
    if scan.has_raw {
        return HashMap::new();
    }
    scan.usage
}

struct LocalFuseRewriter<'a, F> {
    eligible: &'a HashSet<String>,
    rewrite_rhs: fn(&mut Expr),
    rewrite_read: F,
}

impl<F: Fn(&mut Expr, &HashSet<String>) -> bool> VisitMut for LocalFuseRewriter<'_, F> {
    fn visit_stmt_mut(&mut self, stmt: &mut Stmt) {
        match stmt {
            Stmt::ExprStmt(Expr::Assign(lhs, rhs)) if matches!(lhs.as_ref(), Expr::Ident(n) if self.eligible.contains(n)) =>
            {
                self.visit_expr_mut(rhs);
                (self.rewrite_rhs)(rhs);
            }
            Stmt::Let(name, Some(init)) if self.eligible.contains(name) => {
                self.visit_expr_mut(init);
                (self.rewrite_rhs)(init);
            }
            Stmt::Lets(decls) => {
                for (name, init) in decls {
                    if let Some(init) = init {
                        self.visit_expr_mut(init);
                        if self.eligible.contains(name) {
                            (self.rewrite_rhs)(init);
                        }
                    }
                }
            }
            Stmt::FunctionDecl { .. } => {}
            _ => walk_stmt_mut(self, stmt),
        }
    }

    fn visit_expr_mut(&mut self, expr: &mut Expr) {
        if (self.rewrite_read)(expr, self.eligible) || matches!(expr, Expr::Arrow(_, _)) {
            return;
        }
        walk_expr_mut(self, expr);
    }
}

fn rewrite_local_fuse(
    stmts: &mut [Stmt],
    eligible: &HashSet<String>,
    rewrite_rhs: fn(&mut Expr),
    rewrite_read: impl Fn(&mut Expr, &HashSet<String>) -> bool,
) {
    LocalFuseRewriter {
        eligible,
        rewrite_rhs,
        rewrite_read,
    }
    .visit_stmts_mut(stmts);
}

fn peel_bytes_str(expr: &Expr) -> bool {
    seq_tail(expr)
        .is_some_and(|tail| matches!(ast_util::rt_call(tail), Some(("bytes_str", [_, _, _]))))
}

fn rewrite_bytes_str_rhs(expr: &mut Expr) {
    let taken = std::mem::replace(expr, Expr::Undefined);
    let (mut pre, tail) = match taken {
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
/// read of `x` is `__rt.str_bytes(x)` or `__rt.str_len(x)`, rewriting `x` to hold
/// `{ buf: b, off: o, len: l }`, `__rt.str_bytes(x)` to `x`, and `__rt.str_len(x)` to `x.len`.
#[cfg(test)]
pub(in super::super) fn fuse_local_bytes_str(body: &mut [Stmt], locals: &HashSet<String>) {
    fuse_local_bytes_str_with(body, locals, true);
}

pub(in super::super) fn fuse_local_bytes_str_with(
    body: &mut [Stmt],
    locals: &HashSet<String>,
    wrap_byte_slice_ref: bool,
) {
    let policy = LocalFusePolicy {
        peel_rhs: peel_bytes_str,
        read_call: str_view_call_target,
        allow_early_exit: true,
    };
    let usage = scan_local_fuse_usage(body, locals, &policy);
    let eligible: HashSet<String> = usage
        .into_iter()
        .filter(|(name, u)| {
            !u.disqualified
                && u.writes == 1
                && u.reads > 0
                && write_dominates_and_safe(body, name, u.reads, u.str_bytes_reads, &policy)
                    == Some(true)
        })
        .map(|(name, _)| name)
        .collect();
    if !eligible.is_empty() {
        rewrite_local_fuse(body, &eligible, rewrite_bytes_str_rhs, |expr, eligible| {
            let Some((method, arg)) = str_view_call_target(expr) else {
                return false;
            };
            if !eligible.contains(arg) {
                return false;
            }
            let arg = arg.to_owned();
            *expr = if method == "str_bytes" {
                if wrap_byte_slice_ref {
                    jsast::rt_call("byte_slice_ref", vec![Expr::Ident(arg)])
                } else {
                    Expr::Ident(arg)
                }
            } else {
                ptr::slot_len(Expr::Ident(arg))
            };
            true
        });
    }
}

struct BstrInBytesFolder;

impl VisitMut for BstrInBytesFolder {
    fn visit_expr_mut(&mut self, expr: &mut Expr) {
        walk_expr_mut(self, expr);
        let is_bytes_call = rt_unary_call(expr, "str_bytes").is_some()
            || rt_unary_call(expr, "bstr_bytes").is_some();
        if !is_bytes_call {
            return;
        }
        let Expr::Call(_, args) = expr else {
            return;
        };
        let inner = std::mem::replace(&mut args[0], Expr::Undefined);
        match inner {
            Expr::Call(ref c, ref inner_args)
                if inner_args.len() == 1 && ast_util::rt_member(c) == Some("bstr_in") =>
            {
                let mut inner_args = match inner {
                    Expr::Call(_, a) => a,
                    _ => unreachable!(),
                };
                *expr = jsast::rt_call("bstr_utf8_bytes", vec![inner_args.swap_remove(0)]);
            }
            Expr::Seq(mut items) => {
                if let Some(last) = items.pop() {
                    if let Some(arg) = rt_unary_call(&last, "bstr_in").cloned() {
                        items.push(jsast::rt_call("bstr_utf8_bytes", vec![arg]));
                        *expr = jsast::seq(items);
                        return;
                    }
                    items.push(last);
                }
                args[0] = Expr::Seq(items);
            }
            other => {
                args[0] = other;
            }
        }
    }
}

/// Folds nested `__rt.str_bytes(__rt.bstr_in(x))` and `__rt.bstr_bytes(__rt.bstr_in(x))` into
/// `__rt.bstr_utf8_bytes(x)` under `js-str=bytes`, plus constant-buffer `__rt.bstr_of` folding
/// and dead local buffer cleanup on `FunctionDecl`s.
pub(crate) fn fold_bstr_in_bytes_decl(decl: &mut Stmt) {
    match decl {
        Stmt::FunctionDecl { params, body, .. } => {
            fold_bstr_in_bytes_stmts(body);
            let (local_names, _) = ast_util::collect_fn_locals(params, body);
            if fold_const_bstr_of_stmts(body, &local_names) {
                cleanup_dead_local_buffers(body, &local_names);
            }
        }
        Stmt::Block(body) => fold_bstr_in_bytes_stmts(body),
        _ => {}
    }
}

pub(crate) fn fold_bstr_in_bytes_stmts(stmts: &mut [Stmt]) {
    BstrInBytesFolder.visit_stmts_mut(stmts);
}

// ---------------------------------------------------------------------------
// Constant-buffer `__rt.bstr_of` / ASCII `__rt.bytes_str` folding
// ---------------------------------------------------------------------------

const MAX_CONST_BSTR_BUF_LEN: usize = 64;
const MAX_DROPPABLE_ARRAY_LEN: u32 = 65536;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ByteSlot {
    Const(u8),
    Numeric,
    Unknown,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct TrackedByteBuf {
    slots: Vec<ByteSlot>,
    is_typed_array: bool,
}

fn is_numeric_byte_value(expr: &Expr) -> bool {
    if ast_util::exact_f64_lit(expr).is_some() {
        return true;
    }
    match expr {
        Expr::Binary(
            jsast::BinOp::BitAnd
            | jsast::BinOp::BitOr
            | jsast::BinOp::BitXor
            | jsast::BinOp::Shl
            | jsast::BinOp::Shr
            | jsast::BinOp::UShr
            | jsast::BinOp::Sub
            | jsast::BinOp::Mul
            | jsast::BinOp::Div
            | jsast::BinOp::Rem,
            _,
            _,
        ) => true,
        Expr::Call(callee, args) => {
            ast_util::is_pure_math_callee(callee)
                || (args.len() == 1
                    && matches!(callee.as_ref(), Expr::Member(_, m) if m == "charCodeAt"))
        }
        _ => false,
    }
}

fn classify_byte_slot(expr: &Expr, is_typed_array: bool) -> ByteSlot {
    if let Some(b) = ast_util::exact_u8(expr) {
        ByteSlot::Const(b)
    } else if is_typed_array || is_numeric_byte_value(expr) {
        ByteSlot::Numeric
    } else {
        ByteSlot::Unknown
    }
}

fn match_fresh_byte_buf_init(expr: &Expr, local_names: &HashSet<String>) -> Option<TrackedByteBuf> {
    match expr {
        Expr::Call(callee, fill_args) if fill_args.len() == 1 => {
            let Expr::Member(obj, method) = callee.as_ref() else {
                return None;
            };
            if method != "fill" {
                return None;
            }
            let Expr::New(ctor, ctor_args) = obj.as_ref() else {
                return None;
            };
            if ctor_args.len() != 1 {
                return None;
            }
            let Expr::Ident(ctor_name) = ctor.as_ref() else {
                return None;
            };
            let is_ta = ctor_name == "Uint8Array";
            if (!is_ta && ctor_name != "Array") || local_names.contains(ctor_name) {
                return None;
            }
            let len = ast_util::exact_u32(&ctor_args[0])? as usize;
            if len > MAX_CONST_BSTR_BUF_LEN {
                return None;
            }
            let fill_slot = classify_byte_slot(&fill_args[0], is_ta);
            Some(TrackedByteBuf {
                slots: vec![fill_slot; len],
                is_typed_array: is_ta,
            })
        }
        Expr::New(ctor, args) if args.len() == 1 => {
            let Expr::Ident(ctor_name) = ctor.as_ref() else {
                return None;
            };
            if ctor_name != "Uint8Array" || local_names.contains(ctor_name) {
                return None;
            }
            let len = ast_util::exact_u32(&args[0])? as usize;
            if len > MAX_CONST_BSTR_BUF_LEN {
                return None;
            }
            Some(TrackedByteBuf {
                slots: vec![ByteSlot::Const(0); len],
                is_typed_array: true,
            })
        }
        Expr::Array(elems)
            if elems.len() <= MAX_CONST_BSTR_BUF_LEN
                && !elems.iter().any(|e| matches!(e, Expr::Spread(_))) =>
        {
            let slots = elems.iter().map(|e| classify_byte_slot(e, false)).collect();
            Some(TrackedByteBuf {
                slots,
                is_typed_array: false,
            })
        }
        _ => None,
    }
}

fn try_fold_bstr_from_slots(
    method: &str,
    slots: &[ByteSlot],
    off: &Expr,
    len: &Expr,
) -> Option<Expr> {
    if !matches!(method, "bstr_of" | "bytes_str") {
        return None;
    }
    let start = ast_util::exact_u32(off)? as usize;
    let count = ast_util::exact_u32(len)? as usize;
    let end = start.checked_add(count)?;
    if end > slots.len() {
        return None;
    }
    let mut out = String::with_capacity(count);
    for &slot in &slots[start..end] {
        let ByteSlot::Const(b) = slot else {
            return None;
        };
        if method == "bytes_str" && b >= 128 {
            return None;
        }
        out.push(char::from(b));
    }
    Some(jsast::string(out))
}

fn is_pure_discardable_bstr_of(buf: &TrackedByteBuf, off: &Expr, len: &Expr) -> bool {
    let (Some(start), Some(count)) = (ast_util::exact_u32(off), ast_util::exact_u32(len)) else {
        return false;
    };
    let Some(end) = (start as usize).checked_add(count as usize) else {
        return false;
    };
    if end > buf.slots.len() {
        return false;
    }
    buf.is_typed_array
        || buf.slots[start as usize..end]
            .iter()
            .all(|s| matches!(s, ByteSlot::Const(_) | ByteSlot::Numeric))
}

fn try_fold_inline_bstr_call(expr: &Expr, local_names: &HashSet<String>) -> Option<Expr> {
    let (method, args) = ast_util::rt_call(expr)?;
    if !matches!(method, "bstr_of" | "bytes_str") || args.len() != 3 {
        return None;
    }
    let [buf, off, len] = args else {
        return None;
    };
    if ast_util::exact_u32(len) == Some(0)
        && is_strictly_pure_expr(buf)
        && is_strictly_pure_expr(off)
    {
        return Some(jsast::string(""));
    }
    if !is_droppable_for_dce(buf, local_names) {
        return None;
    }
    let tracked = match_fresh_byte_buf_init(buf, local_names)?;
    try_fold_bstr_from_slots(method, &tracked.slots, off, len)
}

fn join_byte_buf_envs(
    a: &HashMap<String, TrackedByteBuf>,
    b: &HashMap<String, TrackedByteBuf>,
) -> HashMap<String, TrackedByteBuf> {
    let mut out = HashMap::new();
    for (k, va) in a {
        if let Some(vb) = b.get(k) {
            if va.slots.len() == vb.slots.len() {
                let slots = va
                    .slots
                    .iter()
                    .zip(vb.slots.iter())
                    .map(|(&sa, &sb)| match (sa, sb) {
                        (ByteSlot::Const(x), ByteSlot::Const(y)) if x == y => ByteSlot::Const(x),
                        (
                            ByteSlot::Const(_) | ByteSlot::Numeric,
                            ByteSlot::Const(_) | ByteSlot::Numeric,
                        ) => ByteSlot::Numeric,
                        _ => ByteSlot::Unknown,
                    })
                    .collect();
                out.insert(
                    k.clone(),
                    TrackedByteBuf {
                        slots,
                        is_typed_array: va.is_typed_array && vb.is_typed_array,
                    },
                );
            }
        }
    }
    out
}

struct ByteBufMutationScan<'a> {
    tracked: &'a HashMap<String, TrackedByteBuf>,
    out: &'a mut HashSet<String>,
}

impl Visit for ByteBufMutationScan<'_> {
    fn visit_stmt(&mut self, stmt: &Stmt) {
        match stmt {
            Stmt::Let(n, _) | Stmt::Const(n, _) => {
                if self.tracked.contains_key(n) {
                    self.out.insert(n.clone());
                }
                walk_stmt(self, stmt);
            }
            Stmt::Lets(decls) => {
                for (n, _) in decls {
                    if self.tracked.contains_key(n) {
                        self.out.insert(n.clone());
                    }
                }
                walk_stmt(self, stmt);
            }
            Stmt::TryCatch { binding, .. } => {
                if self.tracked.contains_key(binding) {
                    self.out.insert(binding.clone());
                }
                walk_stmt(self, stmt);
            }
            Stmt::FunctionDecl { name, .. } => {
                if self.tracked.contains_key(name) {
                    self.out.insert(name.clone());
                }
            }
            _ => walk_stmt(self, stmt),
        }
    }
    fn visit_expr(&mut self, expr: &Expr) {
        match expr {
            Expr::Arrow(..) => {}
            Expr::Assign(lhs, rhs) | Expr::CompoundAssign(_, lhs, rhs) => {
                match lhs.as_ref() {
                    Expr::Ident(n) if self.tracked.contains_key(n) => {
                        self.out.insert(n.clone());
                    }
                    Expr::Index(arr, idx) => {
                        if let Expr::Ident(n) = arr.as_ref() {
                            if self.tracked.contains_key(n) {
                                self.out.insert(n.clone());
                            }
                        } else {
                            self.visit_expr(arr);
                        }
                        self.visit_expr(idx);
                    }
                    Expr::Member(obj, _) => {
                        if let Expr::Ident(n) = obj.as_ref() {
                            if self.tracked.contains_key(n) {
                                self.out.insert(n.clone());
                            }
                        } else {
                            self.visit_expr(obj);
                        }
                    }
                    other => self.visit_expr(other),
                }
                self.visit_expr(rhs);
            }
            Expr::Call(callee, args)
                if args.len() == 3
                    && matches!(ast_util::rt_member(callee), Some("bstr_of" | "bytes_str"))
                    && matches!(&args[0], Expr::Ident(n) if self.tracked.contains_key(n)) =>
            {
                self.visit_expr(&args[1]);
                self.visit_expr(&args[2]);
            }
            Expr::Index(arr, idx) if matches!(arr.as_ref(), Expr::Ident(n) if self.tracked.contains_key(n)) =>
            {
                self.visit_expr(idx);
            }
            Expr::Member(obj, prop)
                if prop == "length"
                    && matches!(obj.as_ref(), Expr::Ident(n) if self.tracked.contains_key(n)) => {}
            Expr::Ident(n) if self.tracked.contains_key(n) => {
                self.out.insert(n.clone());
            }
            _ => walk_expr(self, expr),
        }
    }
}

fn collect_mutated_or_escaped_bufs(
    stmts: &[Stmt],
    tracked: &HashMap<String, TrackedByteBuf>,
    out: &mut HashSet<String>,
) {
    if !tracked.is_empty() {
        ByteBufMutationScan { tracked, out }.visit_stmts(stmts);
    }
}

fn collect_mutated_or_escaped_bufs_expr(
    expr: &Expr,
    tracked: &HashMap<String, TrackedByteBuf>,
    out: &mut HashSet<String>,
) {
    if !tracked.is_empty() {
        ByteBufMutationScan { tracked, out }.visit_expr(expr);
    }
}

fn collect_direct_block_decl_names(stmts: &[Stmt]) -> Vec<String> {
    fn collect_stmt(stmt: &Stmt, out: &mut Vec<String>) {
        match stmt {
            Stmt::Let(n, _) | Stmt::Const(n, _) | Stmt::FunctionDecl { name: n, .. } => {
                out.push(n.clone());
            }
            Stmt::Lets(decls) => {
                for (n, _) in decls {
                    out.push(n.clone());
                }
            }
            Stmt::Labeled(_, inner) => collect_stmt(inner, out),
            _ => {}
        }
    }
    let mut out = Vec::new();
    for stmt in stmts {
        collect_stmt(stmt, &mut out);
    }
    out
}

struct ConstBstrFolder<'a> {
    local_names: &'a HashSet<String>,
    closure_captured: &'a HashSet<String>,
    changed: bool,
}

impl ConstBstrFolder<'_> {
    fn record_buf_assign(
        &mut self,
        name: &str,
        rhs: &mut Expr,
        env: &mut HashMap<String, TrackedByteBuf>,
    ) {
        self.fold_expr(rhs, env);
        if self.local_names.contains(name) && !self.closure_captured.contains(name) {
            if let Some(tracked) = match_fresh_byte_buf_init(rhs, self.local_names) {
                env.insert(name.to_owned(), tracked);
                return;
            }
        }
        env.remove(name);
    }

    fn fold_expr(&mut self, expr: &mut Expr, env: &mut HashMap<String, TrackedByteBuf>) {
        if let Expr::Call(callee, args) = expr {
            if let Some(method @ ("bstr_of" | "bytes_str")) = ast_util::rt_member(callee) {
                if let [Expr::Ident(buf_name), arg1, arg2] = args.as_mut_slice() {
                    if env.contains_key(buf_name.as_str()) {
                        self.fold_expr(arg1, env);
                        self.fold_expr(arg2, env);
                        if let Some(tracked) = env.get(buf_name.as_str()) {
                            if let Some(folded) =
                                try_fold_bstr_from_slots(method, &tracked.slots, arg1, arg2)
                            {
                                *expr = folded;
                                self.changed = true;
                            }
                        }
                        return;
                    }
                }
            }
        }
        match expr {
            Expr::Assign(lhs, rhs) => match lhs.as_mut() {
                Expr::Ident(name) => self.record_buf_assign(name, rhs, env),
                Expr::Index(arr, idx) => {
                    if let Expr::Ident(buf_name) = arr.as_ref() {
                        if env.contains_key(buf_name.as_str()) {
                            self.fold_expr(idx, env);
                            self.fold_expr(rhs, env);
                            if let (Some(k), Some(tracked)) =
                                (ast_util::exact_u32(idx), env.get_mut(buf_name.as_str()))
                            {
                                let k = k as usize;
                                if k < tracked.slots.len() {
                                    tracked.slots[k] =
                                        classify_byte_slot(rhs, tracked.is_typed_array);
                                } else {
                                    env.remove(buf_name.as_str());
                                }
                            } else {
                                env.remove(buf_name.as_str());
                            }
                            return;
                        }
                    }
                    self.fold_expr(arr, env);
                    self.fold_expr(idx, env);
                    self.fold_expr(rhs, env);
                }
                Expr::Member(obj, _) => {
                    let target_buf = match obj.as_ref() {
                        Expr::Ident(n) if env.contains_key(n) => Some(n.clone()),
                        _ => {
                            self.fold_expr(obj, env);
                            None
                        }
                    };
                    self.fold_expr(rhs, env);
                    if let Some(n) = target_buf {
                        env.remove(&n);
                    }
                }
                other => {
                    self.fold_expr(other, env);
                    self.fold_expr(rhs, env);
                }
            },
            Expr::CompoundAssign(_, lhs, rhs) => {
                self.fold_expr(lhs, env);
                self.fold_expr(rhs, env);
                match lhs.as_ref() {
                    Expr::Index(arr, _) => {
                        if let Expr::Ident(n) = arr.as_ref() {
                            env.remove(n.as_str());
                        }
                    }
                    Expr::Member(obj, _) => {
                        if let Expr::Ident(n) = obj.as_ref() {
                            env.remove(n.as_str());
                        }
                    }
                    _ => {}
                }
            }
            Expr::Index(arr, idx) => {
                if matches!(arr.as_ref(), Expr::Ident(n) if env.contains_key(n)) {
                    self.fold_expr(idx, env);
                } else {
                    self.fold_expr(arr, env);
                    self.fold_expr(idx, env);
                }
            }
            Expr::Member(obj, prop) => {
                if !(prop == "length"
                    && matches!(obj.as_ref(), Expr::Ident(n) if env.contains_key(n)))
                {
                    self.fold_expr(obj, env);
                }
            }
            Expr::Ident(name) => {
                env.remove(name);
            }
            Expr::Seq(items) => {
                for item in items {
                    self.fold_expr(item, env);
                }
            }
            Expr::Cond(c, t, e) => {
                self.fold_expr(c, env);
                let mut t_env = env.clone();
                let mut e_env = env.clone();
                self.fold_expr(t, &mut t_env);
                self.fold_expr(e, &mut e_env);
                *env = join_byte_buf_envs(&t_env, &e_env);
            }
            Expr::Binary(jsast::BinOp::And | jsast::BinOp::Or, l, r) => {
                self.fold_expr(l, env);
                let mut r_env = env.clone();
                self.fold_expr(r, &mut r_env);
                *env = join_byte_buf_envs(env, &r_env);
            }
            Expr::Binary(_, l, r) => {
                self.fold_expr(l, env);
                self.fold_expr(r, env);
            }
            Expr::Unary(_, inner) | Expr::Spread(inner) => self.fold_expr(inner, env),
            Expr::Call(callee, args) | Expr::New(callee, args) => {
                self.fold_expr(callee, env);
                for arg in args {
                    self.fold_expr(arg, env);
                }
                if let Some(folded) = try_fold_inline_bstr_call(expr, self.local_names) {
                    *expr = folded;
                    self.changed = true;
                }
            }
            Expr::Array(items) => {
                for item in items {
                    self.fold_expr(item, env);
                }
            }
            Expr::Object(entries) => {
                for (_, val) in entries {
                    self.fold_expr(val, env);
                }
            }
            Expr::Arrow(..) => {}
            Expr::Num(_)
            | Expr::RawNum(_)
            | Expr::BigInt(_)
            | Expr::Str(_)
            | Expr::Bool(_)
            | Expr::Undefined
            | Expr::Null
            | Expr::Raw(_) => {}
        }
    }

    fn fold_scoped_block(
        &mut self,
        stmts: &mut Vec<Stmt>,
        env: &mut HashMap<String, TrackedByteBuf>,
    ) {
        let block_decls = collect_direct_block_decl_names(stmts);
        if block_decls.is_empty() {
            self.fold_stmts(stmts, env);
            return;
        }
        let saved: Vec<(String, Option<TrackedByteBuf>)> = block_decls
            .into_iter()
            .map(|n| {
                let prev = env.remove(&n);
                (n, prev)
            })
            .collect();
        self.fold_stmts(stmts, env);
        for (name, prev) in saved {
            if let Some(buf) = prev {
                env.insert(name, buf);
            } else {
                env.remove(&name);
            }
        }
    }

    fn fold_stmts(&mut self, stmts: &mut Vec<Stmt>, env: &mut HashMap<String, TrackedByteBuf>) {
        let mut i = 0usize;
        while i < stmts.len() {
            // Drop bare discarded `__rt.bstr_of(buf, off, len);` when `buf` is a known fresh
            // local byte buffer with valid in-bounds constant `off`/`len` and non-throwing slots.
            if let Stmt::ExprStmt(expr) = &stmts[i] {
                if let Some(("bstr_of", [Expr::Ident(buf_name), off, len])) =
                    ast_util::rt_call(expr)
                {
                    if let Some(tracked) = env.get(buf_name) {
                        if is_pure_discardable_bstr_of(tracked, off, len) {
                            stmts.remove(i);
                            self.changed = true;
                            continue;
                        }
                    }
                }
            }
            match &mut stmts[i] {
                Stmt::ExprStmt(e) => self.fold_expr(e, env),
                Stmt::Let(name, Some(init)) => self.record_buf_assign(name, init, env),
                Stmt::Let(name, None) => {
                    env.remove(name.as_str());
                }
                Stmt::Lets(decls) => {
                    for (name, init) in decls {
                        if let Some(init) = init {
                            self.record_buf_assign(name, init, env);
                        } else {
                            env.remove(name.as_str());
                        }
                    }
                }
                Stmt::Const(name, init) => {
                    self.fold_expr(init, env);
                    env.remove(name);
                }
                Stmt::Return(Some(e)) | Stmt::Throw(e) => {
                    self.fold_expr(e, env);
                    env.clear();
                }
                Stmt::Return(None) | Stmt::Break(_) | Stmt::Continue(_) => {
                    env.clear();
                }
                Stmt::If(cond, then_b, else_b) => {
                    self.fold_expr(cond, env);
                    let mut then_env = env.clone();
                    self.fold_scoped_block(then_b, &mut then_env);
                    if let Some(eb) = else_b {
                        let mut else_env = env.clone();
                        self.fold_scoped_block(eb, &mut else_env);
                        *env = match (
                            ast_util::stmts_definitely_exit(then_b),
                            ast_util::stmts_definitely_exit(eb),
                        ) {
                            (true, false) => else_env,
                            (false, true) => then_env,
                            (true, true) => HashMap::new(),
                            (false, false) => join_byte_buf_envs(&then_env, &else_env),
                        };
                    } else if !ast_util::stmts_definitely_exit(then_b) {
                        *env = join_byte_buf_envs(env, &then_env);
                    }
                }
                Stmt::Block(b) => self.fold_scoped_block(b, env),
                Stmt::Labeled(_, inner) => {
                    let mut invalidated = HashSet::new();
                    collect_mutated_or_escaped_bufs(
                        std::slice::from_ref(inner.as_ref()),
                        env,
                        &mut invalidated,
                    );
                    let mut inner_env = env.clone();
                    let mut tmp = vec![std::mem::replace(inner.as_mut(), Stmt::Block(Vec::new()))];
                    self.fold_stmts(&mut tmp, &mut inner_env);
                    **inner = tmp.pop().unwrap_or_else(|| Stmt::Block(Vec::new()));
                    for name in invalidated {
                        env.remove(&name);
                    }
                }
                Stmt::LoopForever(_, b) => {
                    let mut invalidated = HashSet::new();
                    collect_mutated_or_escaped_bufs(b, env, &mut invalidated);
                    for name in invalidated {
                        env.remove(&name);
                    }
                    let mut loop_env = env.clone();
                    self.fold_scoped_block(b, &mut loop_env);
                }
                Stmt::While(cond, b) => {
                    let mut invalidated = HashSet::new();
                    collect_mutated_or_escaped_bufs_expr(cond, env, &mut invalidated);
                    collect_mutated_or_escaped_bufs(b, env, &mut invalidated);
                    for name in invalidated {
                        env.remove(&name);
                    }
                    let mut loop_env = env.clone();
                    self.fold_expr(cond, &mut loop_env);
                    self.fold_scoped_block(b, &mut loop_env);
                }
                Stmt::Switch(disc, cases) => {
                    self.fold_expr(disc, env);
                    let mut invalidated = HashSet::new();
                    for case in cases.iter() {
                        for test in &case.tests {
                            collect_mutated_or_escaped_bufs_expr(test, env, &mut invalidated);
                        }
                        collect_mutated_or_escaped_bufs(&case.body, env, &mut invalidated);
                    }
                    for name in invalidated {
                        env.remove(&name);
                    }
                    for case in cases.iter_mut() {
                        let mut case_env = env.clone();
                        self.fold_stmts(&mut case.body, &mut case_env);
                    }
                }
                Stmt::TryCatch { body, handler, .. } => {
                    let mut invalidated = HashSet::new();
                    collect_mutated_or_escaped_bufs(body, env, &mut invalidated);
                    collect_mutated_or_escaped_bufs(handler, env, &mut invalidated);
                    let mut body_env = env.clone();
                    self.fold_scoped_block(body, &mut body_env);
                    let mut handler_env = HashMap::new();
                    self.fold_scoped_block(handler, &mut handler_env);
                    for name in invalidated {
                        env.remove(&name);
                    }
                }
                Stmt::FunctionDecl { .. }
                | Stmt::Import { .. }
                | Stmt::Comment(_)
                | Stmt::Raw(_)
                | Stmt::Loc(_) => {}
            }
            i += 1;
        }
    }
}

/// Folds constant-buffer `__rt.bstr_of(buf, off, len)` (bytes `0..=255` -> Latin-1 byte string)
/// and ASCII `__rt.bytes_str(buf, off, len)` (bytes `0..=127`) on fresh unaliased local byte
/// buffers (`new Array(N).fill(b)`, `new Uint8Array(N)`, or array literals updated via constant
/// `buf[k] = byte` stores), and drops bare discarded `__rt.bstr_of(buf, off, len);` statements
/// when `buf` is a known fresh local byte buffer.
pub(in super::super) fn fold_const_bstr_of_stmts(
    body: &mut Vec<Stmt>,
    local_names: &HashSet<String>,
) -> bool {
    let has_bstr_call = ast_util::any_local_expr_in_stmts(body, |e| {
        matches!(
            ast_util::rt_call(e),
            Some(("bstr_of" | "bytes_str", [_, _, _]))
        )
    });
    if !has_bstr_call {
        return false;
    }
    let has_raw = ast_util::any_local_stmt(body, |s| matches!(s, Stmt::Raw(_)))
        || ast_util::any_local_expr_in_stmts(body, |e| matches!(e, Expr::Raw(_)));
    if has_raw {
        return false;
    }
    let closure_captured =
        ast_util::collect_closure_captured(body, local_names, ClosureShadowMode::Conservative);
    let mut folder = ConstBstrFolder {
        local_names,
        closure_captured: &closure_captured,
        changed: false,
    };
    let mut env = HashMap::new();
    folder.fold_stmts(body, &mut env);
    folder.changed
}

fn peel_bstr_in(expr: &Expr) -> bool {
    seq_tail(expr).is_some_and(|tail| rt_unary_call(tail, "bstr_in").is_some())
}

fn unwrap_bstr_in_rhs(expr: &mut Expr) {
    let taken = std::mem::replace(expr, Expr::Undefined);
    let (mut pre, tail) = match taken {
        Expr::Seq(mut items) if !items.is_empty() => {
            let tail = items.pop().expect("non-empty seq");
            (items, tail)
        }
        other => (Vec::new(), other),
    };
    let unwrapped = match tail {
        Expr::Call(c, mut args)
            if args.len() == 1 && ast_util::rt_member(&c) == Some("bstr_in") =>
        {
            args.swap_remove(0)
        }
        other => other,
    };
    *expr = if pre.is_empty() {
        unwrapped
    } else {
        pre.push(unwrapped);
        jsast::seq(pre)
    };
}

/// Fuses single-write `x = __rt.bstr_in(host)` whose sole read in the body is `__rt.str_bytes(x)`
/// into `x = host; ... __rt.bstr_utf8_bytes(x)` only when the write dominates the read with no
/// intervening side effects, branches, or early exits so `__rt.bstr_in`'s `TypeError` check runs at
/// the same observable point via `__rt.bstr_utf8_bytes`.
pub(super) fn fuse_local_bstr_in_bytes(body: &mut [Stmt], locals: &HashSet<String>) {
    let policy = LocalFusePolicy {
        peel_rhs: peel_bstr_in,
        read_call: str_bytes_call_target,
        allow_early_exit: false,
    };
    let usage = scan_local_fuse_usage(body, locals, &policy);
    let eligible: HashSet<String> = usage
        .into_iter()
        .filter(|(name, u)| {
            !u.disqualified
                && u.writes == 1
                && u.reads == 1
                && write_dominates_and_safe(body, name, u.reads, u.reads, &policy) == Some(true)
        })
        .map(|(name, _)| name)
        .collect();
    if !eligible.is_empty() {
        rewrite_local_fuse(body, &eligible, unwrap_bstr_in_rhs, |expr, eligible| {
            let Some(Expr::Ident(arg)) = rt_unary_call(expr, "str_bytes") else {
                return false;
            };
            if !eligible.contains(arg) {
                return false;
            }
            *expr = jsast::rt_call("bstr_utf8_bytes", vec![Expr::Ident(arg.clone())]);
            true
        });
    }
}

/// Whether `expr` is strictly side-effect-free and cannot throw even on `null`/`undefined`
/// (unlike property/index access), so a bare expression statement `expr;` can be dropped safely.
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
        Expr::Binary(_, lhs, rhs) => is_strictly_pure_expr(lhs) && is_strictly_pure_expr(rhs),
        Expr::Cond(c, t, e) => {
            is_strictly_pure_expr(c) && is_strictly_pure_expr(t) && is_strictly_pure_expr(e)
        }
        Expr::Array(items) | Expr::Seq(items) => items.iter().all(is_strictly_pure_expr),
        Expr::Object(entries) => entries.iter().all(|(_, v)| is_strictly_pure_expr(v)),
        Expr::Member(..)
        | Expr::Index(..)
        | Expr::Call(..)
        | Expr::New(..)
        | Expr::Assign(..)
        | Expr::CompoundAssign(..)
        | Expr::Spread(..)
        | Expr::Raw(_) => false,
    }
}

/// Classifies a fresh, non-throwing local array/TypedArray constructor initializer:
/// `new Array(N).fill(prim)`, `new Array(N)`, `new <TypedArray>(N)`,
/// `new <TypedArray>(N).fill(num)`, or a pure array literal `[e0, ...]`.
/// Returns `Some(is_typed_array)` when recognized.
fn match_droppable_array_alloc(expr: &Expr, locals: &HashSet<String>) -> Option<bool> {
    match expr {
        Expr::Array(items) if items.iter().all(is_strictly_pure_expr) => Some(false),
        Expr::New(ctor, args) if args.len() == 1 => {
            let Expr::Ident(ctor_name) = ctor.as_ref() else {
                return None;
            };
            if locals.contains(ctor_name) {
                return None;
            }
            let len = ast_util::exact_u32(&args[0])?;
            if len > MAX_DROPPABLE_ARRAY_LEN {
                return None;
            }
            if ctor_name == "Array" {
                Some(false)
            } else if ast_util::TA_CTORS.contains(&ctor_name.as_str()) {
                Some(true)
            } else {
                None
            }
        }
        Expr::Call(callee, fill_args) if fill_args.len() == 1 => {
            let Expr::Member(obj, method) = callee.as_ref() else {
                return None;
            };
            if method != "fill" {
                return None;
            }
            let is_ta = match_droppable_array_alloc(obj, locals)?;
            let fill_ok = if is_ta {
                ast_util::exact_f64_lit(&fill_args[0]).is_some()
            } else {
                is_strictly_pure_expr(&fill_args[0])
            };
            fill_ok.then_some(is_ta)
        }
        _ => None,
    }
}

/// Extends [`is_strictly_pure_expr`] with pure fresh array/TypedArray allocations
/// (`new Array(N).fill(prim)`, `new Uint8Array(N)`, `[]`) and zero-length pure `__rt.bstr_of` /
/// `__rt.bytes_str` calls so dead statements and RHS values can be deleted completely.
fn is_droppable_for_dce(expr: &Expr, locals: &HashSet<String>) -> bool {
    if is_strictly_pure_expr(expr) || match_droppable_array_alloc(expr, locals).is_some() {
        return true;
    }
    match expr {
        Expr::Call(..) => {
            matches!(
                ast_util::rt_call(expr),
                Some(("bstr_of" | "bytes_str", [buf, off, len]))
                    if ast_util::exact_u32(len) == Some(0)
                        && is_strictly_pure_expr(buf)
                        && is_strictly_pure_expr(off)
            )
        }
        Expr::Array(items) | Expr::Seq(items) => {
            items.iter().all(|it| is_droppable_for_dce(it, locals))
        }
        Expr::Object(entries) => entries.iter().all(|(_, v)| is_droppable_for_dce(v, locals)),
        _ => false,
    }
}

#[derive(Default)]
struct DeadWriteOnlyArrayInfo {
    has_init: bool,
    is_typed_array: bool,
    elem_writes: usize,
    let_uninit_decls: usize,
    disqualified: bool,
}

struct DeadWriteOnlyArrayScan<'a> {
    locals: &'a HashSet<String>,
    info: HashMap<String, DeadWriteOnlyArrayInfo>,
    has_raw: bool,
}

impl LocalUsePolicy for DeadWriteOnlyArrayScan<'_> {
    fn on_stmt_write(&mut self, name: &str, rhs: &Expr) -> bool {
        let entry = self.info.entry(name.to_owned()).or_default();
        if let Some(is_ta) = match_droppable_array_alloc(rhs, self.locals) {
            entry.has_init = true;
            entry.is_typed_array |= is_ta;
        } else {
            entry.disqualified = true;
        }
        true
    }

    fn on_decl_binding(&mut self, name: &str, kind: LocalWrite<'_>, in_closure: bool) {
        let entry = self.info.entry(name.to_owned()).or_default();
        if !in_closure && matches!(kind, LocalWrite::LetUninit) {
            entry.let_uninit_decls += 1;
            if entry.let_uninit_decls > 1 {
                entry.disqualified = true;
            }
        } else {
            entry.disqualified = true;
        }
    }

    fn match_assign_lhs<'a>(
        &mut self,
        lhs: &'a Expr,
        locals: &HashSet<String>,
    ) -> LocalUseMatch<'a> {
        if let Expr::Index(arr, idx) = lhs {
            if let Expr::Ident(name) = arr.as_ref() {
                if locals.contains(name)
                    && ast_util::exact_u32(idx).is_some_and(|k| k <= MAX_DROPPABLE_ARRAY_LEN)
                {
                    self.info.entry(name.clone()).or_default().elem_writes += 1;
                    return LocalUseMatch::Consumed;
                }
            }
        }
        LocalUseMatch::NoMatch
    }

    fn on_other_use(&mut self, name: &str, _in_closure: bool) {
        self.info.entry(name.to_owned()).or_default().disqualified = true;
    }

    fn on_raw(&mut self) {
        self.has_raw = true;
    }
}

fn check_dead_array_subexpr(
    expr: &Expr,
    candidates: &HashMap<String, bool>,
    disqualified: &mut HashSet<String>,
) {
    struct SubexprDisqualifier<'a> {
        candidates: &'a HashMap<String, bool>,
        disqualified: &'a mut HashSet<String>,
    }
    impl Visit for SubexprDisqualifier<'_> {
        fn visit_expr(&mut self, expr: &Expr) {
            if let Expr::Ident(name) = expr {
                if self.candidates.contains_key(name) {
                    self.disqualified.insert(name.clone());
                }
            } else {
                walk_expr(self, expr);
            }
        }
    }
    SubexprDisqualifier {
        candidates,
        disqualified,
    }
    .visit_expr(expr);
}

fn check_dead_array_stmt_expr(
    expr: &Expr,
    candidates: &HashMap<String, bool>,
    initialized: &mut HashSet<String>,
    disqualified: &mut HashSet<String>,
) {
    match expr {
        Expr::Assign(lhs, rhs) => match lhs.as_ref() {
            Expr::Ident(name) if candidates.contains_key(name) => {
                check_dead_array_subexpr(rhs, candidates, disqualified);
                initialized.insert(name.clone());
            }
            Expr::Index(arr, idx) => {
                if let Expr::Ident(name) = arr.as_ref() {
                    if let Some(&is_ta) = candidates.get(name) {
                        if !initialized.contains(name)
                            || (is_ta && ast_util::exact_f64_lit(rhs).is_none())
                        {
                            disqualified.insert(name.clone());
                        }
                    }
                } else {
                    check_dead_array_subexpr(arr, candidates, disqualified);
                }
                check_dead_array_subexpr(idx, candidates, disqualified);
                check_dead_array_subexpr(rhs, candidates, disqualified);
            }
            other => {
                check_dead_array_subexpr(other, candidates, disqualified);
                check_dead_array_subexpr(rhs, candidates, disqualified);
            }
        },
        Expr::Seq(items) => {
            for item in items {
                check_dead_array_stmt_expr(item, candidates, initialized, disqualified);
            }
        }
        other => check_dead_array_subexpr(other, candidates, disqualified),
    }
}

fn check_dead_array_dominance_stmts(
    stmts: &[Stmt],
    is_top_level: bool,
    candidates: &HashMap<String, bool>,
    initialized: &mut HashSet<String>,
    top_decl_seen: &mut HashSet<String>,
    disqualified: &mut HashSet<String>,
) {
    for stmt in stmts {
        match stmt {
            Stmt::ExprStmt(e) => {
                check_dead_array_stmt_expr(e, candidates, initialized, disqualified);
            }
            Stmt::Return(Some(e)) | Stmt::Throw(e) => {
                check_dead_array_subexpr(e, candidates, disqualified);
            }
            Stmt::Let(name, init) => {
                if let Some(init) = init {
                    check_dead_array_subexpr(init, candidates, disqualified);
                }
                if candidates.contains_key(name) {
                    if !is_top_level || !top_decl_seen.insert(name.clone()) {
                        disqualified.insert(name.clone());
                    } else if init.is_some() {
                        initialized.insert(name.clone());
                    }
                }
            }
            Stmt::Lets(decls) => {
                for (name, init) in decls {
                    if let Some(init) = init {
                        check_dead_array_subexpr(init, candidates, disqualified);
                    }
                    if candidates.contains_key(name) {
                        if !is_top_level || !top_decl_seen.insert(name.clone()) {
                            disqualified.insert(name.clone());
                        } else if init.is_some() {
                            initialized.insert(name.clone());
                        }
                    }
                }
            }
            Stmt::Const(name, init) => {
                check_dead_array_subexpr(init, candidates, disqualified);
                if candidates.contains_key(name) {
                    disqualified.insert(name.clone());
                }
            }
            Stmt::FunctionDecl { name, .. } => {
                if candidates.contains_key(name) {
                    disqualified.insert(name.clone());
                }
            }
            Stmt::If(cond, then_b, else_b) => {
                check_dead_array_subexpr(cond, candidates, disqualified);
                let mut t_init = initialized.clone();
                check_dead_array_dominance_stmts(
                    then_b,
                    false,
                    candidates,
                    &mut t_init,
                    top_decl_seen,
                    disqualified,
                );
                if let Some(eb) = else_b {
                    let mut e_init = initialized.clone();
                    check_dead_array_dominance_stmts(
                        eb,
                        false,
                        candidates,
                        &mut e_init,
                        top_decl_seen,
                        disqualified,
                    );
                    *initialized = match (
                        ast_util::stmts_definitely_exit(then_b),
                        ast_util::stmts_definitely_exit(eb),
                    ) {
                        (true, false) => e_init,
                        (false, true) => t_init,
                        (true, true) => initialized.clone(),
                        (false, false) => t_init.intersection(&e_init).cloned().collect(),
                    };
                }
            }
            Stmt::Block(b) => {
                check_dead_array_dominance_stmts(
                    b,
                    false,
                    candidates,
                    initialized,
                    top_decl_seen,
                    disqualified,
                );
            }
            Stmt::Labeled(_, inner) => {
                let mut sub = initialized.clone();
                check_dead_array_dominance_stmts(
                    std::slice::from_ref(inner.as_ref()),
                    false,
                    candidates,
                    &mut sub,
                    top_decl_seen,
                    disqualified,
                );
            }
            Stmt::LoopForever(_, b) => {
                let mut sub = initialized.clone();
                check_dead_array_dominance_stmts(
                    b,
                    false,
                    candidates,
                    &mut sub,
                    top_decl_seen,
                    disqualified,
                );
            }
            Stmt::While(cond, b) => {
                check_dead_array_subexpr(cond, candidates, disqualified);
                let mut sub = initialized.clone();
                check_dead_array_dominance_stmts(
                    b,
                    false,
                    candidates,
                    &mut sub,
                    top_decl_seen,
                    disqualified,
                );
            }
            Stmt::Switch(disc, cases) => {
                check_dead_array_subexpr(disc, candidates, disqualified);
                for case in cases {
                    for test in &case.tests {
                        check_dead_array_subexpr(test, candidates, disqualified);
                    }
                    let mut sub = initialized.clone();
                    check_dead_array_dominance_stmts(
                        &case.body,
                        false,
                        candidates,
                        &mut sub,
                        top_decl_seen,
                        disqualified,
                    );
                }
            }
            Stmt::TryCatch { body, handler, .. } => {
                let mut b_init = initialized.clone();
                check_dead_array_dominance_stmts(
                    body,
                    false,
                    candidates,
                    &mut b_init,
                    top_decl_seen,
                    disqualified,
                );
                let mut h_init = initialized.clone();
                check_dead_array_dominance_stmts(
                    handler,
                    false,
                    candidates,
                    &mut h_init,
                    top_decl_seen,
                    disqualified,
                );
            }
            _ => {}
        }
    }
}

fn strip_dead_array_expr(
    expr: Expr,
    dead_arrays: &HashSet<String>,
    locals: &HashSet<String>,
    changed: &mut bool,
) -> Option<Expr> {
    match expr {
        Expr::Assign(lhs, rhs) => match lhs.as_ref() {
            Expr::Ident(name) if dead_arrays.contains(name) => {
                *changed = true;
                (!is_droppable_for_dce(&rhs, locals)).then_some(*rhs)
            }
            Expr::Index(arr, _) if matches!(arr.as_ref(), Expr::Ident(name) if dead_arrays.contains(name)) =>
            {
                *changed = true;
                (!is_droppable_for_dce(&rhs, locals)).then_some(*rhs)
            }
            _ => Some(Expr::Assign(lhs, rhs)),
        },
        Expr::Seq(items) => {
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                if let Some(kept) = strip_dead_array_expr(item, dead_arrays, locals, changed) {
                    out.push(kept);
                }
            }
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

fn remove_dead_array_writes_stmts(
    body: &mut Vec<Stmt>,
    dead_arrays: &HashSet<String>,
    locals: &HashSet<String>,
) -> bool {
    let mut changed = false;
    let mut kept = Vec::with_capacity(body.len());
    for mut stmt in std::mem::take(body) {
        match &mut stmt {
            Stmt::Let(name, init) if dead_arrays.contains(name) && init.is_some() => {
                *init = None;
                changed = true;
            }
            Stmt::Lets(decls) => {
                for (name, init) in decls {
                    if dead_arrays.contains(name) && init.is_some() {
                        *init = None;
                        changed = true;
                    }
                }
            }
            Stmt::If(_, then_b, else_b) => {
                changed |= remove_dead_array_writes_stmts(then_b, dead_arrays, locals);
                if let Some(eb) = else_b {
                    changed |= remove_dead_array_writes_stmts(eb, dead_arrays, locals);
                }
            }
            Stmt::Switch(_, cases) => {
                for case in cases {
                    changed |= remove_dead_array_writes_stmts(&mut case.body, dead_arrays, locals);
                }
            }
            Stmt::Labeled(_, inner) => {
                let mut tmp = vec![std::mem::replace(inner.as_mut(), Stmt::Block(Vec::new()))];
                changed |= remove_dead_array_writes_stmts(&mut tmp, dead_arrays, locals);
                **inner = tmp.pop().unwrap_or_else(|| Stmt::Block(Vec::new()));
            }
            Stmt::LoopForever(_, inner) | Stmt::While(_, inner) | Stmt::Block(inner) => {
                changed |= remove_dead_array_writes_stmts(inner, dead_arrays, locals);
            }
            Stmt::TryCatch { body, handler, .. } => {
                changed |= remove_dead_array_writes_stmts(body, dead_arrays, locals);
                changed |= remove_dead_array_writes_stmts(handler, dead_arrays, locals);
            }
            _ => {}
        }
        let replacement = match stmt {
            Stmt::ExprStmt(expr) => {
                strip_dead_array_expr(expr, dead_arrays, locals, &mut changed).map(Stmt::ExprStmt)
            }
            other => Some(other),
        };
        if let Some(stmt) = replacement {
            kept.push(stmt);
        }
    }
    *body = kept;
    changed
}

/// Eliminates write-only non-escaping fresh local arrays (`buf = new Array(N).fill(0); buf[0] = c0;`)
/// whose local variable has zero reads anywhere in the function and whose element stores are
/// dominated by a fresh array initializer, plus bare droppable allocation statements such as
/// `new Array(4).fill(0);` and `new Uint8Array(4);`.
pub(in super::super) fn cleanup_dead_local_buffers(
    body: &mut Vec<Stmt>,
    locals: &HashSet<String>,
) -> bool {
    let mut scan = DeadWriteOnlyArrayScan {
        locals,
        info: HashMap::new(),
        has_raw: false,
    };
    ast_util::scan_local_uses(body, locals, &mut scan);
    if scan.has_raw {
        return false;
    }
    let candidates: HashMap<String, bool> = scan
        .info
        .into_iter()
        .filter(|(_, info)| !info.disqualified && info.has_init && info.elem_writes > 0)
        .map(|(name, info)| (name, info.is_typed_array))
        .collect();
    let dead_arrays: HashSet<String> = if candidates.is_empty() {
        HashSet::new()
    } else {
        let mut initialized = HashSet::new();
        let mut top_decl_seen = HashSet::new();
        let mut disqualified = HashSet::new();
        check_dead_array_dominance_stmts(
            body,
            true,
            &candidates,
            &mut initialized,
            &mut top_decl_seen,
            &mut disqualified,
        );
        candidates
            .into_keys()
            .filter(|name| !disqualified.contains(name))
            .collect()
    };
    remove_dead_array_writes_stmts(body, &dead_arrays, locals)
}

fn count_expr_writes(expr: &Expr, writes: &mut HashMap<String, usize>) {
    match expr {
        Expr::Assign(target, _) => {
            if let Expr::Ident(name) = target.as_ref() {
                *writes.entry(name.clone()).or_default() += 1;
            }
        }
        Expr::Seq(items) => {
            for item in items {
                count_expr_writes(item, writes);
            }
        }
        _ => {}
    }
}

fn count_simple_writes(body: &[Stmt], writes: &mut HashMap<String, usize>) {
    for stmt in body {
        match stmt {
            Stmt::ExprStmt(expr) => count_expr_writes(expr, writes),
            Stmt::If(_, then, els) => {
                count_simple_writes(then, writes);
                if let Some(els) = els {
                    count_simple_writes(els, writes);
                }
            }
            Stmt::Switch(_, cases) => {
                for case in cases {
                    count_simple_writes(&case.body, writes);
                }
            }
            Stmt::Labeled(_, inner) => count_simple_writes(std::slice::from_ref(inner), writes),
            Stmt::LoopForever(_, inner) | Stmt::While(_, inner) | Stmt::Block(inner) => {
                count_simple_writes(inner, writes);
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
        Expr::Assign(target, value) if matches!(target.as_ref(), Expr::Ident(name) if unread.contains(name)) =>
        {
            *changed = true;
            (!(jsast::is_droppable(&value) || is_droppable_for_dce(&value, locals)))
                .then_some(*value)
        }
        Expr::Seq(items) => {
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                if let Some(kept) = strip_unread_expr(item, unread, locals, changed) {
                    out.push(kept);
                }
            }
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
            Stmt::If(_, then, els) => {
                changed |= remove_unread_writes(then, unread, locals);
                if let Some(els) = els {
                    changed |= remove_unread_writes(els, unread, locals);
                }
            }
            Stmt::Switch(_, cases) => {
                for case in cases {
                    changed |= remove_unread_writes(&mut case.body, unread, locals);
                }
            }
            Stmt::Labeled(_, inner) => {
                if let Stmt::Block(body) = inner.as_mut() {
                    changed |= remove_unread_writes(body, unread, locals);
                }
            }
            Stmt::LoopForever(_, inner) | Stmt::While(_, inner) | Stmt::Block(inner) => {
                changed |= remove_unread_writes(inner, unread, locals);
            }
            Stmt::TryCatch { body, handler, .. } => {
                changed |= remove_unread_writes(body, unread, locals);
                changed |= remove_unread_writes(handler, unread, locals);
            }
            _ => {}
        }
        let replacement = match stmt {
            Stmt::ExprStmt(expr) => {
                strip_unread_expr(expr, unread, locals, &mut changed).map(Stmt::ExprStmt)
            }
            other => Some(other),
        };
        if let Some(stmt) = replacement {
            kept.push(stmt);
        }
    }
    *body = kept;
    changed
}

/// Removes assignments to compiler locals that no expression ever reads, write-only fresh local
/// array buffers (`buf = new Array(N).fill(0); buf[0] = c0;`), plus strictly-pure / droppable
/// bare expression statements (such as dead `select_unpredictable` ternaries `cond ? a : b;` or
/// `new Array(4).fill(0);`). JIR values are SSA, but range/projection cleanup and lowered hints
/// can leave pure expressions behind after the last JIR DCE run. At this point the structured
/// JavaScript is authoritative, so a function-wide zero-read test is both smaller and more exact
/// than trying to predict the structurizer's final spelling.
pub(super) fn eliminate_dead_local_writes(body: &mut Vec<Stmt>, locals: &HashSet<String>) {
    loop {
        let mentions = ast_util::tally_ident_mentions(body);
        let mut writes: HashMap<String, usize> = HashMap::new();
        count_simple_writes(body, &mut writes);
        let unread: HashSet<String> = writes
            .iter()
            .filter(|(name, count)| {
                locals.contains(*name) && mentions.get(*name).copied().unwrap_or(0) == **count
            })
            .map(|(name, _)| name.clone())
            .collect();
        let mut changed = remove_unread_writes(body, &unread, locals);
        changed |= cleanup_dead_local_buffers(body, locals);
        if !changed {
            return;
        }
    }
}

fn is_rt_box_call(expr: &Expr) -> bool {
    ast_util::rt_call(expr).is_some_and(|(m, args)| m == "box" && args.len() == 1)
}

fn is_slot_deref_of(expr: &Expr, tmp: &str) -> bool {
    let Expr::Index(buf, off) = expr else {
        return false;
    };
    ast_util::ident_member(buf, rcgjs_object::ptr::BUF) == Some(tmp)
        && ast_util::ident_member(off, rcgjs_object::ptr::OFF) == Some(tmp)
}

struct EphemeralBoxCollapser<'a> {
    locals: &'a HashSet<String>,
    mentions: &'a HashMap<String, usize>,
}

impl VisitMut for EphemeralBoxCollapser<'_> {
    fn visit_stmt_mut(&mut self, stmt: &mut Stmt) {
        if matches!(stmt, Stmt::FunctionDecl { .. }) {
            return;
        }
        walk_stmt_mut(self, stmt);
    }

    fn visit_expr_mut(&mut self, expr: &mut Expr) {
        walk_expr_mut(self, expr);
        if let Expr::Seq(items) = expr {
            if items.len() >= 2 {
                let n = items.len();
                let can_collapse = match (&items[n - 2], &items[n - 1]) {
                    (Expr::Assign(lhs, rhs), tail) => matches!(
                        lhs.as_ref(),
                        Expr::Ident(tmp)
                            if self.locals.contains(tmp)
                                && self.mentions.get(tmp).copied() == Some(3)
                                && is_rt_box_call(rhs)
                                && is_slot_deref_of(tail, tmp)
                    ),
                    _ => false,
                };
                if can_collapse {
                    items.pop();
                    let assign = items.pop().expect("assign");
                    if let Expr::Assign(_, rhs) = assign {
                        if let Expr::Call(_, mut args) = *rhs {
                            let inner = args.pop().expect("1 arg");
                            items.push(inner);
                        }
                    }
                    if items.len() == 1 {
                        *expr = items.pop().expect("single");
                    }
                }
            }
        }
    }
}

/// Collapses ephemeral `(tmp = __rt.box(inner), tmp.buf[tmp.off])` expressions into `inner` when
/// `tmp` is an uninitialized compiler temporary used nowhere else in the function body.
pub(super) fn collapse_ephemeral_rt_box_deref(body: &mut [Stmt], locals: &HashSet<String>) {
    let mentions = ast_util::tally_ident_mentions(body);
    EphemeralBoxCollapser {
        locals,
        mentions: &mentions,
    }
    .visit_stmts_mut(body);
}

fn is_single_slot_array_init(expr: &Expr) -> bool {
    matches!(
        expr,
        Expr::Array(items)
            if items.is_empty() || (items.len() == 1 && !matches!(items[0], Expr::Spread(_)))
    )
}

#[derive(Default)]
struct SingleSlotArrayScan {
    disqualified: HashSet<String>,
    slot_uses: HashSet<String>,
    init_writes: HashMap<String, usize>,
    has_raw: bool,
}

impl LocalUsePolicy for SingleSlotArrayScan {
    fn on_stmt_write(&mut self, name: &str, rhs: &Expr) -> bool {
        if is_single_slot_array_init(rhs) {
            *self.init_writes.entry(name.to_owned()).or_default() += 1;
        } else {
            self.disqualified.insert(name.to_owned());
        }
        true
    }

    fn on_decl_binding(&mut self, name: &str, _kind: LocalWrite<'_>, _in_closure: bool) {
        self.disqualified.insert(name.to_owned());
    }

    fn match_expr<'a>(&mut self, expr: &'a Expr, locals: &HashSet<String>) -> LocalUseMatch<'a> {
        if let Expr::Call(callee, _) = expr {
            if let Expr::Index(obj, idx) = callee.as_ref() {
                if let Expr::Ident(name) = obj.as_ref() {
                    if locals.contains(name) && ast_util::is_zero_num(idx) {
                        self.disqualified.insert(name.clone());
                        return LocalUseMatch::NoMatch;
                    }
                }
            }
        }
        if let Expr::Index(obj, idx) = expr {
            if let Expr::Ident(name) = obj.as_ref() {
                if locals.contains(name) && ast_util::is_zero_num(idx) {
                    self.slot_uses.insert(name.clone());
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
        self.disqualified.insert(name.to_owned());
    }

    fn on_raw(&mut self) {
        self.has_raw = true;
    }
}

struct SingleSlotArrayRewriter<'a>(&'a HashSet<String>);

impl VisitMut for SingleSlotArrayRewriter<'_> {
    fn visit_stmt_mut(&mut self, stmt: &mut Stmt) {
        match stmt {
            Stmt::FunctionDecl { .. } => {}
            Stmt::ExprStmt(Expr::Assign(lhs, rhs)) if matches!(lhs.as_ref(), Expr::Ident(name) if self.0.contains(name)) =>
            {
                self.visit_expr_mut(rhs);
                if let Expr::Array(items) = rhs.as_mut() {
                    let replacement = if items.len() == 1 {
                        items.pop().expect("single item")
                    } else {
                        Expr::Undefined
                    };
                    **rhs = replacement;
                }
            }
            _ => walk_stmt_mut(self, stmt),
        }
    }

    fn visit_expr_mut(&mut self, expr: &mut Expr) {
        if let Expr::Index(obj, idx) = expr {
            if let Expr::Ident(name) = obj.as_ref() {
                if self.0.contains(name) && ast_util::is_zero_num(idx) {
                    *expr = Expr::Ident(name.clone());
                    return;
                }
            }
        }
        if matches!(expr, Expr::Arrow(_, _)) {
            return;
        }
        walk_expr_mut(self, expr);
    }
}

fn disqualify_nested_decls(stmts: &[Stmt], disqualified: &mut HashSet<String>) {
    struct DeclDisqualifier<'a>(&'a mut HashSet<String>);
    impl Visit for DeclDisqualifier<'_> {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            match stmt {
                Stmt::Let(n, _) | Stmt::Const(n, _) => {
                    self.0.insert(n.clone());
                    walk_stmt(self, stmt);
                }
                Stmt::Lets(decls) => {
                    for (n, _) in decls {
                        self.0.insert(n.clone());
                    }
                    walk_stmt(self, stmt);
                }
                Stmt::FunctionDecl { name, .. } => {
                    self.0.insert(name.clone());
                }
                _ => walk_stmt(self, stmt),
            }
        }
        fn visit_expr(&mut self, expr: &Expr) {
            if !matches!(expr, Expr::Arrow(..)) {
                walk_expr(self, expr);
            }
        }
    }
    DeclDisqualifier(disqualified).visit_stmts(stmts);
}

fn unwrap_single_slot_decl_init(init: &mut Option<Expr>) {
    if let Some(Expr::Array(items)) = init {
        *init = if items.len() == 1 { items.pop() } else { None };
    }
}

fn decl_init_mentions(declarations: &[(String, Option<Expr>)]) -> HashSet<String> {
    let mut mentioned = HashSet::new();
    for (_, init) in declarations {
        if let Some(expr) = init {
            jsast::visit_idents(&Stmt::ExprStmt(expr.clone()), &mut |id| {
                mentioned.insert(id.to_owned());
            });
        }
    }
    mentioned
}

/// Unboxes compiler-declared single-slot array cells (`let m = [];` or `let m = [init];`) into
/// plain scalars (`let m;` or `let m = init;`) when every mention of `m` in `body` is strictly
/// `m[0]` (read or write) outside any closure or nested function. This cleans up boxed cells whose
/// `{ buf: m, off: 0 }` views became dead after lowering (such as `core::hint::select_unpredictable`
/// in `slice::partition_point`).
pub(super) fn unbox_single_slot_array_locals(
    body: &mut [Stmt],
    declarations: &mut [(String, Option<Expr>)],
) {
    let init_mentions = decl_init_mentions(declarations);
    let candidates: HashSet<String> = declarations
        .iter()
        .filter(|(name, init)| {
            !init_mentions.contains(name) && init.as_ref().is_some_and(is_single_slot_array_init)
        })
        .map(|(name, _)| name.clone())
        .collect();
    if candidates.is_empty() {
        return;
    }
    let mut scan = SingleSlotArrayScan::default();
    ast_util::scan_local_uses(body, &candidates, &mut scan);
    if scan.has_raw {
        return;
    }
    let SingleSlotArrayScan {
        mut disqualified,
        slot_uses,
        ..
    } = scan;
    disqualify_nested_decls(body, &mut disqualified);
    let unbox: HashSet<String> = declarations
        .iter()
        .filter(|(name, init)| {
            candidates.contains(name)
                && !disqualified.contains(name)
                && (slot_uses.contains(name)
                    || matches!(init, Some(Expr::Array(items)) if items.is_empty()))
        })
        .map(|(name, _)| name.clone())
        .collect();
    if unbox.is_empty() {
        return;
    }
    SingleSlotArrayRewriter(&unbox).visit_stmts_mut(body);
    for (name, init) in declarations.iter_mut() {
        if unbox.contains(name) {
            unwrap_single_slot_decl_init(init);
        }
    }
}

fn unbox_dominated_uninit_in_block(
    stmts: &mut Vec<Stmt>,
    is_top_level: bool,
    eligible: &HashSet<String>,
    total_mentions: &HashMap<String, usize>,
) {
    for stmt in stmts.iter_mut() {
        match stmt {
            Stmt::FunctionDecl { .. } => {}
            Stmt::If(_, then_b, else_b) => {
                unbox_dominated_uninit_in_block(then_b, false, eligible, total_mentions);
                if let Some(eb) = else_b {
                    unbox_dominated_uninit_in_block(eb, false, eligible, total_mentions);
                }
            }
            Stmt::Switch(_, cases) => {
                for case in cases {
                    unbox_dominated_uninit_in_block(
                        &mut case.body,
                        false,
                        eligible,
                        total_mentions,
                    );
                }
            }
            Stmt::Labeled(_, inner) => {
                let mut tmp = vec![std::mem::replace(inner.as_mut(), Stmt::Block(Vec::new()))];
                unbox_dominated_uninit_in_block(&mut tmp, false, eligible, total_mentions);
                **inner = tmp.pop().expect("labeled inner");
            }
            Stmt::LoopForever(_, b) | Stmt::While(_, b) | Stmt::Block(b) => {
                unbox_dominated_uninit_in_block(b, false, eligible, total_mentions);
            }
            Stmt::TryCatch { body, handler, .. } => {
                unbox_dominated_uninit_in_block(body, false, eligible, total_mentions);
                unbox_dominated_uninit_in_block(handler, false, eligible, total_mentions);
            }
            _ => {}
        }
    }

    let mut i = 0usize;
    while i < stmts.len() {
        let matched = match &stmts[i] {
            Stmt::ExprStmt(Expr::Assign(lhs, rhs)) => match lhs.as_ref() {
                Expr::Ident(name) if eligible.contains(name) && is_single_slot_array_init(rhs) => {
                    let total = total_mentions.get(name).copied().unwrap_or(0);
                    let after = ast_util::count_ident_mentions(&stmts[i + 1..], name);
                    (total >= 2 && after + 1 == total).then(|| name.clone())
                }
                _ => None,
            },
            _ => None,
        };
        let Some(name) = matched else {
            i += 1;
            continue;
        };
        let one: HashSet<String> = std::iter::once(name).collect();
        SingleSlotArrayRewriter(&one).visit_stmts_mut(&mut stmts[i + 1..]);
        let remove_empty_top = is_top_level
            && matches!(
                &stmts[i],
                Stmt::ExprStmt(Expr::Assign(_, rhs))
                    if matches!(rhs.as_ref(), Expr::Array(items) if items.is_empty())
            );
        if remove_empty_top {
            stmts.remove(i);
            continue;
        }
        if let Stmt::ExprStmt(Expr::Assign(_, rhs)) = &mut stmts[i] {
            if let Expr::Array(items) = rhs.as_mut() {
                let replacement = if items.len() == 1 {
                    items.pop().expect("single item")
                } else {
                    Expr::Undefined
                };
                **rhs = replacement;
            }
        }
        i += 1;
    }
}

/// Post-SROA / post-speed counterpart of [`unbox_single_slot_array_locals`] operating directly on
/// a finished function body whose declarations live in leading `Stmt::Let` / `Stmt::Lets`
/// statements (e.g. `let ..., m = [], ...; m[0] = a1; if (m[0] >= ...) m[0] = m[0] + 1 >>> 0;`
/// in `regex/$e$` after SROA / `fold_offset_slot_derefs` eliminates the last `{ $b: m, $o: 0 }`
/// view). Also unboxes single-write `let m; ... m = []; ... m[0]` when the initialization strictly
/// dominates every `m[0]` access.
pub(super) fn unbox_single_slot_array_locals_in_body(body: &mut Vec<Stmt>, params: &[String]) {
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
    let mut init_candidates: HashMap<String, bool> = HashMap::new();
    let mut uninit_candidates: HashSet<String> = HashSet::new();
    for stmt in &body[..decl_end] {
        match stmt {
            Stmt::Let(name, init) => {
                *decl_counts.entry(name.clone()).or_default() += 1;
                if let Some(expr) = init {
                    jsast::visit_idents(&Stmt::ExprStmt(expr.clone()), &mut |id| {
                        decl_mentions.insert(id.to_owned());
                    });
                    if is_single_slot_array_init(expr) {
                        let is_empty = matches!(expr, Expr::Array(items) if items.is_empty());
                        init_candidates.insert(name.clone(), is_empty);
                    }
                } else {
                    uninit_candidates.insert(name.clone());
                }
            }
            Stmt::Lets(decls) => {
                for (name, init) in decls {
                    *decl_counts.entry(name.clone()).or_default() += 1;
                    if let Some(expr) = init {
                        jsast::visit_idents(&Stmt::ExprStmt(expr.clone()), &mut |id| {
                            decl_mentions.insert(id.to_owned());
                        });
                        if is_single_slot_array_init(expr) {
                            let is_empty = matches!(expr, Expr::Array(items) if items.is_empty());
                            init_candidates.insert(name.clone(), is_empty);
                        }
                    } else {
                        uninit_candidates.insert(name.clone());
                    }
                }
            }
            Stmt::Const(name, expr) => {
                *decl_counts.entry(name.clone()).or_default() += 1;
                jsast::visit_idents(&Stmt::ExprStmt(expr.clone()), &mut |id| {
                    decl_mentions.insert(id.to_owned());
                });
            }
            _ => {}
        }
    }
    let keep_candidate = |name: &String| -> bool {
        !param_set.contains(name.as_str())
            && decl_counts.get(name).copied() == Some(1)
            && !decl_mentions.contains(name)
    };
    init_candidates.retain(|name, _| keep_candidate(name));
    uninit_candidates.retain(keep_candidate);

    let all_candidates: HashSet<String> = init_candidates
        .keys()
        .chain(uninit_candidates.iter())
        .cloned()
        .collect();
    if all_candidates.is_empty() {
        return;
    }

    let mut scan = SingleSlotArrayScan::default();
    ast_util::scan_local_uses(&body[decl_end..], &all_candidates, &mut scan);
    if scan.has_raw {
        return;
    }
    let SingleSlotArrayScan {
        mut disqualified,
        slot_uses,
        init_writes,
        ..
    } = scan;
    disqualify_nested_decls(&body[decl_end..], &mut disqualified);

    let unbox_init: HashSet<String> = init_candidates
        .into_iter()
        .filter(|(name, is_empty)| {
            !disqualified.contains(name) && (slot_uses.contains(name) || *is_empty)
        })
        .map(|(name, _)| name)
        .collect();
    if !unbox_init.is_empty() {
        SingleSlotArrayRewriter(&unbox_init).visit_stmts_mut(&mut body[decl_end..]);
        for stmt in &mut body[..decl_end] {
            match stmt {
                Stmt::Let(name, init) if unbox_init.contains(name) => {
                    unwrap_single_slot_decl_init(init);
                }
                Stmt::Lets(decls) => {
                    for (name, init) in decls {
                        if unbox_init.contains(name) {
                            unwrap_single_slot_decl_init(init);
                        }
                    }
                }
                _ => {}
            }
        }
    }

    let unbox_uninit: HashSet<String> = uninit_candidates
        .into_iter()
        .filter(|name| {
            !disqualified.contains(name)
                && slot_uses.contains(name)
                && init_writes.get(name).copied() == Some(1)
        })
        .collect();
    if !unbox_uninit.is_empty() {
        let total_mentions = ast_util::tally_ident_mentions_in(&body[decl_end..], &unbox_uninit);
        unbox_dominated_uninit_in_block(body, true, &unbox_uninit, &total_mentions);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dead_local_writes_are_removed_without_dropping_effects() {
        let mut body = vec![
            jsast::assign_stmt(jsast::id("dead"), jsast::object(Vec::new())),
            jsast::assign_stmt(
                jsast::id("effect"),
                jsast::call(jsast::id("host"), Vec::new()),
            ),
            jsast::assign_stmt(jsast::id("live"), jsast::num(3.0)),
            jsast::assign_stmt(jsast::id("external"), jsast::num(4.0)),
            Stmt::If(
                jsast::id("condition"),
                vec![jsast::assign_stmt(
                    jsast::id("nested_dead"),
                    jsast::array(Vec::new()),
                )],
                None,
            ),
            Stmt::Return(Some(jsast::id("live"))),
        ];
        let locals = ["dead", "effect", "live", "nested_dead"]
            .into_iter()
            .map(str::to_owned)
            .collect();

        eliminate_dead_local_writes(&mut body, &locals);

        let printed = jsast::stmt_to_string(&Stmt::Block(body));
        assert!(!printed.contains("dead ="), "{printed}");
        assert!(!printed.contains("effect ="), "{printed}");
        assert!(!printed.contains("nested_dead ="), "{printed}");
        assert!(printed.contains("host();"), "{printed}");
        assert!(printed.contains("live = 3;"), "{printed}");
        assert!(printed.contains("external = 4;"), "{printed}");
        assert!(printed.contains("return live;"), "{printed}");
    }

    #[test]
    fn dead_local_cleanup_reaches_a_fixed_point() {
        let mut body = vec![
            jsast::assign_stmt(jsast::id("inner"), jsast::object(Vec::new())),
            jsast::assign_stmt(jsast::id("outer"), jsast::id("inner")),
        ];
        let locals = ["inner", "outer"].into_iter().map(str::to_owned).collect();

        eliminate_dead_local_writes(&mut body, &locals);

        assert!(
            body.is_empty(),
            "{}",
            jsast::stmt_to_string(&Stmt::Block(body))
        );
    }

    #[test]
    fn fuse_local_bstr_in_bytes_respects_dominance_and_purity() {
        let rt_call = |method: &str, arg: Expr| jsast::rt_call(method, vec![arg]);
        let locals: HashSet<String> = ["x".to_owned(), "y".to_owned()].into_iter().collect();

        // Pure straight-line sequence fuses cleanly.
        let mut pure_body = vec![
            jsast::assign_stmt(jsast::id("x"), rt_call("bstr_in", jsast::id("host"))),
            jsast::assign_stmt(jsast::id("y"), jsast::num(1.0)),
            Stmt::Return(Some(rt_call("str_bytes", jsast::id("x")))),
        ];
        fuse_local_bstr_in_bytes(&mut pure_body, &locals);
        let printed_pure = jsast::stmt_to_string(&Stmt::Block(pure_body));
        assert!(printed_pure.contains("x = host;"), "{printed_pure}");
        assert!(
            printed_pure.contains("__rt.bstr_utf8_bytes(x)"),
            "{printed_pure}"
        );
        assert!(!printed_pure.contains("bstr_in"), "{printed_pure}");

        // Intervening impure call blocks fusion so `bstr_in`'s TypeError runs first.
        let mut impure_body = vec![
            jsast::assign_stmt(jsast::id("x"), rt_call("bstr_in", jsast::id("host"))),
            Stmt::ExprStmt(jsast::call(jsast::id("host_log"), Vec::new())),
            Stmt::Return(Some(rt_call("str_bytes", jsast::id("x")))),
        ];
        fuse_local_bstr_in_bytes(&mut impure_body, &locals);
        let printed_impure = jsast::stmt_to_string(&Stmt::Block(impure_body));
        assert!(printed_impure.contains("bstr_in"), "{printed_impure}");
        assert!(
            !printed_impure.contains("bstr_utf8_bytes"),
            "{printed_impure}"
        );

        // Early return / conditional read / short-circuit logical op blocks fusion.
        let mut early_ret = vec![
            jsast::assign_stmt(jsast::id("x"), rt_call("bstr_in", jsast::id("host"))),
            Stmt::If(jsast::id("flag"), vec![Stmt::Return(None)], None),
            Stmt::Return(Some(rt_call("str_bytes", jsast::id("x")))),
        ];
        fuse_local_bstr_in_bytes(&mut early_ret, &locals);
        assert!(
            jsast::stmt_to_string(&Stmt::Block(early_ret)).contains("bstr_in"),
            "early return must block fusion"
        );

        let mut short_circuit = vec![
            jsast::assign_stmt(jsast::id("x"), rt_call("bstr_in", jsast::id("host"))),
            Stmt::Return(Some(Expr::Binary(
                jsast::BinOp::And,
                Box::new(jsast::id("flag")),
                Box::new(rt_call("str_bytes", jsast::id("x"))),
            ))),
        ];
        fuse_local_bstr_in_bytes(&mut short_circuit, &locals);
        assert!(
            jsast::stmt_to_string(&Stmt::Block(short_circuit)).contains("bstr_in"),
            "short-circuit And must block fusion"
        );

        let mut cond_arm = vec![
            jsast::assign_stmt(jsast::id("x"), rt_call("bstr_in", jsast::id("host"))),
            Stmt::Return(Some(Expr::Cond(
                Box::new(jsast::id("flag")),
                Box::new(rt_call("str_bytes", jsast::id("x"))),
                Box::new(jsast::num(0.0)),
            ))),
        ];
        fuse_local_bstr_in_bytes(&mut cond_arm, &locals);
        assert!(
            jsast::stmt_to_string(&Stmt::Block(cond_arm)).contains("bstr_in"),
            "conditional arm must block fusion"
        );
    }

    #[test]
    fn eliminate_dead_local_writes_strips_unread_seq_element() {
        let mut body = vec![
            Stmt::ExprStmt(Expr::Seq(vec![
                Expr::Assign(Box::new(jsast::id("dead")), Box::new(jsast::num(1.0))),
                Expr::Assign(Box::new(jsast::id("live")), Box::new(jsast::num(2.0))),
            ])),
            Stmt::Return(Some(jsast::id("live"))),
        ];
        let locals: HashSet<String> = ["dead".to_owned(), "live".to_owned()].into_iter().collect();
        eliminate_dead_local_writes(&mut body, &locals);
        let printed = jsast::stmt_to_string(&Stmt::Block(body));
        assert!(!printed.contains("dead"), "{printed}");
        assert!(printed.contains("live = 2;"), "{printed}");
    }

    #[test]
    fn dead_pure_ternary_and_single_slot_array_cells_unbox() {
        let mut declarations = vec![
            ("m".to_owned(), Some(jsast::array(Vec::new()))),
            ("k".to_owned(), Some(jsast::array(Vec::new()))),
            ("esc".to_owned(), Some(jsast::array(Vec::new()))),
            ("o".to_owned(), None),
            ("p".to_owned(), None),
            ("q".to_owned(), None),
            ("r".to_owned(), None),
            ("s".to_owned(), None),
        ];
        let local_names: HashSet<String> = declarations.iter().map(|(n, _)| n.clone()).collect();
        let mut body = vec![
            jsast::assign_stmt(
                jsast::index(jsast::id("m"), jsast::num(0.0)),
                jsast::id("b"),
            ),
            jsast::assign_stmt(
                jsast::index(jsast::id("k"), jsast::num(0.0)),
                jsast::id("e"),
            ),
            jsast::assign_stmt(
                jsast::id("o"),
                jsast::object_of(vec![("$b", jsast::id("m")), ("$o", jsast::num(0.0))]),
            ),
            jsast::assign_stmt(
                jsast::id("p"),
                jsast::object_of(vec![("$b", jsast::id("k")), ("$o", jsast::num(0.0))]),
            ),
            Stmt::ExprStmt(jsast::cond(jsast::id("j"), jsast::id("o"), jsast::id("p"))),
            jsast::assign_stmt(
                jsast::id("q"),
                jsast::index(jsast::id("m"), jsast::num(0.0)),
            ),
            jsast::assign_stmt(
                jsast::id("r"),
                jsast::index(jsast::id("k"), jsast::num(0.0)),
            ),
            jsast::assign_stmt(
                jsast::id("s"),
                jsast::cond(jsast::id("j"), jsast::id("q"), jsast::id("r")),
            ),
            jsast::assign_stmt(
                jsast::index(jsast::id("esc"), jsast::num(0.0)),
                jsast::id("s"),
            ),
            Stmt::Return(Some(jsast::object_of(vec![
                ("$b", jsast::id("esc")),
                ("$o", jsast::num(0.0)),
            ]))),
        ];
        eliminate_dead_local_writes(&mut body, &local_names);
        unbox_single_slot_array_locals(&mut body, &mut declarations);
        let printed = jsast::stmt_to_string(&Stmt::Block(body));
        assert!(!printed.contains("j ? o : p"), "{printed}");
        assert!(!printed.contains("m[0]"), "{printed}");
        assert!(!printed.contains("k[0]"), "{printed}");
        assert!(printed.contains("m = b;"), "{printed}");
        assert!(printed.contains("esc[0] = s;"), "{printed}");
        assert_eq!(declarations[0], ("m".to_owned(), None));
        assert_eq!(declarations[1], ("k".to_owned(), None));
        assert!(declarations[2].1.is_some(), "escaping cell must stay boxed");
    }

    #[test]
    fn collapse_ephemeral_rt_box_deref_elides_temp_box() {
        let locals: HashSet<String> = ["f".to_owned(), "g".to_owned(), "kept".to_owned()]
            .into_iter()
            .collect();
        let ephemeral = Expr::Seq(vec![
            Expr::Assign(
                Box::new(jsast::id("f")),
                Box::new(jsast::rt_call(
                    "box",
                    vec![jsast::member(jsast::id("obj"), "value")],
                )),
            ),
            Expr::Index(
                Box::new(jsast::member(jsast::id("f"), "$b")),
                Box::new(jsast::member(jsast::id("f"), "$o")),
            ),
        ]);
        let retained = Expr::Seq(vec![
            Expr::Assign(
                Box::new(jsast::id("kept")),
                Box::new(jsast::rt_call("box", vec![jsast::id("other")])),
            ),
            Expr::Index(
                Box::new(jsast::member(jsast::id("kept"), "$b")),
                Box::new(jsast::member(jsast::id("kept"), "$o")),
            ),
        ]);
        let mut body = vec![
            jsast::assign_stmt(jsast::id("g"), ephemeral),
            jsast::assign_stmt(jsast::id("h"), retained),
            Stmt::Return(Some(jsast::id("kept"))),
        ];
        collapse_ephemeral_rt_box_deref(&mut body, &locals);
        let printed = jsast::stmt_to_string(&Stmt::Block(body));
        assert!(printed.contains("g = obj.value;"), "{printed}");
        assert!(
            printed.contains("__rt.box(other)"),
            "multi-use boxed slot must stay intact:\n{printed}"
        );
    }

    #[test]
    fn const_bstr_of_folding_and_dead_buffer_cleanup() {
        let new_arr4_fill0 = || {
            jsast::method_call(
                jsast::new(jsast::id("Array"), vec![jsast::num(4.0)]),
                "fill",
                vec![jsast::num(0.0)],
            )
        };
        let locals: HashSet<String> = ["l", "c", "t", "esc", "u", "out", "ca", "sub", "y"]
            .into_iter()
            .map(str::to_owned)
            .collect();

        // Cases A, B, C + non-ASCII bstr_of vs non-ASCII bytes_str + escaping buffer guard.
        let mut body = vec![
            // Case A: bare dead `new Array(4).fill(0);`
            Stmt::ExprStmt(new_arr4_fill0()),
            // Case B: dead local buffer + bare `__rt.bstr_of(l, 0, 1);`
            jsast::assign_stmt(jsast::id("l"), new_arr4_fill0()),
            jsast::assign_stmt(
                jsast::index(jsast::id("l"), jsast::num(0.0)),
                jsast::num(46.0),
            ),
            Stmt::ExprStmt(jsast::rt_call(
                "bstr_of",
                vec![jsast::id("l"), jsast::num(0.0), jsast::num(1.0)],
            )),
            // Case C: live `C = new Array(4).fill(0); C[0] = 43; T = __rt.bstr_of(C, 0, 1);`
            jsast::assign_stmt(jsast::id("c"), new_arr4_fill0()),
            jsast::assign_stmt(
                jsast::index(jsast::id("c"), jsast::num(0.0)),
                jsast::num(43.0),
            ),
            jsast::assign_stmt(
                jsast::id("t"),
                jsast::rt_call(
                    "bstr_of",
                    vec![jsast::id("c"), jsast::num(0.0), jsast::num(1.0)],
                ),
            ),
            // Non-ASCII `bytes_str` must NOT fold before `bstr::rewrite`.
            jsast::assign_stmt(jsast::id("u"), new_arr4_fill0()),
            jsast::assign_stmt(
                jsast::index(jsast::id("u"), jsast::num(0.0)),
                jsast::num(195.0),
            ),
            jsast::assign_stmt(
                jsast::index(jsast::id("u"), jsast::num(1.0)),
                jsast::num(169.0),
            ),
            jsast::assign_stmt(
                jsast::id("out"),
                jsast::rt_call(
                    "bytes_str",
                    vec![jsast::id("u"), jsast::num(0.0), jsast::num(2.0)],
                ),
            ),
            // Escaped buffer must NOT fold after call that receives `esc`.
            jsast::assign_stmt(jsast::id("esc"), new_arr4_fill0()),
            jsast::assign_stmt(
                jsast::index(jsast::id("esc"), jsast::num(0.0)),
                jsast::num(65.0),
            ),
            Stmt::ExprStmt(jsast::call(jsast::id("mutate"), vec![jsast::id("esc")])),
            // Compound assignment `ca[0] += 43` must invalidate tracked buffer state.
            jsast::assign_stmt(jsast::id("ca"), new_arr4_fill0()),
            Stmt::ExprStmt(Expr::CompoundAssign(
                jsast::CompoundOp::Add,
                Box::new(jsast::index(jsast::id("ca"), jsast::num(0.0))),
                Box::new(jsast::num(43.0)),
            )),
            // Subexpression element store `y = (sub[0] = 1)` must keep `sub` initialized.
            jsast::assign_stmt(jsast::id("sub"), new_arr4_fill0()),
            jsast::assign_stmt(
                jsast::id("y"),
                jsast::assign(
                    jsast::index(jsast::id("sub"), jsast::num(0.0)),
                    jsast::num(1.0),
                ),
            ),
            Stmt::Return(Some(jsast::array(vec![
                jsast::id("t"),
                jsast::id("out"),
                jsast::id("y"),
                jsast::rt_call(
                    "bstr_of",
                    vec![jsast::id("esc"), jsast::num(0.0), jsast::num(1.0)],
                ),
                jsast::rt_call(
                    "bstr_of",
                    vec![jsast::id("ca"), jsast::num(0.0), jsast::num(1.0)],
                ),
            ]))),
        ];

        assert!(fold_const_bstr_of_stmts(&mut body, &locals));
        eliminate_dead_local_writes(&mut body, &locals);

        let printed = jsast::stmt_to_string(&Stmt::Block(body));
        assert!(printed.contains("t = \"+\";"), "{printed}");
        assert!(!printed.contains("\n  l ="), "{printed}");
        assert!(!printed.contains("\n  c ="), "{printed}");
        assert!(
            printed.contains("__rt.bytes_str(u, 0, 2)"),
            "non-ASCII bytes_str must not fold prematurely:\n{printed}"
        );
        assert!(
            printed.contains("__rt.bstr_of(esc, 0, 1)"),
            "escaped buffer must not fold:\n{printed}"
        );
        assert!(
            printed.contains("__rt.bstr_of(ca, 0, 1)"),
            "compound-assigned buffer must not fold stale byte:\n{printed}"
        );
        assert!(
            printed.contains("sub = new Array(4).fill(0);"),
            "buffer used in subexpression store must stay initialized:\n{printed}"
        );

        // Non-ASCII `bstr_of` folds in `fold_bstr_in_bytes_decl` and deletes dead buffer.
        let mut decl = Stmt::FunctionDecl {
            name: "utf8_non_ascii".to_owned(),
            params: Vec::new(),
            body: vec![
                jsast::lets(vec![("b".to_owned(), None), ("s".to_owned(), None)]),
                jsast::assign_stmt(jsast::id("b"), new_arr4_fill0()),
                jsast::assign_stmt(
                    jsast::index(jsast::id("b"), jsast::num(0.0)),
                    jsast::num(195.0),
                ),
                jsast::assign_stmt(
                    jsast::index(jsast::id("b"), jsast::num(1.0)),
                    jsast::num(169.0),
                ),
                jsast::assign_stmt(
                    jsast::id("s"),
                    jsast::rt_call(
                        "bstr_of",
                        vec![jsast::id("b"), jsast::num(0.0), jsast::num(2.0)],
                    ),
                ),
                Stmt::Return(Some(jsast::id("s"))),
            ],
        };
        fold_bstr_in_bytes_decl(&mut decl);
        let Stmt::FunctionDecl {
            body: decl_body, ..
        } = decl
        else {
            unreachable!()
        };
        let s_rhs = decl_body.iter().find_map(|st| match st {
            Stmt::ExprStmt(Expr::Assign(lhs, rhs))
                if matches!(lhs.as_ref(), Expr::Ident(id) if id == "s") =>
            {
                Some(rhs.as_ref())
            }
            _ => None,
        });
        assert_eq!(
            s_rhs,
            Some(&Expr::Str("\u{00c3}\u{00a9}".to_owned())),
            "expected Latin-1 byte string for non-ASCII bstr_of"
        );
        let printed_decl = jsast::stmt_to_string(&Stmt::Block(decl_body));
        assert!(
            !printed_decl.contains("new Array(4)") && !printed_decl.contains("b[0]"),
            "expected dead non-ASCII buffer allocation/writes deleted:\n{printed_decl}"
        );
    }

    #[test]
    fn unbox_single_slot_array_locals_in_body_handles_regex_hot_loop_and_guards() {
        let params = vec!["a1".to_owned(), "c".to_owned()];
        let mut body = vec![
            jsast::lets(vec![
                ("m".to_owned(), Some(jsast::array(Vec::new()))),
                (
                    "init1".to_owned(),
                    Some(jsast::array(vec![jsast::num(7.0)])),
                ),
                ("u".to_owned(), None),
                ("esc".to_owned(), Some(jsast::array(Vec::new()))),
                ("cap".to_owned(), Some(jsast::array(Vec::new()))),
                ("f".to_owned(), None),
            ]),
            jsast::assign_stmt(
                jsast::index(jsast::id("m"), jsast::num(0.0)),
                jsast::id("a1"),
            ),
            Stmt::While(
                Expr::Binary(
                    jsast::BinOp::Lt,
                    Box::new(jsast::index(jsast::id("m"), jsast::num(0.0))),
                    Box::new(jsast::member(jsast::member(jsast::id("c"), "span"), "end")),
                ),
                vec![jsast::assign_stmt(
                    jsast::index(jsast::id("m"), jsast::num(0.0)),
                    Expr::Binary(
                        jsast::BinOp::UShr,
                        Box::new(Expr::Binary(
                            jsast::BinOp::Add,
                            Box::new(jsast::index(jsast::id("m"), jsast::num(0.0))),
                            Box::new(jsast::num(1.0)),
                        )),
                        Box::new(jsast::num(0.0)),
                    ),
                )],
            ),
            jsast::assign_stmt(jsast::id("u"), jsast::array(Vec::new())),
            jsast::assign_stmt(
                jsast::index(jsast::id("u"), jsast::num(0.0)),
                jsast::index(jsast::id("init1"), jsast::num(0.0)),
            ),
            jsast::assign_stmt(
                jsast::index(jsast::id("esc"), jsast::num(0.0)),
                jsast::num(1.0),
            ),
            jsast::assign_stmt(
                jsast::index(jsast::id("cap"), jsast::num(0.0)),
                jsast::num(2.0),
            ),
            jsast::assign_stmt(
                jsast::id("f"),
                Expr::Arrow(
                    Vec::new(),
                    jsast::ArrowBody::Expr(Box::new(jsast::index(
                        jsast::id("cap"),
                        jsast::num(0.0),
                    ))),
                ),
            ),
            Stmt::Return(Some(jsast::array(vec![
                jsast::index(jsast::id("m"), jsast::num(0.0)),
                jsast::index(jsast::id("u"), jsast::num(0.0)),
                jsast::id("esc"),
                jsast::id("f"),
            ]))),
        ];

        unbox_single_slot_array_locals_in_body(&mut body, &params);
        let printed = jsast::stmt_to_string(&Stmt::Block(body));
        assert!(!printed.contains("m[0]"), "{printed}");
        assert!(!printed.contains("m = []"), "{printed}");
        assert!(printed.contains("m = a1;"), "{printed}");
        assert!(printed.contains("init1 = 7"), "{printed}");
        assert!(!printed.contains("init1[0]"), "{printed}");
        assert!(!printed.contains("u[0]"), "{printed}");
        assert!(!printed.contains("u = []"), "{printed}");
        assert!(printed.contains("u = init1;"), "{printed}");
        assert!(
            printed.contains("esc = []") && printed.contains("esc[0] = 1;"),
            "escaping cell must stay boxed:\n{printed}"
        );
        assert!(
            printed.contains("cap = []") && printed.contains("cap[0]"),
            "closure-captured cell must stay boxed:\n{printed}"
        );
    }
}
