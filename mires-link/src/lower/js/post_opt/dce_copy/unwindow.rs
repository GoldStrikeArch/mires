//! Inline `$w` unwindow fast path and straight-line duplicate `__rt.unwindow` CSE.

use std::collections::{BTreeMap, HashMap, HashSet};

use mires_jsast::jsast::{self, ArgOrElem, AssignTarget, BinOp, Expr, Stmt, UnOp, Visit, VisitMut};
use mires_runtime::rt_helper::ShimHelper;

use super::super::super::ast_util::{
    any_local_expr_in_stmts, exact_u32, expr_has_side_effect, expr_mentions_ident,
    is_pure_math_callee, rt_shim_call, rt_shim_member, scan_local_rw_usage, visit_local_blocks_mut,
};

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
pub(in super::super) fn inline_unwindow_fast_path(
    body: &mut [Stmt],
    local_names: &HashSet<String>,
) -> bool {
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
            AssignTarget::Member { object: obj, .. } => {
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
            AssignTarget::Member { object: obj, .. } => {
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
pub(super) fn cse_straight_line_unwindow(
    body: &mut Vec<Stmt>,
    local_names: &HashSet<String>,
) -> bool {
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
