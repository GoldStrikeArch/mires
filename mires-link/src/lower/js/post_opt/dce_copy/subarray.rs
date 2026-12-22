//! Full-buffer `raw_array_to_ref` subarray elision and non-escaping subarray read fusion.

use std::collections::{HashMap, HashSet};

use mires_jsast::jsast::{
    self, ArgOrElem, ArrowBody, AssignTarget, BinOp, Expr, Stmt, Visit, VisitMut,
};
use mires_runtime::rt_helper::ShimHelper;

use super::super::super::ast_util::{
    exact_u32, expr_reads_ident, rt_shim_call, scan_local_rw_usage, LocalRwUsage,
};
use super::visit_ident_reads_stmt;

// =============================================================================================
// Full-buffer `raw_array_to_ref` subarray elision & inline `$w` unwindow fast path
// =============================================================================================

fn is_pure_slot_member_chain(mut expr: &Expr) -> bool {
    for _ in 0..8 {
        match expr {
            Expr::Ident(_) => return true,
            Expr::Member(obj, _) => expr = obj,
            _ => return false,
        }
    }
    false
}

fn is_pure_slot_atom(expr: &Expr) -> bool {
    matches!(expr, Expr::Ident(_) | Expr::Num(_))
        || matches!(
            expr,
            Expr::Member(obj, prop)
                if (prop == mires_jsast::ptr::BUF || prop == mires_jsast::ptr::OFF)
                    && is_pure_slot_member_chain(obj)
        )
}

fn is_typed_array_ctor_name(name: &str) -> bool {
    matches!(
        name,
        "Uint8Array"
            | "Int8Array"
            | "Uint16Array"
            | "Int16Array"
            | "Uint32Array"
            | "Int32Array"
            | "Float32Array"
            | "Float64Array"
            | "Uint8ClampedArray"
            | "BigInt64Array"
            | "BigUint64Array"
    )
}

fn subarray_end_matches(end: &Expr, off: &Expr, len: u32) -> bool {
    let len_f = f64::from(len);
    matches!(
        end,
        Expr::Binary(BinOp::Add, l, r)
            if (l.as_ref() == off && matches!(r.as_ref(), Expr::Num(n) if *n == len_f))
                || (r.as_ref() == off && matches!(l.as_ref(), Expr::Num(n) if *n == len_f))
    ) || exact_u32(off)
        .zip(exact_u32(end))
        .is_some_and(|(o, e)| u64::from(o) + u64::from(len) == u64::from(e))
}

fn collect_and_conjuncts<'a>(expr: &'a Expr, out: &mut Vec<&'a Expr>) {
    if let Expr::Binary(BinOp::And, l, r) = expr {
        collect_and_conjuncts(l, out);
        collect_and_conjuncts(r, out);
    } else {
        out.push(expr);
    }
}

struct GuardedSubarrayParts<'a> {
    prefix: &'a [Expr],
    cond: &'a Expr,
    buf: &'a Expr,
    off: &'a Expr,
    len: u32,
    fb: &'a Expr,
    /// When `off` is an `Ident` unconditionally assigned inside a top-level `&&` conjunct of
    /// `cond` (e.g. `($t0 = p.$o + c * p.$w) >= 0`), holds that identifier name.
    cond_assigned_off: Option<&'a str>,
}

fn match_subarray_then(then_e: &Expr, len: u32) -> Option<(&Expr, &Expr)> {
    let sub_call = match then_e {
        Expr::Call(..) => then_e,
        // Also accept the already-wrapped `off === 0 && buf.length === N ? buf : buf.subarray(...)`.
        Expr::Cond(_, _, else_arm) => else_arm.as_ref(),
        _ => return None,
    };
    let Expr::Call(callee, sub_args) = sub_call else {
        return None;
    };
    let [ArgOrElem::Value(off_expr), ArgOrElem::Value(end_expr)] = sub_args.as_slice() else {
        return None;
    };
    let Expr::Member(buf_expr, prop) = callee.as_ref() else {
        return None;
    };
    if prop == "subarray"
        && subarray_end_matches(end_expr, off_expr, len)
        && is_pure_slot_atom(buf_expr)
        && is_pure_slot_atom(off_expr)
    {
        Some((buf_expr.as_ref(), off_expr))
    } else {
        None
    }
}

fn cond_proves_bounded_typed_array_subarray<'a>(
    cond: &'a Expr,
    buf: &Expr,
    off: &'a Expr,
    len: u32,
) -> Option<Option<&'a str>> {
    let mut conjuncts = Vec::new();
    collect_and_conjuncts(cond, &mut conjuncts);

    let mut has_is_view = false;
    let mut has_ta_ctor = false;
    let mut has_nonneg_off = exact_u32(off).is_some();
    let mut has_upper_bound = false;
    let mut cond_assigned_off: Option<&'a str> = None;

    for c in conjuncts {
        match c {
            Expr::Call(callee, args) => {
                if let (Expr::Member(obj, prop), [ArgOrElem::Value(arg0)]) =
                    (callee.as_ref(), args.as_slice())
                {
                    if prop == "isView"
                        && matches!(obj.as_ref(), Expr::Ident(id) if id == "ArrayBuffer")
                        && arg0 == buf
                    {
                        has_is_view = true;
                    }
                }
            }
            Expr::Binary(BinOp::StrictEq, l, r) => {
                let is_ctor_eq = |lhs: &Expr, rhs: &Expr| {
                    matches!(lhs, Expr::Member(obj, prop) if prop == "constructor" && obj.as_ref() == buf)
                        && matches!(rhs, Expr::Ident(id) if is_typed_array_ctor_name(id))
                };
                if is_ctor_eq(l, r) || is_ctor_eq(r, l) {
                    has_ta_ctor = true;
                }
            }
            Expr::Binary(BinOp::Ge, l, r) if matches!(r.as_ref(), Expr::Num(n) if *n == 0.0) => {
                if l.as_ref() == off {
                    has_nonneg_off = true;
                } else if let (
                    Expr::Assign(AssignTarget::Ident(assigned), _),
                    Expr::Ident(off_id),
                ) = (l.as_ref(), off)
                {
                    if assigned == off_id {
                        has_nonneg_off = true;
                        cond_assigned_off = Some(assigned.as_str());
                    }
                }
            }
            Expr::Binary(BinOp::Le, l, r) => {
                if matches!(l.as_ref(), Expr::Num(n) if *n == 0.0) && r.as_ref() == off {
                    has_nonneg_off = true;
                }
                if subarray_end_matches(l, off, len)
                    && matches!(r.as_ref(), Expr::Member(obj, prop) if prop == "length" && obj.as_ref() == buf)
                {
                    has_upper_bound = true;
                }
            }
            Expr::Binary(BinOp::Ge, l, r)
                if subarray_end_matches(r, off, len)
                    && matches!(l.as_ref(), Expr::Member(obj, prop) if prop == "length" && obj.as_ref() == buf) =>
            {
                has_upper_bound = true;
            }
            _ => {}
        }
    }

    if has_is_view && has_ta_ctor && has_nonneg_off && has_upper_bound {
        Some(cond_assigned_off)
    } else {
        None
    }
}

fn match_guarded_raw_array_subarray(expr: &Expr) -> Option<GuardedSubarrayParts<'_>> {
    let (prefix, tail) = match expr {
        Expr::Seq(items) if !items.is_empty() => (&items[..items.len() - 1], items.last()?),
        other => (&[][..], other),
    };
    let Expr::Cond(cond, then_e, else_e) = tail else {
        return None;
    };
    let (ShimHelper::ArrayRef, fb_args) = rt_shim_call(else_e)? else {
        return None;
    };
    let ArgOrElem::Value(len_expr) = fb_args.get(1)? else {
        return None;
    };
    let len = exact_u32(len_expr)?;
    if len == 0 {
        return None;
    }
    let (buf, off) = match_subarray_then(then_e, len)?;
    let cond_assigned_off = cond_proves_bounded_typed_array_subarray(cond, buf, off, len)?;
    Some(GuardedSubarrayParts {
        prefix,
        cond,
        buf,
        off,
        len,
        fb: else_e,
        cond_assigned_off,
    })
}

fn offset_plus_const(off: Expr, k: u32) -> Expr {
    if k == 0 {
        off
    } else if let Some(o) = exact_u32(&off) {
        jsast::num((u64::from(o) + u64::from(k)) as f64)
    } else {
        jsast::binary(BinOp::Add, off, jsast::num(f64::from(k)))
    }
}

fn collect_declared_and_all_idents(body: &[Stmt]) -> (HashSet<String>, HashSet<String>) {
    struct Scan {
        declared: HashSet<String>,
        all: HashSet<String>,
        in_nested_fn: bool,
    }
    impl Visit for Scan {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            match stmt {
                Stmt::Let(n, init) => {
                    self.all.insert(n.clone());
                    if !self.in_nested_fn {
                        self.declared.insert(n.clone());
                    }
                    if let Some(e) = init {
                        self.visit_expr(e);
                    }
                }
                Stmt::Lets(decls) => {
                    for (n, init) in decls {
                        self.all.insert(n.clone());
                        if !self.in_nested_fn {
                            self.declared.insert(n.clone());
                        }
                        if let Some(e) = init {
                            self.visit_expr(e);
                        }
                    }
                }
                Stmt::Const(n, init) => {
                    self.all.insert(n.clone());
                    self.visit_expr(init);
                }
                Stmt::TryCatch {
                    body,
                    binding,
                    handler,
                } => {
                    self.all.insert(binding.clone());
                    self.visit_stmts(body);
                    self.visit_stmts(handler);
                }
                Stmt::FunctionDecl { name, params, body } => {
                    self.all.insert(name.clone());
                    for p in params {
                        self.all.insert(p.clone());
                    }
                    let prev = self.in_nested_fn;
                    self.in_nested_fn = true;
                    self.visit_stmts(body);
                    self.in_nested_fn = prev;
                }
                _ => jsast::walk_stmt(self, stmt),
            }
        }
        fn visit_expr(&mut self, expr: &Expr) {
            match expr {
                Expr::Ident(n) => {
                    self.all.insert(n.clone());
                }
                Expr::Arrow(params, body) => {
                    for p in params {
                        self.all.insert(p.clone());
                    }
                    let prev = self.in_nested_fn;
                    self.in_nested_fn = true;
                    match body {
                        ArrowBody::Expr(e) => self.visit_expr(e),
                        ArrowBody::Block(b) => self.visit_stmts(b),
                    }
                    self.in_nested_fn = prev;
                }
                _ => jsast::walk_expr(self, expr),
            }
        }
        fn visit_assign_target(&mut self, target: &AssignTarget) {
            if let AssignTarget::Ident(n) = target {
                self.all.insert(n.clone());
            }
            jsast::walk_assign_target(self, target);
        }
    }
    let mut scan = Scan {
        declared: HashSet::new(),
        all: HashSet::new(),
        in_nested_fn: false,
    };
    scan.visit_stmts(body);
    (scan.declared, scan.all)
}

/// Checks that every reference to `name` in `stmts` is strictly a read-only, non-callee
/// `Expr::Index(Ident(name), const_k)` with `0 <= const_k < len`, and counts those reads.
fn count_strict_const_index_reads(stmts: &[Stmt], name: &str, len: u32) -> Option<usize> {
    struct Checker<'a> {
        name: &'a str,
        len: u32,
        count: usize,
        ok: bool,
    }
    impl Visit for Checker<'_> {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            if !self.ok || matches!(stmt, Stmt::FunctionDecl { .. }) {
                return;
            }
            jsast::walk_stmt(self, stmt);
        }
        fn visit_assign_target(&mut self, target: &AssignTarget) {
            if !self.ok {
                return;
            }
            match target {
                AssignTarget::Ident(id) if id == self.name => {
                    self.ok = false;
                }
                AssignTarget::Index(obj, key) => {
                    if matches!(obj.as_ref(), Expr::Ident(id) if id == self.name) {
                        self.ok = false;
                        return;
                    }
                    self.visit_expr(obj);
                    self.visit_expr(key);
                }
                AssignTarget::Member { object: obj, .. } => {
                    if matches!(obj.as_ref(), Expr::Ident(id) if id == self.name) {
                        self.ok = false;
                        return;
                    }
                    self.visit_expr(obj);
                }
                AssignTarget::Ident(_) => {}
            }
        }
        fn visit_expr(&mut self, expr: &Expr) {
            if !self.ok || matches!(expr, Expr::Arrow(..)) {
                return;
            }
            match expr {
                Expr::Ident(id) if id == self.name => {
                    self.ok = false;
                }
                Expr::Call(callee, args) | Expr::New(callee, args) => {
                    // Reject `n[0]()` because method calls bind `this = n`.
                    if matches!(
                        callee.as_ref(),
                        Expr::Index(obj, _) if matches!(obj.as_ref(), Expr::Ident(id) if id == self.name)
                    ) {
                        self.ok = false;
                        return;
                    }
                    self.visit_expr(callee);
                    for arg in args {
                        self.visit_expr(arg.expr());
                    }
                }
                Expr::Index(obj, key) => {
                    if matches!(obj.as_ref(), Expr::Ident(id) if id == self.name) {
                        if exact_u32(key).is_some_and(|k| k < self.len) {
                            self.count += 1;
                        } else {
                            self.ok = false;
                        }
                        return;
                    }
                    self.visit_expr(obj);
                    self.visit_expr(key);
                }
                _ => jsast::walk_expr(self, expr),
            }
        }
    }
    let mut checker = Checker {
        name,
        len,
        count: 0,
        ok: true,
    };
    checker.visit_stmts(stmts);
    checker.ok.then_some(checker.count)
}

fn rewrite_const_index_reads(stmts: &mut [Stmt], name: &str, off_ident: &str) {
    struct Rewriter<'a> {
        name: &'a str,
        off_ident: &'a str,
    }
    impl VisitMut for Rewriter<'_> {
        fn visit_stmt_mut(&mut self, stmt: &mut Stmt) {
            if !matches!(stmt, Stmt::FunctionDecl { .. }) {
                jsast::walk_stmt_mut(self, stmt);
            }
        }
        fn visit_expr_mut(&mut self, expr: &mut Expr) {
            if matches!(expr, Expr::Arrow(..)) {
                return;
            }
            if let Expr::Index(obj, key) = expr {
                if matches!(obj.as_ref(), Expr::Ident(id) if id == self.name) {
                    if let Some(k) = exact_u32(key) {
                        **key = offset_plus_const(jsast::id(self.off_ident), k);
                        return;
                    }
                }
            }
            jsast::walk_expr_mut(self, expr);
        }
    }
    Rewriter { name, off_ident }.visit_stmts_mut(stmts);
}

fn count_reads_of_ident_in_stmt(stmt: &Stmt, target: &str) -> usize {
    let mut n = 0usize;
    visit_ident_reads_stmt(stmt, |id| {
        if id == target {
            n += 1;
        }
    });
    n
}

fn prefix_unconditionally_assigns(prefix: &[Expr], target: &str) -> bool {
    prefix.iter().any(|e| match e {
        Expr::Assign(AssignTarget::Ident(id), _) => id == target,
        Expr::Seq(items) => prefix_unconditionally_assigns(items, target),
        _ => false,
    })
}

fn alloc_ao_temp(all_idents: &mut HashSet<String>, counter: &mut usize) -> String {
    loop {
        let cand = format!("$ao{}", *counter);
        *counter += 1;
        if all_idents.insert(cand.clone()) {
            return cand;
        }
    }
}

struct DirectSubarrayIndexFuse {
    changed: bool,
}

impl VisitMut for DirectSubarrayIndexFuse {
    fn visit_stmt_mut(&mut self, stmt: &mut Stmt) {
        if !matches!(stmt, Stmt::FunctionDecl { .. }) {
            jsast::walk_stmt_mut(self, stmt);
        }
    }
    fn visit_expr_mut(&mut self, expr: &mut Expr) {
        if matches!(expr, Expr::Arrow(..)) {
            return;
        }
        jsast::walk_expr_mut(self, expr);
        let rewrite = if let Expr::Index(base, key) = expr {
            exact_u32(key).and_then(|k| {
                let parts = match_guarded_raw_array_subarray(base)?;
                if k >= parts.len {
                    return None;
                }
                let prefix = parts.prefix.to_vec();
                let cond = parts.cond.clone();
                let buf = parts.buf.clone();
                let off = parts.off.clone();
                let fb = parts.fb.clone();
                let fast_elem = Expr::Index(Box::new(buf), Box::new(offset_plus_const(off, k)));
                let slow_elem = Expr::Index(Box::new(fb), Box::new(jsast::num(f64::from(k))));
                let mut seq = prefix;
                seq.push(jsast::cond(cond, fast_elem, slow_elem));
                Some(if seq.len() == 1 {
                    seq.pop().expect("single item")
                } else {
                    jsast::seq(seq)
                })
            })
        } else {
            None
        };
        if let Some(new_expr) = rewrite {
            *expr = new_expr;
            self.changed = true;
        }
    }
}

enum SubarrayOffsetReuse {
    Zero,
    ReuseDeadTemp(String),
    FreshTemp { name: String, emit_block_let: bool },
}

struct SubarrayFuseCx<'a> {
    rw: &'a HashMap<String, LocalRwUsage>,
    declared_locals: &'a HashSet<String>,
    all_idents: &'a mut HashSet<String>,
    has_top_lets: bool,
    extra_top_lets: &'a mut Vec<String>,
    ao_counter: &'a mut usize,
    changed: bool,
}

impl SubarrayFuseCx<'_> {
    fn try_fuse_stmt_at(
        &mut self,
        stmts: &mut [Stmt],
        i: usize,
        can_splice: bool,
    ) -> Option<Vec<Stmt>> {
        let (var_name, is_let_decl, rhs) = match &stmts[i] {
            Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(n), rhs)) => {
                (n.as_str(), false, rhs.as_ref())
            }
            Stmt::Let(n, Some(rhs)) => (n.as_str(), true, rhs),
            _ => return None,
        };
        if !self.declared_locals.contains(var_name) {
            return None;
        }
        let usage = self.rw.get(var_name)?;
        if usage.writes != 1 || usage.reads == 0 || usage.in_closure || usage.shadowed {
            return None;
        }
        if count_reads_of_ident_in_stmt(&stmts[i], var_name) != 0 {
            return None;
        }
        let parts = match_guarded_raw_array_subarray(rhs)?;
        let tail_reads = count_strict_const_index_reads(&stmts[i + 1..], var_name, parts.len)?;
        if tail_reads != usage.reads {
            return None;
        }

        let strategy = if exact_u32(parts.off) == Some(0) {
            SubarrayOffsetReuse::Zero
        } else {
            if is_let_decl && !can_splice {
                return None;
            }
            if let Expr::Ident(o_name) = parts.off {
                let assigned_in_stmt = parts.cond_assigned_off == Some(o_name.as_str())
                    || prefix_unconditionally_assigns(parts.prefix, o_name);
                let can_reuse = o_name != var_name
                    && assigned_in_stmt
                    && self.declared_locals.contains(o_name)
                    && !expr_reads_ident(parts.fb, o_name)
                    && self.rw.get(o_name).is_some_and(|ou| {
                        ou.writes == 1
                            && !ou.in_closure
                            && !ou.shadowed
                            && ou.reads == count_reads_of_ident_in_stmt(&stmts[i], o_name)
                    });
                if can_reuse {
                    SubarrayOffsetReuse::ReuseDeadTemp(o_name.clone())
                } else if self.has_top_lets {
                    let fresh = alloc_ao_temp(self.all_idents, self.ao_counter);
                    self.extra_top_lets.push(fresh.clone());
                    SubarrayOffsetReuse::FreshTemp {
                        name: fresh,
                        emit_block_let: false,
                    }
                } else if can_splice {
                    let fresh = alloc_ao_temp(self.all_idents, self.ao_counter);
                    SubarrayOffsetReuse::FreshTemp {
                        name: fresh,
                        emit_block_let: true,
                    }
                } else {
                    return None;
                }
            } else if self.has_top_lets {
                let fresh = alloc_ao_temp(self.all_idents, self.ao_counter);
                self.extra_top_lets.push(fresh.clone());
                SubarrayOffsetReuse::FreshTemp {
                    name: fresh,
                    emit_block_let: false,
                }
            } else if can_splice {
                let fresh = alloc_ao_temp(self.all_idents, self.ao_counter);
                SubarrayOffsetReuse::FreshTemp {
                    name: fresh,
                    emit_block_let: true,
                }
            } else {
                return None;
            }
        };

        let var_owned = var_name.to_owned();
        let prefix = parts.prefix.to_vec();
        let cond = parts.cond.clone();
        let buf = parts.buf.clone();
        let off = parts.off.clone();
        let fb = parts.fb.clone();

        match strategy {
            SubarrayOffsetReuse::Zero => {
                let mut seq = prefix;
                seq.push(jsast::cond(cond, buf, fb));
                let new_rhs = if seq.len() == 1 {
                    seq.pop().expect("single item")
                } else {
                    jsast::seq(seq)
                };
                let stmt = if is_let_decl {
                    Stmt::Let(var_owned, Some(new_rhs))
                } else {
                    jsast::assign_stmt(AssignTarget::ident(var_owned), new_rhs)
                };
                Some(vec![stmt])
            }
            SubarrayOffsetReuse::ReuseDeadTemp(o_name) => {
                rewrite_const_index_reads(&mut stmts[i + 1..], &var_owned, &o_name);
                let mut out = Vec::with_capacity(prefix.len() + 2);
                if is_let_decl {
                    out.push(Stmt::Let(var_owned.clone(), None));
                }
                for p in prefix {
                    out.push(Stmt::ExprStmt(p));
                }
                out.push(Stmt::If(
                    cond,
                    vec![jsast::assign_stmt(
                        AssignTarget::ident(var_owned.clone()),
                        buf,
                    )],
                    Some(vec![
                        jsast::assign_stmt(AssignTarget::ident(var_owned), fb),
                        jsast::assign_stmt(AssignTarget::ident(o_name), jsast::num(0.0)),
                    ]),
                ));
                Some(out)
            }
            SubarrayOffsetReuse::FreshTemp {
                name: ao_name,
                emit_block_let,
            } => {
                rewrite_const_index_reads(&mut stmts[i + 1..], &var_owned, &ao_name);
                let mut out = Vec::with_capacity(prefix.len() + 3);
                if is_let_decl {
                    out.push(Stmt::Let(var_owned.clone(), None));
                }
                if emit_block_let {
                    out.push(Stmt::Let(ao_name.clone(), None));
                }
                for p in prefix {
                    out.push(Stmt::ExprStmt(p));
                }
                out.push(Stmt::If(
                    cond,
                    vec![
                        jsast::assign_stmt(AssignTarget::ident(var_owned.clone()), buf),
                        jsast::assign_stmt(AssignTarget::ident(ao_name.clone()), off),
                    ],
                    Some(vec![
                        jsast::assign_stmt(AssignTarget::ident(var_owned), fb),
                        jsast::assign_stmt(AssignTarget::ident(ao_name), jsast::num(0.0)),
                    ]),
                ));
                Some(out)
            }
        }
    }

    fn process_slice(&mut self, stmts: &mut [Stmt]) {
        for i in 0..stmts.len() {
            if i + 1 < stmts.len() {
                if let Some(mut repl) = self.try_fuse_stmt_at(stmts, i, false) {
                    stmts[i] = if repl.len() == 1 {
                        repl.pop().expect("single item")
                    } else {
                        Stmt::Block(repl)
                    };
                    self.changed = true;
                    continue;
                }
            }
            self.process_nested(&mut stmts[i]);
        }
    }

    fn process_vec(&mut self, stmts: &mut Vec<Stmt>) {
        let mut i = 0usize;
        while i < stmts.len() {
            if i + 1 < stmts.len() {
                if let Some(repl) = self.try_fuse_stmt_at(stmts.as_mut_slice(), i, true) {
                    let added = repl.len();
                    stmts.splice(i..=i, repl);
                    self.changed = true;
                    i += added;
                    continue;
                }
            }
            self.process_nested(&mut stmts[i]);
            i += 1;
        }
    }

    fn process_nested(&mut self, stmt: &mut Stmt) {
        match stmt {
            Stmt::FunctionDecl { .. } => {}
            Stmt::Block(b) | Stmt::LoopForever(b) | Stmt::While(_, b) => self.process_vec(b),
            Stmt::If(_, tb, eb) => {
                self.process_vec(tb);
                if let Some(e) = eb {
                    self.process_vec(e);
                }
            }
            Stmt::Labeled(_, inner) => self.process_nested(inner),
            Stmt::Switch(_, cases) => {
                for c in cases {
                    self.process_vec(c.body_mut());
                }
            }
            Stmt::TryCatch { body, handler, .. } => {
                self.process_vec(body);
                self.process_vec(handler);
            }
            _ => {}
        }
    }
}

/// Fuses non-escaping `raw_array_to_ref` `.subarray(off, off + N)` views into direct
/// `buf[off + k]` element reads on the fast path while preserving the exact `__rt.array_ref`
/// fallback on guard failure.
fn fuse_non_escaping_raw_array_subarray_reads(body: &mut [Stmt]) -> bool {
    let rw = scan_local_rw_usage(body, None);
    if rw.has_raw {
        return false;
    }
    let (declared_locals, mut all_idents) = collect_declared_and_all_idents(body);
    if declared_locals.contains("ArrayBuffer") {
        return false;
    }
    let has_top_lets = matches!(body.first(), Some(Stmt::Lets(_)));
    let mut extra_top_lets: Vec<String> = Vec::new();
    let mut ao_counter = 0usize;

    let mut direct = DirectSubarrayIndexFuse { changed: false };
    direct.visit_stmts_mut(body);

    let mut cx = SubarrayFuseCx {
        rw: &rw.usage,
        declared_locals: &declared_locals,
        all_idents: &mut all_idents,
        has_top_lets,
        extra_top_lets: &mut extra_top_lets,
        ao_counter: &mut ao_counter,
        changed: false,
    };
    cx.process_slice(body);
    let cx_changed = cx.changed;
    if !extra_top_lets.is_empty() {
        if let Some(Stmt::Lets(decls)) = body.first_mut() {
            for name in extra_top_lets {
                decls.push((name, None));
            }
        }
    }
    direct.changed || cx_changed
}

/// Rewrites non-escaping `raw_array_to_ref` `.subarray(off, off + N)` views consumed only by
/// constant-index reads into direct `buf[off + k]` loads, and rewrites remaining full-buffer
/// `raw_array_to_ref` `buf.subarray(off, off + N)` branches into
/// `off === 0 && buf.length === N ? buf : buf.subarray(off, off + N)` after inline pricing
/// (`PostOptMode::SizeFirst` and `SpeedFirst`), avoiding per-access TypedArray view allocations
/// without inflating inline probe costs.
pub(in super::super) fn elide_full_length_raw_array_subarray(body: &mut [Stmt]) -> bool {
    let fused_changed = fuse_non_escaping_raw_array_subarray_reads(body);

    struct Rewriter {
        changed: bool,
    }
    impl VisitMut for Rewriter {
        fn visit_stmt_mut(&mut self, stmt: &mut Stmt) {
            if !matches!(stmt, Stmt::FunctionDecl { .. }) {
                jsast::walk_stmt_mut(self, stmt);
            }
        }
        fn visit_expr_mut(&mut self, expr: &mut Expr) {
            if matches!(expr, Expr::Arrow(..)) {
                return;
            }
            if let Expr::Cond(cond, then_e, else_e) = expr {
                if let Some((ShimHelper::ArrayRef, fb_args)) = rt_shim_call(else_e) {
                    if let Some(ArgOrElem::Value(Expr::Num(len_f))) = fb_args.get(1) {
                        if len_f.is_finite() && *len_f >= 1.0 && len_f.fract() == 0.0 {
                            let len_val = *len_f;
                            if let Expr::Call(callee, sub_args) = then_e.as_ref() {
                                if let [ArgOrElem::Value(off_expr), ArgOrElem::Value(end_expr)] =
                                    sub_args.as_slice()
                                {
                                    if let Expr::Member(buf_expr, prop) = callee.as_ref() {
                                        let end_matches = matches!(
                                            end_expr,
                                            Expr::Binary(BinOp::Add, l, r)
                                                if l.as_ref() == off_expr
                                                    && matches!(r.as_ref(), Expr::Num(n) if *n == len_val)
                                        ) || (matches!(off_expr, Expr::Num(n) if *n == 0.0)
                                            && matches!(end_expr, Expr::Num(n) if *n == len_val));
                                        if prop == "subarray"
                                            && end_matches
                                            && is_pure_slot_atom(buf_expr)
                                            && is_pure_slot_atom(off_expr)
                                        {
                                            let buf_c = (**buf_expr).clone();
                                            let off_c = off_expr.clone();
                                            let orig_sub =
                                                std::mem::replace(then_e.as_mut(), Expr::Undefined);
                                            let len_check = jsast::binary(
                                                BinOp::StrictEq,
                                                jsast::member(buf_c.clone(), "length"),
                                                jsast::num(len_val),
                                            );
                                            let guard = if matches!(off_c, Expr::Num(n) if n == 0.0)
                                            {
                                                len_check
                                            } else {
                                                jsast::binary(
                                                    BinOp::And,
                                                    jsast::binary(
                                                        BinOp::StrictEq,
                                                        off_c,
                                                        jsast::num(0.0),
                                                    ),
                                                    len_check,
                                                )
                                            };
                                            *then_e.as_mut() = jsast::cond(guard, buf_c, orig_sub);
                                            self.changed = true;
                                            self.visit_expr_mut(cond);
                                            self.visit_expr_mut(else_e);
                                            return;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            jsast::walk_expr_mut(self, expr);
        }
    }
    let mut rw = Rewriter { changed: false };
    rw.visit_stmts_mut(body);
    fused_changed || rw.changed
}
