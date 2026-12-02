//! Elides `__rt.bstr_in(X)` for local variables that are only compared against ASCII constants,
//! checked for ASCII prefixes/suffixes/substrings, inspected via `charCodeAt(0)` against ASCII
//! bounds, or tested for emptiness.

use std::collections::{BTreeMap, BTreeSet};

use crate::jsast::{
    self, walk_expr, walk_expr_mut, walk_stmt, walk_stmt_mut, Expr, Stmt, Visit, VisitMut,
};

use super::{
    collect_closure_captured, collect_fn_locals, is_const_ascii_expr, unwrap_bstr_in_call,
};

fn is_const_ascii_init(
    expr: &Expr,
    ascii_statics: &BTreeSet<String>,
    shadowed: &BTreeSet<String>,
) -> bool {
    is_const_ascii_expr(expr, ascii_statics, shadowed)
}

struct ConstAsciiCollector<'a> {
    locals: &'a BTreeSet<String>,
    ascii_statics: &'a BTreeSet<String>,
    shadowed: &'a BTreeSet<String>,
    writes: BTreeMap<String, (usize, bool)>,
}

impl ConstAsciiCollector<'_> {
    fn record(&mut self, n: &str, init: &Expr) {
        if self.locals.contains(n) {
            let entry = self.writes.entry(n.to_owned()).or_insert((0, true));
            entry.0 += 1;
            if !is_const_ascii_init(init, self.ascii_statics, self.shadowed) {
                entry.1 = false;
            }
        }
    }
}

impl Visit for ConstAsciiCollector<'_> {
    fn visit_stmt(&mut self, stmt: &Stmt) {
        match stmt {
            Stmt::Let(n, Some(init)) | Stmt::Const(n, init) => {
                self.record(n, init);
                self.visit_expr(init);
            }
            Stmt::Lets(decls) => {
                for (n, init) in decls {
                    if let Some(init) = init {
                        self.record(n, init);
                        self.visit_expr(init);
                    }
                }
            }
            Stmt::TryCatch {
                body,
                binding,
                handler,
            } => {
                if self.locals.contains(binding) {
                    self.writes.insert(binding.clone(), (2, false));
                }
                self.visit_stmts(body);
                self.visit_stmts(handler);
            }
            _ => walk_stmt(self, stmt),
        }
    }

    fn visit_expr(&mut self, e: &Expr) {
        match e {
            Expr::Assign(lhs, rhs) => {
                if let Expr::Ident(n) = lhs.as_ref() {
                    if self.locals.contains(n) {
                        self.record(n, rhs);
                        self.visit_expr(rhs);
                        return;
                    }
                }
                self.visit_expr(lhs);
                self.visit_expr(rhs);
            }
            Expr::CompoundAssign(_, lhs, rhs) => {
                if let Expr::Ident(n) = lhs.as_ref() {
                    if self.locals.contains(n) {
                        let entry = self.writes.entry(n.clone()).or_insert((0, true));
                        entry.0 += 1;
                        entry.1 = false;
                    }
                }
                self.visit_expr(lhs);
                self.visit_expr(rhs);
            }
            _ => walk_expr(self, e),
        }
    }
}

fn collect_const_ascii_locals(
    stmts: &[Stmt],
    locals: &BTreeSet<String>,
    ascii_statics: &BTreeSet<String>,
    shadowed: &BTreeSet<String>,
) -> BTreeSet<String> {
    let mut collector = ConstAsciiCollector {
        locals,
        ascii_statics,
        shadowed,
        writes: BTreeMap::new(),
    };
    collector.visit_stmts(stmts);
    collector
        .writes
        .into_iter()
        .filter(|(_, (count, ok))| *count == 1 && *ok)
        .map(|(n, _)| n)
        .collect()
}

fn is_ascii_expr(
    expr: &Expr,
    const_ascii: &BTreeSet<String>,
    flow_ascii: &BTreeSet<String>,
    ascii_statics: &BTreeSet<String>,
    shadowed: &BTreeSet<String>,
) -> bool {
    is_const_ascii_init(expr, ascii_statics, shadowed)
        || matches!(expr, Expr::Ident(n) if const_ascii.contains(n) || flow_ascii.contains(n))
}

fn collect_written_locals(stmts: &[Stmt], out: &mut BTreeSet<String>) {
    struct Writer<'a>(&'a mut BTreeSet<String>);
    impl Visit for Writer<'_> {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            match stmt {
                Stmt::Let(n, Some(init)) | Stmt::Const(n, init) => {
                    self.0.insert(n.clone());
                    self.visit_expr(init);
                }
                Stmt::Lets(decls) => {
                    for (n, init) in decls {
                        if let Some(init) = init {
                            self.0.insert(n.clone());
                            self.visit_expr(init);
                        }
                    }
                }
                Stmt::TryCatch {
                    body,
                    binding,
                    handler,
                } => {
                    self.0.insert(binding.clone());
                    self.visit_stmts(body);
                    self.visit_stmts(handler);
                }
                Stmt::FunctionDecl { .. } => {}
                _ => walk_stmt(self, stmt),
            }
        }

        fn visit_expr(&mut self, expr: &Expr) {
            match expr {
                Expr::Assign(lhs, rhs) | Expr::CompoundAssign(_, lhs, rhs) => {
                    if let Expr::Ident(n) = lhs.as_ref() {
                        self.0.insert(n.clone());
                    }
                    self.visit_expr(lhs);
                    self.visit_expr(rhs);
                }
                Expr::Arrow(_, _) => {}
                _ => walk_expr(self, expr),
            }
        }
    }
    Writer(out).visit_stmts(stmts);
}

fn is_typeof_str_cmp(expr: &Expr, locals: &BTreeSet<String>) -> bool {
    let Expr::Binary(jsast::BinOp::StrictEq | jsast::BinOp::StrictNe, l, r) = expr else {
        return false;
    };
    let is_typeof_local = |e: &Expr| {
        matches!(
            e,
            Expr::Unary(jsast::UnOp::TypeOf, inner)
                if matches!(inner.as_ref(), Expr::Ident(n) if locals.contains(n))
        )
    };
    (is_typeof_local(l) && matches!(r.as_ref(), Expr::Str(_)))
        || (is_typeof_local(r) && matches!(l.as_ref(), Expr::Str(_)))
}

#[derive(Default)]
struct LocalInfo {
    bstr_in_writes: usize,
    copy_from: Vec<String>,
    bad: bool,
}

fn match_charcode0_var<'a>(e: &'a Expr, locals: &BTreeSet<String>) -> Option<&'a str> {
    let Expr::Call(callee, args) = e else {
        return None;
    };
    if args.len() != 1 || !matches!(&args[0], Expr::Num(n) if *n == 0.0) {
        return None;
    }
    let Expr::Member(obj, method) = callee.as_ref() else {
        return None;
    };
    if method != "charCodeAt" {
        return None;
    }
    match obj.as_ref() {
        Expr::Ident(n) if locals.contains(n) => Some(n.as_str()),
        _ => None,
    }
}

fn check_ascii_charcode_bound(op: jsast::BinOp, k: f64) -> bool {
    if !k.is_finite() || k.fract() != 0.0 || k < 0.0 {
        return false;
    }
    match op {
        jsast::BinOp::StrictEq | jsast::BinOp::StrictNe | jsast::BinOp::Le | jsast::BinOp::Gt => {
            k <= 127.0
        }
        jsast::BinOp::Lt | jsast::BinOp::Ge => k <= 128.0,
        _ => false,
    }
}

fn is_ascii_charcode0_cmp<'a>(
    op: jsast::BinOp,
    l: &'a Expr,
    r: &'a Expr,
    locals: &BTreeSet<String>,
) -> Option<&'a str> {
    if let (Some(n), Expr::Num(k)) = (match_charcode0_var(l, locals), r) {
        if check_ascii_charcode_bound(op, *k) {
            return Some(n);
        }
    }
    if let (Expr::Num(k), Some(n)) = (l, match_charcode0_var(r, locals)) {
        let flipped = match op {
            jsast::BinOp::StrictEq => jsast::BinOp::StrictEq,
            jsast::BinOp::StrictNe => jsast::BinOp::StrictNe,
            jsast::BinOp::Lt => jsast::BinOp::Gt,
            jsast::BinOp::Le => jsast::BinOp::Ge,
            jsast::BinOp::Gt => jsast::BinOp::Lt,
            jsast::BinOp::Ge => jsast::BinOp::Le,
            _ => return None,
        };
        if check_ascii_charcode_bound(flipped, *k) {
            return Some(n);
        }
    }
    None
}

fn match_local_length<'a>(e: &'a Expr, locals: &BTreeSet<String>) -> Option<&'a str> {
    let Expr::Member(obj, prop) = e else {
        return None;
    };
    if prop != "length" {
        return None;
    }
    match obj.as_ref() {
        Expr::Ident(n) if locals.contains(n) => Some(n.as_str()),
        _ => None,
    }
}

fn is_emptiness_cmp<'a>(
    op: jsast::BinOp,
    l: &'a Expr,
    r: &'a Expr,
    locals: &BTreeSet<String>,
) -> Option<&'a str> {
    if let (Some(n), Expr::Num(k)) = (match_local_length(l, locals), r) {
        if *k == 0.0
            && matches!(
                op,
                jsast::BinOp::StrictEq | jsast::BinOp::StrictNe | jsast::BinOp::Gt
            )
        {
            return Some(n);
        }
    }
    if let (Expr::Num(k), Some(n)) = (l, match_local_length(r, locals)) {
        if *k == 0.0
            && matches!(
                op,
                jsast::BinOp::StrictEq | jsast::BinOp::StrictNe | jsast::BinOp::Lt
            )
        {
            return Some(n);
        }
    }
    None
}

struct AsciiInScan<'a> {
    locals: &'a BTreeSet<String>,
    captured: &'a BTreeSet<String>,
    const_ascii: &'a BTreeSet<String>,
    flow_ascii: BTreeSet<String>,
    ascii_statics: &'a BTreeSet<String>,
    shadowed: &'a BTreeSet<String>,
    in_closure: bool,
    info: BTreeMap<String, LocalInfo>,
}

impl AsciiInScan<'_> {
    fn is_ascii(&self, expr: &Expr) -> bool {
        is_ascii_expr(
            expr,
            self.const_ascii,
            &self.flow_ascii,
            self.ascii_statics,
            self.shadowed,
        )
    }

    fn update_flow_ascii(&mut self, name: &str, rhs: &Expr) {
        if self.in_closure || !self.locals.contains(name) || self.captured.contains(name) {
            return;
        }
        if self.is_ascii(rhs) {
            self.flow_ascii.insert(name.to_owned());
        } else {
            self.flow_ascii.remove(name);
        }
    }

    fn kill_written(&mut self, stmts: &[Stmt]) {
        let mut written = BTreeSet::new();
        collect_written_locals(stmts, &mut written);
        for w in written {
            self.flow_ascii.remove(&w);
        }
    }

    fn mark_bad_expr(&mut self, expr: &Expr) {
        let prev = self.in_closure;
        self.in_closure = true;
        self.visit_expr(expr);
        self.in_closure = prev;
    }

    fn is_safe_ascii_read(&self, expr: &Expr) -> bool {
        if is_typeof_str_cmp(expr, self.locals) {
            return true;
        }
        if let Expr::Binary(op, l, r) = expr {
            if matches!(op, jsast::BinOp::StrictEq | jsast::BinOp::StrictNe) {
                if let Expr::Ident(n) = l.as_ref() {
                    if self.locals.contains(n) && self.is_ascii(r) {
                        return true;
                    }
                }
                if let Expr::Ident(n) = r.as_ref() {
                    if self.locals.contains(n) && self.is_ascii(l) {
                        return true;
                    }
                }
            }
            if is_ascii_charcode0_cmp(*op, l, r, self.locals).is_some()
                || is_emptiness_cmp(*op, l, r, self.locals).is_some()
            {
                return true;
            }
        }
        if let Expr::Call(callee, args) = expr {
            if args.len() == 1 && self.is_ascii(&args[0]) {
                if let Expr::Member(obj, method) = callee.as_ref() {
                    if matches!(method.as_str(), "startsWith" | "endsWith" | "includes") {
                        if let Expr::Ident(n) = obj.as_ref() {
                            if self.locals.contains(n) {
                                return true;
                            }
                        }
                    }
                }
            }
        }
        false
    }

    fn scan_write_rhs(&mut self, lhs: &str, rhs: &Expr) -> bool {
        if let Some(arg) = unwrap_bstr_in_call(rhs) {
            self.info.entry(lhs.to_owned()).or_default().bstr_in_writes += 1;
            // Self-reassignment `c = __rt.bstr_in(c)` should not taint `c` solely because its
            // input argument is `c` itself.
            if !matches!(&arg, Expr::Ident(n) if n == lhs) {
                self.visit_expr(&arg);
            }
            return true;
        }
        if self.is_ascii(rhs) {
            return true;
        }
        if let Expr::Ident(src) = rhs {
            if self.locals.contains(src) {
                self.info
                    .entry(lhs.to_owned())
                    .or_default()
                    .copy_from
                    .push(src.clone());
                return true;
            }
        }
        if let Expr::Cond(cond, t, f) = rhs {
            let check_arm = |arm: &Expr| {
                unwrap_bstr_in_call(arm).is_some()
                    || self.is_ascii(arm)
                    || matches!(arm, Expr::Ident(s) if self.locals.contains(s))
            };
            if check_arm(t) && check_arm(f) {
                self.visit_expr(cond);
                for arm in [t.as_ref(), f.as_ref()] {
                    if let Some(arg) = unwrap_bstr_in_call(arm) {
                        self.info.entry(lhs.to_owned()).or_default().bstr_in_writes += 1;
                        if !matches!(&arg, Expr::Ident(n) if n == lhs) {
                            self.visit_expr(&arg);
                        }
                    } else if let Expr::Ident(src) = arm {
                        if self.locals.contains(src)
                            && !self.const_ascii.contains(src)
                            && !self.flow_ascii.contains(src)
                        {
                            self.info
                                .entry(lhs.to_owned())
                                .or_default()
                                .copy_from
                                .push(src.clone());
                        }
                    }
                }
                return true;
            }
        }
        false
    }
}

impl Visit for AsciiInScan<'_> {
    fn visit_stmt(&mut self, stmt: &Stmt) {
        match stmt {
            Stmt::Let(n, Some(init)) | Stmt::Const(n, init)
                if !self.in_closure && self.locals.contains(n) =>
            {
                if !self.scan_write_rhs(n, init) {
                    self.info.entry(n.clone()).or_default().bad = true;
                    self.visit_expr(init);
                }
                self.update_flow_ascii(n, init);
            }
            Stmt::Lets(decls) => {
                for (n, init) in decls {
                    if let Some(init) = init {
                        if !self.in_closure && self.locals.contains(n) {
                            if !self.scan_write_rhs(n, init) {
                                self.info.entry(n.clone()).or_default().bad = true;
                                self.visit_expr(init);
                            }
                            self.update_flow_ascii(n, init);
                            continue;
                        }
                        self.visit_expr(init);
                    }
                }
            }
            Stmt::If(test, then_b, else_b) if !self.in_closure => {
                self.visit_expr(test);
                let before = self.flow_ascii.clone();
                self.visit_stmts(then_b);
                let after_then = std::mem::replace(&mut self.flow_ascii, before);
                if let Some(else_b) = else_b {
                    self.visit_stmts(else_b);
                }
                self.flow_ascii.retain(|k| after_then.contains(k));
            }
            Stmt::Switch(d, cases) => {
                let all_ascii_cases = cases
                    .iter()
                    .all(|c| c.tests.iter().all(|t| self.is_ascii(t)));
                let safe_disc = !self.in_closure
                    && all_ascii_cases
                    && matches!(d, Expr::Ident(n) if self.locals.contains(n));
                if !safe_disc {
                    self.visit_expr(d);
                }
                if self.in_closure {
                    for c in cases {
                        if !safe_disc {
                            for t in &c.tests {
                                self.visit_expr(t);
                            }
                        }
                        self.visit_stmts(&c.body);
                    }
                    return;
                }
                let mut written_in_switch = BTreeSet::new();
                for c in cases {
                    collect_written_locals(&c.body, &mut written_in_switch);
                }
                let base_flow: BTreeSet<String> = self
                    .flow_ascii
                    .difference(&written_in_switch)
                    .cloned()
                    .collect();
                for c in cases {
                    self.flow_ascii = base_flow.clone();
                    if !safe_disc {
                        for t in &c.tests {
                            self.visit_expr(t);
                        }
                    }
                    self.visit_stmts(&c.body);
                }
                self.flow_ascii = base_flow;
            }
            Stmt::While(test, body) if !self.in_closure => {
                self.kill_written(body);
                let base = self.flow_ascii.clone();
                self.visit_expr(test);
                self.visit_stmts(body);
                self.flow_ascii = base;
            }
            Stmt::LoopForever(_, body) if !self.in_closure => {
                self.kill_written(body);
                let base = self.flow_ascii.clone();
                self.visit_stmts(body);
                self.flow_ascii = base;
            }
            Stmt::Labeled(_, inner) if !self.in_closure => {
                let mut before = self.flow_ascii.clone();
                let mut written = BTreeSet::new();
                collect_written_locals(std::slice::from_ref(inner.as_ref()), &mut written);
                self.visit_stmt(inner);
                before.retain(|k| !written.contains(k));
                self.flow_ascii = before;
            }
            Stmt::Block(inner) if !self.in_closure => {
                let mut before = self.flow_ascii.clone();
                let mut written = BTreeSet::new();
                collect_written_locals(inner, &mut written);
                self.visit_stmts(inner);
                before.retain(|k| !written.contains(k));
                self.flow_ascii = before;
            }
            Stmt::TryCatch {
                body,
                binding,
                handler,
            } => {
                if self.locals.contains(binding) {
                    self.info.entry(binding.clone()).or_default().bad = true;
                }
                self.flow_ascii.remove(binding);
                self.kill_written(body);
                self.kill_written(handler);
                let base = self.flow_ascii.clone();
                self.visit_stmts(body);
                self.flow_ascii = base.clone();
                self.visit_stmts(handler);
                self.flow_ascii = base;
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

    fn visit_expr(&mut self, expr: &Expr) {
        if !self.in_closure && self.is_safe_ascii_read(expr) {
            return;
        }
        match expr {
            Expr::Ident(n) => {
                if self.locals.contains(n) {
                    self.info.entry(n.clone()).or_default().bad = true;
                }
            }
            Expr::Assign(lhs, rhs) if !self.in_closure => {
                if let Expr::Ident(n) = lhs.as_ref() {
                    if self.locals.contains(n) {
                        if !self.scan_write_rhs(n, rhs) {
                            self.info.entry(n.clone()).or_default().bad = true;
                            self.visit_expr(rhs);
                        }
                        self.update_flow_ascii(n, rhs);
                        return;
                    }
                }
                self.mark_bad_expr(lhs);
                self.visit_expr(rhs);
            }
            Expr::CompoundAssign(_, l, r) if !self.in_closure => {
                if let Expr::Ident(n) = l.as_ref() {
                    self.flow_ascii.remove(n);
                }
                self.mark_bad_expr(l);
                self.visit_expr(r);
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

fn propagate_bad_copies(info: &mut BTreeMap<String, LocalInfo>) {
    loop {
        let mut changed = false;
        let bad_set: BTreeSet<String> = info
            .iter()
            .filter(|(_, v)| v.bad)
            .map(|(k, _)| k.clone())
            .collect();
        let mut to_mark = Vec::new();
        for (dst, v) in info.iter() {
            if bad_set.contains(dst) {
                for src in &v.copy_from {
                    if !bad_set.contains(src) {
                        to_mark.push(src.clone());
                    }
                }
            }
        }
        for src in to_mark {
            let entry = info.entry(src).or_default();
            if !entry.bad {
                entry.bad = true;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
}

fn unwrap_bstr_in_rhs(rhs: &mut Expr) {
    if let Some(arg) = unwrap_bstr_in_call(rhs) {
        *rhs = arg;
        return;
    }
    if let Expr::Cond(_, t, f) = rhs {
        if let Some(arg) = unwrap_bstr_in_call(t) {
            **t = arg;
        }
        if let Some(arg) = unwrap_bstr_in_call(f) {
            **f = arg;
        }
    }
}

struct AsciiInRewriter<'a>(&'a BTreeSet<String>);

impl VisitMut for AsciiInRewriter<'_> {
    fn visit_stmt_mut(&mut self, stmt: &mut Stmt) {
        match stmt {
            Stmt::Let(n, Some(init)) | Stmt::Const(n, init) if self.0.contains(n) => {
                unwrap_bstr_in_rhs(init);
                self.visit_expr_mut(init);
            }
            Stmt::Lets(decls) => {
                for (n, init) in decls {
                    if let Some(init) = init {
                        if self.0.contains(n) {
                            unwrap_bstr_in_rhs(init);
                        }
                        self.visit_expr_mut(init);
                    }
                }
            }
            Stmt::FunctionDecl { .. } => {}
            _ => walk_stmt_mut(self, stmt),
        }
    }

    fn visit_expr_mut(&mut self, e: &mut Expr) {
        match e {
            Expr::Assign(lhs, rhs) => {
                if let Expr::Ident(n) = lhs.as_ref() {
                    if self.0.contains(n) {
                        unwrap_bstr_in_rhs(rhs);
                        self.visit_expr_mut(rhs);
                        return;
                    }
                }
                self.visit_expr_mut(lhs);
                self.visit_expr_mut(rhs);
            }
            Expr::Arrow(_, _) => {}
            _ => walk_expr_mut(self, e),
        }
    }
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum TailOutcome {
    /// Every reachable path either overwrites `target` before any unsafe read or terminates
    /// (`return`/`throw`) without exposing the `bstr_in` value.
    Killed,
    /// All reads of `target` observed so far are ASCII-safe, and `target` may still hold the
    /// `bstr_in` value on normal fallthrough out of this statement list.
    SafeLiveOut,
    /// An unsafe read, closure/try-catch escape, or unsupported control-flow exit was encountered.
    Unsafe,
}

struct LiveRangeEnv<'a> {
    target: &'a str,
    locals: &'a BTreeSet<String>,
    captured: &'a BTreeSet<String>,
    const_ascii: &'a BTreeSet<String>,
    ascii_statics: &'a BTreeSet<String>,
    shadowed: &'a BTreeSet<String>,
}

impl LiveRangeEnv<'_> {
    fn is_ascii(&self, expr: &Expr, flow_ascii: &BTreeSet<String>) -> bool {
        is_ascii_expr(
            expr,
            self.const_ascii,
            flow_ascii,
            self.ascii_statics,
            self.shadowed,
        )
    }

    fn is_safe_expr_read(&self, expr: &Expr, flow_ascii: &BTreeSet<String>) -> bool {
        if is_typeof_str_cmp(expr, self.locals) {
            return true;
        }
        if let Expr::Binary(op, l, r) = expr {
            if matches!(op, jsast::BinOp::StrictEq | jsast::BinOp::StrictNe) {
                if matches!(l.as_ref(), Expr::Ident(n) if n == self.target)
                    && self.is_ascii(r, flow_ascii)
                {
                    return true;
                }
                if matches!(r.as_ref(), Expr::Ident(n) if n == self.target)
                    && self.is_ascii(l, flow_ascii)
                {
                    return true;
                }
            }
            if is_ascii_charcode0_cmp(*op, l, r, self.locals) == Some(self.target)
                || is_emptiness_cmp(*op, l, r, self.locals) == Some(self.target)
            {
                return true;
            }
        }
        if let Expr::Call(callee, args) = expr {
            if args.len() == 1 && self.is_ascii(&args[0], flow_ascii) {
                if let Expr::Member(obj, method) = callee.as_ref() {
                    if matches!(method.as_str(), "startsWith" | "endsWith" | "includes")
                        && matches!(obj.as_ref(), Expr::Ident(n) if n == self.target)
                    {
                        return true;
                    }
                }
            }
        }
        false
    }

    /// Checks whether `expr` only reads `self.target` in ASCII-safe contexts, without overwriting
    /// `self.target` or capturing it in a closure.
    fn expr_reads_safe(&self, expr: &Expr, flow_ascii: &BTreeSet<String>) -> bool {
        if self.is_safe_expr_read(expr, flow_ascii) {
            return true;
        }
        match expr {
            Expr::Ident(n) => n != self.target,
            Expr::Num(_)
            | Expr::RawNum(_)
            | Expr::BigInt(_)
            | Expr::Str(_)
            | Expr::Bool(_)
            | Expr::Undefined
            | Expr::Null => true,
            Expr::Unary(_, operand) | Expr::Spread(operand) => {
                self.expr_reads_safe(operand, flow_ascii)
            }
            Expr::Member(obj, _) => self.expr_reads_safe(obj, flow_ascii),
            Expr::Index(obj, idx) | Expr::Binary(_, obj, idx) => {
                self.expr_reads_safe(obj, flow_ascii) && self.expr_reads_safe(idx, flow_ascii)
            }
            Expr::Cond(c, t, f) => {
                self.expr_reads_safe(c, flow_ascii)
                    && self.expr_reads_safe(t, flow_ascii)
                    && self.expr_reads_safe(f, flow_ascii)
            }
            Expr::Call(callee, args) | Expr::New(callee, args) => {
                self.expr_reads_safe(callee, flow_ascii)
                    && args.iter().all(|a| self.expr_reads_safe(a, flow_ascii))
            }
            Expr::Array(items) | Expr::Seq(items) => {
                items.iter().all(|i| self.expr_reads_safe(i, flow_ascii))
            }
            Expr::Object(entries) => entries
                .iter()
                .all(|(_, v)| self.expr_reads_safe(v, flow_ascii)),
            Expr::Assign(lhs, rhs) => {
                if matches!(lhs.as_ref(), Expr::Ident(n) if n == self.target) {
                    return false;
                }
                self.expr_reads_safe(lhs, flow_ascii) && self.expr_reads_safe(rhs, flow_ascii)
            }
            Expr::CompoundAssign(_, lhs, rhs) => {
                !matches!(lhs.as_ref(), Expr::Ident(n) if n == self.target)
                    && self.expr_reads_safe(lhs, flow_ascii)
                    && self.expr_reads_safe(rhs, flow_ascii)
            }
            Expr::Arrow(_, _) | Expr::Raw(_) => false,
        }
    }

    fn update_flow(&self, flow: &mut BTreeSet<String>, lhs: &str, rhs: &Expr) {
        if self.locals.contains(lhs) && !self.captured.contains(lhs) && lhs != self.target {
            if self.is_ascii(rhs, flow) {
                flow.insert(lhs.to_owned());
            } else {
                flow.remove(lhs);
            }
        }
    }

    fn check_stmts(
        &self,
        stmts: &[Stmt],
        flow: &mut BTreeSet<String>,
        allow_break_label: Option<&str>,
    ) -> TailOutcome {
        for stmt in stmts {
            match stmt {
                Stmt::Return(opt) => {
                    if let Some(expr) = opt {
                        if !self.expr_reads_safe(expr, flow) {
                            return TailOutcome::Unsafe;
                        }
                    }
                    return TailOutcome::Killed;
                }
                Stmt::Throw(expr) => {
                    if !self.expr_reads_safe(expr, flow) {
                        return TailOutcome::Unsafe;
                    }
                    return TailOutcome::Killed;
                }
                Stmt::Break(lbl) => {
                    if allow_break_label.is_some() && lbl.as_deref() == allow_break_label {
                        return TailOutcome::SafeLiveOut;
                    }
                    return TailOutcome::Unsafe;
                }
                Stmt::Continue(_) => return TailOutcome::Unsafe,
                Stmt::ExprStmt(Expr::Assign(lhs, rhs)) => {
                    if !self.expr_reads_safe(rhs, flow) {
                        return TailOutcome::Unsafe;
                    }
                    if let Expr::Ident(n) = lhs.as_ref() {
                        if n == self.target {
                            return TailOutcome::Killed;
                        }
                        self.update_flow(flow, n, rhs);
                    } else if !self.expr_reads_safe(lhs, flow) {
                        return TailOutcome::Unsafe;
                    }
                }
                Stmt::ExprStmt(expr) => {
                    if !self.expr_reads_safe(expr, flow) {
                        return TailOutcome::Unsafe;
                    }
                }
                Stmt::Let(n, Some(init)) | Stmt::Const(n, init) => {
                    if !self.expr_reads_safe(init, flow) {
                        return TailOutcome::Unsafe;
                    }
                    if n == self.target {
                        return TailOutcome::Killed;
                    }
                    self.update_flow(flow, n, init);
                }
                Stmt::Let(_, None) | Stmt::Comment(_) | Stmt::Loc(_) => {}
                Stmt::Lets(decls) => {
                    for (n, init) in decls {
                        if let Some(init) = init {
                            if !self.expr_reads_safe(init, flow) {
                                return TailOutcome::Unsafe;
                            }
                            if n == self.target {
                                return TailOutcome::Killed;
                            }
                            self.update_flow(flow, n, init);
                        }
                    }
                }
                Stmt::If(test, then_b, else_b) => {
                    if !self.expr_reads_safe(test, flow) {
                        return TailOutcome::Unsafe;
                    }
                    let mut flow_then = flow.clone();
                    let out_then = self.check_stmts(then_b, &mut flow_then, allow_break_label);
                    if out_then == TailOutcome::Unsafe {
                        return TailOutcome::Unsafe;
                    }
                    let mut flow_else = flow.clone();
                    let out_else = match else_b {
                        Some(eb) => self.check_stmts(eb, &mut flow_else, allow_break_label),
                        None => TailOutcome::SafeLiveOut,
                    };
                    if out_else == TailOutcome::Unsafe {
                        return TailOutcome::Unsafe;
                    }
                    if out_then == TailOutcome::Killed && out_else == TailOutcome::Killed {
                        return TailOutcome::Killed;
                    }
                    match (out_then, out_else) {
                        (TailOutcome::Killed, TailOutcome::SafeLiveOut) => *flow = flow_else,
                        (TailOutcome::SafeLiveOut, TailOutcome::Killed) => *flow = flow_then,
                        _ => {
                            flow_then.retain(|k| flow_else.contains(k));
                            *flow = flow_then;
                        }
                    }
                }
                Stmt::Switch(disc, cases) => {
                    let all_ascii_cases = cases
                        .iter()
                        .all(|c| c.tests.iter().all(|t| self.is_ascii(t, flow)));
                    let disc_ok = (all_ascii_cases
                        && matches!(disc, Expr::Ident(n) if n == self.target))
                        || self.expr_reads_safe(disc, flow);
                    if !disc_ok {
                        return TailOutcome::Unsafe;
                    }
                    let mut written = BTreeSet::new();
                    for c in cases {
                        collect_written_locals(&c.body, &mut written);
                    }
                    let base_flow: BTreeSet<String> = flow.difference(&written).cloned().collect();
                    let has_default = cases.iter().any(|c| c.tests.is_empty());
                    let mut all_killed = has_default;
                    for (idx, c) in cases.iter().enumerate() {
                        // A non-last case with an empty body is a pure case label fallthrough
                        // (`case "A": case "B": { ... }`).
                        if c.body.is_empty() && idx + 1 < cases.len() {
                            continue;
                        }
                        if !all_ascii_cases
                            && !c.tests.iter().all(|t| self.expr_reads_safe(t, &base_flow))
                        {
                            return TailOutcome::Unsafe;
                        }
                        let mut case_flow = base_flow.clone();
                        let outcome = self.check_stmts(&c.body, &mut case_flow, None);
                        match outcome {
                            TailOutcome::Unsafe => return TailOutcome::Unsafe,
                            TailOutcome::Killed => {}
                            TailOutcome::SafeLiveOut => all_killed = false,
                        }
                    }
                    *flow = base_flow;
                    if all_killed {
                        return TailOutcome::Killed;
                    }
                }
                Stmt::Labeled(lbl, inner) => {
                    let mut written = BTreeSet::new();
                    collect_written_locals(std::slice::from_ref(inner.as_ref()), &mut written);
                    let mut inner_flow = flow.clone();
                    let outcome = self.check_stmts(
                        std::slice::from_ref(inner.as_ref()),
                        &mut inner_flow,
                        Some(lbl.as_str()),
                    );
                    if outcome == TailOutcome::Unsafe {
                        return TailOutcome::Unsafe;
                    }
                    flow.retain(|k| !written.contains(k));
                    if outcome == TailOutcome::Killed {
                        return TailOutcome::Killed;
                    }
                }
                Stmt::Block(inner) => {
                    let mut written = BTreeSet::new();
                    collect_written_locals(inner, &mut written);
                    let mut inner_flow = flow.clone();
                    let outcome = self.check_stmts(inner, &mut inner_flow, allow_break_label);
                    if outcome == TailOutcome::Unsafe {
                        return TailOutcome::Unsafe;
                    }
                    flow.retain(|k| !written.contains(k));
                    if outcome == TailOutcome::Killed {
                        return TailOutcome::Killed;
                    }
                }
                _ => return TailOutcome::Unsafe,
            }
        }
        TailOutcome::SafeLiveOut
    }
}

struct LiveRangeCtx<'a> {
    locals: &'a BTreeSet<String>,
    captured: &'a BTreeSet<String>,
    const_ascii: &'a BTreeSet<String>,
    ascii_statics: &'a BTreeSet<String>,
    shadowed: &'a BTreeSet<String>,
}

fn elide_live_range_bstr_in_block(
    stmts: &mut Vec<Stmt>,
    ctx: &LiveRangeCtx<'_>,
    in_loop: bool,
    outer_tail_safe: bool,
) {
    let mut flow = BTreeSet::new();
    let mut i = 0;
    while i < stmts.len() {
        let mut elide_action: Option<Option<Expr>> = None;
        if let Stmt::ExprStmt(Expr::Assign(lhs, rhs)) = &stmts[i] {
            if let Expr::Ident(target) = lhs.as_ref() {
                if ctx.locals.contains(target) && !ctx.captured.contains(target) {
                    if let Some(arg) = unwrap_bstr_in_call(rhs) {
                        let env = LiveRangeEnv {
                            target,
                            locals: ctx.locals,
                            captured: ctx.captured,
                            const_ascii: ctx.const_ascii,
                            ascii_statics: ctx.ascii_statics,
                            shadowed: ctx.shadowed,
                        };
                        let mut tail_flow = flow.clone();
                        tail_flow.remove(target);
                        let outcome = env.check_stmts(&stmts[i + 1..], &mut tail_flow, None);
                        let safe = match outcome {
                            TailOutcome::Killed => true,
                            TailOutcome::SafeLiveOut => !in_loop && outer_tail_safe,
                            TailOutcome::Unsafe => false,
                        };
                        if safe {
                            let is_self = matches!(&arg, Expr::Ident(a) if a == target);
                            elide_action = Some(if is_self { None } else { Some(arg) });
                        }
                    }
                }
            }
        }
        if let Some(replacement) = elide_action {
            match replacement {
                None => {
                    stmts.remove(i);
                    continue;
                }
                Some(arg) => {
                    if let Stmt::ExprStmt(Expr::Assign(_, rhs)) = &mut stmts[i] {
                        **rhs = arg;
                    }
                }
            }
        }
        let next_outer_safe = outer_tail_safe && i + 1 == stmts.len();
        match &mut stmts[i] {
            Stmt::ExprStmt(Expr::Assign(lhs, rhs)) => {
                if let Expr::Ident(n) = lhs.as_ref() {
                    if ctx.locals.contains(n) && !ctx.captured.contains(n) {
                        if is_ascii_expr(
                            rhs,
                            ctx.const_ascii,
                            &flow,
                            ctx.ascii_statics,
                            ctx.shadowed,
                        ) {
                            flow.insert(n.clone());
                        } else {
                            flow.remove(n);
                        }
                    }
                }
            }
            Stmt::If(_, then_b, else_b) => {
                let mut written = BTreeSet::new();
                collect_written_locals(then_b, &mut written);
                if let Some(eb) = else_b {
                    collect_written_locals(eb, &mut written);
                }
                elide_live_range_bstr_in_block(then_b, ctx, in_loop, next_outer_safe);
                if let Some(eb) = else_b {
                    elide_live_range_bstr_in_block(eb, ctx, in_loop, next_outer_safe);
                }
                flow.retain(|k| !written.contains(k));
            }
            Stmt::Block(inner) => {
                let mut written = BTreeSet::new();
                collect_written_locals(inner, &mut written);
                elide_live_range_bstr_in_block(inner, ctx, in_loop, next_outer_safe);
                flow.retain(|k| !written.contains(k));
            }
            Stmt::Labeled(_, inner) => {
                let mut written = BTreeSet::new();
                collect_written_locals(std::slice::from_ref(inner.as_ref()), &mut written);
                if let Stmt::Block(block) = inner.as_mut() {
                    elide_live_range_bstr_in_block(block, ctx, in_loop, next_outer_safe);
                }
                flow.retain(|k| !written.contains(k));
            }
            Stmt::While(_, body) | Stmt::LoopForever(_, body) => {
                let mut written = BTreeSet::new();
                collect_written_locals(body, &mut written);
                elide_live_range_bstr_in_block(body, ctx, true, false);
                flow.retain(|k| !written.contains(k));
            }
            Stmt::Switch(_, cases) => {
                let mut written = BTreeSet::new();
                for c in cases.iter() {
                    collect_written_locals(&c.body, &mut written);
                }
                for c in cases.iter_mut() {
                    elide_live_range_bstr_in_block(&mut c.body, ctx, in_loop, false);
                }
                flow.retain(|k| !written.contains(k));
            }
            other => {
                let mut written = BTreeSet::new();
                collect_written_locals(std::slice::from_ref(other), &mut written);
                flow.retain(|k| !written.contains(k));
            }
        }
        i += 1;
    }
}

/// Elides `__rt.bstr_in(X)` when the bound local (and any pure copy aliases of it) is ONLY
/// compared via `===`/`!==`/`switch` against all-ASCII string literals (`c < 128`),
/// hoisted module-level ASCII static constants (`$ms$...` / `$ms$...[0]`), or
/// flow-proven / single-assignment const ASCII string locals (`F = "ASCII"` / `F = ["ASCII"][0]`
/// / `F = $ms$...[0]`).
#[cfg(test)]
pub(in crate::lower::bstr) fn elide_ascii_only_bstr_in(body: &mut Vec<Stmt>) {
    let empty = BTreeSet::new();
    elide_ascii_only_bstr_in_with_statics(body, &[], &empty);
}

pub(in crate::lower::bstr) fn elide_ascii_only_bstr_in_with_statics(
    body: &mut Vec<Stmt>,
    params: &[String],
    ascii_statics: &BTreeSet<String>,
) {
    let mut locals = BTreeSet::new();
    collect_fn_locals(body, &mut locals);
    if locals.is_empty() {
        return;
    }
    let mut captured = BTreeSet::new();
    collect_closure_captured(body, &locals, &mut captured);
    let mut shadowed = locals.clone();
    shadowed.extend(params.iter().cloned());
    let const_ascii = collect_const_ascii_locals(body, &locals, ascii_statics, &shadowed);
    let mut scan = AsciiInScan {
        locals: &locals,
        captured: &captured,
        const_ascii: &const_ascii,
        flow_ascii: BTreeSet::new(),
        ascii_statics,
        shadowed: &shadowed,
        in_closure: false,
        info: BTreeMap::new(),
    };
    scan.visit_stmts(body);
    let mut info = scan.info;
    propagate_bad_copies(&mut info);
    let elided: BTreeSet<String> = info
        .into_iter()
        .filter(|(_, v)| !v.bad && v.bstr_in_writes >= 1)
        .map(|(k, _)| k)
        .collect();
    if !elided.is_empty() {
        AsciiInRewriter(&elided).visit_stmts_mut(body);
    }
    let ctx = LiveRangeCtx {
        locals: &locals,
        captured: &captured,
        const_ascii: &const_ascii,
        ascii_statics,
        shadowed: &shadowed,
    };
    elide_live_range_bstr_in_block(body, &ctx, false, true);
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use super::elide_ascii_only_bstr_in_with_statics;
    use crate::jsast::{self, BinOp, Stmt, SwitchCase};

    fn render(stmts: &[Stmt]) -> String {
        jsast::program_to_string(stmts)
    }

    #[test]
    fn elides_bstr_in_across_reused_ascii_temp_and_self_reassignment() {
        let mut statics = BTreeSet::new();
        statics.insert("$H".to_owned());
        statics.insert("$O".to_owned());

        // Mirrors jmespath `$d`: `d` is written multiple times (`a.children` AND `$H[0]`), and `c`
        // is self-reassigned (`c = __rt.bstr_in(c)`) then overwritten in every arm.
        let mut body = vec![
            Stmt::Lets(vec![
                ("c".to_owned(), None),
                ("d".to_owned(), None),
                ("e".to_owned(), None),
            ]),
            jsast::assign_stmt(jsast::id("c"), jsast::member(jsast::id("a"), "type")),
            jsast::assign_stmt(
                jsast::id("e"),
                jsast::binary(
                    BinOp::StrictEq,
                    jsast::unary(jsast::UnOp::TypeOf, jsast::id("c")),
                    jsast::string("string"),
                ),
            ),
            jsast::if_(
                jsast::id("e"),
                vec![
                    jsast::assign_stmt(
                        jsast::id("c"),
                        jsast::rt_call("bstr_in", vec![jsast::id("c")]),
                    ),
                    jsast::if_else(
                        jsast::binary(BinOp::StrictEq, jsast::id("c"), jsast::string("Field")),
                        vec![
                            jsast::assign_stmt(
                                jsast::id("c"),
                                jsast::member(jsast::id("a"), "name"),
                            ),
                            jsast::ret(jsast::index(jsast::id("b"), jsast::id("c"))),
                        ],
                        vec![jsast::switch(
                            jsast::id("c"),
                            vec![
                                SwitchCase {
                                    tests: vec![jsast::string("MultiSelectHash")],
                                    body: vec![
                                        jsast::assign_stmt(
                                            jsast::id("d"),
                                            jsast::index(jsast::id("$H"), jsast::num(0)),
                                        ),
                                        jsast::assign_stmt(
                                            jsast::id("e"),
                                            jsast::binary(
                                                BinOp::StrictEq,
                                                jsast::id("c"),
                                                jsast::id("d"),
                                            ),
                                        ),
                                        jsast::assign_stmt(
                                            jsast::id("d"),
                                            jsast::member(jsast::id("a"), "children"),
                                        ),
                                        jsast::ret(jsast::id("e")),
                                    ],
                                },
                                SwitchCase {
                                    tests: vec![],
                                    body: vec![
                                        jsast::assign_stmt(jsast::id("c"), jsast::null()),
                                        jsast::ret(jsast::id("c")),
                                    ],
                                },
                            ],
                        )],
                    ),
                ],
            ),
        ];

        elide_ascii_only_bstr_in_with_statics(
            &mut body,
            &["a".to_owned(), "b".to_owned()],
            &statics,
        );
        let js = render(&body);
        assert!(
            !js.contains("bstr_in"),
            "expected bstr_in to be elided:\n{js}"
        );
    }

    #[test]
    fn refuses_elision_when_reused_temp_is_non_ascii_at_compare_or_escapes_after() {
        let mut statics = BTreeSet::new();
        statics.insert("$H".to_owned());

        // Case 1: `d = a.children` BEFORE `c === d`, then `d = $H[0]` AFTER.
        let mut body1 = vec![
            Stmt::Lets(vec![("c".to_owned(), None), ("d".to_owned(), None)]),
            jsast::assign_stmt(
                jsast::id("c"),
                jsast::rt_call("bstr_in", vec![jsast::id("raw")]),
            ),
            jsast::assign_stmt(jsast::id("d"), jsast::member(jsast::id("a"), "children")),
            jsast::expr_stmt(jsast::binary(
                BinOp::StrictEq,
                jsast::id("c"),
                jsast::id("d"),
            )),
            jsast::assign_stmt(jsast::id("d"), jsast::index(jsast::id("$H"), jsast::num(0))),
        ];
        elide_ascii_only_bstr_in_with_statics(
            &mut body1,
            &["a".to_owned(), "raw".to_owned()],
            &statics,
        );
        assert!(render(&body1).contains("bstr_in"));

        // Case 2: `c = __rt.bstr_in(c)` is live-out into `return c` on an untaken overwrite path.
        let mut body2 = vec![
            Stmt::Lets(vec![("c".to_owned(), None)]),
            jsast::assign_stmt(jsast::id("c"), jsast::id("raw")),
            jsast::if_(
                jsast::id("flag"),
                vec![
                    jsast::assign_stmt(
                        jsast::id("c"),
                        jsast::rt_call("bstr_in", vec![jsast::id("c")]),
                    ),
                    jsast::if_(
                        jsast::binary(BinOp::StrictEq, jsast::id("c"), jsast::string("Field")),
                        vec![jsast::assign_stmt(jsast::id("c"), jsast::string("ok"))],
                    ),
                ],
            ),
            jsast::ret(jsast::id("c")),
        ];
        elide_ascii_only_bstr_in_with_statics(
            &mut body2,
            &["flag".to_owned(), "raw".to_owned()],
            &statics,
        );
        assert!(render(&body2).contains("bstr_in"));
    }
}
