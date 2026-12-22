//! Call-site `/*#__NOINLINE__*/` tracking and module-level single-use analysis for compact
//! JavaScript printing.

use std::borrow::Borrow;
use std::collections::{BTreeMap, BTreeSet};

use mires_object::opts::EcmaTarget;

use super::super::ast::{
    ArgOrElem, ArrowBody, AssignTarget, Expr, ImportSpecifiers, Stmt, SwitchCase,
};
use super::raw_stmt_compact_len;

/// Standard Rollup/Terser/esbuild call-site annotation preventing downstream minifiers from
/// inlining an intentionally out-of-line single-use function into a per-call anonymous IIFE.
/// Stripped to 0 bytes by Terser and valid in ES5/ES2018+.
pub(super) const NOINLINE_COMMENT: &str = "/*#__NOINLINE__*/";

/// Minimum statement count or compact byte size for a single-use top-level function to be
/// protected with [`NOINLINE_COMMENT`] even when it contains no loop.
const NOINLINE_MIN_STMTS: usize = 15;
const NOINLINE_MIN_BYTES: usize = 400;

/// Active call-site `/*#__NOINLINE__*/` tracking state for compact program printing.
///
/// Installed on [`super::Printer`] only when printing a compact program with `emit_noinline`
/// enabled, bundling the module-level declaration/callee sets and lexical scope stack so inactive
/// printers carry no correlated mode flags or stale counters.
pub(super) struct NoinlineTracker {
    module_decls: BTreeSet<String>,
    noinline_callees: BTreeSet<String>,
    local_scopes: Vec<BTreeSet<String>>,
    arrow_depth: usize,
    in_top_level_fn: bool,
}

impl NoinlineTracker {
    pub(super) fn for_program<S: Borrow<Stmt>>(items: &[S], target: EcmaTarget) -> Self {
        let (module_decls, noinline_callees) = collect_module_noinline_callees(items, target);
        Self {
            module_decls,
            noinline_callees,
            local_scopes: Vec::new(),
            arrow_depth: 0,
            in_top_level_fn: false,
        }
    }

    /// Enters a function declaration body if scope tracking is needed, returning the saved
    /// `in_top_level_fn` flag to pass back to [`Self::exit_function_decl`].
    pub(super) fn enter_function_decl(&mut self, params: &[String], body: &[Stmt]) -> Option<bool> {
        if self.noinline_callees.is_empty() && !stmts_have_arrow(body) {
            return None;
        }
        let mut scope = BTreeSet::new();
        for p in params {
            scope.insert(p.clone());
        }
        collect_block_local_decls(body, &mut scope);
        self.local_scopes.push(scope);
        Some(std::mem::replace(&mut self.in_top_level_fn, true))
    }

    pub(super) fn exit_function_decl(&mut self, prev_top: bool) {
        self.local_scopes.pop();
        self.in_top_level_fn = prev_top;
    }

    /// Enters an arrow function body, returning whether a lexical scope frame was pushed for
    /// [`Self::exit_arrow`].
    pub(super) fn enter_arrow(&mut self, params: &[String], body: &ArrowBody) -> bool {
        let mut scope = BTreeSet::new();
        for p in params {
            scope.insert(p.clone());
        }
        if let ArrowBody::Block(stmts) = body {
            collect_block_local_decls(stmts, &mut scope);
        }
        self.arrow_depth += 1;
        if !scope.is_empty() {
            self.local_scopes.push(scope);
            true
        } else {
            false
        }
    }

    pub(super) fn exit_arrow(&mut self, pushed_scope: bool) {
        self.arrow_depth -= 1;
        if pushed_scope {
            self.local_scopes.pop();
        }
    }

    pub(super) fn should_emit_call(&self, callee: &Expr) -> bool {
        let Expr::Ident(name) = callee else {
            return false;
        };
        if self.is_local_ident(name) {
            return false;
        }
        if self.noinline_callees.contains(name.as_str()) {
            return true;
        }
        self.in_top_level_fn
            && self.arrow_depth > 0
            && !self.module_decls.contains(name.as_str())
            && !is_js_builtin_or_rt(name)
    }

    fn is_local_ident(&self, name: &str) -> bool {
        self.local_scopes.iter().any(|scope| scope.contains(name))
    }
}

fn is_js_builtin_or_rt(name: &str) -> bool {
    name == "__rt"
        || name.starts_with("_$")
        || matches!(
            name,
            "Array"
                | "ArrayBuffer"
                | "BigInt"
                | "BigInt64Array"
                | "BigUint64Array"
                | "Boolean"
                | "Buffer"
                | "CompressionStream"
                | "DataView"
                | "Date"
                | "DecompressionStream"
                | "Error"
                | "EvalError"
                | "Float32Array"
                | "Float64Array"
                | "Function"
                | "Infinity"
                | "Int16Array"
                | "Int32Array"
                | "Int8Array"
                | "JSON"
                | "Map"
                | "Math"
                | "NaN"
                | "Number"
                | "Object"
                | "Promise"
                | "Proxy"
                | "RangeError"
                | "ReferenceError"
                | "Reflect"
                | "RegExp"
                | "Set"
                | "String"
                | "Symbol"
                | "SyntaxError"
                | "TextDecoder"
                | "TextEncoder"
                | "TypeError"
                | "URIError"
                | "Uint16Array"
                | "Uint32Array"
                | "Uint8Array"
                | "Uint8ClampedArray"
                | "WeakMap"
                | "WeakSet"
                | "arguments"
                | "atob"
                | "btoa"
                | "clearInterval"
                | "clearTimeout"
                | "console"
                | "decodeURI"
                | "decodeURIComponent"
                | "encodeURI"
                | "encodeURIComponent"
                | "eval"
                | "fetch"
                | "globalThis"
                | "isFinite"
                | "isNaN"
                | "parseFloat"
                | "parseInt"
                | "performance"
                | "queueMicrotask"
                | "setInterval"
                | "setTimeout"
                | "structuredClone"
                | "undefined"
        )
}

fn collect_block_local_decls(stmts: &[Stmt], out: &mut BTreeSet<String>) {
    let mut stack: Vec<&Stmt> = stmts.iter().collect();
    while let Some(stmt) = stack.pop() {
        match stmt {
            Stmt::Let(name, _) | Stmt::Const(name, _) | Stmt::FunctionDecl { name, .. } => {
                out.insert(name.clone());
            }
            Stmt::Lets(decls) => {
                for (name, _) in decls {
                    out.insert(name.clone());
                }
            }
            Stmt::If(_, then, els) => {
                stack.extend(then.iter());
                if let Some(els) = els {
                    stack.extend(els.iter());
                }
            }
            Stmt::Switch(_, cases) => {
                for case in cases {
                    match case {
                        SwitchCase::Default { body } | SwitchCase::Cases { body, .. } => {
                            stack.extend(body.iter());
                        }
                    }
                }
            }
            Stmt::Labeled(_, inner) => stack.push(inner),
            Stmt::LoopForever(body) | Stmt::While(_, body) | Stmt::Block(body) => {
                stack.extend(body.iter());
            }
            Stmt::TryCatch {
                body,
                binding,
                handler,
            } => {
                out.insert(binding.clone());
                stack.extend(body.iter());
                stack.extend(handler.iter());
            }
            Stmt::ExprStmt(_)
            | Stmt::Return(_)
            | Stmt::Continue(_)
            | Stmt::Break(_)
            | Stmt::Throw(_)
            | Stmt::Import { .. }
            | Stmt::Comment(_)
            | Stmt::Loc(_) => {}
        }
    }
}

fn stmts_have_arrow(stmts: &[Stmt]) -> bool {
    let mut stmt_stack: Vec<&Stmt> = stmts.iter().collect();
    let mut expr_stack: Vec<&Expr> = Vec::new();
    while !stmt_stack.is_empty() || !expr_stack.is_empty() {
        if let Some(expr) = expr_stack.pop() {
            match expr {
                Expr::Arrow(..) => return true,
                Expr::Num(_)
                | Expr::BigInt(_)
                | Expr::Str(_)
                | Expr::Bool(_)
                | Expr::Undefined
                | Expr::Null
                | Expr::Ident(_)
                | Expr::Raw(_) => {}
                Expr::Member(obj, _) | Expr::Unary(_, obj) => expr_stack.push(obj),
                Expr::Index(a, b) | Expr::Binary(_, a, b) => {
                    expr_stack.push(a);
                    expr_stack.push(b);
                }
                Expr::Call(callee, args) | Expr::New(callee, args) => {
                    expr_stack.push(callee);
                    for a in args {
                        match a {
                            ArgOrElem::Value(e) | ArgOrElem::Spread(e) => expr_stack.push(e),
                        }
                    }
                }
                Expr::Assign(t, v) | Expr::CompoundAssign(_, t, v) => {
                    match t {
                        AssignTarget::Ident(_) => {}
                        AssignTarget::Member { object, .. } => expr_stack.push(object),
                        AssignTarget::Index(obj, idx) => {
                            expr_stack.push(obj);
                            expr_stack.push(idx);
                        }
                    }
                    expr_stack.push(v);
                }
                Expr::Cond(t, c, a) => {
                    expr_stack.push(t);
                    expr_stack.push(c);
                    expr_stack.push(a);
                }
                Expr::Object(entries) => {
                    for (_, v) in entries {
                        expr_stack.push(v);
                    }
                }
                Expr::Array(items) => {
                    for it in items {
                        match it {
                            ArgOrElem::Value(e) | ArgOrElem::Spread(e) => expr_stack.push(e),
                        }
                    }
                }
                Expr::Seq(items) => expr_stack.extend(items.iter()),
            }
            continue;
        }
        if let Some(stmt) = stmt_stack.pop() {
            match stmt {
                Stmt::ExprStmt(e) | Stmt::Const(_, e) | Stmt::Throw(e) => expr_stack.push(e),
                Stmt::Let(_, Some(e)) | Stmt::Return(Some(e)) => expr_stack.push(e),
                Stmt::Lets(decls) => {
                    for (_, init) in decls {
                        if let Some(e) = init {
                            expr_stack.push(e);
                        }
                    }
                }
                Stmt::If(test, then, els) => {
                    expr_stack.push(test);
                    stmt_stack.extend(then.iter());
                    if let Some(els) = els {
                        stmt_stack.extend(els.iter());
                    }
                }
                Stmt::Switch(disc, cases) => {
                    expr_stack.push(disc);
                    for case in cases {
                        match case {
                            SwitchCase::Default { body } => stmt_stack.extend(body.iter()),
                            SwitchCase::Cases { first, rest, body } => {
                                expr_stack.push(first);
                                expr_stack.extend(rest.iter());
                                stmt_stack.extend(body.iter());
                            }
                        }
                    }
                }
                Stmt::Labeled(_, inner) => stmt_stack.push(inner),
                Stmt::LoopForever(body) | Stmt::Block(body) => stmt_stack.extend(body.iter()),
                Stmt::While(test, body) => {
                    expr_stack.push(test);
                    stmt_stack.extend(body.iter());
                }
                Stmt::TryCatch { body, handler, .. } => {
                    stmt_stack.extend(body.iter());
                    stmt_stack.extend(handler.iter());
                }
                Stmt::FunctionDecl { body, .. } => stmt_stack.extend(body.iter()),
                Stmt::Let(_, None)
                | Stmt::Return(None)
                | Stmt::Continue(_)
                | Stmt::Break(_)
                | Stmt::Import { .. }
                | Stmt::Comment(_)
                | Stmt::Loc(_) => {}
            }
        }
    }
    false
}

fn stmts_have_loop(stmts: &[Stmt]) -> bool {
    let mut stack: Vec<&Stmt> = stmts.iter().collect();
    while let Some(stmt) = stack.pop() {
        match stmt {
            Stmt::While(..) | Stmt::LoopForever(..) => return true,
            Stmt::If(_, then, els) => {
                stack.extend(then.iter());
                if let Some(els) = els {
                    stack.extend(els.iter());
                }
            }
            Stmt::Switch(_, cases) => {
                for case in cases {
                    match case {
                        SwitchCase::Default { body } | SwitchCase::Cases { body, .. } => {
                            stack.extend(body.iter());
                        }
                    }
                }
            }
            Stmt::Labeled(_, inner) => stack.push(inner),
            Stmt::Block(body) => stack.extend(body.iter()),
            Stmt::TryCatch { body, handler, .. } => {
                stack.extend(body.iter());
                stack.extend(handler.iter());
            }
            Stmt::FunctionDecl { .. }
            | Stmt::ExprStmt(_)
            | Stmt::Let(..)
            | Stmt::Lets(_)
            | Stmt::Const(..)
            | Stmt::Return(_)
            | Stmt::Continue(_)
            | Stmt::Break(_)
            | Stmt::Throw(_)
            | Stmt::Import { .. }
            | Stmt::Comment(_)
            | Stmt::Loc(_) => {}
        }
    }
    false
}

fn count_stmts_capped(stmts: &[Stmt], cap: usize) -> usize {
    let mut count = 0usize;
    let mut stack: Vec<&Stmt> = stmts.iter().collect();
    while let Some(stmt) = stack.pop() {
        if matches!(stmt, Stmt::Comment(_) | Stmt::Loc(_)) {
            continue;
        }
        count += 1;
        if count >= cap {
            return count;
        }
        match stmt {
            Stmt::If(_, then, els) => {
                stack.extend(then.iter());
                if let Some(els) = els {
                    stack.extend(els.iter());
                }
            }
            Stmt::Switch(_, cases) => {
                for case in cases {
                    match case {
                        SwitchCase::Default { body } | SwitchCase::Cases { body, .. } => {
                            stack.extend(body.iter());
                        }
                    }
                }
            }
            Stmt::Labeled(_, inner) => stack.push(inner),
            Stmt::LoopForever(body) | Stmt::While(_, body) | Stmt::Block(body) => {
                stack.extend(body.iter());
            }
            Stmt::TryCatch { body, handler, .. } => {
                stack.extend(body.iter());
                stack.extend(handler.iter());
            }
            Stmt::FunctionDecl { body, .. } => stack.extend(body.iter()),
            Stmt::ExprStmt(_)
            | Stmt::Let(..)
            | Stmt::Lets(_)
            | Stmt::Const(..)
            | Stmt::Return(_)
            | Stmt::Continue(_)
            | Stmt::Break(_)
            | Stmt::Throw(_)
            | Stmt::Import { .. }
            | Stmt::Comment(_)
            | Stmt::Loc(_) => {}
        }
    }
    count
}

#[derive(Default)]
struct TopFnUseStats {
    direct_calls: usize,
    non_call_refs: usize,
    called_in_arrow: bool,
    self_called: bool,
}

enum ScanWork<'a> {
    Stmt(&'a Stmt),
    Expr(&'a Expr),
    PopScope,
    PopArrow,
    PopOwnerFn(Option<&'a str>),
}

type TopFnTable<'a> = BTreeMap<&'a str, (&'a Stmt, &'a [Stmt])>;

fn collect_module_top_decls<'a, S: Borrow<Stmt>>(
    items: &'a [S],
) -> (BTreeSet<String>, TopFnTable<'a>) {
    let mut module_decls: BTreeSet<String> = BTreeSet::new();
    let mut top_fns: TopFnTable<'a> = BTreeMap::new();
    for item in items {
        let stmt = item.borrow();
        match stmt {
            Stmt::FunctionDecl { name, body, .. } => {
                module_decls.insert(name.clone());
                top_fns.insert(name.as_str(), (stmt, body.as_slice()));
            }
            Stmt::Let(name, _) | Stmt::Const(name, _) => {
                module_decls.insert(name.clone());
            }
            Stmt::Lets(decls) => {
                for (name, _) in decls {
                    module_decls.insert(name.clone());
                }
            }
            Stmt::Import { specifiers, .. } => match specifiers {
                ImportSpecifiers::Namespace(name) => {
                    module_decls.insert(name.clone());
                }
                ImportSpecifiers::Named(names) => {
                    for (_, local) in names {
                        module_decls.insert(local.clone());
                    }
                }
            },
            _ => {}
        }
    }
    (module_decls, top_fns)
}

/// Iterative work-stack AST pass tracking lexical scopes, arrow depth, and direct/non-call
/// references to top-level functions.
struct NoinlineScan<'a, 'b> {
    top_fns: &'b TopFnTable<'a>,
    stats: BTreeMap<&'a str, TopFnUseStats>,
    scopes: Vec<BTreeSet<String>>,
    arrow_depth: usize,
    owner_fn: Option<&'a str>,
    work: Vec<ScanWork<'a>>,
}

impl<'a, 'b> NoinlineScan<'a, 'b> {
    fn run<S: Borrow<Stmt>>(
        top_fns: &'b TopFnTable<'a>,
        items: &'a [S],
    ) -> BTreeMap<&'a str, TopFnUseStats> {
        let mut scan = Self {
            top_fns,
            stats: BTreeMap::new(),
            scopes: Vec::new(),
            arrow_depth: 0,
            owner_fn: None,
            work: items
                .iter()
                .rev()
                .map(|item| ScanWork::Stmt(item.borrow()))
                .collect(),
        };
        while let Some(task) = scan.work.pop() {
            match task {
                ScanWork::PopScope => {
                    scan.scopes.pop();
                }
                ScanWork::PopArrow => {
                    scan.arrow_depth -= 1;
                }
                ScanWork::PopOwnerFn(prev) => {
                    scan.owner_fn = prev;
                }
                ScanWork::Stmt(stmt) => scan.step_stmt(stmt),
                ScanWork::Expr(expr) => scan.step_expr(expr),
            }
        }
        scan.stats
    }

    fn is_shadowed(&self, ident: &str) -> bool {
        self.scopes.iter().any(|scope| scope.contains(ident))
    }

    fn step_stmt(&mut self, stmt: &'a Stmt) {
        match stmt {
            Stmt::FunctionDecl { name, params, body } => {
                let prev_owner = self.owner_fn;
                if self.scopes.is_empty() {
                    self.owner_fn = Some(name.as_str());
                    self.work.push(ScanWork::PopOwnerFn(prev_owner));
                }
                let mut scope = BTreeSet::new();
                for p in params {
                    scope.insert(p.clone());
                }
                collect_block_local_decls(body, &mut scope);
                self.scopes.push(scope);
                self.work.push(ScanWork::PopScope);
                for s in body.iter().rev() {
                    self.work.push(ScanWork::Stmt(s));
                }
            }
            Stmt::ExprStmt(e) | Stmt::Const(_, e) | Stmt::Throw(e) => {
                self.work.push(ScanWork::Expr(e));
            }
            Stmt::Let(_, Some(e)) | Stmt::Return(Some(e)) => {
                self.work.push(ScanWork::Expr(e));
            }
            Stmt::Lets(decls) => {
                for (_, init) in decls.iter().rev() {
                    if let Some(e) = init {
                        self.work.push(ScanWork::Expr(e));
                    }
                }
            }
            Stmt::If(test, then, els) => {
                if let Some(els) = els {
                    for s in els.iter().rev() {
                        self.work.push(ScanWork::Stmt(s));
                    }
                }
                for s in then.iter().rev() {
                    self.work.push(ScanWork::Stmt(s));
                }
                self.work.push(ScanWork::Expr(test));
            }
            Stmt::Switch(disc, cases) => {
                for case in cases.iter().rev() {
                    match case {
                        SwitchCase::Default { body } => {
                            for s in body.iter().rev() {
                                self.work.push(ScanWork::Stmt(s));
                            }
                        }
                        SwitchCase::Cases { first, rest, body } => {
                            for s in body.iter().rev() {
                                self.work.push(ScanWork::Stmt(s));
                            }
                            for e in rest.iter().rev() {
                                self.work.push(ScanWork::Expr(e));
                            }
                            self.work.push(ScanWork::Expr(first));
                        }
                    }
                }
                self.work.push(ScanWork::Expr(disc));
            }
            Stmt::Labeled(_, inner) => self.work.push(ScanWork::Stmt(inner)),
            Stmt::LoopForever(body) | Stmt::Block(body) => {
                for s in body.iter().rev() {
                    self.work.push(ScanWork::Stmt(s));
                }
            }
            Stmt::While(test, body) => {
                for s in body.iter().rev() {
                    self.work.push(ScanWork::Stmt(s));
                }
                self.work.push(ScanWork::Expr(test));
            }
            Stmt::TryCatch { body, handler, .. } => {
                for s in handler.iter().rev() {
                    self.work.push(ScanWork::Stmt(s));
                }
                for s in body.iter().rev() {
                    self.work.push(ScanWork::Stmt(s));
                }
            }
            Stmt::Let(_, None)
            | Stmt::Return(None)
            | Stmt::Continue(_)
            | Stmt::Break(_)
            | Stmt::Import { .. }
            | Stmt::Comment(_)
            | Stmt::Loc(_) => {}
        }
    }

    fn step_expr(&mut self, expr: &'a Expr) {
        match expr {
            Expr::Ident(ident) => {
                let s = ident.as_str();
                if self.top_fns.contains_key(s) && !self.is_shadowed(s) {
                    let entry = self.stats.entry(s).or_default();
                    entry.non_call_refs += 1;
                    if self.owner_fn == Some(s) {
                        entry.self_called = true;
                    }
                }
            }
            Expr::Call(callee, args) => {
                for arg in args.iter().rev() {
                    self.work.push(ScanWork::Expr(arg.expr()));
                }
                if let Expr::Ident(ident) = callee.as_ref() {
                    let s = ident.as_str();
                    if self.top_fns.contains_key(s) && !self.is_shadowed(s) {
                        let entry = self.stats.entry(s).or_default();
                        entry.direct_calls += 1;
                        if self.arrow_depth > 0 {
                            entry.called_in_arrow = true;
                        }
                        if self.owner_fn == Some(s) {
                            entry.self_called = true;
                        }
                    }
                } else {
                    self.work.push(ScanWork::Expr(callee));
                }
            }
            Expr::New(callee, args) => {
                for arg in args.iter().rev() {
                    self.work.push(ScanWork::Expr(arg.expr()));
                }
                self.work.push(ScanWork::Expr(callee));
            }
            Expr::Arrow(params, body) => {
                let mut scope = BTreeSet::new();
                for p in params {
                    scope.insert(p.clone());
                }
                if let ArrowBody::Block(stmts) = body {
                    collect_block_local_decls(stmts, &mut scope);
                }
                self.arrow_depth += 1;
                self.work.push(ScanWork::PopArrow);
                if !scope.is_empty() {
                    self.scopes.push(scope);
                    self.work.push(ScanWork::PopScope);
                }
                match body {
                    ArrowBody::Expr(e) => self.work.push(ScanWork::Expr(e)),
                    ArrowBody::Block(stmts) => {
                        for s in stmts.iter().rev() {
                            self.work.push(ScanWork::Stmt(s));
                        }
                    }
                }
            }
            Expr::Assign(target, value) | Expr::CompoundAssign(_, target, value) => {
                self.work.push(ScanWork::Expr(value));
                match target {
                    AssignTarget::Ident(ident) => {
                        let s = ident.as_str();
                        if self.top_fns.contains_key(s) && !self.is_shadowed(s) {
                            self.stats.entry(s).or_default().non_call_refs += 1;
                        }
                    }
                    AssignTarget::Member { object, .. } => self.work.push(ScanWork::Expr(object)),
                    AssignTarget::Index(obj, idx) => {
                        self.work.push(ScanWork::Expr(idx));
                        self.work.push(ScanWork::Expr(obj));
                    }
                }
            }
            Expr::Member(obj, _) | Expr::Unary(_, obj) => self.work.push(ScanWork::Expr(obj)),
            Expr::Index(a, b) | Expr::Binary(_, a, b) => {
                self.work.push(ScanWork::Expr(b));
                self.work.push(ScanWork::Expr(a));
            }
            Expr::Cond(t, c, a) => {
                self.work.push(ScanWork::Expr(a));
                self.work.push(ScanWork::Expr(c));
                self.work.push(ScanWork::Expr(t));
            }
            Expr::Object(entries) => {
                for (_, v) in entries.iter().rev() {
                    self.work.push(ScanWork::Expr(v));
                }
            }
            Expr::Array(items) => {
                for it in items.iter().rev() {
                    self.work.push(ScanWork::Expr(it.expr()));
                }
            }
            Expr::Seq(items) => {
                for e in items.iter().rev() {
                    self.work.push(ScanWork::Expr(e));
                }
            }
            Expr::Num(_)
            | Expr::BigInt(_)
            | Expr::Str(_)
            | Expr::Bool(_)
            | Expr::Undefined
            | Expr::Null
            | Expr::Raw(_) => {}
        }
    }
}

fn select_noinline_callees(
    top_fns: TopFnTable<'_>,
    stats: &BTreeMap<&str, TopFnUseStats>,
    target: EcmaTarget,
) -> BTreeSet<String> {
    let mut noinline = BTreeSet::new();
    for (name, (decl, body)) in top_fns {
        let Some(st) = stats.get(name) else {
            continue;
        };
        if st.direct_calls != 1 || st.non_call_refs != 0 || st.self_called {
            continue;
        }
        let worth_protecting = st.called_in_arrow
            || stmts_have_loop(body)
            || count_stmts_capped(body, NOINLINE_MIN_STMTS) >= NOINLINE_MIN_STMTS
            || raw_stmt_compact_len(decl, target) >= NOINLINE_MIN_BYTES;
        if worth_protecting {
            noinline.insert(name.to_owned());
        }
    }
    noinline
}

fn collect_module_noinline_callees<S: Borrow<Stmt>>(
    items: &[S],
    target: EcmaTarget,
) -> (BTreeSet<String>, BTreeSet<String>) {
    let (module_decls, top_fns) = collect_module_top_decls(items);
    if top_fns.is_empty() || items.len() <= 1 {
        return (module_decls, BTreeSet::new());
    }
    let stats = NoinlineScan::run(&top_fns, items);
    let noinline = select_noinline_callees(top_fns, &stats, target);
    (module_decls, noinline)
}
