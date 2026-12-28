//! General post-lowering JavaScript AST cleanup passes:
//! - unread local write & pure bare expression elimination (`eliminate_dead_local_writes`);
//! - ephemeral `__rt.box` deref collapse (`collapse_ephemeral_rt_box_deref`);
//! - single-slot array cell unboxing (`unbox_single_slot_array_locals*`).

use std::collections::{HashMap, HashSet};

use mires_jsast::jsast::{
    self, walk_assign_target, walk_assign_target_mut, walk_expr, walk_expr_mut, walk_stmt,
    walk_stmt_mut, ArgOrElem, AssignTarget, Expr, Stmt, Visit, VisitMut,
};
use mires_jsast::ptr;
use mires_runtime::rt_helper::ShimHelper;

use super::super::ast_util::{self, rt_shim_call, TypedArrayKind};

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
/// declarations are already in `body`. Also unboxes non-escaping leading formal-parameter cells
/// (`a = [a]` -> `a`) so functions without leading `let x = []` declarations still unbox them.
pub(super) fn eliminate_dead_local_writes_in_body(params: &[String], body: &mut Vec<Stmt>) {
    unbox_single_slot_param_cells(body, params);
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

fn match_rt_box_call(expr: &Expr) -> Option<&Expr> {
    match rt_shim_call(expr) {
        Some((ShimHelper::Box, [ArgOrElem::Value(inner)])) => Some(inner),
        _ => None,
    }
}

fn match_box_slot_deref_name(expr: &Expr) -> Option<&str> {
    let Expr::Index(buf, off) = expr else {
        return None;
    };
    let name = ast_util::ident_member(buf, ptr::BUF)?;
    (ast_util::ident_member(off, ptr::OFF) == Some(name)).then_some(name)
}

fn collect_closure_idents_and_raw(stmts: &[Stmt]) -> (HashSet<String>, bool) {
    struct Scan {
        in_closure: bool,
        closure_idents: HashSet<String>,
        has_raw: bool,
    }
    impl Visit for Scan {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            if let Stmt::FunctionDecl { body, .. } = stmt {
                let prev = self.in_closure;
                self.in_closure = true;
                self.visit_stmts(body);
                self.in_closure = prev;
                return;
            }
            walk_stmt(self, stmt);
        }
        fn visit_expr(&mut self, expr: &Expr) {
            match expr {
                Expr::Raw(_) => {
                    self.has_raw = true;
                }
                Expr::Ident(name) => {
                    if self.in_closure {
                        self.closure_idents.insert(name.clone());
                    }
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
        fn visit_assign_target(&mut self, target: &AssignTarget) {
            if let AssignTarget::Ident(name) = target {
                if self.in_closure {
                    self.closure_idents.insert(name.clone());
                }
            } else {
                walk_assign_target(self, target);
            }
        }
    }
    let mut scan = Scan {
        in_closure: false,
        closure_idents: HashSet::new(),
        has_raw: false,
    };
    scan.visit_stmts(stmts);
    (scan.closure_idents, scan.has_raw)
}

fn try_collapse_seq_rt_box_for(expr: &mut Expr, expected_tmp: Option<&str>) -> bool {
    let Expr::Seq(items) = expr else {
        return false;
    };
    if items.len() < 2 {
        return false;
    }
    let n = items.len();
    let ok = matches!(
        (&items[n - 2], &items[n - 1]),
        (Expr::Assign(AssignTarget::Ident(tmp), rhs), deref)
            if expected_tmp.is_none_or(|e| e == tmp.as_str())
                && match_rt_box_call(rhs).is_some()
                && match_box_slot_deref_name(deref) == Some(tmp.as_str())
    );
    if !ok {
        return false;
    }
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
    true
}

/// Walks `rhs` of `lhs = rhs` in reverse JS evaluation order to collapse
/// `(lhs = __rt.box(inner), lhs.$b[lhs.$o])` -> `inner` whenever `lhs` is never read again before
/// the enclosing assignment overwrites `lhs`.
fn collapse_overwritten_box_in_rhs(expr: &mut Expr, lhs: &str, lhs_read_later: &mut bool) {
    match expr {
        Expr::Object(entries) => {
            for (_, val) in entries.iter_mut().rev() {
                collapse_overwritten_box_in_rhs(val, lhs, lhs_read_later);
            }
        }
        Expr::Array(items) => {
            for item in items.iter_mut().rev() {
                match item {
                    ArgOrElem::Value(val) => {
                        collapse_overwritten_box_in_rhs(val, lhs, lhs_read_later);
                    }
                    ArgOrElem::Spread(val) => {
                        if ast_util::expr_mentions_ident(val, lhs) {
                            *lhs_read_later = true;
                        }
                    }
                }
            }
        }
        Expr::Seq(_) => {
            if !*lhs_read_later {
                let _ = try_collapse_seq_rt_box_for(expr, Some(lhs));
            }
            if ast_util::expr_mentions_ident(expr, lhs) {
                *lhs_read_later = true;
            }
        }
        other => {
            if ast_util::expr_mentions_ident(other, lhs) {
                *lhs_read_later = true;
            }
        }
    }
}

fn collapse_overwritten_rt_box_stmts(
    stmts: &mut [Stmt],
    all_locals: &HashSet<String>,
    closure_idents: &HashSet<String>,
    in_try: bool,
) {
    for stmt in stmts.iter_mut() {
        match stmt {
            Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(lhs), rhs))
                if !in_try
                    && all_locals.contains(lhs.as_str())
                    && !closure_idents.contains(lhs.as_str()) =>
            {
                let mut lhs_read_later = false;
                collapse_overwritten_box_in_rhs(rhs, lhs.as_str(), &mut lhs_read_later);
            }
            Stmt::Block(b) | Stmt::While(_, b) | Stmt::LoopForever(b) => {
                collapse_overwritten_rt_box_stmts(b, all_locals, closure_idents, in_try);
            }
            Stmt::If(_, tb, eb) => {
                collapse_overwritten_rt_box_stmts(tb, all_locals, closure_idents, in_try);
                if let Some(eb) = eb {
                    collapse_overwritten_rt_box_stmts(eb, all_locals, closure_idents, in_try);
                }
            }
            Stmt::Switch(_, cases) => {
                for case in cases {
                    collapse_overwritten_rt_box_stmts(
                        case.body_mut(),
                        all_locals,
                        closure_idents,
                        in_try,
                    );
                }
            }
            Stmt::Labeled(_, inner) => match inner.as_mut() {
                Stmt::Block(b) | Stmt::While(_, b) | Stmt::LoopForever(b) => {
                    collapse_overwritten_rt_box_stmts(b, all_locals, closure_idents, in_try);
                }
                Stmt::Switch(_, cases) => {
                    for case in cases {
                        collapse_overwritten_rt_box_stmts(
                            case.body_mut(),
                            all_locals,
                            closure_idents,
                            in_try,
                        );
                    }
                }
                _ => {}
            },
            Stmt::TryCatch { body, handler, .. } => {
                collapse_overwritten_rt_box_stmts(body, all_locals, closure_idents, true);
                collapse_overwritten_rt_box_stmts(handler, all_locals, closure_idents, in_try);
            }
            _ => {}
        }
    }
}

#[derive(Default)]
struct BoxStmtUsage {
    writes: usize,
    box_defs: usize,
    deref_reads: usize,
    other: usize,
}

fn is_readonly_box_callee(callee: &Expr, allow_panic: bool) -> bool {
    (allow_panic && ast_util::is_panic_callee(callee))
        || ast_util::is_pure_math_callee(callee)
        || matches!(
            ast_util::rt_shim_member(callee),
            Some(
                ShimHelper::Sfp
                    | ShimHelper::SliceFromParts
                    | ShimHelper::Unwindow
                    | ShimHelper::BstrBytes
                    | ShimHelper::BstrBytesConst
                    | ShimHelper::AddrDiff
                    | ShimHelper::PtrAlignMask
                    | ShimHelper::PtrIsNull
            )
        )
}

fn is_box_inner_atom(expr: &Expr) -> bool {
    matches!(expr, Expr::Ident(_))
        || matches!(expr, Expr::Member(obj, _) if matches!(obj.as_ref(), Expr::Ident(_)))
}

fn box_stmt_count_derefs(stmt: &Stmt, name: &str) -> usize {
    struct Counter<'a>(&'a str, usize);
    impl Visit for Counter<'_> {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            if !matches!(stmt, Stmt::FunctionDecl { .. }) {
                walk_stmt(self, stmt);
            }
        }
        fn visit_expr(&mut self, expr: &Expr) {
            if match_box_slot_deref_name(expr) == Some(self.0) {
                self.1 += 1;
                return;
            }
            if !matches!(expr, Expr::Arrow(..)) {
                walk_expr(self, expr);
            }
        }
    }
    let mut c = Counter(name, 0);
    c.visit_stmt(stmt);
    c.1
}

/// Checks in exact JS left-to-right evaluation order that while `remaining > 0` reads of
/// `target.$b[target.$o]` remain, no write to `deps`, no heap write (`obj.p =` / `arr[i] =` that
/// could alias `_boxes.get(inner)`), and no non-readonly call/constructor executes.
fn expr_safe_before_box_reads(
    expr: &Expr,
    target: &str,
    deps: &[String],
    in_try: bool,
    remaining: &mut usize,
) -> bool {
    if *remaining == 0 {
        return true;
    }
    if match_box_slot_deref_name(expr) == Some(target) {
        *remaining -= 1;
        return true;
    }
    match expr {
        Expr::Num(_)
        | Expr::BigInt(_)
        | Expr::Str(_)
        | Expr::Bool(_)
        | Expr::Undefined
        | Expr::Null
        | Expr::Ident(_) => true,
        Expr::Raw(_) | Expr::Arrow(..) => false,
        Expr::Unary(_, inner) | Expr::Member(inner, _) => {
            expr_safe_before_box_reads(inner, target, deps, in_try, remaining)
        }
        Expr::Index(obj, key) => {
            expr_safe_before_box_reads(obj, target, deps, in_try, remaining)
                && expr_safe_before_box_reads(key, target, deps, in_try, remaining)
        }
        Expr::Binary(op, l, r) => {
            if matches!(
                op,
                mires_jsast::jsast::BinOp::And | mires_jsast::jsast::BinOp::Or
            ) {
                return expr_has_no_clobber_for_box(expr, deps, in_try);
            }
            expr_safe_before_box_reads(l, target, deps, in_try, remaining)
                && expr_safe_before_box_reads(r, target, deps, in_try, remaining)
        }
        Expr::Cond(..) => expr_has_no_clobber_for_box(expr, deps, in_try),
        Expr::Array(items) => items
            .iter()
            .all(|item| expr_safe_before_box_reads(item.expr(), target, deps, in_try, remaining)),
        Expr::Object(entries) => entries
            .iter()
            .all(|(_, val)| expr_safe_before_box_reads(val, target, deps, in_try, remaining)),
        Expr::Seq(items) => items
            .iter()
            .all(|item| expr_safe_before_box_reads(item, target, deps, in_try, remaining)),
        Expr::Call(callee, args) => {
            if !expr_safe_before_box_reads(callee, target, deps, in_try, remaining) {
                return false;
            }
            for arg in args {
                if !expr_safe_before_box_reads(arg.expr(), target, deps, in_try, remaining) {
                    return false;
                }
            }
            *remaining == 0 || is_readonly_box_callee(callee, !in_try)
        }
        Expr::New(callee, args) => {
            if !expr_safe_before_box_reads(callee, target, deps, in_try, remaining) {
                return false;
            }
            for arg in args {
                if !expr_safe_before_box_reads(arg.expr(), target, deps, in_try, remaining) {
                    return false;
                }
            }
            *remaining == 0
        }
        Expr::Assign(lhs, rhs) => match lhs {
            AssignTarget::Ident(id) => {
                if !expr_safe_before_box_reads(rhs, target, deps, in_try, remaining) {
                    return false;
                }
                *remaining == 0 || !deps.iter().any(|d| d == id)
            }
            AssignTarget::Member { object: obj, .. } => {
                if !expr_safe_before_box_reads(obj, target, deps, in_try, remaining)
                    || !expr_safe_before_box_reads(rhs, target, deps, in_try, remaining)
                {
                    return false;
                }
                *remaining == 0
            }
            AssignTarget::Index(obj, key) => {
                if !expr_safe_before_box_reads(obj, target, deps, in_try, remaining)
                    || !expr_safe_before_box_reads(key, target, deps, in_try, remaining)
                    || !expr_safe_before_box_reads(rhs, target, deps, in_try, remaining)
                {
                    return false;
                }
                *remaining == 0
            }
        },
        Expr::CompoundAssign(_, lhs, rhs) => match lhs {
            AssignTarget::Ident(id) => {
                if !expr_safe_before_box_reads(rhs, target, deps, in_try, remaining) {
                    return false;
                }
                *remaining == 0 || !deps.iter().any(|d| d == id)
            }
            AssignTarget::Member { object: obj, .. } => {
                expr_safe_before_box_reads(obj, target, deps, in_try, remaining)
                    && expr_safe_before_box_reads(rhs, target, deps, in_try, remaining)
                    && *remaining == 0
            }
            AssignTarget::Index(obj, key) => {
                expr_safe_before_box_reads(obj, target, deps, in_try, remaining)
                    && expr_safe_before_box_reads(key, target, deps, in_try, remaining)
                    && expr_safe_before_box_reads(rhs, target, deps, in_try, remaining)
                    && *remaining == 0
            }
        },
    }
}

fn expr_has_no_clobber_for_box(expr: &Expr, deps: &[String], in_try: bool) -> bool {
    !jsast::any_expr(expr, |e| match e {
        Expr::Raw(_) | Expr::New(..) => true,
        Expr::Call(c, _) => !is_readonly_box_callee(c, !in_try),
        Expr::Assign(lhs, _) | Expr::CompoundAssign(_, lhs, _) => match lhs {
            AssignTarget::Ident(id) => deps.iter().any(|d| d == id),
            AssignTarget::Member { .. } | AssignTarget::Index(..) => true,
        },
        _ => false,
    })
}

fn stmt_has_no_clobber_for_box(stmt: &Stmt, deps: &[String], in_try: bool) -> bool {
    struct Check<'a> {
        deps: &'a [String],
        in_try: bool,
        clobbered: bool,
    }
    impl Visit for Check<'_> {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            if self.clobbered {
                return;
            }
            match stmt {
                Stmt::Let(n, init) => {
                    if self.deps.iter().any(|d| d == n) {
                        self.clobbered = true;
                        return;
                    }
                    if let Some(e) = init {
                        self.visit_expr(e);
                    }
                }
                Stmt::Const(n, e) => {
                    if self.deps.iter().any(|d| d == n) {
                        self.clobbered = true;
                        return;
                    }
                    self.visit_expr(e);
                }
                Stmt::Lets(decls) => {
                    for (n, init) in decls {
                        if self.deps.iter().any(|d| d == n) {
                            self.clobbered = true;
                            return;
                        }
                        if let Some(e) = init {
                            self.visit_expr(e);
                        }
                    }
                }
                Stmt::TryCatch {
                    body,
                    binding,
                    handler,
                } => {
                    if self.deps.iter().any(|d| d == binding) {
                        self.clobbered = true;
                        return;
                    }
                    let prev = self.in_try;
                    self.in_try = true;
                    self.visit_stmts(body);
                    self.in_try = prev;
                    self.visit_stmts(handler);
                }
                Stmt::FunctionDecl { name, .. } => {
                    if self.deps.iter().any(|d| d == name) {
                        self.clobbered = true;
                    }
                }
                _ => walk_stmt(self, stmt),
            }
        }
        fn visit_expr(&mut self, expr: &Expr) {
            if self.clobbered {
                return;
            }
            match expr {
                Expr::Raw(_) | Expr::New(..) => {
                    self.clobbered = true;
                }
                Expr::Arrow(..) => {}
                Expr::Call(c, _) => {
                    if !is_readonly_box_callee(c, !self.in_try) {
                        self.clobbered = true;
                        return;
                    }
                    walk_expr(self, expr);
                }
                Expr::Assign(lhs, rhs) | Expr::CompoundAssign(_, lhs, rhs) => {
                    match lhs {
                        AssignTarget::Ident(id) => {
                            if self.deps.iter().any(|d| d == id) {
                                self.clobbered = true;
                                return;
                            }
                        }
                        AssignTarget::Member { .. } | AssignTarget::Index(..) => {
                            self.clobbered = true;
                            return;
                        }
                    }
                    self.visit_expr(rhs);
                }
                _ => walk_expr(self, expr),
            }
        }
    }
    let mut check = Check {
        deps,
        in_try,
        clobbered: false,
    };
    check.visit_stmt(stmt);
    !check.clobbered
}

fn stmt_safe_for_box_last(
    stmt: &Stmt,
    target: &str,
    deps: &[String],
    inner_is_ident: bool,
    reads_in_last: usize,
    in_try: bool,
) -> bool {
    let mut remaining = reads_in_last;
    match stmt {
        Stmt::ExprStmt(expr)
        | Stmt::Let(_, Some(expr))
        | Stmt::Const(_, expr)
        | Stmt::Return(Some(expr))
        | Stmt::Throw(expr) => {
            expr_safe_before_box_reads(expr, target, deps, in_try, &mut remaining) && remaining == 0
        }
        other => inner_is_ident && stmt_has_no_clobber_for_box(other, deps, in_try),
    }
}

fn replace_box_derefs_in_stmts(stmts: &mut [Stmt], name: &str, replacement: &Expr) {
    struct Replacer<'a>(&'a str, &'a Expr);
    impl VisitMut for Replacer<'_> {
        fn visit_stmt_mut(&mut self, stmt: &mut Stmt) {
            if !matches!(stmt, Stmt::FunctionDecl { .. }) {
                walk_stmt_mut(self, stmt);
            }
        }
        fn visit_expr_mut(&mut self, expr: &mut Expr) {
            if match_box_slot_deref_name(expr) == Some(self.0) {
                *expr = self.1.clone();
                return;
            }
            if !matches!(expr, Expr::Arrow(..)) {
                walk_expr_mut(self, expr);
            }
        }
    }
    Replacer(name, replacement).visit_stmts_mut(stmts);
}

fn scan_ephemeral_rt_box_usage(
    body: &[Stmt],
    locals: &HashSet<String>,
) -> Option<HashMap<String, usize>> {
    let mut usage: HashMap<&str, BoxStmtUsage> = HashMap::with_capacity(locals.len());
    for name in locals {
        usage.insert(name.as_str(), BoxStmtUsage::default());
    }
    struct Scan<'a> {
        usage: HashMap<&'a str, BoxStmtUsage>,
        in_closure: bool,
        has_raw: bool,
    }
    impl Visit for Scan<'_> {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            match stmt {
                Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(n), rhs)) if !self.in_closure => {
                    if let Some(u) = self.usage.get_mut(n.as_str()) {
                        u.writes += 1;
                        if u.writes == 1 && u.other == 0 && match_rt_box_call(rhs).is_some() {
                            u.box_defs += 1;
                        }
                    }
                    self.visit_expr(rhs);
                }
                Stmt::Let(n, init) => {
                    if let Some(u) = self.usage.get_mut(n.as_str()) {
                        if self.in_closure {
                            u.other += 1;
                        } else if let Some(rhs) = init {
                            u.writes += 1;
                            if u.writes == 1 && u.other == 0 && match_rt_box_call(rhs).is_some() {
                                u.box_defs += 1;
                            }
                        }
                    }
                    if let Some(rhs) = init {
                        self.visit_expr(rhs);
                    }
                }
                Stmt::Lets(decls) => {
                    for (n, init) in decls {
                        if let Some(u) = self.usage.get_mut(n.as_str()) {
                            if self.in_closure || init.is_some() {
                                u.other += 1;
                            }
                        }
                        if let Some(rhs) = init {
                            self.visit_expr(rhs);
                        }
                    }
                }
                Stmt::Const(n, rhs) => {
                    if let Some(u) = self.usage.get_mut(n.as_str()) {
                        u.other += 1;
                    }
                    self.visit_expr(rhs);
                }
                Stmt::TryCatch {
                    body,
                    binding,
                    handler,
                } => {
                    if let Some(u) = self.usage.get_mut(binding.as_str()) {
                        u.other += 1;
                    }
                    self.visit_stmts(body);
                    self.visit_stmts(handler);
                }
                Stmt::FunctionDecl { name, body, .. } => {
                    if let Some(u) = self.usage.get_mut(name.as_str()) {
                        u.other += 1;
                    }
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
                if let Some(u) = self.usage.get_mut(n.as_str()) {
                    u.other += 1;
                }
            } else {
                walk_assign_target(self, target);
            }
        }
        fn visit_expr(&mut self, expr: &Expr) {
            if matches!(expr, Expr::Raw(_)) {
                self.has_raw = true;
                return;
            }
            if !self.in_closure {
                if let Expr::Call(callee, args) = expr {
                    if let Some(n) = match_box_slot_deref_name(callee) {
                        if let Some(u) = self.usage.get_mut(n) {
                            u.other += 1;
                        }
                    } else {
                        self.visit_expr(callee);
                    }
                    for arg in args {
                        self.visit_expr(arg.expr());
                    }
                    return;
                }
                if let Some(n) = match_box_slot_deref_name(expr) {
                    if let Some(u) = self.usage.get_mut(n) {
                        u.deref_reads += 1;
                        return;
                    }
                }
            }
            match expr {
                Expr::Ident(n) => {
                    if let Some(u) = self.usage.get_mut(n.as_str()) {
                        u.other += 1;
                    }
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
    let mut scan = Scan {
        usage,
        in_closure: false,
        has_raw: false,
    };
    scan.visit_stmts(body);
    if scan.has_raw {
        return None;
    }
    Some(
        scan.usage
            .into_iter()
            .filter(|(_, u)| u.writes == 1 && u.box_defs == 1 && u.deref_reads >= 1 && u.other == 0)
            .map(|(n, u)| (n.to_owned(), u.deref_reads))
            .collect(),
    )
}

fn walk_fold_ephemeral_rt_box_stmts(
    stmts: &mut Vec<Stmt>,
    eligible: &HashMap<String, usize>,
    in_try: bool,
    changed: &mut bool,
) {
    let mut i = 0;
    while i < stmts.len() {
        let matched = match &stmts[i] {
            Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(n), rhs)) => {
                eligible.get(n.as_str()).and_then(|&total| {
                    match_rt_box_call(rhs).map(|inner| (n.clone(), total, inner.clone()))
                })
            }
            Stmt::Let(n, Some(rhs)) => eligible.get(n.as_str()).and_then(|&total| {
                match_rt_box_call(rhs).map(|inner| (n.clone(), total, inner.clone()))
            }),
            _ => None,
        };
        let Some((name, total_reads, inner)) = matched else {
            i += 1;
            continue;
        };
        let inner_is_ident = matches!(inner, Expr::Ident(_));
        let inner_ok = if inner_is_ident {
            true
        } else if is_box_inner_atom(&inner) || is_strictly_pure_expr(&inner) {
            total_reads == 1
        } else {
            false
        };
        if !inner_ok {
            i += 1;
            continue;
        }
        let mut deps = Vec::new();
        visit_expr_idents(&inner, &mut |id| {
            if !deps.iter().any(|d| d == id) {
                deps.push(id.to_owned());
            }
        });
        let (mut last_use, mut seen, mut reads_in_last) = (None, 0usize, 0usize);
        for (j, s) in stmts.iter().enumerate().skip(i + 1) {
            let c = box_stmt_count_derefs(s, &name);
            if c > 0 {
                seen += c;
                last_use = Some(j);
                reads_in_last = c;
                if seen == total_reads {
                    break;
                }
            }
        }
        if let Some(last) = last_use {
            let mid_ok = stmts[i + 1..last]
                .iter()
                .all(|s| stmt_has_no_clobber_for_box(s, &deps, in_try));
            let last_ok = mid_ok
                && seen == total_reads
                && stmt_safe_for_box_last(
                    &stmts[last],
                    &name,
                    &deps,
                    inner_is_ident,
                    reads_in_last,
                    in_try,
                );
            if last_ok {
                replace_box_derefs_in_stmts(&mut stmts[i + 1..=last], &name, &inner);
                stmts.remove(i);
                *changed = true;
                continue;
            }
        }
        i += 1;
    }
    for stmt in stmts.iter_mut() {
        match stmt {
            Stmt::Block(b) | Stmt::While(_, b) | Stmt::LoopForever(b) => {
                walk_fold_ephemeral_rt_box_stmts(b, eligible, in_try, changed);
            }
            Stmt::If(_, tb, eb) => {
                walk_fold_ephemeral_rt_box_stmts(tb, eligible, in_try, changed);
                if let Some(eb) = eb {
                    walk_fold_ephemeral_rt_box_stmts(eb, eligible, in_try, changed);
                }
            }
            Stmt::Switch(_, cases) => {
                for case in cases {
                    walk_fold_ephemeral_rt_box_stmts(case.body_mut(), eligible, in_try, changed);
                }
            }
            Stmt::Labeled(_, inner) => match inner.as_mut() {
                Stmt::Block(b) | Stmt::While(_, b) | Stmt::LoopForever(b) => {
                    walk_fold_ephemeral_rt_box_stmts(b, eligible, in_try, changed);
                }
                Stmt::Switch(_, cases) => {
                    for case in cases {
                        walk_fold_ephemeral_rt_box_stmts(
                            case.body_mut(),
                            eligible,
                            in_try,
                            changed,
                        );
                    }
                }
                _ => {}
            },
            Stmt::TryCatch { body, handler, .. } => {
                walk_fold_ephemeral_rt_box_stmts(body, eligible, true, changed);
                walk_fold_ephemeral_rt_box_stmts(handler, eligible, in_try, changed);
            }
            _ => {}
        }
    }
}

fn fold_ephemeral_rt_box_stmts(body: &mut Vec<Stmt>, locals: &HashSet<String>) {
    for _round in 0..2 {
        let Some(eligible) = scan_ephemeral_rt_box_usage(body, locals) else {
            return;
        };
        if eligible.is_empty() {
            return;
        }
        let mut changed = false;
        walk_fold_ephemeral_rt_box_stmts(body, &eligible, false, &mut changed);
        if !changed {
            break;
        }
    }
}

/// Collapses ephemeral `__rt.box` derefs into `inner`:
/// 1. Inline `(tmp = __rt.box(inner), tmp.$b[tmp.$o])` when `tmp` is a single-use local or
///    immediately overwritten by the enclosing assignment `tmp = { ... }` with no intervening read;
/// 2. Separate-statement `tmp = __rt.box(inner); ... tmp.$b[tmp.$o]` when `tmp` never escapes and
///    no intervening heap write, call, or dependency clobber precedes the last `tmp.$b[tmp.$o]`.
pub(super) fn collapse_ephemeral_rt_box_deref(
    body: &mut Vec<Stmt>,
    uninit_locals: &HashSet<String>,
    all_locals: &HashSet<String>,
) {
    let mentions = tally_local_ident_mentions(body, uninit_locals);
    if mentions.values().any(|&c| c == 3) {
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
                let target_ok = match &items[n - 2] {
                    Expr::Assign(AssignTarget::Ident(tmp), _) => {
                        self.0.get(tmp.as_str()).copied() == Some(3)
                    }
                    _ => false,
                };
                if target_ok {
                    let _ = try_collapse_seq_rt_box_for(expr, None);
                }
            }
        }
        Collapser(&mentions).visit_stmts_mut(body);
    }

    let (closure_idents, has_raw) = collect_closure_idents_and_raw(body);
    if !has_raw && !all_locals.is_empty() {
        collapse_overwritten_rt_box_stmts(body, all_locals, &closure_idents, false);
    }

    let mut stmt_candidates = uninit_locals.clone();
    for stmt in body.iter() {
        if let Stmt::Let(n, Some(rhs)) = stmt {
            if match_rt_box_call(rhs).is_some() {
                stmt_candidates.insert(n.clone());
            }
        }
    }
    if !stmt_candidates.is_empty() {
        fold_ephemeral_rt_box_stmts(body, &stmt_candidates);
    }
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
fn scan_unbox_eligible(stmts: &[Stmt], states: HashMap<&str, u8>) -> HashSet<String> {
    scan_unbox_eligible_inner(stmts, states, false)
}

fn scan_unbox_eligible_inner(
    stmts: &[Stmt],
    mut states: HashMap<&str, u8>,
    reject_arguments: bool,
) -> HashSet<String> {
    struct UnboxScan<'a> {
        states: HashMap<&'a str, u8>,
        in_closure: bool,
        reject_arguments: bool,
        aborted: bool,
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
                if self.reject_arguments && name == "arguments" {
                    self.aborted = true;
                }
                self.mark_disq(name);
                return;
            }
            walk_assign_target(self, target);
        }

        fn visit_expr(&mut self, expr: &Expr) {
            if matches!(expr, Expr::Raw(_)) {
                self.aborted = true;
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
                Expr::Ident(name) => {
                    if self.reject_arguments && name == "arguments" {
                        self.aborted = true;
                    }
                    self.mark_disq(name);
                }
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
        reject_arguments,
        aborted: false,
    };
    scan.visit_stmts(stmts);
    if scan.aborted {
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

fn match_param_self_cell_assign(stmt: &Stmt) -> Option<&str> {
    let Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(lhs), rhs)) = stmt else {
        return None;
    };
    let Expr::Array(items) = rhs.as_ref() else {
        return None;
    };
    match items.as_slice() {
        [ArgOrElem::Value(Expr::Ident(rhs_id))] if rhs_id == lhs => Some(lhs.as_str()),
        _ => None,
    }
}

/// Unboxes non-escaping leading formal-parameter single-slot array cells (`param = [param];`)
/// into plain scalar parameter uses (`param[0]` -> `param`) when `param` is a unique formal
/// parameter with no prior reads/writes, never reassigned, never captured in a closure, never
/// called as a method receiver (`param[0]()`), and never used as a bare identifier.
fn unbox_single_slot_param_cells(body: &mut Vec<Stmt>, params: &[String]) {
    if params.is_empty() || body.is_empty() {
        return;
    }
    let decl_end = body
        .iter()
        .take_while(|s| matches!(s, Stmt::Let(..) | Stmt::Lets(_) | Stmt::Const(..)))
        .count();

    let (prefix_end, param_assigns, unbox) = {
        let mut prefix_end = decl_end;
        let mut seen_prefix: HashSet<&str> = HashSet::new();
        let mut param_assigns: Vec<(usize, String)> = Vec::new();
        while prefix_end < body.len() {
            let stmt = &body[prefix_end];
            if matches!(stmt, Stmt::Loc(_) | Stmt::Comment(_)) {
                prefix_end += 1;
                continue;
            }
            let Some(p) = match_param_self_cell_assign(stmt) else {
                break;
            };
            if !seen_prefix.insert(p) {
                break;
            }
            param_assigns.push((prefix_end, p.to_owned()));
            prefix_end += 1;
        }
        if param_assigns.is_empty() {
            return;
        }

        let mut param_counts: HashMap<&str, usize> = HashMap::with_capacity(params.len());
        for p in params {
            *param_counts.entry(p.as_str()).or_default() += 1;
        }
        let mut declared: HashSet<&str> = HashSet::new();
        for stmt in &body[..decl_end] {
            match stmt {
                Stmt::Let(n, _) | Stmt::Const(n, _) => {
                    declared.insert(n.as_str());
                }
                Stmt::Lets(ds) => {
                    for (n, _) in ds {
                        declared.insert(n.as_str());
                    }
                }
                _ => {}
            }
        }

        let mut states: HashMap<&str, u8> = HashMap::new();
        for (_, p) in &param_assigns {
            if p != "arguments"
                && p != "this"
                && param_counts.get(p.as_str()).copied() == Some(1)
                && !declared.contains(p.as_str())
            {
                states.insert(p.as_str(), UNBOX_EMPTY);
            }
        }
        if states.is_empty() {
            return;
        }

        let mut decl_has_arguments = false;
        for stmt in &body[..decl_end] {
            match stmt {
                Stmt::Let(_, Some(expr)) | Stmt::Const(_, expr) => {
                    visit_expr_idents(expr, &mut |id| {
                        if id == "arguments" {
                            decl_has_arguments = true;
                        }
                        states.remove(id);
                    });
                }
                Stmt::Lets(ds) => {
                    for (_, init) in ds {
                        if let Some(expr) = init {
                            visit_expr_idents(expr, &mut |id| {
                                if id == "arguments" {
                                    decl_has_arguments = true;
                                }
                                states.remove(id);
                            });
                        }
                    }
                }
                _ => {}
            }
            if decl_has_arguments || states.is_empty() {
                return;
            }
        }

        let unbox = scan_unbox_eligible_inner(&body[prefix_end..], states, true);
        (prefix_end, param_assigns, unbox)
    };
    if unbox.is_empty() {
        return;
    }

    rewrite_unboxed_single_slot_cells(&mut body[prefix_end..], &unbox);
    for (idx, p) in param_assigns.into_iter().rev() {
        if unbox.contains(&p) {
            body.remove(idx);
        }
    }
}

/// Post-SROA counterpart of [`unbox_single_slot_array_locals`] operating on leading `Let`/`Lets`
/// and leading formal-parameter single-slot cells (`param = [param]`).
pub(super) fn unbox_single_slot_array_locals_in_body(body: &mut Vec<Stmt>, params: &[String]) {
    let decl_end = body
        .iter()
        .take_while(|s| matches!(s, Stmt::Let(..) | Stmt::Lets(_) | Stmt::Const(..)))
        .count();
    let has_any = decl_end > 0
        && body[..decl_end].iter().any(|stmt| match stmt {
            Stmt::Let(_, Some(expr)) => is_single_slot_array_init(expr),
            Stmt::Lets(ds) => ds
                .iter()
                .any(|(_, init)| init.as_ref().is_some_and(is_single_slot_array_init)),
            _ => false,
        });
    if has_any {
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
                                    let flags = if matches!(expr, Expr::Array(xs) if xs.is_empty())
                                    {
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
            if !states.is_empty() {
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
                        break;
                    }
                }
            }
            if states.is_empty() {
                HashSet::new()
            } else {
                scan_unbox_eligible(&body[decl_end..], states)
            }
        };
        if !unbox.is_empty() {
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
    }
    unbox_single_slot_param_cells(body, params);
}

#[cfg(test)]
mod tests {
    use super::super::super::ast_util::call_rt;
    use super::*;

    #[test]
    fn dead_writes_box_collapse_and_unbox() {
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
        let box_locals: HashSet<String> = ["f".to_owned()].into_iter().collect();
        collapse_ephemeral_rt_box_deref(&mut box_body, &box_locals, &box_locals);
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
    }

    #[test]
    fn ephemeral_rt_box_deref_collapses_stmt_and_overwritten_seq_and_fails_closed() {
        // Positive 1: separate-statement `t = __rt.box(x); y = { $p: t.$b[t.$o], $m: v };`
        let mut sep_body = vec![
            jsast::assign_stmt(
                AssignTarget::ident("t"),
                call_rt(ShimHelper::Box, vec![jsast::id("x")]),
            ),
            jsast::assign_stmt(
                AssignTarget::ident("y"),
                jsast::object_of(vec![
                    ("$p", ptr::slot_element(jsast::id("t"))),
                    ("$m", jsast::id("v")),
                ]),
            ),
            Stmt::Return(Some(jsast::id("y"))),
        ];
        let uninit: HashSet<String> = ["t", "y"].into_iter().map(str::to_owned).collect();
        let all: HashSet<String> = ["t", "y", "x", "v"]
            .into_iter()
            .map(str::to_owned)
            .collect();
        collapse_ephemeral_rt_box_deref(&mut sep_body, &uninit, &all);
        let sep_js = jsast::stmt_to_string(&Stmt::Block(sep_body));
        assert!(
            !sep_js.contains("__rt.box") && sep_js.contains("$p: x"),
            "separate-statement ephemeral __rt.box must collapse:\n{sep_js}"
        );

        // Positive 2: separate-statement feeding argument of outer call `return __rt.box_new({ $p: t.$b[t.$o], $m: v });`
        let mut call_arg_body = vec![
            jsast::assign_stmt(
                AssignTarget::ident("t"),
                call_rt(ShimHelper::Box, vec![jsast::id("d")]),
            ),
            Stmt::Return(Some(call_rt(
                ShimHelper::BoxNew,
                vec![jsast::object_of(vec![
                    ("$p", ptr::slot_element(jsast::id("t"))),
                    ("$m", jsast::id("v")),
                ])],
            ))),
        ];
        collapse_ephemeral_rt_box_deref(&mut call_arg_body, &uninit, &all);
        let call_arg_js = jsast::stmt_to_string(&Stmt::Block(call_arg_body));
        assert!(
            !call_arg_js.contains("__rt.box(") && call_arg_js.contains("$p: d"),
            "ephemeral __rt.box read before outer call invocation must collapse:\n{call_arg_js}"
        );

        // Positive 3: overwritten local/param `d = { $p: (d = __rt.box(d), d.$b[d.$o]), $m: v };`
        let mut ovw_body = vec![
            jsast::assign_stmt(AssignTarget::ident("d"), jsast::array(vec![jsast::id("d")])),
            jsast::assign_stmt(
                AssignTarget::ident("d"),
                jsast::object_of(vec![
                    (
                        "$p",
                        Expr::Seq(vec![
                            Expr::Assign(
                                AssignTarget::ident("d"),
                                Box::new(call_rt(ShimHelper::Box, vec![jsast::id("d")])),
                            ),
                            ptr::slot_element(jsast::id("d")),
                        ]),
                    ),
                    ("$m", jsast::id("v")),
                ]),
            ),
            Stmt::Return(Some(jsast::id("d"))),
        ];
        let empty_uninit: HashSet<String> = HashSet::new();
        let param_all: HashSet<String> = ["d", "v"].into_iter().map(str::to_owned).collect();
        collapse_ephemeral_rt_box_deref(&mut ovw_body, &empty_uninit, &param_all);
        let ovw_js = jsast::stmt_to_string(&Stmt::Block(ovw_body));
        assert!(
            !ovw_js.contains("__rt.box") && ovw_js.contains("$p: d"),
            "overwritten enclosing assignment ephemeral __rt.box must collapse:\n{ovw_js}"
        );

        // Negative 1: `t` escapes -> MUST NOT collapse.
        let mut esc_body = vec![
            jsast::assign_stmt(
                AssignTarget::ident("t"),
                call_rt(ShimHelper::Box, vec![jsast::id("x")]),
            ),
            Stmt::ExprStmt(jsast::call(jsast::id("sink"), vec![jsast::id("t")])),
            Stmt::Return(Some(ptr::slot_element(jsast::id("t")))),
        ];
        collapse_ephemeral_rt_box_deref(&mut esc_body, &uninit, &all);
        let esc_js = jsast::stmt_to_string(&Stmt::Block(esc_body));
        assert!(
            esc_js.contains("__rt.box"),
            "escaping __rt.box local MUST NOT collapse:\n{esc_js}"
        );

        // Negative 2: mutated through `$b` (`t.$b[t.$o] = z`) -> MUST NOT collapse.
        let mut mut_slot_body = vec![
            jsast::assign_stmt(
                AssignTarget::ident("t"),
                call_rt(ShimHelper::Box, vec![jsast::id("x")]),
            ),
            jsast::assign_stmt(
                AssignTarget::index(ptr::slot_buf(jsast::id("t")), ptr::slot_off(jsast::id("t"))),
                jsast::id("z"),
            ),
            Stmt::Return(Some(ptr::slot_element(jsast::id("t")))),
        ];
        collapse_ephemeral_rt_box_deref(&mut mut_slot_body, &uninit, &all);
        let mut_slot_js = jsast::stmt_to_string(&Stmt::Block(mut_slot_body));
        assert!(
            mut_slot_js.contains("__rt.box"),
            "mutated __rt.box slot MUST NOT collapse:\n{mut_slot_js}"
        );

        // Negative 3: intervening heap write before `t.$b[t.$o]` -> MUST NOT collapse (`_boxes` aliasing).
        let mut heap_write_body = vec![
            jsast::assign_stmt(
                AssignTarget::ident("t"),
                call_rt(ShimHelper::Box, vec![jsast::id("x")]),
            ),
            jsast::assign_stmt(
                AssignTarget::index(jsast::id("arr"), jsast::num(0.0)),
                jsast::id("z"),
            ),
            Stmt::Return(Some(ptr::slot_element(jsast::id("t")))),
        ];
        collapse_ephemeral_rt_box_deref(&mut heap_write_body, &uninit, &all);
        let heap_write_js = jsast::stmt_to_string(&Stmt::Block(heap_write_body));
        assert!(
            heap_write_js.contains("__rt.box"),
            "intervening heap write before __rt.box read MUST NOT collapse:\n{heap_write_js}"
        );

        // Negative 4: overwritten `d` read later in sibling property `$m: d` -> MUST NOT collapse.
        let mut sibling_read_body = vec![
            jsast::assign_stmt(
                AssignTarget::ident("d"),
                jsast::object_of(vec![
                    (
                        "$p",
                        Expr::Seq(vec![
                            Expr::Assign(
                                AssignTarget::ident("d"),
                                Box::new(call_rt(ShimHelper::Box, vec![jsast::id("d")])),
                            ),
                            ptr::slot_element(jsast::id("d")),
                        ]),
                    ),
                    ("$m", jsast::id("d")),
                ]),
            ),
            Stmt::Return(Some(jsast::id("d"))),
        ];
        collapse_ephemeral_rt_box_deref(&mut sibling_read_body, &empty_uninit, &param_all);
        let sibling_js = jsast::stmt_to_string(&Stmt::Block(sibling_read_body));
        assert!(
            sibling_js.contains("__rt.box"),
            "subsequent sibling read of overwritten local MUST NOT collapse:\n{sibling_js}"
        );
    }

    #[test]
    fn unboxes_non_escaping_formal_param_cells_and_fails_closed() {
        let mk_param_cell =
            |p: &str| jsast::assign_stmt(AssignTarget::ident(p), jsast::array(vec![jsast::id(p)]));

        // 1. Positive (`construct_new_children` shape): `a = [a];` with `Stmt::Loc`, labeled block
        //    `a: { ... break a; }` sharing the parameter name, `a[0]` reads + `a[0] = ...` write,
        //    and an escaping sibling local `F = []` passed as `{ $b: F, $o: 0 }`.
        let orig_body = vec![
            jsast::lets(vec![
                ("out".to_owned(), None),
                ("F".to_owned(), Some(jsast::array(Vec::new()))),
            ]),
            jsast::loc("children.rs", 1, 1),
            mk_param_cell("a"),
            jsast::assign_stmt(
                AssignTarget::index(jsast::id("F"), jsast::num(0.0)),
                jsast::member(jsast::index(jsast::id("a"), jsast::num(0.0)), "depth"),
            ),
            Stmt::Labeled(
                "a".to_owned(),
                Box::new(Stmt::Block(vec![
                    Stmt::If(
                        jsast::id("flag"),
                        vec![
                            jsast::assign_stmt(
                                AssignTarget::index(jsast::id("a"), jsast::num(0.0)),
                                jsast::id("b"),
                            ),
                            Stmt::Break(Some("a".to_owned())),
                        ],
                        None,
                    ),
                    jsast::expr_stmt(jsast::call(
                        jsast::id("sink"),
                        vec![ptr::slot(jsast::id("F"), jsast::num(0.0))],
                    )),
                ])),
            ),
            jsast::assign_stmt(
                AssignTarget::ident("out"),
                jsast::member(jsast::index(jsast::id("a"), jsast::num(0.0)), "depth"),
            ),
            Stmt::Return(Some(jsast::id("out"))),
        ];
        let mut opt_body = orig_body.clone();
        let params = vec!["a".to_owned(), "b".to_owned(), "flag".to_owned()];
        unbox_single_slot_array_locals_in_body(&mut opt_body, &params);
        let opt_fn = Stmt::FunctionDecl {
            name: "param_unbox".to_owned(),
            params: params.clone(),
            body: opt_body,
        };
        let opt_js = jsast::stmt_to_string(&opt_fn);
        assert!(
            !opt_js.contains("a = [a]")
                && !opt_js.contains("a[0]")
                && opt_js.contains("a.depth")
                && opt_js.contains("a = b;")
                && opt_js.contains("F = []"),
            "non-escaping formal param cell must unbox while escaping local F stays boxed:\n{opt_js}"
        );

        // 2. Positive: two leading param cells (`a = [a]; b = [b];`) with zero `let` decls —
        //    non-escaping `a` unboxes while escaping `b` (`{ $b: b, $o: 0 }`) stays boxed.
        let mut multi_body = vec![
            mk_param_cell("a"),
            mk_param_cell("b"),
            jsast::expr_stmt(jsast::call(
                jsast::id("sink"),
                vec![ptr::slot(jsast::id("b"), jsast::num(0.0))],
            )),
            Stmt::Return(Some(jsast::binary(
                mires_jsast::jsast::BinOp::Add,
                jsast::index(jsast::id("a"), jsast::num(0.0)),
                jsast::index(jsast::id("b"), jsast::num(0.0)),
            ))),
        ];
        unbox_single_slot_array_locals_in_body(&mut multi_body, &["a".to_owned(), "b".to_owned()]);
        let multi_js = jsast::stmt_to_string(&Stmt::Block(multi_body));
        assert!(
            !multi_js.contains("a = [a]")
                && !multi_js.contains("a[0]")
                && multi_js.contains("b = [b]")
                && multi_js.contains("b[0]"),
            "non-escaping `a` must unbox while escaping `b` stays boxed:\n{multi_js}"
        );

        // 3. Positive via `eliminate_dead_local_writes_in_body` (no leading `let x = []`).
        let mut dead_entry_body = vec![
            jsast::lets(vec![("r".to_owned(), None)]),
            mk_param_cell("a"),
            jsast::assign_stmt(
                AssignTarget::ident("r"),
                jsast::index(jsast::id("a"), jsast::num(0.0)),
            ),
            Stmt::Return(Some(jsast::id("r"))),
        ];
        eliminate_dead_local_writes_in_body(&["a".to_owned()], &mut dead_entry_body);
        let dead_entry_js = jsast::stmt_to_string(&Stmt::Block(dead_entry_body));
        assert!(
            !dead_entry_js.contains("a = [a]")
                && !dead_entry_js.contains("a[0]")
                && dead_entry_js.contains("r = a;"),
            "eliminate_dead_local_writes_in_body must also unbox param cell without array lets:\n{dead_entry_js}"
        );

        // 4. Negative 1: escaping `{ $b: a, $o: 0 }` MUST NOT unbox.
        let mut neg_slot = vec![
            mk_param_cell("a"),
            jsast::expr_stmt(jsast::call(
                jsast::id("sink"),
                vec![ptr::slot(jsast::id("a"), jsast::num(0.0))],
            )),
            Stmt::Return(Some(jsast::index(jsast::id("a"), jsast::num(0.0)))),
        ];
        unbox_single_slot_array_locals_in_body(&mut neg_slot, &["a".to_owned()]);
        assert!(
            jsast::stmt_to_string(&Stmt::Block(neg_slot)).contains("a = [a]"),
            "param cell escaping via {{ $b: a, $o: 0 }} MUST NOT unbox"
        );

        // 5. Negative 2: closure capture `() => a[0]` MUST NOT unbox.
        let mut neg_closure = vec![
            mk_param_cell("a"),
            Stmt::Return(Some(Expr::Arrow(
                Vec::new(),
                mires_jsast::jsast::ArrowBody::Expr(Box::new(jsast::index(
                    jsast::id("a"),
                    jsast::num(0.0),
                ))),
            ))),
        ];
        unbox_single_slot_array_locals_in_body(&mut neg_closure, &["a".to_owned()]);
        assert!(
            jsast::stmt_to_string(&Stmt::Block(neg_closure)).contains("a = [a]"),
            "param cell captured in closure MUST NOT unbox"
        );

        // 6. Negative 3: conditional reassignment `if (c) a = other;` MUST NOT unbox.
        let mut neg_reassign = vec![
            mk_param_cell("a"),
            Stmt::If(
                jsast::id("c"),
                vec![jsast::assign_stmt(
                    AssignTarget::ident("a"),
                    jsast::id("other"),
                )],
                None,
            ),
            Stmt::Return(Some(jsast::index(jsast::id("a"), jsast::num(0.0)))),
        ];
        unbox_single_slot_array_locals_in_body(
            &mut neg_reassign,
            &["a".to_owned(), "c".to_owned(), "other".to_owned()],
        );
        assert!(
            jsast::stmt_to_string(&Stmt::Block(neg_reassign)).contains("a = [a]"),
            "param cell conditionally reassigned MUST NOT unbox"
        );

        // 7. Negative 4: prior read in leading decl `let x = a; a = [a];` MUST NOT unbox.
        let mut neg_prior_read = vec![
            jsast::let_("x", jsast::id("a")),
            mk_param_cell("a"),
            Stmt::Return(Some(jsast::array(vec![
                jsast::id("x"),
                jsast::index(jsast::id("a"), jsast::num(0.0)),
            ]))),
        ];
        unbox_single_slot_array_locals_in_body(&mut neg_prior_read, &["a".to_owned()]);
        assert!(
            jsast::stmt_to_string(&Stmt::Block(neg_prior_read)).contains("a = [a]"),
            "param read in leading decl before `a = [a]` MUST NOT unbox"
        );

        // 8. Negative 5: method call `a[0]()` (`this === a` semantics) MUST NOT unbox.
        let mut neg_method = vec![
            mk_param_cell("a"),
            Stmt::Return(Some(jsast::call(
                jsast::index(jsast::id("a"), jsast::num(0.0)),
                Vec::new(),
            ))),
        ];
        unbox_single_slot_array_locals_in_body(&mut neg_method, &["a".to_owned()]);
        assert!(
            jsast::stmt_to_string(&Stmt::Block(neg_method)).contains("a = [a]"),
            "direct call `a[0]()` passing `a` as `this` MUST NOT unbox"
        );

        // 9. Negative 6: `arguments` mention MUST fail closed.
        let mut neg_arguments = vec![
            mk_param_cell("a"),
            Stmt::Return(Some(jsast::array(vec![
                jsast::index(jsast::id("a"), jsast::num(0.0)),
                jsast::index(jsast::id("arguments"), jsast::num(0.0)),
            ]))),
        ];
        unbox_single_slot_array_locals_in_body(&mut neg_arguments, &["a".to_owned()]);
        assert!(
            jsast::stmt_to_string(&Stmt::Block(neg_arguments)).contains("a = [a]"),
            "function mentioning `arguments` MUST fail closed"
        );

        // 10. Node.js parity on `param_unbox`.
        let orig_fn = Stmt::FunctionDecl {
            name: "orig_param_unbox".to_owned(),
            params,
            body: orig_body,
        };
        let orig_js = jsast::stmt_to_string(&orig_fn);
        let script = format!(
            r#"
const log = [];
function sink(slot) {{ log.push(slot.$b[slot.$o]); }}
{orig_js}
{opt_js}
for (const [a, b, flag] of [
  [{{ depth: 3 }}, {{ depth: 9 }}, false],
  [{{ depth: 3 }}, {{ depth: 9 }}, true],
]) {{
  log.length = 0;
  const r1 = orig_param_unbox(a, b, flag);
  const l1 = log.slice();
  log.length = 0;
  const r2 = param_unbox(a, b, flag);
  const l2 = log.slice();
  if (r1 !== r2 || JSON.stringify(l1) !== JSON.stringify(l2)) {{
    throw new Error(`param_unbox mismatch: ${{r1}}/${{l1}} vs ${{r2}}/${{l2}}`);
  }}
}}
"#
        );
        let out = std::process::Command::new("node")
            .arg("-e")
            .arg(&script)
            .output()
            .expect("node must run");
        assert!(
            out.status.success(),
            "Node param_unbox parity failed:\n{}\n--- JS ---\n{opt_js}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
}
