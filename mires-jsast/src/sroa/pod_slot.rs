//! `pod_init_slot` Copy-struct swap scalarization for non-escaping 1-element local slot arrays.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use crate::jsast::{
    self, walk_assign_target, walk_assign_target_mut, walk_expr, walk_expr_mut, walk_stmt,
    walk_stmt_mut, ArgOrElem, AssignTarget, Expr, Stmt, Visit, VisitMut,
};

use super::analyze::{identifiers, TryCatchOpaqueCache};
use super::SnapshotSink;

fn is_single_slot_array_init(expr: &Expr) -> bool {
    match expr {
        Expr::Array(elems) => {
            elems.is_empty() || matches!(elems.as_slice(), [ArgOrElem::Value(Expr::Undefined)])
        }
        Expr::New(callee, args) => {
            matches!(callee.as_ref(), Expr::Ident(name) if name == "Array")
                && matches!(args.as_slice(), [ArgOrElem::Value(Expr::Num(n))] if *n == 1.0)
        }
        _ => false,
    }
}

fn is_pure_literal_dag(expr: &Expr) -> bool {
    match expr {
        Expr::Num(_)
        | Expr::RawNum(_)
        | Expr::BigInt(_)
        | Expr::Str(_)
        | Expr::Bool(_)
        | Expr::Null
        | Expr::Undefined => true,
        Expr::Array(items) => items
            .iter()
            .all(|item| item.as_value().is_some_and(is_pure_literal_dag)),
        Expr::Object(entries) => entries.iter().all(|(_, v)| is_pure_literal_dag(v)),
        _ => false,
    }
}

/// Matches `__rt.pod_init_slot({ $b: arr, $o: 0 }, <pure_dag>)` and returns `arr`.
fn match_pod_init_slot_call(expr: &Expr) -> Option<&str> {
    let Expr::Call(callee, args) = expr else {
        return None;
    };
    let Expr::Member(ns, method) = callee.as_ref() else {
        return None;
    };
    if method != "pod_init_slot" || !matches!(ns.as_ref(), Expr::Ident(rt) if rt == "__rt") {
        return None;
    }
    let [ArgOrElem::Value(slot_arg), ArgOrElem::Value(dag_arg)] = args.as_slice() else {
        return None;
    };
    if !is_pure_literal_dag(dag_arg) {
        return None;
    }
    let Expr::Object(entries) = slot_arg else {
        return None;
    };
    if entries.len() != 2 {
        return None;
    }
    let mut arr_name = None;
    let mut zero_off = false;
    for (key, val) in entries {
        if key == crate::ptr::BUF {
            if let Expr::Ident(name) = val {
                arr_name = Some(name.as_str());
            }
        } else if key == crate::ptr::OFF && matches!(val, Expr::Num(n) if *n == 0.0) {
            zero_off = true;
        }
    }
    if zero_off {
        arr_name
    } else {
        None
    }
}

/// Matches `p.$b[p.$o]` on an index pair `(obj, idx)` and returns `p`.
fn match_slot_deref_parts<'a>(obj: &'a Expr, idx: &'a Expr) -> Option<&'a str> {
    let (Expr::Member(b_root, b_prop), Expr::Member(o_root, o_prop)) = (obj, idx) else {
        return None;
    };
    if b_prop != crate::ptr::BUF || o_prop != crate::ptr::OFF {
        return None;
    }
    match (b_root.as_ref(), o_root.as_ref()) {
        (Expr::Ident(a), Expr::Ident(b)) if a == b => Some(a.as_str()),
        _ => None,
    }
}

/// Matches `p.$b[p.$o]` and returns `p`.
fn match_slot_deref(expr: &Expr) -> Option<&str> {
    let Expr::Index(obj, idx) = expr else {
        return None;
    };
    match_slot_deref_parts(obj, idx)
}

/// Matches `p.$b[p.$o]` on an [`AssignTarget`] and returns `p`.
fn match_slot_deref_target(target: &AssignTarget) -> Option<&str> {
    let AssignTarget::Index(obj, idx) = target else {
        return None;
    };
    match_slot_deref_parts(obj, idx)
}

/// Matches `arr[0]` on an index pair `(obj, idx)` and returns `arr`.
fn match_index_zero_parts<'a>(obj: &'a Expr, idx: &'a Expr) -> Option<&'a str> {
    if !matches!(idx, Expr::Num(n) if *n == 0.0) {
        return None;
    }
    match obj {
        Expr::Ident(name) => Some(name.as_str()),
        _ => None,
    }
}

/// Matches `arr[0]` and returns `arr`.
fn match_index_zero(expr: &Expr) -> Option<&str> {
    let Expr::Index(obj, idx) = expr else {
        return None;
    };
    match_index_zero_parts(obj, idx)
}

/// Matches `arr[0]` on an [`AssignTarget`] and returns `arr`.
pub(super) fn match_index_zero_target(target: &AssignTarget) -> Option<&str> {
    let AssignTarget::Index(obj, idx) = target else {
        return None;
    };
    match_index_zero_parts(obj, idx)
}

fn is_definitely_defined(expr: &Expr) -> bool {
    matches!(
        expr,
        Expr::Object(_)
            | Expr::Array(_)
            | Expr::Num(_)
            | Expr::RawNum(_)
            | Expr::BigInt(_)
            | Expr::Str(_)
            | Expr::Bool(_)
            | Expr::Null
            | Expr::New(..)
    )
}

fn is_slot_target_for(
    target: &AssignTarget,
    arr: &str,
    wrappers: &BTreeMap<String, String>,
) -> bool {
    if match_index_zero_target(target) == Some(arr) {
        return true;
    }
    match_slot_deref_target(target)
        .is_some_and(|p| wrappers.get(p).map(String::as_str) == Some(arr))
}

fn expr_mentions_slot_family(expr: &Expr, arr: &str, wrappers: &BTreeMap<String, String>) -> bool {
    struct Finder<'a> {
        arr: &'a str,
        wrappers: &'a BTreeMap<String, String>,
        found: bool,
    }
    impl Visit for Finder<'_> {
        fn visit_expr(&mut self, expr: &Expr) {
            if self.found {
                return;
            }
            if let Expr::Ident(n) = expr {
                if n == self.arr || self.wrappers.get(n).map(String::as_str) == Some(self.arr) {
                    self.found = true;
                }
                return;
            }
            walk_expr(self, expr);
        }
        fn visit_assign_target(&mut self, target: &AssignTarget) {
            if self.found {
                return;
            }
            if let AssignTarget::Ident(n) = target {
                if n == self.arr || self.wrappers.get(n).map(String::as_str) == Some(self.arr) {
                    self.found = true;
                }
                return;
            }
            walk_assign_target(self, target);
        }
        fn visit_stmt(&mut self, stmt: &Stmt) {
            if self.found {
                return;
            }
            walk_stmt(self, stmt);
        }
    }
    let mut f = Finder {
        arr,
        wrappers,
        found: false,
    };
    f.visit_expr(expr);
    f.found
}

fn stmt_mentions_slot_family(stmt: &Stmt, arr: &str, wrappers: &BTreeMap<String, String>) -> bool {
    struct Finder<'a> {
        arr: &'a str,
        wrappers: &'a BTreeMap<String, String>,
        found: bool,
    }
    impl Visit for Finder<'_> {
        fn visit_expr(&mut self, expr: &Expr) {
            if self.found {
                return;
            }
            if let Expr::Ident(n) = expr {
                if n == self.arr || self.wrappers.get(n).map(String::as_str) == Some(self.arr) {
                    self.found = true;
                }
                return;
            }
            walk_expr(self, expr);
        }
        fn visit_assign_target(&mut self, target: &AssignTarget) {
            if self.found {
                return;
            }
            if let AssignTarget::Ident(n) = target {
                if n == self.arr || self.wrappers.get(n).map(String::as_str) == Some(self.arr) {
                    self.found = true;
                }
                return;
            }
            walk_assign_target(self, target);
        }
        fn visit_stmt(&mut self, stmt: &Stmt) {
            if self.found {
                return;
            }
            walk_stmt(self, stmt);
        }
    }
    let mut f = Finder {
        arr,
        wrappers,
        found: false,
    };
    f.visit_stmt(stmt);
    f.found
}

/// Checks whether a straight-line suffix `tail` unconditionally overwrites `arr` (`arr[0] = rhs` or
/// `p.$b[p.$o] = rhs` with `rhs` not mentioning `arr` or its wrappers) before any read of `arr` or
/// any control-flow statement.
fn overwritten_before_read(tail: &[Stmt], arr: &str, wrappers: &BTreeMap<String, String>) -> bool {
    for stmt in tail {
        match stmt {
            Stmt::Comment(_) | Stmt::Loc(_) => continue,
            Stmt::ExprStmt(Expr::Assign(lhs, rhs)) => {
                if let AssignTarget::Ident(p) = lhs {
                    if wrappers.get(p).map(String::as_str) == Some(arr)
                        && match_pod_init_slot_call(rhs) == Some(arr)
                    {
                        continue;
                    }
                }
                if is_slot_target_for(lhs, arr, wrappers) {
                    return !expr_mentions_slot_family(rhs, arr, wrappers);
                }
                if stmt_mentions_slot_family(stmt, arr, wrappers) {
                    return false;
                }
            }
            Stmt::ExprStmt(_) => {
                if stmt_mentions_slot_family(stmt, arr, wrappers) {
                    return false;
                }
            }
            Stmt::Let(_, Some(init)) | Stmt::Const(_, init) => {
                if expr_mentions_slot_family(init, arr, wrappers) {
                    return false;
                }
            }
            Stmt::Let(_, None) => {}
            Stmt::Lets(decls) => {
                for (_, init) in decls {
                    if let Some(init) = init {
                        if expr_mentions_slot_family(init, arr, wrappers) {
                            return false;
                        }
                    }
                }
            }
            _ => return false,
        }
    }
    false
}

/// Compact candidate bitset: inline `u64` (zero heap allocations) for up to 64 surviving
/// candidates, falling back to `Vec<u64>` for larger sets.
enum CandBits {
    Inline(u64),
    Heap(Vec<u64>),
}

impl CandBits {
    fn empty(count: usize) -> Self {
        if count <= 64 {
            Self::Inline(0)
        } else {
            Self::Heap(vec![0; count.div_ceil(64)])
        }
    }

    #[inline]
    fn contains(&self, id: usize) -> bool {
        match self {
            Self::Inline(bits) => (*bits & (1u64 << id)) != 0,
            Self::Heap(words) => (words[id / 64] & (1u64 << (id % 64))) != 0,
        }
    }

    #[inline]
    fn insert(&mut self, id: usize) {
        match self {
            Self::Inline(bits) => *bits |= 1u64 << id,
            Self::Heap(words) => words[id / 64] |= 1u64 << (id % 64),
        }
    }

    #[inline]
    fn remove(&mut self, id: usize) {
        match self {
            Self::Inline(bits) => *bits &= !(1u64 << id),
            Self::Heap(words) => words[id / 64] &= !(1u64 << (id % 64)),
        }
    }

    #[inline]
    fn clear(&mut self) {
        match self {
            Self::Inline(bits) => *bits = 0,
            Self::Heap(words) => words.fill(0),
        }
    }

    #[inline]
    fn union_with(&mut self, other: &Self) {
        match (self, other) {
            (Self::Inline(a), Self::Inline(b)) => *a |= *b,
            (Self::Heap(a), Self::Heap(b)) => {
                for (w, &o) in a.iter_mut().zip(b.iter()) {
                    *w |= o;
                }
            }
            _ => unreachable!("mismatched CandBits representations"),
        }
    }

    #[inline]
    fn difference_with(&mut self, other: &Self) {
        match (self, other) {
            (Self::Inline(a), Self::Inline(b)) => *a &= !*b,
            (Self::Heap(a), Self::Heap(b)) => {
                for (w, &o) in a.iter_mut().zip(b.iter()) {
                    *w &= !o;
                }
            }
            _ => unreachable!("mismatched CandBits representations"),
        }
    }
}

struct PodVerifyCtx<'a> {
    arrs: Vec<&'a str>,
    arr_to_id: HashMap<&'a str, usize>,
    wrapper_to_id: HashMap<&'a str, usize>,
    wrappers: &'a BTreeMap<String, String>,
}

impl<'a> PodVerifyCtx<'a> {
    fn new(candidates: &'a BTreeSet<String>, wrappers: &'a BTreeMap<String, String>) -> Self {
        let mut arrs = Vec::with_capacity(candidates.len());
        let mut arr_to_id = HashMap::with_capacity(candidates.len());
        for arr in candidates {
            let id = arrs.len();
            arrs.push(arr.as_str());
            arr_to_id.insert(arr.as_str(), id);
        }
        let mut wrapper_to_id = HashMap::new();
        for (wrapper, arr) in wrappers {
            if let Some(&id) = arr_to_id.get(arr.as_str()) {
                wrapper_to_id.insert(wrapper.as_str(), id);
            }
        }
        Self {
            arrs,
            arr_to_id,
            wrapper_to_id,
            wrappers,
        }
    }

    fn empty_bits(&self) -> CandBits {
        CandBits::empty(self.arrs.len())
    }

    fn slot_target_id(&self, target: &AssignTarget) -> Option<usize> {
        if let Some(arr) = match_index_zero_target(target) {
            if let Some(&id) = self.arr_to_id.get(arr) {
                return Some(id);
            }
        }
        match_slot_deref_target(target).and_then(|p| self.wrapper_to_id.get(p).copied())
    }

    #[inline]
    fn record_ident(&self, name: &str, out: &mut CandBits) {
        if let Some(&id) = self.arr_to_id.get(name) {
            out.insert(id);
        }
        if let Some(&id) = self.wrapper_to_id.get(name) {
            out.insert(id);
        }
    }
}

struct FamilyMentionCollector<'a, 'b> {
    ctx: &'a PodVerifyCtx<'b>,
    out: &'a mut CandBits,
}

impl Visit for FamilyMentionCollector<'_, '_> {
    fn visit_expr(&mut self, expr: &Expr) {
        if let Expr::Ident(n) = expr {
            self.ctx.record_ident(n, self.out);
            return;
        }
        walk_expr(self, expr);
    }

    fn visit_assign_target(&mut self, target: &AssignTarget) {
        if let AssignTarget::Ident(n) = target {
            self.ctx.record_ident(n, self.out);
            return;
        }
        walk_assign_target(self, target);
    }
}

fn collect_expr_family_mentions(expr: &Expr, ctx: &PodVerifyCtx<'_>, out: &mut CandBits) {
    FamilyMentionCollector { ctx, out }.visit_expr(expr);
}

fn collect_target_family_mentions(
    target: &AssignTarget,
    ctx: &PodVerifyCtx<'_>,
    out: &mut CandBits,
) {
    FamilyMentionCollector { ctx, out }.visit_assign_target(target);
}

fn collect_stmt_family_mentions(stmt: &Stmt, ctx: &PodVerifyCtx<'_>, out: &mut CandBits) {
    FamilyMentionCollector { ctx, out }.visit_stmt(stmt);
}

/// Verifies every `pod_init_slot` call on surviving candidate arrays in a single fused bottom-up
/// `O(AST)` pass: each call must be provably a no-op because the slot is either already definitely
/// non-`undefined` or unconditionally overwritten before any read in the same straight-line block.
/// Marks any candidate that fails verification in `bad` and returns the bitset of candidate slot
/// families mentioned anywhere in `stmts`.
fn verify_pod_inits_in_stmts(
    stmts: &[Stmt],
    ctx: &PodVerifyCtx<'_>,
    bad: &mut CandBits,
) -> CandBits {
    let mut defined = ctx.empty_bits();
    let mut mentioned = ctx.empty_bits();
    for (idx, stmt) in stmts.iter().enumerate() {
        match stmt {
            Stmt::ExprStmt(Expr::Assign(lhs, rhs)) => {
                collect_target_family_mentions(lhs, ctx, &mut mentioned);
                collect_expr_family_mentions(rhs, ctx, &mut mentioned);
                if let AssignTarget::Ident(p) = lhs {
                    if let Some(&id) = ctx.wrapper_to_id.get(p.as_str()) {
                        let arr = ctx.arrs[id];
                        if !bad.contains(id) && match_pod_init_slot_call(rhs) == Some(arr) {
                            if !defined.contains(id)
                                && !overwritten_before_read(&stmts[idx + 1..], arr, ctx.wrappers)
                            {
                                bad.insert(id);
                            }
                            continue;
                        }
                    }
                }
                if let Some(id) = ctx.slot_target_id(lhs) {
                    if !bad.contains(id) {
                        if is_definitely_defined(rhs) {
                            defined.insert(id);
                        } else {
                            defined.remove(id);
                        }
                    }
                }
            }
            Stmt::If(test, then_b, else_b) => {
                let mut bodies_mentioned = verify_pod_inits_in_stmts(then_b, ctx, bad);
                if let Some(eb) = else_b {
                    bodies_mentioned.union_with(&verify_pod_inits_in_stmts(eb, ctx, bad));
                }
                defined.difference_with(&bodies_mentioned);
                mentioned.union_with(&bodies_mentioned);
                collect_expr_family_mentions(test, ctx, &mut mentioned);
            }
            Stmt::Switch(disc, cases) => {
                let mut bodies_mentioned = ctx.empty_bits();
                for c in cases {
                    bodies_mentioned.union_with(&verify_pod_inits_in_stmts(c.body(), ctx, bad));
                    for t in c.tests() {
                        collect_expr_family_mentions(t, ctx, &mut mentioned);
                    }
                }
                defined.difference_with(&bodies_mentioned);
                mentioned.union_with(&bodies_mentioned);
                collect_expr_family_mentions(disc, ctx, &mut mentioned);
            }
            Stmt::While(test, body) => {
                let body_mentioned = verify_pod_inits_in_stmts(body, ctx, bad);
                defined.difference_with(&body_mentioned);
                mentioned.union_with(&body_mentioned);
                collect_expr_family_mentions(test, ctx, &mut mentioned);
            }
            Stmt::LoopForever(body) => {
                let body_mentioned = verify_pod_inits_in_stmts(body, ctx, bad);
                defined.difference_with(&body_mentioned);
                mentioned.union_with(&body_mentioned);
            }
            Stmt::Block(inner) => {
                let inner_mentioned = verify_pod_inits_in_stmts(inner, ctx, bad);
                defined.difference_with(&inner_mentioned);
                mentioned.union_with(&inner_mentioned);
            }
            Stmt::Labeled(_, inner) => {
                let inner_mentioned =
                    verify_pod_inits_in_stmts(std::slice::from_ref(inner.as_ref()), ctx, bad);
                defined.difference_with(&inner_mentioned);
                mentioned.union_with(&inner_mentioned);
            }
            Stmt::TryCatch { body, handler, .. } => {
                mentioned.union_with(&verify_pod_inits_in_stmts(body, ctx, bad));
                mentioned.union_with(&verify_pod_inits_in_stmts(handler, ctx, bad));
                defined.clear();
            }
            other => {
                collect_stmt_family_mentions(other, ctx, &mut mentioned);
            }
        }
    }
    mentioned
}

/// Lexical nesting position while scanning a function body.
///
/// Replaces correlated `(top_level: bool, in_closure: bool)` pairs so the impossible
/// `(top_level: true, in_closure: true)` state is unrepresentable.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum ScanScope {
    /// Directly in the outer function's top-level statement list.
    TopLevel,
    /// Inside a control-flow block or expression within the outer function (not a nested closure).
    NestedBlock,
    /// Inside a nested `function` declaration or arrow function.
    Closure,
}

impl ScanScope {
    pub(super) const fn is_top_level(self) -> bool {
        matches!(self, Self::TopLevel)
    }

    pub(super) const fn is_closure(self) -> bool {
        matches!(self, Self::Closure)
    }

    pub(super) const fn enter_block(self) -> Self {
        match self {
            Self::TopLevel | Self::NestedBlock => Self::NestedBlock,
            Self::Closure => Self::Closure,
        }
    }
}

/// Scans a function body for non-escaping 1-element local slot arrays and their `pod_init_slot`
/// wrappers.
struct PodSlotScan<'a> {
    arrs: &'a BTreeSet<String>,
    wrappers: &'a BTreeSet<String>,
    bad_arrs: BTreeSet<String>,
    bad_wrappers: BTreeSet<String>,
    wrapper_target: BTreeMap<String, String>,
    has_pod_init: BTreeSet<String>,
    scope: ScanScope,
    saw_raw: bool,
}

impl PodSlotScan<'_> {
    fn mark_bad(&mut self, n: &str) {
        if self.arrs.contains(n) {
            self.bad_arrs.insert(n.to_owned());
        }
        if self.wrappers.contains(n) {
            self.bad_wrappers.insert(n.to_owned());
        }
    }
}

impl Visit for PodSlotScan<'_> {
    fn visit_stmt(&mut self, stmt: &Stmt) {
        match stmt {
            Stmt::Raw(_) => {
                self.saw_raw = true;
            }
            Stmt::Let(n, init) => {
                if !self.scope.is_top_level() {
                    self.mark_bad(n);
                }
                if let Some(init) = init {
                    if !(self.scope.is_top_level() && self.arrs.contains(n)) {
                        self.visit_expr(init);
                    }
                }
            }
            Stmt::Lets(decls) => {
                for (n, init) in decls {
                    if !self.scope.is_top_level() {
                        self.mark_bad(n);
                    }
                    if let Some(init) = init {
                        if !(self.scope.is_top_level() && self.arrs.contains(n)) {
                            self.visit_expr(init);
                        }
                    }
                }
            }
            Stmt::Const(n, init) => {
                self.mark_bad(n);
                self.visit_expr(init);
            }
            Stmt::FunctionDecl { name, params, body } => {
                self.mark_bad(name);
                for p in params {
                    self.mark_bad(p);
                }
                let prev = self.scope;
                self.scope = ScanScope::Closure;
                self.visit_stmts(body);
                self.scope = prev;
            }
            Stmt::ExprStmt(Expr::Assign(lhs, rhs)) if !self.scope.is_closure() => {
                if let (AssignTarget::Ident(p), Some(arr)) = (lhs, match_pod_init_slot_call(rhs)) {
                    if self.wrappers.contains(p) && self.arrs.contains(arr) {
                        match self.wrapper_target.get(p) {
                            None => {
                                self.wrapper_target.insert(p.clone(), arr.to_owned());
                            }
                            Some(prev) if prev == arr => {}
                            Some(prev) => {
                                let prev = prev.clone();
                                self.bad_wrappers.insert(p.clone());
                                self.bad_arrs.insert(prev);
                                self.bad_arrs.insert(arr.to_owned());
                            }
                        }
                        self.has_pod_init.insert(arr.to_owned());
                        return;
                    }
                }
                let prev = self.scope;
                self.scope = prev.enter_block();
                self.visit_assign_target(lhs);
                self.visit_expr(rhs);
                self.scope = prev;
            }
            _ => {
                let prev = self.scope;
                self.scope = prev.enter_block();
                walk_stmt(self, stmt);
                self.scope = prev;
            }
        }
    }

    fn visit_expr(&mut self, expr: &Expr) {
        match expr {
            Expr::Raw(_) => {
                self.saw_raw = true;
            }
            Expr::Ident(n) => {
                self.mark_bad(n);
            }
            Expr::Index(..) if !self.scope.is_closure() => {
                if let Some(arr) = match_index_zero(expr) {
                    if self.arrs.contains(arr) {
                        return;
                    }
                }
                if let Some(p) = match_slot_deref(expr) {
                    if self.wrappers.contains(p) {
                        return;
                    }
                }
                walk_expr(self, expr);
            }
            Expr::Arrow(params, _) => {
                for p in params {
                    self.mark_bad(p);
                }
                let prev = self.scope;
                self.scope = ScanScope::Closure;
                walk_expr(self, expr);
                self.scope = prev;
            }
            _ => walk_expr(self, expr),
        }
    }

    fn visit_assign_target(&mut self, target: &AssignTarget) {
        match target {
            AssignTarget::Ident(n) => self.mark_bad(n),
            AssignTarget::Index(..) if !self.scope.is_closure() => {
                if let Some(arr) = match_index_zero_target(target) {
                    if self.arrs.contains(arr) {
                        return;
                    }
                }
                if let Some(p) = match_slot_deref_target(target) {
                    if self.wrappers.contains(p) {
                        return;
                    }
                }
                walk_assign_target(self, target);
            }
            _ => walk_assign_target(self, target),
        }
    }
}

struct PodSlotRewriter<'a> {
    arr_to_scalar: &'a BTreeMap<String, String>,
    wrappers: &'a BTreeMap<String, String>,
}

impl PodSlotRewriter<'_> {
    fn rewrite_block(&mut self, stmts: &mut Vec<Stmt>) {
        let mut out = Vec::with_capacity(stmts.len());
        let mut iter = std::mem::take(stmts).into_iter();
        while let Some(mut stmt) = iter.next() {
            if let Stmt::ExprStmt(Expr::Assign(lhs, rhs)) = &stmt {
                if let AssignTarget::Ident(p) = lhs {
                    if let Some(arr) = self.wrappers.get(p) {
                        if match_pod_init_slot_call(rhs) == Some(arr.as_str()) {
                            continue;
                        }
                    }
                }
                if matches!(rhs.as_ref(), Expr::Undefined) {
                    if let Some(arr) = match_index_zero_target(lhs) {
                        if self.arr_to_scalar.contains_key(arr)
                            && overwritten_before_read(iter.as_slice(), arr, self.wrappers)
                        {
                            continue;
                        }
                    }
                }
            }
            self.visit_stmt_mut(&mut stmt);
            out.push(stmt);
        }
        *stmts = out;
    }
}

impl VisitMut for PodSlotRewriter<'_> {
    fn visit_block_mut(&mut self, stmts: &mut Vec<Stmt>) {
        self.rewrite_block(stmts);
    }

    fn visit_stmt_mut(&mut self, stmt: &mut Stmt) {
        match stmt {
            Stmt::Let(n, init) => {
                if let Some(scalar) = self.arr_to_scalar.get(n) {
                    *n = scalar.clone();
                    *init = None;
                    return;
                }
                walk_stmt_mut(self, stmt);
            }
            Stmt::Lets(decls) => {
                let mut out = Vec::with_capacity(decls.len());
                for (n, init) in std::mem::take(decls) {
                    if let Some(scalar) = self.arr_to_scalar.get(&n) {
                        out.push((scalar.clone(), None));
                    } else if self.wrappers.contains_key(&n) {
                        continue;
                    } else {
                        let init = init.map(|mut e| {
                            self.visit_expr_mut(&mut e);
                            e
                        });
                        out.push((n, init));
                    }
                }
                *decls = out;
            }
            _ => walk_stmt_mut(self, stmt),
        }
    }

    fn visit_expr_mut(&mut self, expr: &mut Expr) {
        if let Some(arr) = match_index_zero(expr) {
            if let Some(scalar) = self.arr_to_scalar.get(arr) {
                *expr = jsast::id(scalar.clone());
                return;
            }
        }
        if let Some(p) = match_slot_deref(expr) {
            if let Some(arr) = self.wrappers.get(p) {
                if let Some(scalar) = self.arr_to_scalar.get(arr) {
                    *expr = jsast::id(scalar.clone());
                    return;
                }
            }
        }
        walk_expr_mut(self, expr);
    }

    fn visit_assign_target_mut(&mut self, target: &mut AssignTarget) {
        if let Some(arr) = match_index_zero_target(target) {
            if let Some(scalar) = self.arr_to_scalar.get(arr) {
                *target = AssignTarget::ident(scalar.clone());
                return;
            }
        }
        if let Some(p) = match_slot_deref_target(target) {
            if let Some(arr) = self.wrappers.get(p) {
                if let Some(scalar) = self.arr_to_scalar.get(arr) {
                    *target = AssignTarget::ident(scalar.clone());
                    return;
                }
            }
        }
        walk_assign_target_mut(self, target);
    }
}

/// Scalarizes non-escaping 1-element local slot arrays (`let bg = []` / `[void 0]` / `new Array(1)`)
/// whose only uses are `bg[0]` and `tmp = __rt.pod_init_slot({$b: bg, $o: 0}, dag)` where `tmp` is
/// only used as `tmp.$b[tmp.$o]` and every `pod_init_slot`'s zero-initialization is unobservable.
///
/// This eliminates all temporary slot/DAG/struct allocations in Copy-struct `slice::swap` loops
/// (e.g. `d3-hierarchy` Fisher-Yates shuffle) and exposes the resulting scalar `bg$0` to subsequent
/// `split_locals` rounds.
pub(super) fn scalarize_pod_init_slots_in_place(
    decl: &mut Stmt,
    try_cache: &mut TryCatchOpaqueCache,
    snapshot: &mut SnapshotSink,
) -> bool {
    let Stmt::FunctionDecl { name, params, body } = decl else {
        return false;
    };
    let mut candidate_arrs: BTreeSet<String> = BTreeSet::new();
    let mut candidate_wrappers: BTreeSet<String> = BTreeSet::new();
    for stmt in body.iter() {
        match stmt {
            Stmt::Let(n, Some(init)) if !params.contains(n) && is_single_slot_array_init(init) => {
                candidate_arrs.insert(n.clone());
            }
            Stmt::Let(n, None) if !params.contains(n) => {
                candidate_wrappers.insert(n.clone());
            }
            Stmt::Lets(decls) => {
                for (n, init) in decls {
                    if params.contains(n) {
                        continue;
                    }
                    match init {
                        Some(init) if is_single_slot_array_init(init) => {
                            candidate_arrs.insert(n.clone());
                        }
                        None => {
                            candidate_wrappers.insert(n.clone());
                        }
                        _ => {}
                    }
                }
            }
            _ => {}
        }
    }
    if candidate_arrs.is_empty() || candidate_wrappers.is_empty() {
        return false;
    }
    let try_opaque = try_cache.get(body);
    if !try_opaque.is_empty() {
        candidate_arrs.retain(|n| !try_opaque.contains(n));
        candidate_wrappers.retain(|n| !try_opaque.contains(n));
        if candidate_arrs.is_empty() || candidate_wrappers.is_empty() {
            return false;
        }
    }

    let mut scan = PodSlotScan {
        arrs: &candidate_arrs,
        wrappers: &candidate_wrappers,
        bad_arrs: BTreeSet::new(),
        bad_wrappers: BTreeSet::new(),
        wrapper_target: BTreeMap::new(),
        has_pod_init: BTreeSet::new(),
        scope: ScanScope::TopLevel,
        saw_raw: false,
    };
    scan.visit_stmts(body);
    if scan.saw_raw {
        return false;
    }
    for (p, arr) in &scan.wrapper_target {
        if scan.bad_wrappers.contains(p) {
            scan.bad_arrs.insert(arr.clone());
        }
    }
    let mut surviving: BTreeSet<String> = scan
        .has_pod_init
        .into_iter()
        .filter(|arr| !scan.bad_arrs.contains(arr))
        .collect();
    if surviving.is_empty() {
        return false;
    }

    let bad_arrs: Vec<String> = {
        let verify_ctx = PodVerifyCtx::new(&surviving, &scan.wrapper_target);
        let mut init_bad = verify_ctx.empty_bits();
        let _ = verify_pod_inits_in_stmts(body, &verify_ctx, &mut init_bad);
        verify_ctx
            .arrs
            .iter()
            .enumerate()
            .filter(|&(id, _)| init_bad.contains(id))
            .map(|(_, &arr)| arr.to_owned())
            .collect()
    };
    for arr in bad_arrs {
        surviving.remove(&arr);
    }
    if surviving.is_empty() {
        return false;
    }

    snapshot.capture_fn(name, params, body);

    let mut allocated = identifiers(body);
    allocated.extend(params.iter().cloned());
    let mut arr_to_scalar: BTreeMap<String, String> = BTreeMap::new();
    for arr in &surviving {
        let mut scalar = format!("{arr}$0");
        while allocated.contains(&scalar) {
            scalar.push('$');
        }
        allocated.insert(scalar.clone());
        arr_to_scalar.insert(arr.clone(), scalar);
    }
    let active_wrappers: BTreeMap<String, String> = scan
        .wrapper_target
        .into_iter()
        .filter(|(_, arr)| surviving.contains(arr))
        .collect();

    PodSlotRewriter {
        arr_to_scalar: &arr_to_scalar,
        wrappers: &active_wrappers,
    }
    .rewrite_block(body);
    true
}
