//! Liveness-based local slot coalescing (register coloring for uninitialized `let` locals).

use std::collections::{HashMap, HashSet};

use mires_jsast::jsast::{self, AssignTarget, BinOp, Expr, Stmt, UnOp, Visit};

use super::super::ast_util::{
    math_member, rename_idents_local_stmts, visit_local_writes_stmts_with, LocalWrite,
    WriteScanMode,
};

// =============================================================================================
// Dense bitset over candidate local indices
// =============================================================================================

#[derive(Clone, Eq, PartialEq)]
struct LocalBitSet {
    words: Vec<u64>,
}

impl LocalBitSet {
    fn new(bits: usize) -> Self {
        Self {
            words: vec![0; bits.div_ceil(64)],
        }
    }

    fn set(&mut self, idx: usize) {
        self.words[idx >> 6] |= 1u64 << (idx & 63);
    }

    fn clear(&mut self, idx: usize) {
        self.words[idx >> 6] &= !(1u64 << (idx & 63));
    }

    fn contains(&self, idx: usize) -> bool {
        (self.words[idx >> 6] & (1u64 << (idx & 63))) != 0
    }

    fn union_with(&mut self, other: &Self) -> bool {
        let mut changed = false;
        for (a, b) in self.words.iter_mut().zip(&other.words) {
            let next = *a | *b;
            if next != *a {
                *a = next;
                changed = true;
            }
        }
        changed
    }

    fn count_ones(&self) -> u32 {
        self.words.iter().map(|w| w.count_ones()).sum()
    }

    fn iter_ones(&self) -> impl Iterator<Item = usize> + '_ {
        self.words.iter().enumerate().flat_map(|(wi, &word)| {
            let base = wi << 6;
            BitIter { word, base }
        })
    }
}

struct BitIter {
    word: u64,
    base: usize,
}

impl Iterator for BitIter {
    type Item = usize;

    fn next(&mut self) -> Option<usize> {
        if self.word == 0 {
            return None;
        }
        let tz = self.word.trailing_zeros() as usize;
        self.word &= self.word - 1;
        Some(self.base + tz)
    }
}

// =============================================================================================
// Candidate collection & interference graph
// =============================================================================================

struct CandidateSet {
    prefix_end: usize,
    candidates: Vec<String>,
    cand_idx: HashMap<String, usize>,
    unused_decls: HashSet<String>,
    shadowed: BuiltinShadow,
}

/// Compact bitset tracking whether JS global builtins are shadowed by local bindings.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
struct BuiltinShadow(u8);

impl BuiltinShadow {
    const MATH: u8 = 1 << 0;
    const NUMBER: u8 = 1 << 1;
    const BOOLEAN: u8 = 1 << 2;
    const BIGINT: u8 = 1 << 3;
    const INT32_ARRAY: u8 = 1 << 4;
    const UINT32_ARRAY: u8 = 1 << 5;

    fn observe(&mut self, name: &str) {
        let bit = match name {
            "Math" => Self::MATH,
            "Number" => Self::NUMBER,
            "Boolean" => Self::BOOLEAN,
            "BigInt" => Self::BIGINT,
            "Int32Array" => Self::INT32_ARRAY,
            "Uint32Array" => Self::UINT32_ARRAY,
            _ => return,
        };
        self.0 |= bit;
    }

    #[inline]
    const fn has(self, bit: u8) -> bool {
        (self.0 & bit) != 0
    }
}

/// Zero-`String`-allocation safety & usage scan restricted to candidate local names.
struct CandSafetyScan<'a> {
    cand_map: &'a HashMap<&'a str, usize>,
    flags: Vec<u8>,
    shadowed: BuiltinShadow,
    in_nested: bool,
    has_raw: bool,
}

const FLAG_USED: u8 = 1;
const FLAG_DISQ: u8 = 2;

impl<'a> CandSafetyScan<'a> {
    #[inline]
    fn mark_disq(&mut self, name: &str) {
        self.shadowed.observe(name);
        if let Some(&idx) = self.cand_map.get(name) {
            self.flags[idx] |= FLAG_DISQ;
        }
    }

    #[inline]
    fn mark_ident(&mut self, name: &str) {
        if let Some(&idx) = self.cand_map.get(name) {
            self.flags[idx] |= if self.in_nested { FLAG_DISQ } else { FLAG_USED };
        }
    }
}

impl Visit for CandSafetyScan<'_> {
    fn visit_stmt(&mut self, stmt: &Stmt) {
        if self.has_raw {
            return;
        }
        match stmt {
            Stmt::Let(n, _) | Stmt::Const(n, _) => {
                self.mark_disq(n);
                jsast::walk_stmt(self, stmt);
            }
            Stmt::Lets(decls) => {
                for (n, _) in decls {
                    self.mark_disq(n);
                }
                jsast::walk_stmt(self, stmt);
            }
            Stmt::TryCatch { binding, .. } => {
                self.mark_disq(binding);
                jsast::walk_stmt(self, stmt);
            }
            Stmt::FunctionDecl { name, params, body } => {
                self.mark_disq(name);
                for p in params {
                    self.mark_disq(p);
                }
                let prev = self.in_nested;
                self.in_nested = true;
                self.visit_stmts(body);
                self.in_nested = prev;
            }
            _ => jsast::walk_stmt(self, stmt),
        }
    }

    fn visit_assign_target(&mut self, target: &AssignTarget) {
        if self.has_raw {
            return;
        }
        if let AssignTarget::Ident(n) = target {
            self.mark_ident(n);
        }
        jsast::walk_assign_target(self, target);
    }

    fn visit_expr(&mut self, expr: &Expr) {
        if self.has_raw {
            return;
        }
        match expr {
            Expr::Raw(_) => self.has_raw = true,
            Expr::Ident(n) => self.mark_ident(n),
            Expr::Arrow(params, _) => {
                for p in params {
                    self.mark_disq(p);
                }
                let prev = self.in_nested;
                self.in_nested = true;
                jsast::walk_expr(self, expr);
                self.in_nested = prev;
            }
            _ => jsast::walk_expr(self, expr),
        }
    }
}

fn collect_candidates(
    params: &[String],
    body: &[Stmt],
    min_prefix_uninit: usize,
    min_coalesce: usize,
) -> Option<CandidateSet> {
    // 1. Scan leading top-level `let`/`lets`/`const` declarations without cloning strings.
    let mut prefix_end = 0usize;
    let mut uninit_count = 0usize;
    while prefix_end < body.len() {
        match &body[prefix_end] {
            Stmt::Let(_, None) => {
                uninit_count += 1;
                prefix_end += 1;
            }
            Stmt::Let(_, Some(_)) | Stmt::Const(_, _) => {
                prefix_end += 1;
            }
            Stmt::Lets(decls) => {
                for (_, init) in decls {
                    if init.is_none() {
                        uninit_count += 1;
                    }
                }
                prefix_end += 1;
            }
            _ => break,
        }
    }
    if uninit_count < min_prefix_uninit {
        return None;
    }

    // State per leading-declared name: `1` = single uninitialized `let`, `2` = excluded (param,
    // initialized, or declared more than once).
    let mut decl_state: HashMap<&str, u8> = HashMap::with_capacity(uninit_count + params.len());
    for p in params {
        decl_state.insert(p.as_str(), 2);
    }
    let mut raw_order: Vec<&str> = Vec::with_capacity(uninit_count);
    for stmt in &body[..prefix_end] {
        match stmt {
            Stmt::Let(n, init) => {
                let s = n.as_str();
                if init.is_some() {
                    decl_state.insert(s, 2);
                } else if let Some(slot) = decl_state.get_mut(s) {
                    *slot = 2;
                } else {
                    decl_state.insert(s, 1);
                    raw_order.push(s);
                }
            }
            Stmt::Lets(decls) => {
                for (n, init) in decls {
                    let s = n.as_str();
                    if init.is_some() {
                        decl_state.insert(s, 2);
                    } else if let Some(slot) = decl_state.get_mut(s) {
                        *slot = 2;
                    } else {
                        decl_state.insert(s, 1);
                        raw_order.push(s);
                    }
                }
            }
            Stmt::Const(n, _) => {
                decl_state.insert(n.as_str(), 2);
            }
            _ => {}
        }
    }

    let mut pre_cands: Vec<&str> = Vec::with_capacity(raw_order.len());
    let mut pre_map: HashMap<&str, usize> = HashMap::with_capacity(raw_order.len());
    for name in raw_order {
        if decl_state.get(name) == Some(&1) {
            let idx = pre_cands.len();
            pre_map.insert(name, idx);
            pre_cands.push(name);
        }
    }
    if pre_cands.is_empty() {
        return None;
    }

    // 2. Scan the entire body for disqualifiers: `Raw` JS, inner re-declarations/catch-var
    //    shadowing, or captures inside nested `Arrow` / `FunctionDecl`. Also record any mentions
    //    in the leading initializers (which execute before the main body).
    let mut scan = CandSafetyScan {
        cand_map: &pre_map,
        flags: vec![0; pre_cands.len()],
        shadowed: BuiltinShadow::default(),
        in_nested: true,
        has_raw: false,
    };
    for stmt in &body[..prefix_end] {
        match stmt {
            Stmt::Let(_, Some(e)) | Stmt::Const(_, e) => scan.visit_expr(e),
            Stmt::Lets(decls) => {
                for (_, init) in decls {
                    if let Some(e) = init {
                        scan.visit_expr(e);
                    }
                }
            }
            _ => {}
        }
    }
    scan.in_nested = false;
    scan.visit_stmts(&body[prefix_end..]);
    if scan.has_raw {
        return None;
    }

    let mut live_count = 0usize;
    let mut unused_count = 0usize;
    for &f in &scan.flags {
        if (f & FLAG_DISQ) != 0 {
            continue;
        }
        if (f & FLAG_USED) == 0 {
            unused_count += 1;
        } else {
            live_count += 1;
        }
    }
    if unused_count == 0 && (live_count < min_coalesce || live_count > 8192) {
        return None;
    }
    let mut shadowed = scan.shadowed;
    for &name in decl_state.keys() {
        shadowed.observe(name);
    }

    let need_coalesce = live_count >= min_coalesce && live_count <= 8192;
    let mut candidates: Vec<String> =
        Vec::with_capacity(if need_coalesce { live_count } else { 0 });
    let mut cand_idx: HashMap<String, usize> =
        HashMap::with_capacity(if need_coalesce { live_count } else { 0 });
    let mut unused_decls: HashSet<String> = HashSet::with_capacity(unused_count);
    for (i, &name) in pre_cands.iter().enumerate() {
        let f = scan.flags[i];
        if (f & FLAG_DISQ) != 0 {
            continue;
        }
        if (f & FLAG_USED) == 0 {
            unused_decls.insert(name.to_owned());
            continue;
        }
        if need_coalesce {
            let idx = candidates.len();
            let owned = name.to_owned();
            cand_idx.insert(owned.clone(), idx);
            candidates.push(owned);
        }
    }
    Some(CandidateSet {
        prefix_end,
        candidates,
        cand_idx,
        unused_decls,
        shadowed,
    })
}

struct InterferenceGraph {
    edges: Vec<LocalBitSet>,
}

impl InterferenceGraph {
    fn new(n: usize) -> Self {
        Self {
            edges: vec![LocalBitSet::new(n); n],
        }
    }

    fn add_def(&mut self, v: usize, live: &LocalBitSet, handler_live: &[LocalBitSet]) {
        self.edges[v].union_with(live);
        for u in live.iter_ones() {
            if u != v {
                self.edges[u].set(v);
            }
        }
        for h in handler_live {
            self.edges[v].union_with(h);
            for u in h.iter_ones() {
                if u != v {
                    self.edges[u].set(v);
                }
            }
        }
        self.edges[v].clear(v);
    }

    fn degree(&self, v: usize) -> u32 {
        self.edges[v].count_ones()
    }

    fn neighbors(&self, v: usize) -> impl Iterator<Item = usize> + '_ {
        self.edges[v].iter_ones()
    }
}

// =============================================================================================
// Backward dataflow liveness analysis
// =============================================================================================

fn restore_label(map: &mut HashMap<String, LocalBitSet>, lbl: &str, prev: Option<LocalBitSet>) {
    match prev {
        Some(p) => {
            map.insert(lbl.to_owned(), p);
        }
        None => {
            map.remove(lbl);
        }
    }
}

struct LivenessScan<'a> {
    cand_idx: &'a HashMap<String, usize>,
    n: usize,
    graph: InterferenceGraph,
    unlabeled_break: Vec<LocalBitSet>,
    unlabeled_continue: Vec<LocalBitSet>,
    labeled_break: HashMap<String, LocalBitSet>,
    labeled_continue: HashMap<String, LocalBitSet>,
    handler_live: Vec<LocalBitSet>,
    bailed: bool,
}

impl<'a> LivenessScan<'a> {
    fn analyze(
        cand_idx: &'a HashMap<String, usize>,
        n: usize,
        stmts: &[Stmt],
    ) -> Option<(LocalBitSet, InterferenceGraph)> {
        let mut scan = Self {
            cand_idx,
            n,
            graph: InterferenceGraph::new(n),
            unlabeled_break: Vec::new(),
            unlabeled_continue: Vec::new(),
            labeled_break: HashMap::new(),
            labeled_continue: HashMap::new(),
            handler_live: Vec::new(),
            bailed: false,
        };
        let live_at_entry = scan.walk_stmts(stmts, LocalBitSet::new(n));
        (!scan.bailed).then_some((live_at_entry, scan.graph))
    }

    fn union_handlers(&self, live: &mut LocalBitSet) {
        for h in &self.handler_live {
            live.union_with(h);
        }
    }

    fn walk_stmts(&mut self, stmts: &[Stmt], mut live: LocalBitSet) -> LocalBitSet {
        for s in stmts.iter().rev() {
            live = self.walk_stmt(s, live, None);
            if !self.handler_live.is_empty() {
                self.union_handlers(&mut live);
            }
            if self.bailed {
                return LocalBitSet::new(self.n);
            }
        }
        live
    }

    fn walk_loop_forever(
        &mut self,
        lbl: Option<&str>,
        stmts: &[Stmt],
        live: LocalBitSet,
    ) -> LocalBitSet {
        self.unlabeled_break.push(live.clone());
        let prev_lb = lbl.and_then(|l| self.labeled_break.insert(l.to_owned(), live.clone()));
        let mut head = LocalBitSet::new(self.n);
        let mut converged = false;
        for _ in 0..16 {
            self.unlabeled_continue.push(head.clone());
            let prev_lc =
                lbl.and_then(|l| self.labeled_continue.insert(l.to_owned(), head.clone()));
            let next_head = self.walk_stmts(stmts, head.clone());
            self.unlabeled_continue.pop();
            if let Some(l) = lbl {
                restore_label(&mut self.labeled_continue, l, prev_lc);
            }
            if self.bailed {
                break;
            }
            if !head.union_with(&next_head) {
                converged = true;
                break;
            }
        }
        self.unlabeled_break.pop();
        if let Some(l) = lbl {
            restore_label(&mut self.labeled_break, l, prev_lb);
        }
        if !converged {
            self.bailed = true;
        }
        head
    }

    fn walk_while(
        &mut self,
        lbl: Option<&str>,
        cond: &Expr,
        stmts: &[Stmt],
        live: LocalBitSet,
    ) -> LocalBitSet {
        self.unlabeled_break.push(live.clone());
        let prev_lb = lbl.and_then(|l| self.labeled_break.insert(l.to_owned(), live.clone()));
        let mut head = live.clone();
        self.walk_expr(cond, &mut head);
        let mut converged = false;
        for _ in 0..16 {
            self.unlabeled_continue.push(head.clone());
            let prev_lc =
                lbl.and_then(|l| self.labeled_continue.insert(l.to_owned(), head.clone()));
            let mut body_in = self.walk_stmts(stmts, head.clone());
            self.unlabeled_continue.pop();
            if let Some(l) = lbl {
                restore_label(&mut self.labeled_continue, l, prev_lc);
            }
            if self.bailed {
                break;
            }
            body_in.union_with(&live);
            self.walk_expr(cond, &mut body_in);
            if !head.union_with(&body_in) {
                converged = true;
                break;
            }
        }
        self.unlabeled_break.pop();
        if let Some(l) = lbl {
            restore_label(&mut self.labeled_break, l, prev_lb);
        }
        if !converged {
            self.bailed = true;
        }
        head
    }

    fn walk_switch(
        &mut self,
        disc: &Expr,
        cases: &[jsast::SwitchCase],
        live: LocalBitSet,
    ) -> LocalBitSet {
        let has_default = cases.iter().any(jsast::SwitchCase::is_default);
        self.unlabeled_break.push(live.clone());
        let mut fallthrough = live.clone();
        let mut dispatch = if has_default {
            LocalBitSet::new(self.n)
        } else {
            live
        };
        for c in cases.iter().rev() {
            let case_in = self.walk_stmts(c.body(), fallthrough);
            fallthrough = case_in.clone();
            dispatch.union_with(&case_in);
            if let jsast::SwitchCase::Cases { first, rest, .. } = c {
                for t in rest.iter().rev() {
                    self.walk_expr(t, &mut dispatch);
                }
                self.walk_expr(first, &mut dispatch);
            }
        }
        self.unlabeled_break.pop();
        self.walk_expr(disc, &mut dispatch);
        dispatch
    }

    fn walk_stmt(
        &mut self,
        stmt: &Stmt,
        mut live: LocalBitSet,
        outer_label: Option<&str>,
    ) -> LocalBitSet {
        match stmt {
            Stmt::ExprStmt(e) | Stmt::Let(_, Some(e)) | Stmt::Const(_, e) => {
                self.walk_expr(e, &mut live);
                live
            }
            Stmt::Lets(decls) => {
                for (_, init) in decls.iter().rev() {
                    if let Some(e) = init {
                        self.walk_expr(e, &mut live);
                    }
                }
                live
            }
            Stmt::Return(opt) => {
                let mut out = LocalBitSet::new(self.n);
                if let Some(e) = opt {
                    self.walk_expr(e, &mut out);
                }
                out
            }
            Stmt::Throw(e) => {
                let mut out = LocalBitSet::new(self.n);
                self.union_handlers(&mut out);
                self.walk_expr(e, &mut out);
                out
            }
            Stmt::Break(None) => self.jump_target(self.unlabeled_break.last().cloned()),
            Stmt::Break(Some(lbl)) => self.jump_target(self.labeled_break.get(lbl).cloned()),
            Stmt::Continue(None) => self.jump_target(self.unlabeled_continue.last().cloned()),
            Stmt::Continue(Some(lbl)) => self.jump_target(self.labeled_continue.get(lbl).cloned()),
            Stmt::Block(stmts) => self.walk_stmts(stmts, live),
            Stmt::If(cond, then_b, else_b) => {
                let then_in = self.walk_stmts(then_b, live.clone());
                let else_in = match else_b {
                    Some(eb) => self.walk_stmts(eb, live),
                    None => live,
                };
                let mut merged = then_in;
                merged.union_with(&else_in);
                self.walk_expr(cond, &mut merged);
                merged
            }
            Stmt::Labeled(lbl, inner) => {
                if matches!(inner.as_ref(), Stmt::While(..) | Stmt::LoopForever(..)) {
                    return self.walk_stmt(inner, live, Some(lbl.as_str()));
                }
                let prev = self.labeled_break.insert(lbl.clone(), live.clone());
                let out = self.walk_stmt(inner, live, None);
                restore_label(&mut self.labeled_break, lbl, prev);
                out
            }
            Stmt::LoopForever(stmts) => self.walk_loop_forever(outer_label, stmts, live),
            Stmt::While(cond, stmts) => self.walk_while(outer_label, cond, stmts, live),
            Stmt::Switch(disc, cases) => self.walk_switch(disc, cases, live),
            Stmt::TryCatch {
                body,
                binding: _,
                handler,
            } => {
                let handler_in = self.walk_stmts(handler, live.clone());
                self.handler_live.push(handler_in.clone());
                let mut body_in = self.walk_stmts(body, live);
                self.handler_live.pop();
                body_in.union_with(&handler_in);
                body_in
            }
            Stmt::Let(_, None)
            | Stmt::FunctionDecl { .. }
            | Stmt::Import { .. }
            | Stmt::Comment(_)
            | Stmt::Loc(_) => live,
        }
    }

    fn jump_target(&mut self, target: Option<LocalBitSet>) -> LocalBitSet {
        match target {
            Some(live) => live,
            None => {
                self.bailed = true;
                LocalBitSet::new(self.n)
            }
        }
    }

    fn walk_assign_target_subexprs(&mut self, target: &AssignTarget, live: &mut LocalBitSet) {
        match target {
            AssignTarget::Ident(_) => {}
            AssignTarget::Member { object: o, .. } => self.walk_expr(o, live),
            AssignTarget::Index(o, i) => {
                self.walk_expr(i, live);
                self.walk_expr(o, live);
            }
        }
    }

    fn walk_expr(&mut self, expr: &Expr, live: &mut LocalBitSet) {
        match expr {
            Expr::Ident(n) => {
                if let Some(&idx) = self.cand_idx.get(n) {
                    live.set(idx);
                }
            }
            Expr::Assign(lhs, rhs) => {
                if let AssignTarget::Ident(n) = lhs {
                    if let Some(&idx) = self.cand_idx.get(n) {
                        self.graph.add_def(idx, live, &self.handler_live);
                        live.clear(idx);
                    }
                    self.walk_expr(rhs, live);
                } else {
                    // Non-ident LHS (`arr[i] = rhs`, `obj.p = rhs`): JS evaluates LHS before RHS.
                    self.walk_expr(rhs, live);
                    self.walk_assign_target_subexprs(lhs, live);
                }
            }
            Expr::CompoundAssign(_, lhs, rhs) => {
                if let AssignTarget::Ident(n) = lhs {
                    if let Some(&idx) = self.cand_idx.get(n) {
                        self.graph.add_def(idx, live, &self.handler_live);
                        self.walk_expr(rhs, live);
                        live.set(idx);
                    } else {
                        self.walk_expr(rhs, live);
                    }
                } else {
                    self.walk_expr(rhs, live);
                    self.walk_assign_target_subexprs(lhs, live);
                }
            }
            Expr::Binary(BinOp::And | BinOp::Or, l, r) => {
                let mut r_live = live.clone();
                self.walk_expr(r, &mut r_live);
                live.union_with(&r_live);
                self.walk_expr(l, live);
            }
            Expr::Cond(c, t, e) => {
                let mut t_live = live.clone();
                self.walk_expr(t, &mut t_live);
                let mut e_live = live.clone();
                self.walk_expr(e, &mut e_live);
                *live = t_live;
                live.union_with(&e_live);
                self.walk_expr(c, live);
            }
            Expr::Binary(_, l, r) => {
                self.walk_expr(r, live);
                self.walk_expr(l, live);
            }
            Expr::Index(o, i) => {
                self.walk_expr(i, live);
                self.walk_expr(o, live);
            }
            Expr::Member(o, _) | Expr::Unary(_, o) => self.walk_expr(o, live),
            Expr::Call(c, args) | Expr::New(c, args) => {
                for a in args.iter().rev() {
                    self.walk_expr(a.expr(), live);
                }
                self.walk_expr(c, live);
            }
            Expr::Object(entries) => {
                for (_, v) in entries.iter().rev() {
                    self.walk_expr(v, live);
                }
            }
            Expr::Array(items) => {
                for x in items.iter().rev() {
                    self.walk_expr(x.expr(), live);
                }
            }
            Expr::Seq(items) => {
                for x in items.iter().rev() {
                    self.walk_expr(x, live);
                }
            }
            Expr::Arrow(..)
            | Expr::Raw(_)
            | Expr::Num(_)
            | Expr::BigInt(_)
            | Expr::Str(_)
            | Expr::Bool(_)
            | Expr::Undefined
            | Expr::Null => {}
        }
    }
}

// =============================================================================================
// Type-aware JS value-bucket fixpoint classification
// =============================================================================================

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum ValueBucket {
    Unseen,
    Int32,
    Number,
    BigInt,
    Bool,
    String,
    SpillErr,
    Int32Array,
    Uint32Array,
    Other,
}

impl ValueBucket {
    fn join(self, other: Self) -> Self {
        if self == Self::Unseen {
            other
        } else if other == Self::Unseen || self == other {
            self
        } else if matches!(
            (self, other),
            (Self::Int32, Self::Number) | (Self::Number, Self::Int32)
        ) {
            Self::Number
        } else {
            Self::Other
        }
    }
}

fn is_strict_i32_num(n: f64) -> bool {
    n.is_finite()
        && n >= f64::from(i32::MIN)
        && n <= f64::from(i32::MAX)
        && n.fract() == 0.0
        && (n != 0.0 || !n.is_sign_negative())
}

fn const_ushr_positive_shift(e: &Expr) -> bool {
    matches!(e, Expr::Num(n) if is_strict_i32_num(*n) && {
        let s = (*n as i32) & 31;
        s > 0
    })
}

fn is_bigint_as_int_32(e: &Expr, shadow: BuiltinShadow) -> bool {
    if shadow.has(BuiltinShadow::BIGINT) {
        return false;
    }
    let Expr::Call(callee, args) = e else {
        return false;
    };
    let Expr::Member(obj, method) = callee.as_ref() else {
        return false;
    };
    if !matches!(obj.as_ref(), Expr::Ident(id) if id == "BigInt") || method != "asIntN" {
        return false;
    }
    matches!(
        args.first().and_then(|a| a.as_value()),
        Some(Expr::Num(n)) if *n == 32.0
    )
}

fn expr_bucket(
    expr: &Expr,
    lookup: &impl Fn(&str) -> ValueBucket,
    shadow: BuiltinShadow,
) -> ValueBucket {
    match expr {
        Expr::Bool(_) => ValueBucket::Bool,
        Expr::BigInt(_) => ValueBucket::BigInt,
        Expr::Num(n) => {
            if is_strict_i32_num(*n) {
                ValueBucket::Int32
            } else {
                ValueBucket::Number
            }
        }
        Expr::Str(_) => ValueBucket::String,
        Expr::Ident(n) => lookup(n),
        Expr::Unary(UnOp::Not, _) => ValueBucket::Bool,
        Expr::Unary(UnOp::TypeOf, _) => ValueBucket::String,
        Expr::Unary(UnOp::Neg, inner) => match expr_bucket(inner, lookup, shadow) {
            ValueBucket::Unseen => ValueBucket::Unseen,
            ValueBucket::BigInt => ValueBucket::BigInt,
            ValueBucket::Int32 | ValueBucket::Number | ValueBucket::Bool => ValueBucket::Number,
            _ => ValueBucket::Other,
        },
        Expr::Unary(UnOp::BitNot, inner) => match expr_bucket(inner, lookup, shadow) {
            ValueBucket::Unseen => ValueBucket::Unseen,
            ValueBucket::BigInt => ValueBucket::BigInt,
            ValueBucket::Int32 | ValueBucket::Number | ValueBucket::Bool => ValueBucket::Int32,
            _ => ValueBucket::Other,
        },
        Expr::Binary(
            BinOp::StrictEq
            | BinOp::StrictNe
            | BinOp::Eq
            | BinOp::Ne
            | BinOp::Lt
            | BinOp::Le
            | BinOp::Gt
            | BinOp::Ge,
            _,
            _,
        ) => ValueBucket::Bool,
        Expr::Binary(BinOp::UShr, _, r) => {
            if const_ushr_positive_shift(r) {
                ValueBucket::Int32
            } else {
                ValueBucket::Number
            }
        }
        Expr::Binary(
            BinOp::BitAnd | BinOp::BitOr | BinOp::BitXor | BinOp::Shl | BinOp::Shr,
            l,
            r,
        ) => {
            let lb = expr_bucket(l, lookup, shadow);
            let rb = expr_bucket(r, lookup, shadow);
            let is_num = |b: ValueBucket| {
                matches!(
                    b,
                    ValueBucket::Int32 | ValueBucket::Number | ValueBucket::Bool
                )
            };
            if lb == ValueBucket::BigInt || rb == ValueBucket::BigInt {
                if is_num(lb) || is_num(rb) {
                    ValueBucket::Other
                } else {
                    ValueBucket::BigInt
                }
            } else if is_num(lb) || is_num(rb) {
                ValueBucket::Int32
            } else if lb == ValueBucket::Unseen || rb == ValueBucket::Unseen {
                ValueBucket::Unseen
            } else {
                ValueBucket::Other
            }
        }
        Expr::Binary(BinOp::Add, l, r) => {
            let lb = expr_bucket(l, lookup, shadow);
            let rb = expr_bucket(r, lookup, shadow);
            if lb == ValueBucket::String || rb == ValueBucket::String {
                return ValueBucket::String;
            }
            let is_num = |b: ValueBucket| {
                matches!(
                    b,
                    ValueBucket::Int32 | ValueBucket::Number | ValueBucket::Bool
                )
            };
            if lb == ValueBucket::BigInt || rb == ValueBucket::BigInt {
                if is_num(lb) || is_num(rb) {
                    ValueBucket::Other
                } else {
                    ValueBucket::BigInt
                }
            } else if is_num(lb) && is_num(rb) {
                ValueBucket::Number
            } else if (lb == ValueBucket::Unseen && (is_num(rb) || rb == ValueBucket::Unseen))
                || (rb == ValueBucket::Unseen && is_num(lb))
            {
                ValueBucket::Unseen
            } else {
                ValueBucket::Other
            }
        }
        Expr::Binary(BinOp::Sub | BinOp::Mul | BinOp::Div | BinOp::Rem, l, r) => {
            let lb = expr_bucket(l, lookup, shadow);
            let rb = expr_bucket(r, lookup, shadow);
            let is_num = |b: ValueBucket| {
                matches!(
                    b,
                    ValueBucket::Int32 | ValueBucket::Number | ValueBucket::Bool
                )
            };
            if lb == ValueBucket::BigInt || rb == ValueBucket::BigInt {
                if is_num(lb) || is_num(rb) {
                    ValueBucket::Other
                } else {
                    ValueBucket::BigInt
                }
            } else if is_num(lb) || is_num(rb) {
                ValueBucket::Number
            } else if lb == ValueBucket::Unseen || rb == ValueBucket::Unseen {
                ValueBucket::Unseen
            } else {
                ValueBucket::Other
            }
        }
        Expr::Binary(BinOp::And | BinOp::Or, l, r) => {
            expr_bucket(l, lookup, shadow).join(expr_bucket(r, lookup, shadow))
        }
        Expr::New(ctor, _) => match ctor.as_ref() {
            Expr::Ident(id) if id == "Int32Array" && !shadow.has(BuiltinShadow::INT32_ARRAY) => {
                ValueBucket::Int32Array
            }
            Expr::Ident(id) if id == "Uint32Array" && !shadow.has(BuiltinShadow::UINT32_ARRAY) => {
                ValueBucket::Uint32Array
            }
            _ => ValueBucket::Other,
        },
        Expr::Index(base, _) => match expr_bucket(base, lookup, shadow) {
            ValueBucket::Int32Array => ValueBucket::Int32,
            ValueBucket::Uint32Array => ValueBucket::Number,
            ValueBucket::Unseen => ValueBucket::Unseen,
            _ => ValueBucket::Other,
        },
        Expr::Call(c, args) => {
            if !shadow.has(BuiltinShadow::MATH) {
                if let Some(m) = math_member(c) {
                    return match m {
                        "imul" | "clz32" => ValueBucket::Int32,
                        _ => ValueBucket::Number,
                    };
                }
            }
            if let Expr::Member(obj, m) = c.as_ref() {
                if !shadow.has(BuiltinShadow::BIGINT)
                    && matches!(obj.as_ref(), Expr::Ident(id) if id == "BigInt")
                    && (m == "asIntN" || m == "asUintN")
                {
                    return ValueBucket::BigInt;
                }
                if m == "slice" || m == "subarray" {
                    return match expr_bucket(obj, lookup, shadow) {
                        ValueBucket::Int32Array => ValueBucket::Int32Array,
                        ValueBucket::Uint32Array => ValueBucket::Uint32Array,
                        ValueBucket::Unseen => ValueBucket::Unseen,
                        _ => ValueBucket::Other,
                    };
                }
                if m == "charCodeAt" {
                    return ValueBucket::Number;
                }
                if m == "isArray" || m == "startsWith" || m == "endsWith" {
                    return ValueBucket::Bool;
                }
            } else if let Expr::Ident(id) = c.as_ref() {
                if id == "Number" && !shadow.has(BuiltinShadow::NUMBER) {
                    if args.len() == 1
                        && args[0]
                            .as_value()
                            .is_some_and(|arg| is_bigint_as_int_32(arg, shadow))
                    {
                        return ValueBucket::Int32;
                    }
                    return ValueBucket::Number;
                }
                if id == "BigInt" && !shadow.has(BuiltinShadow::BIGINT) {
                    return ValueBucket::BigInt;
                }
                if id == "Boolean" && !shadow.has(BuiltinShadow::BOOLEAN) {
                    return ValueBucket::Bool;
                }
            }
            ValueBucket::Other
        }
        Expr::Cond(_, t, e) => expr_bucket(t, lookup, shadow).join(expr_bucket(e, lookup, shadow)),
        Expr::Seq(items) => items
            .last()
            .map_or(ValueBucket::Other, |e| expr_bucket(e, lookup, shadow)),
        Expr::Assign(_, rhs) => expr_bucket(rhs, lookup, shadow),
        _ => ValueBucket::Other,
    }
}

fn classify_buckets(
    cand_idx: &HashMap<String, usize>,
    n: usize,
    prefix: &[Stmt],
    stmts: &[Stmt],
    shadow: BuiltinShadow,
) -> Vec<ValueBucket> {
    let mut non_cand_written: HashSet<String> = HashSet::new();
    visit_local_writes_stmts_with(stmts, WriteScanMode::LOCAL_ONLY, |name, kind, _ctx| {
        if !cand_idx.contains_key(name) && !matches!(kind, LocalWrite::LetUninit) {
            non_cand_written.insert(name.to_owned());
        }
    });

    // Track immutable prefix `let x = ...` / `const x = ...` initializers (e.g., `new Int32Array(...)`)
    // so reads like `arr[i]` inherit the array's element bucket cleanly.
    let mut prefix_buckets: HashMap<&str, ValueBucket> = HashMap::new();
    let empty_lookup = |name: &str| {
        if name.starts_with("$r") {
            ValueBucket::SpillErr
        } else {
            ValueBucket::Other
        }
    };
    for stmt in prefix {
        match stmt {
            Stmt::Let(name, Some(init)) | Stmt::Const(name, init) => {
                if !cand_idx.contains_key(name) && !non_cand_written.contains(name.as_str()) {
                    let b = expr_bucket(init, &empty_lookup, shadow);
                    if b != ValueBucket::Unseen && b != ValueBucket::Other {
                        prefix_buckets.insert(name.as_str(), b);
                    }
                }
            }
            Stmt::Lets(decls) => {
                for (name, init) in decls {
                    if let Some(init) = init {
                        if !cand_idx.contains_key(name) && !non_cand_written.contains(name.as_str())
                        {
                            let b = expr_bucket(init, &empty_lookup, shadow);
                            if b != ValueBucket::Unseen && b != ValueBucket::Other {
                                prefix_buckets.insert(name.as_str(), b);
                            }
                        }
                    }
                }
            }
            _ => {}
        }
    }

    let mut buckets = vec![ValueBucket::Unseen; n];
    for _ in 0..=n.saturating_mul(3).max(8) {
        let mut next = buckets.clone();
        let lookup = |name: &str| -> ValueBucket {
            if let Some(&src) = cand_idx.get(name) {
                return buckets[src];
            }
            if name.starts_with("$r") {
                return ValueBucket::SpillErr;
            }
            prefix_buckets
                .get(name)
                .copied()
                .unwrap_or(ValueBucket::Other)
        };
        visit_local_writes_stmts_with(stmts, WriteScanMode::LOCAL_ONLY, |name, kind, _ctx| {
            if let Some(&idx) = cand_idx.get(name) {
                if next[idx] == ValueBucket::Other {
                    return;
                }
                let b = match kind {
                    LocalWrite::Assign(rhs) => expr_bucket(rhs, &lookup, shadow),
                    LocalWrite::CompoundAssign => ValueBucket::Number,
                    _ => return,
                };
                next[idx] = next[idx].join(b);
            }
        });
        if next == buckets {
            break;
        }
        buckets = next;
    }
    for b in &mut buckets {
        if *b == ValueBucket::Unseen {
            *b = ValueBucket::Other;
        }
    }
    buckets
}

// =============================================================================================
// Welsh-Powell bucketed coloring & AST renamer
// =============================================================================================

struct Coalescer<'a> {
    candidates: &'a [String],
    graph: &'a InterferenceGraph,
    buckets: Option<&'a [ValueBucket]>,
    live_at_entry: &'a LocalBitSet,
}

impl Coalescer<'_> {
    /// Greedy Welsh-Powell graph coloring over non-entry-live candidates.
    ///
    /// When `buckets` is `Some`, coloring stays strictly within each `ValueBucket` so V8
    /// Smi/Double/Object representations remain monomorphic (`CoalescePolicy::Speed`). When
    /// `buckets` is `None`, disjoint lifetimes coalesce across buckets to minimize local count
    /// and multi-character identifier entropy (`CoalescePolicy::Size`). Any variable live at
    /// function entry may read its initial `undefined` value, so keep it pinned in its own
    /// dedicated slot.
    fn compute_rename_map(&self) -> HashMap<String, String> {
        let n = self.candidates.len();
        let mut order: Vec<usize> = (0..n)
            .filter(|&i| !self.live_at_entry.contains(i))
            .collect();
        order.sort_by(|&a, &b| {
            self.graph
                .degree(b)
                .cmp(&self.graph.degree(a))
                .then_with(|| a.cmp(&b))
        });

        let mut color_of: Vec<Option<usize>> = vec![None; n];
        let mut color_name: Vec<String> = Vec::new();
        let mut color_bucket: Vec<ValueBucket> = Vec::new();
        let mut used_stamp: Vec<u32> = Vec::new();
        let mut stamp: u32 = 0;
        for v in order {
            let vb = self.buckets.map(|b| b[v]);
            stamp += 1;
            for u in self.graph.neighbors(v) {
                if let Some(c) = color_of[u] {
                    used_stamp[c] = stamp;
                }
            }
            let chosen = (0..color_name.len())
                .find(|&c| vb.is_none_or(|b| color_bucket[c] == b) && used_stamp[c] != stamp)
                .unwrap_or_else(|| {
                    let c = color_name.len();
                    color_name.push(self.candidates[v].clone());
                    color_bucket.push(vb.unwrap_or(ValueBucket::Other));
                    used_stamp.push(0);
                    c
                });
            color_of[v] = Some(chosen);
        }

        let mut rename: HashMap<String, String> = HashMap::new();
        for (idx, name) in self.candidates.iter().enumerate() {
            if let Some(c) = color_of[idx] {
                let target = &color_name[c];
                if target != name {
                    rename.insert(name.clone(), target.clone());
                }
            }
        }
        rename
    }
}

fn strip_self_assign_stmts(stmts: &mut Vec<Stmt>, targets: &HashSet<&str>) {
    stmts.retain(|stmt| {
        !matches!(
            stmt,
            Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(lhs), rhs))
                if matches!(rhs.as_ref(), Expr::Ident(r) if r == lhs)
                    && targets.contains(lhs.as_str())
        )
    });
    for stmt in stmts {
        strip_self_assign_in_stmt(stmt, targets);
    }
}

fn strip_self_assign_in_stmt(stmt: &mut Stmt, targets: &HashSet<&str>) {
    match stmt {
        Stmt::Block(inner) | Stmt::LoopForever(inner) | Stmt::While(_, inner) => {
            strip_self_assign_stmts(inner, targets);
        }
        Stmt::If(_, then_b, else_b) => {
            strip_self_assign_stmts(then_b, targets);
            if let Some(eb) = else_b {
                strip_self_assign_stmts(eb, targets);
            }
        }
        Stmt::Labeled(_, inner) => strip_self_assign_in_stmt(inner, targets),
        Stmt::Switch(_, cases) => {
            for case in cases {
                strip_self_assign_stmts(case.body_mut(), targets);
            }
        }
        Stmt::TryCatch { body, handler, .. } => {
            strip_self_assign_stmts(body, targets);
            strip_self_assign_stmts(handler, targets);
        }
        _ => {}
    }
}

fn apply_renames_and_prune(
    body: &mut Vec<Stmt>,
    mut prefix_end: usize,
    rename: &HashMap<String, String>,
    unused_decls: &HashSet<String>,
) {
    if !rename.is_empty() {
        rename_idents_local_stmts(&mut body[prefix_end..], rename);
        let targets: HashSet<&str> = rename.values().map(String::as_str).collect();
        let mut tail = body.split_off(prefix_end);
        strip_self_assign_stmts(&mut tail, &targets);
        body.extend(tail);
    }
    let mut i = 0;
    while i < prefix_end {
        let remove = match &mut body[i] {
            Stmt::Lets(decls) => {
                decls.retain(|(n, init)| {
                    init.is_some() || (!rename.contains_key(n) && !unused_decls.contains(n))
                });
                decls.is_empty()
            }
            Stmt::Let(n, None) => rename.contains_key(n) || unused_decls.contains(n),
            _ => false,
        };
        if remove {
            body.remove(i);
            prefix_end -= 1;
        } else {
            i += 1;
        }
    }
}

// =============================================================================================
// Entry points
// =============================================================================================

/// Identifies every top-level function declaration sitting on a direct-call cycle
/// (either directly self-recursive or part of a mutually-recursive SCC).
pub(crate) fn recursive_function_names<'a>(
    decls: impl IntoIterator<Item = &'a Stmt>,
) -> HashSet<String> {
    let mut fn_decls: Vec<(&'a str, &'a [Stmt])> = Vec::new();
    let mut name_to_idx: HashMap<&'a str, usize> = HashMap::new();
    for decl in decls {
        if let Stmt::FunctionDecl { name, body, .. } = decl {
            let idx = fn_decls.len();
            if name_to_idx.insert(name.as_str(), idx).is_none() {
                fn_decls.push((name.as_str(), body.as_slice()));
            }
        }
    }
    let n = fn_decls.len();
    let mut edges: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (i, (_, body)) in fn_decls.iter().enumerate() {
        let mut seen = HashSet::new();
        let _ = jsast::try_visit_each_expr(body, |expr| {
            if let Expr::Call(callee, _) = expr {
                if let Expr::Ident(id) = callee.as_ref() {
                    if let Some(&target) = name_to_idx.get(id.as_str()) {
                        if seen.insert(target) {
                            edges[i].push(target);
                        }
                    }
                }
            }
            std::ops::ControlFlow::<()>::Continue(())
        });
    }
    let cyclic = crate::analysis::graph::cyclic_nodes(n, |i| edges[i].iter().copied());
    fn_decls
        .into_iter()
        .zip(cyclic)
        .filter(|&(_, is_cyclic)| is_cyclic)
        .map(|((name, _), _)| name.to_owned())
        .collect()
}

/// Minimum number of live uninitialized local candidates before running liveness-based
/// register coalescing under [`CoalescePolicy::Speed`]. Keeps hot frames below V8 Ignition's
/// 128-register `.Wide` operand cliff and JSC FTL's candidate cost ceiling while preserving
/// strict `ValueBucket` separation.
const SPEED_COALESCE_MIN_UNINIT_LOCALS: usize = 64;

/// Policy governing liveness-based local slot coalescing.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum CoalescePolicy {
    /// Speed-first (`release-speed` / default optimized): prune genuinely dead uninitialized
    /// `let`s (`>= 1`) for every function, coalesce frames with `>= 64` live uninitialized
    /// locals, and keep `ValueBucket`s strictly separated to preserve V8/JSC
    /// Smi/Int32/Double/Object monomorphism.
    Speed { is_recursive: bool },
    /// Size-first (`release-size`): prune dead uninitialized `let`s (`>= 1`) and coalesce
    /// disjoint lifetimes (`>= 2`) across `ValueBucket`s to minimize local count and
    /// multi-character identifier entropy.
    Size,
}

impl CoalescePolicy {
    /// Minimum number of leading uninitialized `let` declarations required before running
    /// candidate collection / dead-decl pruning.
    pub(crate) const fn min_prefix_uninit(self) -> usize {
        match self {
            Self::Speed { .. } | Self::Size => 1,
        }
    }

    const fn min_coalesce_candidates(self) -> usize {
        match self {
            Self::Speed { is_recursive } => {
                let _ = is_recursive;
                SPEED_COALESCE_MIN_UNINIT_LOCALS
            }
            Self::Size => 2,
        }
    }

    const fn respect_value_buckets(self) -> bool {
        match self {
            Self::Speed { .. } => true,
            Self::Size => false,
        }
    }
}

/// Liveness-based local slot coalescing over a finalized `Stmt::FunctionDecl`.
///
/// Must run AFTER `hoist_consts::run` and `bstr::rewrite` so single-assignment AST analyses
/// (`elide_ascii_only_bstr_in`, `elide_known_ascii_bstr_out`, `elide_proven_bstr_sub`,
/// `find_read_only_const_slice_init`, `split_bigint_props`) see pristine SSA-style locals first.
///
/// Returns `true` iff any local was coalesced or any dead uninitialized `let` was pruned.
pub(crate) fn coalesce_disjoint_locals_decl(decl: &mut Stmt, policy: CoalescePolicy) -> bool {
    let Stmt::FunctionDecl { params, body, .. } = decl else {
        return false;
    };
    let min_coalesce = policy.min_coalesce_candidates();
    let min_prefix_uninit = policy.min_prefix_uninit();
    coalesce_disjoint_locals_inner(
        params,
        body,
        min_prefix_uninit,
        min_coalesce,
        policy.respect_value_buckets(),
    )
}

#[cfg(test)]
pub(super) fn body_calls_self(self_name: &str, stmts: &[Stmt]) -> bool {
    jsast::any_expr_in_stmts(stmts, |expr| {
        matches!(
            expr,
            Expr::Call(callee, _) if matches!(callee.as_ref(), Expr::Ident(id) if id == self_name)
        )
    })
}

#[cfg(test)]
pub(super) fn coalesce_disjoint_locals_with_threshold(
    params: &[String],
    body: &mut Vec<Stmt>,
    min_candidates: usize,
) {
    coalesce_disjoint_locals_inner(params, body, min_candidates, min_candidates, true);
}

fn coalesce_disjoint_locals_inner(
    params: &[String],
    body: &mut Vec<Stmt>,
    min_prefix_uninit: usize,
    min_coalesce: usize,
    respect_buckets: bool,
) -> bool {
    let Some(cands) = collect_candidates(params, body, min_prefix_uninit, min_coalesce) else {
        return false;
    };
    let n = cands.candidates.len();
    let mut rename = if n >= min_coalesce && n <= 8192 {
        if let Some((live_at_entry, graph)) =
            LivenessScan::analyze(&cands.cand_idx, n, &body[cands.prefix_end..])
        {
            let buckets = respect_buckets.then(|| {
                classify_buckets(
                    &cands.cand_idx,
                    n,
                    &body[..cands.prefix_end],
                    &body[cands.prefix_end..],
                    cands.shadowed,
                )
            });
            Coalescer {
                candidates: &cands.candidates,
                graph: &graph,
                buckets: buckets.as_deref(),
                live_at_entry: &live_at_entry,
            }
            .compute_rename_map()
        } else {
            HashMap::new()
        }
    } else {
        HashMap::new()
    };
    if !rename.is_empty() && (crate::opt::witness::enabled() || cfg!(test)) {
        if let Err(errors) = crate::lower::js::verify_ast::verify_coalesce_renames(
            &body[cands.prefix_end..],
            params,
            &rename,
        ) {
            if crate::opt::witness::strict_zero_failures() || cfg!(test) {
                panic!(
                    "local coalescing witness verification failed: {}",
                    crate::lower::js::verify_ast::format_errors(&errors)
                );
            }
            // Fail closed in non-strict witness mode: decline the unsound rename map rather
            // than applying an interfering coalescing assignment.
            rename.clear();
        }
    }
    let mut changed = false;
    if !rename.is_empty() || !cands.unused_decls.is_empty() {
        apply_renames_and_prune(body, cands.prefix_end, &rename, &cands.unused_decls);
        changed = true;
    }
    if super::dce_copy::collapse_overwritten_ephemeral_rt_box(params, body) {
        changed = true;
    }
    changed
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lower::js::verify_ast::{verify_coalesce_renames, AstVerifyError};

    #[test]
    fn coalesce_passes_regalloc2_verifier_on_disjoint_cfg_and_rejects_injected_interference() {
        let params = vec!["arr".to_owned(), "flag".to_owned(), "tag".to_owned()];
        let body = vec![
            jsast::lets(vec![
                ("t0".to_owned(), None),
                ("t1".to_owned(), None),
                ("t2".to_owned(), None),
            ]),
            // Disjoint sequential uses of `t0` then `t1`, with `t2` live across a `try/catch`.
            jsast::assign_stmt(AssignTarget::ident("t0"), jsast::num(1.0)),
            jsast::assign_stmt(
                AssignTarget::index(jsast::id("arr"), jsast::num(0.0)),
                jsast::id("t0"),
            ),
            jsast::assign_stmt(AssignTarget::ident("t1"), jsast::num(2.0)),
            jsast::assign_stmt(
                AssignTarget::index(jsast::id("arr"), jsast::num(1.0)),
                jsast::id("t1"),
            ),
            jsast::assign_stmt(AssignTarget::ident("t2"), jsast::num(3.0)),
            Stmt::TryCatch {
                body: vec![jsast::if_(
                    jsast::id("flag"),
                    vec![jsast::expr_stmt(jsast::call(
                        jsast::id("may_throw"),
                        vec![jsast::id("tag")],
                    ))],
                )],
                binding: "err".to_owned(),
                handler: vec![jsast::ret(jsast::id("t2"))],
            },
            jsast::ret(jsast::id("t2")),
        ];

        // Real coalescing runs `verify_coalesce_renames` under `cfg!(test)` and must succeed
        // (merging `t0`/`t1`, while keeping `t2` disjoint if live across `try/catch`).
        let mut coalesced = body.clone();
        assert!(coalesce_disjoint_locals_inner(
            &params,
            &mut coalesced,
            2,
            2,
            false
        ));

        // Injecting an interfering rename that aliases `t1` onto `t2` across a `try` write must
        // be caught by `verify_coalesce_renames`.
        let bad_body = vec![
            jsast::assign_stmt(AssignTarget::ident("t2"), jsast::num(3.0)),
            Stmt::TryCatch {
                body: vec![
                    jsast::assign_stmt(AssignTarget::ident("t1"), jsast::num(9.0)),
                    jsast::expr_stmt(jsast::call(jsast::id("may_throw"), vec![])),
                ],
                binding: "err".to_owned(),
                handler: vec![jsast::ret(jsast::id("t2"))],
            },
            jsast::ret(jsast::id("t2")),
        ];
        let bad_rename = HashMap::from([("t1".to_owned(), "t2".to_owned())]);
        let errs = verify_coalesce_renames(&bad_body, &params, &bad_rename)
            .expect_err("injected try/catch interference must be rejected");
        assert!(errs.iter().any(|e| matches!(
            e,
            AstVerifyError::CoalesceInterference { orig, slot, .. } if orig == "t2" && slot == "t2"
        )));
    }
}
