//! Dominated redundant guard elimination and hot/cold loop-versioned BCE.

use std::collections::{HashMap, HashSet};

use rcgjs_object::jsast::{self, BinOp, Expr, Stmt, UnOp, Visit};

use super::super::ast_util::{
    any_local_stmt, collect_written_idents_expr, collect_written_idents_stmts_with, exact_i32,
    exact_u32, exact_u64, expr_has_side_effect, expr_reads_ident, math_member,
    stmts_definitely_diverge, WriteScanMode,
};
use super::unroll::{detect_loop_counter, CounterInfo};
use super::util::{
    collect_any_prop_name_writes_expr, collect_any_prop_name_writes_stmts, count_stmts,
    expr_has_non_panic_call, stmts_have_index_write, stmts_have_mutating_nested_fn,
    stmts_have_non_panic_call,
};

// =================================================================================================
// 4. Dominated Redundant Guard Elimination & Constant-Table / Bitmask Bounds
// =================================================================================================

/// Pure expression equivalence key for dominated guard elimination (handles `g >>> 0`,
/// `g | 0`, `a & b`, `a + c`, `a - c`, and `obj.prop` with sound invalidation).
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
enum PureKey {
    Const(u32),
    Ident(String),
    UShr0(Box<PureKey>),
    BitOr0(Box<PureKey>),
    BitAnd(Box<PureKey>, Box<PureKey>),
    AddConst(Box<PureKey>, u32),
    SubConst(Box<PureKey>, u32),
    Member(String, String),
}

impl PureKey {
    fn collect_idents(&self, out: &mut Vec<String>) {
        match self {
            Self::Const(_) => {}
            Self::Ident(s) | Self::Member(s, _) => out.push(s.clone()),
            Self::UShr0(a) | Self::BitOr0(a) | Self::AddConst(a, _) | Self::SubConst(a, _) => {
                a.collect_idents(out);
            }
            Self::BitAnd(a, b) => {
                a.collect_idents(out);
                b.collect_idents(out);
            }
        }
    }

    fn mentions_ident(&self, ident: &str) -> bool {
        match self {
            Self::Const(_) => false,
            Self::Ident(s) | Self::Member(s, _) => s == ident,
            Self::UShr0(a) | Self::BitOr0(a) | Self::AddConst(a, _) | Self::SubConst(a, _) => {
                a.mentions_ident(ident)
            }
            Self::BitAnd(a, b) => a.mentions_ident(ident) || b.mentions_ident(ident),
        }
    }

    fn has_member(&self) -> bool {
        match self {
            Self::Const(_) | Self::Ident(_) => false,
            Self::Member(_, _) => true,
            Self::UShr0(a) | Self::BitOr0(a) | Self::AddConst(a, _) | Self::SubConst(a, _) => {
                a.has_member()
            }
            Self::BitAnd(a, b) => a.has_member() || b.has_member(),
        }
    }

    fn mentions_any_prop(&self, props: &HashSet<String>) -> bool {
        match self {
            Self::Const(_) | Self::Ident(_) => false,
            Self::Member(_, p) => props.contains(p),
            Self::UShr0(a) | Self::BitOr0(a) | Self::AddConst(a, _) | Self::SubConst(a, _) => {
                a.mentions_any_prop(props)
            }
            Self::BitAnd(a, b) => a.mentions_any_prop(props) || b.mentions_any_prop(props),
        }
    }

    fn is_non_nan_key(&self) -> bool {
        match self {
            Self::Const(_) | Self::UShr0(_) | Self::BitOr0(_) | Self::BitAnd(..) => true,
            Self::Member(_, prop) => {
                prop == "len" || prop == "length" || prop == rcgjs_object::ptr::LEN
            }
            Self::AddConst(a, _) | Self::SubConst(a, _) => a.is_non_nan_key(),
            Self::Ident(_) => false,
        }
    }
}

#[derive(Clone, Default)]
struct GuardEnv {
    known_true: HashSet<String>,
    known_false: HashSet<String>,
    /// Pairs `(idx_key, len_key)` proven `idx < len`.
    known_lt: HashSet<(PureKey, PureKey)>,
    /// Pairs `(a_key, b_key)` proven `a <= b` (multi-slice length domination & equality).
    known_le: HashSet<(PureKey, PureKey)>,
    /// Maps bool var `H` -> `(idx_key, len_key)` when `H = idx < len`.
    bool_lt_def: HashMap<String, (PureKey, PureKey)>,
    /// Maps local var `v` -> canonical pure expression (e.g. `t = g >>> 0` -> `UShr0(Ident("g"))`).
    expr_alias: HashMap<String, PureKey>,
    /// Maps local var `v` -> proven non-negative integer upper bound `<= u32`.
    upper_bounds: HashMap<String, u32>,
    /// Inverted dependency maps for O(deg) invalidation instead of scanning entire maps per write.
    alias_deps: HashMap<String, Vec<String>>,
    bool_lt_deps: HashMap<String, Vec<String>>,
    known_lt_deps: HashMap<String, Vec<(PureKey, PureKey)>>,
    known_le_deps: HashMap<String, Vec<(PureKey, PureKey)>>,
    /// Member-bearing entries tracked explicitly so `invalidate_members` is O(member entries)
    /// rather than scanning all pure scalar entries on every function call.
    member_aliases: Vec<String>,
    member_bool_lts: Vec<String>,
    member_known_lts: Vec<(PureKey, PureKey)>,
    member_known_les: Vec<(PureKey, PureKey)>,
}

impl GuardEnv {
    fn insert_alias(&mut self, dst: String, key: PureKey) {
        if key.has_member() {
            self.member_aliases.push(dst.clone());
        }
        let mut refs = Vec::new();
        key.collect_idents(&mut refs);
        for r in refs {
            self.alias_deps.entry(r).or_default().push(dst.clone());
        }
        self.expr_alias.insert(dst, key);
    }

    fn insert_bool_lt(&mut self, dst: String, pair: (PureKey, PureKey)) {
        if pair.0.has_member() || pair.1.has_member() {
            self.member_bool_lts.push(dst.clone());
        }
        let mut refs = Vec::new();
        pair.0.collect_idents(&mut refs);
        pair.1.collect_idents(&mut refs);
        for r in refs {
            self.bool_lt_deps.entry(r).or_default().push(dst.clone());
        }
        self.bool_lt_def.insert(dst, pair);
    }

    fn insert_known_lt(&mut self, pair: (PureKey, PureKey)) {
        if self.known_lt.insert(pair.clone()) {
            if pair.0.has_member() || pair.1.has_member() {
                self.member_known_lts.push(pair.clone());
            }
            let mut refs = Vec::new();
            pair.0.collect_idents(&mut refs);
            pair.1.collect_idents(&mut refs);
            for r in refs {
                self.known_lt_deps.entry(r).or_default().push(pair.clone());
            }
        }
    }

    fn insert_known_le(&mut self, pair: (PureKey, PureKey)) {
        if pair.0 == pair.1 {
            return;
        }
        if self.known_le.insert(pair.clone()) {
            if pair.0.has_member() || pair.1.has_member() {
                self.member_known_les.push(pair.clone());
            }
            let mut refs = Vec::new();
            pair.0.collect_idents(&mut refs);
            pair.1.collect_idents(&mut refs);
            for r in refs {
                self.known_le_deps.entry(r).or_default().push(pair.clone());
            }
        }
    }

    fn resolve_raw_key(&self, expr: &Expr) -> Option<PureKey> {
        if let Some(c) = exact_u32(expr) {
            return Some(PureKey::Const(c));
        }
        match expr {
            Expr::Ident(id) => Some(PureKey::Ident(id.clone())),
            Expr::Member(obj, prop) => match obj.as_ref() {
                Expr::Ident(base) => Some(PureKey::Member(base.clone(), prop.clone())),
                _ => None,
            },
            _ => None,
        }
    }

    fn record_le_exprs(&mut self, l: &Expr, r: &Expr) {
        if let (Some(lk), Some(rk)) = (self.resolve_key(l), self.resolve_key(r)) {
            self.insert_known_le((lk, rk));
        }
        if let (Some(rlk), Some(rrk)) = (self.resolve_raw_key(l), self.resolve_raw_key(r)) {
            self.insert_known_le((rlk, rrk));
        }
    }

    fn record_lt_exprs(&mut self, l: &Expr, r: &Expr) {
        if let (Some(lk), Some(rk)) = (self.resolve_key(l), self.resolve_key(r)) {
            self.insert_known_lt((lk.clone(), rk.clone()));
            self.insert_known_le((lk, rk));
        }
        if let (Some(rlk), Some(rrk)) = (self.resolve_raw_key(l), self.resolve_raw_key(r)) {
            self.insert_known_lt((rlk.clone(), rrk.clone()));
            self.insert_known_le((rlk, rrk));
        }
    }

    fn invalidate(&mut self, ident: &str) {
        self.known_true.remove(ident);
        self.known_false.remove(ident);
        self.upper_bounds.remove(ident);
        self.expr_alias.remove(ident);
        if let Some(deps) = self.alias_deps.remove(ident) {
            for dep in deps {
                if self
                    .expr_alias
                    .get(&dep)
                    .is_some_and(|k| k.mentions_ident(ident))
                {
                    self.expr_alias.remove(&dep);
                }
            }
        }
        self.bool_lt_def.remove(ident);
        if let Some(deps) = self.bool_lt_deps.remove(ident) {
            for dep in deps {
                if self
                    .bool_lt_def
                    .get(&dep)
                    .is_some_and(|(a, b)| a.mentions_ident(ident) || b.mentions_ident(ident))
                {
                    self.bool_lt_def.remove(&dep);
                }
            }
        }
        if let Some(pairs) = self.known_lt_deps.remove(ident) {
            for pair in pairs {
                self.known_lt.remove(&pair);
            }
        }
        if let Some(pairs) = self.known_le_deps.remove(ident) {
            for pair in pairs {
                self.known_le.remove(&pair);
            }
        }
    }

    /// Invalidates all keys that read heap properties (`Member(obj, prop)`), preserving pure
    /// local scalar/cast equivalences like `t = g >>> 0; t < c` across slice/field mutations!
    fn invalidate_members(&mut self) {
        for k in self.member_aliases.drain(..) {
            if self.expr_alias.get(&k).is_some_and(PureKey::has_member) {
                self.expr_alias.remove(&k);
            }
        }
        for k in self.member_bool_lts.drain(..) {
            if self
                .bool_lt_def
                .get(&k)
                .is_some_and(|(a, b)| a.has_member() || b.has_member())
            {
                self.bool_lt_def.remove(&k);
            }
        }
        for pair in self.member_known_lts.drain(..) {
            self.known_lt.remove(&pair);
        }
        for pair in self.member_known_les.drain(..) {
            self.known_le.remove(&pair);
        }
    }

    /// Fine-grained invalidation for call-free loops: preserves invariant `.len`/`$l` facts like
    /// `k.len <= m.len && k.len <= n.len` when the loop never writes `.len`/`$l`.
    fn invalidate_prop_names(&mut self, written_props: &HashSet<String>, has_index_write: bool) {
        if written_props.is_empty() && !has_index_write {
            return;
        }
        let mut props = written_props.clone();
        if has_index_write {
            props.insert("length".to_owned());
        }
        let mut kept_aliases = Vec::new();
        for k in self.member_aliases.drain(..) {
            if self
                .expr_alias
                .get(&k)
                .is_some_and(|v| v.mentions_any_prop(&props))
            {
                self.expr_alias.remove(&k);
            } else {
                kept_aliases.push(k);
            }
        }
        self.member_aliases = kept_aliases;

        let mut kept_blt = Vec::new();
        for k in self.member_bool_lts.drain(..) {
            if self
                .bool_lt_def
                .get(&k)
                .is_some_and(|(a, b)| a.mentions_any_prop(&props) || b.mentions_any_prop(&props))
            {
                self.bool_lt_def.remove(&k);
            } else {
                kept_blt.push(k);
            }
        }
        self.member_bool_lts = kept_blt;

        let mut kept_lt = Vec::new();
        for pair in self.member_known_lts.drain(..) {
            if pair.0.mentions_any_prop(&props) || pair.1.mentions_any_prop(&props) {
                self.known_lt.remove(&pair);
            } else {
                kept_lt.push(pair);
            }
        }
        self.member_known_lts = kept_lt;

        let mut kept_le = Vec::new();
        for pair in self.member_known_les.drain(..) {
            if pair.0.mentions_any_prop(&props) || pair.1.mentions_any_prop(&props) {
                self.known_le.remove(&pair);
            } else {
                kept_le.push(pair);
            }
        }
        self.member_known_les = kept_le;
    }

    fn resolve_key(&self, expr: &Expr) -> Option<PureKey> {
        self.resolve_key_depth(expr, 0)
    }

    fn resolve_key_depth(&self, expr: &Expr, depth: u8) -> Option<PureKey> {
        if depth >= 6 {
            return None;
        }
        if let Some(c) = exact_u32(expr) {
            return Some(PureKey::Const(c));
        }
        match expr {
            Expr::Ident(id) => Some(
                self.expr_alias
                    .get(id)
                    .cloned()
                    .unwrap_or_else(|| PureKey::Ident(id.clone())),
            ),
            Expr::Member(obj, prop) => match obj.as_ref() {
                Expr::Ident(base) => Some(PureKey::Member(base.clone(), prop.clone())),
                _ => None,
            },
            Expr::Binary(BinOp::UShr, l, r) if exact_u32(r) == Some(0) => {
                let inner = self.resolve_key_depth(l, depth + 1)?;
                // `UShr0(UShr0(x))` and `UShr0(Const(c))` are idempotent!
                match inner {
                    PureKey::Const(_) | PureKey::UShr0(_) => Some(inner),
                    other => Some(PureKey::UShr0(Box::new(other))),
                }
            }
            Expr::Binary(BinOp::BitOr, l, r) if exact_i32(r) == Some(0) => {
                let inner = self.resolve_key_depth(l, depth + 1)?;
                match inner {
                    PureKey::BitOr0(_) => Some(inner),
                    other => Some(PureKey::BitOr0(Box::new(other))),
                }
            }
            Expr::Binary(BinOp::BitAnd, l, r) => {
                let lk = self.resolve_key_depth(l, depth + 1)?;
                let rk = self.resolve_key_depth(r, depth + 1)?;
                Some(PureKey::BitAnd(Box::new(lk), Box::new(rk)))
            }
            Expr::Binary(BinOp::Add, l, r) => {
                if let Some(c) = exact_u32(r) {
                    let lk = self.resolve_key_depth(l, depth + 1)?;
                    Some(PureKey::AddConst(Box::new(lk), c))
                } else if let Some(c) = exact_u32(l) {
                    let rk = self.resolve_key_depth(r, depth + 1)?;
                    Some(PureKey::AddConst(Box::new(rk), c))
                } else {
                    None
                }
            }
            Expr::Binary(BinOp::Sub, l, r) => {
                let c = exact_u32(r)?;
                let lk = self.resolve_key_depth(l, depth + 1)?;
                Some(PureKey::SubConst(Box::new(lk), c))
            }
            _ => None,
        }
    }

    fn record_cond_true(&mut self, cond: &Expr) {
        match cond {
            Expr::Ident(h) => {
                self.known_true.insert(h.clone());
                if let Some((a, b)) = self.bool_lt_def.get(h).cloned() {
                    self.insert_known_lt((a.clone(), b.clone()));
                    self.insert_known_le((a.clone(), b.clone()));
                    if let (PureKey::Ident(var), PureKey::Const(c)) = (&a, &b) {
                        if *c >= 1 {
                            self.tighten_upper(var, c - 1);
                        }
                    }
                }
            }
            Expr::Unary(UnOp::Not, inner) => {
                if let Expr::Ident(b) = inner.as_ref() {
                    self.known_false.insert(b.clone());
                } else {
                    self.record_cond_false(inner);
                }
            }
            Expr::Binary(BinOp::Lt, l, r) => {
                self.record_lt_exprs(l, r);
                if let (Expr::Ident(v), Some(c)) = (l.as_ref(), exact_u32(r)) {
                    if c >= 1 {
                        self.tighten_upper(v, c - 1);
                    }
                }
            }
            Expr::Binary(BinOp::Gt, l, r) => {
                self.record_lt_exprs(r, l);
                if let (Some(c), Expr::Ident(v)) = (exact_u32(l), r.as_ref()) {
                    if c >= 1 {
                        self.tighten_upper(v, c - 1);
                    }
                }
            }
            Expr::Binary(BinOp::Le, l, r) => {
                self.record_le_exprs(l, r);
                if let (Expr::Ident(v), Some(c)) = (l.as_ref(), exact_u32(r)) {
                    self.tighten_upper(v, c);
                }
            }
            Expr::Binary(BinOp::Ge, l, r) => {
                self.record_le_exprs(r, l);
                if let (Some(c), Expr::Ident(v)) = (exact_u32(l), r.as_ref()) {
                    self.tighten_upper(v, c);
                }
            }
            Expr::Binary(BinOp::StrictEq, l, r) => {
                // `NaN === NaN` is false, so `l === r` guarantees neither is NaN and `l <= r && r <= l`.
                self.record_le_exprs(l, r);
                self.record_le_exprs(r, l);
            }
            Expr::Binary(BinOp::And, l, r) => {
                self.record_cond_true(l);
                self.record_cond_true(r);
            }
            _ => {}
        }
    }

    fn record_cond_false(&mut self, cond: &Expr) {
        match cond {
            Expr::Unary(UnOp::Not, inner) => self.record_cond_true(inner),
            Expr::Ident(b) => {
                self.known_false.insert(b.clone());
            }
            Expr::Binary(BinOp::StrictNe, l, r) => {
                // `NaN !== x` is true, so `l !== r` being false proves `l === r` (non-NaN).
                self.record_le_exprs(l, r);
                self.record_le_exprs(r, l);
            }
            Expr::Binary(BinOp::Gt, l, r) => {
                if let (Some(lk), Some(rk)) = (self.resolve_key(l), self.resolve_key(r)) {
                    if lk.is_non_nan_key() && rk.is_non_nan_key() {
                        self.record_le_exprs(l, r);
                    }
                }
            }
            Expr::Binary(BinOp::Lt, l, r) => {
                if let (Some(lk), Some(rk)) = (self.resolve_key(l), self.resolve_key(r)) {
                    if lk.is_non_nan_key() && rk.is_non_nan_key() {
                        self.record_le_exprs(r, l);
                    }
                }
            }
            Expr::Binary(BinOp::Or, l, r) => {
                self.record_cond_false(l);
                self.record_cond_false(r);
            }
            _ => {}
        }
    }

    fn is_le_proven(&self, a: &PureKey, b: &PureKey) -> bool {
        if a == b || self.known_le.contains(&(a.clone(), b.clone())) {
            return true;
        }
        // 1-hop transitivity: `a <= mid && mid <= b`.
        for (x, mid) in &self.known_le {
            if x == a && self.known_le.contains(&(mid.clone(), b.clone())) {
                return true;
            }
        }
        false
    }

    fn is_lt_proven(&self, lk: &PureKey, rk: &PureKey) -> bool {
        if self.known_lt.contains(&(lk.clone(), rk.clone())) {
            return true;
        }
        // Multi-slice dominated/equal length transitivity: `lk < mid && mid <= rk`.
        for (x, mid) in &self.known_lt {
            if x == lk && self.is_le_proven(mid, rk) {
                return true;
            }
        }
        false
    }

    fn is_lt_expr_proven(&self, l: &Expr, r: &Expr) -> bool {
        if let (Some(lk), Some(rk)) = (self.resolve_key(l), self.resolve_key(r)) {
            if self.is_lt_proven(&lk, &rk) {
                return true;
            }
        }
        if let (Some(rlk), Some(rrk)) = (self.resolve_raw_key(l), self.resolve_raw_key(r)) {
            if self.is_lt_proven(&rlk, &rrk) {
                return true;
            }
        }
        if let Some(len_c) = exact_u32(r) {
            if self.expr_upper_bound(l).is_some_and(|hi| hi < len_c) {
                return true;
            }
        }
        false
    }

    fn tighten_upper(&mut self, var: &str, bound: u32) {
        self.upper_bounds
            .entry(var.to_owned())
            .and_modify(|cur| *cur = (*cur).min(bound))
            .or_insert(bound);
    }

    fn expr_upper_bound(&self, expr: &Expr) -> Option<u32> {
        if let Some(c) = exact_u32(expr) {
            return Some(c);
        }
        match expr {
            Expr::Ident(v) => self.upper_bounds.get(v).copied(),
            Expr::Binary(BinOp::UShr, l, r) => {
                let shift = exact_u32(r)?;
                if shift == 0 {
                    self.expr_upper_bound(l)
                } else if shift < 32 {
                    let l_hi = self.expr_upper_bound(l).unwrap_or(u32::MAX);
                    Some(l_hi >> shift)
                } else {
                    None
                }
            }
            Expr::Binary(BinOp::BitAnd, l, r) => {
                let lh = self.expr_upper_bound(l);
                let rh = self.expr_upper_bound(r);
                match (lh, rh) {
                    (Some(a), Some(b)) => Some(a.min(b)),
                    (Some(a), None) if a <= i32::MAX as u32 => Some(a),
                    (None, Some(b)) if b <= i32::MAX as u32 => Some(b),
                    _ => None,
                }
            }
            Expr::Binary(BinOp::Add, l, r) => {
                let a = self.expr_upper_bound(l)?;
                let b = self.expr_upper_bound(r)?;
                a.checked_add(b)
            }
            Expr::Binary(BinOp::Rem, l, r) => {
                let m = exact_u32(r)?;
                if m == 0 {
                    return None;
                }
                let l_hi = self.expr_upper_bound(l)?;
                Some(l_hi.min(m - 1))
            }
            Expr::Index(arr, idx) => {
                // Constant scalar array literal `[c0, c1, ...][idx]` when `idx` is proven `< len`.
                let Expr::Array(items) = arr.as_ref() else {
                    return None;
                };
                if items.is_empty() {
                    return None;
                }
                let idx_hi = self.expr_upper_bound(idx)?;
                if (idx_hi as usize) >= items.len() {
                    return None;
                }
                let mut max_elem = 0u32;
                for item in items {
                    let v = exact_u32(item)?;
                    max_elem = max_elem.max(v);
                }
                Some(max_elem)
            }
            _ => None,
        }
    }

    fn guard_is_dead(&self, cond: &Expr) -> bool {
        match cond {
            Expr::Bool(false) => true,
            Expr::Ident(b) => self.known_false.contains(b),
            Expr::Binary(BinOp::Ge, l, r) => self.is_lt_expr_proven(l, r),
            Expr::Binary(BinOp::Le, l, r) => self.is_lt_expr_proven(r, l),
            Expr::Unary(UnOp::Not, inner) => match inner.as_ref() {
                Expr::Ident(h) => {
                    self.known_true.contains(h)
                        || self
                            .bool_lt_def
                            .get(h)
                            .is_some_and(|(a, b)| self.is_lt_proven(a, b))
                }
                Expr::Binary(BinOp::Lt, l, r) => self.is_lt_expr_proven(l, r),
                Expr::Binary(BinOp::Gt, l, r) => self.is_lt_expr_proven(r, l),
                _ => false,
            },
            _ => false,
        }
    }
}

fn collect_math_min_upper_keys(expr: &Expr, env: &GuardEnv) -> Vec<PureKey> {
    let Expr::Call(callee, args) = expr else {
        return Vec::new();
    };
    if args.len() != 2 || math_member(callee) != Some("min") {
        return Vec::new();
    }
    let mut keys = Vec::new();
    for a in args {
        if let Some(k) = env.resolve_key(a) {
            keys.push(k);
        }
        if let Some(rk) = env.resolve_raw_key(a) {
            if !keys.contains(&rk) {
                keys.push(rk);
            }
        }
    }
    keys
}

fn stmts_have_if(stmts: &[Stmt]) -> bool {
    any_local_stmt(stmts, |s| matches!(s, Stmt::If(..)))
}

pub(in super::super) fn eliminate_dominated_guards(stmts: &mut Vec<Stmt>) {
    if stmts_have_mutating_nested_fn(stmts) {
        return;
    }
    fold_fresh_array_const_reads(stmts);
    if !stmts_have_if(stmts) {
        return;
    }
    let mut env = GuardEnv::default();
    elim_guards_in_block(stmts, &mut env);
}

/// Folds constant-index reads from non-escaping fresh array literals and their copy aliases
/// (e.g. SHA-256's unrolled tail `aF = [h,p,q,A,i,r,s,B]; aD = aF; (_=0, aC=aD), Z=0; ... aB = aC[0]`)
/// directly to the captured element expressions, then deletes the now-dead array allocation and
/// alias assignments so downstream `u32_demote` sees direct register-to-TypedArray flows.
#[allow(
    clippy::too_many_lines,
    reason = "single-pass fresh array literal discovery, constant-index substitution, and dead-def pruning"
)]
fn fold_fresh_array_const_reads(stmts: &mut Vec<Stmt>) {
    use rcgjs_object::jsast::VisitMut;

    let mut has_array_lit = false;
    let mut has_raw = false;
    struct QuickCheck<'a> {
        has_array_lit: &'a mut bool,
        has_raw: &'a mut bool,
    }
    impl Visit for QuickCheck<'_> {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            if !matches!(stmt, Stmt::FunctionDecl { .. }) {
                jsast::walk_stmt(self, stmt);
            }
        }
        fn visit_expr(&mut self, expr: &Expr) {
            match expr {
                Expr::Arrow(..) => {}
                Expr::Array(items) if !items.is_empty() && items.len() <= 16 => {
                    *self.has_array_lit = true;
                    jsast::walk_expr(self, expr);
                }
                Expr::Raw(_) => *self.has_raw = true,
                _ => jsast::walk_expr(self, expr),
            }
        }
    }
    QuickCheck {
        has_array_lit: &mut has_array_lit,
        has_raw: &mut has_raw,
    }
    .visit_stmts(stmts);
    if !has_array_lit || has_raw {
        return;
    }

    // Collect top-level declared locals (never delete writes to params/globals).
    let mut local_names: HashSet<String> = HashSet::new();
    for s in stmts.iter() {
        match s {
            Stmt::Let(n, _) | Stmt::Const(n, _) => {
                local_names.insert(n.clone());
            }
            Stmt::Lets(decls) => {
                for (n, _) in decls {
                    local_names.insert(n.clone());
                }
            }
            _ => {}
        }
    }

    // Scan every use of every ident: an ident is `pure_array_local` only if it is in `local_names`,
    // never captured/mutated as an array element (`arr[i] = ...`), never escapes bare (except on
    // the RHS of `other = arr` where `other` is also a `pure_array_local`), and every index read
    // `arr[k]` has a constant u32 index.
    let mut def_counts: HashMap<String, usize> = HashMap::new();
    let mut array_defs: HashMap<String, Vec<Expr>> = HashMap::new();
    let mut alias_edges: HashMap<String, String> = HashMap::new();
    let mut disqualified: HashSet<String> = HashSet::new();

    fn is_pure_elem_expr(e: &Expr) -> bool {
        matches!(
            e,
            Expr::Ident(_) | Expr::Num(_) | Expr::RawNum(_) | Expr::Bool(_) | Expr::Null
        )
    }

    struct UseScan<'a> {
        local_names: &'a HashSet<String>,
        def_counts: &'a mut HashMap<String, usize>,
        array_defs: &'a mut HashMap<String, Vec<Expr>>,
        alias_edges: &'a mut HashMap<String, String>,
        disqualified: &'a mut HashSet<String>,
    }
    impl UseScan<'_> {
        fn visit_binding(&mut self, dst: &str, rhs: &Expr) {
            *self.def_counts.entry(dst.to_owned()).or_insert(0) += 1;
            if let Expr::Array(items) = rhs {
                if !items.is_empty()
                    && items.len() <= 16
                    && items.iter().all(is_pure_elem_expr)
                    && self.local_names.contains(dst)
                {
                    self.array_defs.insert(dst.to_owned(), items.clone());
                    for item in items {
                        self.visit_expr(item);
                    }
                    return;
                }
            }
            if let Expr::Ident(src) = rhs {
                if self.local_names.contains(dst) && self.local_names.contains(src) && dst != src {
                    self.alias_edges.insert(dst.to_owned(), src.clone());
                    return;
                }
            }
            self.disqualified.insert(dst.to_owned());
            self.visit_expr(rhs);
        }
    }
    impl UseScan<'_> {
        fn disqualify_all_idents_in_stmts(&mut self, stmts: &[Stmt]) {
            for stmt in stmts {
                jsast::visit_idents(stmt, &mut |id| {
                    self.disqualified.insert(id.to_owned());
                });
            }
        }
        fn disqualify_all_idents_in_expr(&mut self, expr: &Expr) {
            struct DisqualifyAll<'a>(&'a mut HashSet<String>);
            impl Visit for DisqualifyAll<'_> {
                fn visit_expr(&mut self, expr: &Expr) {
                    if let Expr::Ident(id) = expr {
                        self.0.insert(id.clone());
                    }
                    jsast::walk_expr(self, expr);
                }
            }
            DisqualifyAll(self.disqualified).visit_expr(expr);
        }
    }
    impl Visit for UseScan<'_> {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            match stmt {
                Stmt::FunctionDecl { body, .. } => self.disqualify_all_idents_in_stmts(body),
                Stmt::Let(n, Some(rhs)) | Stmt::Const(n, rhs) => self.visit_binding(n, rhs),
                Stmt::Lets(decls) => {
                    for (n, init) in decls {
                        if let Some(rhs) = init {
                            self.visit_binding(n, rhs);
                        }
                    }
                }
                Stmt::ExprStmt(e) => self.visit_discarded_expr(e),
                _ => jsast::walk_stmt(self, stmt),
            }
        }
        fn visit_expr(&mut self, expr: &Expr) {
            match expr {
                Expr::Arrow(_, body) => match body {
                    rcgjs_object::jsast::ArrowBody::Expr(e) => {
                        self.disqualify_all_idents_in_expr(e);
                    }
                    rcgjs_object::jsast::ArrowBody::Block(stmts) => {
                        self.disqualify_all_idents_in_stmts(stmts);
                    }
                },
                Expr::Index(base, idx) => {
                    if let Expr::Ident(arr) = base.as_ref() {
                        if exact_u32(idx).is_none() {
                            self.disqualified.insert(arr.clone());
                        }
                        self.visit_expr(idx);
                        return;
                    }
                    jsast::walk_expr(self, expr);
                }
                Expr::Assign(lhs, rhs) | Expr::CompoundAssign(_, lhs, rhs) => {
                    if let Expr::Ident(dst) = lhs.as_ref() {
                        // Value of assignment (or compound update) is used: disqualify `dst`.
                        self.disqualified.insert(dst.clone());
                        *self.def_counts.entry(dst.clone()).or_insert(0) += 1;
                    } else if let Expr::Index(base, _) = lhs.as_ref() {
                        if let Expr::Ident(arr) = base.as_ref() {
                            self.disqualified.insert(arr.clone());
                        }
                    }
                    self.visit_expr(lhs);
                    self.visit_expr(rhs);
                }
                Expr::Ident(id) => {
                    self.disqualified.insert(id.clone());
                }
                _ => jsast::walk_expr(self, expr),
            }
        }
    }
    impl UseScan<'_> {
        fn visit_discarded_expr(&mut self, expr: &Expr) {
            match expr {
                Expr::Seq(items) => {
                    for item in items {
                        self.visit_discarded_expr(item);
                    }
                }
                Expr::Assign(lhs, rhs) => {
                    if let Expr::Ident(dst) = lhs.as_ref() {
                        self.visit_binding(dst, rhs);
                        return;
                    }
                    if let Expr::Index(base, idx) = lhs.as_ref() {
                        if let Expr::Ident(arr) = base.as_ref() {
                            self.disqualified.insert(arr.clone());
                        } else {
                            self.visit_expr(base);
                        }
                        self.visit_expr(idx);
                        self.visit_expr(rhs);
                        return;
                    }
                    self.visit_expr(lhs);
                    self.visit_expr(rhs);
                }
                other => self.visit_expr(other),
            }
        }
    }
    UseScan {
        local_names: &local_names,
        def_counts: &mut def_counts,
        array_defs: &mut array_defs,
        alias_edges: &mut alias_edges,
        disqualified: &mut disqualified,
    }
    .visit_stmts(stmts);

    // Every candidate array or alias must be assigned at most once and never disqualified.
    for (id, count) in &def_counts {
        if *count > 1 {
            disqualified.insert(id.clone());
        }
    }
    // Propagate disqualification backwards across alias chains: if `dst = src` and `dst` is
    // disqualified (or escapes), `src` is disqualified too; if `src` is not a valid array chain,
    // `dst` is disqualified.
    loop {
        let mut changed = false;
        for (dst, src) in &alias_edges {
            if disqualified.contains(dst) && disqualified.insert(src.clone()) {
                changed = true;
            }
            if disqualified.contains(src) && disqualified.insert(dst.clone()) {
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    // Resolve each surviving alias to its root array literal.
    let mut resolved_root: HashMap<String, String> = HashMap::new();
    for root in array_defs.keys() {
        if !disqualified.contains(root) {
            resolved_root.insert(root.clone(), root.clone());
        }
    }
    loop {
        let mut grew = false;
        for (dst, src) in &alias_edges {
            if disqualified.contains(dst) || resolved_root.contains_key(dst) {
                continue;
            }
            if let Some(root) = resolved_root.get(src).cloned() {
                resolved_root.insert(dst.clone(), root);
                grew = true;
            }
        }
        if !grew {
            break;
        }
    }
    if resolved_root.is_empty() {
        return;
    }

    // Straight-line per-block substitution: track active `root -> elems` while none of the
    // captured element idents have been mutated, replacing `alias[k]` -> `elems[k]`.
    let mut folded_roots: HashSet<String> = HashSet::new();
    let mut failed_roots: HashSet<String> = HashSet::new();

    struct SubBlock<'a> {
        array_defs: &'a HashMap<String, Vec<Expr>>,
        resolved_root: &'a HashMap<String, String>,
        folded_roots: &'a mut HashSet<String>,
        failed_roots: &'a mut HashSet<String>,
    }
    impl SubBlock<'_> {
        fn process_stmts(&mut self, stmts: &mut [Stmt], active: &mut HashMap<String, Vec<Expr>>) {
            for stmt in stmts.iter_mut() {
                match stmt {
                    Stmt::FunctionDecl { .. } => {}
                    Stmt::ExprStmt(expr) => self.process_stmt_expr(expr, active),
                    Stmt::Let(n, Some(rhs)) | Stmt::Const(n, rhs) => {
                        self.rewrite_expr(rhs, active);
                        self.invalidate_written(n, active);
                        if let Some(elems) = self.array_defs.get(n) {
                            if self.resolved_root.get(n).is_some_and(|r| r == n) {
                                active.insert(n.clone(), elems.clone());
                            }
                        }
                    }
                    Stmt::If(c, then_b, else_b) => {
                        self.rewrite_expr(c, active);
                        let mut w = HashSet::new();
                        collect_written_idents_expr(c, &mut w);
                        for id in &w {
                            self.invalidate_written(id, active);
                        }
                        let mut t_act = active.clone();
                        self.process_stmts(then_b, &mut t_act);
                        collect_written_idents_stmts_with(
                            then_b,
                            &mut w,
                            WriteScanMode::NON_DIVERGING,
                        );
                        if let Some(eb) = else_b {
                            let mut e_act = active.clone();
                            self.process_stmts(eb, &mut e_act);
                            collect_written_idents_stmts_with(
                                eb,
                                &mut w,
                                WriteScanMode::NON_DIVERGING,
                            );
                        }
                        for id in w {
                            self.invalidate_written(&id, active);
                        }
                    }
                    Stmt::Block(b) => self.process_stmts(b, active),
                    Stmt::Labeled(_, inner) => {
                        self.process_stmts(std::slice::from_mut(inner.as_mut()), active);
                    }
                    other => {
                        let mut w = HashSet::new();
                        collect_written_idents_stmts_with(
                            std::slice::from_ref(other),
                            &mut w,
                            WriteScanMode::ALL,
                        );
                        // Conservatively invalidate any active array whose elements are written
                        // inside loops/switches/try blocks before rewriting inside them.
                        for id in &w {
                            self.invalidate_written(id, active);
                        }
                        struct FallBackRewriter<'a, 'b> {
                            sub: &'a mut SubBlock<'b>,
                            active: &'a HashMap<String, Vec<Expr>>,
                        }
                        impl VisitMut for FallBackRewriter<'_, '_> {
                            fn visit_stmt_mut(&mut self, s: &mut Stmt) {
                                if !matches!(s, Stmt::FunctionDecl { .. }) {
                                    jsast::walk_stmt_mut(self, s);
                                }
                            }
                            fn visit_expr_mut(&mut self, e: &mut Expr) {
                                self.sub.rewrite_expr(e, self.active);
                            }
                        }
                        FallBackRewriter { sub: self, active }.visit_stmt_mut(other);
                    }
                }
            }
        }

        fn process_stmt_expr(&mut self, expr: &mut Expr, active: &mut HashMap<String, Vec<Expr>>) {
            match expr {
                Expr::Seq(items) => {
                    for item in items {
                        self.process_stmt_expr(item, active);
                    }
                }
                Expr::Assign(lhs, rhs) => {
                    if let Expr::Ident(dst) = lhs.as_ref() {
                        if let Some(elems) = self.array_defs.get(dst) {
                            if self.resolved_root.get(dst).is_some_and(|r| r == dst) {
                                self.rewrite_expr(rhs, active);
                                active.insert(dst.clone(), elems.clone());
                                return;
                            }
                        }
                        if self.resolved_root.contains_key(dst) {
                            // Pure alias assignment `aD = aF`: leave untouched until dead-def pruning.
                            return;
                        }
                    }
                    self.rewrite_expr(rhs, active);
                    let mut w = HashSet::new();
                    collect_written_idents_expr(rhs, &mut w);
                    if let Expr::Ident(dst) = lhs.as_ref() {
                        w.insert(dst.clone());
                    } else {
                        self.rewrite_expr(lhs, active);
                        collect_written_idents_expr(lhs, &mut w);
                    }
                    for id in w {
                        self.invalidate_written(&id, active);
                    }
                }
                other => {
                    self.rewrite_expr(other, active);
                    let mut w = HashSet::new();
                    collect_written_idents_expr(other, &mut w);
                    for id in w {
                        self.invalidate_written(&id, active);
                    }
                }
            }
        }

        fn invalidate_written(&self, id: &str, active: &mut HashMap<String, Vec<Expr>>) {
            active.retain(|_, elems| !elems.iter().any(|e| expr_reads_ident(e, id)));
        }

        fn rewrite_expr(&mut self, expr: &mut Expr, active: &HashMap<String, Vec<Expr>>) {
            match expr {
                Expr::Arrow(..) => {}
                Expr::Index(base, idx) => {
                    self.rewrite_expr(idx, active);
                    if let Expr::Ident(arr) = base.as_ref() {
                        if let Some(root) = self.resolved_root.get(arr) {
                            if let Some(k) = exact_u32(idx).map(|u| u as usize) {
                                if let Some(elems) = active.get(root) {
                                    if let Some(elem) = elems.get(k) {
                                        *expr = elem.clone();
                                        self.folded_roots.insert(root.clone());
                                        return;
                                    }
                                }
                            }
                            self.failed_roots.insert(root.clone());
                            return;
                        }
                    }
                    self.rewrite_expr(base, active);
                }
                _ => {
                    struct Walk<'a, 'b> {
                        sub: &'a mut SubBlock<'b>,
                        active: &'a HashMap<String, Vec<Expr>>,
                    }
                    impl VisitMut for Walk<'_, '_> {
                        fn visit_expr_mut(&mut self, e: &mut Expr) {
                            self.sub.rewrite_expr(e, self.active);
                        }
                    }
                    jsast::walk_expr_mut(&mut Walk { sub: self, active }, expr);
                }
            }
        }
    }

    let mut active = HashMap::new();
    SubBlock {
        array_defs: &array_defs,
        resolved_root: &resolved_root,
        folded_roots: &mut folded_roots,
        failed_roots: &mut failed_roots,
    }
    .process_stmts(stmts, &mut active);

    let dead_vars: HashSet<String> = resolved_root
        .iter()
        .filter(|(_, root)| folded_roots.contains(*root) && !failed_roots.contains(*root))
        .map(|(var, _)| var.clone())
        .collect();
    if dead_vars.is_empty() {
        return;
    }

    // Delete now-dead array literal definitions and pure alias assignments (`aF = [...]`, `aD = aF`,
    // `aC = aD` inside `Seq` expressions).
    fn prune_dead_expr(expr: &mut Expr, dead: &HashSet<String>) -> bool {
        match expr {
            Expr::Assign(lhs, _) => matches!(lhs.as_ref(), Expr::Ident(id) if dead.contains(id)),
            Expr::Seq(items) => {
                items.retain_mut(|item| !prune_dead_expr(item, dead));
                if items.is_empty() {
                    true
                } else if items.len() == 1 {
                    *expr = items.remove(0);
                    false
                } else {
                    false
                }
            }
            _ => false,
        }
    }

    fn prune_dead_stmts(stmts: &mut Vec<Stmt>, dead: &HashSet<String>) {
        stmts.retain_mut(|stmt| match stmt {
            Stmt::ExprStmt(e) => !prune_dead_expr(e, dead),
            Stmt::Let(n, Some(_)) | Stmt::Const(n, _) if dead.contains(n) => false,
            Stmt::If(_, a, b) => {
                prune_dead_stmts(a, dead);
                if let Some(eb) = b {
                    prune_dead_stmts(eb, dead);
                }
                true
            }
            Stmt::Block(b) | Stmt::LoopForever(_, b) | Stmt::While(_, b) => {
                prune_dead_stmts(b, dead);
                true
            }
            Stmt::Labeled(_, inner) => {
                match inner.as_mut() {
                    Stmt::Block(b) | Stmt::LoopForever(_, b) | Stmt::While(_, b) => {
                        prune_dead_stmts(b, dead);
                    }
                    _ => {}
                }
                true
            }
            Stmt::Switch(_, cases) => {
                for c in cases {
                    prune_dead_stmts(&mut c.body, dead);
                }
                true
            }
            _ => true,
        });
    }
    prune_dead_stmts(stmts, &dead_vars);
}

fn apply_guard_expr_step(expr: &Expr, env: &mut GuardEnv) {
    match expr {
        Expr::Seq(items) => {
            for item in items {
                apply_guard_expr_step(item, env);
            }
        }
        Expr::Assign(lhs, rhs) => {
            if expr_has_non_panic_call(rhs) || expr_has_non_panic_call(lhs) {
                env.invalidate_members();
            }
            if let Expr::Ident(dst) = lhs.as_ref() {
                let dst = dst.clone();
                let ub = env.expr_upper_bound(rhs);
                let lt_pair = match rhs.as_ref() {
                    Expr::Binary(BinOp::Lt, l, r) => env.resolve_key(l).zip(env.resolve_key(r)),
                    _ => None,
                };
                let alias_key = env.resolve_key(rhs);
                let min_keys = collect_math_min_upper_keys(rhs, env);
                let mut rhs_written = HashSet::new();
                collect_written_idents_expr(rhs, &mut rhs_written);
                for w in rhs_written {
                    env.invalidate(&w);
                }
                env.invalidate(&dst);
                if let Some(hi) = ub {
                    env.upper_bounds.insert(dst.clone(), hi);
                }
                if let Some((a, b)) = lt_pair {
                    if !a.mentions_ident(&dst) && !b.mentions_ident(&dst) {
                        env.insert_bool_lt(dst.clone(), (a, b));
                    }
                }
                if let Some(ak) = alias_key {
                    if !ak.mentions_ident(&dst) {
                        env.insert_alias(dst.clone(), ak);
                    }
                }
                for mk in min_keys {
                    if !mk.mentions_ident(&dst) {
                        env.insert_known_le((PureKey::Ident(dst.clone()), mk));
                    }
                }
            } else {
                match lhs.as_ref() {
                    Expr::Index(..) => env.invalidate_prop_names(&HashSet::new(), true),
                    Expr::Member(_, prop) => {
                        let mut p = HashSet::new();
                        p.insert(prop.clone());
                        env.invalidate_prop_names(&p, false);
                    }
                    _ => env.invalidate_members(),
                }
                let mut written = HashSet::new();
                collect_written_idents_expr(lhs, &mut written);
                collect_written_idents_expr(rhs, &mut written);
                for w in written {
                    env.invalidate(&w);
                }
            }
        }
        other => {
            if expr_has_non_panic_call(other) {
                env.invalidate_members();
            }
            let mut written = HashSet::new();
            collect_written_idents_expr(other, &mut written);
            for w in written {
                env.invalidate(&w);
            }
        }
    }
}

fn apply_guard_decl(name: &str, init: Option<&Expr>, env: &mut GuardEnv) {
    let mut alias_key = None;
    let mut ub = None;
    let mut min_keys = Vec::new();
    if let Some(e) = init {
        if expr_has_non_panic_call(e) {
            env.invalidate_members();
        }
        ub = env.expr_upper_bound(e);
        alias_key = env.resolve_key(e);
        min_keys = collect_math_min_upper_keys(e, env);
        let mut written = HashSet::new();
        collect_written_idents_expr(e, &mut written);
        for w in written {
            env.invalidate(&w);
        }
    }
    env.invalidate(name);
    if let Some(hi) = ub {
        env.upper_bounds.insert(name.to_owned(), hi);
    }
    if let Some(ak) = alias_key {
        if !ak.mentions_ident(name) {
            env.insert_alias(name.to_owned(), ak);
        }
    }
    for mk in min_keys {
        if !mk.mentions_ident(name) {
            env.insert_known_le((PureKey::Ident(name.to_owned()), mk));
        }
    }
}

fn elim_guards_in_if(
    cond: &Expr,
    then_b: &mut Vec<Stmt>,
    else_b: Option<&mut Vec<Stmt>>,
    env: &mut GuardEnv,
) {
    if expr_has_non_panic_call(cond) {
        env.invalidate_members();
    }
    let mut cond_written = HashSet::new();
    collect_written_idents_expr(cond, &mut cond_written);
    for w in cond_written {
        env.invalidate(&w);
    }
    let then_diverges = stmts_definitely_diverge(then_b);

    if let Some(eb) = else_b {
        let else_diverges = stmts_definitely_diverge(eb);
        if else_diverges && !then_diverges {
            // Only `then_b` survives to the fall-through; run `eb` on a clone only if it
            // contains nested `if` guards, then update `env` in-place through `then_b`.
            if stmts_have_if(eb) {
                let mut else_env = env.clone();
                else_env.record_cond_false(cond);
                elim_guards_in_block(eb, &mut else_env);
            }
            env.record_cond_true(cond);
            elim_guards_in_block(then_b, env);
        } else if then_diverges && !else_diverges {
            // Only `eb` survives to the fall-through.
            if stmts_have_if(then_b) {
                let mut then_env = env.clone();
                then_env.record_cond_true(cond);
                elim_guards_in_block(then_b, &mut then_env);
            }
            env.record_cond_false(cond);
            elim_guards_in_block(eb, env);
        } else {
            if stmts_have_if(then_b) {
                let mut then_env = env.clone();
                then_env.record_cond_true(cond);
                elim_guards_in_block(then_b, &mut then_env);
            }
            if stmts_have_if(eb) {
                let mut else_env = env.clone();
                else_env.record_cond_false(cond);
                elim_guards_in_block(eb, &mut else_env);
            }
            env.invalidate_members();
            let mut written = HashSet::new();
            collect_written_idents_stmts_with(then_b, &mut written, WriteScanMode::NON_DIVERGING);
            collect_written_idents_stmts_with(eb, &mut written, WriteScanMode::NON_DIVERGING);
            for w in written {
                env.invalidate(&w);
            }
        }
    } else {
        if stmts_have_if(then_b) {
            let mut then_env = env.clone();
            then_env.record_cond_true(cond);
            elim_guards_in_block(then_b, &mut then_env);
        }
        if then_diverges {
            // Cold diverging guard `if (cond) { panic; }` fell through: `!cond` holds!
            env.record_cond_false(cond);
        } else {
            env.invalidate_members();
            let mut written = HashSet::new();
            collect_written_idents_stmts_with(then_b, &mut written, WriteScanMode::NON_DIVERGING);
            for w in written {
                env.invalidate(&w);
            }
        }
    }
}

fn elim_guards_in_block(stmts: &mut Vec<Stmt>, env: &mut GuardEnv) {
    let mut i = 0;
    while i < stmts.len() {
        // Check if `stmts[i]` is a cold diverging guard `if (cond) { panic...; }` whose condition
        // is already proven false.
        let remove = matches!(
            &stmts[i],
            Stmt::If(cond, then_b, None)
                if stmts_definitely_diverge(then_b)
                    && !expr_has_side_effect(cond)
                    && env.guard_is_dead(cond)
        );
        if remove {
            stmts.remove(i);
            continue;
        }

        if let Some(lp) = stmts[i].as_loop_mut() {
            let loop_has_call = lp.cond.as_deref().is_some_and(expr_has_non_panic_call)
                || stmts_have_non_panic_call(lp.body);
            if loop_has_call {
                env.invalidate_members();
            } else {
                let mut prop_writes = HashSet::new();
                if let Some(cond) = lp.cond.as_deref() {
                    collect_any_prop_name_writes_expr(cond, &mut prop_writes);
                }
                collect_any_prop_name_writes_stmts(lp.body, &mut prop_writes);
                let has_idx_w = stmts_have_index_write(lp.body);
                env.invalidate_prop_names(&prop_writes, has_idx_w);
            }
            let mut written = HashSet::new();
            if let Some(cond) = lp.cond.as_deref() {
                collect_written_idents_expr(cond, &mut written);
            }
            collect_written_idents_stmts_with(lp.body, &mut written, WriteScanMode::NON_DIVERGING);
            for w in written {
                env.invalidate(&w);
            }
            if stmts_have_if(lp.body) {
                let mut b_env = env.clone();
                if let Some(cond) = lp.cond.as_deref() {
                    b_env.record_cond_true(cond);
                }
                elim_guards_in_block(lp.body, &mut b_env);
            }
            i += 1;
            continue;
        }

        match &mut stmts[i] {
            Stmt::ExprStmt(e) | Stmt::Throw(e) | Stmt::Return(Some(e)) => {
                apply_guard_expr_step(e, env);
            }
            Stmt::Let(n, init) => {
                let n = n.clone();
                apply_guard_decl(&n, init.as_ref(), env);
            }
            Stmt::Const(n, e) => {
                let n = n.clone();
                apply_guard_decl(&n, Some(e), env);
            }
            Stmt::Lets(decls) => {
                let mut written = HashSet::new();
                for (n, init) in decls {
                    written.insert(n.clone());
                    if let Some(e) = init {
                        if expr_has_non_panic_call(e) {
                            env.invalidate_members();
                        }
                        collect_written_idents_expr(e, &mut written);
                    }
                }
                for w in written {
                    env.invalidate(&w);
                }
            }
            Stmt::If(cond, then_b, else_b) => {
                elim_guards_in_if(cond, then_b, else_b.as_mut(), env);
            }
            Stmt::Switch(disc, cases) => {
                env.invalidate_members();
                let mut written = HashSet::new();
                collect_written_idents_expr(disc, &mut written);
                for w in &written {
                    env.invalidate(w);
                }
                for c in cases.iter_mut() {
                    if stmts_have_if(&c.body) {
                        let mut c_env = env.clone();
                        elim_guards_in_block(&mut c.body, &mut c_env);
                    }
                    collect_written_idents_stmts_with(
                        &c.body,
                        &mut written,
                        WriteScanMode::NON_DIVERGING,
                    );
                }
                for w in written {
                    env.invalidate(&w);
                }
            }
            Stmt::Block(b) => elim_guards_in_block(b, env),
            Stmt::Labeled(_, inner) => match inner.as_mut() {
                Stmt::Block(b) => {
                    env.invalidate_members();
                    let mut written = HashSet::new();
                    collect_written_idents_stmts_with(b, &mut written, WriteScanMode::ALL);
                    if stmts_have_if(b) {
                        let mut b_env = env.clone();
                        elim_guards_in_block(b, &mut b_env);
                    }
                    for w in written {
                        env.invalidate(&w);
                    }
                }
                _ => {
                    let mut written = HashSet::new();
                    collect_written_idents_stmts_with(
                        std::slice::from_ref(inner.as_ref()),
                        &mut written,
                        WriteScanMode::NON_DIVERGING,
                    );
                    for w in written {
                        env.invalidate(&w);
                    }
                }
            },
            Stmt::TryCatch { body, handler, .. } => {
                let mut written = HashSet::new();
                collect_written_idents_stmts_with(body, &mut written, WriteScanMode::ALL);
                collect_written_idents_stmts_with(handler, &mut written, WriteScanMode::ALL);
                if stmts_have_if(body) {
                    let mut b_env = env.clone();
                    elim_guards_in_block(body, &mut b_env);
                }
                for w in written {
                    env.invalidate(&w);
                }
                if stmts_have_if(handler) {
                    let mut h_env = env.clone();
                    elim_guards_in_block(handler, &mut h_env);
                }
            }
            _ => {}
        }
        i += 1;
    }
}

// =================================================================================================
// 6. Loop-Versioned BCE (Hot/Cold Pre-Loop Guard)
// =================================================================================================

#[derive(Clone, Default)]
struct VersionEnv {
    /// Variables whose current value is `(... & mask) >>> 0`.
    active_masked: HashMap<String, Expr>,
    /// Variables initialized to exact `u32` constants.
    active_consts: HashMap<String, u32>,
    /// Variables proven non-null on entry (e.g. object literal or prior `.prop` dereference).
    non_null: HashSet<String>,
    /// Pairs `(a, b)` proven `a <= b` at this program point (e.g. `k.len <= m.len`).
    known_le: Vec<(Expr, Expr)>,
}

fn is_slice_len_prop(prop: &str) -> bool {
    prop == "len" || prop == "length" || prop == rcgjs_object::ptr::LEN
}

fn is_slice_len_member_expr(expr: &Expr) -> bool {
    matches!(
        expr,
        Expr::Member(obj, prop) if matches!(obj.as_ref(), Expr::Ident(_)) && is_slice_len_prop(prop)
    )
}

fn expr_has_member(expr: &Expr) -> bool {
    match expr {
        Expr::Member(..) => true,
        Expr::Binary(_, l, r) => expr_has_member(l) || expr_has_member(r),
        Expr::Unary(_, e) => expr_has_member(e),
        _ => false,
    }
}

fn collect_uncond_member_bases(expr: &Expr, out: &mut HashSet<String>) {
    match expr {
        Expr::Member(obj, _) => {
            if let Expr::Ident(id) = obj.as_ref() {
                out.insert(id.clone());
            }
            collect_uncond_member_bases(obj, out);
        }
        Expr::Binary(op, l, r) => {
            collect_uncond_member_bases(l, out);
            if !matches!(op, BinOp::And | BinOp::Or) {
                collect_uncond_member_bases(r, out);
            }
        }
        Expr::Unary(_, e) => collect_uncond_member_bases(e, out),
        Expr::Assign(l, r) | Expr::CompoundAssign(_, l, r) => {
            collect_uncond_member_bases(r, out);
            if !matches!(l.as_ref(), Expr::Ident(_)) {
                collect_uncond_member_bases(l, out);
            }
        }
        Expr::Index(o, i) => {
            collect_uncond_member_bases(o, out);
            collect_uncond_member_bases(i, out);
        }
        Expr::Call(c, args) | Expr::New(c, args) => {
            collect_uncond_member_bases(c, out);
            for a in args {
                collect_uncond_member_bases(a, out);
            }
        }
        Expr::Cond(c, _, _) => collect_uncond_member_bases(c, out),
        Expr::Seq(items) | Expr::Array(items) => {
            for e in items {
                collect_uncond_member_bases(e, out);
            }
        }
        Expr::Object(entries) => {
            for (_, v) in entries {
                collect_uncond_member_bases(v, out);
            }
        }
        _ => {}
    }
}

impl VersionEnv {
    fn invalidate(&mut self, ident: &str) {
        self.active_masked.remove(ident);
        self.active_masked
            .retain(|_, mask_expr| !expr_reads_ident(mask_expr, ident));
        self.active_consts.remove(ident);
        self.non_null.remove(ident);
        self.known_le
            .retain(|(a, b)| !expr_reads_ident(a, ident) && !expr_reads_ident(b, ident));
    }

    fn invalidate_all(&mut self, idents: &HashSet<String>) {
        for ident in idents {
            self.invalidate(ident);
        }
    }

    fn invalidate_member_les(&mut self) {
        self.known_le
            .retain(|(a, b)| !expr_has_member(a) && !expr_has_member(b));
    }

    fn record_le(&mut self, a: Expr, b: Expr) {
        if a == b || expr_has_side_effect(&a) || expr_has_side_effect(&b) {
            return;
        }
        if !self.known_le.iter().any(|(x, y)| x == &a && y == &b) {
            self.known_le.push((a, b));
        }
    }

    fn record_cond_true(&mut self, cond: &Expr) {
        match cond {
            Expr::Binary(BinOp::And, l, r) => {
                self.record_cond_true(l);
                self.record_cond_true(r);
            }
            Expr::Binary(BinOp::Le | BinOp::Lt, l, r) => {
                self.record_le((**l).clone(), (**r).clone());
            }
            Expr::Binary(BinOp::Ge | BinOp::Gt, l, r) => {
                self.record_le((**r).clone(), (**l).clone());
            }
            Expr::Binary(BinOp::StrictEq, l, r) => {
                self.record_le((**l).clone(), (**r).clone());
                self.record_le((**r).clone(), (**l).clone());
            }
            Expr::Unary(UnOp::Not, inner) => self.record_cond_false(inner),
            _ => {}
        }
    }

    fn record_cond_false(&mut self, cond: &Expr) {
        match cond {
            Expr::Unary(UnOp::Not, inner) => self.record_cond_true(inner),
            Expr::Binary(BinOp::Or, l, r) => {
                self.record_cond_false(l);
                self.record_cond_false(r);
            }
            Expr::Binary(BinOp::StrictNe, l, r) => {
                self.record_le((**l).clone(), (**r).clone());
                self.record_le((**r).clone(), (**l).clone());
            }
            Expr::Binary(BinOp::Gt, l, r)
                if (is_slice_len_member_expr(l) || exact_u32(l).is_some())
                    && (is_slice_len_member_expr(r) || exact_u32(r).is_some()) =>
            {
                self.record_le((**l).clone(), (**r).clone());
            }
            Expr::Binary(BinOp::Lt, l, r)
                if (is_slice_len_member_expr(l) || exact_u32(l).is_some())
                    && (is_slice_len_member_expr(r) || exact_u32(r).is_some()) =>
            {
                self.record_le((**r).clone(), (**l).clone());
            }
            _ => {}
        }
    }

    fn proves_le(&self, a: &Expr, b: &Expr) -> bool {
        if a == b {
            return true;
        }
        if self.known_le.iter().any(|(x, y)| x == a && y == b) {
            return true;
        }
        self.known_le
            .iter()
            .any(|(x, mid)| x == a && self.known_le.iter().any(|(m2, y)| m2 == mid && y == b))
    }

    fn record_binding(&mut self, id: &str, rhs: &Expr, no_assigned: &HashSet<String>) {
        collect_uncond_member_bases(rhs, &mut self.non_null);
        if expr_has_non_panic_call(rhs) {
            self.invalidate_member_les();
        }
        let mut rhs_w = HashSet::new();
        collect_written_idents_expr(rhs, &mut rhs_w);
        self.invalidate_all(&rhs_w);
        let mask = extract_bitand_mask(rhs, no_assigned).filter(|m| !expr_reads_ident(m, id));
        let c_val = exact_u32(rhs);
        let is_nn = matches!(rhs, Expr::Object(_) | Expr::Array(_) | Expr::New(..))
            || matches!(rhs, Expr::Ident(src) if self.non_null.contains(src));
        let math_min_args = match rhs {
            Expr::Call(c, args) if args.len() == 2 && math_member(c) == Some("min") => {
                Some((args[0].clone(), args[1].clone()))
            }
            _ => None,
        };
        let copy_src = (!expr_has_side_effect(rhs)
            && !expr_reads_ident(rhs, id)
            && (matches!(rhs, Expr::Ident(_)) || is_slice_len_member_expr(rhs)))
        .then(|| rhs.clone());
        self.invalidate(id);
        if let Some(m) = mask {
            self.active_masked.insert(id.to_owned(), m);
        }
        if let Some(c) = c_val {
            self.active_consts.insert(id.to_owned(), c);
        }
        if is_nn {
            self.non_null.insert(id.to_owned());
        }
        if let Some((a, b)) = math_min_args {
            if !expr_reads_ident(&a, id) {
                self.record_le(Expr::Ident(id.to_owned()), a);
            }
            if !expr_reads_ident(&b, id) {
                self.record_le(Expr::Ident(id.to_owned()), b);
            }
        }
        if let Some(src) = copy_src {
            self.record_le(Expr::Ident(id.to_owned()), src.clone());
            self.record_le(src, Expr::Ident(id.to_owned()));
        }
    }
}

pub(in super::super) fn version_checked_loops(stmts: &mut [Stmt]) {
    if !super::util::stmts_have_loop(stmts) || stmts_have_mutating_nested_fn(stmts) {
        return;
    }
    let mut env = VersionEnv::default();
    version_loops_in_block(stmts, &mut env);
}

fn version_loops_in_block(stmts: &mut [Stmt], env: &mut VersionEnv) {
    let Some(last_loop) = stmts
        .iter()
        .rposition(|s| super::util::stmts_have_loop(std::slice::from_ref(s)))
    else {
        return;
    };
    // Walk statements in order, maintaining `VersionEnv` so inner loops wrapped in
    // `a: { for (;;) { ... } }` inherit pre-loop facts from their enclosing block, while still
    // versioning inner loops first.
    let no_assigned: HashSet<String> = HashSet::new();
    for i in 0..=last_loop {
        if stmts[i].as_loop().is_some() {
            let pre_loop_env = env.clone();
            if let Some(lp) = stmts[i].as_loop_mut() {
                if lp.cond.as_deref().is_some_and(expr_has_non_panic_call)
                    || stmts_have_non_panic_call(lp.body)
                {
                    env.invalidate_member_les();
                } else {
                    let mut prop_w = HashSet::new();
                    if let Some(c) = lp.cond.as_deref() {
                        collect_any_prop_name_writes_expr(c, &mut prop_w);
                    }
                    collect_any_prop_name_writes_stmts(lp.body, &mut prop_w);
                    if !prop_w.is_empty() || stmts_have_index_write(lp.body) {
                        env.invalidate_member_les();
                    }
                }
                let mut w = HashSet::new();
                if let Some(c) = lp.cond.as_deref() {
                    collect_written_idents_expr(c, &mut w);
                }
                collect_written_idents_stmts_with(lp.body, &mut w, WriteScanMode::NON_DIVERGING);
                env.invalidate_all(&w);
                if super::util::stmts_have_loop(lp.body) {
                    let mut inner_env = env.clone();
                    version_loops_in_block(lp.body, &mut inner_env);
                }
            }
            if let Some(versioned) = try_version_loop_at(stmts, i, &pre_loop_env) {
                stmts[i] = versioned;
            }
            continue;
        }
        match &mut stmts[i] {
            Stmt::ExprStmt(Expr::Assign(lhs, rhs)) => {
                if let Expr::Ident(id) = lhs.as_ref() {
                    let id = id.clone();
                    env.record_binding(&id, rhs, &no_assigned);
                } else {
                    collect_uncond_member_bases(rhs, &mut env.non_null);
                    collect_uncond_member_bases(lhs, &mut env.non_null);
                    if expr_has_non_panic_call(rhs)
                        || expr_has_non_panic_call(lhs)
                        || !matches!(lhs.as_ref(), Expr::Index(..))
                    {
                        env.invalidate_member_les();
                    }
                    let mut w = HashSet::new();
                    collect_written_idents_expr(lhs, &mut w);
                    collect_written_idents_expr(rhs, &mut w);
                    env.invalidate_all(&w);
                }
            }
            Stmt::Let(id, Some(rhs)) | Stmt::Const(id, rhs) => {
                let id = id.clone();
                env.record_binding(&id, rhs, &no_assigned);
            }
            Stmt::Lets(decls) => {
                for (id, init) in decls {
                    if let Some(rhs) = init {
                        env.record_binding(id, rhs, &no_assigned);
                    } else {
                        env.invalidate(id);
                    }
                }
            }
            Stmt::If(cond, a, b) => {
                collect_uncond_member_bases(cond, &mut env.non_null);
                if expr_has_non_panic_call(cond) {
                    env.invalidate_member_les();
                }
                let mut w = HashSet::new();
                collect_written_idents_expr(cond, &mut w);
                env.invalidate_all(&w);
                let a_div = stmts_definitely_diverge(a);
                if super::util::stmts_have_loop(a) {
                    let mut a_env = env.clone();
                    a_env.record_cond_true(cond);
                    version_loops_in_block(a, &mut a_env);
                }
                if let Some(b) = b {
                    let b_div = stmts_definitely_diverge(b);
                    if super::util::stmts_have_loop(b) {
                        let mut b_env = env.clone();
                        b_env.record_cond_false(cond);
                        version_loops_in_block(b, &mut b_env);
                    }
                    if b_div && !a_div {
                        env.record_cond_true(cond);
                    } else if a_div && !b_div {
                        env.record_cond_false(cond);
                    }
                    collect_written_idents_stmts_with(a, &mut w, WriteScanMode::NON_DIVERGING);
                    collect_written_idents_stmts_with(b, &mut w, WriteScanMode::NON_DIVERGING);
                    if (!a_div && stmts_have_non_panic_call(a))
                        || (!b_div && stmts_have_non_panic_call(b))
                    {
                        env.invalidate_member_les();
                    }
                    env.invalidate_all(&w);
                } else if a_div {
                    env.record_cond_false(cond);
                } else {
                    collect_written_idents_stmts_with(a, &mut w, WriteScanMode::NON_DIVERGING);
                    if stmts_have_non_panic_call(a) {
                        env.invalidate_member_les();
                    }
                    env.invalidate_all(&w);
                }
            }
            Stmt::Switch(disc, cases) => {
                let mut w = HashSet::new();
                collect_written_idents_expr(disc, &mut w);
                env.invalidate_all(&w);
                for c in cases {
                    if super::util::stmts_have_loop(&c.body) {
                        let mut c_env = env.clone();
                        version_loops_in_block(&mut c.body, &mut c_env);
                    }
                    collect_written_idents_stmts_with(
                        &c.body,
                        &mut w,
                        WriteScanMode::NON_DIVERGING,
                    );
                }
                env.invalidate_all(&w);
            }
            Stmt::Block(b) => version_loops_in_block(b, env),
            Stmt::Labeled(_, inner) => match inner.as_mut() {
                Stmt::Block(b) => {
                    let mut w = HashSet::new();
                    collect_written_idents_stmts_with(b, &mut w, WriteScanMode::ALL);
                    if super::util::stmts_have_loop(b) {
                        let mut b_env = env.clone();
                        version_loops_in_block(b, &mut b_env);
                    }
                    env.invalidate_all(&w);
                }
                other => {
                    if super::util::stmts_have_loop(std::slice::from_ref(other)) {
                        let mut inner_env = env.clone();
                        version_loops_in_block(std::slice::from_mut(other), &mut inner_env);
                    }
                    let mut w = HashSet::new();
                    collect_written_idents_stmts_with(
                        std::slice::from_ref(other),
                        &mut w,
                        WriteScanMode::NON_DIVERGING,
                    );
                    env.invalidate_all(&w);
                }
            },
            Stmt::TryCatch { body, handler, .. } => {
                if super::util::stmts_have_loop(body) {
                    let mut b_env = env.clone();
                    version_loops_in_block(body, &mut b_env);
                }
                let mut w = HashSet::new();
                collect_written_idents_stmts_with(body, &mut w, WriteScanMode::ALL);
                env.invalidate_all(&w);
                if super::util::stmts_have_loop(handler) {
                    let mut h_env = env.clone();
                    version_loops_in_block(handler, &mut h_env);
                }
                collect_written_idents_stmts_with(handler, &mut w, WriteScanMode::ALL);
                env.invalidate_all(&w);
            }
            other => {
                let mut w = HashSet::new();
                collect_written_idents_stmts_with(
                    std::slice::from_ref(other),
                    &mut w,
                    WriteScanMode::NON_DIVERGING,
                );
                env.invalidate_all(&w);
            }
        }
    }
}

/// Extracts `mask` from `(x & mask)` or `(x & mask) >>> 0` where `mask` is either a constant
/// `0..=0x7fffffff` or a loop-invariant identifier.
fn extract_bitand_mask(expr: &Expr, assigned_in_loop: &HashSet<String>) -> Option<Expr> {
    let inner = match expr {
        Expr::Binary(BinOp::UShr, l, r) if exact_u32(r) == Some(0) => l.as_ref(),
        other => other,
    };
    let Expr::Binary(BinOp::BitAnd, l, r) = inner else {
        return None;
    };
    let valid_mask = |e: &Expr| -> bool {
        match e {
            Expr::Ident(id) => !assigned_in_loop.contains(id),
            other => exact_u32(other).is_some_and(|m| m <= i32::MAX as u32),
        }
    };
    if valid_mask(r) {
        Some(r.as_ref().clone())
    } else if valid_mask(l) {
        Some(l.as_ref().clone())
    } else {
        None
    }
}

/// Detects loop-carried variables like `q` in `earcut/refine` where the pre-loop definition AND
/// every in-loop write are `(... & mask) >>> 0` with the same loop-invariant `mask`.
fn detect_loop_masked_vars(
    enclosing: &[Stmt],
    loop_idx: usize,
    loop_body: &[Stmt],
    assigned_in_loop: &HashSet<String>,
    pre_loop_masked: &HashMap<String, Expr>,
) -> HashMap<String, Expr> {
    struct MaskScan<'a> {
        assigned_in_loop: &'a HashSet<String>,
        masks: HashMap<String, Option<Expr>>,
    }
    impl Visit for MaskScan<'_> {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            match stmt {
                Stmt::ExprStmt(Expr::Assign(lhs, rhs)) => {
                    if let Expr::Ident(id) = lhs.as_ref() {
                        let m = extract_bitand_mask(rhs, self.assigned_in_loop);
                        self.masks
                            .entry(id.clone())
                            .and_modify(|cur| {
                                if *cur != m {
                                    *cur = None;
                                }
                            })
                            .or_insert(m);
                    }
                }
                Stmt::If(_, a, b) => {
                    if !stmts_definitely_diverge(a) {
                        self.visit_stmts(a);
                    }
                    if let Some(b) = b {
                        if !stmts_definitely_diverge(b) {
                            self.visit_stmts(b);
                        }
                    }
                }
                Stmt::TryCatch { .. } | Stmt::FunctionDecl { .. } => {}
                _ => jsast::walk_stmt(self, stmt),
            }
        }
        fn visit_expr(&mut self, _: &Expr) {}
    }

    let mut scan = MaskScan {
        assigned_in_loop,
        masks: HashMap::new(),
    };
    scan.visit_stmts(loop_body);

    let mut confirmed = HashMap::new();
    for (var, maybe_mask) in scan.masks {
        let Some(mask_expr) = maybe_mask else {
            continue;
        };
        if pre_loop_masked.get(&var) == Some(&mask_expr) {
            confirmed.insert(var.clone(), mask_expr);
            continue;
        }
        // Fallback: scan up to 6 preceding statements in the same block.
        let mut k = loop_idx;
        let mut steps = 0;
        while k > 0 && steps < 6 {
            k -= 1;
            steps += 1;
            if let Stmt::ExprStmt(Expr::Assign(lhs, rhs)) = &enclosing[k] {
                if matches!(lhs.as_ref(), Expr::Ident(id) if id == &var) {
                    if extract_bitand_mask(rhs, assigned_in_loop).as_ref() == Some(&mask_expr) {
                        confirmed.insert(var.clone(), mask_expr);
                    }
                    break;
                }
            }
        }
    }
    confirmed
}

fn is_panic_bounds_check_if(
    stmt: &Stmt,
    local_defs: &HashMap<String, Expr>,
) -> Option<(Expr, Expr)> {
    let Stmt::If(cond, then_b, None) = stmt else {
        return None;
    };
    let is_bounds_panic = then_b.iter().any(|s| match s {
        Stmt::ExprStmt(Expr::Call(callee, _)) | Stmt::Throw(Expr::Call(callee, _)) => matches!(
            callee.as_ref(),
            Expr::Ident(n) if n.starts_with("core$panicking$panic_bounds_check$")
        ),
        _ => false,
    });
    if !is_bounds_panic || !stmts_definitely_diverge(then_b) {
        return None;
    }
    let Expr::Unary(UnOp::Not, inner) = cond else {
        return None;
    };
    match inner.as_ref() {
        Expr::Binary(BinOp::Lt, l, r) => Some((l.as_ref().clone(), r.as_ref().clone())),
        Expr::Ident(flag) => {
            if let Some(Expr::Binary(BinOp::Lt, l, r)) = local_defs.get(flag) {
                Some((l.as_ref().clone(), r.as_ref().clone()))
            } else {
                None
            }
        }
        _ => None,
    }
}

#[derive(Clone, Copy, Debug)]
struct AffineIv {
    scale: i64,
    offset: i64,
    /// Maximum intermediate positive multiplier on `iv` (guards against intermediate overflow).
    max_scale: i64,
    /// Maximum intermediate positive additive offset (guards against intermediate overflow).
    max_off: i64,
    /// Minimum `iv` required so no intermediate or final value underflows below 0.
    min_iv: i64,
    /// True if any step used signed 32-bit coercion (`| 0`, `<<`, `Math.imul`), capping max at `i32::MAX`.
    signed32: bool,
}

/// Resolves an expression into an affine form `scale * iv + offset` (exact over u32/i32 without
/// wrap when guards hold), walking through `local_defs` up to depth 10.
fn resolve_affine_iv(
    expr: &Expr,
    iv: &str,
    local_defs: &HashMap<String, Expr>,
    depth: u8,
) -> Option<AffineIv> {
    if depth >= 10 {
        return None;
    }
    match expr {
        Expr::Binary(BinOp::UShr, l, r) if exact_u32(r) == Some(0) => {
            return resolve_affine_iv(l, iv, local_defs, depth + 1);
        }
        Expr::Binary(BinOp::BitOr, l, r) if exact_i32(r) == Some(0) => {
            let mut a = resolve_affine_iv(l, iv, local_defs, depth + 1)?;
            a.signed32 = true;
            return Some(a);
        }
        _ => {}
    }
    if let Expr::Ident(id) = expr {
        if id == iv {
            return Some(AffineIv {
                scale: 1,
                offset: 0,
                max_scale: 1,
                max_off: 0,
                min_iv: 0,
                signed32: false,
            });
        }
        if let Some(def) = local_defs.get(id) {
            return resolve_affine_iv(def, iv, local_defs, depth + 1);
        }
        return None;
    }
    let scale_affine = |a: AffineIv, k: i64| -> Option<AffineIv> {
        let new_scale = a.scale.checked_mul(k)?;
        if !(1..=64).contains(&new_scale) {
            return None;
        }
        let new_off = a.offset.checked_mul(k)?;
        let new_max_scale = a.max_scale.checked_mul(k)?.max(new_scale);
        let new_max_off = a.max_off.checked_mul(k)?.max(new_off);
        Some(AffineIv {
            scale: new_scale,
            offset: new_off,
            max_scale: new_max_scale,
            max_off: new_max_off,
            min_iv: a.min_iv,
            signed32: true,
        })
    };
    match expr {
        Expr::Binary(BinOp::Add, l, r) => {
            if let Some(c) = exact_u32(r) {
                let mut a = resolve_affine_iv(l, iv, local_defs, depth + 1)?;
                a.offset = a.offset.checked_add(i64::from(c))?;
                a.max_off = a.max_off.max(a.offset);
                return Some(a);
            }
            if let Some(c) = exact_u32(l) {
                let mut a = resolve_affine_iv(r, iv, local_defs, depth + 1)?;
                a.offset = a.offset.checked_add(i64::from(c))?;
                a.max_off = a.max_off.max(a.offset);
                return Some(a);
            }
            // Support `iv + iv` -> `2 * iv`.
            let a = resolve_affine_iv(l, iv, local_defs, depth + 1)?;
            let b = resolve_affine_iv(r, iv, local_defs, depth + 1)?;
            let new_scale = a.scale.checked_add(b.scale)?;
            if !(1..=64).contains(&new_scale) {
                return None;
            }
            let new_off = a.offset.checked_add(b.offset)?;
            let new_max_scale = a.max_scale.checked_add(b.max_scale)?.max(new_scale);
            let new_max_off = a.max_off.checked_add(b.max_off)?.max(new_off);
            Some(AffineIv {
                scale: new_scale,
                offset: new_off,
                max_scale: new_max_scale,
                max_off: new_max_off,
                min_iv: a.min_iv.max(b.min_iv),
                signed32: a.signed32 || b.signed32,
            })
        }
        Expr::Binary(BinOp::Sub, l, r) => {
            let c = exact_u32(r)?;
            let mut a = resolve_affine_iv(l, iv, local_defs, depth + 1)?;
            a.offset = a.offset.checked_sub(i64::from(c))?;
            if a.offset < 0 {
                // `scale * iv + offset >= 0` -> `iv >= ceil(-offset / scale)`
                let need = (-a.offset + a.scale - 1) / a.scale;
                a.min_iv = a.min_iv.max(need);
            }
            Some(a)
        }
        Expr::Binary(BinOp::Shl, l, r) => {
            let sh = exact_u32(r)?;
            if !(1..=6).contains(&sh) {
                return None;
            }
            let a = resolve_affine_iv(l, iv, local_defs, depth + 1)?;
            scale_affine(a, 1i64 << sh)
        }
        Expr::Call(callee, args) if args.len() == 2 => {
            if math_member(callee) != Some("imul") {
                return None;
            }
            if let Some(k) = exact_u32(&args[1]) {
                if (1..=64).contains(&k) {
                    let a = resolve_affine_iv(&args[0], iv, local_defs, depth + 1)?;
                    return scale_affine(a, i64::from(k));
                }
            }
            if let Some(k) = exact_u32(&args[0]) {
                if (1..=64).contains(&k) {
                    let a = resolve_affine_iv(&args[1], iv, local_defs, depth + 1)?;
                    return scale_affine(a, i64::from(k));
                }
            }
            None
        }
        _ => None,
    }
}

/// Resolves `base + iv >>> 0`, `(base + iv >>> 0) + C >>> 0`, or `(base + iv | 0) - sub >>> 0`.
enum BaseIvShape {
    /// `base + iv >>> 0`
    Add { base: String },
    /// `(base + iv >>> 0) + add >>> 0` with `1 <= add <= 64`
    AddConst { base: String, add: u32 },
    /// `(base + iv | 0) - sub >>> 0`
    AddSub { base: String, sub: String },
}

fn resolve_base_iv_shape(
    expr: &Expr,
    iv: &str,
    local_defs: &HashMap<String, Expr>,
    assigned_in_loop: &HashSet<String>,
) -> Option<BaseIvShape> {
    let e = match expr {
        Expr::Ident(id) => local_defs.get(id)?,
        other => other,
    };
    let inner = match e {
        Expr::Binary(BinOp::UShr, l, r) if exact_u32(r) == Some(0) => l.as_ref(),
        other => other,
    };
    let match_base_plus_iv = |node: &Expr| -> Option<String> {
        let resolved = match node {
            Expr::Ident(id) => local_defs.get(id).unwrap_or(node),
            other => other,
        };
        let node = match resolved {
            Expr::Binary(BinOp::BitOr, l, r) if exact_i32(r) == Some(0) => l.as_ref(),
            Expr::Binary(BinOp::UShr, l, r) if exact_u32(r) == Some(0) => l.as_ref(),
            other => other,
        };
        let Expr::Binary(BinOp::Add, l, r) = node else {
            return None;
        };
        match (l.as_ref(), r.as_ref()) {
            (Expr::Ident(b), Expr::Ident(v))
                if v == iv && b != iv && !assigned_in_loop.contains(b) =>
            {
                Some(b.clone())
            }
            (Expr::Ident(v), Expr::Ident(b))
                if v == iv && b != iv && !assigned_in_loop.contains(b) =>
            {
                Some(b.clone())
            }
            _ => None,
        }
    };
    if let Some(base) = match_base_plus_iv(inner) {
        return Some(BaseIvShape::Add { base });
    }
    if let Expr::Binary(BinOp::Add, l, r) = inner {
        if let (Some(base), Some(add)) = (match_base_plus_iv(l), exact_u32(r)) {
            if (1..=64).contains(&add) {
                return Some(BaseIvShape::AddConst { base, add });
            }
        }
        if let (Some(add), Some(base)) = (exact_u32(l), match_base_plus_iv(r)) {
            if (1..=64).contains(&add) {
                return Some(BaseIvShape::AddConst { base, add });
            }
        }
    }
    if let Expr::Binary(BinOp::Sub, l, r) = inner {
        if let (Some(base), Expr::Ident(sub)) = (match_base_plus_iv(l), r.as_ref()) {
            if sub != iv && !assigned_in_loop.contains(sub) {
                return Some(BaseIvShape::AddSub {
                    base,
                    sub: sub.clone(),
                });
            }
        }
    }
    None
}

fn build_strided_max_idx(end: &Expr, scale: i64, offset: i64) -> Expr {
    let end_minus_1 = Expr::Binary(BinOp::Sub, Box::new(end.clone()), Box::new(Expr::Num(1.0)));
    let scaled = Expr::Binary(
        BinOp::Mul,
        Box::new(end_minus_1),
        Box::new(Expr::Num(scale as f64)),
    );
    if offset > 0 {
        Expr::Binary(
            BinOp::Add,
            Box::new(scaled),
            Box::new(Expr::Num(offset as f64)),
        )
    } else if offset < 0 {
        Expr::Binary(
            BinOp::Sub,
            Box::new(scaled),
            Box::new(Expr::Num((-offset) as f64)),
        )
    } else {
        scaled
    }
}

fn derive_affine_guards(aff: AffineIv, c: &CounterInfo, len: &Expr) -> Option<Vec<Expr>> {
    let scale = aff.scale;
    let offset = aff.offset;
    if !(1..=64).contains(&scale) {
        return None;
    }
    let limit = if aff.signed32 {
        i64::from(i32::MAX)
    } else {
        i64::from(u32::MAX)
    };
    let max_off = aff.max_off.max(offset).max(0);
    if max_off > limit {
        return None;
    }
    let mut guards = Vec::new();
    // Lower-bound guard (no underflow on intermediate or final `scale * iv + offset`).
    let mut need_min = aff.min_iv.max(0);
    if offset < 0 {
        need_min = need_min.max((-offset + scale - 1) / scale);
    }
    if c.iv_min.is_none_or(|m| i64::from(m) < need_min) {
        guards.push(Expr::Binary(
            BinOp::Le,
            Box::new(Expr::Num(need_min as f64)),
            Box::new(Expr::Ident(c.iv.clone())),
        ));
    }
    if let Some(b_const) = exact_u32(&c.bound) {
        if b_const == 0 {
            return Some(Vec::new());
        }
        let last_iv = i64::from(b_const) - 1;
        let max_val = scale.checked_mul(last_iv)?.checked_add(offset)?;
        let max_inter = aff.max_scale.checked_mul(last_iv)?.checked_add(max_off)?;
        if max_val < 0 || max_val > limit || max_inter > limit {
            return None;
        }
        if let Some(lc) = exact_u32(len) {
            return (max_val < i64::from(lc)).then_some(guards);
        }
        guards.push(Expr::Binary(
            BinOp::Lt,
            Box::new(Expr::Num(max_val as f64)),
            Box::new(len.clone()),
        ));
        return Some(guards);
    }

    // Dynamic `bound` (`end`):
    if scale == 1 && offset <= 0 {
        // `iv + offset < bound <= len`
        if c.bound != *len {
            guards.push(Expr::Binary(
                BinOp::Le,
                Box::new(c.bound.clone()),
                Box::new(len.clone()),
            ));
        }
        if max_off > 0 {
            if !is_slice_len_member_expr(&c.bound) {
                guards.push(Expr::Binary(
                    BinOp::Le,
                    Box::new(Expr::Num(0.0)),
                    Box::new(c.bound.clone()),
                ));
            }
            let sum_max = Expr::Binary(
                BinOp::Add,
                Box::new(c.bound.clone()),
                Box::new(Expr::Num(max_off as f64)),
            );
            guards.push(Expr::Binary(
                BinOp::Le,
                Box::new(sum_max),
                Box::new(Expr::Num((limit + 1) as f64)),
            ));
        }
        return Some(guards);
    }

    if scale == 1 && offset > 0 {
        // `0 <= end && end + offset <= len && end + max_off <= limit + 1`
        if !is_slice_len_member_expr(&c.bound) {
            guards.push(Expr::Binary(
                BinOp::Le,
                Box::new(Expr::Num(0.0)),
                Box::new(c.bound.clone()),
            ));
        }
        let end_plus_off = Expr::Binary(
            BinOp::Add,
            Box::new(c.bound.clone()),
            Box::new(Expr::Num(offset as f64)),
        );
        guards.push(Expr::Binary(
            BinOp::Le,
            Box::new(end_plus_off.clone()),
            Box::new(len.clone()),
        ));
        let limit_plus_1 = (limit + 1) as u64;
        let len_proves_no_overflow =
            max_off == offset && exact_u32(len).is_some_and(|lc| u64::from(lc) <= limit_plus_1);
        if !len_proves_no_overflow {
            let overflow_lhs = if max_off == offset {
                end_plus_off
            } else {
                Expr::Binary(
                    BinOp::Add,
                    Box::new(c.bound.clone()),
                    Box::new(Expr::Num(max_off as f64)),
                )
            };
            guards.push(Expr::Binary(
                BinOp::Le,
                Box::new(overflow_lhs),
                Box::new(Expr::Num(limit_plus_1 as f64)),
            ));
        }
        return Some(guards);
    }

    // Small positive constant stride `scale > 1` (`2..=64`):
    // `0 <= end && end <= max_end && (end === 0 || (end - 1) * scale + offset < len)`
    let max_end = (limit - max_off) / aff.max_scale + 1;
    if !is_slice_len_member_expr(&c.bound) {
        guards.push(Expr::Binary(
            BinOp::Le,
            Box::new(Expr::Num(0.0)),
            Box::new(c.bound.clone()),
        ));
    }
    guards.push(Expr::Binary(
        BinOp::Le,
        Box::new(c.bound.clone()),
        Box::new(Expr::Num(max_end as f64)),
    ));
    let max_idx = build_strided_max_idx(&c.bound, scale, offset);
    let strided_guard = Expr::Binary(
        BinOp::Or,
        Box::new(Expr::Binary(
            BinOp::StrictEq,
            Box::new(c.bound.clone()),
            Box::new(Expr::Num(0.0)),
        )),
        Box::new(Expr::Binary(
            BinOp::Lt,
            Box::new(max_idx),
            Box::new(len.clone()),
        )),
    );
    guards.push(strided_guard);
    Some(guards)
}

fn derive_base_iv_guards(shape: BaseIvShape, c: &CounterInfo, len: &Expr) -> Vec<Expr> {
    let mut guards = Vec::new();
    if c.iv_min.is_none() {
        guards.push(Expr::Binary(
            BinOp::Le,
            Box::new(Expr::Num(0.0)),
            Box::new(Expr::Ident(c.iv.clone())),
        ));
    }
    match shape {
        BaseIvShape::Add { base } => {
            guards.push(Expr::Binary(
                BinOp::Le,
                Box::new(Expr::Num(0.0)),
                Box::new(Expr::Ident(base.clone())),
            ));
            let sum = Expr::Binary(
                BinOp::Add,
                Box::new(Expr::Ident(base)),
                Box::new(c.bound.clone()),
            );
            guards.push(Expr::Binary(
                BinOp::Le,
                Box::new(sum.clone()),
                Box::new(len.clone()),
            ));
            guards.push(Expr::Binary(
                BinOp::Le,
                Box::new(sum),
                Box::new(Expr::Num(4294967296.0)),
            ));
        }
        BaseIvShape::AddConst { base, add } => {
            guards.push(Expr::Binary(
                BinOp::Le,
                Box::new(Expr::Num(0.0)),
                Box::new(Expr::Ident(base.clone())),
            ));
            let base_plus_bound = Expr::Binary(
                BinOp::Add,
                Box::new(Expr::Ident(base)),
                Box::new(c.bound.clone()),
            );
            let max_idx = if add == 1 {
                base_plus_bound
            } else {
                Expr::Binary(
                    BinOp::Add,
                    Box::new(base_plus_bound),
                    Box::new(Expr::Num(f64::from(add - 1))),
                )
            };
            guards.push(Expr::Binary(
                BinOp::Lt,
                Box::new(max_idx.clone()),
                Box::new(len.clone()),
            ));
            guards.push(Expr::Binary(
                BinOp::Le,
                Box::new(max_idx),
                Box::new(Expr::Num(4294967295.0)),
            ));
        }
        BaseIvShape::AddSub { base, sub } => {
            guards.push(Expr::Binary(
                BinOp::Le,
                Box::new(Expr::Num(0.0)),
                Box::new(Expr::Ident(base.clone())),
            ));
            guards.push(Expr::Binary(
                BinOp::Le,
                Box::new(Expr::Num(0.0)),
                Box::new(Expr::Ident(sub.clone())),
            ));
            guards.push(Expr::Binary(
                BinOp::Le,
                Box::new(Expr::Ident(sub.clone())),
                Box::new(Expr::Ident(base.clone())),
            ));
            let sum = Expr::Binary(
                BinOp::Add,
                Box::new(Expr::Ident(base)),
                Box::new(c.bound.clone()),
            );
            guards.push(Expr::Binary(
                BinOp::Le,
                Box::new(sum.clone()),
                Box::new(Expr::Num(2147483648.0)),
            ));
            let diff = Expr::Binary(BinOp::Sub, Box::new(sum), Box::new(Expr::Ident(sub)));
            guards.push(Expr::Binary(
                BinOp::Le,
                Box::new(diff),
                Box::new(len.clone()),
            ));
        }
    }
    guards
}

/// Matches `base + c` (`c: u32`) or bare `base` (returning `c = 0`).
fn split_add_u32(expr: &Expr) -> (&Expr, u32) {
    if let Expr::Binary(BinOp::Add, l, r) = expr {
        if let Some(c) = exact_u32(r) {
            return (l.as_ref(), c);
        }
    }
    (expr, 0)
}

/// Matches `end === 0 || (end - 1) * scale [+|- off] < len` and returns `(end, scale, off, len)`.
fn parse_strided_guard(expr: &Expr) -> Option<(&Expr, u32, i64, &Expr)> {
    let Expr::Binary(BinOp::Or, eq0, lt) = expr else {
        return None;
    };
    let Expr::Binary(BinOp::StrictEq, eq_l, eq_r) = eq0.as_ref() else {
        return None;
    };
    if exact_u32(eq_r) != Some(0) {
        return None;
    }
    let end = eq_l.as_ref();
    let Expr::Binary(BinOp::Lt, lhs, len) = lt.as_ref() else {
        return None;
    };
    let (mul_part, offset): (&Expr, i64) = match lhs.as_ref() {
        Expr::Binary(BinOp::Add, a, b) => (a.as_ref(), i64::from(exact_u32(b)?)),
        Expr::Binary(BinOp::Sub, a, b) => (a.as_ref(), -i64::from(exact_u32(b)?)),
        other => (other, 0),
    };
    let Expr::Binary(BinOp::Mul, sub_part, scale_e) = mul_part else {
        return None;
    };
    let scale = exact_u32(scale_e)?;
    let Expr::Binary(BinOp::Sub, s_end, one) = sub_part.as_ref() else {
        return None;
    };
    if s_end.as_ref() != end || exact_u32(one) != Some(1) {
        return None;
    }
    Some((end, scale, offset, len.as_ref()))
}

fn simplify_guards(all_guards: Vec<Expr>) -> Vec<Expr> {
    // First pass: record the strictest constant LHS for `K < rhs` (keep max K) and `C <= rhs`
    // (keep max C), strictest constant RHS for `lhs <= C` (keep min C), strictest offset for
    // `base + c <= rhs` (keep max c), and strictest offset for strided guards (keep max off).
    let mut max_lt: Vec<(Expr, u32)> = Vec::new();
    let mut max_le: Vec<(Expr, u32)> = Vec::new();
    let mut min_le_rhs: Vec<(Expr, u64)> = Vec::new();
    let mut max_add_le: Vec<(Expr, Expr, u32)> = Vec::new();
    let mut max_strided_off: Vec<(Expr, u32, Expr, i64)> = Vec::new();
    for g in &all_guards {
        if let Some((end, scale, off, len)) = parse_strided_guard(g) {
            if let Some((_, _, _, cur)) = max_strided_off
                .iter_mut()
                .find(|(e, s, l, _)| e == end && *s == scale && l == len)
            {
                *cur = (*cur).max(off);
            } else {
                max_strided_off.push((end.clone(), scale, len.clone(), off));
            }
            continue;
        }
        match g {
            Expr::Binary(BinOp::Lt, l, r) => {
                if let Some(k) = exact_u32(l) {
                    if let Some((_, cur)) = max_lt.iter_mut().find(|(e, _)| e == r.as_ref()) {
                        *cur = (*cur).max(k);
                    } else {
                        max_lt.push((r.as_ref().clone(), k));
                    }
                }
            }
            Expr::Binary(BinOp::Le, l, r) => {
                if let Some(c) = exact_u32(l) {
                    if let Some((_, cur)) = max_le.iter_mut().find(|(e, _)| e == r.as_ref()) {
                        *cur = (*cur).max(c);
                    } else {
                        max_le.push((r.as_ref().clone(), c));
                    }
                } else {
                    let (base, add_c) = split_add_u32(l);
                    if let Some((_, _, cur)) = max_add_le
                        .iter_mut()
                        .find(|(b, rhs, _)| b == base && rhs == r.as_ref())
                    {
                        *cur = (*cur).max(add_c);
                    } else {
                        max_add_le.push((base.clone(), r.as_ref().clone(), add_c));
                    }
                }
                if let Some(c) = exact_u64(r) {
                    if let Some((_, cur)) = min_le_rhs.iter_mut().find(|(e, _)| e == l.as_ref()) {
                        *cur = (*cur).min(c);
                    } else {
                        min_le_rhs.push((l.as_ref().clone(), c));
                    }
                }
            }
            _ => {}
        }
    }

    let mut deduped: Vec<Expr> = Vec::new();
    for g in &all_guards {
        if let Some((end, scale, off, len)) = parse_strided_guard(g) {
            if let Some((_, _, _, max_o)) = max_strided_off
                .iter()
                .find(|(e, s, l, _)| e == end && *s == scale && l == len)
            {
                if off < *max_o {
                    continue;
                }
            }
        }
        if let Expr::Binary(BinOp::Le, l, r) = g {
            // If `all_guards` already contains strict `l < r`, drop weaker `l <= r`.
            let has_strict = all_guards
                .iter()
                .any(|o| matches!(o, Expr::Binary(BinOp::Lt, ol, or) if ol == l && or == r));
            if has_strict {
                continue;
            }
        }
        if let Expr::Binary(BinOp::Lt, l, r) = g {
            if let Some(k) = exact_u32(l) {
                if let Some((_, max_k)) = max_lt.iter().find(|(e, _)| e == r.as_ref()) {
                    if k < *max_k {
                        continue;
                    }
                }
            }
        } else if let Expr::Binary(BinOp::Le, l, r) = g {
            if let Some(c) = exact_u32(l) {
                if let Some((_, max_c)) = max_le.iter().find(|(e, _)| e == r.as_ref()) {
                    if c < *max_c {
                        continue;
                    }
                }
            } else {
                let (base, add_c) = split_add_u32(l);
                if let Some((_, _, max_c)) = max_add_le
                    .iter()
                    .find(|(b, rhs, _)| b == base && rhs == r.as_ref())
                {
                    if add_c < *max_c {
                        continue;
                    }
                }
            }
            if let Some(c) = exact_u64(r) {
                if let Some((_, min_c)) = min_le_rhs.iter().find(|(e, _)| e == l.as_ref()) {
                    if c > *min_c {
                        continue;
                    }
                }
            }
        }
        if !deduped.contains(g) {
            deduped.push(g.clone());
        }
    }
    deduped
}

fn try_version_loop_at(
    enclosing: &[Stmt],
    loop_idx: usize,
    pre_loop_env: &VersionEnv,
) -> Option<Stmt> {
    let lp = enclosing[loop_idx].as_loop()?;
    let body = lp.body;
    if count_stmts(body) > 180 {
        return None;
    }

    let mut assigned_in_loop = HashSet::new();
    collect_written_idents_stmts_with(body, &mut assigned_in_loop, WriteScanMode::NON_DIVERGING);
    let loop_has_call =
        lp.cond.is_some_and(expr_has_non_panic_call) || stmts_have_non_panic_call(body);
    let mut prop_writes_in_loop = HashSet::new();
    if let Some(c) = lp.cond {
        collect_any_prop_name_writes_expr(c, &mut prop_writes_in_loop);
    }
    collect_any_prop_name_writes_stmts(body, &mut prop_writes_in_loop);
    let loop_has_index_write = stmts_have_index_write(body);

    let counter = detect_loop_counter(
        enclosing,
        loop_idx,
        &assigned_in_loop,
        Some(&pre_loop_env.active_consts),
    );
    let loop_masked = detect_loop_masked_vars(
        enclosing,
        loop_idx,
        body,
        &assigned_in_loop,
        &pre_loop_env.active_masked,
    );

    // Any object whose property is read in the loop's entry condition (`while (i < k.len)`)
    // is non-null on entry too.
    let mut entry_non_null = pre_loop_env.non_null.clone();
    if let Some(c) = lp.cond {
        collect_uncond_member_bases(c, &mut entry_non_null);
    } else if let Some(c) = &counter {
        collect_uncond_member_bases(&c.bound, &mut entry_non_null);
    }

    // Clone the loop and strip all bounds checks we can prove with invariant pre-loop guards.
    let mut fast_loop = enclosing[loop_idx].clone();
    let mut stripper = CheckStripper {
        counter: counter.as_ref(),
        loop_masked: &loop_masked,
        assigned_in_loop: &assigned_in_loop,
        entry_non_null: &entry_non_null,
        loop_has_call,
        prop_writes_in_loop: &prop_writes_in_loop,
        loop_has_index_write,
        all_guards: Vec::new(),
        removed: 0,
    };

    let fast_body = fast_loop.as_loop_mut()?.body;
    let mut local_defs: HashMap<String, Expr> = HashMap::new();
    stripper.strip_in_block(fast_body, &mut local_defs);

    if stripper.removed == 0 {
        return None;
    }

    // Drop guards already proven by dominating pre-loop checks (`k.len <= m.len`, `Math.min`, etc.).
    let filtered_guards: Vec<Expr> = stripper
        .all_guards
        .into_iter()
        .filter(|g| !matches!(g, Expr::Binary(BinOp::Le, l, r) if pre_loop_env.proves_le(l, r)))
        .collect();
    let mut deduped = simplify_guards(filtered_guards);
    if deduped.is_empty() {
        // Every check proved unconditionally! No versioning needed.
        return Some(fast_loop);
    }

    let mut guard_expr = deduped.remove(0);
    for g in deduped {
        guard_expr = Expr::Binary(BinOp::And, Box::new(guard_expr), Box::new(g));
    }
    Some(Stmt::If(
        guard_expr,
        vec![fast_loop],
        Some(vec![enclosing[loop_idx].clone()]),
    ))
}

fn record_local_assign_expr(expr: &Expr, local_defs: &mut HashMap<String, Expr>) {
    match expr {
        Expr::Assign(lhs, rhs) => {
            if let Expr::Ident(id) = lhs.as_ref() {
                let id = id.clone();
                local_defs.retain(|k, v| k != &id && !expr_reads_ident(v, &id));
                if !expr_has_side_effect(rhs) && !expr_reads_ident(rhs, &id) {
                    local_defs.insert(id, rhs.as_ref().clone());
                }
            } else {
                let mut w = HashSet::new();
                collect_written_idents_expr(expr, &mut w);
                local_defs
                    .retain(|k, v| !w.contains(k) && !w.iter().any(|x| expr_reads_ident(v, x)));
            }
        }
        Expr::Seq(items) => {
            for item in items {
                record_local_assign_expr(item, local_defs);
            }
        }
        other => {
            let mut w = HashSet::new();
            collect_written_idents_expr(other, &mut w);
            local_defs.retain(|k, v| !w.contains(k) && !w.iter().any(|x| expr_reads_ident(v, x)));
        }
    }
}

struct CheckStripper<'a> {
    counter: Option<&'a CounterInfo>,
    loop_masked: &'a HashMap<String, Expr>,
    assigned_in_loop: &'a HashSet<String>,
    entry_non_null: &'a HashSet<String>,
    loop_has_call: bool,
    prop_writes_in_loop: &'a HashSet<String>,
    loop_has_index_write: bool,
    all_guards: Vec<Expr>,
    removed: usize,
}

impl CheckStripper<'_> {
    fn derive_check_guards(
        &self,
        idx: &Expr,
        len: &Expr,
        local_defs: &HashMap<String, Expr>,
    ) -> Option<Vec<Expr>> {
        // Resolve `len` through up to 4 hops of `local_defs` (e.g. `ao = $hl_0; N = ao;`), then
        // verify `len` is a constant u32, loop-invariant identifier, or invariant non-null
        // slice/vec length property (`m.len`, `m.$l`, `m.length`).
        let mut resolved_len = len.clone();
        for _ in 0..4 {
            let Expr::Ident(id) = &resolved_len else {
                break;
            };
            if !self.assigned_in_loop.contains(id) {
                break;
            }
            resolved_len = local_defs.get(id)?.clone();
        }
        let len = &resolved_len;
        let len_inv = match len {
            Expr::Ident(id) => !self.assigned_in_loop.contains(id),
            Expr::Member(obj, prop) if is_slice_len_prop(prop) => match obj.as_ref() {
                Expr::Ident(id) => {
                    !self.assigned_in_loop.contains(id)
                        && !self.loop_has_call
                        && !self.prop_writes_in_loop.contains(prop)
                        && (prop != "length" || !self.loop_has_index_write)
                        && self.entry_non_null.contains(id)
                }
                _ => false,
            },
            other => exact_u32(other).is_some(),
        };
        if !len_inv {
            return None;
        }

        // 1. Constant index `K < len`.
        if let Some(k) = exact_u32(idx) {
            if let Some(lc) = exact_u32(len) {
                return (k < lc).then(Vec::new);
            }
            return Some(vec![Expr::Binary(
                BinOp::Lt,
                Box::new(Expr::Num(f64::from(k))),
                Box::new(len.clone()),
            )]);
        }

        // 2. Bitmask index (`... & mask` directly, via local def, or loop-carried masked var).
        let mask_opt = extract_bitand_mask(idx, self.assigned_in_loop).or_else(|| match idx {
            Expr::Ident(id) => self.loop_masked.get(id).cloned().or_else(|| {
                local_defs
                    .get(id)
                    .and_then(|d| extract_bitand_mask(d, self.assigned_in_loop))
            }),
            _ => None,
        });
        if let Some(mask_expr) = mask_opt {
            if let (Some(mc), Some(lc)) = (exact_u32(&mask_expr), exact_u32(len)) {
                return (mc < lc).then(Vec::new);
            }
            let lhs = if exact_u32(&mask_expr).is_some() {
                mask_expr
            } else {
                Expr::Binary(BinOp::UShr, Box::new(mask_expr), Box::new(Expr::Num(0.0)))
            };
            return Some(vec![Expr::Binary(
                BinOp::Lt,
                Box::new(lhs),
                Box::new(len.clone()),
            )]);
        }

        let c = self.counter?;

        // 3. Affine in `iv`: `scale * iv + offset` (supports positive offsets & small strides).
        if let Some(aff) = resolve_affine_iv(idx, &c.iv, local_defs, 0) {
            if let Some(guards) = derive_affine_guards(aff, c, len) {
                return Some(guards);
            }
        }

        // 4. `base + iv >>> 0`, `(base + iv >>> 0) + C >>> 0`, or `(base + iv | 0) - sub >>> 0`.
        if let Some(shape) = resolve_base_iv_shape(idx, &c.iv, local_defs, self.assigned_in_loop) {
            return Some(derive_base_iv_guards(shape, c, len));
        }

        None
    }

    fn strip_in_block(&mut self, stmts: &mut Vec<Stmt>, local_defs: &mut HashMap<String, Expr>) {
        let mut i = 0;
        while i < stmts.len() {
            if let Some((idx, len)) = is_panic_bounds_check_if(&stmts[i], local_defs) {
                if let Some(guards) = self.derive_check_guards(&idx, &len, local_defs) {
                    self.all_guards.extend(guards);
                    stmts.remove(i);
                    self.removed += 1;
                    continue;
                }
            }
            match &mut stmts[i] {
                Stmt::ExprStmt(e) => record_local_assign_expr(e, local_defs),
                Stmt::If(_, a, b) => {
                    if !stmts_definitely_diverge(a) {
                        let mut a_defs = local_defs.clone();
                        self.strip_in_block(a, &mut a_defs);
                    }
                    if let Some(b) = b {
                        if !stmts_definitely_diverge(b) {
                            let mut b_defs = local_defs.clone();
                            self.strip_in_block(b, &mut b_defs);
                        }
                    }
                    let mut written = HashSet::new();
                    collect_written_idents_stmts_with(
                        a,
                        &mut written,
                        WriteScanMode::NON_DIVERGING,
                    );
                    if let Some(b) = b {
                        collect_written_idents_stmts_with(
                            b,
                            &mut written,
                            WriteScanMode::NON_DIVERGING,
                        );
                    }
                    local_defs.retain(|k, v| {
                        !written.contains(k) && !written.iter().any(|w| expr_reads_ident(v, w))
                    });
                }
                Stmt::Block(b) => self.strip_in_block(b, local_defs),
                Stmt::Labeled(_, inner) => {
                    let mut written = HashSet::new();
                    collect_written_idents_stmts_with(
                        std::slice::from_ref(inner.as_ref()),
                        &mut written,
                        WriteScanMode::ALL,
                    );
                    if let Stmt::Block(b) = inner.as_mut() {
                        let mut b_defs = local_defs.clone();
                        self.strip_in_block(b, &mut b_defs);
                    }
                    local_defs.retain(|k, v| {
                        !written.contains(k) && !written.iter().any(|w| expr_reads_ident(v, w))
                    });
                }
                Stmt::LoopForever(_, b) | Stmt::While(_, b) => {
                    let mut written = HashSet::new();
                    collect_written_idents_stmts_with(
                        b,
                        &mut written,
                        WriteScanMode::NON_DIVERGING,
                    );
                    local_defs.retain(|k, v| {
                        !written.contains(k) && !written.iter().any(|w| expr_reads_ident(v, w))
                    });
                }
                _ => {}
            }
            i += 1;
        }
    }
}

#[cfg(test)]
mod v6_2d_tests {
    use super::*;

    #[test]
    fn fold_fresh_array_const_reads_eliminates_sha256_tail_array() {
        let mut body = vec![
            jsast::lets(vec![
                ("aF".into(), None),
                ("aD".into(), None),
                ("aC".into(), None),
                ("aB".into(), None),
            ]),
            jsast::assign_stmt(
                jsast::id("aF"),
                jsast::array(vec![jsast::id("h"), jsast::id("p"), jsast::id("q")]),
            ),
            jsast::assign_stmt(jsast::id("aD"), jsast::id("aF")),
            Stmt::ExprStmt(Expr::Seq(vec![
                jsast::assign(jsast::id("aC"), jsast::id("aD")),
                jsast::assign(jsast::id("z"), jsast::num(0.0)),
            ])),
            jsast::assign_stmt(
                jsast::id("aB"),
                Expr::Index(Box::new(jsast::id("aC")), Box::new(jsast::num(0.0))),
            ),
            jsast::assign_stmt(
                Expr::Index(Box::new(jsast::id("a")), Box::new(jsast::num(0.0))),
                jsast::id("aB"),
            ),
            jsast::assign_stmt(
                jsast::id("aB"),
                Expr::Index(Box::new(jsast::id("aC")), Box::new(jsast::num(2.0))),
            ),
            jsast::assign_stmt(
                Expr::Index(Box::new(jsast::id("a")), Box::new(jsast::num(2.0))),
                jsast::id("aB"),
            ),
        ];

        eliminate_dominated_guards(&mut body);
        let js = jsast::stmt_to_string(&jsast::function(
            "f",
            vec!["a".into(), "h".into(), "p".into(), "q".into()],
            body,
        ));
        assert!(
            !js.contains("[h, p, q]") && !js.contains("aC["),
            "expected fresh array literal and alias reads to fold away:\n{js}"
        );
        assert!(
            js.contains("aB = h;") && js.contains("aB = q;"),
            "expected direct element reads `h` and `q`:\n{js}"
        );

        // Negative: mutating `h` before reading `aC[0]` must NOT substitute the mutated `h`.
        let mut mutated = vec![
            jsast::lets(vec![("aF".into(), None), ("aB".into(), None)]),
            jsast::assign_stmt(jsast::id("aF"), jsast::array(vec![jsast::id("h")])),
            jsast::assign_stmt(jsast::id("h"), jsast::num(99.0)),
            jsast::assign_stmt(
                jsast::id("aB"),
                Expr::Index(Box::new(jsast::id("aF")), Box::new(jsast::num(0.0))),
            ),
        ];
        eliminate_dominated_guards(&mut mutated);
        let js_mut = jsast::stmt_to_string(&jsast::function("g", vec!["h".into()], mutated));
        assert!(
            js_mut.contains("aF[0]"),
            "mutated captured element must keep array load:\n{js_mut}"
        );
    }
}
