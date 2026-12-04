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
    expr_has_non_panic_call, extract_iter0_then_body_mut, stmts_have_index_write,
    stmts_have_mutating_nested_fn, stmts_have_non_panic_call,
};

fn static_prop_access(expr: &Expr) -> Option<(&Expr, &str)> {
    match expr {
        Expr::Member(obj, prop) => Some((obj.as_ref(), prop.as_str())),
        Expr::Index(obj, key) => match key.as_ref() {
            Expr::Str(prop) => Some((obj.as_ref(), prop.as_str())),
            _ => None,
        },
        _ => None,
    }
}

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
    UShrConst(Box<PureKey>, u32),
    BitOr0(Box<PureKey>),
    BitAnd(Box<PureKey>, Box<PureKey>),
    AddConst(Box<PureKey>, u32),
    SubConst(Box<PureKey>, u32),
    Sub(Box<PureKey>, Box<PureKey>),
    Member(String, String),
    Member2(String, String, String),
}

impl PureKey {
    fn collect_idents(&self, out: &mut Vec<String>) {
        match self {
            Self::Const(_) => {}
            Self::Ident(s) | Self::Member(s, _) | Self::Member2(s, _, _) => out.push(s.clone()),
            Self::UShr0(a)
            | Self::UShrConst(a, _)
            | Self::BitOr0(a)
            | Self::AddConst(a, _)
            | Self::SubConst(a, _) => {
                a.collect_idents(out);
            }
            Self::BitAnd(a, b) | Self::Sub(a, b) => {
                a.collect_idents(out);
                b.collect_idents(out);
            }
        }
    }

    fn mentions_ident(&self, ident: &str) -> bool {
        match self {
            Self::Const(_) => false,
            Self::Ident(s) | Self::Member(s, _) | Self::Member2(s, _, _) => s == ident,
            Self::UShr0(a)
            | Self::UShrConst(a, _)
            | Self::BitOr0(a)
            | Self::AddConst(a, _)
            | Self::SubConst(a, _) => a.mentions_ident(ident),
            Self::BitAnd(a, b) | Self::Sub(a, b) => {
                a.mentions_ident(ident) || b.mentions_ident(ident)
            }
        }
    }

    fn has_member(&self) -> bool {
        match self {
            Self::Const(_) | Self::Ident(_) => false,
            Self::Member(_, _) | Self::Member2(_, _, _) => true,
            Self::UShr0(a)
            | Self::UShrConst(a, _)
            | Self::BitOr0(a)
            | Self::AddConst(a, _)
            | Self::SubConst(a, _) => a.has_member(),
            Self::BitAnd(a, b) | Self::Sub(a, b) => a.has_member() || b.has_member(),
        }
    }

    fn mentions_any_prop(&self, props: &HashSet<String>) -> bool {
        match self {
            Self::Const(_) | Self::Ident(_) => false,
            Self::Member(_, p) => props.contains(p),
            Self::Member2(_, p1, p2) => props.contains(p1) || props.contains(p2),
            Self::UShr0(a)
            | Self::UShrConst(a, _)
            | Self::BitOr0(a)
            | Self::AddConst(a, _)
            | Self::SubConst(a, _) => a.mentions_any_prop(props),
            Self::BitAnd(a, b) | Self::Sub(a, b) => {
                a.mentions_any_prop(props) || b.mentions_any_prop(props)
            }
        }
    }

    fn is_non_nan_key(&self) -> bool {
        match self {
            Self::Const(_)
            | Self::UShr0(_)
            | Self::UShrConst(..)
            | Self::BitOr0(_)
            | Self::BitAnd(..) => true,
            Self::Member(_, prop) | Self::Member2(_, _, prop) => {
                prop == "len" || prop == "length" || prop == rcgjs_object::ptr::LEN
            }
            Self::AddConst(a, _) | Self::SubConst(a, _) => a.is_non_nan_key(),
            Self::Sub(a, b) => a.is_non_nan_key() && b.is_non_nan_key(),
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
    /// Maps bool var `H` -> `(a, b, negated)`: `negated == false` for `H = a < b` (`H` true =>
    /// `a < b`); `negated == true` for `H = a >= b` (`H` false => `a < b` when both non-NaN).
    bool_lt_def: HashMap<String, (PureKey, PureKey, bool)>,
    /// Maps local var `v` -> canonical pure expression (e.g. `t = g >>> 0` -> `UShr0(Ident("g"))`).
    expr_alias: HashMap<String, PureKey>,
    /// Maps local var `v` -> proven non-negative integer upper bound `<= u32`.
    upper_bounds: HashMap<String, u32>,
    /// Variables proven to hold exact integers in `0..=u32::MAX`.
    nonneg_u32: HashSet<String>,
    /// Variables proven `!== 0` (combined with `nonneg_u32` proves `1 <= v <= u32::MAX`).
    nonzero: HashSet<String>,
    /// Variables proven `>= 0` whenever non-NaN (e.g. `d > 4294967295 ? 4294967295 : d < 0 ? 0 : d`).
    clamp_ge_zero: HashSet<String>,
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

    fn insert_bool_lt(&mut self, dst: String, pair: (PureKey, PureKey, bool)) {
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
        if let Some((obj, prop)) = static_prop_access(expr) {
            return match obj {
                Expr::Ident(base) => Some(PureKey::Member(base.clone(), prop.to_owned())),
                other => match static_prop_access(other) {
                    Some((Expr::Ident(base), p1)) => Some(PureKey::Member2(
                        base.clone(),
                        p1.to_owned(),
                        prop.to_owned(),
                    )),
                    _ => None,
                },
            };
        }
        match expr {
            Expr::Ident(id) => Some(PureKey::Ident(id.clone())),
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
        self.nonneg_u32.remove(ident);
        self.nonzero.remove(ident);
        self.clamp_ge_zero.remove(ident);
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
                    .is_some_and(|(a, b, _)| a.mentions_ident(ident) || b.mentions_ident(ident))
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
                .is_some_and(|(a, b, _)| a.has_member() || b.has_member())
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
                .is_some_and(|(a, b, _)| a.mentions_any_prop(&props) || b.mentions_any_prop(&props))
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
        if let Some((obj, prop)) = static_prop_access(expr) {
            return match obj {
                Expr::Ident(base) => match self.expr_alias.get(base) {
                    Some(PureKey::Member(orig, p1)) => {
                        Some(PureKey::Member2(orig.clone(), p1.clone(), prop.to_owned()))
                    }
                    Some(PureKey::Ident(orig)) => {
                        Some(PureKey::Member(orig.clone(), prop.to_owned()))
                    }
                    _ => Some(PureKey::Member(base.clone(), prop.to_owned())),
                },
                other => match static_prop_access(other) {
                    Some((Expr::Ident(base), p1)) => Some(PureKey::Member2(
                        base.clone(),
                        p1.to_owned(),
                        prop.to_owned(),
                    )),
                    _ => None,
                },
            };
        }
        match expr {
            Expr::Ident(id) => Some(
                self.expr_alias
                    .get(id)
                    .cloned()
                    .unwrap_or_else(|| PureKey::Ident(id.clone())),
            ),
            Expr::Binary(BinOp::UShr, l, r) => {
                let sh = exact_u32(r)?;
                let inner = self.resolve_key_depth(l, depth + 1)?;
                if sh == 0 {
                    // `UShr0(UShr0(x))` and `UShr0(Const(c))` are idempotent!
                    match inner {
                        PureKey::Const(_) | PureKey::UShr0(_) => Some(inner),
                        other => Some(PureKey::UShr0(Box::new(other))),
                    }
                } else {
                    Some(PureKey::UShrConst(Box::new(inner), sh))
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
                let lk = self.resolve_key_depth(l, depth + 1)?;
                if let Some(c) = exact_u32(r) {
                    Some(PureKey::SubConst(Box::new(lk), c))
                } else {
                    let rk = self.resolve_key_depth(r, depth + 1)?;
                    Some(PureKey::Sub(Box::new(lk), Box::new(rk)))
                }
            }
            _ => None,
        }
    }

    fn record_cond_true(&mut self, cond: &Expr) {
        match cond {
            Expr::Ident(h) => {
                self.known_true.insert(h.clone());
                if let Some((a, b, false)) = self.bool_lt_def.get(h).cloned() {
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
                if exact_u32(l) == Some(0) {
                    if let Expr::Ident(v) = r.as_ref() {
                        self.nonzero.insert(v.clone());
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
                if exact_u32(r) == Some(0) {
                    if let Expr::Ident(v) = l.as_ref() {
                        self.nonzero.insert(v.clone());
                    }
                }
            }
            Expr::Binary(BinOp::Le, l, r) => {
                self.record_le_exprs(l, r);
                if let (Expr::Ident(v), Some(c)) = (l.as_ref(), exact_u32(r)) {
                    self.tighten_upper(v, c);
                }
                if exact_u32(l).is_some_and(|c| c >= 1) {
                    if let Expr::Ident(v) = r.as_ref() {
                        self.nonzero.insert(v.clone());
                    }
                }
            }
            Expr::Binary(BinOp::Ge, l, r) => {
                self.record_le_exprs(r, l);
                if let (Some(c), Expr::Ident(v)) = (exact_u32(l), r.as_ref()) {
                    self.tighten_upper(v, c);
                }
                if exact_u32(r).is_some_and(|c| c >= 1) {
                    if let Expr::Ident(v) = l.as_ref() {
                        self.nonzero.insert(v.clone());
                    }
                }
            }
            Expr::Binary(BinOp::StrictEq, l, r) => {
                // `NaN === NaN` is false, so `l === r` guarantees neither is NaN and `l <= r && r <= l`.
                self.record_le_exprs(l, r);
                self.record_le_exprs(r, l);
                let eq_const = match (l.as_ref(), exact_u32(r)) {
                    (Expr::Ident(v), Some(c)) => Some((v, c)),
                    _ => match (exact_u32(l), r.as_ref()) {
                        (Some(c), Expr::Ident(v)) => Some((v, c)),
                        _ => None,
                    },
                };
                if let Some((v, c)) = eq_const {
                    self.tighten_upper(v, c);
                    self.nonneg_u32.insert(v.clone());
                    if c > 0 {
                        self.nonzero.insert(v.clone());
                    }
                }
            }
            Expr::Binary(BinOp::StrictNe, l, r) => {
                if exact_u32(r) == Some(0) {
                    if let Expr::Ident(v) = l.as_ref() {
                        self.nonzero.insert(v.clone());
                    }
                } else if exact_u32(l) == Some(0) {
                    if let Expr::Ident(v) = r.as_ref() {
                        self.nonzero.insert(v.clone());
                    }
                }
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
                if let Some((a, r, true)) = self.bool_lt_def.get(b).cloned() {
                    if a.is_non_nan_key() && r.is_non_nan_key() {
                        self.insert_known_lt((a.clone(), r.clone()));
                        self.insert_known_le((a.clone(), r.clone()));
                        if let (PureKey::Ident(var), PureKey::Const(c)) = (&a, &r) {
                            if *c >= 1 {
                                self.tighten_upper(var, c - 1);
                            }
                        }
                    }
                }
            }
            Expr::Binary(BinOp::StrictEq, l, r) => {
                if exact_u32(r) == Some(0) {
                    if let Expr::Ident(v) = l.as_ref() {
                        self.nonzero.insert(v.clone());
                    }
                } else if exact_u32(l) == Some(0) {
                    if let Expr::Ident(v) = r.as_ref() {
                        self.nonzero.insert(v.clone());
                    }
                }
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
            Expr::Binary(BinOp::Le, l, r) => {
                if exact_u32(r) == Some(0) {
                    if let Expr::Ident(v) = l.as_ref() {
                        if self.nonneg_u32.contains(v) {
                            self.nonzero.insert(v.clone());
                        }
                    }
                }
            }
            Expr::Binary(BinOp::Lt, l, r) => {
                if exact_u32(r) == Some(1) {
                    if let Expr::Ident(v) = l.as_ref() {
                        if self.nonneg_u32.contains(v) {
                            self.nonzero.insert(v.clone());
                        }
                    }
                }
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
        if let (PureKey::Const(ac), PureKey::Const(bc)) = (a, b) {
            return ac <= bc;
        }
        // 1-hop transitivity: `a <= mid && mid <= b` (including constant mid <= bc).
        for (x, mid) in &self.known_le {
            if x == a {
                if self.known_le.contains(&(mid.clone(), b.clone())) {
                    return true;
                }
                if let (PureKey::Const(mc), PureKey::Const(bc)) = (mid, b) {
                    if mc <= bc {
                        return true;
                    }
                }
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

    fn is_non_nan_expr(&self, expr: &Expr) -> bool {
        if exact_u32(expr).is_some() || exact_i32(expr).is_some() {
            return true;
        }
        if let Expr::Ident(id) = expr {
            if self.nonneg_u32.contains(id) || self.upper_bounds.contains_key(id) {
                return true;
            }
        }
        self.resolve_key(expr).is_some_and(|k| k.is_non_nan_key())
    }

    fn is_nonneg_u32_expr(&self, expr: &Expr) -> bool {
        if exact_u32(expr).is_some() {
            return true;
        }
        if let Some((_, prop)) = static_prop_access(expr) {
            if is_slice_len_prop(prop) {
                return true;
            }
        }
        match expr {
            Expr::Ident(id) => self.nonneg_u32.contains(id) || self.upper_bounds.contains_key(id),
            Expr::Binary(BinOp::UShr, _, _) => true,
            Expr::Binary(BinOp::BitAnd, l, r) => {
                exact_u32(l).is_some_and(|m| m <= i32::MAX as u32)
                    || exact_u32(r).is_some_and(|m| m <= i32::MAX as u32)
            }
            Expr::Cond(..) => match_min_cond_expr(expr)
                .is_some_and(|(a, b)| self.is_nonneg_u32_expr(a) && self.is_nonneg_u32_expr(b)),
            _ => false,
        }
    }

    fn expr_upper_bound(&self, expr: &Expr) -> Option<u32> {
        if let Some(c) = exact_u32(expr) {
            return Some(c);
        }
        if let Some((a, b)) = match_min_cond_expr(expr) {
            if self.is_nonneg_u32_expr(a) && self.is_nonneg_u32_expr(b) {
                return match (self.expr_upper_bound(a), self.expr_upper_bound(b)) {
                    (Some(x), Some(y)) => Some(x.min(y)),
                    (Some(x), None) => Some(x),
                    (None, Some(y)) => Some(y),
                    (None, None) => None,
                };
            }
        }
        match expr {
            Expr::Ident(v) => self.upper_bounds.get(v).copied(),
            Expr::Call(callee, args) if args.len() == 2 && math_member(callee) == Some("min") => {
                if self.is_nonneg_u32_expr(&args[0]) && self.is_nonneg_u32_expr(&args[1]) {
                    match (
                        self.expr_upper_bound(&args[0]),
                        self.expr_upper_bound(&args[1]),
                    ) {
                        (Some(x), Some(y)) => Some(x.min(y)),
                        (Some(x), None) => Some(x),
                        (None, Some(y)) => Some(y),
                        (None, None) => None,
                    }
                } else {
                    None
                }
            }
            Expr::Binary(BinOp::BitOr, l, r) if exact_i32(r) == Some(0) => {
                self.expr_upper_bound(l).filter(|&u| u <= i32::MAX as u32)
            }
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
                            .is_some_and(|(a, b, neg)| !neg && self.is_lt_proven(a, b))
                }
                Expr::Binary(BinOp::Lt, l, r) => self.is_lt_expr_proven(l, r),
                Expr::Binary(BinOp::Gt, l, r) => self.is_lt_expr_proven(r, l),
                _ => false,
            },
            _ => false,
        }
    }
}

fn match_min_cond_expr(expr: &Expr) -> Option<(&Expr, &Expr)> {
    let Expr::Cond(cond, t, e) = expr else {
        return None;
    };
    if expr_has_side_effect(t) || expr_has_side_effect(e) {
        return None;
    }
    match cond.as_ref() {
        Expr::Binary(BinOp::Lt | BinOp::Le, l, r)
            if l.as_ref() == t.as_ref() && r.as_ref() == e.as_ref() =>
        {
            Some((l.as_ref(), r.as_ref()))
        }
        Expr::Binary(BinOp::Gt | BinOp::Ge, l, r)
            if l.as_ref() == e.as_ref() && r.as_ref() == t.as_ref() =>
        {
            Some((l.as_ref(), r.as_ref()))
        }
        _ => None,
    }
}

/// Returns `true` if `expr` is clamped `>= 0` whenever non-NaN (e.g.
/// `d > 4294967295 ? 4294967295 : d < 0 ? 0 : d`, `d < 0 ? 0 : d`, `Math.max(0, d)`).
fn match_clamp_ge_zero(expr: &Expr) -> bool {
    match expr {
        Expr::Cond(cond, t, e) => {
            if let Expr::Binary(BinOp::Gt | BinOp::Ge, _, hi) = cond.as_ref() {
                if exact_u32(t).is_some() && exact_u32(hi).is_some() {
                    return match_clamp_ge_zero(e);
                }
            }
            match cond.as_ref() {
                Expr::Binary(BinOp::Lt | BinOp::Le, x, c)
                    if exact_u32(c).is_some()
                        && exact_u32(t) == exact_u32(c)
                        && e.as_ref() == x.as_ref() =>
                {
                    true
                }
                Expr::Binary(BinOp::Gt | BinOp::Ge, x, c)
                    if exact_u32(c).is_some()
                        && exact_u32(e) == exact_u32(c)
                        && t.as_ref() == x.as_ref() =>
                {
                    true
                }
                Expr::Binary(BinOp::Gt | BinOp::Ge, c, x)
                    if exact_u32(c).is_some()
                        && exact_u32(t) == exact_u32(c)
                        && e.as_ref() == x.as_ref() =>
                {
                    true
                }
                Expr::Binary(BinOp::Lt | BinOp::Le, c, x)
                    if exact_u32(c).is_some()
                        && exact_u32(e) == exact_u32(c)
                        && t.as_ref() == x.as_ref() =>
                {
                    true
                }
                _ => false,
            }
        }
        Expr::Call(callee, args) if args.len() == 2 && math_member(callee) == Some("max") => {
            exact_u32(&args[0]).is_some() || exact_u32(&args[1]).is_some()
        }
        _ => false,
    }
}

fn collect_math_min_upper_keys(expr: &Expr, env: &GuardEnv) -> Vec<PureKey> {
    let mut keys = Vec::new();
    let push_operand = |a: &Expr, keys: &mut Vec<PureKey>| {
        if let Some(k) = env.resolve_key(a) {
            if !keys.contains(&k) {
                keys.push(k);
            }
        }
        if let Some(rk) = env.resolve_raw_key(a) {
            if !keys.contains(&rk) {
                keys.push(rk);
            }
        }
    };
    if let Expr::Call(callee, args) = expr {
        if args.len() == 2 && math_member(callee) == Some("min") {
            for a in args {
                push_operand(a, &mut keys);
            }
            return keys;
        }
    }
    if let Some((a, b)) = match_min_cond_expr(expr) {
        if env.is_non_nan_expr(a) {
            push_operand(a, &mut keys);
        }
        if env.is_non_nan_expr(b) {
            push_operand(b, &mut keys);
        }
    }
    keys
}

fn seed_guard_env_params(stmts: &[Stmt], env: &mut GuardEnv) {
    let u32_int_params =
        super::super::function::with_current_lowering_facts(|f| f.u32_int_params.clone());
    env.nonneg_u32.extend(u32_int_params);

    let mut declared = HashSet::new();
    for s in stmts {
        match s {
            Stmt::Let(n, _) | Stmt::Const(n, _) => {
                declared.insert(n.clone());
            }
            Stmt::Lets(decls) => {
                for (n, _) in decls {
                    declared.insert(n.clone());
                }
            }
            _ => {}
        }
    }
    for s in stmts {
        jsast::visit_idents(s, &mut |id| {
            if id.ends_with("$len") && !declared.contains(id) {
                env.nonneg_u32.insert(id.to_owned());
            }
        });
    }
}

fn stmts_have_if(stmts: &[Stmt]) -> bool {
    any_local_stmt(stmts, |s| matches!(s, Stmt::If(..)))
}

pub(in super::super) fn eliminate_dominated_guards(stmts: &mut Vec<Stmt>) {
    if stmts_have_mutating_nested_fn(stmts) {
        return;
    }
    fold_fresh_array_const_reads(stmts);
    elide_dead_sfp_len_reads(stmts);
    fold_fresh_object_field_reads(stmts);
    if stmts_have_if(stmts) {
        let mut env = GuardEnv::default();
        seed_guard_env_params(stmts, &mut env);
        elim_guards_in_block(stmts, &mut env);
    }
    scalarize_const_indexed_local_arrays(stmts);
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
    let mut alias_edges: Vec<(String, String)> = Vec::new();
    let mut disqualified: HashSet<String> = HashSet::new();
    // Arrays whose element reads escape as bare objects (`arr[k]` not immediately followed by
    // `.prop`): cloning an `Expr::Object` element at multiple/escaping sites would break JS
    // object identity (`ptr::eq(&a[1], &a[1])`), so `Expr::Object` elements may only fold when
    // every read is a direct property projection (`arr[k].field`, e.g. `sha512` `[{hi, lo}]`).
    let mut bare_elem_read: HashSet<String> = HashSet::new();

    fn is_pure_scalar_expr(e: &Expr) -> bool {
        matches!(
            e,
            Expr::Ident(_) | Expr::Num(_) | Expr::RawNum(_) | Expr::Bool(_) | Expr::Null
        )
    }

    fn is_pure_elem_expr(e: &Expr) -> bool {
        if is_pure_scalar_expr(e) {
            return true;
        }
        matches!(
            e,
            Expr::Object(fields)
                if fields.len() <= 8 && fields.iter().all(|(_, v)| is_pure_scalar_expr(v))
        )
    }

    struct UseScan<'a> {
        local_names: &'a HashSet<String>,
        def_counts: &'a mut HashMap<String, usize>,
        array_defs: &'a mut HashMap<String, Vec<Expr>>,
        alias_edges: &'a mut Vec<(String, String)>,
        disqualified: &'a mut HashSet<String>,
        bare_elem_read: &'a mut HashSet<String>,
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
                    self.alias_edges.push((dst.to_owned(), src.clone()));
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
                Expr::Member(base, _) => {
                    if let Expr::Index(arr_expr, idx) = base.as_ref() {
                        if let Expr::Ident(arr) = arr_expr.as_ref() {
                            if exact_u32(idx).is_none() {
                                self.disqualified.insert(arr.clone());
                            }
                            self.visit_expr(idx);
                            return;
                        }
                    }
                    jsast::walk_expr(self, expr);
                }
                Expr::Index(base, idx) => {
                    if let Expr::Ident(arr) = base.as_ref() {
                        if exact_u32(idx).is_none() {
                            self.disqualified.insert(arr.clone());
                        } else {
                            self.bare_elem_read.insert(arr.clone());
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
                    } else if let Expr::Member(base, _) = lhs.as_ref() {
                        if let Expr::Index(arr_expr, _) = base.as_ref() {
                            if let Expr::Ident(arr) = arr_expr.as_ref() {
                                // Mutating a field of an object element (`arr[k].f = ...`) must
                                // not fold/clone the object literal.
                                self.disqualified.insert(arr.clone());
                            }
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
                    if let Expr::Member(base, _) = lhs.as_ref() {
                        if let Expr::Index(arr_expr, _) = base.as_ref() {
                            if let Expr::Ident(arr) = arr_expr.as_ref() {
                                self.disqualified.insert(arr.clone());
                            }
                        }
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
        bare_elem_read: &mut bare_elem_read,
    }
    .visit_stmts(stmts);

    // Every candidate array or alias must be assigned at most once and never disqualified.
    for (id, count) in &def_counts {
        if *count > 1 {
            disqualified.insert(id.clone());
        }
    }
    // Propagate `bare_elem_read` across alias chains and disqualify any array containing
    // `Expr::Object` elements whose elements are read bare (outside `.field`).
    loop {
        let mut changed = false;
        for (dst, src) in &alias_edges {
            if bare_elem_read.contains(dst) && bare_elem_read.insert(src.clone()) {
                changed = true;
            }
            if bare_elem_read.contains(src) && bare_elem_read.insert(dst.clone()) {
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    for (root, items) in &array_defs {
        if bare_elem_read.contains(root) && items.iter().any(|e| matches!(e, Expr::Object(_))) {
            disqualified.insert(root.clone());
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
                        let mut inner_act = active.clone();
                        self.process_stmts(std::slice::from_mut(inner.as_mut()), &mut inner_act);
                        let mut w = HashSet::new();
                        collect_written_idents_stmts_with(
                            std::slice::from_ref(inner.as_ref()),
                            &mut w,
                            WriteScanMode::ALL,
                        );
                        for id in w {
                            self.invalidate_written(&id, active);
                        }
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

/// Eliminates dead `__rt.sfp(ptr, len)` allocations when the resulting fat slice local `s` never
/// escapes and is ONLY read for `s.$l` (e.g. after `elide_dead_vec_self_slice_clones` rewrites
/// `v = v[start..].to_vec()` into `v.buf.copyWithin(0, start, v.len); v.len = s.$l;`).
/// Sound whenever `ptr` is guaranteed to be a plain slice object without `$s` (so `$rt_sfp`
/// cannot throw and always produces `.$l === len`) and `len` is pure and unmodified before each
/// `s.$l` read.
#[allow(
    clippy::too_many_lines,
    reason = "single-pass dead __rt.sfp.$l discovery, substitution, and pruning"
)]
fn elide_dead_sfp_len_reads(stmts: &mut Vec<Stmt>) {
    use rcgjs_object::jsast::VisitMut;

    fn match_rt_sfp_call(expr: &Expr) -> Option<(&Expr, &Expr)> {
        let Expr::Call(callee, args) = expr else {
            return None;
        };
        if args.len() != 2 {
            return None;
        }
        let Expr::Member(obj, prop) = callee.as_ref() else {
            return None;
        };
        if matches!(obj.as_ref(), Expr::Ident(id) if id == "__rt") && prop == "sfp" {
            Some((&args[0], &args[1]))
        } else {
            None
        }
    }

    fn is_pure_scalar_len_expr(e: &Expr) -> bool {
        match e {
            Expr::Ident(_) | Expr::Num(_) | Expr::RawNum(_) => true,
            Expr::Unary(UnOp::Neg | UnOp::BitNot, inner) => is_pure_scalar_len_expr(inner),
            Expr::Binary(
                BinOp::Add
                | BinOp::Sub
                | BinOp::Mul
                | BinOp::BitAnd
                | BinOp::BitOr
                | BinOp::BitXor
                | BinOp::Shl
                | BinOp::Shr
                | BinOp::UShr,
                l,
                r,
            ) => is_pure_scalar_len_expr(l) && is_pure_scalar_len_expr(r),
            _ => false,
        }
    }

    fn is_pure_non_s_ptr(e: &Expr, non_s_obj_locals: &HashSet<String>) -> bool {
        match e {
            Expr::Object(fields) => {
                !fields.iter().any(|(k, _)| k == "$s")
                    && fields
                        .iter()
                        .all(|(_, v)| !expr_has_side_effect(v) && !expr_has_non_panic_call(v))
            }
            Expr::Ident(id) => non_s_obj_locals.contains(id),
            Expr::Cond(c, t, f) => {
                !expr_has_side_effect(c)
                    && !expr_has_non_panic_call(c)
                    && is_pure_non_s_ptr(t, non_s_obj_locals)
                    && is_pure_non_s_ptr(f, non_s_obj_locals)
            }
            _ => false,
        }
    }

    let mut has_sfp = false;
    let mut has_raw = false;
    struct Quick<'a>(&'a mut bool, &'a mut bool);
    impl Visit for Quick<'_> {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            if !matches!(stmt, Stmt::FunctionDecl { .. }) {
                jsast::walk_stmt(self, stmt);
            }
        }
        fn visit_expr(&mut self, expr: &Expr) {
            match expr {
                Expr::Arrow(..) => {}
                Expr::Raw(_) => *self.1 = true,
                _ => {
                    if match_rt_sfp_call(expr).is_some() {
                        *self.0 = true;
                    }
                    jsast::walk_expr(self, expr);
                }
            }
        }
    }
    Quick(&mut has_sfp, &mut has_raw).visit_stmts(stmts);
    if !has_sfp || has_raw {
        return;
    }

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

    // Pass 1: find locals whose ONLY assignments are plain object literals without `$s`.
    let mut obj_written: HashSet<String> = HashSet::new();
    let mut non_obj_written: HashSet<String> = HashSet::new();
    struct ObjDefScan<'a> {
        local_names: &'a HashSet<String>,
        obj_written: &'a mut HashSet<String>,
        non_obj_written: &'a mut HashSet<String>,
    }
    impl ObjDefScan<'_> {
        fn check_def(&mut self, dst: &str, rhs: &Expr) {
            if self.local_names.contains(dst)
                && matches!(rhs, Expr::Object(fields) if !fields.iter().any(|(k, _)| k == "$s"))
            {
                self.obj_written.insert(dst.to_owned());
            } else {
                self.non_obj_written.insert(dst.to_owned());
            }
        }
    }
    impl Visit for ObjDefScan<'_> {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            match stmt {
                Stmt::FunctionDecl { .. } => {}
                Stmt::Let(n, Some(rhs)) | Stmt::Const(n, rhs) => {
                    self.check_def(n, rhs);
                    self.visit_expr(rhs);
                }
                Stmt::Lets(decls) => {
                    for (n, init) in decls {
                        if let Some(rhs) = init {
                            self.check_def(n, rhs);
                            self.visit_expr(rhs);
                        }
                    }
                }
                _ => jsast::walk_stmt(self, stmt),
            }
        }
        fn visit_expr(&mut self, expr: &Expr) {
            match expr {
                Expr::Arrow(..) => {}
                Expr::Assign(lhs, rhs) => {
                    if let Expr::Ident(dst) = lhs.as_ref() {
                        self.check_def(dst, rhs);
                    }
                    jsast::walk_expr(self, expr);
                }
                Expr::CompoundAssign(_, lhs, _) => {
                    if let Expr::Ident(dst) = lhs.as_ref() {
                        self.non_obj_written.insert(dst.clone());
                    }
                    jsast::walk_expr(self, expr);
                }
                _ => jsast::walk_expr(self, expr),
            }
        }
    }
    ObjDefScan {
        local_names: &local_names,
        obj_written: &mut obj_written,
        non_obj_written: &mut non_obj_written,
    }
    .visit_stmts(stmts);
    let non_s_obj_locals: HashSet<String> = obj_written
        .into_iter()
        .filter(|id| !non_obj_written.contains(id))
        .collect();

    // Pass 2: find locals whose ONLY writes are `s = __rt.sfp(pure_non_s_ptr, pure_len)` and
    // whose ONLY reads are `s.$l`.
    let mut sfp_cands: HashSet<String> = HashSet::new();
    let mut disqualified: HashSet<String> = HashSet::new();
    struct SfpScan<'a> {
        local_names: &'a HashSet<String>,
        non_s_obj_locals: &'a HashSet<String>,
        sfp_cands: &'a mut HashSet<String>,
        disqualified: &'a mut HashSet<String>,
    }
    impl SfpScan<'_> {
        fn disqualify_all_stmts(&mut self, stmts: &[Stmt]) {
            for s in stmts {
                jsast::visit_idents(s, &mut |id| {
                    self.disqualified.insert(id.to_owned());
                });
            }
        }
        fn check_binding(&mut self, dst: &str, rhs: &Expr) -> bool {
            if self.local_names.contains(dst) {
                if let Some((ptr, len_e)) = match_rt_sfp_call(rhs) {
                    if is_pure_non_s_ptr(ptr, self.non_s_obj_locals)
                        && is_pure_scalar_len_expr(len_e)
                        && !expr_reads_ident(len_e, dst)
                    {
                        self.sfp_cands.insert(dst.to_owned());
                        self.visit_expr(ptr);
                        self.visit_expr(len_e);
                        return true;
                    }
                }
            }
            false
        }
    }
    impl Visit for SfpScan<'_> {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            match stmt {
                Stmt::FunctionDecl { body, .. } => self.disqualify_all_stmts(body),
                Stmt::ExprStmt(Expr::Assign(lhs, rhs)) => {
                    if let Expr::Ident(dst) = lhs.as_ref() {
                        if self.check_binding(dst, rhs) {
                            return;
                        }
                        self.disqualified.insert(dst.clone());
                        self.visit_expr(rhs);
                        return;
                    }
                    self.visit_expr(lhs);
                    self.visit_expr(rhs);
                }
                Stmt::Let(n, Some(rhs)) | Stmt::Const(n, rhs) => {
                    if self.check_binding(n, rhs) {
                        return;
                    }
                    self.disqualified.insert(n.clone());
                    self.visit_expr(rhs);
                }
                _ => jsast::walk_stmt(self, stmt),
            }
        }
        fn visit_expr(&mut self, expr: &Expr) {
            match expr {
                Expr::Arrow(_, body) => match body {
                    rcgjs_object::jsast::ArrowBody::Expr(e) => {
                        struct All<'a>(&'a mut HashSet<String>);
                        impl Visit for All<'_> {
                            fn visit_expr(&mut self, ex: &Expr) {
                                if let Expr::Ident(id) = ex {
                                    self.0.insert(id.clone());
                                }
                                jsast::walk_expr(self, ex);
                            }
                        }
                        All(self.disqualified).visit_expr(e);
                    }
                    rcgjs_object::jsast::ArrowBody::Block(bs) => self.disqualify_all_stmts(bs),
                },
                Expr::Member(base, prop) if prop == rcgjs_object::ptr::LEN => {
                    if matches!(base.as_ref(), Expr::Ident(_)) {
                        return;
                    }
                    jsast::walk_expr(self, expr);
                }
                Expr::Ident(id) => {
                    self.disqualified.insert(id.clone());
                }
                _ => jsast::walk_expr(self, expr),
            }
        }
    }
    SfpScan {
        local_names: &local_names,
        non_s_obj_locals: &non_s_obj_locals,
        sfp_cands: &mut sfp_cands,
        disqualified: &mut disqualified,
    }
    .visit_stmts(stmts);
    sfp_cands.retain(|id| !disqualified.contains(id));
    if sfp_cands.is_empty() {
        return;
    }

    let mut folded: HashSet<String> = HashSet::new();
    let mut failed: HashSet<String> = HashSet::new();
    struct SfpSub<'a> {
        cands: &'a HashSet<String>,
        folded: &'a mut HashSet<String>,
        failed: &'a mut HashSet<String>,
    }
    impl SfpSub<'_> {
        fn invalidate_id(&self, id: &str, active: &mut HashMap<String, Expr>) {
            active.remove(id);
            active.retain(|_, len_e| !expr_reads_ident(len_e, id));
        }
        fn rewrite_expr(&mut self, expr: &mut Expr, active: &HashMap<String, Expr>) {
            match expr {
                Expr::Arrow(..) => {}
                Expr::Member(base, prop) if prop == rcgjs_object::ptr::LEN => {
                    if let Expr::Ident(obj) = base.as_ref() {
                        if self.cands.contains(obj) {
                            if let Some(len_e) = active.get(obj) {
                                let repl = len_e.clone();
                                let obj_name = obj.clone();
                                *expr = repl;
                                self.folded.insert(obj_name);
                                return;
                            }
                            self.failed.insert(obj.clone());
                            return;
                        }
                    }
                    self.rewrite_expr(base, active);
                }
                _ => {
                    struct W<'a, 'b>(&'a mut SfpSub<'b>, &'a HashMap<String, Expr>);
                    impl VisitMut for W<'_, '_> {
                        fn visit_expr_mut(&mut self, e: &mut Expr) {
                            self.0.rewrite_expr(e, self.1);
                        }
                    }
                    jsast::walk_expr_mut(&mut W(self, active), expr);
                }
            }
        }
        fn process_stmts(&mut self, stmts: &mut [Stmt], active: &mut HashMap<String, Expr>) {
            for stmt in stmts.iter_mut() {
                match stmt {
                    Stmt::FunctionDecl { .. } => {}
                    Stmt::ExprStmt(Expr::Assign(lhs, rhs)) => {
                        if let Expr::Ident(dst) = lhs.as_ref() {
                            if self.cands.contains(dst) {
                                if let Some((_, len_e)) = match_rt_sfp_call(rhs) {
                                    let len_val = len_e.clone();
                                    let dst_name = dst.clone();
                                    self.invalidate_id(&dst_name, active);
                                    active.insert(dst_name, len_val);
                                    continue;
                                }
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
                            self.invalidate_id(&id, active);
                        }
                    }
                    Stmt::Let(n, Some(rhs)) | Stmt::Const(n, rhs) => {
                        if self.cands.contains(n) {
                            if let Some((_, len_e)) = match_rt_sfp_call(rhs) {
                                let len_val = len_e.clone();
                                let dst_name = n.clone();
                                self.invalidate_id(&dst_name, active);
                                active.insert(dst_name, len_val);
                                continue;
                            }
                        }
                        self.rewrite_expr(rhs, active);
                        let mut w = HashSet::new();
                        collect_written_idents_expr(rhs, &mut w);
                        w.insert(n.clone());
                        for id in w {
                            self.invalidate_id(&id, active);
                        }
                    }
                    Stmt::If(c, tb, eb) => {
                        self.rewrite_expr(c, active);
                        let mut w = HashSet::new();
                        collect_written_idents_expr(c, &mut w);
                        for id in &w {
                            self.invalidate_id(id, active);
                        }
                        let mut ta = active.clone();
                        self.process_stmts(tb, &mut ta);
                        collect_written_idents_stmts_with(tb, &mut w, WriteScanMode::NON_DIVERGING);
                        if let Some(e) = eb {
                            let mut ea = active.clone();
                            self.process_stmts(e, &mut ea);
                            collect_written_idents_stmts_with(
                                e,
                                &mut w,
                                WriteScanMode::NON_DIVERGING,
                            );
                        }
                        for id in w {
                            self.invalidate_id(&id, active);
                        }
                    }
                    Stmt::Block(b) => self.process_stmts(b, active),
                    Stmt::Labeled(_, inner) => {
                        let mut inner_act = active.clone();
                        self.process_stmts(std::slice::from_mut(inner.as_mut()), &mut inner_act);
                        let mut w = HashSet::new();
                        collect_written_idents_stmts_with(
                            std::slice::from_ref(inner.as_ref()),
                            &mut w,
                            WriteScanMode::ALL,
                        );
                        for id in w {
                            self.invalidate_id(&id, active);
                        }
                    }
                    Stmt::LoopForever(_, b) => {
                        let mut w = HashSet::new();
                        collect_written_idents_stmts_with(b, &mut w, WriteScanMode::ALL);
                        for id in &w {
                            self.invalidate_id(id, active);
                        }
                        let mut la = active.clone();
                        self.process_stmts(b, &mut la);
                    }
                    Stmt::While(c, b) => {
                        let mut w = HashSet::new();
                        collect_written_idents_expr(c, &mut w);
                        collect_written_idents_stmts_with(b, &mut w, WriteScanMode::ALL);
                        for id in &w {
                            self.invalidate_id(id, active);
                        }
                        self.rewrite_expr(c, active);
                        let mut la = active.clone();
                        self.process_stmts(b, &mut la);
                    }
                    other => {
                        let mut w = HashSet::new();
                        collect_written_idents_stmts_with(
                            std::slice::from_ref(other),
                            &mut w,
                            WriteScanMode::ALL,
                        );
                        for id in &w {
                            self.invalidate_id(id, active);
                        }
                        struct Fb<'a, 'b>(&'a mut SfpSub<'b>, &'a HashMap<String, Expr>);
                        impl VisitMut for Fb<'_, '_> {
                            fn visit_stmt_mut(&mut self, s: &mut Stmt) {
                                if !matches!(s, Stmt::FunctionDecl { .. }) {
                                    jsast::walk_stmt_mut(self, s);
                                }
                            }
                            fn visit_expr_mut(&mut self, e: &mut Expr) {
                                self.0.rewrite_expr(e, self.1);
                            }
                        }
                        Fb(self, active).visit_stmt_mut(other);
                    }
                }
            }
        }
    }
    let mut active = HashMap::new();
    SfpSub {
        cands: &sfp_cands,
        folded: &mut folded,
        failed: &mut failed,
    }
    .process_stmts(stmts, &mut active);

    let dead: HashSet<String> = folded
        .into_iter()
        .filter(|id| !failed.contains(id))
        .collect();
    if dead.is_empty() {
        return;
    }
    fn prune_sfp_defs(stmts: &mut Vec<Stmt>, dead: &HashSet<String>) {
        stmts.retain_mut(|stmt| match stmt {
            Stmt::ExprStmt(Expr::Assign(lhs, _))
                if matches!(lhs.as_ref(), Expr::Ident(id) if dead.contains(id)) =>
            {
                false
            }
            Stmt::Let(n, Some(_)) | Stmt::Const(n, _) if dead.contains(n) => false,
            Stmt::If(_, a, b) => {
                prune_sfp_defs(a, dead);
                if let Some(eb) = b {
                    prune_sfp_defs(eb, dead);
                }
                true
            }
            Stmt::Block(b) | Stmt::LoopForever(_, b) | Stmt::While(_, b) => {
                prune_sfp_defs(b, dead);
                true
            }
            Stmt::Labeled(_, inner) => {
                if let Stmt::Block(b) | Stmt::LoopForever(_, b) | Stmt::While(_, b) = inner.as_mut()
                {
                    prune_sfp_defs(b, dead);
                }
                true
            }
            Stmt::Switch(_, cases) => {
                for c in cases {
                    prune_sfp_defs(&mut c.body, dead);
                }
                true
            }
            _ => true,
        });
    }
    prune_sfp_defs(stmts, &dead);
}

/// Folds straight-line field reads from non-escaping fresh object literals (`v = { hi: a, lo: a$1 };
/// x = v.hi; y = v.lo;` -> `x = a; y = a$1;`, and `{ $b: vec.buf, $o: 0, $l: vec.len }`) and
/// deletes the dead object allocations. Works even when `v` is reassigned across multiple unrolled
/// iterations or inside loops (e.g. `compress512`'s unrolled 8-way epilogue, `big-js/div`,
/// `big-js/normalize`, `big-js/parse`).
#[allow(
    clippy::too_many_lines,
    reason = "single-pass non-escaping fresh object literal discovery, member folding, and dead-def pruning"
)]
fn fold_fresh_object_field_reads(stmts: &mut Vec<Stmt>) {
    use rcgjs_object::jsast::VisitMut;

    fn is_pure_field_val(e: &Expr) -> bool {
        matches!(
            e,
            Expr::Ident(_) | Expr::Num(_) | Expr::RawNum(_) | Expr::Bool(_) | Expr::Null
        ) || matches!(e, Expr::Member(base, _) if matches!(base.as_ref(), Expr::Ident(_)))
    }

    fn fields_have_member(fields: &[(String, Expr)]) -> bool {
        fields.iter().any(|(_, v)| matches!(v, Expr::Member(..)))
    }

    fn fields_mention_prop(fields: &[(String, Expr)], props: &HashSet<String>) -> bool {
        fields
            .iter()
            .any(|(_, v)| matches!(v, Expr::Member(_, p) if props.contains(p)))
    }

    let mut has_obj_lit = false;
    let mut has_raw = false;
    struct Quick<'a>(&'a mut bool, &'a mut bool);
    impl Visit for Quick<'_> {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            if !matches!(stmt, Stmt::FunctionDecl { .. }) {
                jsast::walk_stmt(self, stmt);
            }
        }
        fn visit_expr(&mut self, expr: &Expr) {
            match expr {
                Expr::Arrow(..) => {}
                Expr::Object(fields)
                    if !fields.is_empty()
                        && fields.len() <= 8
                        && fields.iter().all(|(_, v)| is_pure_field_val(v)) =>
                {
                    *self.0 = true;
                    jsast::walk_expr(self, expr);
                }
                Expr::Raw(_) => *self.1 = true,
                _ => jsast::walk_expr(self, expr),
            }
        }
    }
    Quick(&mut has_obj_lit, &mut has_raw).visit_stmts(stmts);
    if !has_obj_lit || has_raw {
        return;
    }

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

    let mut obj_cands: HashSet<String> = HashSet::new();
    let mut disqualified: HashSet<String> = HashSet::new();
    let mut def_member_bases: HashMap<String, HashSet<String>> = HashMap::new();
    struct Scan<'a> {
        local_names: &'a HashSet<String>,
        obj_cands: &'a mut HashSet<String>,
        disqualified: &'a mut HashSet<String>,
        def_member_bases: &'a mut HashMap<String, HashSet<String>>,
    }
    impl Scan<'_> {
        fn record_def_bases(&mut self, dst: &str, fields: &[(String, Expr)]) {
            for (_, v) in fields {
                if let Expr::Member(base, _) = v {
                    if let Expr::Ident(b) = base.as_ref() {
                        self.def_member_bases
                            .entry(dst.to_owned())
                            .or_default()
                            .insert(b.clone());
                    }
                }
            }
        }
        fn disqualify_all_stmts(&mut self, stmts: &[Stmt]) {
            for s in stmts {
                jsast::visit_idents(s, &mut |id| {
                    self.disqualified.insert(id.to_owned());
                });
            }
        }
        fn visit_assign_discarded(&mut self, expr: &Expr) {
            match expr {
                Expr::Seq(items) => {
                    for it in items {
                        self.visit_assign_discarded(it);
                    }
                }
                Expr::Assign(lhs, rhs) => {
                    if let Expr::Ident(dst) = lhs.as_ref() {
                        if let Expr::Object(fields) = rhs.as_ref() {
                            if !fields.is_empty()
                                && fields.len() <= 8
                                && fields.iter().all(|(_, v)| is_pure_field_val(v))
                                && self.local_names.contains(dst)
                            {
                                self.obj_cands.insert(dst.clone());
                                self.record_def_bases(dst, fields);
                                for (_, v) in fields {
                                    self.visit_expr(v);
                                }
                                return;
                            }
                        }
                        self.disqualified.insert(dst.clone());
                        self.visit_expr(rhs);
                        return;
                    }
                    if let Expr::Member(base, _) = lhs.as_ref() {
                        if let Expr::Ident(obj) = base.as_ref() {
                            self.disqualified.insert(obj.clone());
                        }
                    }
                    self.visit_expr(lhs);
                    self.visit_expr(rhs);
                }
                other => self.visit_expr(other),
            }
        }
    }
    impl Visit for Scan<'_> {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            match stmt {
                Stmt::FunctionDecl { body, .. } => self.disqualify_all_stmts(body),
                Stmt::ExprStmt(e) => self.visit_assign_discarded(e),
                Stmt::Let(n, Some(rhs)) | Stmt::Const(n, rhs) => {
                    if let Expr::Object(fields) = rhs {
                        if !fields.is_empty()
                            && fields.len() <= 8
                            && fields.iter().all(|(_, v)| is_pure_field_val(v))
                            && self.local_names.contains(n)
                        {
                            self.obj_cands.insert(n.clone());
                            self.record_def_bases(n, fields);
                            for (_, v) in fields {
                                self.visit_expr(v);
                            }
                            return;
                        }
                    }
                    self.disqualified.insert(n.clone());
                    self.visit_expr(rhs);
                }
                _ => jsast::walk_stmt(self, stmt),
            }
        }
        fn visit_expr(&mut self, expr: &Expr) {
            match expr {
                Expr::Arrow(_, body) => match body {
                    rcgjs_object::jsast::ArrowBody::Expr(e) => {
                        struct All<'a>(&'a mut HashSet<String>);
                        impl Visit for All<'_> {
                            fn visit_expr(&mut self, ex: &Expr) {
                                if let Expr::Ident(id) = ex {
                                    self.0.insert(id.clone());
                                }
                                jsast::walk_expr(self, ex);
                            }
                        }
                        All(self.disqualified).visit_expr(e);
                    }
                    rcgjs_object::jsast::ArrowBody::Block(bs) => self.disqualify_all_stmts(bs),
                },
                Expr::Member(base, _) => {
                    if matches!(base.as_ref(), Expr::Ident(_)) {
                        // Plain member read `v.prop` is allowed for object candidates.
                        return;
                    }
                    jsast::walk_expr(self, expr);
                }
                Expr::Assign(lhs, rhs) | Expr::CompoundAssign(_, lhs, rhs) => {
                    if let Expr::Ident(dst) = lhs.as_ref() {
                        self.disqualified.insert(dst.clone());
                    } else if let Expr::Member(base, _) = lhs.as_ref() {
                        if let Expr::Ident(obj) = base.as_ref() {
                            self.disqualified.insert(obj.clone());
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
    Scan {
        local_names: &local_names,
        obj_cands: &mut obj_cands,
        disqualified: &mut disqualified,
        def_member_bases: &mut def_member_bases,
    }
    .visit_stmts(stmts);

    obj_cands.retain(|id| !disqualified.contains(id));
    if obj_cands.is_empty() {
        return;
    }

    let mut folded: HashSet<String> = HashSet::new();
    let mut failed: HashSet<String> = HashSet::new();
    let mut used_member_bases: HashMap<String, HashSet<String>> = HashMap::new();
    struct ObjSub<'a> {
        cands: &'a HashSet<String>,
        folded: &'a mut HashSet<String>,
        failed: &'a mut HashSet<String>,
        used_member_bases: &'a mut HashMap<String, HashSet<String>>,
    }
    impl ObjSub<'_> {
        fn invalidate_id(&self, id: &str, active: &mut HashMap<String, Vec<(String, Expr)>>) {
            active.remove(id);
            active.retain(|_, fields| !fields.iter().any(|(_, v)| expr_reads_ident(v, id)));
        }
        fn invalidate_members(&self, active: &mut HashMap<String, Vec<(String, Expr)>>) {
            active.retain(|_, fields| !fields_have_member(fields));
        }
        fn invalidate_props(
            &self,
            props: &HashSet<String>,
            active: &mut HashMap<String, Vec<(String, Expr)>>,
        ) {
            if !props.is_empty() {
                active.retain(|_, fields| !fields_mention_prop(fields, props));
            }
        }
        fn rewrite_expr(&mut self, expr: &mut Expr, active: &HashMap<String, Vec<(String, Expr)>>) {
            match expr {
                Expr::Arrow(..) => {}
                Expr::Member(base, prop) => {
                    if let Expr::Ident(obj) = base.as_ref() {
                        if self.cands.contains(obj) {
                            if let Some(fields) = active.get(obj) {
                                if let Some((_, val)) = fields.iter().rev().find(|(k, _)| k == prop)
                                {
                                    let repl = val.clone();
                                    let obj_name = obj.clone();
                                    if let Expr::Member(mb, _) = &repl {
                                        if let Expr::Ident(b) = mb.as_ref() {
                                            self.used_member_bases
                                                .entry(obj_name.clone())
                                                .or_default()
                                                .insert(b.clone());
                                        }
                                    }
                                    *expr = repl;
                                    self.folded.insert(obj_name);
                                    return;
                                }
                            }
                            self.failed.insert(obj.clone());
                            return;
                        }
                    }
                    self.rewrite_expr(base, active);
                }
                _ => {
                    struct W<'a, 'b>(&'a mut ObjSub<'b>, &'a HashMap<String, Vec<(String, Expr)>>);
                    impl VisitMut for W<'_, '_> {
                        fn visit_expr_mut(&mut self, e: &mut Expr) {
                            self.0.rewrite_expr(e, self.1);
                        }
                    }
                    jsast::walk_expr_mut(&mut W(self, active), expr);
                }
            }
        }
        fn process_stmts(
            &mut self,
            stmts: &mut [Stmt],
            active: &mut HashMap<String, Vec<(String, Expr)>>,
        ) {
            for stmt in stmts.iter_mut() {
                match stmt {
                    Stmt::FunctionDecl { .. } => {}
                    Stmt::ExprStmt(Expr::Assign(lhs, rhs)) => {
                        if let Expr::Ident(dst) = lhs.as_ref() {
                            if self.cands.contains(dst) {
                                if let Expr::Object(fields) = rhs.as_mut() {
                                    for (_, v) in fields.iter_mut() {
                                        self.rewrite_expr(v, active);
                                    }
                                    active.insert(dst.clone(), fields.clone());
                                    continue;
                                }
                            }
                        }
                        self.rewrite_expr(rhs, active);
                        if expr_has_non_panic_call(rhs) || expr_has_non_panic_call(lhs) {
                            self.invalidate_members(active);
                        }
                        let mut prop_w = HashSet::new();
                        collect_any_prop_name_writes_expr(rhs, &mut prop_w);
                        let mut w = HashSet::new();
                        collect_written_idents_expr(rhs, &mut w);
                        if let Expr::Ident(dst) = lhs.as_ref() {
                            w.insert(dst.clone());
                        } else {
                            self.rewrite_expr(lhs, active);
                            collect_written_idents_expr(lhs, &mut w);
                            if let Expr::Member(_, prop) = lhs.as_ref() {
                                prop_w.insert(prop.clone());
                            }
                            collect_any_prop_name_writes_expr(lhs, &mut prop_w);
                        }
                        self.invalidate_props(&prop_w, active);
                        for id in w {
                            self.invalidate_id(&id, active);
                        }
                    }
                    Stmt::Let(n, Some(rhs)) | Stmt::Const(n, rhs) => {
                        if self.cands.contains(n) {
                            if let Expr::Object(fields) = rhs {
                                for (_, v) in fields.iter_mut() {
                                    self.rewrite_expr(v, active);
                                }
                                active.insert(n.clone(), fields.clone());
                                continue;
                            }
                        }
                        self.rewrite_expr(rhs, active);
                        if expr_has_non_panic_call(rhs) {
                            self.invalidate_members(active);
                        }
                        let mut prop_w = HashSet::new();
                        collect_any_prop_name_writes_expr(rhs, &mut prop_w);
                        self.invalidate_props(&prop_w, active);
                        let mut w = HashSet::new();
                        collect_written_idents_expr(rhs, &mut w);
                        w.insert(n.clone());
                        for id in w {
                            self.invalidate_id(&id, active);
                        }
                    }
                    Stmt::If(c, tb, eb) => {
                        self.rewrite_expr(c, active);
                        if expr_has_non_panic_call(c) {
                            self.invalidate_members(active);
                        }
                        let mut prop_w = HashSet::new();
                        collect_any_prop_name_writes_expr(c, &mut prop_w);
                        self.invalidate_props(&prop_w, active);
                        let mut w = HashSet::new();
                        collect_written_idents_expr(c, &mut w);
                        for id in &w {
                            self.invalidate_id(id, active);
                        }
                        let mut ta = active.clone();
                        self.process_stmts(tb, &mut ta);
                        collect_written_idents_stmts_with(tb, &mut w, WriteScanMode::NON_DIVERGING);
                        let mut b_calls = stmts_have_non_panic_call(tb);
                        collect_any_prop_name_writes_stmts(tb, &mut prop_w);
                        if let Some(e) = eb {
                            let mut ea = active.clone();
                            self.process_stmts(e, &mut ea);
                            collect_written_idents_stmts_with(
                                e,
                                &mut w,
                                WriteScanMode::NON_DIVERGING,
                            );
                            b_calls |= stmts_have_non_panic_call(e);
                            collect_any_prop_name_writes_stmts(e, &mut prop_w);
                        }
                        if b_calls {
                            self.invalidate_members(active);
                        }
                        self.invalidate_props(&prop_w, active);
                        for id in w {
                            self.invalidate_id(&id, active);
                        }
                    }
                    Stmt::Block(b) => self.process_stmts(b, active),
                    Stmt::Labeled(_, inner) => {
                        let mut inner_act = active.clone();
                        self.process_stmts(std::slice::from_mut(inner.as_mut()), &mut inner_act);
                        let slice = std::slice::from_ref(inner.as_ref());
                        if stmts_have_non_panic_call(slice) {
                            self.invalidate_members(active);
                        }
                        let mut prop_w = HashSet::new();
                        collect_any_prop_name_writes_stmts(slice, &mut prop_w);
                        self.invalidate_props(&prop_w, active);
                        let mut w = HashSet::new();
                        collect_written_idents_stmts_with(slice, &mut w, WriteScanMode::ALL);
                        for id in w {
                            self.invalidate_id(&id, active);
                        }
                    }
                    Stmt::LoopForever(_, b) => {
                        if stmts_have_non_panic_call(b) {
                            self.invalidate_members(active);
                        }
                        let mut prop_w = HashSet::new();
                        collect_any_prop_name_writes_stmts(b, &mut prop_w);
                        self.invalidate_props(&prop_w, active);
                        let mut w = HashSet::new();
                        collect_written_idents_stmts_with(b, &mut w, WriteScanMode::ALL);
                        for id in &w {
                            self.invalidate_id(id, active);
                        }
                        let mut la = active.clone();
                        self.process_stmts(b, &mut la);
                    }
                    Stmt::While(c, b) => {
                        if expr_has_non_panic_call(c) || stmts_have_non_panic_call(b) {
                            self.invalidate_members(active);
                        }
                        let mut prop_w = HashSet::new();
                        collect_any_prop_name_writes_expr(c, &mut prop_w);
                        collect_any_prop_name_writes_stmts(b, &mut prop_w);
                        self.invalidate_props(&prop_w, active);
                        let mut w = HashSet::new();
                        collect_written_idents_expr(c, &mut w);
                        collect_written_idents_stmts_with(b, &mut w, WriteScanMode::ALL);
                        for id in &w {
                            self.invalidate_id(id, active);
                        }
                        self.rewrite_expr(c, active);
                        let mut la = active.clone();
                        self.process_stmts(b, &mut la);
                    }
                    other => {
                        if stmts_have_non_panic_call(std::slice::from_ref(other)) {
                            self.invalidate_members(active);
                        }
                        let mut prop_w = HashSet::new();
                        collect_any_prop_name_writes_stmts(
                            std::slice::from_ref(other),
                            &mut prop_w,
                        );
                        self.invalidate_props(&prop_w, active);
                        let mut w = HashSet::new();
                        collect_written_idents_stmts_with(
                            std::slice::from_ref(other),
                            &mut w,
                            WriteScanMode::ALL,
                        );
                        for id in &w {
                            self.invalidate_id(id, active);
                        }
                        struct Fb<'a, 'b>(
                            &'a mut ObjSub<'b>,
                            &'a HashMap<String, Vec<(String, Expr)>>,
                        );
                        impl VisitMut for Fb<'_, '_> {
                            fn visit_stmt_mut(&mut self, s: &mut Stmt) {
                                if !matches!(s, Stmt::FunctionDecl { .. }) {
                                    jsast::walk_stmt_mut(self, s);
                                }
                            }
                            fn visit_expr_mut(&mut self, e: &mut Expr) {
                                self.0.rewrite_expr(e, self.1);
                            }
                        }
                        Fb(self, active).visit_stmt_mut(other);
                    }
                }
            }
        }
    }
    let mut active = HashMap::new();
    ObjSub {
        cands: &obj_cands,
        folded: &mut folded,
        failed: &mut failed,
        used_member_bases: &mut used_member_bases,
    }
    .process_stmts(stmts, &mut active);

    let dead: HashSet<String> = folded
        .into_iter()
        .filter(|id| {
            if failed.contains(id) {
                return false;
            }
            // Only prune an object definition with `x.prop` fields if every base `x` is also
            // dereferenced via the substituted reads (preserves TypeError if `x` were null).
            match def_member_bases.get(id) {
                None => true,
                Some(req_bases) => used_member_bases
                    .get(id)
                    .is_some_and(|used| req_bases.is_subset(used)),
            }
        })
        .collect();
    if dead.is_empty() {
        return;
    }
    fn prune_obj_defs(stmts: &mut Vec<Stmt>, dead: &HashSet<String>) {
        stmts.retain_mut(|stmt| match stmt {
            Stmt::ExprStmt(Expr::Assign(lhs, _))
                if matches!(lhs.as_ref(), Expr::Ident(id) if dead.contains(id)) =>
            {
                false
            }
            Stmt::Let(n, Some(_)) | Stmt::Const(n, _) if dead.contains(n) => false,
            Stmt::If(_, a, b) => {
                prune_obj_defs(a, dead);
                if let Some(eb) = b {
                    prune_obj_defs(eb, dead);
                }
                true
            }
            Stmt::Block(b) | Stmt::LoopForever(_, b) | Stmt::While(_, b) => {
                prune_obj_defs(b, dead);
                true
            }
            Stmt::Labeled(_, inner) => {
                if let Stmt::Block(b) | Stmt::LoopForever(_, b) | Stmt::While(_, b) = inner.as_mut()
                {
                    prune_obj_defs(b, dead);
                }
                true
            }
            Stmt::Switch(_, cases) => {
                for c in cases {
                    prune_obj_defs(&mut c.body, dead);
                }
                true
            }
            _ => true,
        });
    }
    prune_obj_defs(stmts, &dead);
}

#[derive(Clone, Copy)]
enum ScalarTaKind {
    Int32,
    Uint32,
    Int16,
    Uint16,
    Int8,
    Uint8,
    Float64,
}

impl ScalarTaKind {
    fn from_ctor(name: &str) -> Option<Self> {
        match name {
            "Int32Array" => Some(Self::Int32),
            "Uint32Array" => Some(Self::Uint32),
            "Int16Array" => Some(Self::Int16),
            "Uint16Array" => Some(Self::Uint16),
            "Int8Array" => Some(Self::Int8),
            "Uint8Array" => Some(Self::Uint8),
            "Float64Array" => Some(Self::Float64),
            _ => None,
        }
    }

    fn ctor_name(self) -> &'static str {
        match self {
            Self::Int32 => "Int32Array",
            Self::Uint32 => "Uint32Array",
            Self::Int16 => "Int16Array",
            Self::Uint16 => "Uint16Array",
            Self::Int8 => "Int8Array",
            Self::Uint8 => "Uint8Array",
            Self::Float64 => "Float64Array",
        }
    }

    fn wrap_write(self, rhs: Expr) -> Expr {
        match self {
            Self::Int32 => match &rhs {
                Expr::Binary(
                    BinOp::BitOr | BinOp::BitXor | BinOp::BitAnd | BinOp::Shl | BinOp::Shr,
                    ..,
                )
                | Expr::Unary(UnOp::BitNot, _) => rhs,
                _ => jsast::i32_wrap(rhs),
            },
            Self::Uint32 => match &rhs {
                Expr::Binary(BinOp::UShr, _, r) if exact_u32(r) == Some(0) => rhs,
                _ => jsast::u32_wrap(rhs),
            },
            Self::Uint8 => jsast::binary(BinOp::BitAnd, rhs, jsast::num(255.0)),
            Self::Int8 => jsast::binary(
                BinOp::Shr,
                jsast::binary(BinOp::Shl, rhs, jsast::num(24.0)),
                jsast::num(24.0),
            ),
            Self::Uint16 => jsast::binary(BinOp::BitAnd, rhs, jsast::num(65535.0)),
            Self::Int16 => jsast::binary(
                BinOp::Shr,
                jsast::binary(BinOp::Shl, rhs, jsast::num(16.0)),
                jsast::num(16.0),
            ),
            Self::Float64 => rhs,
        }
    }
}

/// Post-unroll stack TypedArray SROA: replaces a non-escaping top-level fixed-size local
/// `arr = new (Int32|Uint32|Int16|Uint16|Int8|Uint8|Float64)Array(N)` (`1 <= N <= 16`) whose
/// every access across the entire function is a constant in-bounds index `arr[k]` (`0 <= k < N`)
/// with `N` scalar register locals (e.g. `sha3$permute`'s `columns = [0u32; 10]`).
#[allow(
    clippy::too_many_lines,
    reason = "single-pass discovery, strict constant-index escape check, and scalar rewrite"
)]
fn scalarize_const_indexed_local_arrays(stmts: &mut Vec<Stmt>) {
    use rcgjs_object::jsast::VisitMut;

    let mut all_idents: HashSet<String> = HashSet::new();
    let mut local_names: HashSet<String> = HashSet::new();
    let mut shadowed_ctors: HashSet<String> = HashSet::new();
    let mut has_raw = false;

    let mut all_written: HashSet<String> = HashSet::new();
    collect_written_idents_stmts_with(stmts, &mut all_written, WriteScanMode::ALL);
    for w in &all_written {
        if ScalarTaKind::from_ctor(w).is_some() {
            shadowed_ctors.insert(w.clone());
        }
    }

    for s in stmts.iter() {
        jsast::visit_idents(s, &mut |id| {
            all_idents.insert(id.to_owned());
        });
        match s {
            Stmt::Let(n, _) | Stmt::Const(n, _) => {
                local_names.insert(n.clone());
                if ScalarTaKind::from_ctor(n).is_some() {
                    shadowed_ctors.insert(n.clone());
                }
            }
            Stmt::Lets(decls) => {
                for (n, _) in decls {
                    local_names.insert(n.clone());
                    if ScalarTaKind::from_ctor(n).is_some() {
                        shadowed_ctors.insert(n.clone());
                    }
                }
            }
            _ => {}
        }
    }

    // Find top-level `arr = new <ScalarTa>(N)` candidates (`1 <= N <= 16`).
    let mut cands: HashMap<String, (ScalarTaKind, usize, usize)> = HashMap::new();
    for (idx, stmt) in stmts.iter().enumerate() {
        let binding = match stmt {
            Stmt::ExprStmt(Expr::Assign(lhs, rhs)) => match lhs.as_ref() {
                Expr::Ident(id) => Some((id.as_str(), rhs.as_ref())),
                _ => None,
            },
            Stmt::Let(id, Some(rhs)) | Stmt::Const(id, rhs) => Some((id.as_str(), rhs)),
            _ => None,
        };
        let Some((arr, rhs)) = binding else {
            continue;
        };
        if !local_names.contains(arr) {
            continue;
        }
        let Expr::New(callee, args) = rhs else {
            continue;
        };
        let Expr::Ident(ctor) = callee.as_ref() else {
            continue;
        };
        let Some(kind) = ScalarTaKind::from_ctor(ctor) else {
            continue;
        };
        if shadowed_ctors.contains(ctor) || args.len() != 1 {
            continue;
        }
        let Some(n) = exact_u32(&args[0]).map(|u| u as usize) else {
            continue;
        };
        if !(1..=16).contains(&n) {
            continue;
        }
        if !super::super::ast_util::stmts_read_ident(&stmts[..idx], arr) && !cands.contains_key(arr)
        {
            cands.insert(arr.to_owned(), (kind, n, idx));
        }
    }
    if cands.is_empty() {
        return;
    }

    // Verify every single occurrence of each candidate across the entire function is either:
    //  - its single top-level init statement, OR
    //  - an in-bounds constant `arr[k]` read or direct `arr[k] = rhs` assignment.
    let mut def_counts: HashMap<String, usize> = HashMap::new();
    let mut disqualified: HashSet<String> = HashSet::new();
    let mut used_in_body: HashSet<String> = HashSet::new();

    struct Verify<'a> {
        cands: &'a HashMap<String, (ScalarTaKind, usize, usize)>,
        def_counts: &'a mut HashMap<String, usize>,
        disqualified: &'a mut HashSet<String>,
        used_in_body: &'a mut HashSet<String>,
        has_raw: &'a mut bool,
        in_top_init_for: Option<String>,
    }
    impl Verify<'_> {
        fn disqualify_all_stmts(&mut self, stmts: &[Stmt]) {
            for s in stmts {
                jsast::visit_idents(s, &mut |id| {
                    if self.cands.contains_key(id) {
                        self.disqualified.insert(id.to_owned());
                    }
                });
            }
        }
    }
    impl Visit for Verify<'_> {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            match stmt {
                Stmt::FunctionDecl { name, body, .. } => {
                    if self.cands.contains_key(name) {
                        self.disqualified.insert(name.clone());
                    }
                    self.disqualify_all_stmts(body);
                }
                Stmt::Let(n, init) => {
                    if let Some(rhs) = init {
                        if self.in_top_init_for.as_deref() == Some(n.as_str()) {
                            *self.def_counts.entry(n.clone()).or_insert(0) += 1;
                            return;
                        }
                        if self.cands.contains_key(n) {
                            self.disqualified.insert(n.clone());
                        }
                        self.visit_expr(rhs);
                    }
                }
                Stmt::Const(n, rhs) => {
                    if self.in_top_init_for.as_deref() == Some(n.as_str()) {
                        *self.def_counts.entry(n.clone()).or_insert(0) += 1;
                        return;
                    }
                    if self.cands.contains_key(n) {
                        self.disqualified.insert(n.clone());
                    }
                    self.visit_expr(rhs);
                }
                Stmt::ExprStmt(Expr::Assign(lhs, rhs)) => {
                    if let Expr::Ident(dst) = lhs.as_ref() {
                        if self.in_top_init_for.as_deref() == Some(dst.as_str()) {
                            *self.def_counts.entry(dst.clone()).or_insert(0) += 1;
                            return;
                        }
                        if self.cands.contains_key(dst) {
                            self.disqualified.insert(dst.clone());
                        }
                        self.visit_expr(rhs);
                        return;
                    }
                    self.visit_expr(lhs);
                    self.visit_expr(rhs);
                }
                _ => jsast::walk_stmt(self, stmt),
            }
        }
        fn visit_expr(&mut self, expr: &Expr) {
            match expr {
                Expr::Raw(_) => *self.has_raw = true,
                Expr::Arrow(_, body) => match body {
                    rcgjs_object::jsast::ArrowBody::Expr(e) => {
                        struct All<'a>(
                            &'a HashMap<String, (ScalarTaKind, usize, usize)>,
                            &'a mut HashSet<String>,
                        );
                        impl Visit for All<'_> {
                            fn visit_expr(&mut self, ex: &Expr) {
                                if let Expr::Ident(id) = ex {
                                    if self.0.contains_key(id) {
                                        self.1.insert(id.clone());
                                    }
                                }
                                jsast::walk_expr(self, ex);
                            }
                        }
                        All(self.cands, self.disqualified).visit_expr(e);
                    }
                    rcgjs_object::jsast::ArrowBody::Block(bs) => self.disqualify_all_stmts(bs),
                },
                Expr::Index(base, idx) => {
                    if let Expr::Ident(arr) = base.as_ref() {
                        if let Some(&(_, len, _)) = self.cands.get(arr) {
                            if exact_u32(idx).is_some_and(|u| (u as usize) < len) {
                                self.used_in_body.insert(arr.clone());
                            } else {
                                self.disqualified.insert(arr.clone());
                            }
                            self.visit_expr(idx);
                            return;
                        }
                    }
                    jsast::walk_expr(self, expr);
                }
                Expr::CompoundAssign(_, lhs, rhs) => {
                    if let Expr::Index(base, _) = lhs.as_ref() {
                        if let Expr::Ident(arr) = base.as_ref() {
                            if self.cands.contains_key(arr) {
                                self.disqualified.insert(arr.clone());
                            }
                        }
                    }
                    self.visit_expr(lhs);
                    self.visit_expr(rhs);
                }
                Expr::Ident(id) => {
                    if self.cands.contains_key(id) {
                        self.disqualified.insert(id.clone());
                    }
                }
                _ => jsast::walk_expr(self, expr),
            }
        }
    }

    let mut verify = Verify {
        cands: &cands,
        def_counts: &mut def_counts,
        disqualified: &mut disqualified,
        used_in_body: &mut used_in_body,
        has_raw: &mut has_raw,
        in_top_init_for: None,
    };
    for (idx, stmt) in stmts.iter().enumerate() {
        verify.in_top_init_for = cands
            .iter()
            .find(|(_, &(_, _, init_idx))| init_idx == idx)
            .map(|(k, _)| k.clone());
        verify.visit_stmt(stmt);
        verify.in_top_init_for = None;
    }
    if has_raw {
        return;
    }

    let mut surviving: Vec<(String, ScalarTaKind, usize, usize)> = cands
        .into_iter()
        .filter(|(arr, (kind, _, _))| {
            !disqualified.contains(arr)
                && !shadowed_ctors.contains(kind.ctor_name())
                && def_counts.get(arr) == Some(&1)
                && used_in_body.contains(arr)
        })
        .map(|(arr, (kind, len, idx))| (arr, kind, len, idx))
        .collect();
    if surviving.is_empty() {
        return;
    }
    surviving.sort_by(|a, b| a.0.cmp(&b.0));

    // Allocate fresh scalar names for every slot of every surviving array.
    let mut scalar_map: HashMap<String, (ScalarTaKind, Vec<String>)> = HashMap::new();
    let mut new_decls: Vec<(String, Option<Expr>)> = Vec::new();
    for (arr, kind, len, _) in &surviving {
        let mut slots = Vec::with_capacity(*len);
        for k in 0..*len {
            let mut name = format!("{arr}${k}");
            let mut salt = 0usize;
            while !all_idents.insert(name.clone()) {
                salt += 1;
                name = format!("{arr}${k}_{salt}");
            }
            new_decls.push((name.clone(), None));
            slots.push(name);
        }
        scalar_map.insert(arr.clone(), (*kind, slots));
    }

    // Replace each top-level `arr = new <Ta>(N)` with zero-initialization of its scalar slots.
    for (arr, _, _, init_idx) in &surviving {
        let (_, slots) = &scalar_map[arr];
        let inits: Vec<Expr> = slots
            .iter()
            .map(|s| jsast::assign(jsast::id(s), jsast::num(0.0)))
            .collect();
        stmts[*init_idx] = Stmt::ExprStmt(if inits.len() == 1 {
            inits.into_iter().next().unwrap()
        } else {
            Expr::Seq(inits)
        });
    }

    // Rewrite every `arr[k] = rhs` and `arr[k]` across the entire body.
    struct Rewriter<'a>(&'a HashMap<String, (ScalarTaKind, Vec<String>)>);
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
            if let Expr::Assign(lhs, rhs) = expr {
                self.visit_expr_mut(rhs);
                if let Expr::Index(base, idx) = lhs.as_ref() {
                    if let Expr::Ident(arr) = base.as_ref() {
                        if let Some((kind, slots)) = self.0.get(arr) {
                            if let Some(k) = exact_u32(idx).map(|u| u as usize) {
                                if let Some(slot) = slots.get(k) {
                                    let val = std::mem::replace(rhs.as_mut(), Expr::Num(0.0));
                                    *lhs.as_mut() = jsast::id(slot);
                                    *rhs.as_mut() = kind.wrap_write(val);
                                    return;
                                }
                            }
                        }
                    }
                }
                self.visit_expr_mut(lhs);
                return;
            }
            if let Expr::Index(base, idx) = expr {
                if let Expr::Ident(arr) = base.as_ref() {
                    if let Some((_, slots)) = self.0.get(arr) {
                        if let Some(k) = exact_u32(idx).map(|u| u as usize) {
                            if let Some(slot) = slots.get(k) {
                                *expr = jsast::id(slot);
                                return;
                            }
                        }
                    }
                }
            }
            jsast::walk_expr_mut(self, expr);
        }
    }
    Rewriter(&scalar_map).visit_stmts_mut(stmts);

    // Declare all scalar slots in the leading `Stmt::Lets` (or prepend one).
    if let Some(Stmt::Lets(existing)) = stmts.first_mut() {
        existing.extend(new_decls);
    } else {
        stmts.insert(0, Stmt::Lets(new_decls));
    }
}

fn match_sub_one_nonneg_nonzero<'a>(expr: &'a Expr, env: &GuardEnv) -> Option<(&'a str, &'a Expr)> {
    let (inner, is_i32_wrap) = match expr {
        Expr::Binary(BinOp::UShr, l, r) if exact_u32(r) == Some(0) => (l.as_ref(), false),
        Expr::Binary(BinOp::BitOr, l, r) if exact_i32(r) == Some(0) => (l.as_ref(), true),
        other => (other, false),
    };
    let Expr::Binary(BinOp::Sub, l, r) = inner else {
        return None;
    };
    if exact_u32(r) != Some(1) {
        return None;
    }
    let Expr::Ident(b) = l.as_ref() else {
        return None;
    };
    if !env.nonneg_u32.contains(b) || !env.nonzero.contains(b) {
        return None;
    }
    if is_i32_wrap
        && !env
            .upper_bounds
            .get(b)
            .is_some_and(|&u| u <= i32::MAX as u32)
    {
        return None;
    }
    Some((b.as_str(), l.as_ref()))
}

fn collect_sub_one_lt_keys(expr: &Expr, env: &GuardEnv) -> (Vec<PureKey>, Option<u32>) {
    let Some((b_id, b_expr)) = match_sub_one_nonneg_nonzero(expr, env) else {
        return (Vec::new(), None);
    };
    let mut keys = vec![PureKey::Ident(b_id.to_owned())];
    if let Some(rk) = env.resolve_key(b_expr) {
        if !keys.contains(&rk) {
            keys.push(rk);
        }
    }
    let ub = env.upper_bounds.get(b_id).and_then(|&hi| hi.checked_sub(1));
    (keys, ub)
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
                let (sub_one_lt, sub_one_ub) = collect_sub_one_lt_keys(rhs, env);
                let ub = env.expr_upper_bound(rhs).or(sub_one_ub);
                let is_nonneg =
                    ub.is_some() || !sub_one_lt.is_empty() || env.is_nonneg_u32_expr(rhs);
                let is_clamp_ge0 = is_nonneg || match_clamp_ge_zero(rhs);
                let is_nz = exact_u32(rhs).is_some_and(|c| c > 0)
                    || matches!(rhs.as_ref(), Expr::Ident(src) if env.nonzero.contains(src));
                let lt_pair = match rhs.as_ref() {
                    Expr::Binary(BinOp::Lt, l, r) => env
                        .resolve_key(l)
                        .zip(env.resolve_key(r))
                        .map(|(a, b)| (a, b, false)),
                    Expr::Binary(BinOp::Ge, l, r) => env
                        .resolve_key(l)
                        .zip(env.resolve_key(r))
                        .map(|(a, b)| (a, b, true)),
                    _ => None,
                };
                let alias_key = env.resolve_key(rhs);
                let min_keys = collect_math_min_upper_keys(rhs, env);
                let mut rhs_written = HashSet::new();
                collect_written_idents_expr(rhs, &mut rhs_written);
                let rhs_mutates = !rhs_written.is_empty();
                for w in rhs_written {
                    env.invalidate(&w);
                }
                env.invalidate(&dst);
                if let Some(hi) = ub {
                    env.upper_bounds.insert(dst.clone(), hi);
                }
                if is_nonneg {
                    env.nonneg_u32.insert(dst.clone());
                }
                if is_clamp_ge0 {
                    env.clamp_ge_zero.insert(dst.clone());
                }
                if is_nz {
                    env.nonzero.insert(dst.clone());
                }
                if let Some((a, b, neg)) = lt_pair {
                    if !a.mentions_ident(&dst) && !b.mentions_ident(&dst) {
                        env.insert_bool_lt(dst.clone(), (a, b, neg));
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
                if !rhs_mutates {
                    for lk in sub_one_lt {
                        if !lk.mentions_ident(&dst) {
                            env.insert_known_lt((PureKey::Ident(dst.clone()), lk.clone()));
                            env.insert_known_le((PureKey::Ident(dst.clone()), lk));
                        }
                    }
                }
            } else {
                if let Some((_, prop)) = static_prop_access(lhs.as_ref()) {
                    let mut p = HashSet::new();
                    p.insert(prop.to_owned());
                    env.invalidate_prop_names(&p, false);
                } else if matches!(lhs.as_ref(), Expr::Index(..)) {
                    env.invalidate_prop_names(&HashSet::new(), true);
                } else {
                    env.invalidate_members();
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
    let mut is_nonneg = false;
    let mut is_clamp_ge0 = false;
    let mut is_nz = false;
    let mut min_keys = Vec::new();
    let mut sub_one_lt = Vec::new();
    let mut rhs_mutates = false;
    if let Some(e) = init {
        if expr_has_non_panic_call(e) {
            env.invalidate_members();
        }
        let (so_keys, so_ub) = collect_sub_one_lt_keys(e, env);
        sub_one_lt = so_keys;
        ub = env.expr_upper_bound(e).or(so_ub);
        is_nonneg = ub.is_some() || !sub_one_lt.is_empty() || env.is_nonneg_u32_expr(e);
        is_clamp_ge0 = is_nonneg || match_clamp_ge_zero(e);
        is_nz = exact_u32(e).is_some_and(|c| c > 0)
            || matches!(e, Expr::Ident(src) if env.nonzero.contains(src));
        alias_key = env.resolve_key(e);
        min_keys = collect_math_min_upper_keys(e, env);
        let mut written = HashSet::new();
        collect_written_idents_expr(e, &mut written);
        rhs_mutates = !written.is_empty();
        for w in written {
            env.invalidate(&w);
        }
    }
    env.invalidate(name);
    if let Some(hi) = ub {
        env.upper_bounds.insert(name.to_owned(), hi);
    }
    if is_nonneg {
        env.nonneg_u32.insert(name.to_owned());
    }
    if is_clamp_ge0 {
        env.clamp_ge_zero.insert(name.to_owned());
    }
    if is_nz {
        env.nonzero.insert(name.to_owned());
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
    if !rhs_mutates {
        for lk in sub_one_lt {
            if !lk.mentions_ident(name) {
                env.insert_known_lt((PureKey::Ident(name.to_owned()), lk.clone()));
                env.insert_known_le((PureKey::Ident(name.to_owned()), lk));
            }
        }
    }
}

fn match_if_min_assign<'a>(
    cond: &'a Expr,
    then_b: &'a [Stmt],
    else_b: &'a [Stmt],
) -> Option<(&'a str, &'a Expr, &'a Expr)> {
    let extract_single = |stmts: &'a [Stmt]| -> Option<(&'a str, &'a Expr)> {
        if let [Stmt::ExprStmt(Expr::Assign(lhs, rhs))] = stmts {
            if let Expr::Ident(dst) = lhs.as_ref() {
                return Some((dst.as_str(), rhs.as_ref()));
            }
        }
        None
    };
    let (t_dst, t_rhs) = extract_single(then_b)?;
    let (e_dst, e_rhs) = extract_single(else_b)?;
    if t_dst != e_dst || expr_has_side_effect(t_rhs) || expr_has_side_effect(e_rhs) {
        return None;
    }
    match cond {
        Expr::Binary(BinOp::Lt | BinOp::Le, l, r) if l.as_ref() == t_rhs && r.as_ref() == e_rhs => {
            Some((t_dst, l.as_ref(), r.as_ref()))
        }
        Expr::Binary(BinOp::Gt | BinOp::Ge, l, r) if l.as_ref() == e_rhs && r.as_ref() == t_rhs => {
            Some((t_dst, l.as_ref(), r.as_ref()))
        }
        _ => None,
    }
}

fn invalidate_branch_members(a: &[Stmt], b: Option<&[Stmt]>, env: &mut GuardEnv) {
    let has_call = stmts_have_non_panic_call(a) || b.is_some_and(stmts_have_non_panic_call);
    if has_call {
        env.invalidate_members();
        return;
    }
    let mut prop_writes = HashSet::new();
    collect_any_prop_name_writes_stmts(a, &mut prop_writes);
    let mut has_idx_w = stmts_have_index_write(a);
    if let Some(eb) = b {
        collect_any_prop_name_writes_stmts(eb, &mut prop_writes);
        has_idx_w |= stmts_have_index_write(eb);
    }
    env.invalidate_prop_names(&prop_writes, has_idx_w);
}

/// Computes the post-branch upper bound of `var` for a small straight-line branch without cloning
/// `GuardEnv`. Returns `None` if the branch contains control flow or writes an unbounded expression.
fn straight_line_branch_ub(stmts: &[Stmt], var: &str, env: &GuardEnv) -> Option<u32> {
    let mut cur = env.upper_bounds.get(var).copied();
    let mut local_ubs: HashMap<String, Option<u32>> = HashMap::new();
    for s in stmts {
        let Stmt::ExprStmt(Expr::Assign(lhs, rhs)) = s else {
            return None;
        };
        let mut rhs_w = HashSet::new();
        collect_written_idents_expr(rhs, &mut rhs_w);
        if !rhs_w.is_empty() {
            return None;
        }
        let Expr::Ident(dst) = lhs.as_ref() else {
            let mut lhs_w = HashSet::new();
            collect_written_idents_expr(lhs, &mut lhs_w);
            if !lhs_w.is_empty() {
                return None;
            }
            continue;
        };
        let rhs_ub = match rhs.as_ref() {
            Expr::Ident(id) if id == var => cur,
            Expr::Ident(id) => match local_ubs.get(id) {
                Some(&ov) => ov,
                None => env.upper_bounds.get(id).copied(),
            },
            other => {
                if !expr_reads_ident(other, var)
                    && !local_ubs.keys().any(|k| expr_reads_ident(other, k))
                {
                    env.expr_upper_bound(other)
                } else {
                    exact_u32(other)
                }
            }
        };
        if dst == var {
            cur = rhs_ub;
        } else {
            local_ubs.insert(dst.clone(), rhs_ub);
        }
    }
    cur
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
            // Capture `if (a < b) { dst = a } else { dst = b }` min-join before invalidation.
            let min_join = match_if_min_assign(cond, then_b, eb).map(|(dst, a, b)| {
                let mut keys = Vec::new();
                for op in [a, b] {
                    if env.is_non_nan_expr(op) {
                        if let Some(k) = env.resolve_key(op) {
                            if !keys.contains(&k) {
                                keys.push(k);
                            }
                        }
                        if let Some(rk) = env.resolve_raw_key(op) {
                            if !keys.contains(&rk) {
                                keys.push(rk);
                            }
                        }
                    }
                }
                let both_nonneg = env.is_nonneg_u32_expr(a) && env.is_nonneg_u32_expr(b);
                let min_ub = if both_nonneg {
                    match (env.expr_upper_bound(a), env.expr_upper_bound(b)) {
                        (Some(x), Some(y)) => Some(x.min(y)),
                        (Some(x), None) => Some(x),
                        (None, Some(y)) => Some(y),
                        (None, None) => None,
                    }
                } else {
                    None
                };
                (dst.to_owned(), keys, both_nonneg, min_ub)
            });

            let mut then_env_opt = None;
            if stmts_have_if(then_b) {
                let mut then_env = env.clone();
                then_env.record_cond_true(cond);
                elim_guards_in_block(then_b, &mut then_env);
                then_env_opt = Some(then_env);
            }
            let mut else_env_opt = None;
            if stmts_have_if(eb) {
                let mut else_env = env.clone();
                else_env.record_cond_false(cond);
                elim_guards_in_block(eb, &mut else_env);
                else_env_opt = Some(else_env);
            }
            let mut written = HashSet::new();
            collect_written_idents_stmts_with(then_b, &mut written, WriteScanMode::NON_DIVERGING);
            collect_written_idents_stmts_with(eb, &mut written, WriteScanMode::NON_DIVERGING);
            let mut joined_ubs: Vec<(String, u32)> = Vec::new();
            for w in &written {
                let t_ub = then_env_opt
                    .as_ref()
                    .and_then(|te| te.upper_bounds.get(w).copied())
                    .or_else(|| straight_line_branch_ub(then_b, w, env));
                let e_ub = else_env_opt
                    .as_ref()
                    .and_then(|ee| ee.upper_bounds.get(w).copied())
                    .or_else(|| straight_line_branch_ub(eb, w, env));
                if let (Some(tu), Some(eu)) = (t_ub, e_ub) {
                    joined_ubs.push((w.clone(), tu.max(eu)));
                }
            }
            invalidate_branch_members(then_b, Some(eb.as_slice()), env);
            for w in written {
                env.invalidate(&w);
            }
            for (w, hi) in joined_ubs {
                env.upper_bounds.insert(w.clone(), hi);
                env.nonneg_u32.insert(w);
            }
            if let Some((dst, keys, both_nonneg, min_ub)) = min_join {
                for mk in keys {
                    if !mk.mentions_ident(&dst) {
                        env.insert_known_le((PureKey::Ident(dst.clone()), mk));
                    }
                }
                if both_nonneg {
                    env.nonneg_u32.insert(dst.clone());
                }
                if let Some(hi) = min_ub {
                    env.tighten_upper(&dst, hi);
                }
            }
        }
    } else {
        let mut then_env_opt = None;
        if stmts_have_if(then_b) {
            let mut then_env = env.clone();
            then_env.record_cond_true(cond);
            elim_guards_in_block(then_b, &mut then_env);
            then_env_opt = Some(then_env);
        }
        if then_diverges {
            // Cold diverging guard `if (cond) { panic; }` fell through: `!cond` holds!
            env.record_cond_false(cond);
        } else {
            let mut written = HashSet::new();
            collect_written_idents_stmts_with(then_b, &mut written, WriteScanMode::NON_DIVERGING);
            let mut joined_ubs: Vec<(String, u32)> = Vec::new();
            for w in &written {
                if let Some(pre_u) = env.upper_bounds.get(w).copied() {
                    let t_ub = then_env_opt
                        .as_ref()
                        .and_then(|te| te.upper_bounds.get(w).copied())
                        .or_else(|| straight_line_branch_ub(then_b, w, env));
                    if let Some(tu) = t_ub {
                        joined_ubs.push((w.clone(), pre_u.max(tu)));
                    }
                }
            }
            invalidate_branch_members(then_b, None, env);
            for w in written {
                env.invalidate(&w);
            }
            for (w, hi) in joined_ubs {
                env.upper_bounds.insert(w.clone(), hi);
                env.nonneg_u32.insert(w);
            }
        }
    }
}

fn is_unit_step_rhs(rhs: &Expr, var: &str, op: BinOp, allow_i32_wrap: bool) -> bool {
    let inner = match rhs {
        Expr::Binary(BinOp::UShr, l, r) if exact_u32(r) == Some(0) => l.as_ref(),
        Expr::Binary(BinOp::BitOr, l, r) if allow_i32_wrap && exact_i32(r) == Some(0) => l.as_ref(),
        other => other,
    };
    let Expr::Binary(bop, l, r) = inner else {
        return false;
    };
    if *bop != op {
        return false;
    }
    match (l.as_ref(), r.as_ref()) {
        (Expr::Ident(id), c) if id == var && exact_u32(c) == Some(1) => true,
        (c, Expr::Ident(id)) if op == BinOp::Add && id == var && exact_u32(c) == Some(1) => true,
        _ => false,
    }
}

/// Returns `Some(k)` (`k <= 1`) when every write to `var` in `stmts` is a unit step
/// `var = var <op> 1 [>>> 0 | | 0]` and at most `k` such writes execute on any single path.
fn max_unit_step_writes_per_iter(
    stmts: &[Stmt],
    var: &str,
    op: BinOp,
    allow_i32_wrap: bool,
) -> Option<usize> {
    fn count_expr(expr: &Expr, var: &str, op: BinOp, allow_i32_wrap: bool) -> Option<usize> {
        match expr {
            Expr::Seq(items) => {
                let mut total = 0usize;
                for item in items {
                    total += count_expr(item, var, op, allow_i32_wrap)?;
                }
                Some(total)
            }
            Expr::Assign(lhs, rhs) => {
                let mut rw = HashSet::new();
                collect_written_idents_expr(rhs, &mut rw);
                if rw.contains(var) {
                    return None;
                }
                if matches!(lhs.as_ref(), Expr::Ident(id) if id == var) {
                    is_unit_step_rhs(rhs, var, op, allow_i32_wrap).then_some(1)
                } else {
                    let mut lw = HashSet::new();
                    collect_written_idents_expr(lhs, &mut lw);
                    (!lw.contains(var)).then_some(0)
                }
            }
            other => {
                let mut w = HashSet::new();
                collect_written_idents_expr(other, &mut w);
                (!w.contains(var)).then_some(0)
            }
        }
    }

    let mut total = 0usize;
    for stmt in stmts {
        let n = match stmt {
            Stmt::ExprStmt(e) => count_expr(e, var, op, allow_i32_wrap)?,
            Stmt::If(cond, a, b) => {
                let mut cw = HashSet::new();
                collect_written_idents_expr(cond, &mut cw);
                if cw.contains(var) {
                    return None;
                }
                let an = max_unit_step_writes_per_iter(a, var, op, allow_i32_wrap)?;
                let bn = match b {
                    Some(eb) => max_unit_step_writes_per_iter(eb, var, op, allow_i32_wrap)?,
                    None => 0,
                };
                an.max(bn)
            }
            Stmt::Block(b) => max_unit_step_writes_per_iter(b, var, op, allow_i32_wrap)?,
            Stmt::Labeled(_, inner) => match inner.as_ref() {
                Stmt::Block(b) => max_unit_step_writes_per_iter(b, var, op, allow_i32_wrap)?,
                other => {
                    let mut w = HashSet::new();
                    collect_written_idents_stmts_with(
                        std::slice::from_ref(other),
                        &mut w,
                        WriteScanMode::ALL,
                    );
                    if w.contains(var) {
                        return None;
                    }
                    0
                }
            },
            other => {
                let mut w = HashSet::new();
                collect_written_idents_stmts_with(
                    std::slice::from_ref(other),
                    &mut w,
                    WriteScanMode::ALL,
                );
                if w.contains(var) {
                    return None;
                }
                0
            }
        };
        total += n;
        if total > 1 {
            return None;
        }
    }
    Some(total)
}

fn expr_const_upper_bound_in_env(expr: &Expr, env: &GuardEnv) -> Option<u32> {
    if let Some(hi) = env.expr_upper_bound(expr) {
        return Some(hi);
    }
    let key = env.resolve_key(expr)?;
    let mut best: Option<u32> = None;
    for (x, mid) in &env.known_le {
        if x == &key {
            if let PureKey::Const(c) = mid {
                best = Some(best.map_or(*c, |b| b.min(*c)));
            }
        }
    }
    best
}

struct LoopPreservedBounds {
    downward: Option<(String, Option<u32>, Vec<PureKey>)>,
    ascending: Option<(String, u32)>,
}

fn analyze_loop_preserved_bounds(
    cond: Option<&Expr>,
    body: &[Stmt],
    written: &HashSet<String>,
    loop_has_call: bool,
    prop_writes: &HashSet<String>,
    has_idx_w: bool,
    env: &GuardEnv,
) -> LoopPreservedBounds {
    let mut out = LoopPreservedBounds {
        downward: None,
        ascending: None,
    };
    let Some(cond) = cond else {
        return out;
    };

    // Downward `while (c > k)` / `while (k < c)` with nonneg/clamped invariant `k` and unit
    // decrement `c = c - 1 >>> 0`: preserves `c < b` (and `c >= 0`) across the entire loop.
    let down_pair = match cond {
        Expr::Binary(BinOp::Gt, l, r) => match l.as_ref() {
            Expr::Ident(c) => Some((c.as_str(), r.as_ref())),
            _ => None,
        },
        Expr::Binary(BinOp::Lt, l, r) => match r.as_ref() {
            Expr::Ident(c) => Some((c.as_str(), l.as_ref())),
            _ => None,
        },
        _ => None,
    };
    if let Some((c, k)) = down_pair {
        let k_inv = !expr_has_side_effect(k) && !written.iter().any(|w| expr_reads_ident(k, w));
        let k_ge0 = exact_u32(k).is_some()
            || matches!(
                k,
                Expr::Ident(kid)
                    if env.nonneg_u32.contains(kid)
                        || env.clamp_ge_zero.contains(kid)
                        || env.upper_bounds.contains_key(kid)
            );
        if k_inv && k_ge0 && env.nonneg_u32.contains(c) {
            let allow_i32 = env
                .upper_bounds
                .get(c)
                .is_some_and(|&u| u <= i32::MAX as u32);
            if max_unit_step_writes_per_iter(body, c, BinOp::Sub, allow_i32) == Some(1) {
                let mut inv_props = prop_writes.clone();
                if has_idx_w {
                    inv_props.insert("length".to_owned());
                }
                let mut upper_keys = Vec::new();
                for (lk, rk) in &env.known_lt {
                    if lk == &PureKey::Ident(c.to_owned()) {
                        let mut idents = Vec::new();
                        rk.collect_idents(&mut idents);
                        let idents_inv = idents.iter().all(|id| !written.contains(id));
                        let mem_inv = if loop_has_call {
                            !rk.has_member()
                        } else {
                            !rk.mentions_any_prop(&inv_props)
                        };
                        if idents_inv && mem_inv {
                            upper_keys.push(rk.clone());
                        }
                    }
                }
                out.downward = Some((c.to_owned(), env.upper_bounds.get(c).copied(), upper_keys));
            }
        }
    }

    // Ascending `while (h < bound)` / `while (bound > h)` with `bound <= C <= i32::MAX`,
    // `h_init <= C`, and unit increment `h = h + 1`: proves `h <= C` after the loop.
    let asc_pair = match cond {
        Expr::Binary(BinOp::Lt, l, r) => match l.as_ref() {
            Expr::Ident(h) => Some((h.as_str(), r.as_ref())),
            _ => None,
        },
        Expr::Binary(BinOp::Gt, l, r) => match r.as_ref() {
            Expr::Ident(h) => Some((h.as_str(), l.as_ref())),
            _ => None,
        },
        _ => None,
    };
    if let Some((h, bound)) = asc_pair {
        let bound_inv =
            !expr_has_side_effect(bound) && !written.iter().any(|w| expr_reads_ident(bound, w));
        if bound_inv {
            if let Some(bound_hi) = expr_const_upper_bound_in_env(bound, env) {
                if bound_hi <= i32::MAX as u32
                    && env.upper_bounds.get(h).is_some_and(|&pre| pre <= bound_hi)
                    && max_unit_step_writes_per_iter(body, h, BinOp::Add, true) == Some(1)
                {
                    out.ascending = Some((h.to_owned(), bound_hi));
                }
            }
        }
    }

    out
}

/// Returns `true` if every normal `break` targeting this loop (unlabeled or matching `label`)
/// is preceded on its path by an assignment to `dst`. Handles nested loops cleanly as long as
/// they do not contain a labeled break targeting `label`.
fn loop_definitely_assigns_before_exit(stmts: &[Stmt], label: Option<&str>, dst: &str) -> bool {
    fn contains_labeled_break(stmts: &[Stmt], target: &str) -> bool {
        any_local_stmt(stmts, |s| matches!(s, Stmt::Break(Some(l)) if l == target))
    }
    fn check(stmts: &[Stmt], label: Option<&str>, dst: &str, assigned: bool) -> bool {
        let mut cur = assigned;
        for s in stmts {
            match s {
                Stmt::ExprStmt(Expr::Assign(lhs, _)) => {
                    if matches!(lhs.as_ref(), Expr::Ident(id) if id == dst) {
                        cur = true;
                    }
                }
                Stmt::ExprStmt(Expr::Seq(items)) => {
                    for item in items {
                        if let Expr::Assign(lhs, _) = item {
                            if matches!(lhs.as_ref(), Expr::Ident(id) if id == dst) {
                                cur = true;
                            }
                        }
                    }
                }
                Stmt::Break(None) => return cur,
                Stmt::Break(Some(l)) => {
                    if label == Some(l.as_str()) {
                        return cur;
                    }
                    return true;
                }
                Stmt::Return(_) | Stmt::Throw(_) | Stmt::Continue(_) => return true,
                Stmt::If(_, a, b) => {
                    if !check(a, label, dst, cur) {
                        return false;
                    }
                    if let Some(eb) = b {
                        if !check(eb, label, dst, cur) {
                            return false;
                        }
                    }
                }
                Stmt::Block(b) => {
                    if !check(b, label, dst, cur) {
                        return false;
                    }
                }
                Stmt::LoopForever(_, b) | Stmt::While(_, b) => {
                    if !cur && label.is_some_and(|lbl| contains_labeled_break(b, lbl)) {
                        return false;
                    }
                }
                Stmt::Labeled(_, inner) => match inner.as_ref() {
                    Stmt::Block(b) => {
                        if !check(b, label, dst, cur) {
                            return false;
                        }
                    }
                    Stmt::LoopForever(_, b) | Stmt::While(_, b) => {
                        if !cur && label.is_some_and(|lbl| contains_labeled_break(b, lbl)) {
                            return false;
                        }
                    }
                    _ => return false,
                },
                Stmt::Switch(..) | Stmt::TryCatch { .. } => return false,
                _ => {}
            }
        }
        true
    }
    check(stmts, label, dst, false)
}

enum LoopWriteSrc {
    Const(u32),
    Var(String),
    Unknown,
}

fn scan_outer_loop_ub_writes(
    stmts: &[Stmt],
    env: &GuardEnv,
    local_ubs: &mut HashMap<String, u32>,
    writes: &mut HashMap<String, Vec<LoopWriteSrc>>,
) {
    let mark_unknown_expr =
        |e: &Expr,
         local_ubs: &mut HashMap<String, u32>,
         writes: &mut HashMap<String, Vec<LoopWriteSrc>>| {
            let mut w = HashSet::new();
            collect_written_idents_expr(e, &mut w);
            for id in w {
                local_ubs.remove(&id);
                writes.entry(id).or_default().push(LoopWriteSrc::Unknown);
            }
        };

    let record_assign = |lhs: &Expr,
                         rhs: &Expr,
                         local_ubs: &mut HashMap<String, u32>,
                         writes: &mut HashMap<String, Vec<LoopWriteSrc>>| {
        let mut rw = HashSet::new();
        collect_written_idents_expr(rhs, &mut rw);
        if !rw.is_empty() {
            for id in rw {
                local_ubs.remove(&id);
                writes.entry(id).or_default().push(LoopWriteSrc::Unknown);
            }
            if let Expr::Ident(dst) = lhs {
                local_ubs.remove(dst);
                writes
                    .entry(dst.clone())
                    .or_default()
                    .push(LoopWriteSrc::Unknown);
            } else {
                mark_unknown_expr(lhs, local_ubs, writes);
            }
            return;
        }
        if let Expr::Ident(dst) = lhs {
            let src = if let Some(c) = exact_u32(rhs) {
                local_ubs.insert(dst.clone(), c);
                LoopWriteSrc::Const(c)
            } else if let Expr::Ident(s) = rhs {
                if let Some(&c) = local_ubs.get(s).or_else(|| env.upper_bounds.get(s)) {
                    local_ubs.insert(dst.clone(), c);
                    LoopWriteSrc::Const(c)
                } else {
                    local_ubs.remove(dst);
                    LoopWriteSrc::Var(s.clone())
                }
            } else if let Some(c) = env.expr_upper_bound(rhs) {
                local_ubs.insert(dst.clone(), c);
                LoopWriteSrc::Const(c)
            } else {
                local_ubs.remove(dst);
                LoopWriteSrc::Unknown
            };
            writes.entry(dst.clone()).or_default().push(src);
        } else {
            mark_unknown_expr(lhs, local_ubs, writes);
        }
    };

    for s in stmts {
        match s {
            Stmt::ExprStmt(Expr::Assign(lhs, rhs)) => record_assign(lhs, rhs, local_ubs, writes),
            Stmt::ExprStmt(Expr::Seq(items)) => {
                for item in items {
                    if let Expr::Assign(lhs, rhs) = item {
                        record_assign(lhs, rhs, local_ubs, writes);
                    } else {
                        mark_unknown_expr(item, local_ubs, writes);
                    }
                }
            }
            Stmt::If(cond, a, b) => {
                mark_unknown_expr(cond, local_ubs, writes);
                let mut a_ubs = local_ubs.clone();
                scan_outer_loop_ub_writes(a, env, &mut a_ubs, writes);
                if let Some(eb) = b {
                    let mut b_ubs = local_ubs.clone();
                    scan_outer_loop_ub_writes(eb, env, &mut b_ubs, writes);
                }
                let mut iw = HashSet::new();
                collect_written_idents_stmts_with(a, &mut iw, WriteScanMode::NON_DIVERGING);
                if let Some(eb) = b {
                    collect_written_idents_stmts_with(eb, &mut iw, WriteScanMode::NON_DIVERGING);
                }
                for w in iw {
                    local_ubs.remove(&w);
                }
            }
            Stmt::While(cond, wb) => {
                let mut ww = HashSet::new();
                collect_written_idents_expr(cond, &mut ww);
                collect_written_idents_stmts_with(wb, &mut ww, WriteScanMode::NON_DIVERGING);
                let asc_pair = match cond {
                    Expr::Binary(BinOp::Lt, l, r) => match l.as_ref() {
                        Expr::Ident(h) => Some((h.as_str(), r.as_ref())),
                        _ => None,
                    },
                    Expr::Binary(BinOp::Gt, l, r) => match r.as_ref() {
                        Expr::Ident(h) => Some((h.as_str(), l.as_ref())),
                        _ => None,
                    },
                    _ => None,
                };
                let mut post_h: Option<(String, u32)> = None;
                if let Some((h, bound)) = asc_pair {
                    let bound_inv = !expr_has_side_effect(bound)
                        && !ww.iter().any(|w| expr_reads_ident(bound, w));
                    if bound_inv {
                        let b_hi = match bound {
                            Expr::Ident(bid) => local_ubs
                                .get(bid)
                                .copied()
                                .or_else(|| expr_const_upper_bound_in_env(bound, env)),
                            _ => expr_const_upper_bound_in_env(bound, env),
                        };
                        if let Some(hi) = b_hi {
                            if hi <= i32::MAX as u32
                                && local_ubs.get(h).is_some_and(|&pre| pre <= hi)
                                && max_unit_step_writes_per_iter(wb, h, BinOp::Add, true) == Some(1)
                            {
                                post_h = Some((h.to_owned(), hi));
                            }
                        }
                    }
                }
                for w in &ww {
                    local_ubs.remove(w);
                    if let Some((_, hi)) = post_h.as_ref().filter(|(h, _)| h == w) {
                        writes
                            .entry(w.clone())
                            .or_default()
                            .push(LoopWriteSrc::Const(*hi));
                    } else {
                        writes
                            .entry(w.clone())
                            .or_default()
                            .push(LoopWriteSrc::Unknown);
                    }
                }
                if let Some((h, hi)) = post_h {
                    local_ubs.insert(h, hi);
                }
            }
            Stmt::Block(b) => scan_outer_loop_ub_writes(b, env, local_ubs, writes),
            Stmt::Labeled(_, inner) => match inner.as_ref() {
                Stmt::Block(b) => scan_outer_loop_ub_writes(b, env, local_ubs, writes),
                other => {
                    let mut ow = HashSet::new();
                    collect_written_idents_stmts_with(
                        std::slice::from_ref(other),
                        &mut ow,
                        WriteScanMode::ALL,
                    );
                    for w in ow {
                        local_ubs.remove(&w);
                        writes.entry(w).or_default().push(LoopWriteSrc::Unknown);
                    }
                }
            },
            other => {
                let mut ow = HashSet::new();
                collect_written_idents_stmts_with(
                    std::slice::from_ref(other),
                    &mut ow,
                    WriteScanMode::ALL,
                );
                for w in ow {
                    local_ubs.remove(&w);
                    writes.entry(w).or_default().push(LoopWriteSrc::Unknown);
                }
            }
        }
    }
}

/// Propagates constant upper bounds through outer loops (e.g. `fflate` `$S` hash-chain loop:
/// `j = 2; for (;;) { ... h = 0; while (h < aJ) { h = h + 1 } if (h > j) j = h; ... l = j; break; }`
/// -> `l <= 258` after the loop so `if (!(l < 259)) throw` is eliminated).
fn propagate_outer_loop_upper_bounds(
    body: &[Stmt],
    label: Option<&str>,
    is_forever: bool,
    pre_ubs: &HashMap<String, u32>,
    written: &HashSet<String>,
    env: &mut GuardEnv,
) {
    if pre_ubs.is_empty() && env.upper_bounds.is_empty() && env.known_le.is_empty() {
        return;
    }

    let mut local_ubs = HashMap::new();
    let mut writes: HashMap<String, Vec<LoopWriteSrc>> = HashMap::new();
    scan_outer_loop_ub_writes(body, env, &mut local_ubs, &mut writes);

    // Fixed-point resolution of loop-carried upper bounds (vars with `pre_ubs`) and
    // exit-assigned vars (vars written before every `break` of a `for (;;)` loop).
    let mut confirmed: HashMap<String, u32> = HashMap::new();
    for _ in 0..3 {
        let mut changed = false;
        for v in written {
            if confirmed.contains_key(v) {
                continue;
            }
            let Some(srcs) = writes.get(v) else {
                continue;
            };
            if srcs.is_empty() {
                continue;
            }
            let init_ub = pre_ubs.get(v).copied();
            let def_assigned = is_forever && loop_definitely_assigns_before_exit(body, label, v);
            if init_ub.is_none() && !def_assigned {
                continue;
            }
            let mut max_hi = init_ub.unwrap_or(0);
            let mut all_ok = true;
            for src in srcs {
                match src {
                    LoopWriteSrc::Const(c) => max_hi = max_hi.max(*c),
                    LoopWriteSrc::Var(s) if s == v => {
                        if init_ub.is_none() {
                            all_ok = false;
                            break;
                        }
                    }
                    LoopWriteSrc::Var(s) => {
                        if let Some(&c) = confirmed.get(s).or_else(|| env.upper_bounds.get(s)) {
                            max_hi = max_hi.max(c);
                        } else {
                            all_ok = false;
                            break;
                        }
                    }
                    LoopWriteSrc::Unknown => {
                        all_ok = false;
                        break;
                    }
                }
            }
            if all_ok {
                confirmed.insert(v.clone(), max_hi);
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    for (v, hi) in confirmed {
        env.upper_bounds.insert(v.clone(), hi);
        env.nonneg_u32.insert(v);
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
            let mut prop_writes = HashSet::new();
            let mut has_idx_w = false;
            if !loop_has_call {
                if let Some(cond) = lp.cond.as_deref() {
                    collect_any_prop_name_writes_expr(cond, &mut prop_writes);
                }
                collect_any_prop_name_writes_stmts(lp.body, &mut prop_writes);
                has_idx_w = stmts_have_index_write(lp.body);
            }
            let mut written = HashSet::new();
            if let Some(cond) = lp.cond.as_deref() {
                collect_written_idents_expr(cond, &mut written);
            }
            collect_written_idents_stmts_with(lp.body, &mut written, WriteScanMode::NON_DIVERGING);

            let pre_ubs = env.upper_bounds.clone();
            let preserved = analyze_loop_preserved_bounds(
                lp.cond.as_deref(),
                lp.body,
                &written,
                loop_has_call,
                &prop_writes,
                has_idx_w,
                env,
            );

            if loop_has_call {
                env.invalidate_members();
            } else {
                env.invalidate_prop_names(&prop_writes, has_idx_w);
            }
            for w in &written {
                env.invalidate(w);
            }
            if let Some((c, pre_ub, upper_keys)) = preserved.downward {
                env.nonneg_u32.insert(c.clone());
                env.clamp_ge_zero.insert(c.clone());
                if let Some(hi) = pre_ub {
                    env.upper_bounds.insert(c.clone(), hi);
                }
                for uk in upper_keys {
                    env.insert_known_lt((PureKey::Ident(c.clone()), uk.clone()));
                    env.insert_known_le((PureKey::Ident(c.clone()), uk));
                }
            }
            if stmts_have_if(lp.body) {
                let mut b_env = env.clone();
                if let Some(cond) = lp.cond.as_deref() {
                    b_env.record_cond_true(cond);
                }
                if let Some((ref h, bound_hi)) = preserved.ascending {
                    if bound_hi >= 1 {
                        b_env.tighten_upper(h, bound_hi - 1);
                        b_env.nonneg_u32.insert(h.clone());
                    }
                }
                elim_guards_in_block(lp.body, &mut b_env);
            }
            if let Some((h, bound_hi)) = preserved.ascending {
                env.upper_bounds.insert(h.clone(), bound_hi);
                env.nonneg_u32.insert(h);
            }
            propagate_outer_loop_upper_bounds(
                lp.body,
                lp.label,
                lp.cond.is_none(),
                &pre_ubs,
                &written,
                env,
            );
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
    /// Pairs `(a, b)` proven `a < b` at this program point (e.g. `32767 < prev$$l`).
    known_lt: Vec<(Expr, Expr)>,
    /// Maps `d` -> `(s, x)` when `d = s - x >>> 0` (or `| 0`) with `x <= s` so `y <= d` proves
    /// `x + y <= s`.
    sub_defs: HashMap<String, (Expr, Expr)>,
    /// Variables proven non-negative u32 (`>= 0`).
    nonneg_u32: HashSet<String>,
    /// Local allocations (`__rt.nv_zeroed_*`, `__rt.nv_with_cap_*`, `new TypedArray(...)`) that
    /// have not escaped to any call, return, or heap object/array yet.
    fresh_vecs: HashSet<String>,
    /// Maps a buffer local to its fresh allocation root in `fresh_vecs` (if any).
    buf_origin: HashMap<String, String>,
    /// Local variables known to hold a non-null TypedArray buffer (`.buf` or `new TypedArray`).
    ta_bufs: HashSet<String>,
    /// Local variables loaded from a slice/vec buffer property (`slice.$b`, `vec.buf`, or copies).
    slice_buf_vars: HashSet<String>,
    /// Local variables loaded from a slice offset property (`slice.$o`, `slice.off`, or copies).
    slice_off_vars: HashSet<String>,
}

fn is_fresh_ta_alloc_expr(rhs: &Expr) -> (bool, bool) {
    // Returns `(is_fresh_vec_or_ta, is_direct_ta_buf)`.
    match rhs {
        Expr::New(callee, _) => {
            let is_ta = matches!(
                callee.as_ref(),
                Expr::Ident(c)
                    if matches!(
                        c.as_str(),
                        "Uint8Array"
                            | "Int8Array"
                            | "Uint16Array"
                            | "Int16Array"
                            | "Uint32Array"
                            | "Int32Array"
                            | "Float32Array"
                            | "Float64Array"
                    )
            );
            (is_ta, is_ta)
        }
        Expr::Call(callee, _) => {
            let is_nv = matches!(
                callee.as_ref(),
                Expr::Member(obj, prop)
                    if matches!(obj.as_ref(), Expr::Ident(b) if b == "__rt")
                        && (prop.starts_with("nv_zeroed_") || prop.starts_with("nv_with_cap_"))
            );
            (is_nv, false)
        }
        _ => (false, false),
    }
}

/// Removes any fresh allocation root whose variable (or buffer alias) escapes bare in `expr`
/// (i.e. anything other than `v.buf`, `v.len`, `v.length`, `b[idx]`, or pure local copy `x = b`).
fn record_escapes_in_expr(
    expr: &Expr,
    fresh_vecs: &mut HashSet<String>,
    buf_origin: &HashMap<String, String>,
) {
    if fresh_vecs.is_empty() {
        return;
    }
    struct Esc<'a> {
        fresh: &'a mut HashSet<String>,
        origins: &'a HashMap<String, String>,
    }
    impl Esc<'_> {
        fn kill(&mut self, id: &str) {
            self.fresh.remove(id);
            if let Some(root) = self.origins.get(id) {
                self.fresh.remove(root);
            }
        }
    }
    impl Visit for Esc<'_> {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            if !matches!(stmt, Stmt::FunctionDecl { .. }) {
                jsast::walk_stmt(self, stmt);
            }
        }
        fn visit_expr(&mut self, expr: &Expr) {
            match expr {
                Expr::Member(obj, prop)
                    if matches!(prop.as_str(), "buf" | "len" | "length")
                        && matches!(obj.as_ref(), Expr::Ident(_)) => {}
                Expr::Index(base, idx) => {
                    if !matches!(base.as_ref(), Expr::Ident(_)) {
                        self.visit_expr(base);
                    }
                    self.visit_expr(idx);
                }
                Expr::Assign(lhs, rhs) => {
                    if let Expr::Ident(_) = lhs.as_ref() {
                        if matches!(rhs.as_ref(), Expr::Ident(_)) {
                            // Local copy `dst = src` preserves non-escape (origin propagates).
                            return;
                        }
                        self.visit_expr(rhs);
                        return;
                    }
                    self.visit_expr(lhs);
                    self.visit_expr(rhs);
                }
                Expr::Ident(id) => self.kill(id),
                _ => jsast::walk_expr(self, expr),
            }
        }
    }
    Esc {
        fresh: fresh_vecs,
        origins: buf_origin,
    }
    .visit_expr(expr);
}

fn record_escapes_in_stmts(
    stmts: &[Stmt],
    fresh_vecs: &mut HashSet<String>,
    buf_origin: &HashMap<String, String>,
) {
    if fresh_vecs.is_empty() {
        return;
    }
    for s in stmts {
        match s {
            Stmt::FunctionDecl { .. } => {}
            Stmt::ExprStmt(e) => record_escapes_in_expr(e, fresh_vecs, buf_origin),
            Stmt::Let(_, Some(e)) | Stmt::Const(_, e) => {
                if !matches!(e, Expr::Ident(_)) {
                    record_escapes_in_expr(e, fresh_vecs, buf_origin);
                }
            }
            Stmt::Lets(decls) => {
                for (_, init) in decls {
                    if let Some(e) = init {
                        if !matches!(e, Expr::Ident(_)) {
                            record_escapes_in_expr(e, fresh_vecs, buf_origin);
                        }
                    }
                }
            }
            Stmt::If(c, a, b) => {
                record_escapes_in_expr(c, fresh_vecs, buf_origin);
                record_escapes_in_stmts(a, fresh_vecs, buf_origin);
                if let Some(eb) = b {
                    record_escapes_in_stmts(eb, fresh_vecs, buf_origin);
                }
            }
            Stmt::Block(b) | Stmt::LoopForever(_, b) => {
                record_escapes_in_stmts(b, fresh_vecs, buf_origin);
            }
            Stmt::While(c, b) => {
                record_escapes_in_expr(c, fresh_vecs, buf_origin);
                record_escapes_in_stmts(b, fresh_vecs, buf_origin);
            }
            Stmt::Labeled(_, inner) => {
                record_escapes_in_stmts(
                    std::slice::from_ref(inner.as_ref()),
                    fresh_vecs,
                    buf_origin,
                );
            }
            Stmt::Switch(d, cases) => {
                record_escapes_in_expr(d, fresh_vecs, buf_origin);
                for c in cases {
                    for t in &c.tests {
                        record_escapes_in_expr(t, fresh_vecs, buf_origin);
                    }
                    record_escapes_in_stmts(&c.body, fresh_vecs, buf_origin);
                }
            }
            Stmt::Return(Some(e)) | Stmt::Throw(e) => {
                record_escapes_in_expr(e, fresh_vecs, buf_origin);
            }
            Stmt::TryCatch { body, handler, .. } => {
                record_escapes_in_stmts(body, fresh_vecs, buf_origin);
                record_escapes_in_stmts(handler, fresh_vecs, buf_origin);
            }
            _ => {}
        }
    }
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
        self.known_lt
            .retain(|(a, b)| !expr_reads_ident(a, ident) && !expr_reads_ident(b, ident));
        self.sub_defs.remove(ident);
        self.sub_defs
            .retain(|_, (s, x)| !expr_reads_ident(s, ident) && !expr_reads_ident(x, ident));
        self.nonneg_u32.remove(ident);
        self.fresh_vecs.remove(ident);
        self.buf_origin.remove(ident);
        self.ta_bufs.remove(ident);
        self.slice_buf_vars.remove(ident);
        self.slice_off_vars.remove(ident);
    }

    fn invalidate_all(&mut self, idents: &HashSet<String>) {
        for ident in idents {
            self.invalidate(ident);
        }
    }

    fn invalidate_member_les(&mut self) {
        self.known_le
            .retain(|(a, b)| !expr_has_member(a) && !expr_has_member(b));
        self.known_lt
            .retain(|(a, b)| !expr_has_member(a) && !expr_has_member(b));
        self.sub_defs
            .retain(|_, (s, x)| !expr_has_member(s) && !expr_has_member(x));
    }

    fn record_escapes_expr(&mut self, expr: &Expr) {
        record_escapes_in_expr(expr, &mut self.fresh_vecs, &self.buf_origin);
    }

    fn record_escapes_stmts(&mut self, stmts: &[Stmt]) {
        record_escapes_in_stmts(stmts, &mut self.fresh_vecs, &self.buf_origin);
    }

    fn record_le(&mut self, a: Expr, b: Expr) {
        if a == b || expr_has_side_effect(&a) || expr_has_side_effect(&b) {
            return;
        }
        if !self.known_le.iter().any(|(x, y)| x == &a && y == &b) {
            self.known_le.push((a, b));
        }
    }

    fn record_lt(&mut self, a: Expr, b: Expr) {
        if a == b || expr_has_side_effect(&a) || expr_has_side_effect(&b) {
            return;
        }
        if !self.known_lt.iter().any(|(x, y)| x == &a && y == &b) {
            self.known_lt.push((a.clone(), b.clone()));
        }
        self.record_le(a, b);
    }

    fn record_cond_true(&mut self, cond: &Expr) {
        match cond {
            Expr::Binary(BinOp::And, l, r) => {
                self.record_cond_true(l);
                self.record_cond_true(r);
            }
            Expr::Binary(BinOp::Le, l, r) => {
                self.record_le((**l).clone(), (**r).clone());
                if exact_u32(l) == Some(0) {
                    if let Expr::Ident(id) = r.as_ref() {
                        self.nonneg_u32.insert(id.clone());
                    }
                }
            }
            Expr::Binary(BinOp::Lt, l, r) => {
                self.record_lt((**l).clone(), (**r).clone());
            }
            Expr::Binary(BinOp::Ge, l, r) => {
                self.record_le((**r).clone(), (**l).clone());
                if exact_u32(r) == Some(0) {
                    if let Expr::Ident(id) = l.as_ref() {
                        self.nonneg_u32.insert(id.clone());
                    }
                }
            }
            Expr::Binary(BinOp::Gt, l, r) => {
                self.record_lt((**r).clone(), (**l).clone());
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
        if let (Some(ca), Some(cb)) = (exact_u64(a), exact_u64(b)) {
            if ca <= cb {
                return true;
            }
        }
        if exact_u32(a) == Some(0) {
            if let Expr::Ident(id) = b {
                if self.nonneg_u32.contains(id) {
                    return true;
                }
            }
        }
        if self.known_le.iter().any(|(x, y)| x == a && y == b) {
            return true;
        }
        if self.known_le.iter().any(|(x, mid)| {
            x == a
                && (self.known_le.iter().any(|(m2, y)| m2 == mid && y == b)
                    || exact_u64(mid)
                        .zip(exact_u64(b))
                        .is_some_and(|(cm, cb)| cm <= cb))
        }) {
            return true;
        }
        // `x + y <= b` when `d = s - x` (with `x <= s`) and `y <= d` and `s <= b`.
        if let Expr::Binary(BinOp::Add, l, r) = a {
            for (d_id, (s, x)) in &self.sub_defs {
                let d_expr = Expr::Ident(d_id.clone());
                let matched = (l.as_ref() == x && self.proves_le(r, &d_expr))
                    || (r.as_ref() == x && self.proves_le(l, &d_expr));
                if matched && self.proves_le(x, s) && self.proves_le(s, b) {
                    return true;
                }
            }
        }
        // `(x + y) - d <= b` when `0 <= d` and `x + y <= b`.
        if let Expr::Binary(BinOp::Sub, l, r) = a {
            if self.proves_le(&Expr::Num(0.0), r) && self.proves_le(l, b) {
                return true;
            }
        }
        false
    }

    fn proves_guard(&self, g: &Expr) -> bool {
        match g {
            Expr::Binary(BinOp::Le, l, r) => self.proves_le(l, r),
            Expr::Binary(BinOp::Lt, l, r) => {
                self.known_lt
                    .iter()
                    .any(|(x, y)| x == l.as_ref() && y == r.as_ref())
                    || self
                        .known_lt
                        .iter()
                        .any(|(x, mid)| x == l.as_ref() && self.proves_le(mid, r))
            }
            _ => false,
        }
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
        if !matches!(rhs, Expr::Ident(_)) {
            self.record_escapes_expr(rhs);
        }
        let (is_fresh_alloc, is_direct_ta) = is_fresh_ta_alloc_expr(rhs);
        let derived_origin: Option<String> = if is_fresh_alloc {
            Some(id.to_owned())
        } else if let Expr::Member(obj, prop) = rhs {
            if prop == "buf" {
                if let Expr::Ident(v) = obj.as_ref() {
                    if self.fresh_vecs.contains(v) {
                        Some(v.clone())
                    } else {
                        None
                    }
                } else {
                    None
                }
            } else {
                None
            }
        } else if let Expr::Ident(src) = rhs {
            self.buf_origin.get(src).cloned()
        } else {
            None
        };
        let is_ta_buf = is_direct_ta
            || matches!(rhs, Expr::Member(obj, prop) if prop == "buf" && matches!(obj.as_ref(), Expr::Ident(_)))
            || matches!(rhs, Expr::Ident(src) if self.ta_bufs.contains(src));
        let is_slice_buf = matches!(
            rhs,
            Expr::Member(obj, prop)
                if matches!(obj.as_ref(), Expr::Ident(_))
                    && (prop == rcgjs_object::ptr::BUF || prop == "buf")
        ) || matches!(rhs, Expr::Ident(src) if self.slice_buf_vars.contains(src));
        let is_slice_off = matches!(
            rhs,
            Expr::Member(obj, prop)
                if matches!(obj.as_ref(), Expr::Ident(_))
                    && (prop == rcgjs_object::ptr::OFF || prop == "off")
        ) || matches!(rhs, Expr::Ident(src) if self.slice_off_vars.contains(src));
        let sub_def: Option<(Expr, Expr)> = {
            let inner = match rhs {
                Expr::Binary(BinOp::UShr | BinOp::BitOr, l, r) if exact_u32(r) == Some(0) => {
                    l.as_ref()
                }
                other => other,
            };
            match inner {
                Expr::Binary(BinOp::Sub, sl, sr)
                    if !expr_has_side_effect(sl)
                        && !expr_has_side_effect(sr)
                        && !expr_reads_ident(sl, id)
                        && !expr_reads_ident(sr, id) =>
                {
                    Some(((**sl).clone(), (**sr).clone()))
                }
                _ => None,
            }
        };
        let is_nonneg_u32 = c_val.is_some()
            || matches!(rhs, Expr::Binary(BinOp::UShr, _, _))
            || matches!(
                rhs,
                Expr::Binary(BinOp::BitAnd, l, r)
                    if exact_u32(l).is_some_and(|c| c <= 0x7fff_ffff)
                        || exact_u32(r).is_some_and(|c| c <= 0x7fff_ffff)
            )
            || matches!(rhs, Expr::Ident(src) if self.nonneg_u32.contains(src));
        self.invalidate(id);
        if let Some(sd) = sub_def {
            self.sub_defs.insert(id.to_owned(), sd);
        }
        if is_nonneg_u32 {
            self.nonneg_u32.insert(id.to_owned());
        }
        if is_fresh_alloc {
            self.fresh_vecs.insert(id.to_owned());
        }
        if let Some(orig) = derived_origin {
            if is_direct_ta || matches!(rhs, Expr::Member(..) | Expr::Ident(_)) {
                self.buf_origin.insert(id.to_owned(), orig);
            }
        }
        if is_ta_buf {
            self.ta_bufs.insert(id.to_owned());
        }
        if is_slice_buf {
            self.slice_buf_vars.insert(id.to_owned());
        }
        if is_slice_off {
            self.slice_off_vars.insert(id.to_owned());
        }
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
    let mut fn_idents = HashSet::new();
    for s in stmts.iter() {
        jsast::visit_idents(s, &mut |id| {
            fn_idents.insert(id.to_owned());
        });
    }
    let allow_arraybuffer = !fn_idents.contains("ArrayBuffer");
    let mut env = VersionEnv::default();
    version_loops_in_block(stmts, &mut env, allow_arraybuffer);
}

fn all_writes_are_nonneg_u32_stmts(stmts: &[Stmt], var: &str) -> bool {
    let mut saw = false;
    let mut ok = true;
    struct S<'a>(&'a str, &'a mut bool, &'a mut bool);
    impl Visit for S<'_> {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            if *self.2 && !matches!(stmt, Stmt::FunctionDecl { .. }) {
                jsast::walk_stmt(self, stmt);
            }
        }
        fn visit_expr(&mut self, expr: &Expr) {
            if !*self.2 || matches!(expr, Expr::Arrow(..)) {
                return;
            }
            match expr {
                Expr::Assign(lhs, rhs) if matches!(lhs.as_ref(), Expr::Ident(id) if id == self.0) =>
                {
                    *self.1 = true;
                    let nonneg = exact_u32(rhs).is_some()
                        || matches!(rhs.as_ref(), Expr::Binary(BinOp::UShr, _, _))
                        || matches!(
                            rhs.as_ref(),
                            Expr::Binary(BinOp::BitAnd, l, r)
                                if exact_u32(l).is_some_and(|c| c <= 0x7fff_ffff)
                                    || exact_u32(r).is_some_and(|c| c <= 0x7fff_ffff)
                        );
                    if !nonneg {
                        *self.2 = false;
                        return;
                    }
                }
                Expr::CompoundAssign(_, lhs, _) if matches!(lhs.as_ref(), Expr::Ident(id) if id == self.0) =>
                {
                    *self.2 = false;
                    return;
                }
                _ => {}
            }
            jsast::walk_expr(self, expr);
        }
    }
    S(var, &mut saw, &mut ok).visit_stmts(stmts);
    saw && ok
}

fn collect_simple_branch_assigns(stmts: &[Stmt]) -> Option<HashMap<String, Expr>> {
    let mut map = HashMap::new();
    for s in stmts {
        match s {
            Stmt::ExprStmt(Expr::Assign(lhs, rhs)) => {
                let Expr::Ident(id) = lhs.as_ref() else {
                    return None;
                };
                if expr_has_side_effect(rhs) {
                    return None;
                }
                map.insert(id.clone(), rhs.as_ref().clone());
            }
            _ => return None,
        }
    }
    Some(map)
}

fn build_inner_loop_env(
    pre_loop_env: &VersionEnv,
    post_env: &VersionEnv,
    loop_stmt: &Stmt,
    extra_guard: Option<&Expr>,
    written: &HashSet<String>,
) -> VersionEnv {
    let mut inner_env = post_env.clone();
    if let Some(g) = extra_guard {
        let mut g_env = pre_loop_env.clone();
        g_env.record_cond_true(g);
        for (a, b) in &g_env.known_le {
            if !written
                .iter()
                .any(|w| expr_reads_ident(a, w) || expr_reads_ident(b, w))
            {
                inner_env.record_le(a.clone(), b.clone());
            }
        }
        for (a, b) in &g_env.known_lt {
            if !written
                .iter()
                .any(|w| expr_reads_ident(a, w) || expr_reads_ident(b, w))
            {
                inner_env.record_lt(a.clone(), b.clone());
            }
        }
    }
    if let Some(lp) = loop_stmt.as_loop() {
        for w in written {
            if pre_loop_env.nonneg_u32.contains(w) && all_writes_are_nonneg_u32_stmts(lp.body, w) {
                inner_env.nonneg_u32.insert(w.clone());
            }
        }
        // If loop is `while ((iv + C >>> 0) < bound)` (or `while (iv < bound)`), record `0 <= iv`
        // and `iv <= bound` (and `iv + C < bound` when single-step and `bound <= i32::MAX - C`)
        // inside the body when `extra_guard` or `pre_loop_env` proves `0 <= iv`.
        if let Some(Expr::Binary(BinOp::Lt, l, r)) = lp.cond {
            let iv_opt = match l.as_ref() {
                Expr::Ident(iv) => Some((iv.clone(), 0u32)),
                Expr::Binary(BinOp::UShr | BinOp::BitOr, inner, z) if exact_u32(z) == Some(0) => {
                    match inner.as_ref() {
                        Expr::Binary(BinOp::Add, al, ar) => match (al.as_ref(), ar.as_ref()) {
                            (Expr::Ident(iv), c) | (c, Expr::Ident(iv)) => {
                                exact_u32(c).map(|k| (iv.clone(), k))
                            }
                            _ => None,
                        },
                        _ => None,
                    }
                }
                _ => None,
            };
            if let Some((iv, c_off)) = iv_opt {
                if !written.iter().any(|w| expr_reads_ident(r, w)) {
                    let iv_e = Expr::Ident(iv.clone());
                    let iv_nonneg = pre_loop_env.proves_le(&Expr::Num(0.0), &iv_e)
                        || extra_guard.is_some_and(|g| {
                            let mut ge = VersionEnv::default();
                            ge.record_cond_true(g);
                            ge.proves_le(&Expr::Num(0.0), &iv_e)
                        });
                    if iv_nonneg {
                        inner_env.nonneg_u32.insert(iv.clone());
                        inner_env.record_le(iv_e.clone(), (**r).clone());
                        if c_off > 0 && c_off <= 0x7fff_ffff {
                            let max_bound = Expr::Num(f64::from(0x7fff_ffffu32 - c_off));
                            if inner_env.proves_le(r, &max_bound)
                                && super::unroll::max_step_writes_per_iter(lp.body, &iv, 1)
                                    == Some(1)
                            {
                                let iv_plus_c = Expr::Binary(
                                    BinOp::Add,
                                    Box::new(iv_e),
                                    Box::new(Expr::Num(f64::from(c_off))),
                                );
                                inner_env.record_lt(iv_plus_c.clone(), (**r).clone());
                                inner_env
                                    .record_le(iv_plus_c, Expr::Num(f64::from(0x7fff_ffffu32)));
                            }
                        }
                    }
                }
            }
        }
    }
    inner_env
}

#[allow(
    clippy::too_many_lines,
    reason = "tracks VersionEnv flow across all JS statement forms with outer-first loop versioning"
)]
fn version_loops_in_block(stmts: &mut [Stmt], env: &mut VersionEnv, allow_arraybuffer: bool) {
    let Some(last_loop) = stmts
        .iter()
        .rposition(|s| super::util::stmts_have_loop(std::slice::from_ref(s)))
    else {
        return;
    };
    let no_assigned: HashSet<String> = HashSet::new();
    for i in 0..=last_loop {
        if stmts[i].as_loop().is_some() {
            let pre_loop_env = env.clone();
            let mut w = HashSet::new();
            let has_nested = if let Some(lp) = stmts[i].as_loop() {
                if lp.cond.is_some_and(expr_has_non_panic_call)
                    || stmts_have_non_panic_call(lp.body)
                {
                    env.invalidate_member_les();
                } else {
                    let mut prop_w = HashSet::new();
                    if let Some(c) = lp.cond {
                        collect_any_prop_name_writes_expr(c, &mut prop_w);
                    }
                    collect_any_prop_name_writes_stmts(lp.body, &mut prop_w);
                    if !prop_w.is_empty() || stmts_have_index_write(lp.body) {
                        env.invalidate_member_les();
                    }
                }
                if let Some(c) = lp.cond {
                    env.record_escapes_expr(c);
                    collect_written_idents_expr(c, &mut w);
                }
                env.record_escapes_stmts(lp.body);
                collect_written_idents_stmts_with(lp.body, &mut w, WriteScanMode::NON_DIVERGING);
                env.invalidate_all(&w);
                super::util::stmts_have_loop(lp.body)
            } else {
                false
            };

            // Try outer-first versioning when the loop has nested loops: outer pre-loop guards
            // (e.g. `s <= $hl_0`, `32767 < prev$$l`) then dominate inner loops, avoiding redundant
            // inner-loop duplication and per-iteration guard checks!
            if has_nested {
                if let Some(mut versioned) =
                    try_version_loop_at(stmts, i, &pre_loop_env, allow_arraybuffer)
                {
                    match &mut versioned {
                        Stmt::If(guard, fast_stmts, _) => {
                            if let Some(fast_lp) = fast_stmts.last_mut() {
                                let mut inner_env = build_inner_loop_env(
                                    &pre_loop_env,
                                    env,
                                    fast_lp,
                                    Some(guard),
                                    &w,
                                );
                                if let Some(lp) = fast_lp.as_loop_mut() {
                                    version_loops_in_block(
                                        lp.body,
                                        &mut inner_env,
                                        allow_arraybuffer,
                                    );
                                }
                            }
                        }
                        Stmt::Block(fast_stmts) => {
                            if let Some(fast_lp) = fast_stmts.last_mut() {
                                let mut inner_env =
                                    build_inner_loop_env(&pre_loop_env, env, fast_lp, None, &w);
                                if let Some(lp) = fast_lp.as_loop_mut() {
                                    version_loops_in_block(
                                        lp.body,
                                        &mut inner_env,
                                        allow_arraybuffer,
                                    );
                                }
                            }
                        }
                        other => {
                            let mut inner_env =
                                build_inner_loop_env(&pre_loop_env, env, other, None, &w);
                            if let Some(lp) = other.as_loop_mut() {
                                version_loops_in_block(lp.body, &mut inner_env, allow_arraybuffer);
                            }
                        }
                    }
                    stmts[i] = versioned;
                    continue;
                }
                let mut inner_env = build_inner_loop_env(&pre_loop_env, env, &stmts[i], None, &w);
                if let Some(lp) = stmts[i].as_loop_mut() {
                    version_loops_in_block(lp.body, &mut inner_env, allow_arraybuffer);
                }
            }
            if let Some(versioned) = try_version_loop_at(stmts, i, &pre_loop_env, allow_arraybuffer)
            {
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
                    env.record_escapes_expr(lhs);
                    env.record_escapes_expr(rhs);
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
                    version_loops_in_block(a, &mut a_env, allow_arraybuffer);
                }
                if let Some(b) = b {
                    let b_div = stmts_definitely_diverge(b);
                    if super::util::stmts_have_loop(b) {
                        let mut b_env = env.clone();
                        b_env.record_cond_false(cond);
                        version_loops_in_block(b, &mut b_env, allow_arraybuffer);
                    }
                    if b_div && !a_div {
                        env.record_cond_true(cond);
                    } else if a_div && !b_div {
                        env.record_cond_false(cond);
                    }
                    let join_info: Vec<(String, Option<u32>, Vec<Expr>, bool)> = {
                        let min_pair = match &*cond {
                            Expr::Binary(BinOp::Lt | BinOp::Le, l, r) => {
                                Some((l.as_ref(), r.as_ref()))
                            }
                            Expr::Binary(BinOp::Gt | BinOp::Ge, l, r) => {
                                Some((r.as_ref(), l.as_ref()))
                            }
                            _ => None,
                        };
                        if let (Some(tm), Some(em)) = (
                            collect_simple_branch_assigns(a),
                            collect_simple_branch_assigns(b),
                        ) {
                            tm.iter()
                                .filter_map(|(v, tv)| {
                                    let ev = em.get(v)?;
                                    if tv == ev {
                                        if let Some(c) = exact_u32(tv) {
                                            return Some((v.clone(), Some(c), Vec::new(), true));
                                        }
                                        let reads_written = tm
                                            .keys()
                                            .chain(em.keys())
                                            .any(|k| expr_reads_ident(tv, k));
                                        if !reads_written && env.proves_le(&Expr::Num(0.0), tv) {
                                            return Some((v.clone(), None, vec![tv.clone()], true));
                                        }
                                    }
                                    if let Some((lo_e, hi_e)) = min_pair {
                                        if tv == lo_e && ev == hi_e {
                                            let nonneg = (exact_u32(lo_e).is_some()
                                                || env.proves_le(&Expr::Num(0.0), lo_e))
                                                && (exact_u32(hi_e).is_some()
                                                    || env.proves_le(&Expr::Num(0.0), hi_e));
                                            return Some((
                                                v.clone(),
                                                None,
                                                vec![lo_e.clone(), hi_e.clone()],
                                                nonneg,
                                            ));
                                        }
                                    }
                                    None
                                })
                                .collect()
                        } else {
                            Vec::new()
                        }
                    };
                    env.record_escapes_stmts(a);
                    env.record_escapes_stmts(b);
                    collect_written_idents_stmts_with(a, &mut w, WriteScanMode::NON_DIVERGING);
                    collect_written_idents_stmts_with(b, &mut w, WriteScanMode::NON_DIVERGING);
                    if (!a_div && stmts_have_non_panic_call(a))
                        || (!b_div && stmts_have_non_panic_call(b))
                    {
                        env.invalidate_member_les();
                    }
                    env.invalidate_all(&w);
                    for (v, common_const, le_bounds, is_nonneg) in join_info {
                        if let Some(c) = common_const {
                            env.active_consts.insert(v.clone(), c);
                        }
                        if is_nonneg {
                            env.nonneg_u32.insert(v.clone());
                        }
                        for bnd in le_bounds {
                            if !w.iter().any(|id| expr_reads_ident(&bnd, id)) {
                                env.record_le(Expr::Ident(v.clone()), bnd);
                            }
                        }
                    }
                } else if a_div {
                    env.record_cond_false(cond);
                } else {
                    env.record_escapes_stmts(a);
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
                        version_loops_in_block(&mut c.body, &mut c_env, allow_arraybuffer);
                    }
                    collect_written_idents_stmts_with(
                        &c.body,
                        &mut w,
                        WriteScanMode::NON_DIVERGING,
                    );
                }
                env.invalidate_all(&w);
            }
            Stmt::Block(b) => version_loops_in_block(b, env, allow_arraybuffer),
            Stmt::Labeled(_, inner) => match inner.as_mut() {
                Stmt::Block(b) => {
                    let mut w = HashSet::new();
                    collect_written_idents_stmts_with(b, &mut w, WriteScanMode::ALL);
                    if super::util::stmts_have_loop(b) {
                        let mut b_env = env.clone();
                        version_loops_in_block(b, &mut b_env, allow_arraybuffer);
                    }
                    env.invalidate_all(&w);
                }
                other => {
                    if super::util::stmts_have_loop(std::slice::from_ref(other)) {
                        let mut inner_env = env.clone();
                        version_loops_in_block(
                            std::slice::from_mut(other),
                            &mut inner_env,
                            allow_arraybuffer,
                        );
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
                    version_loops_in_block(body, &mut b_env, allow_arraybuffer);
                }
                let mut w = HashSet::new();
                collect_written_idents_stmts_with(body, &mut w, WriteScanMode::ALL);
                env.invalidate_all(&w);
                if super::util::stmts_have_loop(handler) {
                    let mut h_env = env.clone();
                    version_loops_in_block(handler, &mut h_env, allow_arraybuffer);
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
    iv_alias: Option<&str>,
    local_defs: &HashMap<String, Expr>,
    assigned_in_loop: &HashSet<String>,
) -> Option<BaseIvShape> {
    let is_iv = |name: &str| name == iv || iv_alias == Some(name);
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
                if is_iv(v) && !is_iv(b) && !assigned_in_loop.contains(b) =>
            {
                Some(b.clone())
            }
            (Expr::Ident(v), Expr::Ident(b))
                if is_iv(v) && !is_iv(b) && !assigned_in_loop.contains(b) =>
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
    if scale == 1 && offset <= i64::from(c.cond_offset) {
        // `iv + offset <= iv + cond_offset < bound <= len`
        if c.bound != *len {
            guards.push(Expr::Binary(
                BinOp::Le,
                Box::new(c.bound.clone()),
                Box::new(len.clone()),
            ));
        }
        if c.cond_offset == 0 && max_off > 0 {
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
            if exact_u32(len).is_none_or(|c| c > i32::MAX as u32) {
                guards.push(Expr::Binary(
                    BinOp::Le,
                    Box::new(len.clone()),
                    Box::new(Expr::Num(f64::from(i32::MAX))),
                ));
            }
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
            // Drop `bound <= inv + len` when both `0 <= inv` and `bound <= len` are already present.
            if let Expr::Binary(BinOp::Add, rl, rr) = r.as_ref() {
                let has_nonneg_rl = max_le.iter().any(|(e, _)| e == rl.as_ref());
                let has_l_le_rr = all_guards
                    .iter()
                    .any(|og| matches!(og, Expr::Binary(BinOp::Le, ol, or) if ol == l && or == rr));
                if has_nonneg_rl && has_l_le_rr {
                    continue;
                }
            }
        }
        if !deduped.contains(g) {
            deduped.push(g.clone());
        }
    }
    deduped
}

/// Returns `true` if every normal exit (`break` of the innermost `for (;;)` loop) is preceded
/// in its path by an assignment to `dst`. Conservative (returns `false` on nested breaks/loops).
fn loop_forever_definitely_assigns_before_break(stmts: &[Stmt], dst: &str) -> bool {
    fn check_block(stmts: &[Stmt], dst: &str, assigned: bool) -> bool {
        let mut cur = assigned;
        for s in stmts {
            match s {
                Stmt::ExprStmt(Expr::Assign(lhs, _)) => {
                    if matches!(lhs.as_ref(), Expr::Ident(id) if id == dst) {
                        cur = true;
                    }
                }
                Stmt::Break(None) => return cur,
                Stmt::Break(Some(_)) | Stmt::Return(_) | Stmt::Throw(_) => return true,
                Stmt::Continue(_) => return true,
                Stmt::If(_, a, b) => {
                    if !check_block(a, dst, cur) {
                        return false;
                    }
                    if let Some(eb) = b {
                        if !check_block(eb, dst, cur) {
                            return false;
                        }
                    }
                }
                Stmt::Block(b) => {
                    if !check_block(b, dst, cur) {
                        return false;
                    }
                }
                Stmt::LoopForever(..)
                | Stmt::While(..)
                | Stmt::Switch(..)
                | Stmt::TryCatch { .. } => {
                    return false;
                }
                _ => {}
            }
        }
        true
    }
    check_block(stmts, dst, false)
}

/// Detects loop-carried variables `v` initialized to a constant `init_c` before the loop whose
/// every write inside the loop assigns either `v` itself or a local `x` dominated by a diverging
/// exit `if (x > cap) { break/return/throw }` (e.g. `l` in `fflate/dflt`'s match-chain loop:
/// initialized to `2`, only updated from `nl` after `if (nl > $v271) break;`).
/// Soundly establishes `0 <= v <= max(init_c, cap)` on every iteration (assuming `0 <= cap`).
pub(super) fn detect_loop_upper_bounds(
    enclosing: &[Stmt],
    loop_idx: usize,
    body: &[Stmt],
    assigned_in_loop: &HashSet<String>,
    pre_loop_consts: &HashMap<String, u32>,
) -> HashMap<String, (u32, Expr)> {
    let mut out = HashMap::new();
    for var in assigned_in_loop {
        let Some(init_c) = super::unroll::find_prior_const_init(enclosing, loop_idx, var)
            .or_else(|| pre_loop_consts.get(var).copied())
        else {
            continue;
        };
        if init_c > 0x7fff_ffff {
            continue;
        }
        // Check that every non-self write to `var` flows through locals bounded by one invariant `cap`.
        let mut cap_found: Option<Expr> = None;
        let mut ok = true;
        fn scan_stmts(
            stmts: &[Stmt],
            var: &str,
            assigned: &HashSet<String>,
            bounded_locals: &mut HashMap<String, Expr>,
            cap_found: &mut Option<Expr>,
            ok: &mut bool,
        ) {
            for s in stmts {
                if !*ok {
                    return;
                }
                match s {
                    Stmt::ExprStmt(Expr::Assign(lhs, rhs)) => {
                        if let Expr::Ident(dst) = lhs.as_ref() {
                            if dst == var {
                                match rhs.as_ref() {
                                    Expr::Ident(src) if src == var => {}
                                    Expr::Ident(src) => {
                                        if let Some(c) = bounded_locals.get(src) {
                                            if let Some(prev) = cap_found {
                                                if prev != c {
                                                    *ok = false;
                                                }
                                            } else {
                                                *cap_found = Some(c.clone());
                                            }
                                        } else {
                                            *ok = false;
                                        }
                                    }
                                    _ => *ok = false,
                                }
                            } else if let Expr::Ident(src) = rhs.as_ref() {
                                if src == var {
                                    // `l$1 = l` preserves `var`'s own bound; track via sentinel or
                                    // existing cap if we see another branch.
                                    if let Some(c) = cap_found.as_ref() {
                                        bounded_locals.insert(dst.clone(), c.clone());
                                    } else {
                                        // Use `Ident(var)` marker to mean "equal to `var` itself".
                                        bounded_locals
                                            .insert(dst.clone(), Expr::Ident(var.to_owned()));
                                    }
                                } else if let Some(c) = bounded_locals.get(src).cloned() {
                                    bounded_locals.insert(dst.clone(), c);
                                } else {
                                    bounded_locals.remove(dst);
                                }
                            } else {
                                bounded_locals.remove(dst);
                            }
                        }
                    }
                    Stmt::If(cond, a, b) => {
                        let a_exits = super::util::stmts_definitely_exit_loop(a, None);
                        // Match `if (x > cap) { diverge/break }` -> in else/fallthrough `x <= cap`!
                        let else_bound: Option<(String, Expr)> = match cond {
                            Expr::Binary(BinOp::Gt, l, r) if a_exits => {
                                match (l.as_ref(), r.as_ref()) {
                                    (Expr::Ident(x), cap)
                                        if !expr_has_side_effect(cap)
                                            && !assigned
                                                .iter()
                                                .any(|w| expr_reads_ident(cap, w)) =>
                                    {
                                        Some((x.clone(), cap.clone()))
                                    }
                                    _ => None,
                                }
                            }
                            _ => None,
                        };
                        let mut a_map = bounded_locals.clone();
                        scan_stmts(a, var, assigned, &mut a_map, cap_found, ok);
                        if let Some(eb) = b {
                            let b_exits = super::util::stmts_definitely_exit_loop(eb, None);
                            let mut b_map = bounded_locals.clone();
                            if let Some((x, cap)) = else_bound {
                                b_map.insert(x, cap);
                            }
                            scan_stmts(eb, var, assigned, &mut b_map, cap_found, ok);
                            if a_exits && !b_exits {
                                *bounded_locals = b_map;
                            } else if b_exits && !a_exits {
                                *bounded_locals = a_map;
                            } else {
                                // Join: if a local `l$1` was bound to `cap` in one branch and `var`
                                // (or same `cap`) in the other, it carries `cap` after the `if`!
                                let mut joined = HashMap::new();
                                let keys: HashSet<&String> =
                                    a_map.keys().chain(b_map.keys()).collect();
                                for k in keys {
                                    match (a_map.get(k), b_map.get(k)) {
                                        (Some(ca), Some(cb)) if ca == cb => {
                                            joined.insert(k.clone(), ca.clone());
                                        }
                                        (Some(Expr::Ident(id)), Some(cb)) if id == var => {
                                            joined.insert(k.clone(), cb.clone());
                                        }
                                        (Some(ca), Some(Expr::Ident(id))) if id == var => {
                                            joined.insert(k.clone(), ca.clone());
                                        }
                                        _ => {}
                                    }
                                }
                                *bounded_locals = joined;
                            }
                        } else if a_exits {
                            if let Some((x, cap)) = else_bound {
                                bounded_locals.insert(x, cap);
                            }
                        } else {
                            let mut w = HashSet::new();
                            collect_written_idents_stmts_with(a, &mut w, WriteScanMode::ALL);
                            bounded_locals.retain(|k, _| !w.contains(k));
                        }
                    }
                    Stmt::Block(b) => scan_stmts(b, var, assigned, bounded_locals, cap_found, ok),
                    Stmt::Labeled(_, inner) => scan_stmts(
                        std::slice::from_ref(inner.as_ref()),
                        var,
                        assigned,
                        bounded_locals,
                        cap_found,
                        ok,
                    ),
                    Stmt::LoopForever(_, b) | Stmt::While(_, b) => {
                        let is_forever = matches!(s, Stmt::LoopForever(..));
                        let mut w = HashSet::new();
                        collect_written_idents_stmts_with(b, &mut w, WriteScanMode::ALL);
                        if w.contains(var) {
                            *ok = false;
                            return;
                        }
                        let mut preserved: HashMap<String, Expr> = bounded_locals
                            .iter()
                            .filter(|(k, _)| !w.contains(*k))
                            .map(|(k, v)| (k.clone(), v.clone()))
                            .collect();
                        // Propagate assignments `dst = src` inside an inner `for (;;)` loop when
                        // `src` is an invariant bounded local (e.g. `l$1 = nl; break;` at the exit
                        // of `fflate/dflt`'s `j$2 < mmd` scan loop) and `dst` is definitely written
                        // on every loop exit.
                        if is_forever && !preserved.is_empty() {
                            struct InnerWrites<'a> {
                                var: &'a str,
                                preserved: &'a HashMap<String, Expr>,
                                writes: HashMap<String, Option<Expr>>,
                            }
                            impl Visit for InnerWrites<'_> {
                                fn visit_stmt(&mut self, stmt: &Stmt) {
                                    if !matches!(stmt, Stmt::FunctionDecl { .. }) {
                                        jsast::walk_stmt(self, stmt);
                                    }
                                }
                                fn visit_expr(&mut self, expr: &Expr) {
                                    if matches!(expr, Expr::Arrow(..)) {
                                        return;
                                    }
                                    match expr {
                                        Expr::Assign(lhs, rhs) => {
                                            if let Expr::Ident(dst) = lhs.as_ref() {
                                                let bound = match rhs.as_ref() {
                                                    Expr::Ident(src) if src == dst => None,
                                                    Expr::Ident(src) if src == self.var => {
                                                        Some(Some(Expr::Ident(self.var.to_owned())))
                                                    }
                                                    Expr::Ident(src) => {
                                                        Some(self.preserved.get(src).cloned())
                                                    }
                                                    _ => Some(None),
                                                };
                                                if let Some(b_opt) = bound {
                                                    self.writes
                                                        .entry(dst.clone())
                                                        .and_modify(|cur| {
                                                            match (cur.as_ref(), &b_opt) {
                                                                (Some(a), Some(b)) if a == b => {}
                                                                (
                                                                    Some(Expr::Ident(id)),
                                                                    Some(b),
                                                                ) if id == self.var => {
                                                                    *cur = Some(b.clone());
                                                                }
                                                                (
                                                                    Some(_),
                                                                    Some(Expr::Ident(id)),
                                                                ) if id == self.var => {}
                                                                _ => *cur = None,
                                                            }
                                                        })
                                                        .or_insert(b_opt);
                                                }
                                            }
                                        }
                                        Expr::CompoundAssign(_, lhs, _) => {
                                            if let Expr::Ident(dst) = lhs.as_ref() {
                                                self.writes.insert(dst.clone(), None);
                                            }
                                        }
                                        _ => {}
                                    }
                                    jsast::walk_expr(self, expr);
                                }
                            }
                            let mut iw = InnerWrites {
                                var,
                                preserved: &preserved,
                                writes: HashMap::new(),
                            };
                            iw.visit_stmts(b);
                            for (dst, cap_opt) in iw.writes {
                                if let Some(cap) = cap_opt {
                                    if loop_forever_definitely_assigns_before_break(b, &dst) {
                                        preserved.insert(dst, cap);
                                    }
                                }
                            }
                        }
                        *bounded_locals = preserved;
                    }
                    _ => {}
                }
            }
        }
        let mut bounded_locals = HashMap::new();
        scan_stmts(
            body,
            var,
            assigned_in_loop,
            &mut bounded_locals,
            &mut cap_found,
            &mut ok,
        );
        if ok {
            if let Some(cap) = cap_found {
                if !matches!(&cap, Expr::Ident(id) if id == var) {
                    out.insert(var.clone(), (init_c, cap));
                }
            }
        }
    }
    out
}

fn try_version_loop_at(
    enclosing: &[Stmt],
    loop_idx: usize,
    pre_loop_env: &VersionEnv,
    allow_arraybuffer: bool,
) -> Option<Stmt> {
    let lp = enclosing[loop_idx].as_loop()?;
    let body = lp.body;
    let body_stmts = count_stmts(body);
    if body_stmts > 250 {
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
    let loop_upper_bounds = detect_loop_upper_bounds(
        enclosing,
        loop_idx,
        body,
        &assigned_in_loop,
        &pre_loop_env.active_consts,
    );
    let loop_nonneg_u32: HashSet<String> = pre_loop_env
        .nonneg_u32
        .iter()
        .filter(|v| !assigned_in_loop.contains(*v) || all_writes_are_nonneg_u32_stmts(body, v))
        .cloned()
        .collect();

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
        pre_loop_env,
        loop_masked: &loop_masked,
        loop_upper_bounds: &loop_upper_bounds,
        loop_nonneg_u32: &loop_nonneg_u32,
        assigned_in_loop: &assigned_in_loop,
        entry_non_null: &entry_non_null,
        loop_has_call,
        prop_writes_in_loop: &prop_writes_in_loop,
        loop_has_index_write,
        all_guards: Vec::new(),
        removed: 0,
        used_counter: false,
        in_branch: false,
        smi_narrow_bases: HashMap::new(),
    };

    let fast_body = fast_loop.as_loop_mut()?.body;
    let mut local_defs: HashMap<String, Expr> = HashMap::new();
    let mut ge_inv: Vec<(String, String)> = Vec::new();
    let mut le_inv: Vec<(String, String)> = Vec::new();
    stripper.strip_in_block(fast_body, &mut local_defs, &mut ge_inv, &mut le_inv);

    if stripper.removed == 0 || (body_stmts > 180 && stripper.removed < 4) {
        return None;
    }

    if let Some(ref c) = counter {
        if c.is_countdown && stripper.used_counter {
            // Ensure countdown `end` is an exact Smi integer (`<= 2^31 - 1`) so `end - 1 ..= 0`
            // never wraps `>>> 0` or hits non-integer float steps.
            stripper.all_guards.push(Expr::Binary(
                BinOp::StrictEq,
                Box::new(jsast::i32_wrap(c.bound.clone())),
                Box::new(c.bound.clone()),
            ));
        } else if c.cond_offset > 0 && stripper.used_counter {
            // Ensure `iv + cond_offset >>> 0 < bound` never wraps `u32` or overflows `i32`.
            let iv_e = Expr::Ident(c.iv.clone());
            stripper.all_guards.push(Expr::Binary(
                BinOp::Le,
                Box::new(Expr::Num(0.0)),
                Box::new(iv_e.clone()),
            ));
            stripper.all_guards.push(Expr::Binary(
                BinOp::StrictEq,
                Box::new(jsast::i32_wrap(iv_e.clone())),
                Box::new(iv_e),
            ));
            stripper.all_guards.push(Expr::Binary(
                BinOp::Le,
                Box::new(Expr::Num(0.0)),
                Box::new(c.bound.clone()),
            ));
            stripper.all_guards.push(Expr::Binary(
                BinOp::Le,
                Box::new(c.bound.clone()),
                Box::new(Expr::Num(f64::from(0x7fff_ffffu32 - c.cond_offset))),
            ));
        }
    }

    if !stripper.smi_narrow_bases.is_empty() {
        if let Some(ref c) = counter {
            if !c.is_countdown && c.cond_offset == 0 {
                smi_narrow_base_iv_in_fast_loop(&mut fast_loop, c, &stripper.smi_narrow_bases);
            }
        }
    }

    let mut fast_stmts = hoist_invariant_ta_reads_in_fast_loop(
        &mut fast_loop,
        &assigned_in_loop,
        loop_has_call,
        &stripper.all_guards,
        pre_loop_env,
    );

    // Drop guards already proven by dominating pre-loop checks (`k.len <= m.len`, `Math.min`, etc.).
    let filtered_guards: Vec<Expr> = stripper
        .all_guards
        .into_iter()
        .filter(|g| !pre_loop_env.proves_guard(g))
        .collect();
    let mut deduped = simplify_guards(filtered_guards);
    if !deduped.is_empty() && allow_arraybuffer {
        rebase_hoisted_slice_offsets_in_fast_loop(
            &mut fast_loop,
            &assigned_in_loop,
            pre_loop_env,
            &mut deduped,
            &mut fast_stmts,
        );
    }
    fast_stmts.push(fast_loop);
    if deduped.is_empty() {
        // Every check proved unconditionally! No versioning needed.
        return if fast_stmts.len() == 1 {
            Some(fast_stmts.remove(0))
        } else {
            Some(Stmt::Block(fast_stmts))
        };
    }

    let mut guard_expr = deduped.remove(0);
    for g in deduped {
        guard_expr = Expr::Binary(BinOp::And, Box::new(guard_expr), Box::new(g));
    }
    Some(Stmt::If(
        guard_expr,
        fast_stmts,
        Some(vec![enclosing[loop_idx].clone()]),
    ))
}

fn stmt_reads_ident_simple(stmt: &Stmt, id: &str) -> bool {
    let mut found = false;
    jsast::visit_idents(stmt, &mut |name| {
        if name == id {
            found = true;
        }
    });
    found
}

pub(super) fn is_assigned_before_read_in_stmts(
    stmts: &[Stmt],
    id: &str,
    mut assigned: bool,
) -> bool {
    for s in stmts {
        match s {
            Stmt::ExprStmt(Expr::Assign(lhs, rhs)) if matches!(lhs.as_ref(), Expr::Ident(d) if d == id) =>
            {
                if !assigned && expr_reads_ident(rhs, id) {
                    return false;
                }
                assigned = true;
            }
            Stmt::If(c, a, b) => {
                if !assigned && expr_reads_ident(c, id) {
                    return false;
                }
                if !is_assigned_before_read_in_stmts(a, id, assigned) {
                    return false;
                }
                if let Some(eb) = b {
                    if !is_assigned_before_read_in_stmts(eb, id, assigned) {
                        return false;
                    }
                }
            }
            Stmt::Block(b) | Stmt::LoopForever(_, b) => {
                if !is_assigned_before_read_in_stmts(b, id, assigned) {
                    return false;
                }
            }
            Stmt::While(c, b) => {
                if !assigned && expr_reads_ident(c, id) {
                    return false;
                }
                if !is_assigned_before_read_in_stmts(b, id, assigned) {
                    return false;
                }
            }
            Stmt::Labeled(_, inner) => {
                if !is_assigned_before_read_in_stmts(
                    std::slice::from_ref(inner.as_ref()),
                    id,
                    assigned,
                ) {
                    return false;
                }
            }
            Stmt::Switch(d, cases) => {
                if !assigned && expr_reads_ident(d, id) {
                    return false;
                }
                for case in cases {
                    if !assigned && case.tests.iter().any(|t| expr_reads_ident(t, id)) {
                        return false;
                    }
                    if !is_assigned_before_read_in_stmts(&case.body, id, assigned) {
                        return false;
                    }
                }
            }
            Stmt::TryCatch { body, handler, .. } => {
                if !is_assigned_before_read_in_stmts(body, id, assigned)
                    || !is_assigned_before_read_in_stmts(handler, id, assigned)
                {
                    return false;
                }
            }
            other => {
                if !assigned && stmt_reads_ident_simple(other, id) {
                    return false;
                }
            }
        }
    }
    true
}

/// For already-versioned loops accessing hoisted fat-pointer slices `$hb[$ho + idx]` (including
/// transitively copied inner-loop aliases `$hb_1 = $hb_2; $ho_1 = $ho_2; $hb_1[$ho_1 + idx]`),
/// rebases the buffer to offset 0 once on fast-path entry:
///   guard: `($ho === 0 || 0 <= $ho && ArrayBuffer.isView($hb) && typeof $hb.subarray === "function")`
///   setup: `const $hz_0 = $ho === 0 ? $hb : $hb.subarray($ho);`
///   body:  `$hb[$ho + idx]` -> `$hz_0[idx]`
/// Zero-cost when `$ho === 0` (no allocation), one zero-copy view when `$ho > 0` on TypedArrays,
/// and falls back cleanly on plain `Array` subslices with `$ho !== 0`.
#[allow(
    clippy::too_many_lines,
    reason = "performs copy-alias scan, pair counting, guard emission, and AST rewrite in one self-contained pass"
)]
fn rebase_hoisted_slice_offsets_in_fast_loop(
    fast_loop: &mut Stmt,
    assigned_in_loop: &HashSet<String>,
    pre_loop_env: &VersionEnv,
    guards: &mut Vec<Expr>,
    fast_stmts: &mut Vec<Stmt>,
) {
    if pre_loop_env.slice_buf_vars.is_empty() || pre_loop_env.slice_off_vars.is_empty() {
        return;
    }
    let Some(body) = fast_loop.as_loop().map(|lp| lp.body) else {
        return;
    };

    // 1. Collect single-source copy aliases `dst = src` inside `fast_loop` (handles nested-loop
    //    LICM chains `$hb_1 = $hb_2; $hb_0 = $hb_1;`).
    let mut single_src: HashMap<String, Option<String>> = HashMap::new();
    struct CopyScan<'a>(&'a mut HashMap<String, Option<String>>);
    impl Visit for CopyScan<'_> {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            if !matches!(stmt, Stmt::FunctionDecl { .. }) {
                jsast::walk_stmt(self, stmt);
            }
        }
        fn visit_expr(&mut self, expr: &Expr) {
            if matches!(expr, Expr::Arrow(..)) {
                return;
            }
            match expr {
                Expr::Assign(lhs, rhs) => {
                    if let Expr::Ident(dst) = lhs.as_ref() {
                        let cand = match rhs.as_ref() {
                            Expr::Ident(src) if src != dst => Some(src.clone()),
                            _ => None,
                        };
                        self.0
                            .entry(dst.clone())
                            .and_modify(|cur| {
                                if *cur != cand {
                                    *cur = None;
                                }
                            })
                            .or_insert(cand);
                    }
                }
                Expr::CompoundAssign(_, lhs, _) => {
                    if let Expr::Ident(dst) = lhs.as_ref() {
                        self.0.insert(dst.clone(), None);
                    }
                }
                _ => {}
            }
            jsast::walk_expr(self, expr);
        }
    }
    CopyScan(&mut single_src).visit_stmts(body);

    // Filter to copies proven always assigned before any read in `body`.
    let mut safe_copy: HashMap<String, String> = HashMap::new();
    for (dst, src_opt) in single_src {
        if let Some(src) = src_opt {
            if is_assigned_before_read_in_stmts(body, &dst, false) {
                safe_copy.insert(dst, src);
            }
        }
    }
    let resolve_root = |name: &str| -> Option<String> {
        let mut cur = name;
        for _ in 0..6 {
            if !assigned_in_loop.contains(cur) {
                return Some(cur.to_owned());
            }
            cur = safe_copy.get(cur)?.as_str();
        }
        None
    };

    // 2. Count qualifying `buf[off + idx]` accesses per `(inv_buf, inv_off)` pair.
    let mut pair_counts: Vec<((String, String), usize)> = Vec::new();
    let mut pair_in_nested: HashSet<(String, String)> = HashSet::new();
    struct PairScan<'a, F: Fn(&str) -> Option<String>> {
        resolve: &'a F,
        env: &'a VersionEnv,
        counts: &'a mut Vec<((String, String), usize)>,
        in_nested: &'a mut HashSet<(String, String)>,
        depth: usize,
    }
    impl<F: Fn(&str) -> Option<String>> Visit for PairScan<'_, F> {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            match stmt {
                Stmt::FunctionDecl { .. } => {}
                Stmt::LoopForever(_, b) => {
                    self.depth += 1;
                    self.visit_stmts(b);
                    self.depth -= 1;
                }
                Stmt::While(c, b) => {
                    self.visit_expr(c);
                    self.depth += 1;
                    self.visit_stmts(b);
                    self.depth -= 1;
                }
                _ => jsast::walk_stmt(self, stmt),
            }
        }
        fn visit_expr(&mut self, expr: &Expr) {
            if matches!(expr, Expr::Arrow(..)) {
                return;
            }
            if let Expr::Index(base, idx) = expr {
                if let (Expr::Ident(b), Expr::Binary(BinOp::Add, ol, or)) =
                    (base.as_ref(), idx.as_ref())
                {
                    if let Expr::Ident(o) = ol.as_ref() {
                        if !matches!(or.as_ref(), Expr::Unary(UnOp::Neg, _)) {
                            if let (Some(rb), Some(ro)) = ((self.resolve)(b), (self.resolve)(o)) {
                                if self.env.slice_buf_vars.contains(&rb)
                                    && self.env.slice_off_vars.contains(&ro)
                                {
                                    let key = (rb, ro);
                                    if let Some((_, cnt)) =
                                        self.counts.iter_mut().find(|(k, _)| k == &key)
                                    {
                                        *cnt += 1;
                                    } else {
                                        self.counts.push((key.clone(), 1));
                                    }
                                    if self.depth > 0 {
                                        self.in_nested.insert(key);
                                    }
                                }
                            }
                        }
                    }
                }
            }
            jsast::walk_expr(self, expr);
        }
    }
    PairScan {
        resolve: &resolve_root,
        env: pre_loop_env,
        counts: &mut pair_counts,
        in_nested: &mut pair_in_nested,
        depth: 0,
    }
    .visit_stmts(body);

    // Only rebase pairs used >= 2 times or inside a nested loop (avoids bloating trivial loops).
    let qualifying: Vec<(String, String)> = pair_counts
        .into_iter()
        .filter(|(k, cnt)| *cnt >= 2 || pair_in_nested.contains(k))
        .map(|(k, _)| k)
        .collect();
    if qualifying.is_empty() {
        return;
    }

    let mut used_idents: HashSet<String> = HashSet::new();
    jsast::visit_idents(fast_loop, &mut |id| {
        used_idents.insert(id.to_owned());
    });
    for s in fast_stmts.iter() {
        jsast::visit_idents(s, &mut |id| {
            used_idents.insert(id.to_owned());
        });
    }

    let mut pair_to_rebased: HashMap<(String, String), String> = HashMap::new();
    let mut counter = 0usize;
    for (buf, off) in qualifying {
        let hz = loop {
            let cand = format!("$hz_{counter}");
            counter += 1;
            if used_idents.insert(cand.clone()) {
                break cand;
            }
        };
        // Guard: `off === 0 || 0 <= off && ArrayBuffer.isView(buf) && typeof buf.subarray === "function"`
        let off_eq_0 = Expr::Binary(
            BinOp::StrictEq,
            Box::new(Expr::Ident(off.clone())),
            Box::new(Expr::Num(0.0)),
        );
        let nonneg_off = Expr::Binary(
            BinOp::Le,
            Box::new(Expr::Num(0.0)),
            Box::new(Expr::Ident(off.clone())),
        );
        let is_view = Expr::Call(
            Box::new(Expr::Member(
                Box::new(Expr::Ident("ArrayBuffer".to_owned())),
                "isView".to_owned(),
            )),
            vec![Expr::Ident(buf.clone())],
        );
        let has_subarray = Expr::Binary(
            BinOp::StrictEq,
            Box::new(Expr::Unary(
                UnOp::TypeOf,
                Box::new(Expr::Member(
                    Box::new(Expr::Ident(buf.clone())),
                    "subarray".to_owned(),
                )),
            )),
            Box::new(Expr::Str("function".to_owned())),
        );
        let guard = Expr::Binary(
            BinOp::Or,
            Box::new(off_eq_0.clone()),
            Box::new(Expr::Binary(
                BinOp::And,
                Box::new(Expr::Binary(
                    BinOp::And,
                    Box::new(nonneg_off),
                    Box::new(is_view),
                )),
                Box::new(has_subarray),
            )),
        );
        guards.push(guard);

        // Setup: `const $hz_N = off === 0 ? buf : buf.subarray(off);`
        let init = Expr::Cond(
            Box::new(off_eq_0),
            Box::new(Expr::Ident(buf.clone())),
            Box::new(Expr::Call(
                Box::new(Expr::Member(
                    Box::new(Expr::Ident(buf.clone())),
                    "subarray".to_owned(),
                )),
                vec![Expr::Ident(off.clone())],
            )),
        );
        fast_stmts.push(Stmt::Const(hz.clone(), init));
        pair_to_rebased.insert((buf, off), hz);
    }

    // 3. Rewrite all matching `buf[off + idx]` accesses in `fast_loop` to `$hz_N[idx]`.
    use rcgjs_object::jsast::VisitMut;
    struct RebaseRewrite<'a, F: Fn(&str) -> Option<String>> {
        resolve: &'a F,
        map: &'a HashMap<(String, String), String>,
    }
    impl<F: Fn(&str) -> Option<String>> VisitMut for RebaseRewrite<'_, F> {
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
            if let Expr::Index(base, idx) = expr {
                let replacement = if let (Expr::Ident(b), Expr::Binary(BinOp::Add, ol, or)) =
                    (base.as_ref(), idx.as_ref())
                {
                    if let Expr::Ident(o) = ol.as_ref() {
                        if !matches!(or.as_ref(), Expr::Unary(UnOp::Neg, _)) {
                            if let (Some(rb), Some(ro)) = ((self.resolve)(b), (self.resolve)(o)) {
                                self.map
                                    .get(&(rb, ro))
                                    .map(|hz| (hz.clone(), (**or).clone()))
                            } else {
                                None
                            }
                        } else {
                            None
                        }
                    } else {
                        None
                    }
                } else {
                    None
                };
                if let Some((hz, new_idx)) = replacement {
                    **base = Expr::Ident(hz);
                    **idx = new_idx;
                }
            }
        }
    }
    RebaseRewrite {
        resolve: &resolve_root,
        map: &pair_to_rebased,
    }
    .visit_stmt_mut(fast_loop);
}

/// Hoists loop-invariant TypedArray element loads `buf[inv_idx]` out of a call-free versioned fast
/// loop when every index write inside the loop targets a non-escaping fresh local allocation
/// (e.g. `product = __rt.nv_zeroed_u8(...)` in `big-js/times`) that cannot alias `buf`.
fn hoist_invariant_ta_reads_in_fast_loop(
    fast_loop: &mut Stmt,
    assigned_in_loop: &HashSet<String>,
    loop_has_call: bool,
    all_guards: &[Expr],
    env: &VersionEnv,
) -> Vec<Stmt> {
    if loop_has_call || env.fresh_vecs.is_empty() {
        return Vec::new();
    }
    let guarded_inv_idxs: HashSet<String> = all_guards
        .iter()
        .filter_map(|g| match g {
            Expr::Binary(BinOp::Lt, l, _) => match l.as_ref() {
                Expr::Ident(id) if !assigned_in_loop.contains(id) => Some(id.clone()),
                _ => None,
            },
            _ => None,
        })
        .collect();
    if guarded_inv_idxs.is_empty() {
        return Vec::new();
    }

    // Collect loop-local copy aliases `alias = inv_buf` (where `inv_buf` is invariant in the loop)
    // and check that every `arr[idx] = ...` write targets a fresh non-escaping allocation root.
    let mut alias_to_inv: HashMap<String, String> = HashMap::new();
    let mut alias_ambiguous: HashSet<String> = HashSet::new();
    let mut written_roots: HashSet<String> = HashSet::new();
    let mut has_unknown_write = false;

    struct CopyAndWriteScan<'a> {
        assigned: &'a HashSet<String>,
        alias_to_inv: &'a mut HashMap<String, String>,
        alias_ambiguous: &'a mut HashSet<String>,
    }
    impl Visit for CopyAndWriteScan<'_> {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            if !matches!(stmt, Stmt::FunctionDecl { .. }) {
                jsast::walk_stmt(self, stmt);
            }
        }
        fn visit_expr(&mut self, expr: &Expr) {
            if let Expr::Assign(lhs, rhs) = expr {
                if let Expr::Ident(dst) = lhs.as_ref() {
                    if let Expr::Ident(src) = rhs.as_ref() {
                        if !self.assigned.contains(src) {
                            match self.alias_to_inv.get(dst) {
                                Some(prev) if prev != src => {
                                    self.alias_ambiguous.insert(dst.clone());
                                }
                                None => {
                                    self.alias_to_inv.insert(dst.clone(), src.clone());
                                }
                                _ => {}
                            }
                            return;
                        }
                    }
                    self.alias_ambiguous.insert(dst.clone());
                    self.visit_expr(rhs);
                    return;
                }
            }
            if let Expr::Ident(id) = expr {
                if self.assigned.contains(id) && !self.alias_to_inv.contains_key(id) {
                    self.alias_ambiguous.insert(id.clone());
                }
            }
            jsast::walk_expr(self, expr);
        }
    }
    CopyAndWriteScan {
        assigned: assigned_in_loop,
        alias_to_inv: &mut alias_to_inv,
        alias_ambiguous: &mut alias_ambiguous,
    }
    .visit_stmt(fast_loop);
    for amb in &alias_ambiguous {
        alias_to_inv.remove(amb);
    }

    fn resolve_buf<'a>(
        assigned_in_loop: &HashSet<String>,
        alias_to_inv: &'a HashMap<String, String>,
        name: &'a str,
    ) -> Option<&'a str> {
        if !assigned_in_loop.contains(name) {
            Some(name)
        } else {
            alias_to_inv.get(name).map(String::as_str)
        }
    }

    struct IndexWriteCheck<'a> {
        env: &'a VersionEnv,
        assigned: &'a HashSet<String>,
        alias_to_inv: &'a HashMap<String, String>,
        written_roots: &'a mut HashSet<String>,
        has_unknown_write: &'a mut bool,
    }
    impl Visit for IndexWriteCheck<'_> {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            if !*self.has_unknown_write && !matches!(stmt, Stmt::FunctionDecl { .. }) {
                jsast::walk_stmt(self, stmt);
            }
        }
        fn visit_expr(&mut self, expr: &Expr) {
            if *self.has_unknown_write {
                return;
            }
            if let Expr::Assign(lhs, _) | Expr::CompoundAssign(_, lhs, _) = expr {
                if let Expr::Index(base, _) = lhs.as_ref() {
                    let ok = match base.as_ref() {
                        Expr::Ident(b) => resolve_buf(self.assigned, self.alias_to_inv, b)
                            .and_then(|inv_b| self.env.buf_origin.get(inv_b))
                            .is_some_and(|root| {
                                if self.env.fresh_vecs.contains(root) {
                                    self.written_roots.insert(root.clone());
                                    true
                                } else {
                                    false
                                }
                            }),
                        _ => false,
                    };
                    if !ok {
                        *self.has_unknown_write = true;
                        return;
                    }
                }
            }
            jsast::walk_expr(self, expr);
        }
    }
    IndexWriteCheck {
        env,
        assigned: assigned_in_loop,
        alias_to_inv: &alias_to_inv,
        written_roots: &mut written_roots,
        has_unknown_write: &mut has_unknown_write,
    }
    .visit_stmt(fast_loop);
    if has_unknown_write {
        return Vec::new();
    }

    // Collect used idents inside `fast_loop` so fresh `$he_N` const bindings never shadow anything.
    let mut used_idents: HashSet<String> = HashSet::new();
    jsast::visit_idents(fast_loop, &mut |id| {
        used_idents.insert(id.to_owned());
    });

    // Find and rewrite non-aliasing invariant `buf[inv_idx]` reads inside `fast_loop`.
    let mut hoisted_map: HashMap<(String, String), String> = HashMap::new();
    let mut hoisted_stmts: Vec<Stmt> = Vec::new();
    let mut counter = 0usize;

    use rcgjs_object::jsast::VisitMut;
    struct HoistReads<'a> {
        env: &'a VersionEnv,
        assigned: &'a HashSet<String>,
        alias_to_inv: &'a HashMap<String, String>,
        guarded_inv_idxs: &'a HashSet<String>,
        written_roots: &'a HashSet<String>,
        used_idents: &'a mut HashSet<String>,
        hoisted_map: &'a mut HashMap<(String, String), String>,
        hoisted_stmts: &'a mut Vec<Stmt>,
        counter: &'a mut usize,
    }
    impl VisitMut for HoistReads<'_> {
        fn visit_stmt_mut(&mut self, stmt: &mut Stmt) {
            if !matches!(stmt, Stmt::FunctionDecl { .. }) {
                jsast::walk_stmt_mut(self, stmt);
            }
        }
        fn visit_expr_mut(&mut self, expr: &mut Expr) {
            if let Expr::Assign(lhs, rhs) | Expr::CompoundAssign(_, lhs, rhs) = expr {
                // Never rewrite an index on the LHS of an assignment.
                if let Expr::Index(_, idx) = lhs.as_mut() {
                    self.visit_expr_mut(idx);
                } else {
                    self.visit_expr_mut(lhs);
                }
                self.visit_expr_mut(rhs);
                return;
            }
            if let Expr::Index(base, idx) = expr {
                if let (Expr::Ident(b), Expr::Ident(i)) = (base.as_ref(), idx.as_ref()) {
                    if !self.assigned.contains(i) && self.guarded_inv_idxs.contains(i) {
                        if let Some(inv_b) = resolve_buf(self.assigned, self.alias_to_inv, b) {
                            let non_aliasing = self.env.ta_bufs.contains(inv_b)
                                && self
                                    .env
                                    .buf_origin
                                    .get(inv_b)
                                    .is_none_or(|r| !self.written_roots.contains(r));
                            if non_aliasing {
                                let key = (inv_b.to_owned(), i.clone());
                                let tmp = if let Some(existing) = self.hoisted_map.get(&key) {
                                    existing.clone()
                                } else {
                                    let name = loop {
                                        let cand = format!("$he_{}", *self.counter);
                                        *self.counter += 1;
                                        if self.used_idents.insert(cand.clone()) {
                                            break cand;
                                        }
                                    };
                                    self.hoisted_stmts.push(Stmt::Const(
                                        name.clone(),
                                        Expr::Index(
                                            Box::new(Expr::Ident(inv_b.to_owned())),
                                            Box::new(Expr::Ident(i.clone())),
                                        ),
                                    ));
                                    self.hoisted_map.insert(key, name.clone());
                                    name
                                };
                                *expr = Expr::Ident(tmp);
                                return;
                            }
                        }
                    }
                }
            }
            jsast::walk_expr_mut(self, expr);
        }
    }
    HoistReads {
        env,
        assigned: assigned_in_loop,
        alias_to_inv: &alias_to_inv,
        guarded_inv_idxs: &guarded_inv_idxs,
        written_roots: &written_roots,
        used_idents: &mut used_idents,
        hoisted_map: &mut hoisted_map,
        hoisted_stmts: &mut hoisted_stmts,
        counter: &mut counter,
    }
    .visit_stmt_mut(fast_loop);

    hoisted_stmts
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
    pre_loop_env: &'a VersionEnv,
    loop_masked: &'a HashMap<String, Expr>,
    loop_upper_bounds: &'a HashMap<String, (u32, Expr)>,
    loop_nonneg_u32: &'a HashSet<String>,
    assigned_in_loop: &'a HashSet<String>,
    entry_non_null: &'a HashSet<String>,
    loop_has_call: bool,
    prop_writes_in_loop: &'a HashSet<String>,
    loop_has_index_write: bool,
    all_guards: Vec<Expr>,
    removed: usize,
    used_counter: bool,
    in_branch: bool,
    smi_narrow_bases: HashMap<String, u32>,
}

fn match_base_plus_iv_smi<'a>(
    expr: &'a Expr,
    is_iv: &dyn Fn(&str) -> bool,
    smi_bases: &'a HashMap<String, u32>,
    base_locals: &'a HashMap<String, String>,
) -> Option<&'a str> {
    let inner = match expr {
        Expr::Binary(BinOp::BitOr, l, r) if exact_i32(r) == Some(0) => l.as_ref(),
        Expr::Binary(BinOp::UShr, l, r) if exact_u32(r) == Some(0) => l.as_ref(),
        other => other,
    };
    if let Expr::Ident(id) = inner {
        return base_locals.get(id).map(String::as_str);
    }
    let Expr::Binary(BinOp::Add, l, r) = inner else {
        return None;
    };
    match (l.as_ref(), r.as_ref()) {
        (Expr::Ident(b), Expr::Ident(v)) if is_iv(v) && smi_bases.contains_key(b) => {
            Some(b.as_str())
        }
        (Expr::Ident(v), Expr::Ident(b)) if is_iv(v) && smi_bases.contains_key(b) => {
            Some(b.as_str())
        }
        _ => None,
    }
}

fn rewrite_smi_base_iv_expr(
    expr: &mut Expr,
    is_iv: &dyn Fn(&str) -> bool,
    smi_bases: &HashMap<String, u32>,
    base_locals: &HashMap<String, String>,
) {
    if let Expr::Binary(op, l, r) = expr {
        if *op == BinOp::UShr && exact_u32(r) == Some(0) {
            let narrow = match l.as_ref() {
                Expr::Binary(BinOp::Add, al, ar) => {
                    let is_iv_plus_1 = matches!(
                        (al.as_ref(), exact_u32(ar)),
                        (Expr::Ident(v), Some(1)) if is_iv(v)
                    ) || matches!(
                        (exact_u32(al), ar.as_ref()),
                        (Some(1), Expr::Ident(v)) if is_iv(v)
                    );
                    let is_base_iv =
                        match_base_plus_iv_smi(l, is_iv, smi_bases, base_locals).is_some();
                    let is_base_iv_plus_k =
                        match_base_plus_iv_smi(al, is_iv, smi_bases, base_locals)
                            .and_then(|b| {
                                let k = exact_u32(ar)?;
                                let max_add = *smi_bases.get(b)?;
                                (1..=max_add).contains(&k).then_some(())
                            })
                            .is_some()
                            || match_base_plus_iv_smi(ar, is_iv, smi_bases, base_locals)
                                .and_then(|b| {
                                    let k = exact_u32(al)?;
                                    let max_add = *smi_bases.get(b)?;
                                    (1..=max_add).contains(&k).then_some(())
                                })
                                .is_some();
                    is_iv_plus_1 || is_base_iv || is_base_iv_plus_k
                }
                _ => false,
            };
            if narrow {
                *op = BinOp::BitOr;
                rewrite_smi_base_iv_expr(l, is_iv, smi_bases, base_locals);
                return;
            }
        }
    }
    use rcgjs_object::jsast::VisitMut;
    struct Walk<'a> {
        is_iv: &'a dyn Fn(&str) -> bool,
        smi_bases: &'a HashMap<String, u32>,
        base_locals: &'a HashMap<String, String>,
    }
    impl VisitMut for Walk<'_> {
        fn visit_expr_mut(&mut self, e: &mut Expr) {
            if !matches!(e, Expr::Arrow(..)) {
                rewrite_smi_base_iv_expr(e, self.is_iv, self.smi_bases, self.base_locals);
            }
        }
    }
    jsast::walk_expr_mut(
        &mut Walk {
            is_iv,
            smi_bases,
            base_locals,
        },
        expr,
    );
}

fn walk_smi_base_iv_stmt_expr(
    expr: &mut Expr,
    is_iv: &dyn Fn(&str) -> bool,
    smi_bases: &HashMap<String, u32>,
    base_locals: &mut HashMap<String, String>,
    iv_mutated: &mut bool,
) {
    if *iv_mutated {
        return;
    }
    match expr {
        Expr::Seq(items) => {
            for item in items {
                walk_smi_base_iv_stmt_expr(item, is_iv, smi_bases, base_locals, iv_mutated);
                if *iv_mutated {
                    break;
                }
            }
        }
        Expr::Assign(lhs, rhs) => {
            rewrite_smi_base_iv_expr(rhs, is_iv, smi_bases, base_locals);
            let mut w = HashSet::new();
            collect_written_idents_expr(rhs, &mut w);
            if let Expr::Ident(dst) = lhs.as_ref() {
                let matched_base =
                    match_base_plus_iv_smi(rhs, is_iv, smi_bases, base_locals).map(str::to_owned);
                w.insert(dst.clone());
                for id in &w {
                    if is_iv(id) {
                        *iv_mutated = true;
                    }
                    base_locals.remove(id);
                }
                if !*iv_mutated {
                    if let Some(b) = matched_base {
                        base_locals.insert(dst.clone(), b);
                    }
                }
            } else {
                rewrite_smi_base_iv_expr(lhs, is_iv, smi_bases, base_locals);
                collect_written_idents_expr(lhs, &mut w);
                for id in &w {
                    if is_iv(id) {
                        *iv_mutated = true;
                    }
                    base_locals.remove(id);
                }
            }
        }
        other => {
            rewrite_smi_base_iv_expr(other, is_iv, smi_bases, base_locals);
            let mut w = HashSet::new();
            collect_written_idents_expr(other, &mut w);
            for id in &w {
                if is_iv(id) {
                    *iv_mutated = true;
                }
                base_locals.remove(id);
            }
        }
    }
}

/// Inside a `version_checked_loops` fast clone whose `BaseIvShape::AddConst` guard proves
/// `0 <= iv < bound`, `0 <= base`, and `base + bound + (max_add - 1) < len <= 2147483647`
/// (so `base + bound + max_add < 2147483648` and `bound + 1 < 2147483648`), narrows bounded
/// `>>> 0` index expressions (`iv + 1 >>> 0`, `base + iv >>> 0`, `(base + iv | 0) + k >>> 0`
/// for `1 <= k <= max_add`) to V8 Smi `| 0` before `iv` is mutated in the iteration.
fn smi_narrow_base_iv_in_fast_loop(
    fast_loop: &mut Stmt,
    c: &CounterInfo,
    smi_bases: &HashMap<String, u32>,
) {
    let Some(then_body) = extract_iter0_then_body_mut(fast_loop) else {
        return;
    };
    let is_iv = |name: &str| name == c.iv || c.iv_alias.as_deref() == Some(name);

    fn walk_stmts(
        stmts: &mut [Stmt],
        is_iv: &dyn Fn(&str) -> bool,
        smi_bases: &HashMap<String, u32>,
        base_locals: &mut HashMap<String, String>,
        iv_mutated: &mut bool,
    ) {
        for stmt in stmts.iter_mut() {
            if *iv_mutated {
                break;
            }
            match stmt {
                Stmt::ExprStmt(e) => {
                    walk_smi_base_iv_stmt_expr(e, is_iv, smi_bases, base_locals, iv_mutated);
                }
                Stmt::Const(dst, rhs) | Stmt::Let(dst, Some(rhs)) => {
                    rewrite_smi_base_iv_expr(rhs, is_iv, smi_bases, base_locals);
                    let matched_base = match_base_plus_iv_smi(rhs, is_iv, smi_bases, base_locals)
                        .map(str::to_owned);
                    let mut w = HashSet::new();
                    collect_written_idents_expr(rhs, &mut w);
                    w.insert(dst.clone());
                    for id in &w {
                        if is_iv(id) {
                            *iv_mutated = true;
                        }
                        base_locals.remove(id);
                    }
                    if !*iv_mutated {
                        if let Some(b) = matched_base {
                            base_locals.insert(dst.clone(), b);
                        }
                    }
                }
                Stmt::If(cond, a, b) => {
                    rewrite_smi_base_iv_expr(cond, is_iv, smi_bases, base_locals);
                    let mut cw = HashSet::new();
                    collect_written_idents_expr(cond, &mut cw);
                    for id in &cw {
                        if is_iv(id) {
                            *iv_mutated = true;
                        }
                        base_locals.remove(id);
                    }
                    if *iv_mutated {
                        break;
                    }
                    let mut a_mut = false;
                    let mut a_locals = base_locals.clone();
                    walk_stmts(a, is_iv, smi_bases, &mut a_locals, &mut a_mut);
                    let mut b_mut = false;
                    if let Some(eb) = b {
                        let mut b_locals = base_locals.clone();
                        walk_stmts(eb, is_iv, smi_bases, &mut b_locals, &mut b_mut);
                    }
                    if a_mut || b_mut {
                        *iv_mutated = true;
                    }
                    let mut iw = HashSet::new();
                    collect_written_idents_stmts_with(a, &mut iw, WriteScanMode::NON_DIVERGING);
                    if let Some(eb) = b {
                        collect_written_idents_stmts_with(
                            eb,
                            &mut iw,
                            WriteScanMode::NON_DIVERGING,
                        );
                    }
                    for id in iw {
                        base_locals.remove(&id);
                    }
                }
                Stmt::Block(b) => walk_stmts(b, is_iv, smi_bases, base_locals, iv_mutated),
                Stmt::Labeled(_, inner) => {
                    if let Stmt::Block(b) = inner.as_mut() {
                        walk_stmts(b, is_iv, smi_bases, base_locals, iv_mutated);
                    } else {
                        break;
                    }
                }
                Stmt::Return(Some(e)) | Stmt::Throw(e) => {
                    rewrite_smi_base_iv_expr(e, is_iv, smi_bases, base_locals);
                    break;
                }
                Stmt::Break(_) | Stmt::Continue(_) | Stmt::Return(None) => break,
                _ => break,
            }
        }
    }

    let mut base_locals = HashMap::new();
    let mut iv_mutated = false;
    walk_stmts(
        then_body,
        &is_iv,
        smi_bases,
        &mut base_locals,
        &mut iv_mutated,
    );
}

/// Checks whether `expr` is provably in `0..=65535` via bitmask + shift composition
/// (e.g. `($v120 & 65280) >>> 8 | ($v120 & 255) << 8` in `fflate/h_map`).
fn expr_max_u16_bound(expr: &Expr) -> Option<u32> {
    match expr {
        Expr::Binary(BinOp::BitAnd, l, r) => exact_u32(l)
            .or_else(|| exact_u32(r))
            .filter(|&m| m <= 0xffff),
        Expr::Binary(BinOp::UShr, l, r) => {
            let sh = exact_u32(r)?;
            let inner_max = expr_max_u16_bound(l)?;
            (sh <= 31).then_some(inner_max >> sh)
        }
        Expr::Binary(BinOp::Shl, l, r) => {
            let sh = exact_u32(r)?;
            let inner_max = expr_max_u16_bound(l)?;
            (sh <= 15 && inner_max.checked_shl(sh).is_some_and(|v| v <= 0xffff))
                .then_some(inner_max << sh)
        }
        Expr::Binary(BinOp::BitOr, l, r) => {
            let lm = expr_max_u16_bound(l)?;
            let rm = expr_max_u16_bound(r)?;
            Some(lm | rm)
        }
        _ => None,
    }
}

/// Resolves `idx = inner >>> inv_shift` where `inner` has static constant upper bound `max_v`
/// (e.g. `_78 = ((...) >>> 1) <= 32767; idx = _78 >>> $v50` in `fflate/h_map`).
fn extract_shifted_const_bound(
    idx: &Expr,
    local_defs: &HashMap<String, Expr>,
    assigned_in_loop: &HashSet<String>,
) -> Option<(u32, Expr)> {
    let resolved = match idx {
        Expr::Ident(id) => local_defs.get(id).unwrap_or(idx),
        other => other,
    };
    let Expr::Binary(BinOp::UShr, l, r) = resolved else {
        return None;
    };
    let shift_e = match r.as_ref() {
        Expr::Ident(sid) if !assigned_in_loop.contains(sid) => Expr::Ident(sid.clone()),
        _ => return None,
    };
    let lhs_resolved = match l.as_ref() {
        Expr::Ident(id) => local_defs.get(id).unwrap_or(l),
        other => other,
    };
    let max_v = expr_max_u16_bound(lhs_resolved)?;
    Some((max_v, shift_e))
}

impl CheckStripper<'_> {
    #[allow(
        clippy::too_many_lines,
        reason = "dispatches all loop bounds-check proof strategies (const, invariant, bitmask, shifted, upper-bounded, affine, subtracted)"
    )]
    fn derive_check_guards(
        &mut self,
        idx: &Expr,
        len: &Expr,
        local_defs: &HashMap<String, Expr>,
        ge_inv: &[(String, String)],
        le_inv: &[(String, String)],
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

        // 1b. Loop-invariant identifier index `inv_idx < len` (e.g. outer loop IV `i` checked
        //     inside an inner loop in `big-js/times`). Exact pre-loop check: `inv_idx < len`.
        if let Expr::Ident(idx_id) = idx {
            if !self.assigned_in_loop.contains(idx_id) {
                return Some(vec![Expr::Binary(
                    BinOp::Lt,
                    Box::new(Expr::Ident(idx_id.clone())),
                    Box::new(len.clone()),
                )]);
            }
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
                mask_expr.clone()
            } else {
                Expr::Binary(
                    BinOp::UShr,
                    Box::new(mask_expr.clone()),
                    Box::new(Expr::Num(0.0)),
                )
            };
            let guard = Expr::Binary(BinOp::Lt, Box::new(lhs), Box::new(len.clone()));
            // Avoid poisoning a counted loop's monolithic fast-path guard with an unproven small
            // constant bitmask check inside a conditional branch (e.g. `dst = sym & 31` indexing a
            // 30-element DEFLATE distance table `dm$len == 30`, where `31 < dm$len` is always false
            // even though every runtime `dst < 30`).
            if self.in_branch
                && self.counter.is_some()
                && exact_u32(&mask_expr).is_some_and(|mc| mc < 1024)
                && !self.pre_loop_env.proves_guard(&guard)
            {
                return None;
            }
            return Some(vec![guard]);
        }

        // 2b. Shifted bounded-u16 index (`((...) >>> 1) >>> inv_shift`, e.g. `fflate/h_map`).
        if let Some((max_v, shift_e)) =
            extract_shifted_const_bound(idx, local_defs, self.assigned_in_loop)
        {
            return Some(vec![
                Expr::Binary(
                    BinOp::Le,
                    Box::new(Expr::Num(0.0)),
                    Box::new(shift_e.clone()),
                ),
                Expr::Binary(
                    BinOp::Lt,
                    Box::new(Expr::Binary(
                        BinOp::UShr,
                        Box::new(Expr::Num(f64::from(max_v))),
                        Box::new(shift_e),
                    )),
                    Box::new(len.clone()),
                ),
            ]);
        }

        // 6. Loop-carried upper-bounded var `l` (`0 <= l <= max(init_c, cap)`):
        //    matches `inv_base + l >>> 0 < len` and `(inv_base + l | 0) - d >>> 0 < len`
        //    (inside `if (d <= maxd)` where `d` is non-negative u32 and `maxd` is invariant),
        //    e.g. `fflate/dflt`'s match-chain loop!
        if !self.loop_upper_bounds.is_empty() {
            let resolved_idx = match idx {
                Expr::Ident(id) => local_defs.get(id).unwrap_or(idx),
                other => other,
            };
            let unwrapped = match resolved_idx {
                Expr::Binary(BinOp::UShr | BinOp::BitOr, l, r) if exact_u32(r) == Some(0) => {
                    l.as_ref()
                }
                other => other,
            };
            let match_base_plus_bounded = |e: &Expr| -> Option<(String, u32, Expr)> {
                let inner = match e {
                    Expr::Binary(BinOp::UShr | BinOp::BitOr, l, r) if exact_u32(r) == Some(0) => {
                        l.as_ref()
                    }
                    other => other,
                };
                let Expr::Binary(BinOp::Add, al, ar) = inner else {
                    return None;
                };
                if let (Expr::Ident(b), Expr::Ident(v)) = (al.as_ref(), ar.as_ref()) {
                    if !self.assigned_in_loop.contains(b) {
                        if let Some((init_c, cap)) = self.loop_upper_bounds.get(v) {
                            return Some((b.clone(), *init_c, cap.clone()));
                        }
                    }
                    if !self.assigned_in_loop.contains(v) {
                        if let Some((init_c, cap)) = self.loop_upper_bounds.get(b) {
                            return Some((v.clone(), *init_c, cap.clone()));
                        }
                    }
                }
                None
            };
            if let Some((base, init_c, cap)) = match_base_plus_bounded(unwrapped) {
                let base_e = Expr::Ident(base);
                let init_sum = Expr::Binary(
                    BinOp::Add,
                    Box::new(base_e.clone()),
                    Box::new(Expr::Num(f64::from(init_c))),
                );
                let cap_sum =
                    Expr::Binary(BinOp::Add, Box::new(base_e.clone()), Box::new(cap.clone()));
                return Some(vec![
                    Expr::Binary(BinOp::Le, Box::new(Expr::Num(0.0)), Box::new(base_e)),
                    Expr::Binary(BinOp::Le, Box::new(Expr::Num(0.0)), Box::new(cap)),
                    Expr::Binary(BinOp::Lt, Box::new(init_sum.clone()), Box::new(len.clone())),
                    Expr::Binary(BinOp::Lt, Box::new(cap_sum.clone()), Box::new(len.clone())),
                    Expr::Binary(
                        BinOp::Le,
                        Box::new(init_sum),
                        Box::new(Expr::Num(f64::from(i32::MAX))),
                    ),
                    Expr::Binary(
                        BinOp::Le,
                        Box::new(cap_sum),
                        Box::new(Expr::Num(f64::from(i32::MAX))),
                    ),
                ]);
            }
            if let Expr::Binary(BinOp::Sub, sl, sr) = unwrapped {
                if let (Some((base, init_c, cap)), Expr::Ident(d_var)) =
                    (match_base_plus_bounded(sl), sr.as_ref())
                {
                    if self.loop_nonneg_u32.contains(d_var) {
                        if let Some((_, maxd)) = le_inv.iter().find(|(v, _)| v == d_var) {
                            let base_e = Expr::Ident(base);
                            let maxd_e = Expr::Ident(maxd.clone());
                            let init_sum = Expr::Binary(
                                BinOp::Add,
                                Box::new(base_e.clone()),
                                Box::new(Expr::Num(f64::from(init_c))),
                            );
                            let cap_sum = Expr::Binary(
                                BinOp::Add,
                                Box::new(base_e.clone()),
                                Box::new(cap.clone()),
                            );
                            return Some(vec![
                                Expr::Binary(
                                    BinOp::Le,
                                    Box::new(Expr::Num(0.0)),
                                    Box::new(base_e.clone()),
                                ),
                                Expr::Binary(BinOp::Le, Box::new(Expr::Num(0.0)), Box::new(cap)),
                                Expr::Binary(
                                    BinOp::Le,
                                    Box::new(Expr::Num(0.0)),
                                    Box::new(maxd_e.clone()),
                                ),
                                Expr::Binary(BinOp::Le, Box::new(maxd_e), Box::new(base_e)),
                                Expr::Binary(
                                    BinOp::Lt,
                                    Box::new(init_sum.clone()),
                                    Box::new(len.clone()),
                                ),
                                Expr::Binary(
                                    BinOp::Lt,
                                    Box::new(cap_sum.clone()),
                                    Box::new(len.clone()),
                                ),
                                Expr::Binary(
                                    BinOp::Le,
                                    Box::new(init_sum),
                                    Box::new(Expr::Num(f64::from(i32::MAX))),
                                ),
                                Expr::Binary(
                                    BinOp::Le,
                                    Box::new(cap_sum),
                                    Box::new(Expr::Num(f64::from(i32::MAX))),
                                ),
                            ]);
                        }
                    }
                }
            }
        }

        let c = self.counter?;

        // 3. Affine in `iv`: `scale * iv + offset` (supports positive offsets & small strides).
        if let Some(aff) = resolve_affine_iv(idx, &c.iv, local_defs, 0) {
            if let Some(guards) = derive_affine_guards(aff, c, len) {
                self.used_counter = true;
                return Some(guards);
            }
        }

        // 4. `base + iv >>> 0`, `(base + iv >>> 0) + C >>> 0`, or `(base + iv | 0) - sub >>> 0`.
        if let Some(shape) = resolve_base_iv_shape(
            idx,
            &c.iv,
            c.iv_alias.as_deref(),
            local_defs,
            self.assigned_in_loop,
        ) {
            if let BaseIvShape::AddConst { ref base, add } = shape {
                self.smi_narrow_bases
                    .entry(base.clone())
                    .and_modify(|cur| *cur = (*cur).max(add))
                    .or_insert(add);
            }
            self.used_counter = true;
            return Some(derive_base_iv_guards(shape, c, len));
        }

        // 5. Subtracted counter index `((iv - sub >>> 0) + k) >>> 0`:
        //    - Dominated by `if (iv >= sub)`: works for invariant `sub` (`big-js/div`) AND
        //      non-negative bitmasked loop-local `sub` with `k <= c.cond_offset` (`fflate/dflt`).
        //    - Ascending counter without `if (iv >= sub)` (`k == 0`, invariant `sub`):
        //      `0 <= iv && 0 <= sub && sub <= iv && bound <= sub + len && (bound | 0) === bound`
        //      (`fflate/inflt` LZ77 back-reference copy loop).
        let (sub_base_expr, add_k) = {
            let mut cur = match idx {
                Expr::Ident(id) => local_defs.get(id).unwrap_or(idx),
                other => other,
            };
            let inner = match cur {
                Expr::Binary(BinOp::UShr | BinOp::BitOr, l, r) if exact_u32(r) == Some(0) => {
                    l.as_ref()
                }
                other => other,
            };
            if let Expr::Binary(BinOp::Add, al, ar) = inner {
                if let Some(k) = exact_u32(ar) {
                    cur = match al.as_ref() {
                        Expr::Ident(id) => local_defs.get(id).unwrap_or(al),
                        other => other,
                    };
                    (cur, k)
                } else if let Some(k) = exact_u32(al) {
                    cur = match ar.as_ref() {
                        Expr::Ident(id) => local_defs.get(id).unwrap_or(ar),
                        other => other,
                    };
                    (cur, k)
                } else {
                    (cur, 0)
                }
            } else {
                (cur, 0)
            }
        };
        let sub_inner = match sub_base_expr {
            Expr::Binary(BinOp::UShr | BinOp::BitOr, l, r) if exact_u32(r) == Some(0) => l.as_ref(),
            other => other,
        };
        if let Expr::Binary(BinOp::Sub, sl, sr) = sub_inner {
            if let (Expr::Ident(lhs_id), Expr::Ident(sub_id)) = (sl.as_ref(), sr.as_ref()) {
                let is_iv = lhs_id == &c.iv || c.iv_alias.as_deref() == Some(lhs_id.as_str());
                if is_iv {
                    let dom_ge = ge_inv.iter().any(|(v, s)| v == lhs_id && s == sub_id);
                    let sub_is_inv = !self.assigned_in_loop.contains(sub_id);
                    let sub_is_nonneg_local = local_defs.get(sub_id).is_some_and(|d| {
                        extract_bitand_mask(d, self.assigned_in_loop)
                            .and_then(|m| exact_u32(&m))
                            .is_some_and(|mc| mc <= 0x7fff_ffff)
                    });
                    if dom_ge && add_k <= c.cond_offset && sub_is_nonneg_local {
                        self.used_counter = true;
                        let mut gs = Vec::new();
                        if c.bound != *len {
                            gs.push(Expr::Binary(
                                BinOp::Le,
                                Box::new(c.bound.clone()),
                                Box::new(len.clone()),
                            ));
                        }
                        return Some(gs);
                    }
                    if dom_ge && add_k == 0 && sub_is_inv {
                        self.used_counter = true;
                        return Some(vec![
                            Expr::Binary(
                                BinOp::Le,
                                Box::new(Expr::Num(0.0)),
                                Box::new(Expr::Ident(sub_id.clone())),
                            ),
                            Expr::Binary(
                                BinOp::Le,
                                Box::new(c.bound.clone()),
                                Box::new(Expr::Binary(
                                    BinOp::Add,
                                    Box::new(Expr::Ident(sub_id.clone())),
                                    Box::new(len.clone()),
                                )),
                            ),
                        ]);
                    }
                    if !c.is_countdown && c.cond_offset == 0 && add_k == 0 && sub_is_inv {
                        self.used_counter = true;
                        let iv_e = Expr::Ident(c.iv.clone());
                        let sub_e = Expr::Ident(sub_id.clone());
                        let mut gs = Vec::new();
                        if c.iv_min.is_none() {
                            gs.push(Expr::Binary(
                                BinOp::Le,
                                Box::new(Expr::Num(0.0)),
                                Box::new(iv_e.clone()),
                            ));
                            gs.push(Expr::Binary(
                                BinOp::StrictEq,
                                Box::new(jsast::i32_wrap(iv_e.clone())),
                                Box::new(iv_e.clone()),
                            ));
                        }
                        gs.push(Expr::Binary(
                            BinOp::Le,
                            Box::new(Expr::Num(0.0)),
                            Box::new(sub_e.clone()),
                        ));
                        gs.push(Expr::Binary(
                            BinOp::Le,
                            Box::new(sub_e.clone()),
                            Box::new(iv_e),
                        ));
                        gs.push(Expr::Binary(
                            BinOp::Le,
                            Box::new(c.bound.clone()),
                            Box::new(Expr::Binary(
                                BinOp::Add,
                                Box::new(sub_e),
                                Box::new(len.clone()),
                            )),
                        ));
                        gs.push(Expr::Binary(
                            BinOp::StrictEq,
                            Box::new(jsast::i32_wrap(c.bound.clone())),
                            Box::new(c.bound.clone()),
                        ));
                        return Some(gs);
                    }
                }
            }
        }

        None
    }

    fn strip_in_block(
        &mut self,
        stmts: &mut Vec<Stmt>,
        local_defs: &mut HashMap<String, Expr>,
        ge_inv: &mut Vec<(String, String)>,
        le_inv: &mut Vec<(String, String)>,
    ) {
        let mut i = 0;
        while i < stmts.len() {
            if let Some((idx, len)) = is_panic_bounds_check_if(&stmts[i], local_defs) {
                if let Some(guards) =
                    self.derive_check_guards(&idx, &len, local_defs, ge_inv, le_inv)
                {
                    self.all_guards.extend(guards);
                    stmts.remove(i);
                    self.removed += 1;
                    continue;
                }
            }
            match &mut stmts[i] {
                Stmt::ExprStmt(e) => record_local_assign_expr(e, local_defs),
                Stmt::If(cond, a, b) => {
                    let cond_ge: Option<(String, String)> = match cond {
                        Expr::Binary(BinOp::Ge, l, r) => match (l.as_ref(), r.as_ref()) {
                            (Expr::Ident(v), Expr::Ident(s)) => Some((v.clone(), s.clone())),
                            _ => None,
                        },
                        Expr::Binary(BinOp::Le, l, r) => match (l.as_ref(), r.as_ref()) {
                            (Expr::Ident(s), Expr::Ident(v)) => Some((v.clone(), s.clone())),
                            _ => None,
                        },
                        _ => None,
                    };
                    let cond_le: Option<(String, String)> = match cond {
                        Expr::Binary(BinOp::Le, l, r) => match (l.as_ref(), r.as_ref()) {
                            (Expr::Ident(v), Expr::Ident(inv))
                                if !self.assigned_in_loop.contains(inv) =>
                            {
                                Some((v.clone(), inv.clone()))
                            }
                            _ => None,
                        },
                        Expr::Binary(BinOp::Ge, l, r) => match (l.as_ref(), r.as_ref()) {
                            (Expr::Ident(inv), Expr::Ident(v))
                                if !self.assigned_in_loop.contains(inv) =>
                            {
                                Some((v.clone(), inv.clone()))
                            }
                            _ => None,
                        },
                        _ => None,
                    };
                    let prev_in_branch = self.in_branch;
                    let a_exits = super::util::stmts_definitely_exit_loop(a, None)
                        || stmts_definitely_diverge(a);
                    let b_exits = b.as_deref().is_some_and(|eb| {
                        super::util::stmts_definitely_exit_loop(eb, None)
                            || stmts_definitely_diverge(eb)
                    });
                    let mut a_defs = local_defs.clone();
                    if !stmts_definitely_diverge(a) {
                        let mut a_ge = ge_inv.clone();
                        let mut a_le = le_inv.clone();
                        if let Some(fact) = cond_ge {
                            a_ge.push(fact);
                        }
                        if let Some(fact) = cond_le {
                            a_le.push(fact);
                        }
                        self.in_branch = prev_in_branch || !b_exits;
                        self.strip_in_block(a, &mut a_defs, &mut a_ge, &mut a_le);
                    }
                    let mut b_defs_opt = None;
                    if let Some(b) = b {
                        if !stmts_definitely_diverge(b) {
                            let mut b_defs = local_defs.clone();
                            let mut b_ge = ge_inv.clone();
                            let mut b_le = le_inv.clone();
                            self.in_branch = prev_in_branch || !a_exits;
                            self.strip_in_block(b, &mut b_defs, &mut b_ge, &mut b_le);
                            b_defs_opt = Some(b_defs);
                        }
                    }
                    self.in_branch = prev_in_branch;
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
                    // Preserve `if (...) { idx = shifted_u15; } else { idx = 0; }` for shifted-u16
                    // bounds checks (`0 <= max_v >>> shift` is always satisfied).
                    let mut preserved_zero_or_shift: Vec<(String, Expr)> = Vec::new();
                    if let Some(ref b_defs) = b_defs_opt {
                        for k in &written {
                            if let (Some(ad), Some(bd)) = (a_defs.get(k), b_defs.get(k)) {
                                if exact_u32(bd) == Some(0)
                                    && extract_shifted_const_bound(
                                        ad,
                                        &a_defs,
                                        self.assigned_in_loop,
                                    )
                                    .is_some()
                                {
                                    // Inline 1 hop of `a_defs` so `local_defs` stays self-contained.
                                    if let Expr::Binary(BinOp::UShr, l, r) = ad {
                                        let l_inlined = match l.as_ref() {
                                            Expr::Ident(lid) => a_defs
                                                .get(lid)
                                                .cloned()
                                                .unwrap_or_else(|| (**l).clone()),
                                            other => other.clone(),
                                        };
                                        preserved_zero_or_shift.push((
                                            k.clone(),
                                            Expr::Binary(
                                                BinOp::UShr,
                                                Box::new(l_inlined),
                                                r.clone(),
                                            ),
                                        ));
                                    }
                                }
                            }
                        }
                    }
                    local_defs.retain(|k, v| {
                        !written.contains(k) && !written.iter().any(|w| expr_reads_ident(v, w))
                    });
                    for (k, v) in preserved_zero_or_shift {
                        local_defs.insert(k, v);
                    }
                }
                Stmt::Block(b) => self.strip_in_block(b, local_defs, ge_inv, le_inv),
                Stmt::Labeled(_, inner) => {
                    let mut written = HashSet::new();
                    collect_written_idents_stmts_with(
                        std::slice::from_ref(inner.as_ref()),
                        &mut written,
                        WriteScanMode::ALL,
                    );
                    if let Stmt::Block(b) = inner.as_mut() {
                        let mut b_defs = local_defs.clone();
                        let mut b_ge = ge_inv.clone();
                        let mut b_le = le_inv.clone();
                        self.strip_in_block(b, &mut b_defs, &mut b_ge, &mut b_le);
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

    #[test]
    fn minisearch_min_slice_len_eliminates_bracket_label_bounds_check() {
        let label = || Expr::Index(Box::new(jsast::id("i")), Box::new(jsast::string("label")));
        let mut body = vec![
            jsast::assign_stmt(
                jsast::id("Y"),
                jsast::member(label(), rcgjs_object::ptr::LEN),
            ),
            Stmt::If(
                jsast::binary(BinOp::Lt, jsast::id("Y"), jsast::id("d")),
                vec![jsast::assign_stmt(jsast::id("lim"), jsast::id("Y"))],
                Some(vec![jsast::assign_stmt(jsast::id("lim"), jsast::id("d"))]),
            ),
            jsast::assign_stmt(jsast::id("c"), Expr::Num(1.0)),
            Stmt::While(
                jsast::binary(BinOp::Lt, jsast::id("c"), jsast::id("lim")),
                vec![
                    jsast::assign_stmt(
                        jsast::id("Z"),
                        jsast::member(label(), rcgjs_object::ptr::LEN),
                    ),
                    Stmt::If(
                        Expr::Unary(
                            UnOp::Not,
                            Box::new(jsast::binary(BinOp::Lt, jsast::id("c"), jsast::id("Z"))),
                        ),
                        vec![Stmt::Throw(jsast::call(
                            jsast::id("core$panicking$panic_bounds_check$h"),
                            vec![jsast::id("c"), jsast::id("Z")],
                        ))],
                        None,
                    ),
                    jsast::assign_stmt(
                        jsast::id("c"),
                        jsast::binary(
                            BinOp::UShr,
                            jsast::binary(BinOp::Add, jsast::id("c"), Expr::Num(1.0)),
                            Expr::Num(0.0),
                        ),
                    ),
                ],
            ),
        ];
        eliminate_dominated_guards(&mut body);
        let js = jsast::stmt_to_string(&jsast::function(
            "prefix_bce",
            vec!["i".into(), "d".into()],
            body,
        ));
        assert!(
            !js.contains("panic_bounds_check"),
            "min(i[\"label\"].$l, d) must eliminate inner bounds check:\n{js}"
        );
    }

    #[test]
    fn regex_downward_utf8_loop_eliminates_bounds_check_and_soundness_guard() {
        let make_body = |len_name: &str| {
            vec![Stmt::If(
                jsast::binary(BinOp::StrictEq, jsast::id(len_name), Expr::Num(0.0)),
                vec![jsast::assign_stmt(jsast::id("h"), Expr::Null)],
                Some(vec![
                    jsast::assign_stmt(
                        jsast::id("d"),
                        jsast::binary(BinOp::Sub, jsast::id(len_name), Expr::Num(4.0)),
                    ),
                    jsast::assign_stmt(
                        jsast::id("k"),
                        Expr::Cond(
                            Box::new(jsast::binary(
                                BinOp::Gt,
                                jsast::id("d"),
                                Expr::Num(4294967295.0),
                            )),
                            Box::new(Expr::Num(4294967295.0)),
                            Box::new(Expr::Cond(
                                Box::new(jsast::binary(BinOp::Lt, jsast::id("d"), Expr::Num(0.0))),
                                Box::new(Expr::Num(0.0)),
                                Box::new(jsast::id("d")),
                            )),
                        ),
                    ),
                    jsast::assign_stmt(
                        jsast::id("c"),
                        jsast::binary(
                            BinOp::UShr,
                            jsast::binary(BinOp::Sub, jsast::id(len_name), Expr::Num(1.0)),
                            Expr::Num(0.0),
                        ),
                    ),
                    Stmt::While(
                        jsast::binary(BinOp::Gt, jsast::id("c"), jsast::id("k")),
                        vec![
                            Stmt::If(
                                Expr::Unary(
                                    UnOp::Not,
                                    Box::new(jsast::binary(
                                        BinOp::Lt,
                                        jsast::id("c"),
                                        jsast::id(len_name),
                                    )),
                                ),
                                vec![Stmt::Throw(jsast::call(
                                    jsast::id("core$panicking$panic_bounds_check$h"),
                                    vec![jsast::id("c"), jsast::id(len_name)],
                                ))],
                                None,
                            ),
                            jsast::assign_stmt(
                                jsast::id("c"),
                                jsast::binary(
                                    BinOp::UShr,
                                    jsast::binary(BinOp::Sub, jsast::id("c"), Expr::Num(1.0)),
                                    Expr::Num(0.0),
                                ),
                            ),
                        ],
                    ),
                ]),
            )]
        };
        let mut ok_body = make_body("s$len");
        eliminate_dominated_guards(&mut ok_body);
        let ok_js =
            jsast::stmt_to_string(&jsast::function("utf8_ok", vec!["s$len".into()], ok_body));
        assert!(
            !ok_js.contains("panic_bounds_check"),
            "downward UTF-8 loop with nonneg u32 len must eliminate c < s$len:\n{ok_js}"
        );

        // Negative: unconstrained parameter `b` (could be negative!) must keep bounds check.
        let mut neg_body = make_body("b");
        eliminate_dominated_guards(&mut neg_body);
        let neg_js =
            jsast::stmt_to_string(&jsast::function("utf8_neg", vec!["b".into()], neg_body));
        assert!(
            neg_js.contains("panic_bounds_check"),
            "unconstrained signed/float param must NOT eliminate downward bounds check:\n{neg_js}"
        );
    }

    #[test]
    fn regex_back_to_back_field_chain_bitset_len_bce() {
        let mut body = vec![
            jsast::assign_stmt(jsast::id("ac"), jsast::member(jsast::id("H"), "bitset")),
            jsast::assign_stmt(jsast::id("aJ"), jsast::member(jsast::id("ac"), "len")),
            Stmt::If(
                Expr::Unary(
                    UnOp::Not,
                    Box::new(jsast::binary(BinOp::Lt, jsast::id("r"), jsast::id("aJ"))),
                ),
                vec![Stmt::Throw(jsast::call(
                    jsast::id("core$panicking$panic_bounds_check$1"),
                    vec![jsast::id("r"), jsast::id("aJ")],
                ))],
                None,
            ),
            Stmt::If(
                jsast::id("flag"),
                vec![
                    jsast::assign_stmt(jsast::id("ad"), jsast::member(jsast::id("H"), "bitset")),
                    jsast::assign_stmt(jsast::id("aL"), jsast::member(jsast::id("ad"), "len")),
                    Stmt::If(
                        Expr::Unary(
                            UnOp::Not,
                            Box::new(jsast::binary(BinOp::Lt, jsast::id("r"), jsast::id("aL"))),
                        ),
                        vec![Stmt::Throw(jsast::call(
                            jsast::id("core$panicking$panic_bounds_check$2"),
                            vec![jsast::id("r"), jsast::id("aL")],
                        ))],
                        None,
                    ),
                ],
                None,
            ),
        ];
        eliminate_dominated_guards(&mut body);
        let js = jsast::stmt_to_string(&jsast::function(
            "bitset_bce",
            vec!["H".into(), "r".into(), "flag".into()],
            body,
        ));
        assert_eq!(
            js.matches("panic_bounds_check").count(),
            1,
            "second H.bitset.len check must be eliminated as dominated:\n{js}"
        );
    }

    #[test]
    fn fflate_min_const_and_outer_loop_upper_bound_eliminates_lt_259() {
        let mut body = vec![
            jsast::assign_stmt(
                jsast::id("aJ"),
                Expr::Cond(
                    Box::new(jsast::binary(
                        BinOp::Lt,
                        Expr::Num(258.0),
                        jsast::id("D$len"),
                    )),
                    Box::new(Expr::Num(258.0)),
                    Box::new(jsast::id("D$len")),
                ),
            ),
            jsast::assign_stmt(jsast::id("j"), Expr::Num(2.0)),
            Stmt::LoopForever(
                None,
                vec![
                    Stmt::If(
                        jsast::id("done"),
                        vec![
                            jsast::assign_stmt(jsast::id("l"), jsast::id("j")),
                            Stmt::Break(None),
                        ],
                        None,
                    ),
                    jsast::assign_stmt(jsast::id("h"), Expr::Num(0.0)),
                    Stmt::While(
                        jsast::binary(BinOp::Lt, jsast::id("h"), jsast::id("aJ")),
                        vec![jsast::assign_stmt(
                            jsast::id("h"),
                            jsast::binary(
                                BinOp::BitOr,
                                jsast::binary(BinOp::Add, jsast::id("h"), Expr::Num(1.0)),
                                Expr::Num(0.0),
                            ),
                        )],
                    ),
                    Stmt::If(
                        jsast::binary(BinOp::Gt, jsast::id("h"), jsast::id("j")),
                        vec![jsast::assign_stmt(jsast::id("j"), jsast::id("h"))],
                        None,
                    ),
                ],
            ),
            Stmt::If(
                Expr::Unary(
                    UnOp::Not,
                    Box::new(jsast::binary(BinOp::Lt, jsast::id("l"), Expr::Num(259.0))),
                ),
                vec![Stmt::Throw(jsast::call(
                    jsast::id("core$panicking$panic_bounds_check$h"),
                    vec![jsast::id("l"), Expr::Num(259.0)],
                ))],
                None,
            ),
        ];
        eliminate_dominated_guards(&mut body);
        let js = jsast::stmt_to_string(&jsast::function(
            "fflate_259",
            vec!["D$len".into(), "done".into()],
            body,
        ));
        assert!(
            !js.contains("panic_bounds_check"),
            "min(258, D$len) + counted loop must eliminate l < 259 check:\n{js}"
        );
    }

    #[test]
    fn versioned_add_const_fast_clone_smi_narrows_base_iv_indices() {
        let mut body = vec![
            jsast::assign_stmt(jsast::id("d"), Expr::Num(0.0)),
            Stmt::LoopForever(
                None,
                vec![Stmt::If(
                    jsast::binary(BinOp::Lt, jsast::id("d"), jsast::id("j")),
                    vec![
                        jsast::assign_stmt(
                            jsast::id("s"),
                            jsast::binary(
                                BinOp::UShr,
                                jsast::binary(BinOp::Add, jsast::id("d"), Expr::Num(1.0)),
                                Expr::Num(0.0),
                            ),
                        ),
                        jsast::assign_stmt(
                            jsast::id("t"),
                            jsast::binary(
                                BinOp::UShr,
                                jsast::binary(BinOp::Add, jsast::id("m"), jsast::id("d")),
                                Expr::Num(0.0),
                            ),
                        ),
                        Stmt::If(
                            Expr::Unary(
                                UnOp::Not,
                                Box::new(jsast::binary(BinOp::Lt, jsast::id("t"), jsast::id("q"))),
                            ),
                            vec![Stmt::Throw(jsast::call(
                                jsast::id("core$panicking$panic_bounds_check$1"),
                                vec![jsast::id("t"), jsast::id("q")],
                            ))],
                            None,
                        ),
                        jsast::assign_stmt(
                            jsast::id("v"),
                            jsast::binary(
                                BinOp::UShr,
                                jsast::binary(
                                    BinOp::Add,
                                    jsast::binary(
                                        BinOp::BitOr,
                                        jsast::binary(BinOp::Add, jsast::id("m"), jsast::id("d")),
                                        Expr::Num(0.0),
                                    ),
                                    Expr::Num(1.0),
                                ),
                                Expr::Num(0.0),
                            ),
                        ),
                        Stmt::If(
                            Expr::Unary(
                                UnOp::Not,
                                Box::new(jsast::binary(BinOp::Lt, jsast::id("v"), jsast::id("q"))),
                            ),
                            vec![Stmt::Throw(jsast::call(
                                jsast::id("core$panicking$panic_bounds_check$2"),
                                vec![jsast::id("v"), jsast::id("q")],
                            ))],
                            None,
                        ),
                        jsast::assign_stmt(jsast::id("d"), jsast::id("s")),
                    ],
                    Some(vec![Stmt::Break(None)]),
                )],
            ),
        ];
        version_checked_loops(&mut body);
        let js = jsast::stmt_to_string(&jsast::function(
            "lev_dp",
            vec!["j".into(), "m".into(), "q".into()],
            body,
        ));
        let else_pos = js.find("} else {").expect("versioned if/else emitted");
        let fast = &js[..else_pos];
        assert!(
            fast.contains("q <= 2147483647")
                && fast.contains("s = d + 1 | 0;")
                && fast.contains("t = m + d | 0;")
                && fast.contains("v = (m + d | 0) + 1 | 0;"),
            "expected Smi narrowing inside versioned fast loop:\n{js}"
        );
    }
}
