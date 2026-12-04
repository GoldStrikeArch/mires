//! Flow-sensitive numeric/integer domain tracking (`NumEnv`) and unsigned range check folding
//! (`(x >= A && x <= B)` -> `(x - A >>> 0) <= (B - A)`).

use std::collections::{HashMap, HashSet};

use rcgjs_object::jsast::{self, ArrowBody, BinOp, Expr, Stmt, UnOp, Visit};

use super::super::ast_util::{
    collect_written_idents_expr, collect_written_idents_stmt, collect_written_idents_stmts,
    exact_f64_lit, exact_i32, exact_u32, expr_has_side_effect, expr_reads_ident, ident_member,
    is_pos_zero, is_pure_math_callee, math_member, rt_call, stmts_definitely_exit,
    tally_ident_reads_stmts, visit_local_writes_expr_with, visit_local_writes_stmts, LocalWrite,
    WriteScanMode,
};
use super::fold::is_pure_index_expr;

// =============================================================================================
// Flow-sensitive numeric/integer domain tracking (shared by range folding & ASCII LUTs)
// =============================================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum NumKind {
    /// Exact integer in `[0, 0x7fff_ffff]` (never `NaN`, fractional, negative, or `>= 2^31`).
    NonNegI31,
    /// Exact integer in `[0, 0xffff_ffff]` (`Uint32`, never `NaN` or fractional).
    U32,
    /// Exact integer in `[-2^31, 2^31 - 1]` (`Int32`, never `NaN` or fractional).
    I32,
    /// Value in `{0..=0x7fff_ffff} ∪ {NaN}` (e.g. `s.charCodeAt(idx)` without locally proven bounds).
    NonNegI31OrNan,
    /// Guaranteed JS `number` (may be float / `NaN` / `Infinity`, NEVER string/object/bool).
    Numeric,
}

impl NumKind {
    fn join(self, other: Self) -> Self {
        if self == other {
            return self;
        }
        match (self, other) {
            (Self::NonNegI31, Self::U32) | (Self::U32, Self::NonNegI31) => Self::U32,
            (Self::NonNegI31, Self::I32) | (Self::I32, Self::NonNegI31) => Self::I32,
            (Self::NonNegI31, Self::NonNegI31OrNan) | (Self::NonNegI31OrNan, Self::NonNegI31) => {
                Self::NonNegI31OrNan
            }
            _ => Self::Numeric,
        }
    }

    pub(super) fn is_exact_int32_or_u32(self) -> bool {
        matches!(self, Self::NonNegI31 | Self::U32 | Self::I32)
    }

    pub(super) fn is_nonneg_int(self) -> bool {
        matches!(self, Self::NonNegI31 | Self::U32)
    }
}

#[derive(Clone, Default)]
pub(super) struct NumEnv {
    vars: HashMap<String, NumKind>,
    /// Variables proven to hold `null` (niche `Option::None` arm).
    known_null: HashSet<String>,
    /// Variables proven to hold either `null` or `NumKind` (niche `Option<u8>` / `Option<u32>`).
    nullable_vars: HashMap<String, NumKind>,
    /// `len_var -> str_var` when `len_var = str_var.length`.
    str_lens: HashMap<String, String>,
    /// Pairs `(idx_var, str_var)` proven `0 <= idx_var < str_var.length`.
    in_bounds: HashSet<(String, String)>,
    /// String vars proven `s.length > 0`.
    nonempty_strs: HashSet<String>,
}

impl NumEnv {
    pub(super) fn invalidate(&mut self, var: &str) {
        self.vars.remove(var);
        self.known_null.remove(var);
        self.nullable_vars.remove(var);
        self.str_lens.remove(var);
        self.str_lens.retain(|_, s| s != var);
        self.in_bounds.retain(|(i, s)| i != var && s != var);
        self.nonempty_strs.remove(var);
    }

    pub(super) fn invalidate_written_expr(&mut self, expr: &Expr) {
        let mut written = HashSet::new();
        collect_written_idents_expr(expr, &mut written);
        for w in written {
            self.invalidate(&w);
        }
    }

    pub(super) fn invalidate_written_stmts(&mut self, stmts: &[Stmt]) {
        let mut written = HashSet::new();
        collect_written_idents_stmts(stmts, &mut written);
        for w in written {
            self.invalidate(&w);
        }
    }

    fn is_nonneg_int(&self, var: &str) -> bool {
        self.vars.get(var).is_some_and(|k| k.is_nonneg_int())
    }

    fn is_nonneg_i31_expr(&self, expr: &Expr) -> bool {
        self.classify_expr(expr) == Some(NumKind::NonNegI31)
    }

    fn resolve_str_len(&self, expr: &Expr) -> Option<String> {
        if let Some(s) = ident_member(expr, "length") {
            return Some(s.to_owned());
        }
        match expr {
            Expr::Ident(d) => self.str_lens.get(d).cloned(),
            _ => None,
        }
    }

    fn is_char_code_at_in_bounds(&self, recv: &Expr, idx: &Expr) -> bool {
        match recv {
            Expr::Str(lit) => {
                exact_u32(idx).is_some_and(|k| (k as usize) < lit.encode_utf16().count())
            }
            Expr::Ident(s) => {
                if is_pos_zero(idx) && self.nonempty_strs.contains(s) {
                    return true;
                }
                if let Expr::Ident(iv) = idx {
                    if self.in_bounds.contains(&(iv.clone(), s.clone())) {
                        return true;
                    }
                }
                false
            }
            _ => false,
        }
    }

    pub(super) fn classify_expr(&self, expr: &Expr) -> Option<NumKind> {
        match expr {
            Expr::Ident(id) => self.vars.get(id).copied(),
            Expr::Num(n) => {
                if n.is_finite() && n.fract() == 0.0 {
                    if *n >= 0.0 && *n <= 2147483647.0 {
                        Some(NumKind::NonNegI31)
                    } else if *n >= 0.0 && *n <= 4294967295.0 {
                        Some(NumKind::U32)
                    } else if *n >= -2147483648.0 && *n <= 2147483647.0 {
                        Some(NumKind::I32)
                    } else {
                        Some(NumKind::Numeric)
                    }
                } else {
                    Some(NumKind::Numeric)
                }
            }
            Expr::RawNum(s) => {
                if let Ok(v) = s.parse::<i64>() {
                    if (0..=0x7fff_ffff).contains(&v) {
                        Some(NumKind::NonNegI31)
                    } else if (0..=0xffff_ffff).contains(&v) {
                        Some(NumKind::U32)
                    } else if (-0x8000_0000..=0x7fff_ffff).contains(&v) {
                        Some(NumKind::I32)
                    } else {
                        Some(NumKind::Numeric)
                    }
                } else {
                    Some(NumKind::Numeric)
                }
            }
            Expr::Unary(UnOp::BitNot, _) => Some(NumKind::I32),
            Expr::Unary(UnOp::Neg, _) => {
                if let Some(v) = exact_i32(expr) {
                    Some(if v >= 0 {
                        NumKind::NonNegI31
                    } else {
                        NumKind::I32
                    })
                } else {
                    Some(NumKind::Numeric)
                }
            }
            Expr::Unary(UnOp::Pos, _) => Some(NumKind::Numeric),
            Expr::Binary(BinOp::UShr, _, r) => {
                if exact_u32(r).is_some_and(|k| (k & 31) >= 1) {
                    Some(NumKind::NonNegI31)
                } else {
                    Some(NumKind::U32)
                }
            }
            Expr::Binary(BinOp::BitAnd, l, r) => {
                if self.is_nonneg_i31_expr(l) || self.is_nonneg_i31_expr(r) {
                    Some(NumKind::NonNegI31)
                } else {
                    Some(NumKind::I32)
                }
            }
            Expr::Binary(BinOp::BitOr | BinOp::BitXor, l, r) => {
                if self.is_nonneg_i31_expr(l) && self.is_nonneg_i31_expr(r) {
                    Some(NumKind::NonNegI31)
                } else {
                    Some(NumKind::I32)
                }
            }
            Expr::Binary(BinOp::Shl | BinOp::Shr, _, _) => Some(NumKind::I32),
            Expr::Binary(BinOp::Sub | BinOp::Mul | BinOp::Div | BinOp::Rem, _, _) => {
                Some(NumKind::Numeric)
            }
            Expr::Binary(BinOp::Add, l, r) => {
                if self.classify_expr(l).is_some() && self.classify_expr(r).is_some() {
                    Some(NumKind::Numeric)
                } else {
                    None
                }
            }
            Expr::Call(callee, args) => match (math_member(callee), args.len()) {
                (Some("clz32"), 1) => Some(NumKind::NonNegI31),
                (Some("imul"), 2) => Some(NumKind::I32),
                _ => match callee.as_ref() {
                    Expr::Member(obj, prop)
                        if prop == "charCodeAt"
                            && args.len() == 1
                            && matches!(obj.as_ref(), Expr::Ident(_) | Expr::Str(_)) =>
                    {
                        Some(if self.is_char_code_at_in_bounds(obj, &args[0]) {
                            NumKind::NonNegI31
                        } else {
                            NumKind::NonNegI31OrNan
                        })
                    }
                    _ => None,
                },
            },
            Expr::Cond(_, t, e) => match (self.classify_expr(t), self.classify_expr(e)) {
                (Some(a), Some(b)) => Some(a.join(b)),
                _ => None,
            },
            _ => None,
        }
    }

    pub(super) fn update_assign(&mut self, dst: &str, rhs: &Expr) {
        let kind = self.classify_expr(rhs);
        let is_null = matches!(rhs, Expr::Null)
            || matches!(rhs, Expr::Ident(src) if self.known_null.contains(src));
        let nullable_kind = match rhs {
            Expr::Ident(src) => self.nullable_vars.get(src).copied(),
            Expr::Cond(_, t, e) => match (self.classify_expr(t), self.classify_expr(e)) {
                (Some(k), None) if matches!(e.as_ref(), Expr::Null) => Some(k),
                (None, Some(k)) if matches!(t.as_ref(), Expr::Null) => Some(k),
                _ => None,
            },
            _ => None,
        };
        let str_len_src = ident_member(rhs, "length").map(str::to_owned);
        self.invalidate(dst);
        if let Some(k) = kind {
            self.vars.insert(dst.to_owned(), k);
        } else if is_null {
            self.known_null.insert(dst.to_owned());
        } else if let Some(nk) = nullable_kind {
            self.nullable_vars.insert(dst.to_owned(), nk);
        }
        if let Some(s) = str_len_src {
            if s != dst {
                self.str_lens.insert(dst.to_owned(), s);
            }
        }
    }

    pub(super) fn apply_cond_facts(&mut self, cond: &Expr, truth: bool) {
        match (cond, truth) {
            (Expr::Unary(UnOp::Not, inner), t) => self.apply_cond_facts(inner, !t),
            (Expr::Binary(BinOp::And, l, r), true) => {
                self.apply_cond_facts(l, true);
                self.apply_cond_facts(r, true);
            }
            (Expr::Binary(BinOp::Or, l, r), false) => {
                self.apply_cond_facts(l, false);
                self.apply_cond_facts(r, false);
            }
            (Expr::Binary(op, l, r), true) => self.apply_true_cmp_facts(*op, l, r),
            (Expr::Binary(op, l, r), false) => self.apply_false_cmp_facts(*op, l, r),
            _ => {}
        }
    }

    fn apply_true_cmp_facts(&mut self, op: BinOp, l: &Expr, r: &Expr) {
        // Any numeric relational/equality check succeeding proves the operand is not `NaN`.
        if matches!(
            op,
            BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge | BinOp::StrictEq
        ) {
            if let Expr::Ident(v) = l {
                if self.vars.get(v) == Some(&NumKind::NonNegI31OrNan)
                    && (exact_f64_lit(r).is_some_and(|n| !n.is_nan())
                        || matches!(r, Expr::Ident(v2) if v2 == v))
                {
                    self.vars.insert(v.clone(), NumKind::NonNegI31);
                }
            }
            if let Expr::Ident(v) = r {
                if self.vars.get(v) == Some(&NumKind::NonNegI31OrNan)
                    && exact_f64_lit(l).is_some_and(|n| !n.is_nan())
                {
                    self.vars.insert(v.clone(), NumKind::NonNegI31);
                }
            }
        }
        match op {
            BinOp::Lt => self.record_lt_str_len(l, r),
            BinOp::Gt => self.record_lt_str_len(r, l),
            BinOp::StrictNe => {
                self.record_ne_zero_str_len(l, r);
                self.refine_null_check(l, r, false);
            }
            BinOp::StrictEq => {
                self.refine_null_check(l, r, true);
            }
            _ => {}
        }
    }

    fn apply_false_cmp_facts(&mut self, op: BinOp, l: &Expr, r: &Expr) {
        match op {
            BinOp::Ge => self.record_lt_str_len(l, r),
            BinOp::Le => self.record_lt_str_len(r, l),
            BinOp::StrictEq => {
                self.record_ne_zero_str_len(l, r);
                self.refine_null_check(l, r, false);
            }
            BinOp::StrictNe => {
                self.refine_null_check(l, r, true);
            }
            _ => {}
        }
    }

    fn refine_null_check(&mut self, l: &Expr, r: &Expr, is_null_branch: bool) {
        let ident = match (l, r) {
            (Expr::Ident(v), Expr::Null) | (Expr::Null, Expr::Ident(v)) => v,
            _ => return,
        };
        if is_null_branch {
            self.vars.remove(ident);
            self.nullable_vars.remove(ident);
            self.known_null.insert(ident.clone());
        } else {
            self.known_null.remove(ident);
            if let Some(nk) = self.nullable_vars.remove(ident) {
                self.vars.insert(ident.clone(), nk);
            }
        }
    }

    fn record_lt_str_len(&mut self, idx_or_zero: &Expr, len_expr: &Expr) {
        if let Some(s) = self.resolve_str_len(len_expr) {
            if let Expr::Ident(iv) = idx_or_zero {
                if self.is_nonneg_int(iv) {
                    self.in_bounds.insert((iv.clone(), s));
                }
            } else if is_pos_zero(idx_or_zero) {
                self.nonempty_strs.insert(s);
            }
        }
    }

    fn record_ne_zero_str_len(&mut self, l: &Expr, r: &Expr) {
        if let Some(s) = self.resolve_str_len(l) {
            if is_pos_zero(r) {
                self.nonempty_strs.insert(s);
            }
        } else if let Some(s) = self.resolve_str_len(r) {
            if is_pos_zero(l) {
                self.nonempty_strs.insert(s);
            }
        }
    }

    fn join_with(&mut self, other: &Self) {
        let mut next_vars = HashMap::new();
        for (k, &v1) in &self.vars {
            if let Some(&v2) = other.vars.get(k) {
                next_vars.insert(k.clone(), v1.join(v2));
            }
        }
        let next_null: HashSet<String> = self
            .known_null
            .intersection(&other.known_null)
            .cloned()
            .collect();
        let mut next_nullable = HashMap::new();
        let cand_keys: HashSet<&String> = self
            .vars
            .keys()
            .chain(self.nullable_vars.keys())
            .chain(other.vars.keys())
            .chain(other.nullable_vars.keys())
            .collect();
        for k in cand_keys {
            if next_vars.contains_key(k) {
                continue;
            }
            let a_num = self
                .vars
                .get(k)
                .copied()
                .or_else(|| self.nullable_vars.get(k).copied());
            let b_num = other
                .vars
                .get(k)
                .copied()
                .or_else(|| other.nullable_vars.get(k).copied());
            let a_null = self.known_null.contains(k);
            let b_null = other.known_null.contains(k);
            let merged = match (a_num, a_null, b_num, b_null) {
                (Some(ka), false, None, true) => Some(ka),
                (None, true, Some(kb), false) => Some(kb),
                (Some(ka), _, Some(kb), _) => Some(ka.join(kb)),
                _ => None,
            };
            if let Some(mk) = merged {
                next_nullable.insert(k.clone(), mk);
            }
        }
        self.vars = next_vars;
        self.known_null = next_null;
        self.nullable_vars = next_nullable;
        self.str_lens
            .retain(|k, v| other.str_lens.get(k) == Some(v));
        self.in_bounds.retain(|p| other.in_bounds.contains(p));
        self.nonempty_strs
            .retain(|s| other.nonempty_strs.contains(s));
    }

    /// Merges post-`if` environments into `self` accounting for exiting branches.
    pub(super) fn merge_if_branches(
        &mut self,
        cond: &Expr,
        mut then_env: Self,
        then_exits: bool,
        else_result: Option<(Self, bool)>,
    ) {
        if let Some((else_env, else_exits)) = else_result {
            match (then_exits, else_exits) {
                (true, false) => *self = else_env,
                (false, true) => *self = then_env,
                (false, false) => {
                    then_env.join_with(&else_env);
                    *self = then_env;
                }
                (true, true) => {}
            }
        } else if then_exits {
            self.apply_cond_facts(cond, false);
        } else {
            let mut fallthrough_env = self.clone();
            fallthrough_env.apply_cond_facts(cond, false);
            then_env.join_with(&fallthrough_env);
            *self = then_env;
        }
    }

    /// Computes a sound loop-entry `NumEnv` by invalidating all variables written inside the loop
    /// except those whose every in-loop assignment stays within a provable `NumKind` fixed point
    /// (e.g. counted index `m = m + 1 >>> 0` staying `U32`).
    pub(super) fn prepare_for_loop(&self, cond: Option<&Expr>, body: &[Stmt]) -> Self {
        let mut written = HashSet::new();
        if let Some(c) = cond {
            collect_written_idents_expr(c, &mut written);
        }
        collect_written_idents_stmts(body, &mut written);
        let mut loop_env = self.clone();
        for w in &written {
            loop_env.known_null.remove(w);
            loop_env.nullable_vars.remove(w);
            loop_env.str_lens.remove(w);
            loop_env.str_lens.retain(|_, s| s != w);
            loop_env.in_bounds.retain(|(i, s)| i != w && s != w);
            loop_env.nonempty_strs.remove(w);
        }

        let mut rhs_map: HashMap<String, Vec<Expr>> = HashMap::new();
        let mut disq: HashSet<String> = HashSet::new();
        let mut record_write =
            |name: &str, kind: LocalWrite<'_>, ctx: super::super::ast_util::LocalWriteCtx| {
                match kind {
                    LocalWrite::Assign(rhs) if !ctx.in_closure => {
                        rhs_map
                            .entry(name.to_owned())
                            .or_default()
                            .push(rhs.clone());
                    }
                    _ => {
                        disq.insert(name.to_owned());
                    }
                }
            };
        let mut has_raw = false;
        if let Some(c) = cond {
            has_raw |=
                visit_local_writes_expr_with(c, WriteScanMode::ALL, &mut record_write).has_raw;
        }
        has_raw |= visit_local_writes_stmts(body, &mut record_write).has_raw;
        if has_raw {
            loop_env.vars.clear();
            return loop_env;
        }

        // Fixed point over written vars that already had a `NumKind` on loop entry.
        for w in &written {
            if disq.contains(w) || !loop_env.vars.contains_key(w) {
                loop_env.vars.remove(w);
            }
        }
        for _ in 0..4 {
            let mut changed = false;
            let keys: Vec<String> = written
                .iter()
                .filter(|w| loop_env.vars.contains_key(*w))
                .cloned()
                .collect();
            for v in keys {
                let mut joined = loop_env.vars[&v];
                let mut ok = true;
                if let Some(rhss) = rhs_map.get(&v) {
                    for rhs in rhss {
                        if let Some(rk) = loop_env.classify_expr(rhs) {
                            joined = joined.join(rk);
                        } else {
                            ok = false;
                            break;
                        }
                    }
                }
                if !ok {
                    loop_env.vars.remove(&v);
                    changed = true;
                } else if loop_env.vars[&v] != joined {
                    loop_env.vars.insert(v, joined);
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        loop_env
    }
}

/// Returns `true` iff `expr` is a pure, side-effect-free integer/charCodeAt expression safe to
/// duplicate or fold from 2 evaluations down to 1.
pub(super) fn is_pure_range_operand(expr: &Expr) -> bool {
    match expr {
        Expr::Ident(_) => true,
        Expr::Unary(UnOp::BitNot, inner) => is_pure_index_expr(inner),
        Expr::Binary(
            BinOp::BitAnd | BinOp::BitOr | BinOp::BitXor | BinOp::Shl | BinOp::Shr | BinOp::UShr,
            l,
            r,
        ) => is_pure_index_expr(l) && is_pure_index_expr(r),
        Expr::Call(callee, args) => match (math_member(callee), args.len()) {
            (Some("clz32"), 1) => is_pure_index_expr(&args[0]),
            (Some("imul"), 2) => is_pure_index_expr(&args[0]) && is_pure_index_expr(&args[1]),
            _ => matches!(
                callee.as_ref(),
                Expr::Member(obj, prop)
                    if prop == "charCodeAt"
                        && args.len() == 1
                        && matches!(obj.as_ref(), Expr::Ident(_) | Expr::Str(_))
                        && is_pure_index_expr(&args[0])
            ),
        },
        _ => false,
    }
}

// =============================================================================================
// Unsigned Range Check Folding `(x >= A && x <= B)` -> `(x - A >>> 0) <= (B - A)`
// =============================================================================================

#[derive(Clone, Copy, Debug)]
enum RangeBound {
    /// Inclusive lower bound `x >= lo` (or `x < lo` in negated `||` form).
    Lo(i64),
    /// Inclusive upper bound `x <= hi` (or `x > hi` in negated `||` form).
    Hi(i64),
}

fn exact_i64_i32(expr: &Expr) -> Option<i64> {
    exact_i32(expr).map(i64::from)
}

/// Extracts `(operand, RangeBound)` from a single comparison for an inclusive `&&` range check.
/// Tightens strict `<`/`>` by 1 (sound only once the caller proves `operand` is integer or
/// `NonNegI31OrNan`).
fn extract_in_range_bound(expr: &Expr) -> Option<(Expr, RangeBound)> {
    let Expr::Binary(op, l, r) = expr else {
        return None;
    };
    if let Some(c) = exact_i64_i32(r) {
        if is_pure_range_operand(l) {
            return match op {
                BinOp::Ge => Some(((**l).clone(), RangeBound::Lo(c))),
                BinOp::Gt => Some(((**l).clone(), RangeBound::Lo(c + 1))),
                BinOp::Le => Some(((**l).clone(), RangeBound::Hi(c))),
                BinOp::Lt => Some(((**l).clone(), RangeBound::Hi(c - 1))),
                _ => None,
            };
        }
    }
    if let Some(c) = exact_i64_i32(l) {
        if is_pure_range_operand(r) {
            return match op {
                BinOp::Le => Some(((**r).clone(), RangeBound::Lo(c))),
                BinOp::Lt => Some(((**r).clone(), RangeBound::Lo(c + 1))),
                BinOp::Ge => Some(((**r).clone(), RangeBound::Hi(c))),
                BinOp::Gt => Some(((**r).clone(), RangeBound::Hi(c - 1))),
                _ => None,
            };
        }
    }
    None
}

/// Extracts `(operand, RangeBound)` from a single comparison for an exclusive `||` outside-range
/// check (`x < lo || x > hi` -> `(x - lo >>> 0) > (hi - lo)`).
fn extract_out_range_bound(expr: &Expr) -> Option<(Expr, RangeBound)> {
    let Expr::Binary(op, l, r) = expr else {
        return None;
    };
    if let Some(c) = exact_i64_i32(r) {
        if is_pure_range_operand(l) {
            return match op {
                BinOp::Lt => Some(((**l).clone(), RangeBound::Lo(c))),
                BinOp::Le => Some(((**l).clone(), RangeBound::Lo(c + 1))),
                BinOp::Gt => Some(((**l).clone(), RangeBound::Hi(c))),
                BinOp::Ge => Some(((**l).clone(), RangeBound::Hi(c - 1))),
                _ => None,
            };
        }
    }
    if let Some(c) = exact_i64_i32(l) {
        if is_pure_range_operand(r) {
            return match op {
                BinOp::Gt => Some(((**r).clone(), RangeBound::Lo(c))),
                BinOp::Ge => Some(((**r).clone(), RangeBound::Lo(c + 1))),
                BinOp::Lt => Some(((**r).clone(), RangeBound::Hi(c))),
                BinOp::Le => Some(((**r).clone(), RangeBound::Hi(c - 1))),
                _ => None,
            };
        }
    }
    None
}

fn try_fold_range_pair(cmp1: &Expr, cmp2: &Expr, negated: bool, env: &NumEnv) -> Option<Expr> {
    let (x1, b1) = if negated {
        extract_out_range_bound(cmp1)?
    } else {
        extract_in_range_bound(cmp1)?
    };
    let (x2, b2) = if negated {
        extract_out_range_bound(cmp2)?
    } else {
        extract_in_range_bound(cmp2)?
    };
    if x1 != x2 {
        return None;
    }
    let (lo, hi) = match (b1, b2) {
        (RangeBound::Lo(lo), RangeBound::Hi(hi)) | (RangeBound::Hi(hi), RangeBound::Lo(lo)) => {
            (lo, hi)
        }
        _ => return None,
    };
    let kind = env.classify_expr(&x1)?;
    build_folded_range_check(&x1, lo, hi, negated, kind)
}

fn build_folded_range_check(
    x: &Expr,
    lo: i64,
    hi: i64,
    negated: bool,
    kind: NumKind,
) -> Option<Expr> {
    // Integer-tightened bounds (`>` -> `+ 1`, `<` -> `- 1`) are only sound for exact
    // 32-bit integers or `NonNegI31OrNan`; arbitrary floats (`NumKind::Numeric`) can lie
    // strictly between consecutive integers (e.g. `t > 0 && t < 1` -> `lo = 1 > hi = 0`).
    if !(kind.is_exact_int32_or_u32() || kind == NumKind::NonNegI31OrNan) {
        return None;
    }
    if lo < 0 || hi > i64::from(i32::MAX) {
        return None;
    }
    if lo > hi {
        return if !negated {
            Some(Expr::Bool(false))
        } else if kind.is_exact_int32_or_u32() {
            Some(Expr::Bool(true))
        } else {
            None
        };
    }
    if lo == hi {
        return if !negated && (kind.is_exact_int32_or_u32() || kind == NumKind::NonNegI31OrNan) {
            Some(jsast::binary(
                BinOp::StrictEq,
                x.clone(),
                Expr::Num(lo as f64),
            ))
        } else if negated && kind.is_exact_int32_or_u32() {
            Some(jsast::binary(
                BinOp::StrictNe,
                x.clone(),
                Expr::Num(lo as f64),
            ))
        } else {
            None
        };
    }
    // Now `0 <= lo < hi <= 0x7fff_ffff`.
    let cmp_op = if negated { BinOp::Gt } else { BinOp::Le };
    if lo == 0 {
        if kind.is_nonneg_int() {
            return Some(jsast::binary(cmp_op, x.clone(), Expr::Num(hi as f64)));
        }
        if kind == NumKind::I32 {
            let lhs = jsast::binary(BinOp::UShr, x.clone(), Expr::Num(0.0));
            return Some(jsast::binary(cmp_op, lhs, Expr::Num(hi as f64)));
        }
        // `NonNegI31OrNan` MUST NOT fold at `lo == 0` because `(NaN | 0) = 0 <= hi` is true!
        return None;
    }
    let width = hi - lo;
    if kind.is_exact_int32_or_u32() {
        let sub = jsast::binary(BinOp::Sub, x.clone(), Expr::Num(lo as f64));
        let shifted = jsast::binary(BinOp::UShr, sub, Expr::Num(0.0));
        return Some(jsast::binary(cmp_op, shifted, Expr::Num(width as f64)));
    }
    if kind == NumKind::NonNegI31OrNan && !negated {
        // Sound for ALL `x ∈ {0..=0x7fff_ffff} ∪ {NaN}` when `lo >= 1`:
        // `(NaN | 0) = 0`, `(0 - lo) >>> 0 = 2^32 - lo > hi - lo` -> `false`.
        let coerced = jsast::binary(BinOp::BitOr, x.clone(), Expr::Num(0.0));
        let sub = jsast::binary(BinOp::Sub, coerced, Expr::Num(lo as f64));
        let shifted = jsast::binary(BinOp::UShr, sub, Expr::Num(0.0));
        return Some(jsast::binary(BinOp::Le, shifted, Expr::Num(width as f64)));
    }
    None
}

/// Policy hooks for flow-sensitive [`NumEnv`] AST traversals shared by range folding and dense
/// ASCII LUT lowering.
pub(super) trait NumEnvVisitor {
    /// Optional pre-order hook on `&&` / `||`; return `true` if `expr` was rewritten and default
    /// child traversal should be skipped.
    fn pre_logical(&mut self, _expr: &mut Expr, _op: BinOp, _env: &mut NumEnv) -> bool {
        false
    }

    /// Optional post-order hook on `&&` / `||`, invoked after walking both operands and
    /// invalidating writes from the RHS in `env`.
    fn post_logical(&mut self, _expr: &mut Expr, _op: BinOp, _env: &NumEnv) {}

    /// Optional statement-slice rewrite at `stmts[i]`; returns `Some((consumed, replacement))`.
    fn rewrite_stmt_at(
        &mut self,
        _stmts: &[Stmt],
        _i: usize,
        _env: &NumEnv,
        _in_nested_fn: bool,
    ) -> Option<(usize, Vec<Stmt>)> {
        None
    }

    /// Optional rewrite of a `Stmt::Switch` after its discriminant, tests, and case bodies have
    /// been visited, with `env` still holding pre-switch facts.
    fn rewrite_switch(
        &mut self,
        _disc: &Expr,
        _cases: &[jsast::SwitchCase],
        _env: &NumEnv,
    ) -> Option<Stmt> {
        None
    }

    /// Invoked when entering a `Stmt::Labeled(label, _)`; `tail_alias` is `Some(outer)` when this
    /// labeled statement is in tail position of `outer` (so `break label` and `break outer` reach
    /// the exact same continuation).
    fn enter_labeled(&mut self, _label: &str, _tail_alias: Option<&str>) {}

    /// Invoked when leaving a `Stmt::Labeled(label, _)`.
    fn leave_labeled(&mut self, _label: &str) {}
}

/// Flow-sensitive [`NumEnv`] traversal over an expression, invoking `visitor` hooks.
pub(super) fn walk_num_env_expr<V: NumEnvVisitor>(
    visitor: &mut V,
    expr: &mut Expr,
    env: &mut NumEnv,
) {
    match expr {
        Expr::Assign(lhs, rhs) => {
            walk_num_env_expr(visitor, rhs, env);
            if let Expr::Ident(id) = lhs.as_ref() {
                env.update_assign(id, rhs);
            } else {
                walk_num_env_expr(visitor, lhs, env);
            }
        }
        Expr::CompoundAssign(_, lhs, rhs) => {
            walk_num_env_expr(visitor, lhs, env);
            walk_num_env_expr(visitor, rhs, env);
            if let Expr::Ident(id) = lhs.as_ref() {
                env.invalidate(id);
            }
        }
        Expr::Binary(op @ (BinOp::And | BinOp::Or), _, _) => {
            let op = *op;
            if visitor.pre_logical(expr, op, env) {
                return;
            }
            if let Expr::Binary(_, l, r) = expr {
                walk_num_env_expr(visitor, l, env);
                let mut r_env = env.clone();
                r_env.apply_cond_facts(l, op == BinOp::And);
                walk_num_env_expr(visitor, r, &mut r_env);
                env.invalidate_written_expr(r);
            }
            visitor.post_logical(expr, op, env);
        }
        Expr::Cond(c, t, e) => {
            walk_num_env_expr(visitor, c, env);
            let mut t_env = env.clone();
            t_env.apply_cond_facts(c, true);
            walk_num_env_expr(visitor, t, &mut t_env);
            let mut e_env = env.clone();
            e_env.apply_cond_facts(c, false);
            walk_num_env_expr(visitor, e, &mut e_env);
            env.invalidate_written_expr(t);
            env.invalidate_written_expr(e);
        }
        Expr::Member(o, _) | Expr::Unary(_, o) => walk_num_env_expr(visitor, o, env),
        Expr::Index(o, i) | Expr::Binary(_, o, i) => {
            walk_num_env_expr(visitor, o, env);
            walk_num_env_expr(visitor, i, env);
        }
        Expr::Call(c, args) | Expr::New(c, args) => {
            walk_num_env_expr(visitor, c, env);
            for a in args {
                walk_num_env_expr(visitor, a, env);
            }
        }
        Expr::Array(items) | Expr::Seq(items) => {
            for x in items {
                walk_num_env_expr(visitor, x, env);
            }
        }
        Expr::Object(entries) => {
            for (_, v) in entries {
                walk_num_env_expr(visitor, v, env);
            }
        }
        Expr::Arrow(_, ArrowBody::Expr(b)) => {
            let mut inner = NumEnv::default();
            walk_num_env_expr(visitor, b, &mut inner);
        }
        Expr::Arrow(_, ArrowBody::Block(s)) => {
            let mut inner = NumEnv::default();
            walk_num_env_stmts(visitor, s, &mut inner, true);
        }
        _ => {}
    }
}

/// Flow-sensitive [`NumEnv`] traversal over a statement block, invoking `visitor` hooks.
pub(super) fn walk_num_env_stmts<V: NumEnvVisitor>(
    visitor: &mut V,
    stmts: &mut Vec<Stmt>,
    env: &mut NumEnv,
    in_nested_fn: bool,
) {
    walk_num_env_stmts_inner(visitor, stmts, env, in_nested_fn, None);
}

fn walk_num_env_stmts_inner<V: NumEnvVisitor>(
    visitor: &mut V,
    stmts: &mut Vec<Stmt>,
    env: &mut NumEnv,
    in_nested_fn: bool,
    enclosing_tail_label: Option<&str>,
) {
    let mut i = 0usize;
    while i < stmts.len() {
        if let Some((consumed, mut repl)) = visitor.rewrite_stmt_at(stmts, i, env, in_nested_fn) {
            if let Some(Stmt::ExprStmt(Expr::Assign(lhs, rhs))) = repl.first_mut() {
                walk_num_env_expr(visitor, rhs, env);
                if let Expr::Ident(dst) = lhs.as_ref() {
                    env.update_assign(dst, rhs);
                }
            }
            let n = repl.len();
            stmts.splice(i..i + consumed, repl);
            i += n;
            continue;
        }

        let stmt_tail_lbl = if i + 1 == stmts.len() {
            enclosing_tail_label
        } else {
            None
        };

        match &mut stmts[i] {
            Stmt::ExprStmt(e) | Stmt::Throw(e) | Stmt::Return(Some(e)) => {
                walk_num_env_expr(visitor, e, env);
            }
            Stmt::Let(n, init) => {
                if let Some(e) = init {
                    walk_num_env_expr(visitor, e, env);
                    env.update_assign(n, e);
                } else {
                    env.invalidate(n);
                }
            }
            Stmt::Const(n, e) => {
                walk_num_env_expr(visitor, e, env);
                env.update_assign(n, e);
            }
            Stmt::Lets(decls) => {
                for (n, init) in decls {
                    if let Some(e) = init {
                        walk_num_env_expr(visitor, e, env);
                        env.update_assign(n, e);
                    } else {
                        env.invalidate(n);
                    }
                }
            }
            Stmt::If(cond, then_b, else_b) => {
                walk_num_env_expr(visitor, cond, env);
                let mut then_env = env.clone();
                then_env.apply_cond_facts(cond, true);
                walk_num_env_stmts_inner(
                    visitor,
                    then_b,
                    &mut then_env,
                    in_nested_fn,
                    stmt_tail_lbl,
                );
                let then_exits = stmts_definitely_exit(then_b);
                let else_result = else_b.as_mut().map(|eb| {
                    let mut else_env = env.clone();
                    else_env.apply_cond_facts(cond, false);
                    walk_num_env_stmts_inner(
                        visitor,
                        eb,
                        &mut else_env,
                        in_nested_fn,
                        stmt_tail_lbl,
                    );
                    let else_exits = stmts_definitely_exit(eb);
                    (else_env, else_exits)
                });
                env.merge_if_branches(cond, then_env, then_exits, else_result);
            }
            Stmt::Switch(disc, cases) => {
                walk_num_env_expr(visitor, disc, env);
                let mut written = HashSet::new();
                for c in cases.iter_mut() {
                    for t in &mut c.tests {
                        let mut te = env.clone();
                        walk_num_env_expr(visitor, t, &mut te);
                    }
                    let mut ce = env.clone();
                    walk_num_env_stmts_inner(visitor, &mut c.body, &mut ce, in_nested_fn, None);
                    collect_written_idents_stmts(&c.body, &mut written);
                }
                if let Some(rewritten) = visitor.rewrite_switch(disc, cases, env) {
                    stmts[i] = rewritten;
                }
                for w in written {
                    env.invalidate(&w);
                }
            }
            Stmt::Block(b) => {
                walk_num_env_stmts_inner(visitor, b, env, in_nested_fn, stmt_tail_lbl);
            }
            Stmt::Labeled(lbl, inner) => {
                let lbl_name = lbl.clone();
                let mut written = HashSet::new();
                collect_written_idents_stmt(inner, &mut written);
                let mut ie = env.clone();
                let placeholder = Stmt::Block(Vec::new());
                let mut tmp = vec![std::mem::replace(inner.as_mut(), placeholder)];
                let inner_is_non_loop = !matches!(tmp[0], Stmt::LoopForever(..) | Stmt::While(..));
                let inner_tail = inner_is_non_loop.then_some(lbl_name.as_str());
                visitor.enter_labeled(&lbl_name, stmt_tail_lbl);
                walk_num_env_stmts_inner(visitor, &mut tmp, &mut ie, in_nested_fn, inner_tail);
                visitor.leave_labeled(&lbl_name);
                *inner.as_mut() = match <[Stmt; 1]>::try_from(tmp) {
                    Ok([single]) => single,
                    Err(stmts) => Stmt::Block(stmts),
                };
                for w in written {
                    env.invalidate(&w);
                }
            }
            Stmt::LoopForever(_, b) => {
                let mut le = env.prepare_for_loop(None, b);
                walk_num_env_stmts_inner(visitor, b, &mut le, in_nested_fn, None);
                env.invalidate_written_stmts(b);
            }
            Stmt::While(cond, b) => {
                let mut le = env.prepare_for_loop(Some(cond), b);
                walk_num_env_expr(visitor, cond, &mut le);
                let mut body_env = le.clone();
                body_env.apply_cond_facts(cond, true);
                walk_num_env_stmts_inner(visitor, b, &mut body_env, in_nested_fn, None);
                env.invalidate_written_expr(cond);
                env.invalidate_written_stmts(b);
            }
            Stmt::TryCatch {
                body,
                binding,
                handler,
            } => {
                let mut written = HashSet::new();
                collect_written_idents_stmts(body, &mut written);
                collect_written_idents_stmts(handler, &mut written);
                written.insert(binding.clone());
                let mut be = env.clone();
                walk_num_env_stmts_inner(visitor, body, &mut be, in_nested_fn, None);
                let mut he = env.clone();
                for w in &written {
                    he.invalidate(w);
                    env.invalidate(w);
                }
                walk_num_env_stmts_inner(visitor, handler, &mut he, in_nested_fn, None);
            }
            Stmt::FunctionDecl { body, .. } => {
                let mut inner = NumEnv::default();
                walk_num_env_stmts_inner(visitor, body, &mut inner, true, None);
            }
            _ => {}
        }
        i += 1;
    }
}

/// Result of matching an arm assigning `dst = rhs`, optionally through a dead edge-copy temp
/// `[tmp = rhs; dst = tmp]` (or `Expr::Seq([tmp = rhs, dst = tmp])`) and optionally followed by
/// `break [L];`.
struct ArmAssignMatch<'a> {
    dst: &'a str,
    rhs: &'a Expr,
    brk: Option<Option<&'a str>>,
    /// Temporary variable written by a 2-statement edge-copy (`tmp = rhs; dst = tmp;`) when
    /// `tmp != dst`. Caller must verify `tmp` is a local dead outside this statement.
    dead_tmp: Option<&'a str>,
}

fn match_edge_copy_pair<'a>(
    e0: &'a Expr,
    e1: &'a Expr,
) -> Option<(&'a str, &'a Expr, Option<&'a str>)> {
    let (Expr::Assign(l0, r0), Expr::Assign(l1, r1)) = (e0, e1) else {
        return None;
    };
    let (Expr::Ident(tmp), Expr::Ident(dst), Expr::Ident(src)) =
        (l0.as_ref(), l1.as_ref(), r1.as_ref())
    else {
        return None;
    };
    if tmp != src || expr_reads_ident(r0, tmp) {
        return None;
    }
    let dead_tmp = (tmp != dst).then_some(tmp.as_str());
    Some((dst.as_str(), r0.as_ref(), dead_tmp))
}

/// Matches a 1- or 2-statement assignment branch (`[dst = rhs]`, `[tmp = rhs; dst = tmp]`,
/// `[tmp = rhs, dst = tmp]`) optionally followed by `break [L];`.
fn match_assign_opt_break(stmts: &[Stmt]) -> Option<ArmAssignMatch<'_>> {
    let (body, brk) = match stmts.last() {
        Some(Stmt::Break(lbl)) => (&stmts[..stmts.len() - 1], Some(lbl.as_deref())),
        _ => (stmts, None),
    };
    match body {
        [Stmt::ExprStmt(Expr::Assign(lhs, rhs))] => {
            let Expr::Ident(dst) = lhs.as_ref() else {
                return None;
            };
            Some(ArmAssignMatch {
                dst: dst.as_str(),
                rhs: rhs.as_ref(),
                brk,
                dead_tmp: None,
            })
        }
        [Stmt::ExprStmt(Expr::Seq(items))] if items.len() == 2 => {
            let (dst, rhs, dead_tmp) = match_edge_copy_pair(&items[0], &items[1])?;
            Some(ArmAssignMatch {
                dst,
                rhs,
                brk,
                dead_tmp,
            })
        }
        [Stmt::ExprStmt(e0), Stmt::ExprStmt(e1)] => {
            let (dst, rhs, dead_tmp) = match_edge_copy_pair(e0, e1)?;
            Some(ArmAssignMatch {
                dst,
                rhs,
                brk,
                dead_tmp,
            })
        }
        _ => None,
    }
}

/// Returns `true` iff `expr` is guaranteed to evaluate to a JS `boolean` (`true` or `false`), so
/// `p && q` / `p || q` cannot leak a non-boolean truthy/falsy value like `0`, `1`, or `""`.
fn is_bool_expr(expr: &Expr) -> bool {
    match expr {
        Expr::Bool(_) | Expr::Unary(UnOp::Not, _) => true,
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
        ) => true,
        Expr::Binary(BinOp::And | BinOp::Or, l, r) => is_bool_expr(l) && is_bool_expr(r),
        Expr::Cond(_, t, e) => is_bool_expr(t) && is_bool_expr(e),
        _ => false,
    }
}

/// Returns `true` iff `expr` is side-effect-free (no calls except pure `Math.*` / `charCodeAt`,
/// no assignments, no `new`, no raw JS) and safe to fold into a short-circuit `&&` / `||` RHS.
fn is_pure_diamond_expr(expr: &Expr) -> bool {
    match expr {
        Expr::Ident(_)
        | Expr::Num(_)
        | Expr::RawNum(_)
        | Expr::Str(_)
        | Expr::Bool(_)
        | Expr::Null
        | Expr::Undefined => true,
        Expr::Unary(
            UnOp::Not | UnOp::Neg | UnOp::BitNot | UnOp::Pos | UnOp::TypeOf | UnOp::Void,
            inner,
        ) => is_pure_diamond_expr(inner),
        Expr::Binary(_, l, r) => is_pure_diamond_expr(l) && is_pure_diamond_expr(r),
        Expr::Cond(c, t, e) => {
            is_pure_diamond_expr(c) && is_pure_diamond_expr(t) && is_pure_diamond_expr(e)
        }
        Expr::Member(obj, _) => is_pure_diamond_expr(obj),
        Expr::Index(obj, idx) => is_pure_diamond_expr(obj) && is_pure_diamond_expr(idx),
        Expr::Call(callee, args) => {
            if is_pure_math_callee(callee) {
                return args.iter().all(is_pure_diamond_expr);
            }
            matches!(
                callee.as_ref(),
                Expr::Member(obj, prop)
                    if prop == "charCodeAt"
                        && args.len() == 1
                        && matches!(obj.as_ref(), Expr::Ident(_) | Expr::Str(_))
                        && is_pure_diamond_expr(&args[0])
            )
        }
        _ => false,
    }
}

/// Negates a simple relational comparison on a pure operand (e.g. `x < A` -> `x >= A`).
fn negate_rel_cmp(expr: &Expr) -> Option<Expr> {
    let Expr::Binary(op, l, r) = expr else {
        return None;
    };
    let inv = match op {
        BinOp::Lt => BinOp::Ge,
        BinOp::Le => BinOp::Gt,
        BinOp::Gt => BinOp::Le,
        BinOp::Ge => BinOp::Lt,
        _ => return None,
    };
    Some(jsast::binary(inv, (**l).clone(), (**r).clone()))
}

/// Returns a guaranteed-boolean expression equivalent to `!expr` that is 100% NaN-safe.
fn negate_bool_exact(expr: &Expr, env: &NumEnv) -> Expr {
    let is_non_nan = |e: &Expr| {
        exact_i32(e).is_some()
            || exact_u32(e).is_some()
            || env
                .classify_expr(e)
                .is_some_and(NumKind::is_exact_int32_or_u32)
    };
    match expr {
        Expr::Bool(b) => Expr::Bool(!b),
        Expr::Unary(UnOp::Not, inner) if is_bool_expr(inner) => (**inner).clone(),
        Expr::Binary(BinOp::StrictEq, l, r) => {
            jsast::binary(BinOp::StrictNe, (**l).clone(), (**r).clone())
        }
        Expr::Binary(BinOp::StrictNe, l, r) => {
            jsast::binary(BinOp::StrictEq, (**l).clone(), (**r).clone())
        }
        Expr::Binary(BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge, l, r)
            if is_non_nan(l) && is_non_nan(r) =>
        {
            negate_rel_cmp(expr).expect("relational op")
        }
        _ => Expr::Unary(UnOp::Not, Box::new(expr.clone())),
    }
}

/// Tries to fold `if (p) { [at = q;] dst = q; [break L;] } else { dst = false; [break L;] }`
/// (and symmetric `true` / swapped-arm forms) into `[dst = folded; [break L;]]`, first trying
/// unsigned range folding (`(x - A >>> 0) <= (B - A)`) and falling back to short-circuit boolean
/// diamond folding (`p && q`, `p || q`, `!p && q`, `!p || q`) when `q` is pure.
#[allow(
    clippy::too_many_arguments,
    reason = "checks dead edge-copy temporaries alongside range and boolean diamond folding"
)]
fn try_fold_range_if_assign(
    cond: &Expr,
    cond_tmp: Option<&str>,
    then_b: &[Stmt],
    else_b: &[Stmt],
    env: &NumEnv,
    in_nested_fn: bool,
    local_names: &HashSet<String>,
    read_counts: &HashMap<String, usize>,
) -> Option<Vec<Stmt>> {
    let m1 = match_assign_opt_break(then_b)?;
    let m2 = match_assign_opt_break(else_b)?;
    if m1.dst != m2.dst || m1.brk != m2.brk {
        return None;
    }

    // Verify any elided temporaries (`cond_tmp`, `m1.dead_tmp`, `m2.dead_tmp`) are function-level
    // locals whose ONLY reads in the function are the matched reads right here.
    let mut expected_reads: HashMap<&str, usize> = HashMap::new();
    for tmp in [cond_tmp, m1.dead_tmp, m2.dead_tmp].into_iter().flatten() {
        *expected_reads.entry(tmp).or_default() += 1;
    }
    if !expected_reads.is_empty() {
        if in_nested_fn {
            return None;
        }
        for (tmp, expected) in expected_reads {
            if !local_names.contains(tmp) || read_counts.get(tmp).copied().unwrap_or(0) != expected
            {
                return None;
            }
        }
    }

    let range_folded = match (m1.rhs, m2.rhs) {
        // `if (cmp1) { dst = cmp2; } else { dst = false; }` -> `dst = cmp1 && cmp2`
        (cmp2, Expr::Bool(false)) => try_fold_range_pair(cond, cmp2, false, env),
        // `if (cmp1) { dst = false; } else { dst = cmp2; }` -> `dst = !cmp1 && cmp2`
        (Expr::Bool(false), cmp2) => {
            negate_rel_cmp(cond).and_then(|neg| try_fold_range_pair(&neg, cmp2, false, env))
        }
        // `if (cmp1) { dst = true; } else { dst = cmp2; }` -> `dst = cmp1 || cmp2`
        (Expr::Bool(true), cmp2) => try_fold_range_pair(cond, cmp2, true, env),
        // `if (cmp1) { dst = cmp2; } else { dst = true; }` -> `dst = !cmp1 || cmp2`
        (cmp2, Expr::Bool(true)) => {
            negate_rel_cmp(cond).and_then(|neg| try_fold_range_pair(&neg, cmp2, true, env))
        }
        _ => None,
    };

    let folded = match range_folded {
        Some(expr) => expr,
        None => match (m1.rhs, m2.rhs) {
            // `if (p) { y = q } else { y = false }` -> `y = p && q`
            (q, Expr::Bool(false)) if is_bool_expr(cond) && is_pure_diamond_expr(q) => {
                jsast::binary(BinOp::And, cond.clone(), q.clone())
            }
            // `if (p) { y = true } else { y = q }` -> `y = p || q`
            (Expr::Bool(true), q) if is_bool_expr(cond) && is_pure_diamond_expr(q) => {
                jsast::binary(BinOp::Or, cond.clone(), q.clone())
            }
            // `if (p) { y = false } else { y = q }` -> `y = !p && q`
            (Expr::Bool(false), q) if is_pure_diamond_expr(q) => {
                jsast::binary(BinOp::And, negate_bool_exact(cond, env), q.clone())
            }
            // `if (p) { y = q } else { y = true }` -> `y = !p || q`
            (q, Expr::Bool(true)) if is_pure_diamond_expr(q) => {
                jsast::binary(BinOp::Or, negate_bool_exact(cond, env), q.clone())
            }
            _ => return None,
        },
    };

    let mut out = vec![jsast::assign_stmt(jsast::id(m1.dst.to_owned()), folded)];
    if let Some(lbl) = m1.brk {
        out.push(Stmt::Break(lbl.map(str::to_owned)));
    }
    Some(out)
}

struct RangeCheckFolder<'a> {
    local_names: &'a HashSet<String>,
    read_counts: HashMap<String, usize>,
}

impl NumEnvVisitor for RangeCheckFolder<'_> {
    fn post_logical(&mut self, expr: &mut Expr, op: BinOp, env: &NumEnv) {
        let negated = op == BinOp::Or;
        let replacement = {
            let Expr::Binary(_, l, r) = expr else {
                return;
            };
            // 1. Direct `cmp1 && cmp2` / `cmp1 || cmp2`:
            let mut out = try_fold_range_pair(l, r, negated, env);
            // 2. Left-associated `(P op cmp1) op cmp2`:
            if out.is_none() {
                if let Expr::Binary(lop, p, cmp1) = l.as_ref() {
                    if *lop == op {
                        let mut p_env = env.clone();
                        p_env.apply_cond_facts(p, !negated);
                        out = try_fold_range_pair(cmp1, r, negated, &p_env)
                            .map(|folded| jsast::binary(op, (**p).clone(), folded));
                    }
                }
            }
            // 3. Right-associated `cmp1 op (cmp2 op Q)`:
            if out.is_none() {
                if let Expr::Binary(rop, cmp2, q) = r.as_ref() {
                    if *rop == op {
                        out = try_fold_range_pair(l, cmp2, negated, env)
                            .map(|folded| jsast::binary(op, folded, (**q).clone()));
                    }
                }
            }
            out
        };
        if let Some(repl) = replacement {
            *expr = repl;
        }
    }

    fn rewrite_stmt_at(
        &mut self,
        stmts: &[Stmt],
        i: usize,
        env: &NumEnv,
        in_nested_fn: bool,
    ) -> Option<(usize, Vec<Stmt>)> {
        // Pattern 1S-b: `tmp = cmp1; if (tmp) { [at = cmp2;] dst = cmp2; [break L;] } else { dst = false; [break L;] }`
        // where `tmp` (and optional `at`) are dead single-use local temps (`jmespath`, `diff`, `pilot`).
        if !in_nested_fn && i + 1 < stmts.len() {
            if let (
                Stmt::ExprStmt(Expr::Assign(lhs, cmp1)),
                Stmt::If(Expr::Ident(cond_id), then_b, Some(else_b)),
            ) = (&stmts[i], &stmts[i + 1])
            {
                if let Expr::Ident(tmp) = lhs.as_ref() {
                    if tmp == cond_id && !expr_reads_ident(cmp1, tmp) {
                        if let Some(repl) = try_fold_range_if_assign(
                            cmp1,
                            Some(tmp.as_str()),
                            then_b,
                            else_b,
                            env,
                            in_nested_fn,
                            self.local_names,
                            &self.read_counts,
                        ) {
                            return Some((2, repl));
                        }
                    }
                }
            }
        }

        // Pattern 1S-a: `if (cmp1) { [at = cmp2;] dst = cmp2; [break L;] } else { dst = false; [break L;] }`
        if let Stmt::If(cond, then_b, Some(else_b)) = &stmts[i] {
            if let Some(repl) = try_fold_range_if_assign(
                cond,
                None,
                then_b,
                else_b,
                env,
                in_nested_fn,
                self.local_names,
                &self.read_counts,
            ) {
                return Some((1, repl));
            }
        }
        None
    }
}

pub(super) fn fold_unsigned_range_checks(body: &mut Vec<Stmt>, local_names: &HashSet<String>) {
    let mut folder = RangeCheckFolder {
        local_names,
        read_counts: tally_ident_reads_stmts(body),
    };
    let mut env = NumEnv::default();
    walk_num_env_stmts(&mut folder, body, &mut env, false);
    hoist_reserved_counted_vec_push_loops(body, local_names);
}

// =============================================================================================
// Dominating-Reserve Counted `Vec::push` Hoisting (`while (o !== ag)` / `while (o < ag)`)
// =============================================================================================

#[derive(Clone, Default)]
struct ReservePushEnv {
    /// Vars proven to hold exact integers in `0..=4294967295`.
    u32_vars: HashSet<String>,
    /// Simple local copies `dst = src`.
    copy_of: HashMap<String, String>,
    /// `D -> T` when `D = T - 0 >>> 0` or `D = T >>> 0`.
    sub0_of: HashMap<String, String>,
    /// Vars currently equal to exact `0`.
    const_zero: HashSet<String>,
    /// `C -> a` when `C = a.len` (invalidated on any `.len` write or non-panic call).
    vec_len_alias: HashMap<String, String>,
    /// `vec_name -> set of canonical u32 root names` guaranteed `vec.len + root <= vec.buf.length`.
    reserved: HashMap<String, HashSet<String>>,
}

impl ReservePushEnv {
    fn invalidate_ident(&mut self, id: &str) {
        self.u32_vars.remove(id);
        self.copy_of.remove(id);
        self.copy_of.retain(|_, s| s != id);
        self.sub0_of.remove(id);
        self.sub0_of.retain(|_, s| s != id);
        self.const_zero.remove(id);
        self.vec_len_alias.remove(id);
        self.vec_len_alias.retain(|_, v| v != id);
        self.reserved.remove(id);
        for roots in self.reserved.values_mut() {
            roots.remove(id);
        }
    }

    fn invalidate_vec_heap(&mut self) {
        self.vec_len_alias.clear();
        self.reserved.clear();
    }

    fn root_u32_var(&self, name: &str) -> String {
        let mut cur = name;
        for _ in 0..6 {
            if let Some(src) = self.copy_of.get(cur) {
                cur = src.as_str();
            } else if let Some(src) = self.sub0_of.get(cur) {
                if self.u32_vars.contains(src) {
                    cur = src.as_str();
                } else {
                    break;
                }
            } else {
                break;
            }
        }
        cur.to_owned()
    }

    fn is_u32_expr(&self, expr: &Expr) -> bool {
        if exact_u32(expr).is_some() {
            return true;
        }
        match expr {
            Expr::Ident(id) => self.u32_vars.contains(id),
            Expr::Binary(BinOp::UShr, _, _) => true,
            Expr::Binary(BinOp::BitAnd, l, r) => {
                exact_u32(l).is_some_and(|m| m <= i32::MAX as u32)
                    || exact_u32(r).is_some_and(|m| m <= i32::MAX as u32)
            }
            Expr::Member(_, prop) => {
                prop == "len" || prop == "length" || prop == rcgjs_object::ptr::LEN
            }
            _ => false,
        }
    }

    fn record_assign(&mut self, dst: &str, rhs: &Expr) {
        let is_u32 = self.is_u32_expr(rhs);
        let is_zero = exact_u32(rhs) == Some(0);
        let copy_src = match rhs {
            Expr::Ident(s) if s != dst => Some(s.clone()),
            _ => None,
        };
        let sub0_src = match rhs {
            Expr::Binary(BinOp::UShr, l, r) if exact_u32(r) == Some(0) => match l.as_ref() {
                Expr::Ident(s) if s != dst => Some(s.clone()),
                Expr::Binary(BinOp::Sub, sl, sr)
                    if exact_u32(sr) == Some(0)
                        && matches!(sl.as_ref(), Expr::Ident(s) if s != dst) =>
                {
                    match sl.as_ref() {
                        Expr::Ident(s) => Some(s.clone()),
                        _ => None,
                    }
                }
                _ => None,
            },
            _ => None,
        };
        let len_vec = ident_member(rhs, "len")
            .filter(|&v| v != dst)
            .map(str::to_owned);
        if expr_has_non_pure_call(rhs) {
            self.invalidate_vec_heap();
        }
        let mut rw = HashSet::new();
        collect_written_idents_expr(rhs, &mut rw);
        for w in rw {
            self.invalidate_ident(&w);
        }
        self.invalidate_ident(dst);
        if is_u32 {
            self.u32_vars.insert(dst.to_owned());
        }
        if is_zero {
            self.const_zero.insert(dst.to_owned());
        }
        if let Some(s) = copy_src {
            self.copy_of.insert(dst.to_owned(), s);
        }
        if let Some(s) = sub0_src {
            self.sub0_of.insert(dst.to_owned(), s);
        }
        if let Some(v) = len_vec {
            self.vec_len_alias.insert(dst.to_owned(), v);
        }
    }

    fn step_expr(&mut self, expr: &Expr) {
        match expr {
            Expr::Seq(items) => {
                for item in items {
                    self.step_expr(item);
                }
            }
            Expr::Assign(lhs, rhs) => {
                if let Expr::Ident(dst) = lhs.as_ref() {
                    self.record_assign(dst, rhs);
                } else {
                    if expr_has_non_pure_call(lhs) || expr_has_non_pure_call(rhs) {
                        self.invalidate_vec_heap();
                    }
                    if let Expr::Member(_, prop) = lhs.as_ref() {
                        if prop == "len" || prop == "buf" {
                            self.invalidate_vec_heap();
                        }
                    } else if let Expr::Index(_, key) = lhs.as_ref() {
                        if matches!(key.as_ref(), Expr::Str(p) if p == "len" || p == "buf") {
                            self.invalidate_vec_heap();
                        }
                    }
                    let mut w = HashSet::new();
                    collect_written_idents_expr(lhs, &mut w);
                    collect_written_idents_expr(rhs, &mut w);
                    for id in w {
                        self.invalidate_ident(&id);
                    }
                }
            }
            other => {
                if expr_has_non_pure_call(other) {
                    self.invalidate_vec_heap();
                }
                let mut w = HashSet::new();
                collect_written_idents_expr(other, &mut w);
                for id in w {
                    self.invalidate_ident(&id);
                }
            }
        }
    }
}

fn expr_has_non_pure_call(expr: &Expr) -> bool {
    struct Finder(bool);
    impl Visit for Finder {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            if !self.0 && !matches!(stmt, Stmt::FunctionDecl { .. } | Stmt::Throw(_)) {
                jsast::walk_stmt(self, stmt);
            }
        }
        fn visit_expr(&mut self, expr: &Expr) {
            if self.0 || matches!(expr, Expr::Arrow(..)) {
                return;
            }
            match expr {
                Expr::New(..) | Expr::Raw(_) => {
                    self.0 = true;
                }
                Expr::Call(callee, args) => {
                    if !is_pure_math_callee(callee) {
                        self.0 = true;
                        return;
                    }
                    for a in args {
                        self.visit_expr(a);
                    }
                }
                _ => jsast::walk_expr(self, expr),
            }
        }
    }
    let mut f = Finder(false);
    f.visit_expr(expr);
    f.0
}

fn is_vec_buf_length(expr: &Expr, vec_name: &str) -> bool {
    matches!(
        expr,
        Expr::Member(buf, prop)
            if prop == "length" && ident_member(buf, "buf") == Some(vec_name)
    )
}

/// Matches `if (C + D > a.buf.length) __rt.nv_reserve_*(a, C, D, ...)` (when `C` is `a.len` or
/// `vec_len_alias[C] == a`) and returns `(vec_name, add_ident)`.
fn match_nv_reserve_guard<'a>(
    cond: &'a Expr,
    then_b: &'a [Stmt],
    env: &ReservePushEnv,
) -> Option<(&'a str, &'a str)> {
    let [Stmt::ExprStmt(call_expr)] = then_b else {
        return None;
    };
    let (method, args) = rt_call(call_expr)?;
    if !method.starts_with("nv_reserve_") || args.len() < 3 {
        return None;
    }
    let Expr::Ident(vec_name) = &args[0] else {
        return None;
    };
    let used_ok = ident_member(&args[1], "len") == Some(vec_name.as_str())
        || matches!(
            &args[1],
            Expr::Ident(c) if env.vec_len_alias.get(c).is_some_and(|v| v == vec_name)
        );
    if !used_ok {
        return None;
    }
    let Expr::Ident(add_var) = &args[2] else {
        return None;
    };
    let (sum_expr, buf_len_expr) = match cond {
        Expr::Binary(BinOp::Gt, l, r) => (l.as_ref(), r.as_ref()),
        Expr::Binary(BinOp::Lt, l, r) => (r.as_ref(), l.as_ref()),
        _ => return None,
    };
    if !is_vec_buf_length(buf_len_expr, vec_name) {
        return None;
    }
    let Expr::Binary(BinOp::Add, sl, sr) = sum_expr else {
        return None;
    };
    let sum_matches = (sl.as_ref() == &args[1] && sr.as_ref() == &args[2])
        || (sl.as_ref() == &args[2] && sr.as_ref() == &args[1]);
    if !sum_matches {
        return None;
    }
    Some((vec_name.as_str(), add_var.as_str()))
}

struct ReservedPushMatch {
    vec_name: String,
    iv_name: String,
    bound_name: String,
    push_start: usize,
    push_end: usize,
    s_var: String,
    val_expr: Expr,
}

fn match_unit_inc_assign(expr: &Expr, iv: &str) -> bool {
    let Expr::Assign(lhs, rhs) = expr else {
        return false;
    };
    if !matches!(lhs.as_ref(), Expr::Ident(id) if id == iv) {
        return false;
    }
    let inner = match rhs.as_ref() {
        Expr::Binary(BinOp::UShr, l, r) if exact_u32(r) == Some(0) => l.as_ref(),
        Expr::Binary(BinOp::BitOr, l, r) if exact_i32(r) == Some(0) => l.as_ref(),
        other => other,
    };
    matches!(
        inner,
        Expr::Binary(BinOp::Add, l, r)
            if (matches!(l.as_ref(), Expr::Ident(id) if id == iv) && exact_u32(r) == Some(1))
                || (exact_u32(l) == Some(1) && matches!(r.as_ref(), Expr::Ident(id) if id == iv))
    )
}

fn match_nv_grow_if(stmt: &Stmt, s_var: &str, vec_name: &str) -> bool {
    let Stmt::If(cond, then_b, None) = stmt else {
        return false;
    };
    let cond_ok = matches!(
        cond,
        Expr::Binary(BinOp::StrictEq, l, r)
            if (matches!(l.as_ref(), Expr::Ident(id) if id == s_var)
                && is_vec_buf_length(r, vec_name))
                || (is_vec_buf_length(l, vec_name)
                    && matches!(r.as_ref(), Expr::Ident(id) if id == s_var))
    );
    if !cond_ok {
        return false;
    }
    let [Stmt::ExprStmt(call_expr)] = then_b.as_slice() else {
        return false;
    };
    let Some((method, args)) = rt_call(call_expr) else {
        return false;
    };
    method.starts_with("nv_grow_") && matches!(args.first(), Some(Expr::Ident(v)) if v == vec_name)
}

fn match_vec_store_and_len_inc(
    stmts: &[Stmt],
    idx: usize,
    vec_name: &str,
    s_var: &str,
) -> Option<(usize, Expr)> {
    fn is_buf_store<'a>(e: &'a Expr, vec_name: &str, s_var: &str) -> Option<&'a Expr> {
        let Expr::Assign(lhs, rhs) = e else {
            return None;
        };
        let Expr::Index(buf, idx_e) = lhs.as_ref() else {
            return None;
        };
        if ident_member(buf, "buf") == Some(vec_name)
            && matches!(idx_e.as_ref(), Expr::Ident(id) if id == s_var)
        {
            Some(rhs.as_ref())
        } else {
            None
        }
    }
    let is_len_inc = |e: &Expr| -> bool {
        let Expr::Assign(lhs, rhs) = e else {
            return false;
        };
        if ident_member(lhs, "len") != Some(vec_name) {
            return false;
        }
        let inner = match rhs.as_ref() {
            Expr::Binary(BinOp::BitOr, l, r) if exact_i32(r) == Some(0) => l.as_ref(),
            Expr::Binary(BinOp::UShr, l, r) if exact_u32(r) == Some(0) => l.as_ref(),
            other => other,
        };
        matches!(
            inner,
            Expr::Binary(BinOp::Add, l, r)
                if (matches!(l.as_ref(), Expr::Ident(id) if id == s_var)
                    && exact_u32(r) == Some(1))
                    || (exact_u32(l) == Some(1)
                        && matches!(r.as_ref(), Expr::Ident(id) if id == s_var))
        )
    };

    if let Some(Stmt::ExprStmt(Expr::Seq(items))) = stmts.get(idx) {
        if items.len() == 2 {
            if let Some(val) = is_buf_store(&items[0], vec_name, s_var) {
                if is_len_inc(&items[1]) {
                    return Some((idx + 1, val.clone()));
                }
            }
        }
    }
    if let (Some(Stmt::ExprStmt(e0)), Some(Stmt::ExprStmt(e1))) =
        (stmts.get(idx), stmts.get(idx + 1))
    {
        if let Some(val) = is_buf_store(e0, vec_name, s_var) {
            if is_len_inc(e1) {
                return Some((idx + 2, val.clone()));
            }
        }
    }
    None
}

fn expr_writes_vec_prop(expr: &Expr) -> bool {
    struct Finder(bool);
    impl Visit for Finder {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            if !self.0 && !matches!(stmt, Stmt::FunctionDecl { .. }) {
                jsast::walk_stmt(self, stmt);
            }
        }
        fn visit_expr(&mut self, expr: &Expr) {
            if self.0 || matches!(expr, Expr::Arrow(..)) {
                return;
            }
            if let Expr::Assign(lhs, _) | Expr::CompoundAssign(_, lhs, _) = expr {
                match lhs.as_ref() {
                    Expr::Member(_, prop) if prop == "len" || prop == "buf" => {
                        self.0 = true;
                        return;
                    }
                    Expr::Index(_, key) if matches!(key.as_ref(), Expr::Str(p) if p == "len" || p == "buf") =>
                    {
                        self.0 = true;
                        return;
                    }
                    _ => {}
                }
            }
            jsast::walk_expr(self, expr);
        }
    }
    let mut f = Finder(false);
    f.visit_expr(expr);
    f.0
}

fn stmt_slice_safe_for_reserved_push(
    stmts: &[Stmt],
    vec_name: &str,
    iv_name: &str,
    s_var: &str,
    iv_inc_count: &mut usize,
) -> bool {
    for stmt in stmts {
        match stmt {
            Stmt::ExprStmt(e) => {
                if expr_has_non_pure_call(e)
                    || expr_reads_ident(e, vec_name)
                    || expr_writes_vec_prop(e)
                {
                    return false;
                }
                if match_unit_inc_assign(e, iv_name) {
                    *iv_inc_count += 1;
                    continue;
                }
                let mut w = HashSet::new();
                collect_written_idents_expr(e, &mut w);
                if w.contains(iv_name) || w.contains(vec_name) || w.contains(s_var) {
                    return false;
                }
            }
            Stmt::If(cond, a, b) => {
                if expr_has_non_pure_call(cond)
                    || expr_has_side_effect(cond)
                    || expr_reads_ident(cond, vec_name)
                {
                    return false;
                }
                let mut a_inc = 0usize;
                if !stmt_slice_safe_for_reserved_push(a, vec_name, iv_name, s_var, &mut a_inc)
                    || a_inc != 0
                {
                    return false;
                }
                if let Some(eb) = b {
                    let mut b_inc = 0usize;
                    if !stmt_slice_safe_for_reserved_push(eb, vec_name, iv_name, s_var, &mut b_inc)
                        || b_inc != 0
                    {
                        return false;
                    }
                }
            }
            Stmt::Block(b) => {
                if !stmt_slice_safe_for_reserved_push(b, vec_name, iv_name, s_var, iv_inc_count) {
                    return false;
                }
            }
            _ => return false,
        }
    }
    true
}

fn try_match_reserved_push_while(
    cond: &Expr,
    body: &[Stmt],
    env: &ReservePushEnv,
) -> Option<ReservedPushMatch> {
    let (iv_name, bound_name) = match cond {
        Expr::Binary(BinOp::StrictNe | BinOp::Lt, l, r) => match (l.as_ref(), r.as_ref()) {
            (Expr::Ident(iv), Expr::Ident(b)) if env.const_zero.contains(iv) => (iv, b),
            (Expr::Ident(b), Expr::Ident(iv))
                if matches!(cond, Expr::Binary(BinOp::StrictNe, _, _))
                    && env.const_zero.contains(iv) =>
            {
                (iv, b)
            }
            _ => return None,
        },
        Expr::Binary(BinOp::Gt, l, r) => match (l.as_ref(), r.as_ref()) {
            (Expr::Ident(b), Expr::Ident(iv)) if env.const_zero.contains(iv) => (iv, b),
            _ => return None,
        },
        _ => return None,
    };
    if iv_name == bound_name || !env.u32_vars.contains(bound_name) {
        return None;
    }
    let mut written_in_body = HashSet::new();
    collect_written_idents_stmts(body, &mut written_in_body);
    if written_in_body.contains(bound_name) {
        return None;
    }
    let bound_root = env.root_u32_var(bound_name);

    // Find a reserved vector whose single push sequence appears unconditionally in `body`.
    for (vec_name, roots) in &env.reserved {
        if written_in_body.contains(vec_name)
            || (!roots.contains(&bound_root) && !roots.contains(bound_name))
        {
            continue;
        }
        for p in 0..body.len() {
            let Stmt::ExprStmt(Expr::Assign(lhs, rhs)) = &body[p] else {
                continue;
            };
            let Expr::Ident(s_var) = lhs.as_ref() else {
                continue;
            };
            if s_var == vec_name
                || s_var == iv_name
                || s_var == bound_name
                || ident_member(rhs, "len") != Some(vec_name.as_str())
            {
                continue;
            }
            let Some(grow_stmt) = body.get(p + 1) else {
                continue;
            };
            if !match_nv_grow_if(grow_stmt, s_var, vec_name) {
                continue;
            }
            let Some((push_end, val_expr)) =
                match_vec_store_and_len_inc(body, p + 2, vec_name, s_var)
            else {
                continue;
            };
            if expr_has_non_pure_call(&val_expr)
                || expr_has_side_effect(&val_expr)
                || expr_reads_ident(&val_expr, vec_name)
                || expr_reads_ident(&val_expr, s_var)
            {
                continue;
            }
            let mut iv_inc = 0usize;
            let before_ok = stmt_slice_safe_for_reserved_push(
                &body[..p],
                vec_name,
                iv_name,
                s_var,
                &mut iv_inc,
            );
            let after_ok = stmt_slice_safe_for_reserved_push(
                &body[push_end..],
                vec_name,
                iv_name,
                s_var,
                &mut iv_inc,
            );
            if before_ok && after_ok && iv_inc == 1 {
                return Some(ReservedPushMatch {
                    vec_name: vec_name.clone(),
                    iv_name: iv_name.clone(),
                    bound_name: bound_name.clone(),
                    push_start: p,
                    push_end,
                    s_var: s_var.clone(),
                    val_expr,
                });
            }
        }
    }
    None
}

struct ReservedPushCtx<'a> {
    used_names: HashSet<String>,
    read_counts: &'a HashMap<String, usize>,
    next_id: usize,
}

impl ReservedPushCtx<'_> {
    fn alloc_pair(&mut self) -> (String, String) {
        loop {
            let b = format!("$vb_{}", self.next_id);
            let l = format!("$vl_{}", self.next_id);
            self.next_id += 1;
            if !self.used_names.contains(&b) && !self.used_names.contains(&l) {
                self.used_names.insert(b.clone());
                self.used_names.insert(l.clone());
                return (b, l);
            }
        }
    }
}

fn rewrite_reserved_push_in_vec(
    stmts: &mut Vec<Stmt>,
    env: &mut ReservePushEnv,
    ctx: &mut ReservedPushCtx<'_>,
) {
    let mut i = 0usize;
    while i < stmts.len() {
        let matched = if let Stmt::While(cond, body) = &stmts[i] {
            try_match_reserved_push_while(cond, body, env)
        } else {
            None
        };
        if let Some(m) = matched {
            let (vb, vl) = ctx.alloc_pair();
            let s_only_in_push = ctx.read_counts.get(&m.s_var).copied().unwrap_or(0) == 3;
            let mut push_repl = Vec::new();
            if !s_only_in_push {
                push_repl.push(jsast::assign_stmt(jsast::id(&m.s_var), jsast::id(&vl)));
            }
            push_repl.push(jsast::assign_stmt(
                Expr::Index(Box::new(jsast::id(&vb)), Box::new(jsast::id(&vl))),
                m.val_expr,
            ));
            push_repl.push(jsast::assign_stmt(
                jsast::id(&vl),
                jsast::binary(BinOp::Add, jsast::id(&vl), Expr::Num(1.0)),
            ));
            if let Stmt::While(cond, body) = &mut stmts[i] {
                *cond = jsast::binary(BinOp::Lt, jsast::id(&m.iv_name), jsast::id(&m.bound_name));
                body.splice(m.push_start..m.push_end, push_repl);
            }
            let pre = vec![
                Stmt::Const(vb, jsast::member(jsast::id(&m.vec_name), "buf")),
                Stmt::Let(
                    vl.clone(),
                    Some(jsast::member(jsast::id(&m.vec_name), "len")),
                ),
            ];
            let post =
                jsast::assign_stmt(jsast::member(jsast::id(&m.vec_name), "len"), jsast::id(vl));
            stmts.splice(i..i, pre);
            stmts.insert(i + 3, post);
            env.invalidate_ident(&m.iv_name);
            env.invalidate_ident(&m.s_var);
            env.invalidate_vec_heap();
            i += 4;
            continue;
        }

        match &mut stmts[i] {
            Stmt::ExprStmt(e) | Stmt::Throw(e) | Stmt::Return(Some(e)) => env.step_expr(e),
            Stmt::Let(n, Some(e)) | Stmt::Const(n, e) => {
                env.record_assign(n, e);
            }
            Stmt::Let(n, None) => env.invalidate_ident(n),
            Stmt::Lets(decls) => {
                for (n, init) in decls {
                    if let Some(e) = init {
                        env.record_assign(n, e);
                    } else {
                        env.invalidate_ident(n);
                    }
                }
            }
            Stmt::If(cond, then_b, None) => {
                if let Some((vec_name, add_var)) = match_nv_reserve_guard(cond, then_b, env) {
                    let vec_owned = vec_name.to_owned();
                    let add_owned = add_var.to_owned();
                    let add_root = env.root_u32_var(&add_owned);
                    let entry = env.reserved.entry(vec_owned).or_default();
                    entry.insert(add_owned);
                    entry.insert(add_root);
                    i += 1;
                    continue;
                }
                if expr_has_non_pure_call(cond) {
                    env.invalidate_vec_heap();
                }
                let mut w = HashSet::new();
                collect_written_idents_expr(cond, &mut w);
                for id in &w {
                    env.invalidate_ident(id);
                }
                let mut te = env.clone();
                rewrite_reserved_push_in_vec(then_b, &mut te, ctx);
                collect_written_idents_stmts(then_b, &mut w);
                for id in w {
                    env.invalidate_ident(&id);
                }
                env.invalidate_vec_heap();
            }
            Stmt::If(cond, then_b, Some(else_b)) => {
                if expr_has_non_pure_call(cond) {
                    env.invalidate_vec_heap();
                }
                let mut w = HashSet::new();
                collect_written_idents_expr(cond, &mut w);
                for id in &w {
                    env.invalidate_ident(id);
                }
                let mut te = env.clone();
                rewrite_reserved_push_in_vec(then_b, &mut te, ctx);
                let mut ee = env.clone();
                rewrite_reserved_push_in_vec(else_b, &mut ee, ctx);
                collect_written_idents_stmts(then_b, &mut w);
                collect_written_idents_stmts(else_b, &mut w);
                for id in w {
                    env.invalidate_ident(&id);
                }
                env.invalidate_vec_heap();
            }
            Stmt::Block(b) => rewrite_reserved_push_in_vec(b, env, ctx),
            Stmt::Labeled(_, inner) => {
                if let Stmt::Block(b) = inner.as_mut() {
                    let mut be = env.clone();
                    rewrite_reserved_push_in_vec(b, &mut be, ctx);
                }
                let mut w = HashSet::new();
                collect_written_idents_stmt(inner, &mut w);
                for id in w {
                    env.invalidate_ident(&id);
                }
                env.invalidate_vec_heap();
            }
            Stmt::While(cond, b) => {
                let mut w = HashSet::new();
                collect_written_idents_expr(cond, &mut w);
                collect_written_idents_stmts(b, &mut w);
                for id in w {
                    env.invalidate_ident(&id);
                }
                env.invalidate_vec_heap();
                let mut be = env.clone();
                rewrite_reserved_push_in_vec(b, &mut be, ctx);
            }
            Stmt::LoopForever(_, b) => {
                let mut w = HashSet::new();
                collect_written_idents_stmts(b, &mut w);
                for id in w {
                    env.invalidate_ident(&id);
                }
                env.invalidate_vec_heap();
                let mut be = env.clone();
                rewrite_reserved_push_in_vec(b, &mut be, ctx);
            }
            Stmt::Switch(disc, cases) => {
                let mut w = HashSet::new();
                collect_written_idents_expr(disc, &mut w);
                for id in &w {
                    env.invalidate_ident(id);
                }
                env.invalidate_vec_heap();
                for c in cases {
                    let mut ce = env.clone();
                    rewrite_reserved_push_in_vec(&mut c.body, &mut ce, ctx);
                    collect_written_idents_stmts(&c.body, &mut w);
                }
                for id in w {
                    env.invalidate_ident(&id);
                }
            }
            _ => {
                env.invalidate_vec_heap();
            }
        }
        i += 1;
    }
}

/// Hoists `nv_grow_*` checks, `a.buf` loads, and `a.len` updates out of counted `while (o !== ag)`
/// / `while (o < ag)` push loops when a dominating `if (C + D > a.buf.length) __rt.nv_reserve_*(a,
/// C, D, ...)` already guarantees capacity for all `ag` iterations (zero loop duplication).
fn hoist_reserved_counted_vec_push_loops(body: &mut Vec<Stmt>, local_names: &HashSet<String>) {
    // Quick bail unless the function contains both `nv_reserve_` and `nv_grow_`.
    struct QuickScan {
        has_reserve: bool,
        has_grow: bool,
        has_raw: bool,
    }
    impl Visit for QuickScan {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            if !matches!(stmt, Stmt::FunctionDecl { .. }) {
                jsast::walk_stmt(self, stmt);
            }
        }
        fn visit_expr(&mut self, expr: &Expr) {
            match expr {
                Expr::Arrow(..) => {}
                Expr::Raw(_) => self.has_raw = true,
                _ => {
                    if let Some((method, _)) = rt_call(expr) {
                        if method.starts_with("nv_reserve_") {
                            self.has_reserve = true;
                        } else if method.starts_with("nv_grow_") {
                            self.has_grow = true;
                        }
                    }
                    jsast::walk_expr(self, expr);
                }
            }
        }
    }
    let mut scan = QuickScan {
        has_reserve: false,
        has_grow: false,
        has_raw: false,
    };
    scan.visit_stmts(body);
    if !scan.has_reserve || !scan.has_grow || scan.has_raw {
        return;
    }

    let mut used_names: HashSet<String> = local_names.clone();
    let mut env = ReservePushEnv::default();
    let u32_int_params =
        super::super::function::with_current_lowering_facts(|f| f.u32_int_params.clone());
    env.u32_vars.extend(u32_int_params);
    for s in body.iter() {
        jsast::visit_idents(s, &mut |id| {
            used_names.insert(id.to_owned());
            if id.ends_with("$len") && !local_names.contains(id) {
                env.u32_vars.insert(id.to_owned());
            }
        });
    }
    let read_counts = tally_ident_reads_stmts(body);
    let mut ctx = ReservedPushCtx {
        used_names,
        read_counts: &read_counts,
        next_id: 0,
    };
    rewrite_reserved_push_in_vec(body, &mut env, &mut ctx);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lower::js::post_opt::run_speed_post_opts;

    #[test]
    fn folds_pilot_two_stmt_edge_copy_range_and_boolean_diamonds() {
        // 1. `pilot` idiom with proven-int `d = s.charCodeAt(0) & 255`:
        //    `if (48 <= d) { at = d <= 57; y = at; } else { y = false; }`
        //    -> `y = (d - 48 >>> 0) <= 9;`
        let mut range_fn = Stmt::FunctionDecl {
            name: "pilot_digit".to_owned(),
            params: vec!["s".to_owned()],
            body: vec![
                jsast::lets(vec![
                    ("d".to_owned(), None),
                    ("at".to_owned(), None),
                    ("y".to_owned(), None),
                ]),
                jsast::assign_stmt(
                    jsast::id("d"),
                    jsast::binary(
                        BinOp::BitAnd,
                        jsast::method_call(jsast::id("s"), "charCodeAt", vec![Expr::Num(0.0)]),
                        Expr::Num(255.0),
                    ),
                ),
                Stmt::If(
                    jsast::binary(BinOp::Le, Expr::Num(48.0), jsast::id("d")),
                    vec![
                        jsast::assign_stmt(
                            jsast::id("at"),
                            jsast::binary(BinOp::Le, jsast::id("d"), Expr::Num(57.0)),
                        ),
                        jsast::assign_stmt(jsast::id("y"), jsast::id("at")),
                    ],
                    Some(vec![jsast::assign_stmt(jsast::id("y"), Expr::Bool(false))]),
                ),
                Stmt::Return(Some(jsast::id("y"))),
            ],
        };
        run_speed_post_opts(&mut range_fn);
        let p_range = jsast::stmt_to_string(&range_fn);
        assert!(
            p_range.contains("y = d - 48 >>> 0 <= 9;") && !p_range.contains("if ("),
            "expected pilot 2-stmt edge-copy digit range fold: {p_range}"
        );

        // 1b. Same `pilot` 2-stmt edge-copy shape when `d` is an unrefined param -> still folds
        //     into short-circuit `y = 48 <= d && d <= 57;`.
        let mut param_digit = Stmt::FunctionDecl {
            name: "pilot_param_digit".to_owned(),
            params: vec!["d".to_owned()],
            body: vec![
                jsast::lets(vec![("at".to_owned(), None), ("y".to_owned(), None)]),
                Stmt::If(
                    jsast::binary(BinOp::Le, Expr::Num(48.0), jsast::id("d")),
                    vec![
                        jsast::assign_stmt(
                            jsast::id("at"),
                            jsast::binary(BinOp::Le, jsast::id("d"), Expr::Num(57.0)),
                        ),
                        jsast::assign_stmt(jsast::id("y"), jsast::id("at")),
                    ],
                    Some(vec![jsast::assign_stmt(jsast::id("y"), Expr::Bool(false))]),
                ),
                Stmt::Return(Some(jsast::id("y"))),
            ],
        };
        run_speed_post_opts(&mut param_digit);
        let p_pd = jsast::stmt_to_string(&param_digit);
        assert!(
            p_pd.contains("y = 48 <= d && d <= 57;") && !p_pd.contains("if ("),
            "expected pilot 2-stmt edge-copy boolean diamond fallback: {p_pd}"
        );

        // 2. General short-circuit boolean diamond with 2-stmt edge copy (not a same-var range):
        //    `if (a === 1) { at = b === 2; y = at; } else { y = false; }` -> `y = a === 1 && b === 2;`
        //    `if (a === 3) { y = true; } else { at2 = b === 4; y = at2; }` -> `y = a === 3 || b === 4;`
        let mut diamond_fn = Stmt::FunctionDecl {
            name: "bool_diamonds".to_owned(),
            params: vec!["a".to_owned(), "b".to_owned()],
            body: vec![
                jsast::lets(vec![
                    ("at".to_owned(), None),
                    ("at2".to_owned(), None),
                    ("y".to_owned(), None),
                    ("z".to_owned(), None),
                ]),
                Stmt::If(
                    jsast::binary(BinOp::StrictEq, jsast::id("a"), Expr::Num(1.0)),
                    vec![
                        jsast::assign_stmt(
                            jsast::id("at"),
                            jsast::binary(BinOp::StrictEq, jsast::id("b"), Expr::Num(2.0)),
                        ),
                        jsast::assign_stmt(jsast::id("y"), jsast::id("at")),
                    ],
                    Some(vec![jsast::assign_stmt(jsast::id("y"), Expr::Bool(false))]),
                ),
                Stmt::If(
                    jsast::binary(BinOp::StrictEq, jsast::id("a"), Expr::Num(3.0)),
                    vec![jsast::assign_stmt(jsast::id("z"), Expr::Bool(true))],
                    Some(vec![
                        jsast::assign_stmt(
                            jsast::id("at2"),
                            jsast::binary(BinOp::StrictEq, jsast::id("b"), Expr::Num(4.0)),
                        ),
                        jsast::assign_stmt(jsast::id("z"), jsast::id("at2")),
                    ]),
                ),
                Stmt::Return(Some(jsast::binary(
                    BinOp::Or,
                    jsast::id("y"),
                    jsast::id("z"),
                ))),
            ],
        };
        run_speed_post_opts(&mut diamond_fn);
        let p_diam = jsast::stmt_to_string(&diamond_fn);
        assert!(
            p_diam.contains("y = a === 1 && b === 2;")
                && p_diam.contains("z = a === 3 || b === 4;")
                && !p_diam.contains("if ("),
            "expected short-circuit && and || diamond folds: {p_diam}"
        );
    }

    #[test]
    fn boolean_diamond_respects_live_temp_non_bool_cond_nan_and_impure_rhs() {
        // Negative 1: `at` is live after the `if` -> must NOT fold & drop `at`!
        let mut live_tmp = Stmt::FunctionDecl {
            name: "live_tmp".to_owned(),
            params: vec!["a".to_owned(), "b".to_owned()],
            body: vec![
                jsast::lets(vec![("at".to_owned(), None), ("y".to_owned(), None)]),
                jsast::assign_stmt(jsast::id("at"), Expr::Bool(false)),
                Stmt::If(
                    jsast::binary(BinOp::StrictEq, jsast::id("a"), Expr::Num(1.0)),
                    vec![
                        jsast::assign_stmt(
                            jsast::id("at"),
                            jsast::binary(BinOp::StrictEq, jsast::id("b"), Expr::Num(2.0)),
                        ),
                        jsast::assign_stmt(jsast::id("y"), jsast::id("at")),
                    ],
                    Some(vec![jsast::assign_stmt(jsast::id("y"), Expr::Bool(false))]),
                ),
                Stmt::Return(Some(jsast::binary(
                    BinOp::Or,
                    jsast::id("y"),
                    jsast::id("at"),
                ))),
            ],
        };
        run_speed_post_opts(&mut live_tmp);
        let p_live = jsast::stmt_to_string(&live_tmp);
        assert!(
            p_live.contains("if (a === 1)"),
            "must NOT drop live edge-copy temp `at`: {p_live}"
        );

        // Negative 2: non-bool `p` (`if (n) { y = b === 2 } else { y = false }`) must NOT fold
        // to `y = n && b === 2` because `0 && ...` yields `0`, not `false`.
        let mut non_bool = Stmt::FunctionDecl {
            name: "non_bool".to_owned(),
            params: vec!["n".to_owned(), "b".to_owned()],
            body: vec![
                jsast::lets(vec![("y".to_owned(), None)]),
                Stmt::If(
                    jsast::id("n"),
                    vec![jsast::assign_stmt(
                        jsast::id("y"),
                        jsast::binary(BinOp::StrictEq, jsast::id("b"), Expr::Num(2.0)),
                    )],
                    Some(vec![jsast::assign_stmt(jsast::id("y"), Expr::Bool(false))]),
                ),
                Stmt::Return(Some(jsast::id("y"))),
            ],
        };
        run_speed_post_opts(&mut non_bool);
        let p_nb = jsast::stmt_to_string(&non_bool);
        assert!(
            p_nb.contains("if (n)"),
            "must NOT fold non-bool cond into `n && ...`: {p_nb}"
        );

        // Negative 3: impure `q` (`foo()`) must NOT fold.
        let mut impure = Stmt::FunctionDecl {
            name: "impure".to_owned(),
            params: vec!["a".to_owned()],
            body: vec![
                jsast::lets(vec![("y".to_owned(), None)]),
                Stmt::If(
                    jsast::binary(BinOp::StrictEq, jsast::id("a"), Expr::Num(1.0)),
                    vec![jsast::assign_stmt(
                        jsast::id("y"),
                        Expr::Call(Box::new(jsast::id("foo")), vec![]),
                    )],
                    Some(vec![jsast::assign_stmt(jsast::id("y"), Expr::Bool(false))]),
                ),
                Stmt::Return(Some(jsast::id("y"))),
            ],
        };
        run_speed_post_opts(&mut impure);
        let p_imp = jsast::stmt_to_string(&impure);
        assert!(
            p_imp.contains("if (a === 1)"),
            "must NOT fold impure call RHS: {p_imp}"
        );

        // NaN safety: negated arm `if (f < 10) { y = false; } else { y = b === 2; }` where `f`
        // may be NaN must negate as `!(f < 10) && b === 2`, NOT `f >= 10 && b === 2`.
        let mut nan_safe = Stmt::FunctionDecl {
            name: "nan_safe".to_owned(),
            params: vec!["f".to_owned(), "b".to_owned()],
            body: vec![
                jsast::lets(vec![("y".to_owned(), None)]),
                Stmt::If(
                    jsast::binary(BinOp::Lt, jsast::id("f"), Expr::Num(10.0)),
                    vec![jsast::assign_stmt(jsast::id("y"), Expr::Bool(false))],
                    Some(vec![jsast::assign_stmt(
                        jsast::id("y"),
                        jsast::binary(BinOp::StrictEq, jsast::id("b"), Expr::Num(2.0)),
                    )]),
                ),
                Stmt::Return(Some(jsast::id("y"))),
            ],
        };
        run_speed_post_opts(&mut nan_safe);
        let p_nan = jsast::stmt_to_string(&nan_safe);
        assert!(
            p_nan.contains("y = !(f < 10) && b === 2;") && !p_nan.contains("f >= 10"),
            "must negate potentially-NaN relational cond with `!`: {p_nan}"
        );
    }

    #[test]
    fn minisearch_reserved_counted_vec_push_hoists_grow_without_duplication() {
        // Include > 64 locals (matching `minisearch` `$U`, where `dce_copy`'s duplicating push
        // hoister skips due to the 64-local size cap) so `run_speed_post_opts` exercises our
        // non-duplicating reserve-proven push hoister + downstream `smi_ize_counted_loop_steps`.
        let mut decls: Vec<(String, Option<Expr>)> =
            ["u", "T", "C", "D", "ag", "o", "X", "Z", "k", "Q", "s"]
                .into_iter()
                .map(|n| (n.to_owned(), None))
                .collect();
        for idx in 0..60 {
            decls.push((format!("pad_{idx}"), None));
        }
        let mut func = Stmt::FunctionDecl {
            name: "lower_u16".to_owned(),
            params: vec!["a".to_owned(), "b".to_owned()],
            body: vec![
                jsast::lets(decls),
                jsast::assign_stmt(jsast::member(jsast::id("a"), "len"), Expr::Num(0.0)),
                jsast::assign_stmt(
                    jsast::id("u"),
                    jsast::member(jsast::id("b"), rcgjs_object::ptr::LEN),
                ),
                jsast::assign_stmt(jsast::id("T"), jsast::id("u")),
                jsast::assign_stmt(jsast::id("C"), jsast::member(jsast::id("a"), "len")),
                jsast::assign_stmt(
                    jsast::id("D"),
                    jsast::binary(
                        BinOp::UShr,
                        jsast::binary(BinOp::Sub, jsast::id("T"), Expr::Num(0.0)),
                        Expr::Num(0.0),
                    ),
                ),
                Stmt::If(
                    jsast::binary(
                        BinOp::Gt,
                        jsast::binary(BinOp::Add, jsast::id("C"), jsast::id("D")),
                        jsast::member(jsast::member(jsast::id("a"), "buf"), "length"),
                    ),
                    vec![Stmt::ExprStmt(jsast::rt_call(
                        "nv_reserve_u16",
                        vec![
                            jsast::id("a"),
                            jsast::id("C"),
                            jsast::id("D"),
                            Expr::Num(4.0),
                            Expr::Bool(false),
                            Expr::Num(1073741823.0),
                        ],
                    ))],
                    None,
                ),
                jsast::assign_stmt(jsast::id("ag"), jsast::id("T")),
                jsast::assign_stmt(jsast::id("o"), Expr::Num(0.0)),
                jsast::assign_stmt(
                    jsast::id("X"),
                    jsast::member(jsast::id("b"), rcgjs_object::ptr::BUF),
                ),
                jsast::assign_stmt(
                    jsast::id("Z"),
                    jsast::member(jsast::id("b"), rcgjs_object::ptr::OFF),
                ),
                Stmt::While(
                    jsast::binary(BinOp::StrictNe, jsast::id("o"), jsast::id("ag")),
                    vec![
                        jsast::assign_stmt(
                            jsast::id("k"),
                            Expr::Index(
                                Box::new(jsast::id("X")),
                                Box::new(jsast::binary(BinOp::Add, jsast::id("Z"), jsast::id("o"))),
                            ),
                        ),
                        jsast::assign_stmt(jsast::id("Q"), jsast::id("k")),
                        jsast::assign_stmt(jsast::id("s"), jsast::member(jsast::id("a"), "len")),
                        Stmt::If(
                            jsast::binary(
                                BinOp::StrictEq,
                                jsast::id("s"),
                                jsast::member(jsast::member(jsast::id("a"), "buf"), "length"),
                            ),
                            vec![Stmt::ExprStmt(jsast::rt_call(
                                "nv_grow_u16",
                                vec![jsast::id("a"), Expr::Num(4.0), Expr::Num(1073741823.0)],
                            ))],
                            None,
                        ),
                        jsast::assign_stmt(
                            Expr::Index(
                                Box::new(jsast::member(jsast::id("a"), "buf")),
                                Box::new(jsast::id("s")),
                            ),
                            jsast::id("Q"),
                        ),
                        jsast::assign_stmt(
                            jsast::member(jsast::id("a"), "len"),
                            jsast::binary(BinOp::Add, jsast::id("s"), Expr::Num(1.0)),
                        ),
                        jsast::assign_stmt(
                            jsast::id("o"),
                            jsast::binary(
                                BinOp::UShr,
                                jsast::binary(BinOp::Add, jsast::id("o"), Expr::Num(1.0)),
                                Expr::Num(0.0),
                            ),
                        ),
                    ],
                ),
            ],
        };
        run_speed_post_opts(&mut func);
        let js = jsast::stmt_to_string(&func);
        assert!(
            !js.contains("nv_grow_u16")
                && js.contains("const $vb_0 = a.buf;")
                && js.contains("let $vl_0 = a.len;")
                && js.contains("while (o < ")
                && js.contains("o = o + 1 | 0;")
                && js.contains("a.len = $vl_0;"),
            "expected reserved counted Vec::push hoisting + Smi step without duplication:\n{js}"
        );

        // Negative soundness: if `a.len` is mutated between reserve and loop, do NOT hoist.
        let mut neg_body = vec![
            jsast::assign_stmt(
                jsast::id("u"),
                jsast::member(jsast::id("b"), rcgjs_object::ptr::LEN),
            ),
            jsast::assign_stmt(jsast::id("C"), jsast::member(jsast::id("a"), "len")),
            jsast::assign_stmt(jsast::id("D"), jsast::id("u")),
            Stmt::If(
                jsast::binary(
                    BinOp::Gt,
                    jsast::binary(BinOp::Add, jsast::id("C"), jsast::id("D")),
                    jsast::member(jsast::member(jsast::id("a"), "buf"), "length"),
                ),
                vec![Stmt::ExprStmt(jsast::rt_call(
                    "nv_reserve_u16",
                    vec![
                        jsast::id("a"),
                        jsast::id("C"),
                        jsast::id("D"),
                        Expr::Num(4.0),
                        Expr::Bool(false),
                        Expr::Num(1073741823.0),
                    ],
                ))],
                None,
            ),
            jsast::assign_stmt(jsast::member(jsast::id("a"), "len"), Expr::Num(99.0)),
            jsast::assign_stmt(jsast::id("o"), Expr::Num(0.0)),
            Stmt::While(
                jsast::binary(BinOp::StrictNe, jsast::id("o"), jsast::id("u")),
                vec![
                    jsast::assign_stmt(jsast::id("s"), jsast::member(jsast::id("a"), "len")),
                    Stmt::If(
                        jsast::binary(
                            BinOp::StrictEq,
                            jsast::id("s"),
                            jsast::member(jsast::member(jsast::id("a"), "buf"), "length"),
                        ),
                        vec![Stmt::ExprStmt(jsast::rt_call(
                            "nv_grow_u16",
                            vec![jsast::id("a"), Expr::Num(4.0), Expr::Num(1073741823.0)],
                        ))],
                        None,
                    ),
                    jsast::assign_stmt(
                        Expr::Index(
                            Box::new(jsast::member(jsast::id("a"), "buf")),
                            Box::new(jsast::id("s")),
                        ),
                        jsast::id("o"),
                    ),
                    jsast::assign_stmt(
                        jsast::member(jsast::id("a"), "len"),
                        jsast::binary(BinOp::Add, jsast::id("s"), Expr::Num(1.0)),
                    ),
                    jsast::assign_stmt(
                        jsast::id("o"),
                        jsast::binary(
                            BinOp::UShr,
                            jsast::binary(BinOp::Add, jsast::id("o"), Expr::Num(1.0)),
                            Expr::Num(0.0),
                        ),
                    ),
                ],
            ),
        ];
        let locals: HashSet<String> = ["u", "C", "D", "o", "s"]
            .into_iter()
            .map(str::to_owned)
            .collect();
        fold_unsigned_range_checks(&mut neg_body, &locals);
        let neg_js = jsast::stmt_to_string(&jsast::function(
            "mut_after_reserve",
            vec!["a".into(), "b".into()],
            neg_body,
        ));
        assert!(
            neg_js.contains("nv_grow_u16"),
            "mutated a.len after reserve must NOT drop nv_grow_u16:\n{neg_js}"
        );
    }

    #[test]
    fn nullable_num_env_refines_option_u8_after_not_null_check() {
        let mut env = NumEnv::default();
        env.update_assign(
            "g",
            &jsast::binary(BinOp::UShr, jsast::id("a"), Expr::Num(0.0)),
        );
        let mut then_env = env.clone();
        then_env.update_assign("e", &Expr::Null);
        let mut else_env = env.clone();
        else_env.update_assign(
            "e",
            &jsast::binary(BinOp::BitAnd, jsast::id("g"), Expr::Num(255.0)),
        );
        env.merge_if_branches(
            &jsast::binary(BinOp::Gt, jsast::id("g"), Expr::Num(255.0)),
            then_env,
            false,
            Some((else_env, false)),
        );
        assert!(env.classify_expr(&jsast::id("e")).is_none());
        let mut non_null_env = env.clone();
        non_null_env.apply_cond_facts(
            &jsast::binary(BinOp::StrictNe, jsast::id("e"), Expr::Null),
            true,
        );
        assert_eq!(
            non_null_env.classify_expr(&jsast::id("e")),
            Some(NumKind::NonNegI31)
        );
    }

    #[test]
    fn float_unit_interval_check_is_not_folded_to_false() {
        // Regression for MIRES-ECO-011: `t = a / b` has `NumKind::Numeric` (arbitrary JS number,
        // including fractions in `(0, 1)`). Integer bound tightening (`lo = 1, hi = 0`) must NOT
        // fold `t > 0 && t < 1` to `false`.
        let mut body = vec![
            jsast::assign_stmt(
                jsast::id("t"),
                jsast::binary(BinOp::Div, jsast::id("a"), jsast::id("b")),
            ),
            Stmt::If(
                jsast::binary(
                    BinOp::And,
                    jsast::binary(BinOp::Gt, jsast::id("t"), Expr::Num(0.0)),
                    jsast::binary(BinOp::Lt, jsast::id("t"), Expr::Num(1.0)),
                ),
                vec![Stmt::Return(Some(jsast::id("t")))],
                None,
            ),
            Stmt::Return(Some(Expr::Num(0.0))),
        ];
        let locals: HashSet<String> = ["t".to_owned()].into_iter().collect();
        fold_unsigned_range_checks(&mut body, &locals);
        let js = jsast::stmt_to_string(&jsast::function(
            "bezier_extremum",
            vec!["a".into(), "b".into()],
            body,
        ));
        assert!(
            js.contains("t > 0 && t < 1"),
            "float interval check `t > 0 && t < 1` must be preserved, got:\n{js}"
        );
        assert!(
            !js.contains("if (false)") && !js.contains("if (!1)"),
            "float interval check must never fold to false, got:\n{js}"
        );
    }
}
