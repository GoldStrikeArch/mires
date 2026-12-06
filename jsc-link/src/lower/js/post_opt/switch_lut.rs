//! Dense ASCII delimiter membership lowering to 128/256-byte `Uint8Array` LUTs and chained
//! string / integer equality `if / else if` & guard chain lowering to `switch (x)`.

use std::collections::{HashMap, HashSet};

use mires_jsast::jsast::{
    self, ArgOrElem, ArrowBody, AssignTarget, BinOp, Expr, Stmt, UnOp, VisitMut,
};

use super::super::ast_util::{
    collect_written_idents_expr, collect_written_idents_stmt, collect_written_idents_stmts,
    exact_f64_lit, exact_i32, exact_u32, exact_u8, has_unlabeled_switch_break, math_member,
    num_expr_i32, stmts_definitely_exit,
};
use super::fold::is_pure_index_expr;

// =============================================================================================
// Lightweight flow-sensitive numeric domain tracking for sound LUT lowering
// =============================================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum NumKind {
    NonNegI31,
    U32,
    I32,
    NonNegI31OrNan,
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

    fn is_exact_int32_or_u32(self) -> bool {
        matches!(self, Self::NonNegI31 | Self::U32 | Self::I32)
    }
}

/// Mutually exclusive flow-sensitive numeric/nullability state for one tracked variable.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum VarNumState {
    Num(NumKind),
    KnownNull,
    Nullable(NumKind),
}

impl VarNumState {
    fn join(self, other: Self) -> Self {
        match (self, other) {
            (Self::Num(a), Self::Num(b)) => Self::Num(a.join(b)),
            (Self::KnownNull, Self::KnownNull) => Self::KnownNull,
            (Self::Num(k) | Self::Nullable(k), Self::KnownNull)
            | (Self::KnownNull, Self::Num(k) | Self::Nullable(k)) => Self::Nullable(k),
            (Self::Num(a) | Self::Nullable(a), Self::Num(b) | Self::Nullable(b)) => {
                Self::Nullable(a.join(b))
            }
        }
    }
}

#[derive(Clone, Default)]
struct NumEnv {
    vars: HashMap<String, VarNumState>,
}

impl NumEnv {
    fn invalidate(&mut self, var: &str) {
        self.vars.remove(var);
    }

    fn invalidate_written_expr(&mut self, expr: &Expr) {
        let mut written = HashSet::new();
        collect_written_idents_expr(expr, &mut written);
        for w in written {
            self.invalidate(&w);
        }
    }

    fn invalidate_written_stmts(&mut self, stmts: &[Stmt]) {
        let mut written = HashSet::new();
        collect_written_idents_stmts(stmts, &mut written);
        for w in written {
            self.invalidate(&w);
        }
    }

    fn is_nonneg_i31_expr(&self, expr: &Expr) -> bool {
        self.classify_expr(expr) == Some(NumKind::NonNegI31)
    }

    fn classify_expr(&self, expr: &Expr) -> Option<NumKind> {
        match expr {
            Expr::Ident(id) => match self.vars.get(id) {
                Some(&VarNumState::Num(k)) => Some(k),
                _ => None,
            },
            Expr::Num(_) | Expr::RawNum(_) | Expr::Unary(UnOp::Neg, _) => {
                Some(if let Some(v) = exact_i32(expr) {
                    if v >= 0 {
                        NumKind::NonNegI31
                    } else {
                        NumKind::I32
                    }
                } else if exact_u32(expr).is_some() {
                    NumKind::U32
                } else {
                    NumKind::Numeric
                })
            }
            Expr::Unary(UnOp::BitNot, _) => Some(NumKind::I32),
            Expr::Unary(UnOp::Pos, _) => Some(NumKind::Numeric),
            Expr::Binary(BinOp::UShr, _, r) => {
                Some(if exact_u32(r).is_some_and(|k| (k & 31) >= 1) {
                    NumKind::NonNegI31
                } else {
                    NumKind::U32
                })
            }
            Expr::Binary(BinOp::BitAnd, l, r) => Some(
                if self.is_nonneg_i31_expr(l) || self.is_nonneg_i31_expr(r) {
                    NumKind::NonNegI31
                } else {
                    NumKind::I32
                },
            ),
            Expr::Binary(BinOp::BitOr | BinOp::BitXor, l, r) => Some(
                if self.is_nonneg_i31_expr(l) && self.is_nonneg_i31_expr(r) {
                    NumKind::NonNegI31
                } else {
                    NumKind::I32
                },
            ),
            Expr::Binary(BinOp::Shl | BinOp::Shr, _, _) => Some(NumKind::I32),
            Expr::Binary(BinOp::Sub | BinOp::Mul | BinOp::Div | BinOp::Rem, _, _) => {
                Some(NumKind::Numeric)
            }
            Expr::Binary(BinOp::Add, l, r)
                if self.classify_expr(l).is_some() && self.classify_expr(r).is_some() =>
            {
                Some(NumKind::Numeric)
            }
            Expr::Call(callee, args) => match (math_member(callee), args.as_slice()) {
                (Some("clz32"), [ArgOrElem::Value(_)]) => Some(NumKind::NonNegI31),
                (Some("imul"), [ArgOrElem::Value(_), ArgOrElem::Value(_)]) => Some(NumKind::I32),
                _ => matches!(
                    callee.as_ref(),
                    Expr::Member(obj, prop)
                        if prop == "charCodeAt"
                            && matches!(args.as_slice(), [ArgOrElem::Value(_)])
                            && matches!(obj.as_ref(), Expr::Ident(_) | Expr::Str(_))
                )
                .then_some(NumKind::NonNegI31OrNan),
            },
            Expr::Cond(_, t, e) => self
                .classify_expr(t)
                .zip(self.classify_expr(e))
                .map(|(a, b)| a.join(b)),
            _ => None,
        }
    }

    fn update_assign(&mut self, dst: &str, rhs: &Expr) {
        let next = if let Some(k) = self.classify_expr(rhs) {
            Some(VarNumState::Num(k))
        } else {
            match rhs {
                Expr::Null => Some(VarNumState::KnownNull),
                Expr::Ident(src) => match self.vars.get(src).copied() {
                    Some(state @ (VarNumState::KnownNull | VarNumState::Nullable(_))) => {
                        Some(state)
                    }
                    _ => None,
                },
                Expr::Cond(_, t, e) => match (self.classify_expr(t), self.classify_expr(e)) {
                    (Some(k), None) if matches!(e.as_ref(), Expr::Null) => {
                        Some(VarNumState::Nullable(k))
                    }
                    (None, Some(k)) if matches!(t.as_ref(), Expr::Null) => {
                        Some(VarNumState::Nullable(k))
                    }
                    _ => None,
                },
                _ => None,
            }
        };
        match next {
            Some(state) => {
                self.vars.insert(dst.to_owned(), state);
            }
            None => {
                self.vars.remove(dst);
            }
        }
    }

    fn refine_null_check(&mut self, l: &Expr, r: &Expr, is_null_branch: bool) {
        let ident = match (l, r) {
            (Expr::Ident(v), Expr::Null) | (Expr::Null, Expr::Ident(v)) => v,
            _ => return,
        };
        if is_null_branch {
            self.vars.insert(ident.clone(), VarNumState::KnownNull);
        } else {
            match self.vars.get(ident).copied() {
                Some(VarNumState::KnownNull) => {
                    self.vars.remove(ident);
                }
                Some(VarNumState::Nullable(nk)) => {
                    self.vars.insert(ident.clone(), VarNumState::Num(nk));
                }
                Some(VarNumState::Num(_)) | None => {}
            }
        }
    }

    fn apply_cond_facts(&mut self, cond: &Expr, truth: bool) {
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
            (Expr::Binary(op, l, r), true) => {
                if matches!(
                    op,
                    BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge | BinOp::StrictEq
                ) {
                    if let Expr::Ident(v) = l.as_ref() {
                        if self.vars.get(v) == Some(&VarNumState::Num(NumKind::NonNegI31OrNan))
                            && (exact_f64_lit(r).is_some_and(|n| !n.is_nan())
                                || matches!(r.as_ref(), Expr::Ident(v2) if v2 == v))
                        {
                            self.vars
                                .insert(v.clone(), VarNumState::Num(NumKind::NonNegI31));
                        }
                    }
                    if let Expr::Ident(v) = r.as_ref() {
                        if self.vars.get(v) == Some(&VarNumState::Num(NumKind::NonNegI31OrNan))
                            && exact_f64_lit(l).is_some_and(|n| !n.is_nan())
                        {
                            self.vars
                                .insert(v.clone(), VarNumState::Num(NumKind::NonNegI31));
                        }
                    }
                }
                match op {
                    BinOp::StrictNe => self.refine_null_check(l, r, false),
                    BinOp::StrictEq => self.refine_null_check(l, r, true),
                    _ => {}
                }
            }
            (Expr::Binary(op, l, r), false) => match op {
                BinOp::StrictEq => self.refine_null_check(l, r, false),
                BinOp::StrictNe => self.refine_null_check(l, r, true),
                _ => {}
            },
            _ => {}
        }
    }

    fn join_with(&mut self, other: &Self) {
        self.vars.retain(|k, v1| match other.vars.get(k) {
            Some(&v2) => {
                *v1 = v1.join(v2);
                true
            }
            None => false,
        });
    }

    fn merge_if_branches(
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
}

fn is_pure_range_operand(expr: &Expr) -> bool {
    match expr {
        Expr::Ident(_) => true,
        Expr::Unary(UnOp::BitNot, inner) => is_pure_index_expr(inner),
        Expr::Binary(
            BinOp::BitAnd | BinOp::BitOr | BinOp::BitXor | BinOp::Shl | BinOp::Shr | BinOp::UShr,
            l,
            r,
        ) => is_pure_index_expr(l) && is_pure_index_expr(r),
        Expr::Call(callee, args) => match (math_member(callee), args.as_slice()) {
            (Some("clz32"), [ArgOrElem::Value(a)]) => is_pure_index_expr(a),
            (Some("imul"), [ArgOrElem::Value(a), ArgOrElem::Value(b)]) => {
                is_pure_index_expr(a) && is_pure_index_expr(b)
            }
            _ => matches!(
                (callee.as_ref(), args.as_slice()),
                (Expr::Member(obj, prop), [ArgOrElem::Value(a)])
                    if prop == "charCodeAt"
                        && matches!(obj.as_ref(), Expr::Ident(_) | Expr::Str(_))
                        && is_pure_index_expr(a)
            ),
        },
        _ => false,
    }
}

// =============================================================================================
// Dense ASCII Delimiter Membership -> 128/256-Byte `Uint8Array` LUT
// =============================================================================================

const MIN_LUT_DISTINCT_BYTES: usize = 6;

fn build_u8_lut_test(disc: Expr, bytes: &[u8], negated: bool) -> Expr {
    let max_b = bytes.iter().copied().max().unwrap_or(0);
    let len = if max_b <= 127 { 128usize } else { 256usize };
    let mut table = vec![Expr::Num(0.0); len];
    for &b in bytes {
        table[b as usize] = Expr::Num(1.0);
    }
    let lut = jsast::new(jsast::id("Uint8Array"), vec![jsast::array(table)]);
    let load = jsast::index(lut, disc);
    jsast::binary(
        if negated {
            BinOp::StrictNe
        } else {
            BinOp::StrictEq
        },
        load,
        Expr::Num(1.0),
    )
}

/// Extracts `(operand, byte)` from `c === k` / `k === c` (when `expect_eq == true`) or
/// `c !== k` / `k !== c` / `!(c === k)` (when `expect_eq == false`).
fn extract_byte_eq_term(expr: &Expr, expect_eq: bool) -> Option<(Expr, u8)> {
    match expr {
        Expr::Unary(UnOp::Not, inner) if !expect_eq => extract_byte_eq_term(inner, true),
        Expr::Binary(op, l, r) => {
            let ok = if expect_eq {
                *op == BinOp::StrictEq
            } else {
                *op == BinOp::StrictNe
            };
            if !ok {
                return None;
            }
            if let Some(b) = exact_u8(r) {
                if is_pure_range_operand(l) {
                    return Some(((**l).clone(), b));
                }
            }
            if let Some(b) = exact_u8(l) {
                if is_pure_range_operand(r) {
                    return Some(((**r).clone(), b));
                }
            }
            None
        }
        _ => None,
    }
}

fn flatten_logical(expr: &Expr, op: BinOp, out: &mut Vec<Expr>) {
    if let Expr::Binary(eop, l, r) = expr {
        if *eop == op {
            flatten_logical(l, op, out);
            flatten_logical(r, op, out);
            return;
        }
    }
    out.push(expr.clone());
}

/// Extracts `(operand, lo, width)` from `(x - lo >>> 0)` where `0 <= lo <= 255` and `x` is pure.
fn extract_u32_sub_lo(expr: &Expr) -> Option<(Expr, u8)> {
    let Expr::Binary(BinOp::UShr, l, r) = expr else {
        return None;
    };
    if exact_u32(r) != Some(0) {
        return None;
    }
    let Expr::Binary(BinOp::Sub, x, lo_e) = l.as_ref() else {
        return None;
    };
    let lo = exact_u8(lo_e)?;
    if !is_pure_range_operand(x) {
        return None;
    }
    Some(((**x).clone(), lo))
}

/// Extracts `(operand, matching_bytes, is_range)` from a single byte equality (`x === k`),
/// unsigned range (`(x - lo >>> 0) <= w`), or two-sided byte range (`lo <= x && x <= hi`).
/// Range terms strictly require `env.classify_expr(&x)` to be an exact 32-bit integer
/// (`NonNegI31 | U32 | I32`), preventing floats/`NaN`/out-of-u32 values from miscompiling.
fn extract_byte_set_term(
    expr: &Expr,
    expect_in: bool,
    env: &NumEnv,
) -> Option<(Expr, Vec<u8>, bool)> {
    if let Some((x, b)) = extract_byte_eq_term(expr, expect_in) {
        return Some((x, vec![b], false));
    }
    if let Expr::Unary(UnOp::Not, inner) = expr {
        return extract_byte_set_term(inner, !expect_in, env);
    }
    if let Expr::Binary(op, l, r) = expr {
        // 1. Folded unsigned range `(x - lo >>> 0) <= w` (or `> w` when `!expect_in`).
        let shifted = if let Some((x, lo)) = extract_u32_sub_lo(l) {
            exact_u8(r).and_then(|w| match (*op, expect_in) {
                (BinOp::Le, true) | (BinOp::Gt, false) => Some((x, lo, w)),
                (BinOp::Lt, true) | (BinOp::Ge, false) if w >= 1 => Some((x, lo, w - 1)),
                _ => None,
            })
        } else if let Some((x, lo)) = extract_u32_sub_lo(r) {
            exact_u8(l).and_then(|w| match (*op, expect_in) {
                (BinOp::Ge, true) | (BinOp::Lt, false) => Some((x, lo, w)),
                (BinOp::Gt, true) | (BinOp::Le, false) if w >= 1 => Some((x, lo, w - 1)),
                _ => None,
            })
        } else {
            None
        };
        if let Some((x, lo, w)) = shifted {
            if let Some(hi) = lo.checked_add(w) {
                if env
                    .classify_expr(&x)
                    .is_some_and(NumKind::is_exact_int32_or_u32)
                {
                    return Some((x, (lo..=hi).collect(), true));
                }
            }
        }

        // 2. Two-sided `lo <= x && x <= hi` (when `expect_in`) or `x < lo || x > hi` (`!expect_in`).
        if (*op == BinOp::And && expect_in) || (*op == BinOp::Or && !expect_in) {
            let bound_of = |e: &Expr, want_in: bool| -> Option<(Expr, bool, u8)> {
                let Expr::Binary(cop, cl, cr) = e else {
                    return None;
                };
                if let Some(c) = exact_u8(cr) {
                    if is_pure_range_operand(cl) {
                        return match (*cop, want_in) {
                            (BinOp::Ge, true) | (BinOp::Lt, false) => {
                                Some(((**cl).clone(), true, c))
                            }
                            (BinOp::Gt, true) | (BinOp::Le, false) if c < 255 => {
                                Some(((**cl).clone(), true, c + 1))
                            }
                            (BinOp::Le, true) | (BinOp::Gt, false) => {
                                Some(((**cl).clone(), false, c))
                            }
                            (BinOp::Lt, true) | (BinOp::Ge, false) if c > 0 => {
                                Some(((**cl).clone(), false, c - 1))
                            }
                            _ => None,
                        };
                    }
                }
                if let Some(c) = exact_u8(cl) {
                    if is_pure_range_operand(cr) {
                        return match (*cop, want_in) {
                            (BinOp::Le, true) | (BinOp::Gt, false) => {
                                Some(((**cr).clone(), true, c))
                            }
                            (BinOp::Lt, true) | (BinOp::Ge, false) if c < 255 => {
                                Some(((**cr).clone(), true, c + 1))
                            }
                            (BinOp::Ge, true) | (BinOp::Lt, false) => {
                                Some(((**cr).clone(), false, c))
                            }
                            (BinOp::Gt, true) | (BinOp::Le, false) if c > 0 => {
                                Some(((**cr).clone(), false, c - 1))
                            }
                            _ => None,
                        };
                    }
                }
                None
            };
            if let (Some((x1, is_lo1, v1)), Some((x2, is_lo2, v2))) =
                (bound_of(l, expect_in), bound_of(r, expect_in))
            {
                if x1 == x2 && is_lo1 != is_lo2 {
                    let (lo, hi) = if is_lo1 { (v1, v2) } else { (v2, v1) };
                    if lo <= hi
                        && env
                            .classify_expr(&x1)
                            .is_some_and(NumKind::is_exact_int32_or_u32)
                    {
                        return Some((x1, (lo..=hi).collect(), true));
                    }
                }
            }
        }
    }
    None
}

fn try_fold_byte_lut_chain(expr: &Expr, op: BinOp, env: &NumEnv) -> Option<Expr> {
    let expect_eq = op == BinOp::Or;
    let mut terms = Vec::new();
    flatten_logical(expr, op, &mut terms);
    if terms.len() < 3 {
        return None;
    }
    let mut out_terms: Vec<Expr> = Vec::with_capacity(terms.len());
    let mut changed = false;
    let mut i = 0usize;
    while i < terms.len() {
        let Some((cand_x, mut bytes, mut has_range)) =
            extract_byte_set_term(&terms[i], expect_eq, env)
        else {
            out_terms.push(terms[i].clone());
            i += 1;
            continue;
        };
        // CRITICAL SOUNDNESS: `lut["92"]` is `1` in JS whereas `"92" === 92` is `false`!
        // Only lower when `cand_x` is provably a JS number (never a string/object).
        if env.classify_expr(&cand_x).is_none() {
            out_terms.push(terms[i].clone());
            i += 1;
            continue;
        }
        let mut distinct: HashSet<u8> = bytes.iter().copied().collect();
        let mut j = i + 1;
        while j < terms.len() {
            if let Some((x2, b2, is_r)) = extract_byte_set_term(&terms[j], expect_eq, env) {
                if x2 == cand_x {
                    has_range |= is_r;
                    for b in b2 {
                        bytes.push(b);
                        distinct.insert(b);
                    }
                    j += 1;
                    continue;
                }
            }
            break;
        }
        let clause_count = j - i;
        let meets_threshold = if has_range {
            clause_count >= 3 && distinct.len() >= MIN_LUT_DISTINCT_BYTES
        } else {
            distinct.len() >= MIN_LUT_DISTINCT_BYTES
        };
        if meets_threshold {
            out_terms.push(build_u8_lut_test(cand_x, &bytes, !expect_eq));
            changed = true;
        } else {
            for t in &terms[i..j] {
                out_terms.push(t.clone());
            }
        }
        i = j;
    }
    if !changed {
        return None;
    }
    let mut iter = out_terms.into_iter();
    let first = iter.next()?;
    Some(iter.fold(first, |acc, next| jsast::binary(op, acc, next)))
}

/// Attempts to lower a 2-arm (or 1-arm) dense ASCII `switch (disc)` with `>= 6` distinct byte
/// constants in `0..=255` on a proven-numeric `disc` into a `Uint8Array` LUT check.
fn try_lower_ascii_switch_to_lut(
    disc: &Expr,
    cases: &[jsast::SwitchCase],
    env: &NumEnv,
) -> Option<Stmt> {
    if env.classify_expr(disc).is_none() || cases.is_empty() {
        return None;
    }

    // Group consecutive empty-body non-default `SwitchCase`s into combined arms.
    let mut arms: Vec<(bool, Vec<Expr>, Vec<Stmt>)> = Vec::new();
    let mut pending_tests: Vec<Expr> = Vec::new();
    for (idx, c) in cases.iter().enumerate() {
        match c {
            jsast::SwitchCase::Default { body } => {
                if !pending_tests.is_empty() {
                    // Non-default case falling straight into `default:` — bail out.
                    return None;
                }
                arms.push((true, Vec::new(), body.clone()));
            }
            jsast::SwitchCase::Cases { body, .. } => {
                pending_tests.extend(c.tests().cloned());
                let is_last = idx + 1 == cases.len();
                if !body.is_empty() || is_last {
                    arms.push((false, std::mem::take(&mut pending_tests), body.clone()));
                }
            }
        }
    }
    if !pending_tests.is_empty() {
        return None;
    }

    let mut arms_iter = arms.into_iter();
    let (match_tests, mut match_body, mut default_body) =
        match (arms_iter.next(), arms_iter.next(), arms_iter.next()) {
            (Some((false, tests, body)), None, None) => (tests, body, Vec::new()),
            (Some((false, tests, body)), Some((true, _, def_body)), None) => {
                // Matching arm comes before `default:`: ensure it CANNOT fall through!
                let exits =
                    matches!(body.last(), Some(Stmt::Break(None))) || stmts_definitely_exit(&body);
                if !exits {
                    return None;
                }
                (tests, body, def_body)
            }
            (Some((true, _, def_body)), Some((false, tests, body)), None) => {
                // `default:` comes before matching arm: ensure `default:` CANNOT fall through!
                let exits = matches!(def_body.last(), Some(Stmt::Break(None)))
                    || stmts_definitely_exit(&def_body);
                if !exits {
                    return None;
                }
                (tests, body, def_body)
            }
            _ => return None,
        };

    // Every case label must be an exact byte in `0..=255`, with `>= 6` distinct bytes.
    let mut bytes: Vec<u8> = Vec::with_capacity(match_tests.len());
    let mut distinct: HashSet<u8> = HashSet::new();
    for t in &match_tests {
        let b = exact_u8(t)?;
        bytes.push(b);
        distinct.insert(b);
    }
    if distinct.len() < MIN_LUT_DISTINCT_BYTES {
        return None;
    }

    // Strip a single trailing unlabeled `break;` from each arm and reject any interior unlabeled
    // `break;` (which targeted this `switch` and would otherwise target an enclosing loop/switch!).
    if matches!(match_body.last(), Some(Stmt::Break(None))) {
        match_body.pop();
    }
    if matches!(default_body.last(), Some(Stmt::Break(None))) {
        default_body.pop();
    }
    if has_unlabeled_switch_break(&match_body) || has_unlabeled_switch_break(&default_body) {
        return None;
    }

    // Cleanest lowering for boolean assignment: `case ...: dst = true; break; default: dst = false;`
    if let ([Stmt::ExprStmt(Expr::Assign(l1, r1))], [Stmt::ExprStmt(Expr::Assign(l2, r2))]) =
        (match_body.as_slice(), default_body.as_slice())
    {
        if let (AssignTarget::Ident(d1), AssignTarget::Ident(d2)) = (l1, l2) {
            if d1 == d2 {
                match (r1.as_ref(), r2.as_ref()) {
                    (Expr::Bool(true), Expr::Bool(false)) => {
                        return Some(jsast::assign_stmt(
                            jsast::AssignTarget::ident(d1.clone()),
                            build_u8_lut_test(disc.clone(), &bytes, false),
                        ));
                    }
                    (Expr::Bool(false), Expr::Bool(true)) => {
                        return Some(jsast::assign_stmt(
                            jsast::AssignTarget::ident(d1.clone()),
                            build_u8_lut_test(disc.clone(), &bytes, true),
                        ));
                    }
                    _ => {}
                }
            }
        }
    }

    if match_body.is_empty() && default_body.is_empty() {
        return None;
    }
    if match_body.is_empty() {
        return Some(Stmt::If(
            build_u8_lut_test(disc.clone(), &bytes, true),
            default_body,
            None,
        ));
    }
    if default_body.is_empty() {
        return Some(Stmt::If(
            build_u8_lut_test(disc.clone(), &bytes, false),
            match_body,
            None,
        ));
    }
    Some(Stmt::If(
        build_u8_lut_test(disc.clone(), &bytes, false),
        match_body,
        Some(default_body),
    ))
}

/// Extracts the candidate pure byte operand from the first comparison of a labeled ASCII ladder.
fn extract_first_ladder_operand(expr: &Expr) -> Option<Expr> {
    match expr {
        Expr::Unary(UnOp::Not, inner) => extract_first_ladder_operand(inner),
        Expr::Binary(BinOp::And | BinOp::Or, l, _) => extract_first_ladder_operand(l),
        Expr::Binary(
            BinOp::StrictEq | BinOp::StrictNe | BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge,
            l,
            r,
        ) => {
            if let Some((x, _)) = extract_u32_sub_lo(l) {
                return Some(x);
            }
            if let Some((x, _)) = extract_u32_sub_lo(r) {
                return Some(x);
            }
            if exact_u8(r).is_some() && is_pure_range_operand(l) {
                return Some((**l).clone());
            }
            if exact_u8(l).is_some() && is_pure_range_operand(r) {
                return Some((**r).clone());
            }
            None
        }
        _ => None,
    }
}

/// Evaluates a pure byte-comparison condition on `cand_x` at integer point `v` (`-1`, `0..=255`,
/// or `256`), returning `None` if any subexpression is outside the exact byte-comparison grammar.
fn eval_ladder_cond(expr: &Expr, cand_x: &Expr, v: i64, budget: &mut usize) -> Option<bool> {
    if *budget == 0 {
        return None;
    }
    *budget -= 1;
    match expr {
        Expr::Unary(UnOp::Not, inner) => Some(!eval_ladder_cond(inner, cand_x, v, budget)?),
        Expr::Binary(BinOp::And, l, r) => {
            let lb = eval_ladder_cond(l, cand_x, v, budget)?;
            let rb = eval_ladder_cond(r, cand_x, v, budget)?;
            Some(lb && rb)
        }
        Expr::Binary(BinOp::Or, l, r) => {
            let lb = eval_ladder_cond(l, cand_x, v, budget)?;
            let rb = eval_ladder_cond(r, cand_x, v, budget)?;
            Some(lb || rb)
        }
        Expr::Binary(op, l, r) => {
            // Shifted unsigned range `(cand_x - lo >>> 0) <op> w` with `lo + max_match <= 255`.
            if let Some((x, lo)) = extract_u32_sub_lo(l) {
                if x == *cand_x {
                    let w = exact_u8(r)?;
                    let max_w = match op {
                        BinOp::Le | BinOp::Gt => w,
                        BinOp::Lt | BinOp::Ge if w >= 1 => w - 1,
                        _ => return None,
                    };
                    lo.checked_add(max_w)?;
                    let shifted = (v as i32).wrapping_sub(i32::from(lo)) as u32;
                    let wu = u32::from(w);
                    return Some(match op {
                        BinOp::Le => shifted <= wu,
                        BinOp::Lt => shifted < wu,
                        BinOp::Gt => shifted > wu,
                        BinOp::Ge => shifted >= wu,
                        _ => return None,
                    });
                }
            }
            if let Some((x, lo)) = extract_u32_sub_lo(r) {
                if x == *cand_x {
                    let w = exact_u8(l)?;
                    let max_w = match op {
                        BinOp::Ge | BinOp::Lt => w,
                        BinOp::Gt | BinOp::Le if w >= 1 => w - 1,
                        _ => return None,
                    };
                    lo.checked_add(max_w)?;
                    let shifted = (v as i32).wrapping_sub(i32::from(lo)) as u32;
                    let wu = u32::from(w);
                    return Some(match op {
                        BinOp::Ge => wu >= shifted,
                        BinOp::Gt => wu > shifted,
                        BinOp::Lt => wu < shifted,
                        BinOp::Le => wu <= shifted,
                        _ => return None,
                    });
                }
            }
            // Direct `cand_x <op> c` or `c <op> cand_x` where `c` is in `0..=255`.
            if l.as_ref() == cand_x {
                let c = i64::from(exact_u8(r)?);
                return Some(match op {
                    BinOp::StrictEq => v == c,
                    BinOp::StrictNe => v != c,
                    BinOp::Lt => v < c,
                    BinOp::Le => v <= c,
                    BinOp::Gt => v > c,
                    BinOp::Ge => v >= c,
                    _ => return None,
                });
            }
            if r.as_ref() == cand_x {
                let c = i64::from(exact_u8(l)?);
                return Some(match op {
                    BinOp::StrictEq => c == v,
                    BinOp::StrictNe => c != v,
                    BinOp::Lt => c < v,
                    BinOp::Le => c <= v,
                    BinOp::Gt => c > v,
                    BinOp::Ge => c >= v,
                    _ => return None,
                });
            }
            None
        }
        _ => None,
    }
}

fn validate_ladder_stmts(stmts: &[Stmt], cand_x: &Expr, budget: &mut usize) -> bool {
    for stmt in stmts {
        if *budget == 0 {
            return false;
        }
        *budget -= 1;
        match stmt {
            Stmt::Break(Some(_)) => {}
            Stmt::Block(b) => {
                if !validate_ladder_stmts(b, cand_x, budget) {
                    return false;
                }
            }
            Stmt::If(cond, then_b, else_b) => {
                if eval_ladder_cond(cond, cand_x, 0, budget).is_none() {
                    return false;
                }
                if !validate_ladder_stmts(then_b, cand_x, budget) {
                    return false;
                }
                if let Some(eb) = else_b {
                    if !validate_ladder_stmts(eb, cand_x, budget) {
                        return false;
                    }
                }
            }
            _ => return false,
        }
    }
    true
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum LadderOutcome<'a> {
    Fallthrough,
    Hit,
    Miss(&'a str),
}

fn eval_ladder_stmts<'a>(
    stmts: &'a [Stmt],
    cand_x: &Expr,
    hit_labels: &HashSet<&str>,
    v: i64,
) -> Option<LadderOutcome<'a>> {
    for stmt in stmts {
        match stmt {
            Stmt::Break(Some(lbl)) => {
                return Some(if hit_labels.contains(lbl.as_str()) {
                    LadderOutcome::Hit
                } else {
                    LadderOutcome::Miss(lbl.as_str())
                });
            }
            Stmt::Block(b) => {
                let out = eval_ladder_stmts(b, cand_x, hit_labels, v)?;
                if out != LadderOutcome::Fallthrough {
                    return Some(out);
                }
            }
            Stmt::If(cond, then_b, else_b) => {
                let mut budget = 64usize;
                let taken = eval_ladder_cond(cond, cand_x, v, &mut budget)?;
                let branch = if taken {
                    Some(then_b.as_slice())
                } else {
                    else_b.as_deref()
                };
                if let Some(b) = branch {
                    let out = eval_ladder_stmts(b, cand_x, hit_labels, v)?;
                    if out != LadderOutcome::Fallthrough {
                        return Some(out);
                    }
                }
            }
            _ => return None,
        }
    }
    Some(LadderOutcome::Fallthrough)
}

fn count_byte_intervals(bytes: &[u8]) -> usize {
    if bytes.is_empty() {
        return 0;
    }
    let mut intervals = 1usize;
    for w in bytes.windows(2) {
        if w[1] > w[0] + 1 {
            intervals += 1;
        }
    }
    intervals
}

struct AsciiLutLowerer {
    tail_label_alias: HashMap<String, String>,
    label_stack: Vec<(String, Option<String>)>,
}

impl AsciiLutLowerer {
    fn new() -> Self {
        Self {
            tail_label_alias: HashMap::new(),
            label_stack: Vec::new(),
        }
    }

    fn canonical_label<'a>(&'a self, label: &'a str) -> &'a str {
        self.tail_label_alias
            .get(label)
            .map_or(label, String::as_str)
    }

    /// Lowers a pure labeled-block ASCII byte-membership ladder (e.g. ASCII word-character checks:
    /// `g: { b: { if (b !== 95) { if (48 <= b) { if (b <= 57) break b } ... } } }`) into a single
    /// 128/256-byte `Uint8Array` LUT check when `b` is a proven exact 32-bit integer and the hit
    /// set has `>= 3` disjoint byte intervals and `>= 6` distinct bytes.
    fn try_lower_labeled_ascii_ladder(&self, stmt: &Stmt, env: &NumEnv) -> Option<Stmt> {
        if !matches!(stmt, Stmt::Labeled(..)) {
            return None;
        }
        let mut hit_labels: HashSet<&str> = HashSet::new();
        let mut cur = stmt;
        loop {
            match cur {
                Stmt::Labeled(lbl, inner) => {
                    hit_labels.insert(lbl.as_str());
                    cur = inner.as_ref();
                }
                Stmt::Block(b) if b.len() == 1 && matches!(b[0], Stmt::Labeled(..)) => {
                    cur = &b[0];
                }
                _ => break,
            }
        }
        let inner_stmts: &[Stmt] = match cur {
            Stmt::Block(b) => b.as_slice(),
            other => std::slice::from_ref(other),
        };
        let first_cond = match inner_stmts.first()? {
            Stmt::If(c, _, _) => c,
            _ => return None,
        };
        let cand_x = extract_first_ladder_operand(first_cond)?;
        if !env
            .classify_expr(&cand_x)
            .is_some_and(NumKind::is_exact_int32_or_u32)
        {
            return None;
        }
        let mut budget = 64usize;
        if !validate_ladder_stmts(inner_stmts, &cand_x, &mut budget) {
            return None;
        }

        // Exact symbolic evaluation over `{-1} ∪ (0..=255) ∪ {256}` (complete for all i32/u32).
        let eval_point = |v: i64| match eval_ladder_stmts(inner_stmts, &cand_x, &hit_labels, v)? {
            LadderOutcome::Fallthrough | LadderOutcome::Hit => Some(None),
            LadderOutcome::Miss(lbl) => Some(Some(self.canonical_label(lbl))),
        };
        let neg_miss = eval_point(-1)??;
        let hi_miss = eval_point(256)??;
        let mut hit_bytes: Vec<u8> = Vec::new();
        let mut miss_points: Vec<(i64, &str)> = vec![(-1, neg_miss)];
        for b in 0u8..=255u8 {
            match eval_point(i64::from(b))? {
                None => hit_bytes.push(b),
                Some(lbl) => miss_points.push((i64::from(b), lbl)),
            }
        }
        miss_points.push((256, hi_miss));

        if hit_bytes.len() < MIN_LUT_DISTINCT_BYTES || count_byte_intervals(&hit_bytes) < 3 {
            return None;
        }

        let miss_test = build_u8_lut_test(cand_x.clone(), &hit_bytes, true);
        if miss_points.iter().all(|&(_, l)| l == neg_miss) {
            return Some(Stmt::If(
                miss_test,
                vec![Stmt::Break(Some(neg_miss.to_owned()))],
                None,
            ));
        }

        // Check if misses partition cleanly at one threshold `x < split ? neg_miss : hi_miss`.
        if neg_miss == hi_miss {
            return None;
        }
        let first_hi_idx = miss_points.iter().position(|&(_, l)| l != neg_miss)?;
        if miss_points[first_hi_idx..]
            .iter()
            .any(|&(_, l)| l != hi_miss)
        {
            return None;
        }
        let split_val = miss_points[first_hi_idx].0;
        if !(0..=256).contains(&split_val) {
            return None;
        }
        Some(Stmt::If(
            miss_test,
            vec![Stmt::If(
                jsast::binary(BinOp::Lt, cand_x, Expr::Num(split_val as f64)),
                vec![Stmt::Break(Some(neg_miss.to_owned()))],
                Some(vec![Stmt::Break(Some(hi_miss.to_owned()))]),
            )],
            None,
        ))
    }
    fn enter_labeled(&mut self, label: &str, tail_alias: Option<&str>) {
        let prev = self.tail_label_alias.remove(label);
        self.label_stack.push((label.to_owned(), prev));
        if let Some(outer) = tail_alias {
            let canon = self.canonical_label(outer).to_owned();
            self.tail_label_alias.insert(label.to_owned(), canon);
        }
    }

    fn leave_labeled(&mut self) {
        if let Some((lbl, prev)) = self.label_stack.pop() {
            if let Some(old) = prev {
                self.tail_label_alias.insert(lbl, old);
            } else {
                self.tail_label_alias.remove(&lbl);
            }
        }
    }

    fn walk_assign_target(&mut self, target: &mut AssignTarget, env: &mut NumEnv) {
        match target {
            AssignTarget::Ident(_) => {}
            AssignTarget::Member(o, _) => self.walk_expr(o, env),
            AssignTarget::Index(o, i) => {
                self.walk_expr(o, env);
                self.walk_expr(i, env);
            }
        }
    }

    fn walk_expr(&mut self, expr: &mut Expr, env: &mut NumEnv) {
        match expr {
            Expr::Assign(lhs, rhs) => {
                self.walk_expr(rhs, env);
                if let AssignTarget::Ident(id) = lhs {
                    env.update_assign(id, rhs);
                } else {
                    self.walk_assign_target(lhs, env);
                }
            }
            Expr::CompoundAssign(_, lhs, rhs) => {
                self.walk_assign_target(lhs, env);
                self.walk_expr(rhs, env);
                if let AssignTarget::Ident(id) = lhs {
                    env.invalidate(id);
                }
            }
            Expr::Binary(op @ (BinOp::And | BinOp::Or), _, _) => {
                let op = *op;
                if let Some(folded) = try_fold_byte_lut_chain(expr, op, env) {
                    *expr = folded;
                    return;
                }
                if let Expr::Binary(_, l, r) = expr {
                    self.walk_expr(l, env);
                    let mut r_env = env.clone();
                    r_env.apply_cond_facts(l, op == BinOp::And);
                    self.walk_expr(r, &mut r_env);
                    env.invalidate_written_expr(r);
                }
            }
            Expr::Cond(c, t, e) => {
                self.walk_expr(c, env);
                let mut t_env = env.clone();
                t_env.apply_cond_facts(c, true);
                self.walk_expr(t, &mut t_env);
                let mut e_env = env.clone();
                e_env.apply_cond_facts(c, false);
                self.walk_expr(e, &mut e_env);
                env.invalidate_written_expr(t);
                env.invalidate_written_expr(e);
            }
            Expr::Member(o, _) | Expr::Unary(_, o) => self.walk_expr(o, env),
            Expr::Index(o, i) | Expr::Binary(_, o, i) => {
                self.walk_expr(o, env);
                self.walk_expr(i, env);
            }
            Expr::Call(c, args) | Expr::New(c, args) => {
                self.walk_expr(c, env);
                for a in args {
                    self.walk_expr(a.expr_mut(), env);
                }
            }
            Expr::Array(items) => {
                for x in items {
                    self.walk_expr(x.expr_mut(), env);
                }
            }
            Expr::Seq(items) => {
                for x in items {
                    self.walk_expr(x, env);
                }
            }
            Expr::Object(entries) => {
                for (_, v) in entries {
                    self.walk_expr(v, env);
                }
            }
            Expr::Arrow(_, ArrowBody::Expr(b)) => {
                let mut inner = NumEnv::default();
                self.walk_expr(b, &mut inner);
            }
            Expr::Arrow(_, ArrowBody::Block(s)) => {
                let mut inner = NumEnv::default();
                self.walk_stmts(s, &mut inner, None);
            }
            _ => {}
        }
    }

    fn walk_stmts(
        &mut self,
        stmts: &mut [Stmt],
        env: &mut NumEnv,
        enclosing_tail_label: Option<&str>,
    ) {
        let mut i = 0usize;
        while i < stmts.len() {
            if let Some(rewritten) = self.try_lower_labeled_ascii_ladder(&stmts[i], env) {
                stmts[i] = rewritten;
                i += 1;
                continue;
            }
            let stmt_tail_lbl = (i + 1 == stmts.len())
                .then_some(enclosing_tail_label)
                .flatten();
            match &mut stmts[i] {
                Stmt::ExprStmt(e) | Stmt::Throw(e) | Stmt::Return(Some(e)) => {
                    self.walk_expr(e, env);
                }
                Stmt::Let(n, init) => {
                    if let Some(e) = init {
                        self.walk_expr(e, env);
                        env.update_assign(n, e);
                    } else {
                        env.invalidate(n);
                    }
                }
                Stmt::Const(n, e) => {
                    self.walk_expr(e, env);
                    env.update_assign(n, e);
                }
                Stmt::Lets(decls) => {
                    for (n, init) in decls {
                        if let Some(e) = init {
                            self.walk_expr(e, env);
                            env.update_assign(n, e);
                        } else {
                            env.invalidate(n);
                        }
                    }
                }
                Stmt::If(cond, then_b, else_b) => {
                    self.walk_expr(cond, env);
                    let mut then_env = env.clone();
                    then_env.apply_cond_facts(cond, true);
                    self.walk_stmts(then_b, &mut then_env, stmt_tail_lbl);
                    let then_exits = stmts_definitely_exit(then_b);
                    let else_result = else_b.as_mut().map(|eb| {
                        let mut else_env = env.clone();
                        else_env.apply_cond_facts(cond, false);
                        self.walk_stmts(eb, &mut else_env, stmt_tail_lbl);
                        let else_exits = stmts_definitely_exit(eb);
                        (else_env, else_exits)
                    });
                    env.merge_if_branches(cond, then_env, then_exits, else_result);
                }
                Stmt::Switch(disc, cases) => {
                    self.walk_expr(disc, env);
                    let mut written = HashSet::new();
                    for c in cases.iter_mut() {
                        for t in c.tests_mut() {
                            let mut te = env.clone();
                            self.walk_expr(t, &mut te);
                        }
                        let mut ce = env.clone();
                        self.walk_stmts(c.body_mut(), &mut ce, None);
                        collect_written_idents_stmts(c.body(), &mut written);
                    }
                    if let Some(rewritten) = try_lower_ascii_switch_to_lut(disc, cases, env) {
                        stmts[i] = rewritten;
                    }
                    for w in written {
                        env.invalidate(&w);
                    }
                }
                Stmt::Block(b) => self.walk_stmts(b, env, stmt_tail_lbl),
                Stmt::Labeled(lbl, inner) => {
                    let lbl_name = lbl.clone();
                    let mut written = HashSet::new();
                    collect_written_idents_stmt(inner, &mut written);
                    let mut ie = env.clone();
                    let mut tmp = vec![std::mem::replace(inner.as_mut(), Stmt::Block(Vec::new()))];
                    let inner_tail = (!matches!(tmp[0], Stmt::LoopForever(..) | Stmt::While(..)))
                        .then_some(lbl_name.as_str());
                    self.enter_labeled(&lbl_name, stmt_tail_lbl);
                    self.walk_stmts(&mut tmp, &mut ie, inner_tail);
                    self.leave_labeled();
                    *inner.as_mut() = match <[Stmt; 1]>::try_from(tmp) {
                        Ok([single]) => single,
                        Err(stmts) => Stmt::Block(stmts),
                    };
                    for w in written {
                        env.invalidate(&w);
                    }
                }
                Stmt::LoopForever(b) => {
                    env.invalidate_written_stmts(b);
                    let mut le = env.clone();
                    self.walk_stmts(b, &mut le, None);
                }
                Stmt::While(cond, b) => {
                    env.invalidate_written_expr(cond);
                    env.invalidate_written_stmts(b);
                    let mut le = env.clone();
                    self.walk_expr(cond, &mut le);
                    let mut body_env = le.clone();
                    body_env.apply_cond_facts(cond, true);
                    self.walk_stmts(b, &mut body_env, None);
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
                    self.walk_stmts(body, &mut be, None);
                    for w in &written {
                        env.invalidate(w);
                    }
                    let mut he = env.clone();
                    self.walk_stmts(handler, &mut he, None);
                }
                Stmt::FunctionDecl { body, .. } => {
                    let mut inner = NumEnv::default();
                    self.walk_stmts(body, &mut inner, None);
                }
                _ => {}
            }
            i += 1;
        }
    }
}

pub(super) fn lower_dense_ascii_luts(body: &mut [Stmt]) {
    let mut env = NumEnv::default();
    let mut lowerer = AsciiLutLowerer::new();
    lowerer.walk_stmts(body, &mut env, None);
}

// =============================================================================================
// Chained String / Integer Equality `if / else if` & Guard Chains -> `switch (x)`
// =============================================================================================

const MIN_CHAIN_SWITCH_ARMS: usize = 4;

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum SwitchKey {
    Str(String),
    Int(i32),
}

impl SwitchKey {
    fn is_str(&self) -> bool {
        matches!(self, Self::Str(_))
    }

    fn to_expr(&self) -> Expr {
        match self {
            Self::Str(s) => Expr::Str(s.clone()),
            Self::Int(n) => num_expr_i32(*n),
        }
    }
}

fn extract_switch_key_lit(expr: &Expr) -> Option<SwitchKey> {
    match expr {
        Expr::Str(s) => Some(SwitchKey::Str(s.clone())),
        _ => exact_i32(expr).map(SwitchKey::Int),
    }
}

/// Extracts `(ident, is_positive, keys)` from a strict-equality disjunction
/// (`x === "A" || x === "B"`, `is_positive = true`) or negated conjunction
/// (`!(x === "A") && !(x === "B")` / `x !== "A" && x !== "B"`, `is_positive = false`).
fn extract_eq_keys(cond: &Expr) -> Option<(String, bool, Vec<SwitchKey>)> {
    match cond {
        Expr::Unary(UnOp::Not, inner) => {
            let (id, pos, keys) = extract_eq_keys(inner)?;
            Some((id, !pos, keys))
        }
        Expr::Binary(op @ (BinOp::StrictEq | BinOp::StrictNe), l, r) => {
            let is_pos = *op == BinOp::StrictEq;
            if let (Expr::Ident(id), Some(k)) = (l.as_ref(), extract_switch_key_lit(r)) {
                return Some((id.clone(), is_pos, vec![k]));
            }
            if let (Some(k), Expr::Ident(id)) = (extract_switch_key_lit(l), r.as_ref()) {
                return Some((id.clone(), is_pos, vec![k]));
            }
            None
        }
        Expr::Binary(BinOp::Or, l, r) => {
            let (id1, pos1, mut k1) = extract_eq_keys(l)?;
            let (id2, pos2, k2) = extract_eq_keys(r)?;
            if pos1 && pos2 && id1 == id2 && k1[0].is_str() == k2[0].is_str() {
                k1.extend(k2);
                Some((id1, true, k1))
            } else {
                None
            }
        }
        Expr::Binary(BinOp::And, l, r) => {
            let (id1, pos1, mut k1) = extract_eq_keys(l)?;
            let (id2, pos2, k2) = extract_eq_keys(r)?;
            if !pos1 && !pos2 && id1 == id2 && k1[0].is_str() == k2[0].is_str() {
                k1.extend(k2);
                Some((id1, false, k1))
            } else {
                None
            }
        }
        _ => None,
    }
}

/// Recursively collects switch arms dispatching on `scrut` from `slice`.
///
/// When `consume_all == true` (inside an `else` or negated-`then` sub-slice), any unmatched tail
/// becomes the `default:` body. When `consume_all == false` (at an outer statement list), returns
/// the prefix count `consumed` of statements absorbed into the `switch`.
fn collect_switch_arms(
    slice: &[Stmt],
    scrut: &str,
    key_is_str: bool,
    consume_all: bool,
    arms: &mut Vec<(Vec<SwitchKey>, Vec<Stmt>)>,
    seen: &mut HashSet<SwitchKey>,
) -> Option<(usize, Option<Vec<Stmt>>)> {
    if slice.is_empty() {
        return Some((0, None));
    }
    if let Stmt::If(cond, then_b, else_opt) = &slice[0] {
        if let Some((id, is_pos, raw_keys)) = extract_eq_keys(cond) {
            if id == scrut && raw_keys[0].is_str() == key_is_str {
                // Deduplicate within a single arm and reject any key already matched earlier.
                let mut dedup_keys = Vec::with_capacity(raw_keys.len());
                let mut local_seen = HashSet::new();
                for k in raw_keys {
                    if seen.contains(&k) {
                        return None;
                    }
                    if local_seen.insert(k.clone()) {
                        dedup_keys.push(k);
                    }
                }
                for k in &dedup_keys {
                    seen.insert(k.clone());
                }

                match (is_pos, else_opt) {
                    // Subcase A: `if (x === "A" || ...) { then_b } else { else_b }`
                    (true, Some(else_b)) if !consume_all || slice.len() == 1 => {
                        arms.push((dedup_keys, then_b.clone()));
                        let (_, default) =
                            collect_switch_arms(else_b, scrut, key_is_str, true, arms, seen)?;
                        return Some((1, default));
                    }
                    // Subcase B: `if (x === "A" || ...) { then_b }` (no `else`)
                    (true, None) => {
                        if stmts_definitely_exit(then_b) {
                            arms.push((dedup_keys, then_b.clone()));
                            let (rest_consumed, default) = collect_switch_arms(
                                &slice[1..],
                                scrut,
                                key_is_str,
                                consume_all,
                                arms,
                                seen,
                            )?;
                            return Some((1 + rest_consumed, default));
                        } else if !consume_all || slice.len() == 1 {
                            arms.push((dedup_keys, then_b.clone()));
                            return Some((1, None));
                        }
                    }
                    // Subcase C: `if (!(x === "A") && ...) { then_b } else { else_b }`
                    (false, Some(else_b)) if !consume_all || slice.len() == 1 => {
                        arms.push((dedup_keys, else_b.clone()));
                        let (_, default) =
                            collect_switch_arms(then_b, scrut, key_is_str, true, arms, seen)?;
                        return Some((1, default));
                    }
                    // Subcase D: `if (!(x === "A") && ...) { then_b } tail...` where `then_b`
                    // definitely exits (negated guard chain).
                    (false, None) if slice.len() > 1 && stmts_definitely_exit(then_b) => {
                        arms.push((dedup_keys, slice[1..].to_vec()));
                        let (_, default) =
                            collect_switch_arms(then_b, scrut, key_is_str, true, arms, seen)?;
                        return Some((slice.len(), default));
                    }
                    _ => {}
                }
                // Key matched `scrut` structurally, but shape wasn't convertible; undo `seen`
                // and treat `slice` as unmatched tail if `consume_all`.
                for k in &local_seen {
                    seen.remove(k);
                }
            }
        }
    }
    if consume_all {
        Some((slice.len(), Some(slice.to_vec())))
    } else {
        Some((0, None))
    }
}

fn try_build_chained_switch(slice: &[Stmt]) -> Option<(usize, Stmt)> {
    let Stmt::If(first_cond, _, _) = slice.first()? else {
        return None;
    };
    let (scrut, _, first_keys) = extract_eq_keys(first_cond)?;
    let key_is_str = first_keys[0].is_str();

    let mut arms: Vec<(Vec<SwitchKey>, Vec<Stmt>)> = Vec::new();
    let mut seen: HashSet<SwitchKey> = HashSet::new();
    let (consumed, default_body) =
        collect_switch_arms(slice, &scrut, key_is_str, false, &mut arms, &mut seen)?;
    if consumed == 0 || arms.len() < MIN_CHAIN_SWITCH_ARMS {
        return None;
    }

    // CRITICAL SOUNDNESS: NEVER wrap any branch body containing an unlabeled `break;` into a
    // `switch`, because the new `switch` would capture the `break;` intended for an outer loop
    // or outer `switch`!
    for (_, body) in &arms {
        if has_unlabeled_switch_break(body) {
            return None;
        }
    }
    if let Some(ref def) = default_body {
        if has_unlabeled_switch_break(def) {
            return None;
        }
    }

    let has_default = default_body.as_ref().is_some_and(|d| !d.is_empty());
    let total_arms = arms.len();
    let mut cases: Vec<jsast::SwitchCase> =
        Vec::with_capacity(total_arms + usize::from(has_default));
    for (idx, (keys, mut body)) in arms.into_iter().enumerate() {
        let is_last_case = !has_default && idx + 1 == total_arms;
        if !is_last_case && !stmts_definitely_exit(&body) {
            body.push(Stmt::Break(None));
        }
        let mut exprs = keys.into_iter().map(|k| k.to_expr());
        let first = exprs.next().expect("switch arm has at least one key");
        cases.push(jsast::SwitchCase::cases(first, exprs.collect(), body));
    }
    if let Some(def) = default_body {
        if !def.is_empty() {
            cases.push(jsast::SwitchCase::default(def));
        }
    }

    Some((consumed, Stmt::Switch(jsast::id(scrut), cases)))
}

struct ChainedSwitchLowerer;

impl VisitMut for ChainedSwitchLowerer {
    fn visit_block_mut(&mut self, stmts: &mut Vec<Stmt>) {
        let mut i = 0usize;
        while i < stmts.len() {
            // Top-down: first convert the outermost matching chain at `stmts[i..]`, then recurse
            // into the resulting `switch` arms (or child blocks of any non-matching statement).
            if let Some((consumed, switch_stmt)) = try_build_chained_switch(&stmts[i..]) {
                stmts.splice(i..i + consumed, std::iter::once(switch_stmt));
            }
            self.visit_stmt_mut(&mut stmts[i]);
            i += 1;
        }
    }

    fn visit_stmt_mut(&mut self, stmt: &mut Stmt) {
        if let Stmt::Labeled(_, inner) = stmt {
            // Handle `lbl: if (x === "A") ...` directly while preserving the label `lbl:`.
            let mut tmp = vec![inner.as_ref().clone()];
            self.visit_block_mut(&mut tmp);
            *inner.as_mut() = match <[Stmt; 1]>::try_from(tmp) {
                Ok([single]) => single,
                Err(stmts) => Stmt::Block(stmts),
            };
            return;
        }
        jsast::walk_stmt_mut(self, stmt);
    }

    fn visit_expr_mut(&mut self, _expr: &mut Expr) {}
}

pub(super) fn lower_chained_eq_to_switch(stmts: &mut Vec<Stmt>) {
    ChainedSwitchLowerer.visit_block_mut(stmts);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lower::js::post_opt::run_speed_post_opts;

    fn make_ascii_word_char_ladder() -> Stmt {
        // Nested labeled-block ASCII word-char membership ladder:
        // `g: { b: { if (b !== 95) { if (48 <= b) { if (b <= 57) break b }
        //   if (97 <= b) { if (b <= 122) break b }
        //   if (65 <= b) { if (b <= 90) break g; else break f } else break a } } }`
        Stmt::Labeled(
            "g".to_owned(),
            Box::new(Stmt::Block(vec![Stmt::Labeled(
                "b".to_owned(),
                Box::new(Stmt::Block(vec![Stmt::If(
                    jsast::binary(BinOp::StrictNe, jsast::id("b"), Expr::Num(95.0)),
                    vec![
                        Stmt::If(
                            jsast::binary(BinOp::Le, Expr::Num(48.0), jsast::id("b")),
                            vec![Stmt::If(
                                jsast::binary(BinOp::Le, jsast::id("b"), Expr::Num(57.0)),
                                vec![Stmt::Break(Some("b".to_owned()))],
                                None,
                            )],
                            None,
                        ),
                        Stmt::If(
                            jsast::binary(BinOp::Le, Expr::Num(97.0), jsast::id("b")),
                            vec![Stmt::If(
                                jsast::binary(BinOp::Le, jsast::id("b"), Expr::Num(122.0)),
                                vec![Stmt::Break(Some("b".to_owned()))],
                                None,
                            )],
                            None,
                        ),
                        Stmt::If(
                            jsast::binary(BinOp::Le, Expr::Num(65.0), jsast::id("b")),
                            vec![Stmt::If(
                                jsast::binary(BinOp::Le, jsast::id("b"), Expr::Num(90.0)),
                                vec![Stmt::Break(Some("g".to_owned()))],
                                Some(vec![Stmt::Break(Some("f".to_owned()))]),
                            )],
                            Some(vec![Stmt::Break(Some("a".to_owned()))]),
                        ),
                    ],
                    None,
                )])),
            )])),
        )
    }

    #[test]
    fn ascii_word_char_ladder_lowers_to_128_byte_lut() {
        // Case 1: `f:` is in tail position of `a:` -> single `if (new Uint8Array(...)[b] !== 1) break a;`.
        let mut tail_fn = Stmt::FunctionDecl {
            name: "is_word_tail".to_owned(),
            params: vec!["a".to_owned()],
            body: vec![
                jsast::lets(vec![
                    ("g".to_owned(), None),
                    ("e".to_owned(), None),
                    ("b".to_owned(), None),
                    ("n".to_owned(), None),
                ]),
                Stmt::Labeled(
                    "a".to_owned(),
                    Box::new(Stmt::Block(vec![Stmt::Labeled(
                        "f".to_owned(),
                        Box::new(Stmt::Block(vec![
                            jsast::assign_stmt(
                                jsast::AssignTarget::ident("g"),
                                jsast::binary(BinOp::UShr, jsast::id("a"), Expr::Num(0.0)),
                            ),
                            Stmt::If(
                                jsast::binary(BinOp::Gt, jsast::id("g"), Expr::Num(255.0)),
                                vec![jsast::assign_stmt(
                                    jsast::AssignTarget::ident("e"),
                                    Expr::Null,
                                )],
                                Some(vec![jsast::assign_stmt(
                                    jsast::AssignTarget::ident("e"),
                                    jsast::binary(BinOp::BitAnd, jsast::id("g"), Expr::Num(255.0)),
                                )]),
                            ),
                            Stmt::If(
                                jsast::binary(BinOp::StrictNe, jsast::id("e"), Expr::Null),
                                vec![
                                    jsast::assign_stmt(
                                        jsast::AssignTarget::ident("b"),
                                        jsast::id("e"),
                                    ),
                                    make_ascii_word_char_ladder(),
                                    jsast::assign_stmt(
                                        jsast::AssignTarget::ident("n"),
                                        Expr::Bool(true),
                                    ),
                                    Stmt::Return(Some(jsast::id("n"))),
                                ],
                                None,
                            ),
                        ])),
                    )])),
                ),
                Stmt::Return(Some(Expr::Bool(false))),
            ],
        };
        run_speed_post_opts(&mut tail_fn);
        let tail_js = jsast::stmt_to_string(&tail_fn);
        assert!(
            tail_js.contains("new Uint8Array([")
                && tail_js.contains(" !== 1)")
                && tail_js.contains("break a;")
                && !tail_js.contains("!== 95"),
            "expected ASCII word-char ladder to lower into 128-byte Uint8Array LUT:\n{tail_js}"
        );
        assert!(
            !tail_js.contains("break f"),
            "tail-equivalent f: inside a: should collapse miss branch to break a:\n{tail_js}"
        );

        // Case 2: distinct non-tail miss labels `a` and `f` -> LUT fast path + 2-way miss dispatch.
        let mut split_fn = Stmt::FunctionDecl {
            name: "is_word_split".to_owned(),
            params: vec!["a".to_owned()],
            body: vec![
                jsast::lets(vec![
                    ("g".to_owned(), None),
                    ("e".to_owned(), None),
                    ("b".to_owned(), None),
                ]),
                Stmt::Labeled(
                    "a".to_owned(),
                    Box::new(Stmt::Block(vec![
                        Stmt::Labeled(
                            "f".to_owned(),
                            Box::new(Stmt::Block(vec![
                                jsast::assign_stmt(
                                    jsast::AssignTarget::ident("g"),
                                    jsast::binary(BinOp::UShr, jsast::id("a"), Expr::Num(0.0)),
                                ),
                                Stmt::If(
                                    jsast::binary(BinOp::Gt, jsast::id("g"), Expr::Num(255.0)),
                                    vec![jsast::assign_stmt(
                                        jsast::AssignTarget::ident("e"),
                                        Expr::Null,
                                    )],
                                    Some(vec![jsast::assign_stmt(
                                        jsast::AssignTarget::ident("e"),
                                        jsast::binary(
                                            BinOp::BitAnd,
                                            jsast::id("g"),
                                            Expr::Num(255.0),
                                        ),
                                    )]),
                                ),
                                Stmt::If(
                                    jsast::binary(BinOp::StrictNe, jsast::id("e"), Expr::Null),
                                    vec![
                                        jsast::assign_stmt(
                                            jsast::AssignTarget::ident("b"),
                                            jsast::id("e"),
                                        ),
                                        make_ascii_word_char_ladder(),
                                        Stmt::Return(Some(Expr::Num(1.0))),
                                    ],
                                    None,
                                ),
                            ])),
                        ),
                        Stmt::Return(Some(Expr::Num(2.0))),
                    ])),
                ),
                Stmt::Return(Some(Expr::Num(3.0))),
            ],
        };
        run_speed_post_opts(&mut split_fn);
        let split_js = jsast::stmt_to_string(&split_fn);
        assert!(
            split_js.contains("new Uint8Array([")
                && split_js.contains("< 91")
                && split_js.contains("break a;")
                && split_js.contains("break f;")
                && !split_js.contains("!== 95"),
            "expected distinct miss labels to emit LUT + < 91 miss dispatch:\n{split_js}"
        );

        // Negative soundness: unconstrained parameter `b` (could be float/string/NaN) must NOT lower.
        let mut neg_body = vec![make_ascii_word_char_ladder()];
        lower_dense_ascii_luts(&mut neg_body);
        let neg_js = jsast::stmt_to_string(&jsast::function("neg", vec!["b".into()], neg_body));
        assert!(
            !neg_js.contains("Uint8Array") && neg_js.contains("b !== 95"),
            "unconstrained param must NOT lower to Uint8Array LUT:\n{neg_js}"
        );
    }

    #[test]
    fn multi_range_logical_chain_lowers_to_lut_only_for_three_plus_clauses() {
        let mut hex_body = vec![
            jsast::assign_stmt(
                jsast::AssignTarget::ident("b"),
                jsast::binary(BinOp::BitAnd, jsast::id("x"), Expr::Num(255.0)),
            ),
            Stmt::Return(Some(jsast::binary(
                BinOp::Or,
                jsast::binary(
                    BinOp::Or,
                    jsast::binary(
                        BinOp::Le,
                        jsast::binary(
                            BinOp::UShr,
                            jsast::binary(BinOp::Sub, jsast::id("b"), Expr::Num(48.0)),
                            Expr::Num(0.0),
                        ),
                        Expr::Num(9.0),
                    ),
                    jsast::binary(
                        BinOp::Le,
                        jsast::binary(
                            BinOp::UShr,
                            jsast::binary(BinOp::Sub, jsast::id("b"), Expr::Num(65.0)),
                            Expr::Num(0.0),
                        ),
                        Expr::Num(5.0),
                    ),
                ),
                jsast::binary(
                    BinOp::Le,
                    jsast::binary(
                        BinOp::UShr,
                        jsast::binary(BinOp::Sub, jsast::id("b"), Expr::Num(97.0)),
                        Expr::Num(0.0),
                    ),
                    Expr::Num(5.0),
                ),
            ))),
        ];
        lower_dense_ascii_luts(&mut hex_body);
        let hex_js = jsast::stmt_to_string(&jsast::function("is_hex", vec!["x".into()], hex_body));
        assert!(
            hex_js.contains("new Uint8Array([") && hex_js.contains("])[b] === 1"),
            "3-range hex check on proven NonNegI31 must lower to 128-byte LUT:\n{hex_js}"
        );
    }
}
