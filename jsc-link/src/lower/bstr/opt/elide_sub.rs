//! Rewrites `__rt.bstr_sub` / `__rt.bstr_sub_from` / `__rt.bstr_sub_to` calls to direct
//! `s.slice(...)` (or `s` / `""`) whenever BOTH bounds (`0 <= start <= end <= s.length`) AND
//! UTF-8 char boundaries at `start`/`end` are statically proven from dominating guards,
//! `KnownAscii` provenance, or loop-invariant boundary induction.

use std::collections::{BTreeMap, BTreeSet};

use jsc_runtime::rt_helper::ShimHelper;

use crate::jsast::{
    self, walk_expr, walk_expr_mut, walk_stmt, BinOp, Expr, Stmt, SwitchCase, UnOp, Visit, VisitMut,
};

use super::super::super::js::ast_util::{
    any_local_expr_in_stmts, any_local_stmt, exact_u32, is_one_num, is_simple_atom, is_zero_num,
    stmts_definitely_exit, visit_local_writes_stmts_with, LocalWrite, WriteScanMode,
};
use super::{
    collect_written_locals, flip_cmp_op, match_method_call, rt_member_expr, rt_shim_call,
    rt_shim_member, strip_u32_wrap, FnScope,
};

#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
enum IndexAtom {
    Const(u32),
    Var(String),
    VarPlus(String, u32),
    VarMinus(String, u32),
    StrLen(String),
}

impl IndexAtom {
    fn mentions(&self, var: &str) -> bool {
        match self {
            IndexAtom::Const(_) => false,
            IndexAtom::Var(v)
            | IndexAtom::VarPlus(v, _)
            | IndexAtom::VarMinus(v, _)
            | IndexAtom::StrLen(v) => v == var,
        }
    }

    fn plus_one(&self) -> Option<IndexAtom> {
        match self {
            IndexAtom::Const(k) => k.checked_add(1).map(IndexAtom::Const),
            IndexAtom::Var(v) => Some(IndexAtom::VarPlus(v.clone(), 1)),
            IndexAtom::VarPlus(v, k) => k.checked_add(1).map(|n| IndexAtom::VarPlus(v.clone(), n)),
            IndexAtom::VarMinus(v, 1) => Some(IndexAtom::Var(v.clone())),
            IndexAtom::VarMinus(v, k) if *k > 1 => Some(IndexAtom::VarMinus(v.clone(), k - 1)),
            _ => None,
        }
    }
}

fn intersect_map<K: Ord + Clone, V: Eq + Clone>(
    a: &BTreeMap<K, V>,
    b: &BTreeMap<K, V>,
) -> BTreeMap<K, V> {
    a.iter()
        .filter(|(k, v)| b.get(*k) == Some(*v))
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect()
}

fn intersect_set<T: Ord + Clone>(a: &BTreeSet<T>, b: &BTreeSet<T>) -> BTreeSet<T> {
    a.intersection(b).cloned().collect()
}

#[derive(Clone, Default)]
struct SubEnv {
    str_alias: BTreeMap<String, String>,
    range_fields: BTreeMap<(String, &'static str), IndexAtom>,
    idx_alias: BTreeMap<String, IndexAtom>,
    valid_boundary: BTreeSet<(String, IndexAtom)>,
    lt_len: BTreeSet<(String, IndexAtom)>,
    le_pairs: BTreeSet<(IndexAtom, IndexAtom)>,
    gt_zero: BTreeSet<String>,
    ge_zero: BTreeSet<String>,
}

impl SubEnv {
    fn resolve_str_ident(&self, name: &str) -> String {
        let mut cur = name;
        for _ in 0..8 {
            match self.str_alias.get(cur) {
                Some(next) if next != cur => cur = next.as_str(),
                _ => break,
            }
        }
        cur.to_owned()
    }

    fn resolve_str(&self, expr: &Expr) -> Option<String> {
        match expr {
            Expr::Ident(n) => Some(self.resolve_str_ident(n)),
            _ => None,
        }
    }

    fn record_le_len(&mut self, s: &str, atom: IndexAtom) {
        self.le_pairs
            .insert((atom, IndexAtom::StrLen(s.to_owned())));
    }

    fn record_valid_var_boundary(&mut self, s: &str, v: &str) {
        let atom = IndexAtom::Var(v.to_owned());
        self.valid_boundary.insert((s.to_owned(), atom.clone()));
        self.record_le_len(s, atom);
    }

    fn kill_vars_and_restore(
        &mut self,
        modified: &BTreeSet<String>,
        invariants: &BTreeSet<(String, String)>,
    ) {
        for v in modified {
            self.kill_var(v);
        }
        for (s, v) in invariants {
            self.record_valid_var_boundary(s, v);
        }
    }

    fn kill_var(&mut self, var: &str) {
        self.str_alias.retain(|k, v| k != var && v != var);
        self.range_fields
            .retain(|(obj, _), atom| obj != var && !atom.mentions(var));
        self.idx_alias
            .retain(|k, atom| k != var && !atom.mentions(var));
        self.valid_boundary
            .retain(|(s, atom)| s != var && !atom.mentions(var));
        self.lt_len
            .retain(|(s, atom)| s != var && !atom.mentions(var));
        self.le_pairs
            .retain(|(a, b)| !a.mentions(var) && !b.mentions(var));
        self.gt_zero.remove(var);
        self.ge_zero.remove(var);
    }

    fn intersect(a: &SubEnv, b: &SubEnv) -> SubEnv {
        SubEnv {
            str_alias: intersect_map(&a.str_alias, &b.str_alias),
            range_fields: intersect_map(&a.range_fields, &b.range_fields),
            idx_alias: intersect_map(&a.idx_alias, &b.idx_alias),
            valid_boundary: intersect_set(&a.valid_boundary, &b.valid_boundary),
            lt_len: intersect_set(&a.lt_len, &b.lt_len),
            le_pairs: intersect_set(&a.le_pairs, &b.le_pairs),
            gt_zero: intersect_set(&a.gt_zero, &b.gt_zero),
            ge_zero: intersect_set(&a.ge_zero, &b.ge_zero),
        }
    }

    fn is_lt_len_var(&self, root_s: &str, var: &str) -> bool {
        let v = IndexAtom::Var(var.to_owned());
        self.lt_len.contains(&(root_s.to_owned(), v))
            || self
                .idx_alias
                .get(var)
                .is_some_and(|orig| self.lt_len.contains(&(root_s.to_owned(), orig.clone())))
    }

    fn resolve_u32_atom(
        &self,
        expr: &Expr,
        root_s_hint: Option<&str>,
        u32_locals: &BTreeSet<String>,
    ) -> Option<IndexAtom> {
        let expr = strip_u32_wrap(expr);
        if let Some(n) = exact_u32(expr) {
            return Some(IndexAtom::Const(n));
        }
        match expr {
            Expr::Ident(n) => {
                if let Some(IndexAtom::StrLen(s)) = self.idx_alias.get(n) {
                    return Some(IndexAtom::StrLen(s.clone()));
                }
                (u32_locals.contains(n) || self.ge_zero.contains(n))
                    .then(|| IndexAtom::Var(n.clone()))
            }
            Expr::Member(obj, prop) if prop == "length" => {
                self.resolve_str(obj).map(IndexAtom::StrLen)
            }
            Expr::Member(obj, prop) if prop == "start" || prop == "end" => {
                let Expr::Ident(obj_n) = obj.as_ref() else {
                    return None;
                };
                let key = if prop == "start" { "start" } else { "end" };
                self.range_fields.get(&(obj_n.clone(), key)).cloned()
            }
            Expr::Binary(BinOp::Add, l, r) => {
                let (v, k) = match (l.as_ref(), r.as_ref()) {
                    (Expr::Ident(v), num) | (num, Expr::Ident(v)) if u32_locals.contains(v) => {
                        let k = exact_u32(num)?;
                        (1..=65536).contains(&k).then_some((v, k))?
                    }
                    _ => return None,
                };
                // `v + k` cannot wrap `u32` when `v < s.length` (string length < 2^30).
                let no_wrap = match root_s_hint {
                    Some(s) => self.is_lt_len_var(s, v),
                    None => self
                        .lt_len
                        .iter()
                        .any(|(_, a)| matches!(a, IndexAtom::Var(x) if x == v)),
                };
                no_wrap.then(|| IndexAtom::VarPlus(v.clone(), k))
            }
            Expr::Binary(BinOp::Sub, l, r) if is_one_num(r) => match l.as_ref() {
                Expr::Ident(v) if u32_locals.contains(v) && self.gt_zero.contains(v) => {
                    Some(IndexAtom::VarMinus(v.clone(), 1))
                }
                _ => None,
            },
            _ => None,
        }
    }

    fn is_valid_boundary_atom(
        &self,
        known_ascii: &BTreeSet<String>,
        root_s: &str,
        atom: &IndexAtom,
    ) -> bool {
        match atom {
            IndexAtom::Const(0) => true,
            IndexAtom::StrLen(s) if s == root_s => true,
            _ => {
                let key = (root_s.to_owned(), atom.clone());
                if self.valid_boundary.contains(&key) {
                    return true;
                }
                if known_ascii.contains(root_s)
                    && (self.lt_len.contains(&key)
                        || self
                            .le_pairs
                            .contains(&(atom.clone(), IndexAtom::StrLen(root_s.to_owned()))))
                {
                    return true;
                }
                if let IndexAtom::Var(v) = atom {
                    if let Some(orig) = self.idx_alias.get(v) {
                        if orig != atom {
                            return self.is_valid_boundary_atom(known_ascii, root_s, orig);
                        }
                    }
                }
                false
            }
        }
    }

    fn is_le_atoms(&self, root_s: &str, a: &IndexAtom, b: &IndexAtom) -> bool {
        if a == b || matches!(a, IndexAtom::Const(0)) {
            return true;
        }
        if matches!(b, IndexAtom::StrLen(s) if s == root_s) {
            return true;
        }
        if let (IndexAtom::Const(x), IndexAtom::Const(y)) = (a, b) {
            return x <= y;
        }
        if self.le_pairs.contains(&(a.clone(), b.clone())) {
            return true;
        }
        // `Var(v) <= VarPlus(v, k)` and `VarPlus(v, k1) <= VarPlus(v, k2)` when `v < len`.
        match (a, b) {
            (IndexAtom::Var(v1), IndexAtom::VarPlus(v2, _)) if v1 == v2 => {
                return self.is_lt_len_var(root_s, v1);
            }
            (IndexAtom::VarPlus(v1, k1), IndexAtom::VarPlus(v2, k2)) if v1 == v2 && k1 <= k2 => {
                return self.is_lt_len_var(root_s, v1);
            }
            _ => {}
        }
        if let IndexAtom::Var(vb) = b {
            if let Some(orig_b) = self.idx_alias.get(vb) {
                if orig_b != b && self.is_le_atoms(root_s, a, orig_b) {
                    return true;
                }
            }
        }
        if let IndexAtom::Var(va) = a {
            if let Some(orig_a) = self.idx_alias.get(va) {
                if orig_a != a && self.is_le_atoms(root_s, orig_a, b) {
                    return true;
                }
            }
        }
        false
    }
}

fn is_u32_expr(e: &Expr, u32_locals: &BTreeSet<String>) -> bool {
    exact_u32(e).is_some()
        || match e {
            Expr::Ident(n) => u32_locals.contains(n),
            Expr::Member(_, prop) => prop == "length",
            Expr::Binary(BinOp::UShr, _, r) => is_zero_num(r),
            Expr::Cond(_, t, f) => is_u32_expr(t, u32_locals) && is_u32_expr(f, u32_locals),
            _ => false,
        }
}

fn collect_u32_locals(body: &[Stmt], scope: &FnScope) -> BTreeSet<String> {
    let mut writes: BTreeMap<String, Vec<Expr>> = BTreeMap::new();
    let mut bad = scope.captured.clone();
    visit_local_writes_stmts_with(
        body,
        WriteScanMode::LOCAL_ONLY,
        |name, kind, _| match kind {
            LocalWrite::LetInit(rhs) | LocalWrite::ConstInit(rhs) | LocalWrite::Assign(rhs)
                if scope.locals.contains(name) =>
            {
                writes.entry(name.to_owned()).or_default().push(rhs.clone());
            }
            LocalWrite::CompoundAssign | LocalWrite::CatchBinding => {
                bad.insert(name.to_owned());
            }
            _ => {}
        },
    );
    let mut u32_set: BTreeSet<String> = writes
        .keys()
        .filter(|k| !bad.contains(*k))
        .cloned()
        .collect();
    loop {
        let remove: Vec<String> = u32_set
            .iter()
            .filter(|k| !writes[*k].iter().all(|e| is_u32_expr(e, &u32_set)))
            .cloned()
            .collect();
        if remove.is_empty() {
            break;
        }
        for k in remove {
            u32_set.remove(&k);
        }
    }
    u32_set
}

fn collect_assigned_vars_stmts(stmts: &[Stmt], out: &mut BTreeSet<String>) {
    collect_written_locals(stmts, out);
    // Also record base objects whose properties are mutated (`w.start = ...`) so `range_fields`
    // entries on them are conservatively killed.
    jsast::visit_each_expr(stmts, |e| {
        if let Expr::Assign(lhs, _) | Expr::CompoundAssign(_, lhs, _) = e {
            if let jsast::AssignTarget::Member(obj, _) = lhs {
                if let Expr::Ident(n) = obj.as_ref() {
                    out.insert(n.clone());
                }
            }
        }
    });
}

fn record_ascii_char_at(env: &mut SubEnv, root_s: String, idx_atom: IndexAtom) {
    env.valid_boundary
        .insert((root_s.clone(), idx_atom.clone()));
    env.lt_len.insert((root_s.clone(), idx_atom.clone()));
    env.record_le_len(&root_s, idx_atom.clone());
    if let Some(next) = idx_atom.plus_one() {
        env.valid_boundary.insert((root_s.clone(), next.clone()));
        env.record_le_len(&root_s, next.clone());
        env.le_pairs.insert((idx_atom.clone(), next.clone()));
        if let IndexAtom::VarPlus(ref v, _) = idx_atom {
            env.le_pairs.insert((IndexAtom::Var(v.clone()), next));
        }
    }
    if let IndexAtom::Var(ref v) = idx_atom {
        if let Some(orig) = env.idx_alias.get(v).cloned() {
            env.valid_boundary.insert((root_s.clone(), orig.clone()));
            env.lt_len.insert((root_s.clone(), orig.clone()));
            env.record_le_len(&root_s, orig);
        }
    }
}

fn negate_cmp_op(op: BinOp) -> Option<BinOp> {
    Some(match op {
        BinOp::Lt => BinOp::Ge,
        BinOp::Le => BinOp::Gt,
        BinOp::Gt => BinOp::Le,
        BinOp::Ge => BinOp::Lt,
        BinOp::StrictEq => BinOp::StrictNe,
        BinOp::StrictNe => BinOp::StrictEq,
        _ => return None,
    })
}

fn is_ascii_guard_num(op: BinOp, k: f64) -> bool {
    if !k.is_finite() || k.fract() != 0.0 || k < 0.0 {
        return false;
    }
    match op {
        BinOp::StrictEq | BinOp::Le => k <= 127.0,
        BinOp::Lt => (1.0..=128.0).contains(&k),
        _ => false,
    }
}

fn try_apply_charcode_guard(
    env: &mut SubEnv,
    eff_op: BinOp,
    l: &Expr,
    r: &Expr,
    u32_locals: &BTreeSet<String>,
) -> bool {
    fn match_cc<'a>(env: &SubEnv, e: &'a Expr) -> Option<(String, &'a Expr)> {
        let (recv, args) = match_method_call(e, "charCodeAt")?;
        match args {
            [jsast::ArgOrElem::Value(arg)] => Some((env.resolve_str(recv)?, arg)),
            _ => None,
        }
    }
    let (op, root_s, idx_e, k) = match (match_cc(env, l), r, l, match_cc(env, r)) {
        (Some((s, idx)), Expr::Num(k), _, _) => (eff_op, s, idx, *k),
        (_, _, Expr::Num(k), Some((s, idx))) => match flip_cmp_op(eff_op) {
            Some(flipped) => (flipped, s, idx, *k),
            None => return true,
        },
        _ => return false,
    };
    if is_ascii_guard_num(op, k) {
        if let Some(atom) = env.resolve_u32_atom(idx_e, Some(&root_s), u32_locals) {
            record_ascii_char_at(env, root_s, atom);
        }
    }
    true
}

fn apply_nonneg_ident_guard(env: &mut SubEnv, eff_op: BinOp, l: &Expr, r: &Expr) {
    let Some((op, v, k)) = (match (l, r) {
        (Expr::Ident(v), Expr::Num(k)) => Some((eff_op, v, *k)),
        (Expr::Num(k), Expr::Ident(v)) => flip_cmp_op(eff_op).map(|op| (op, v, *k)),
        _ => None,
    }) else {
        return;
    };
    if k >= 0.0 && matches!(op, BinOp::Ge | BinOp::Gt) {
        env.ge_zero.insert(v.clone());
        if op == BinOp::Gt || k > 0.0 {
            env.gt_zero.insert(v.clone());
        }
    }
}

fn apply_atom_order_guard(env: &mut SubEnv, eff_op: BinOp, a: IndexAtom, b: IndexAtom) {
    let (strict, lo, hi) = match eff_op {
        BinOp::Lt => (true, a, b),
        BinOp::Le => (false, a, b),
        BinOp::Gt => (true, b, a),
        BinOp::Ge => (false, b, a),
        BinOp::StrictNe => {
            if b == IndexAtom::Const(0) {
                if let IndexAtom::Var(v) = a {
                    env.gt_zero.insert(v);
                }
            } else if a == IndexAtom::Const(0) {
                if let IndexAtom::Var(v) = b {
                    env.gt_zero.insert(v);
                }
            }
            return;
        }
        _ => return,
    };
    env.le_pairs.insert((lo.clone(), hi.clone()));
    if strict {
        if let IndexAtom::StrLen(s) = &hi {
            env.lt_len.insert((s.clone(), lo.clone()));
        }
        if lo == IndexAtom::Const(0) {
            if let IndexAtom::Var(v) = hi {
                env.gt_zero.insert(v);
            }
        }
    }
}

fn apply_guard(env: &mut SubEnv, cond: &Expr, positive: bool, u32_locals: &BTreeSet<String>) {
    match cond {
        Expr::Unary(UnOp::Not, inner) => apply_guard(env, inner, !positive, u32_locals),
        Expr::Binary(BinOp::And, l, r) if positive => {
            apply_guard(env, l, true, u32_locals);
            apply_guard(env, r, true, u32_locals);
        }
        Expr::Binary(BinOp::Or, l, r) if !positive => {
            apply_guard(env, l, false, u32_locals);
            apply_guard(env, r, false, u32_locals);
        }
        Expr::Binary(op, l, r) => {
            let eff_op = if positive {
                *op
            } else if let Some(neg) = negate_cmp_op(*op) {
                neg
            } else {
                return;
            };
            if try_apply_charcode_guard(env, eff_op, l, r, u32_locals) {
                return;
            }
            apply_nonneg_ident_guard(env, eff_op, l, r);
            if let (Some(a), Some(b)) = (
                env.resolve_u32_atom(l, None, u32_locals),
                env.resolve_u32_atom(r, None, u32_locals),
            ) {
                apply_atom_order_guard(env, eff_op, a, b);
            }
        }
        _ => {}
    }
}

fn carry_atom_facts(
    env: &SubEnv,
    lhs: &str,
    atom: &IndexAtom,
) -> (Vec<String>, Vec<String>, Vec<IndexAtom>, Vec<IndexAtom>) {
    let mut valid: Vec<String> = env
        .valid_boundary
        .iter()
        .filter(|(s, a)| a == atom && s != lhs)
        .map(|(s, _)| s.clone())
        .collect();
    if let IndexAtom::Var(v) = atom {
        if let Some(orig) = env.idx_alias.get(v) {
            valid.extend(
                env.valid_boundary
                    .iter()
                    .filter(|(s, a)| a == orig && s != lhs)
                    .map(|(s, _)| s.clone()),
            );
        }
    }
    let lt_len = env
        .lt_len
        .iter()
        .filter(|(s, a)| a == atom && s != lhs)
        .map(|(s, _)| s.clone())
        .collect();
    let le_from = env
        .le_pairs
        .iter()
        .filter(|(a, b)| b == atom && !a.mentions(lhs))
        .map(|(a, _)| a.clone())
        .collect();
    let le_to = env
        .le_pairs
        .iter()
        .filter(|(a, b)| a == atom && !b.mentions(lhs))
        .map(|(_, b)| b.clone())
        .collect();
    (valid, lt_len, le_from, le_to)
}

fn extract_range_fields(
    env: &SubEnv,
    lhs: &str,
    rhs: &Expr,
    u32_locals: &BTreeSet<String>,
) -> Vec<(&'static str, IndexAtom)> {
    let Expr::Object(entries) = rhs else {
        return Vec::new();
    };
    entries
        .iter()
        .filter_map(|(k, v)| {
            let key = match k.as_str() {
                "start" => "start",
                "end" => "end",
                _ => return None,
            };
            let atom = env.resolve_u32_atom(v, None, u32_locals)?;
            (!atom.mentions(lhs)).then_some((key, atom))
        })
        .collect()
}

enum WalkMode<'a> {
    Rewrite(&'a mut bool),
    VerifyInv(&'a mut BTreeSet<(String, String)>),
}

fn update_env_for_assign(
    env: &mut SubEnv,
    lhs: &str,
    rhs: &Expr,
    u32_locals: &BTreeSet<String>,
    known_ascii: &BTreeSet<String>,
    mode: &mut WalkMode<'_>,
) {
    let rhs_str_alias = match rhs {
        Expr::Ident(s) if s != lhs => Some(env.resolve_str_ident(s)),
        _ => None,
    };
    let rhs_range_fields = extract_range_fields(env, lhs, rhs, u32_locals);
    let rhs_atom = env.resolve_u32_atom(rhs, None, u32_locals);

    if let WalkMode::VerifyInv(inv) = mode {
        inv.retain(|(s, v)| {
            v != lhs
                || rhs_atom
                    .as_ref()
                    .is_some_and(|a| env.is_valid_boundary_atom(known_ascii, s, a))
        });
    }

    let carried = rhs_atom.as_ref().map(|a| carry_atom_facts(env, lhs, a));

    env.kill_var(lhs);

    if let Some(root_s) = rhs_str_alias {
        if root_s != lhs {
            env.str_alias.insert(lhs.to_owned(), root_s);
        }
    }
    for (field, atom) in rhs_range_fields {
        env.range_fields.insert((lhs.to_owned(), field), atom);
    }
    if let Some(atom) = rhs_atom {
        if !atom.mentions(lhs) {
            env.idx_alias.insert(lhs.to_owned(), atom.clone());
        }
        if let IndexAtom::StrLen(s) = &atom {
            if s != lhs {
                env.record_valid_var_boundary(s, lhs);
            }
        }
    }
    if let Some((valid, lt_len, le_from, le_to)) = carried {
        let lhs_atom = IndexAtom::Var(lhs.to_owned());
        for s in valid {
            env.record_valid_var_boundary(&s, lhs);
        }
        for s in lt_len {
            env.lt_len.insert((s.clone(), lhs_atom.clone()));
            env.record_le_len(&s, lhs_atom.clone());
        }
        for a in le_from {
            env.le_pairs.insert((a, lhs_atom.clone()));
        }
        for b in le_to {
            env.le_pairs.insert((lhs_atom.clone(), b));
        }
    }
}

fn emit_unchecked_slice(use_bstr_slice: bool, recv: Expr, start: Expr, end: Option<Expr>) -> Expr {
    if use_bstr_slice {
        let mut args = vec![recv, start];
        if let Some(end) = end {
            args.push(end);
        }
        jsast::call(rt_member_expr(ShimHelper::BstrSlice), args)
    } else {
        let mut args = vec![start];
        if let Some(end) = end {
            args.push(end);
        }
        jsast::method_call(recv, "slice", args)
    }
}

fn try_rewrite_bstr_sub_call(
    expr: &mut Expr,
    env: &SubEnv,
    u32_locals: &BTreeSet<String>,
    known_ascii: &BTreeSet<String>,
    use_bstr_slice: bool,
) -> bool {
    let Some((helper, raw_args)) = rt_shim_call(expr) else {
        return false;
    };
    let Some(args) = raw_args
        .iter()
        .map(jsast::ArgOrElem::as_value)
        .collect::<Option<Vec<&Expr>>>()
    else {
        return false;
    };
    let (tail_start, is_two_idx) = match (helper, args.len()) {
        (ShimHelper::BstrSub, 4 | 5) => (3, true),
        (ShimHelper::BstrSubFrom | ShimHelper::BstrSubTo, 3 | 4) => (2, false),
        _ => return false,
    };
    if !args[tail_start..]
        .iter()
        .all(|arg| jsast::is_droppable(arg))
    {
        return false;
    }
    let Some(root_s) = env.resolve_str(args[0]) else {
        return false;
    };
    let replacement = if is_two_idx {
        let (Some(a), Some(b)) = (
            env.resolve_u32_atom(args[1], Some(&root_s), u32_locals),
            env.resolve_u32_atom(args[2], Some(&root_s), u32_locals),
        ) else {
            return false;
        };
        if a == IndexAtom::Const(0)
            && b == IndexAtom::Const(0)
            && jsast::is_droppable(args[0])
            && jsast::is_droppable(args[1])
            && jsast::is_droppable(args[2])
        {
            Some(jsast::string(""))
        } else if a == IndexAtom::Const(0)
            && b == IndexAtom::StrLen(root_s.clone())
            && jsast::is_droppable(args[1])
            && jsast::is_droppable(args[2])
        {
            Some(args[0].clone())
        } else if env.is_valid_boundary_atom(known_ascii, &root_s, &a)
            && env.is_valid_boundary_atom(known_ascii, &root_s, &b)
            && env.is_le_atoms(&root_s, &a, &b)
        {
            Some(emit_unchecked_slice(
                use_bstr_slice,
                args[0].clone(),
                args[1].clone(),
                Some(args[2].clone()),
            ))
        } else {
            None
        }
    } else {
        let Some(idx) = env.resolve_u32_atom(args[1], Some(&root_s), u32_locals) else {
            return false;
        };
        if helper == ShimHelper::BstrSubFrom {
            if idx == IndexAtom::Const(0) && jsast::is_droppable(args[1]) {
                Some(args[0].clone())
            } else if env.is_valid_boundary_atom(known_ascii, &root_s, &idx) {
                Some(emit_unchecked_slice(
                    use_bstr_slice,
                    args[0].clone(),
                    args[1].clone(),
                    None,
                ))
            } else {
                None
            }
        } else if idx == IndexAtom::Const(0)
            && jsast::is_droppable(args[0])
            && jsast::is_droppable(args[1])
        {
            Some(jsast::string(""))
        } else if idx == IndexAtom::StrLen(root_s.clone()) && jsast::is_droppable(args[1]) {
            Some(args[0].clone())
        } else if env.is_valid_boundary_atom(known_ascii, &root_s, &idx) {
            Some(emit_unchecked_slice(
                use_bstr_slice,
                args[0].clone(),
                jsast::num(0),
                Some(args[1].clone()),
            ))
        } else {
            None
        }
    };
    if let Some(new_expr) = replacement {
        *expr = new_expr;
        true
    } else {
        false
    }
}

fn collect_candidate_strs_stmts(stmts: &[Stmt], env: &SubEnv, out: &mut BTreeSet<String>) {
    struct Collector<'a> {
        env: &'a SubEnv,
        out: &'a mut BTreeSet<String>,
    }
    impl Visit for Collector<'_> {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            if !matches!(stmt, Stmt::FunctionDecl { .. }) {
                walk_stmt(self, stmt);
            }
        }
        fn visit_expr(&mut self, e: &Expr) {
            if matches!(e, Expr::Arrow(_, _)) {
                return;
            }
            let str_arg = match e {
                Expr::Member(obj, prop) if prop == "length" => Some(obj.as_ref()),
                Expr::Call(callee, args) => match callee.as_ref() {
                    Expr::Member(obj, m) if m == "charCodeAt" => Some(obj.as_ref()),
                    _ if matches!(
                        rt_shim_member(callee),
                        Some(ShimHelper::BstrSub | ShimHelper::BstrSubFrom | ShimHelper::BstrSubTo)
                    ) =>
                    {
                        args.first().and_then(jsast::ArgOrElem::as_value)
                    }
                    _ => None,
                },
                _ => None,
            };
            if let Some(root_s) = str_arg.and_then(|s| self.env.resolve_str(s)) {
                self.out.insert(root_s);
            }
            walk_expr(self, e);
        }
    }
    Collector { env, out }.visit_stmts(stmts);
}

struct ExprWalk<'a, 'b, 'c> {
    w: &'a SubWalker<'b>,
    env: &'a mut SubEnv,
    mode: &'a mut WalkMode<'c>,
}

impl VisitMut for ExprWalk<'_, '_, '_> {
    fn visit_expr_mut(&mut self, expr: &mut Expr) {
        match expr {
            Expr::Assign(lhs, rhs) => {
                self.visit_expr_mut(rhs);
                if let jsast::AssignTarget::Ident(n) = lhs {
                    update_env_for_assign(
                        self.env,
                        n,
                        rhs,
                        self.w.u32_locals,
                        self.w.known_ascii,
                        self.mode,
                    );
                } else {
                    self.visit_assign_target_mut(lhs);
                    if let jsast::AssignTarget::Member(obj, _) = lhs {
                        if let Expr::Ident(n) = obj.as_ref() {
                            self.env.range_fields.retain(|(o, _), _| o != n);
                        }
                    }
                }
                return;
            }
            Expr::CompoundAssign(_, lhs, rhs) => {
                self.visit_expr_mut(rhs);
                self.visit_assign_target_mut(lhs);
                if let jsast::AssignTarget::Ident(n) = lhs {
                    if let WalkMode::VerifyInv(inv) = self.mode {
                        inv.retain(|(_, v)| v != n);
                    }
                    self.env.kill_var(n);
                }
                return;
            }
            Expr::Binary(BinOp::And, l, r) => {
                self.visit_expr_mut(l);
                let mut r_env = self.env.clone();
                apply_guard(&mut r_env, l, true, self.w.u32_locals);
                self.w.walk_expr(r, &mut r_env, self.mode);
                return;
            }
            Expr::Cond(c, t, f) => {
                self.visit_expr_mut(c);
                let mut t_env = self.env.clone();
                apply_guard(&mut t_env, c, true, self.w.u32_locals);
                self.w.walk_expr(t, &mut t_env, self.mode);
                let mut f_env = self.env.clone();
                apply_guard(&mut f_env, c, false, self.w.u32_locals);
                self.w.walk_expr(f, &mut f_env, self.mode);
                *self.env = SubEnv::intersect(&t_env, &f_env);
                return;
            }
            Expr::Arrow(_, _) => return,
            _ => walk_expr_mut(self, expr),
        }
        if let WalkMode::Rewrite(changed) = self.mode {
            **changed |= try_rewrite_bstr_sub_call(
                expr,
                self.env,
                self.w.u32_locals,
                self.w.known_ascii,
                self.w.use_bstr_slice,
            );
        }
    }
}

struct SubWalker<'a> {
    u32_locals: &'a BTreeSet<String>,
    known_ascii: &'a BTreeSet<String>,
    captured: &'a BTreeSet<String>,
    use_bstr_slice: bool,
}

impl SubWalker<'_> {
    fn walk_expr(&self, expr: &mut Expr, env: &mut SubEnv, mode: &mut WalkMode<'_>) {
        ExprWalk { w: self, env, mode }.visit_expr_mut(expr);
    }

    fn seed_loop_invariants(
        &self,
        loop_body: &[Stmt],
        env: &SubEnv,
        modified: &BTreeSet<String>,
    ) -> BTreeSet<(String, String)> {
        let mut inv: BTreeSet<(String, String)> = BTreeSet::new();
        for (s, atom) in &env.valid_boundary {
            if let IndexAtom::Var(v) = atom {
                if !modified.contains(s)
                    && !self.captured.contains(s)
                    && !self.captured.contains(v)
                    && modified.contains(v)
                {
                    inv.insert((s.clone(), v.clone()));
                }
            }
        }
        let mut candidate_strs: BTreeSet<String> = self.known_ascii.clone();
        candidate_strs.extend(env.str_alias.values().cloned());
        candidate_strs.extend(env.idx_alias.values().filter_map(|a| match a {
            IndexAtom::StrLen(s) => Some(s.clone()),
            _ => None,
        }));
        candidate_strs.extend(env.valid_boundary.iter().map(|(s, _)| s.clone()));
        collect_candidate_strs_stmts(loop_body, env, &mut candidate_strs);
        for (v, atom) in &env.idx_alias {
            if *atom == IndexAtom::Const(0) && modified.contains(v) && !self.captured.contains(v) {
                for s in &candidate_strs {
                    if !modified.contains(s) && !self.captured.contains(s) {
                        inv.insert((s.clone(), v.clone()));
                    }
                }
            }
        }
        inv
    }

    fn walk_loop(
        &self,
        test: Option<&mut Expr>,
        loop_body: &mut [Stmt],
        env: &mut SubEnv,
        active_inv: &BTreeSet<(String, String)>,
        mode: &mut WalkMode<'_>,
    ) {
        let mut modified = BTreeSet::new();
        collect_assigned_vars_stmts(loop_body, &mut modified);
        let mut inv = self.seed_loop_invariants(loop_body, env, &modified);

        for _ in 0..4 {
            let prev_len = inv.len();
            let mut check_env = env.clone();
            for v in &modified {
                check_env.kill_var(v);
            }
            let mut merged_inv = active_inv.clone();
            for (s, v) in &inv {
                if !modified.contains(s) {
                    merged_inv.insert((s.clone(), v.clone()));
                    check_env.record_valid_var_boundary(s, v);
                }
            }
            if let Some(t) = test.as_deref() {
                apply_guard(&mut check_env, t, true, self.u32_locals);
            }
            let mut verify = WalkMode::VerifyInv(&mut inv);
            self.walk_stmts(loop_body, &mut check_env, &merged_inv, &mut verify);
            if inv.len() == prev_len {
                break;
            }
        }

        if let WalkMode::VerifyInv(outer) = mode {
            outer.retain(|(s, v)| !modified.contains(v) || inv.contains(&(s.clone(), v.clone())));
        }

        let mut loop_env = env.clone();
        loop_env.kill_vars_and_restore(&modified, &inv);
        let mut merged_inv = active_inv.clone();
        merged_inv.extend(inv.iter().cloned());

        let mut body_env = if let Some(t) = test {
            self.walk_expr(t, &mut loop_env, mode);
            let mut b = loop_env.clone();
            apply_guard(&mut b, t, true, self.u32_locals);
            b
        } else {
            loop_env.clone()
        };
        self.walk_stmts(loop_body, &mut body_env, &merged_inv, mode);
        *env = loop_env;
    }

    fn walk_if(
        &self,
        test: &mut Expr,
        then_b: &mut [Stmt],
        else_b: Option<&mut [Stmt]>,
        env: &mut SubEnv,
        active_inv: &BTreeSet<(String, String)>,
        mode: &mut WalkMode<'_>,
    ) {
        self.walk_expr(test, env, mode);
        let mut then_env = env.clone();
        apply_guard(&mut then_env, test, true, self.u32_locals);
        self.walk_stmts(then_b, &mut then_env, active_inv, mode);
        let mut else_env = env.clone();
        apply_guard(&mut else_env, test, false, self.u32_locals);
        let else_exits = else_b.is_some_and(|else_stmts| {
            self.walk_stmts(else_stmts, &mut else_env, active_inv, mode);
            stmts_definitely_exit(else_stmts)
        });
        let then_exits = stmts_definitely_exit(then_b);
        *env = match (then_exits, else_exits) {
            (true, false) => else_env,
            (false, true) => then_env,
            _ => SubEnv::intersect(&then_env, &else_env),
        };
    }

    fn walk_switch(
        &self,
        disc: &mut Expr,
        cases: &mut [SwitchCase],
        env: &mut SubEnv,
        active_inv: &BTreeSet<(String, String)>,
        mode: &mut WalkMode<'_>,
    ) {
        self.walk_expr(disc, env, mode);
        let mut modified = BTreeSet::new();
        for c in cases.iter() {
            collect_assigned_vars_stmts(c.body(), &mut modified);
        }
        for c in cases {
            for t in c.tests_mut() {
                self.walk_expr(t, env, mode);
            }
            let mut case_env = env.clone();
            self.walk_stmts(c.body_mut(), &mut case_env, active_inv, mode);
        }
        env.kill_vars_and_restore(&modified, active_inv);
    }

    fn walk_labeled(
        &self,
        label: &str,
        inner: &mut Stmt,
        env: &mut SubEnv,
        active_inv: &BTreeSet<(String, String)>,
        mode: &mut WalkMode<'_>,
    ) {
        if matches!(inner, Stmt::LoopForever(..) | Stmt::While(..)) {
            self.walk_stmts(std::slice::from_mut(inner), env, active_inv, mode);
            return;
        }
        let pre = env.clone();
        let has_break = any_local_stmt(
            std::slice::from_ref(&*inner),
            |s| matches!(s, Stmt::Break(Some(l)) if l == label),
        );
        let mut modified = BTreeSet::new();
        if has_break {
            collect_assigned_vars_stmts(std::slice::from_ref(&*inner), &mut modified);
        }
        self.walk_stmts(std::slice::from_mut(inner), env, active_inv, mode);
        if has_break {
            let mut safe_pre = pre;
            safe_pre.kill_vars_and_restore(&modified, active_inv);
            *env = SubEnv::intersect(env, &safe_pre);
        }
    }

    fn walk_try_catch(
        &self,
        try_body: &mut [Stmt],
        binding: &str,
        handler: &mut [Stmt],
        env: &mut SubEnv,
        active_inv: &BTreeSet<(String, String)>,
        mode: &mut WalkMode<'_>,
    ) {
        let mut try_env = env.clone();
        let mut modified = BTreeSet::new();
        collect_assigned_vars_stmts(try_body, &mut modified);
        modified.insert(binding.to_owned());
        self.walk_stmts(try_body, &mut try_env, active_inv, mode);
        let mut handler_env = env.clone();
        handler_env.kill_vars_and_restore(&modified, active_inv);
        self.walk_stmts(handler, &mut handler_env, active_inv, mode);
        *env = if stmts_definitely_exit(handler) {
            try_env
        } else {
            SubEnv::intersect(&try_env, &handler_env)
        };
    }

    fn walk_stmts(
        &self,
        stmts: &mut [Stmt],
        env: &mut SubEnv,
        active_inv: &BTreeSet<(String, String)>,
        mode: &mut WalkMode<'_>,
    ) {
        for stmt in stmts {
            match stmt {
                Stmt::Let(n, Some(init)) | Stmt::Const(n, init) => {
                    self.walk_expr(init, env, mode);
                    update_env_for_assign(env, n, init, self.u32_locals, self.known_ascii, mode);
                }
                Stmt::Lets(decls) => {
                    for (n, init) in decls {
                        if let Some(init) = init {
                            self.walk_expr(init, env, mode);
                            update_env_for_assign(
                                env,
                                n,
                                init,
                                self.u32_locals,
                                self.known_ascii,
                                mode,
                            );
                        }
                    }
                }
                Stmt::ExprStmt(e) | Stmt::Throw(e) | Stmt::Return(Some(e)) => {
                    self.walk_expr(e, env, mode);
                }
                Stmt::If(test, then_b, else_b) => {
                    self.walk_if(test, then_b, else_b.as_deref_mut(), env, active_inv, mode);
                }
                Stmt::Switch(disc, cases) => {
                    self.walk_switch(disc, cases, env, active_inv, mode);
                }
                Stmt::Block(b) => self.walk_stmts(b, env, active_inv, mode),
                Stmt::Labeled(label, inner) => {
                    self.walk_labeled(label, inner, env, active_inv, mode);
                }
                Stmt::LoopForever(loop_body) => {
                    self.walk_loop(None, loop_body, env, active_inv, mode);
                }
                Stmt::While(test, loop_body) => {
                    self.walk_loop(Some(test), loop_body, env, active_inv, mode);
                }
                Stmt::TryCatch {
                    body: try_body,
                    binding,
                    handler,
                } => {
                    self.walk_try_catch(try_body, binding, handler, env, active_inv, mode);
                }
                _ => {}
            }
        }
    }
}

fn body_contains_bstr_bytes(body: &[Stmt]) -> bool {
    any_local_expr_in_stmts(
        body,
        |e| matches!(e, Expr::Call(callee, _) if rt_shim_member(callee) == Some(ShimHelper::BstrBytes)),
    )
}

#[derive(Clone, Debug, PartialEq)]
struct ProvenBstrSlice {
    parent_str: String,
    start: Expr,
    end: Option<Expr>,
}

impl ProvenBstrSlice {
    fn mentions_ident(&self, var: &str) -> bool {
        self.parent_str == var
            || matches!(&self.start, Expr::Ident(n) if n == var)
            || matches!(&self.end, Some(Expr::Ident(n)) if n == var)
    }
}

#[derive(Clone, Default)]
struct BstrBytesSliceEnv {
    /// `str_local -> bstr_bytes_local` for dominating `let bv = __rt.bstr_bytes(s)` bindings.
    str_to_bv: BTreeMap<String, String>,
    /// `sub_local -> ProvenBstrSlice` for dominating `let sub = __rt.bstr_slice(s, start[, end])`.
    sub_slices: BTreeMap<String, ProvenBstrSlice>,
}

impl BstrBytesSliceEnv {
    fn kill_var(&mut self, var: &str) {
        self.str_to_bv.retain(|s, bv| s != var && bv != var);
        self.sub_slices
            .retain(|sub, info| sub != var && !info.mentions_ident(var));
    }

    fn intersect(a: &Self, b: &Self) -> Self {
        Self {
            str_to_bv: intersect_map(&a.str_to_bv, &b.str_to_bv),
            sub_slices: a
                .sub_slices
                .iter()
                .filter(|(k, v)| b.sub_slices.get(*k) == Some(*v))
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect(),
        }
    }

    fn build_slice_view(&self, info: &ProvenBstrSlice) -> Option<Expr> {
        let bv_name = self.str_to_bv.get(&info.parent_str)?;
        let bv = jsast::id(bv_name.clone());
        let base_buf = mires_jsast::ptr::slot_buf(bv.clone());
        let base_off = mires_jsast::ptr::slot_off(bv.clone());
        let base_len = mires_jsast::ptr::slot_len(bv);
        let off = if is_zero_num(&info.start) {
            base_off
        } else {
            jsast::binary(BinOp::Add, base_off, info.start.clone())
        };
        let len = match &info.end {
            Some(end) if is_zero_num(&info.start) => end.clone(),
            Some(end) => jsast::binary(BinOp::Sub, end.clone(), info.start.clone()),
            None if is_zero_num(&info.start) => base_len,
            None => jsast::binary(BinOp::Sub, base_len, info.start.clone()),
        };
        Some(mires_jsast::ptr::fat_slice(base_buf, off, len))
    }
}

fn match_proven_bstr_slice(expr: &Expr, captured: &BTreeSet<String>) -> Option<ProvenBstrSlice> {
    let (ShimHelper::BstrSlice, args) = rt_shim_call(expr)? else {
        return None;
    };
    let (s, start, end) = match args {
        [jsast::ArgOrElem::Value(Expr::Ident(s)), jsast::ArgOrElem::Value(start)] => {
            (s, start, None)
        }
        [jsast::ArgOrElem::Value(Expr::Ident(s)), jsast::ArgOrElem::Value(start), jsast::ArgOrElem::Value(end)] => {
            (s, start, Some(end))
        }
        _ => return None,
    };
    if captured.contains(s)
        || !is_simple_atom(start)
        || matches!(start, Expr::Ident(n) if captured.contains(n))
        || end.is_some_and(|e| {
            !is_simple_atom(e) || matches!(e, Expr::Ident(n) if captured.contains(n))
        })
    {
        return None;
    }
    Some(ProvenBstrSlice {
        parent_str: s.clone(),
        start: start.clone(),
        end: end.cloned(),
    })
}

fn update_bstr_bytes_env_for_assign(
    env: &mut BstrBytesSliceEnv,
    lhs: &str,
    rhs: &Expr,
    captured: &BTreeSet<String>,
) {
    env.kill_var(lhs);
    if captured.contains(lhs) {
        return;
    }
    if let Some((ShimHelper::BstrBytes, [jsast::ArgOrElem::Value(Expr::Ident(s))])) =
        rt_shim_call(rhs)
    {
        if !captured.contains(s) && s != lhs {
            env.str_to_bv.insert(s.clone(), lhs.to_owned());
        }
        return;
    }
    if let Some(info) = match_proven_bstr_slice(rhs, captured) {
        if !info.mentions_ident(lhs) {
            env.sub_slices.insert(lhs.to_owned(), info);
        }
    }
}

fn fold_bstr_bytes_in_expr(
    expr: &mut Expr,
    env: &mut BstrBytesSliceEnv,
    captured: &BTreeSet<String>,
    changed: &mut bool,
) {
    struct Folder<'a> {
        env: &'a mut BstrBytesSliceEnv,
        captured: &'a BTreeSet<String>,
        changed: &'a mut bool,
    }
    impl VisitMut for Folder<'_> {
        fn visit_expr_mut(&mut self, expr: &mut Expr) {
            match expr {
                Expr::Assign(lhs, rhs) => {
                    self.visit_expr_mut(rhs);
                    if let jsast::AssignTarget::Ident(n) = lhs {
                        update_bstr_bytes_env_for_assign(self.env, n, rhs, self.captured);
                    } else {
                        self.visit_assign_target_mut(lhs);
                        if let jsast::AssignTarget::Member(obj, _) = lhs {
                            if let Expr::Ident(n) = obj.as_ref() {
                                self.env.kill_var(n);
                            }
                        }
                    }
                    return;
                }
                Expr::CompoundAssign(_, lhs, rhs) => {
                    self.visit_expr_mut(rhs);
                    self.visit_assign_target_mut(lhs);
                    if let jsast::AssignTarget::Ident(n) = lhs {
                        self.env.kill_var(n);
                    }
                    return;
                }
                Expr::Arrow(_, _) => return,
                _ => walk_expr_mut(self, expr),
            }
            if let Some((ShimHelper::BstrBytes, [jsast::ArgOrElem::Value(arg)])) =
                rt_shim_call(expr)
            {
                let view = match arg {
                    Expr::Ident(sub) => self
                        .env
                        .sub_slices
                        .get(sub)
                        .and_then(|info| self.env.build_slice_view(info)),
                    other => match_proven_bstr_slice(other, self.captured)
                        .and_then(|info| self.env.build_slice_view(&info)),
                };
                if let Some(view) = view {
                    *expr = view;
                    *self.changed = true;
                }
            }
        }
    }
    Folder {
        env,
        captured,
        changed,
    }
    .visit_expr_mut(expr);
}

fn fold_bstr_bytes_in_stmts(
    stmts: &mut [Stmt],
    env: &mut BstrBytesSliceEnv,
    captured: &BTreeSet<String>,
    changed: &mut bool,
) {
    for stmt in stmts {
        match stmt {
            Stmt::Let(n, Some(init)) | Stmt::Const(n, init) => {
                fold_bstr_bytes_in_expr(init, env, captured, changed);
                update_bstr_bytes_env_for_assign(env, n, init, captured);
            }
            Stmt::Lets(decls) => {
                for (n, init) in decls {
                    if let Some(init) = init {
                        fold_bstr_bytes_in_expr(init, env, captured, changed);
                        update_bstr_bytes_env_for_assign(env, n, init, captured);
                    }
                }
            }
            Stmt::ExprStmt(e) | Stmt::Throw(e) | Stmt::Return(Some(e)) => {
                fold_bstr_bytes_in_expr(e, env, captured, changed);
            }
            Stmt::If(test, then_b, else_b) => {
                fold_bstr_bytes_in_expr(test, env, captured, changed);
                let mut then_env = env.clone();
                fold_bstr_bytes_in_stmts(then_b, &mut then_env, captured, changed);
                let mut else_env = env.clone();
                let else_exits = else_b.as_deref_mut().is_some_and(|eb| {
                    fold_bstr_bytes_in_stmts(eb, &mut else_env, captured, changed);
                    stmts_definitely_exit(eb)
                });
                let then_exits = stmts_definitely_exit(then_b);
                *env = match (then_exits, else_exits) {
                    (true, false) => else_env,
                    (false, true) => then_env,
                    _ => BstrBytesSliceEnv::intersect(&then_env, &else_env),
                };
            }
            Stmt::Switch(disc, cases) => {
                fold_bstr_bytes_in_expr(disc, env, captured, changed);
                let mut modified = BTreeSet::new();
                for c in cases.iter() {
                    collect_assigned_vars_stmts(c.body(), &mut modified);
                }
                for c in cases {
                    for t in c.tests_mut() {
                        fold_bstr_bytes_in_expr(t, env, captured, changed);
                    }
                    let mut case_env = env.clone();
                    fold_bstr_bytes_in_stmts(c.body_mut(), &mut case_env, captured, changed);
                }
                for v in &modified {
                    env.kill_var(v);
                }
            }
            Stmt::Block(b) => fold_bstr_bytes_in_stmts(b, env, captured, changed),
            Stmt::Labeled(_, inner) => {
                let mut modified = BTreeSet::new();
                collect_assigned_vars_stmts(std::slice::from_ref(&*inner), &mut modified);
                for v in &modified {
                    env.kill_var(v);
                }
                fold_bstr_bytes_in_stmts(std::slice::from_mut(inner), env, captured, changed);
            }
            Stmt::LoopForever(loop_body) => {
                let mut modified = BTreeSet::new();
                collect_assigned_vars_stmts(loop_body, &mut modified);
                for v in &modified {
                    env.kill_var(v);
                }
                let mut body_env = env.clone();
                fold_bstr_bytes_in_stmts(loop_body, &mut body_env, captured, changed);
            }
            Stmt::While(test, loop_body) => {
                let mut modified = BTreeSet::new();
                collect_assigned_vars_stmts(loop_body, &mut modified);
                for v in &modified {
                    env.kill_var(v);
                }
                fold_bstr_bytes_in_expr(test, env, captured, changed);
                let mut body_env = env.clone();
                fold_bstr_bytes_in_stmts(loop_body, &mut body_env, captured, changed);
            }
            Stmt::TryCatch {
                body: try_body,
                binding,
                handler,
            } => {
                let mut modified = BTreeSet::new();
                collect_assigned_vars_stmts(try_body, &mut modified);
                modified.insert(binding.clone());
                let mut try_env = env.clone();
                fold_bstr_bytes_in_stmts(try_body, &mut try_env, captured, changed);
                let mut handler_env = env.clone();
                for v in &modified {
                    handler_env.kill_var(v);
                }
                fold_bstr_bytes_in_stmts(handler, &mut handler_env, captured, changed);
                *env = if stmts_definitely_exit(handler) {
                    try_env
                } else {
                    BstrBytesSliceEnv::intersect(&try_env, &handler_env)
                };
            }
            _ => {}
        }
    }
}

/// Rewrites `__rt.bstr_sub` / `__rt.bstr_sub_from` / `__rt.bstr_sub_to` calls to direct
/// `s.slice(...)` (or `__rt.bstr_slice(s, ...)` when the function also calls `__rt.bstr_bytes`,
/// plus `s` / `""`) whenever BOTH bounds (`0 <= start <= end <= s.length`) AND UTF-8 char
/// boundaries at `start`/`end` are statically proven from dominating guards, `KnownAscii`
/// provenance, or loop-invariant boundary induction. When `__rt.bstr_bytes` is present in the
/// same function, also folds `__rt.bstr_bytes(__rt.bstr_slice(s, a, b))` over a dominating
/// `__rt.bstr_bytes(s)` directly into `{ $b, $o, $l }` without re-materializing bytes.
pub(super) fn elide_proven_bstr_sub_in(
    body: &mut [Stmt],
    scope: &FnScope,
    known_ascii: &BTreeSet<String>,
) -> bool {
    let has_bstr_bytes = body_contains_bstr_bytes(body);
    let u32_locals = collect_u32_locals(body, scope);
    let mut env = SubEnv::default();
    let empty_inv = BTreeSet::new();
    let mut changed = false;
    let mut mode = WalkMode::Rewrite(&mut changed);
    SubWalker {
        u32_locals: &u32_locals,
        known_ascii,
        captured: &scope.captured,
        use_bstr_slice: has_bstr_bytes,
    }
    .walk_stmts(body, &mut env, &empty_inv, &mut mode);
    if has_bstr_bytes {
        let mut bv_env = BstrBytesSliceEnv::default();
        fold_bstr_bytes_in_stmts(body, &mut bv_env, &scope.captured, &mut changed);
    }
    changed
}

#[cfg(test)]
pub(in crate::lower::bstr) fn elide_proven_bstr_sub(
    body: &mut [Stmt],
    known_ascii: &BTreeSet<String>,
) {
    let scope = FnScope::scan(&[], body);
    let _ = elide_proven_bstr_sub_in(body, &scope, known_ascii);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn call_rt(helper: ShimHelper, args: Vec<Expr>) -> Expr {
        jsast::call(rt_member_expr(helper), args)
    }

    #[test]
    fn emits_bstr_slice_and_folds_same_fn_bstr_bytes_of_slice() {
        let mut ascii = BTreeSet::new();
        ascii.insert("s".to_owned());
        // `let a = 1; let b = 4; if (a <= s.length && b <= s.length && a <= b) {
        //    let bv = __rt.bstr_bytes(s); let sub = __rt.bstr_sub(s, a, b, 0);
        //    return __rt.bstr_bytes(sub); }`
        let guard = jsast::binary(
            BinOp::And,
            jsast::binary(
                BinOp::And,
                jsast::binary(
                    BinOp::Le,
                    jsast::id("a"),
                    jsast::member(jsast::id("s"), "length"),
                ),
                jsast::binary(
                    BinOp::Le,
                    jsast::id("b"),
                    jsast::member(jsast::id("s"), "length"),
                ),
            ),
            jsast::binary(BinOp::Le, jsast::id("a"), jsast::id("b")),
        );
        let mut body = vec![
            Stmt::Let("a".to_owned(), Some(jsast::num(1))),
            Stmt::Let("b".to_owned(), Some(jsast::num(4))),
            Stmt::If(
                guard,
                vec![
                    Stmt::Let(
                        "bv".to_owned(),
                        Some(call_rt(ShimHelper::BstrBytes, vec![jsast::id("s")])),
                    ),
                    Stmt::Let(
                        "sub".to_owned(),
                        Some(call_rt(
                            ShimHelper::BstrSub,
                            vec![
                                jsast::id("s"),
                                jsast::id("a"),
                                jsast::id("b"),
                                jsast::num(0),
                            ],
                        )),
                    ),
                    Stmt::Return(Some(call_rt(ShimHelper::BstrBytes, vec![jsast::id("sub")]))),
                ],
                None,
            ),
        ];
        let scope = FnScope::scan(&["s".to_owned()], &body);
        elide_proven_bstr_sub_in(&mut body, &scope, &ascii);
        let js = jsast::program_to_string(&body);
        assert!(
            js.contains("__rt.bstr_slice(s, a, b)"),
            "function with bstr_bytes must emit __rt.bstr_slice:\n{js}"
        );
        assert!(
            js.contains("{ $b: bv.$b, $o: bv.$o + a, $l: b - a }"),
            "same-fn bstr_bytes(sub) must fold to offset view over dominating bv:\n{js}"
        );
        assert_eq!(
            js.matches("__rt.bstr_bytes(").count(),
            1,
            "second bstr_bytes must be eliminated:\n{js}"
        );
    }
}
