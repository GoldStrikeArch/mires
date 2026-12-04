//! Intra-function `(lo, hi)` Int32 scalarization for non-escaping constant-indexed `BigInt` arrays.
//!
//! When a function allocates or receives a local `[u64; N]` / `[i64; N]` array (such as SHA-512's
//! 16-element message schedule `w: [u64; 16]`) whose every element access is a constant index
//! `0 <= K < 32` strictly via 64-bit `BigInt` pack writes (`BigInt(hi) << 32n | BigInt(lo)`) and
//! `Number(BigInt.asIntN(32, ...))` unpack reads (directly or through single-write temps), this
//! pass scalarizes each accessed slot `K` into normalized signed-`Int32` register pairs
//! `(arr$K$lo, arr$K$hi)`.
//!
//! This eliminates hundreds of `BigInt` heap allocations and `BigInt.asIntN` calls per block
//! while shrinking both raw and compressed bundle size (benefiting `release-size` and
//! `release-speed` alike).

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use rcgjs_object::jsast::{self, BinOp, Expr, Stmt, UnOp, Visit, VisitMut};

use super::super::ast_util::{
    alloc_fresh_local, count_ident_reads_expr, count_ident_reads_stmts, exact_u32,
    expr_mentions_ident, math_member, FunctionSafetyScan,
};
use super::fold::is_already_i32_expr;

/// Maximum constant index (`0..MAX_SCALAR_SLOTS`) eligible for `(lo, hi)` slot scalarization.
const MAX_SCALAR_SLOTS: usize = 32;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum UnpackPart {
    Lo,
    Hi,
}

fn is_bigint_32(expr: &Expr) -> bool {
    match expr {
        Expr::BigInt(d) => d == "32",
        Expr::Call(c, args) => {
            matches!(c.as_ref(), Expr::Ident(n) if n == "BigInt")
                && args.len() == 1
                && (matches!(&args[0], Expr::Str(s) if s == "32")
                    || matches!(&args[0], Expr::Num(n) if *n == 32.0))
        }
        _ => false,
    }
}

fn extract_bigint_call_arg(expr: &Expr) -> Option<&Expr> {
    let Expr::Call(c, args) = expr else {
        return None;
    };
    if matches!(c.as_ref(), Expr::Ident(n) if n == "BigInt") && args.len() == 1 {
        Some(&args[0])
    } else {
        None
    }
}

fn parse_bigint_const(expr: &Expr) -> Option<(i32, i32)> {
    fn parse_i128(e: &Expr) -> Option<i128> {
        match e {
            Expr::BigInt(s) => s.parse::<i128>().ok(),
            Expr::Unary(UnOp::Neg, inner) => parse_i128(inner)?.checked_neg(),
            Expr::Call(c, args)
                if matches!(c.as_ref(), Expr::Ident(n) if n == "BigInt") && args.len() == 1 =>
            {
                match &args[0] {
                    Expr::Str(s) => s.parse::<i128>().ok(),
                    Expr::Num(n) if n.is_finite() && n.fract() == 0.0 => {
                        if *n >= (i64::MIN as f64) && *n <= (u64::MAX as f64) {
                            Some(*n as i128)
                        } else {
                            None
                        }
                    }
                    _ => None,
                }
            }
            _ => None,
        }
    }
    let val = parse_i128(expr)?;
    if (i64::MIN as i128..=u64::MAX as i128).contains(&val) {
        Some((val as i32, (val >> 32) as i32))
    } else {
        None
    }
}

fn is_unsigned_32_expr(expr: &Expr) -> bool {
    match expr {
        Expr::Binary(BinOp::UShr, _, r) => matches!(r.as_ref(), Expr::Num(n) if *n == 0.0),
        Expr::Num(n) => n.is_finite() && n.fract() == 0.0 && *n >= 0.0 && *n <= (u32::MAX as f64),
        Expr::RawNum(s) => s
            .strip_prefix("0x")
            .or_else(|| s.strip_prefix("0X"))
            .map_or_else(
                || s.parse::<u32>().is_ok(),
                |hex| u32::from_str_radix(hex, 16).is_ok(),
            ),
        _ => false,
    }
}

fn is_32bit_int_expr(expr: &Expr) -> bool {
    is_unsigned_32_expr(expr) || is_already_i32_expr(expr)
}

/// Returns `true` iff `expr` is side-effect-free (no assignments, no `new`, no arbitrary calls),
/// allowing pure `Number(BigInt.asIntN(32, ...))` unpack calls and pure `Math.*` calls.
fn is_safe_pack_expr(expr: &Expr) -> bool {
    if let Some((_, inner)) = match_unpack_bigint_part(expr) {
        return is_safe_pack_expr(inner);
    }
    match expr {
        Expr::Num(_)
        | Expr::RawNum(_)
        | Expr::BigInt(_)
        | Expr::Str(_)
        | Expr::Bool(_)
        | Expr::Undefined
        | Expr::Null
        | Expr::Ident(_) => true,
        Expr::Member(obj, _) => is_safe_pack_expr(obj),
        Expr::Index(obj, idx) => is_safe_pack_expr(obj) && is_safe_pack_expr(idx),
        Expr::Unary(_, inner) => is_safe_pack_expr(inner),
        Expr::Binary(_, l, r) => is_safe_pack_expr(l) && is_safe_pack_expr(r),
        Expr::Cond(t, c, a) => is_safe_pack_expr(t) && is_safe_pack_expr(c) && is_safe_pack_expr(a),
        Expr::Call(callee, args) => {
            matches!(math_member(callee), Some("imul" | "clz32"))
                && args.iter().all(is_safe_pack_expr)
        }
        _ => false,
    }
}

fn check_pack_pair<'a>(shifted: &'a Expr, low: &'a Expr) -> Option<(&'a Expr, &'a Expr)> {
    let Expr::Binary(BinOp::Shl, hi_call, shift) = shifted else {
        return None;
    };
    if !is_bigint_32(shift) {
        return None;
    }
    let hi_arg = extract_bigint_call_arg(hi_call)?;
    let lo_arg = extract_bigint_call_arg(low)?;
    if is_unsigned_32_expr(lo_arg)
        && is_32bit_int_expr(hi_arg)
        && is_safe_pack_expr(lo_arg)
        && is_safe_pack_expr(hi_arg)
    {
        Some((lo_arg, hi_arg))
    } else {
        None
    }
}

fn extract_pack_bigint(expr: &Expr) -> Option<(&Expr, &Expr)> {
    let Expr::Binary(BinOp::BitOr, lhs, rhs) = expr else {
        return None;
    };
    check_pack_pair(lhs, rhs).or_else(|| check_pack_pair(rhs, lhs))
}

fn match_unpack_bigint_part(expr: &Expr) -> Option<(UnpackPart, &Expr)> {
    let inner = match expr {
        Expr::Binary(BinOp::BitOr, inner, z) if matches!(z.as_ref(), Expr::Num(n) if *n == 0.0) => {
            inner.as_ref()
        }
        _ => expr,
    };
    let Expr::Call(num_callee, num_args) = inner else {
        return None;
    };
    if !matches!(num_callee.as_ref(), Expr::Ident(n) if n == "Number") || num_args.len() != 1 {
        return None;
    }
    let Expr::Call(as_int_callee, as_int_args) = &num_args[0] else {
        return None;
    };
    let Expr::Member(bi_obj, method) = as_int_callee.as_ref() else {
        return None;
    };
    if !matches!(bi_obj.as_ref(), Expr::Ident(n) if n == "BigInt")
        || method != "asIntN"
        || as_int_args.len() != 2
        || !matches!(&as_int_args[0], Expr::Num(n) if *n == 32.0)
    {
        return None;
    }
    match &as_int_args[1] {
        Expr::Binary(BinOp::Shr, base, shift) if is_bigint_32(shift) => {
            Some((UnpackPart::Hi, base.as_ref()))
        }
        other => Some((UnpackPart::Lo, other)),
    }
}

fn match_const_slot_index(expr: &Expr) -> Option<usize> {
    let idx = exact_u32(expr)? as usize;
    (idx < MAX_SCALAR_SLOTS).then_some(idx)
}

fn to_clean_i32_expr(mut expr: Expr) -> Expr {
    if let Expr::Binary(BinOp::UShr, inner, z) = expr {
        if matches!(z.as_ref(), Expr::Num(n) if *n == 0.0) {
            expr = *inner;
        } else {
            expr = Expr::Binary(BinOp::UShr, inner, z);
        }
    }
    if is_already_i32_expr(&expr) {
        expr
    } else {
        jsast::i32_wrap(expr)
    }
}

fn i32_lit(v: i32) -> Expr {
    jsast::num(f64::from(v))
}

/// Extracts literal `(lo, hi)` element initializers from a pure BigInt array literal `[e0, ...]`
/// or `($t = const_bi, [$t, $t, ...])` repeat literal.
fn extract_literal_bigint_array(rhs: &Expr, rest_body: &[Stmt]) -> Option<Vec<(Expr, Expr)>> {
    let (repeat_name, repeat_pair, elems) = match rhs {
        Expr::Array(elems) => (None, None, elems.as_slice()),
        Expr::Seq(items) if items.len() == 2 => {
            let Expr::Assign(lhs, val) = &items[0] else {
                return None;
            };
            let Expr::Ident(name) = lhs.as_ref() else {
                return None;
            };
            if count_ident_reads_stmts(rest_body, name) > 0 {
                return None;
            }
            let pair = if let Some((lo, hi)) = parse_bigint_const(val) {
                (i32_lit(lo), i32_lit(hi))
            } else if let Some((lo, hi)) = extract_pack_bigint(val) {
                if !is_pure_const_pair(lo, hi) {
                    return None;
                }
                (to_clean_i32_expr(lo.clone()), to_clean_i32_expr(hi.clone()))
            } else {
                return None;
            };
            let Expr::Array(elems) = &items[1] else {
                return None;
            };
            (Some(name.as_str()), Some(pair), elems.as_slice())
        }
        _ => return None,
    };
    if elems.len() > MAX_SCALAR_SLOTS {
        return None;
    }
    let mut out = Vec::with_capacity(elems.len());
    for elem in elems {
        if let (Some(rn), Some(rp), Expr::Ident(id)) = (repeat_name, &repeat_pair, elem) {
            if id == rn {
                out.push(rp.clone());
                continue;
            }
        }
        if let Some((lo, hi)) = parse_bigint_const(elem) {
            out.push((i32_lit(lo), i32_lit(hi)));
        } else if let Some((lo, hi)) = extract_pack_bigint(elem) {
            if !is_pure_const_pair(lo, hi) {
                return None;
            }
            out.push((to_clean_i32_expr(lo.clone()), to_clean_i32_expr(hi.clone())));
        } else {
            return None;
        }
    }
    Some(out)
}

fn is_pure_const_pair(lo: &Expr, hi: &Expr) -> bool {
    fn simple(e: &Expr) -> bool {
        match e {
            Expr::Num(_) | Expr::RawNum(_) => true,
            Expr::Unary(UnOp::Neg | UnOp::BitNot, inner) => simple(inner),
            Expr::Binary(_, l, r) => simple(l) && simple(r),
            _ => false,
        }
    }
    simple(lo) && simple(hi)
}

struct TempInfo {
    arr: String,
    slot: usize,
    need_lo: bool,
    need_hi: bool,
}

#[derive(Default)]
struct ArrayPlan {
    init_stmt_idx: usize,
    is_literal_init: bool,
    literal_elems: Option<Vec<(Expr, Expr)>>,
    /// Slots requiring an eager `arr[k]` unpack right after `arr = init_rhs`.
    eager_unpack_slots: BTreeSet<usize>,
    slot_vars: BTreeMap<usize, (String, String)>,
    /// Single-write temps `tmp = arr[k]` whose reads are strictly BigInt unpacks.
    temps: HashMap<String, TempInfo>,
    /// Temps that can be forwarded directly to `slot_vars[k]` without materializing `tmp$lo/$hi`.
    direct_temps: HashSet<String>,
    /// Temps that must materialize `tmp$lo` / `tmp$hi` because `arr[k]` may be overwritten before read.
    saved_temp_vars: HashMap<String, (Option<String>, Option<String>)>,
}

/// Collects candidate single-write unpack temps across `body`: locals written once as
/// `tmp = arr[K]` (where `arr` is in `cand_arrays`) whose every read is strictly
/// `Number(BigInt.asIntN(32, tmp))` or `Number(BigInt.asIntN(32, tmp >> 32n))`.
fn collect_unpack_temps(
    body: &[Stmt],
    cand_arrays: &HashSet<String>,
    eligible_locals: &HashSet<String>,
) -> HashMap<String, TempInfo> {
    struct Scan<'a> {
        cand_arrays: &'a HashSet<String>,
        eligible_locals: &'a HashSet<String>,
        writes: HashMap<String, usize>,
        load_src: HashMap<String, (String, usize)>,
        bad: HashSet<String>,
        need_lo: HashSet<String>,
        need_hi: HashSet<String>,
    }

    impl Visit for Scan<'_> {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            match stmt {
                Stmt::ExprStmt(Expr::Assign(lhs, rhs)) => {
                    if let Expr::Ident(dst) = lhs.as_ref() {
                        if self.eligible_locals.contains(dst) {
                            *self.writes.entry(dst.clone()).or_default() += 1;
                            if let Expr::Index(arr, idx) = rhs.as_ref() {
                                if let (Expr::Ident(a), Some(slot)) =
                                    (arr.as_ref(), match_const_slot_index(idx))
                                {
                                    if self.cand_arrays.contains(a) && a != dst {
                                        self.load_src.insert(dst.clone(), (a.clone(), slot));
                                        return;
                                    }
                                }
                            }
                            self.bad.insert(dst.clone());
                            self.visit_expr(rhs);
                            return;
                        }
                    }
                    self.visit_expr(lhs);
                    self.visit_expr(rhs);
                }
                Stmt::Let(n, init) => {
                    if let Some(e) = init {
                        if self.eligible_locals.contains(n) {
                            self.bad.insert(n.clone());
                        }
                        self.visit_expr(e);
                    }
                }
                Stmt::Lets(decls) => {
                    for (n, init) in decls {
                        if let Some(e) = init {
                            if self.eligible_locals.contains(n) {
                                self.bad.insert(n.clone());
                            }
                            self.visit_expr(e);
                        }
                    }
                }
                Stmt::Const(n, e) => {
                    self.bad.insert(n.clone());
                    self.visit_expr(e);
                }
                Stmt::TryCatch { binding, .. } => {
                    self.bad.insert(binding.clone());
                    jsast::walk_stmt(self, stmt);
                }
                _ => jsast::walk_stmt(self, stmt),
            }
        }

        fn visit_expr(&mut self, expr: &Expr) {
            if let Some((part, Expr::Ident(id))) = match_unpack_bigint_part(expr) {
                if self.eligible_locals.contains(id) {
                    match part {
                        UnpackPart::Lo => {
                            self.need_lo.insert(id.clone());
                        }
                        UnpackPart::Hi => {
                            self.need_hi.insert(id.clone());
                        }
                    }
                    return;
                }
            }
            match expr {
                Expr::Ident(id) => {
                    if self.eligible_locals.contains(id) {
                        self.bad.insert(id.clone());
                    }
                }
                Expr::Assign(l, r) | Expr::CompoundAssign(_, l, r) => {
                    if let Expr::Ident(id) = l.as_ref() {
                        if self.eligible_locals.contains(id) {
                            *self.writes.entry(id.clone()).or_default() += 1;
                            self.bad.insert(id.clone());
                        }
                    } else {
                        self.visit_expr(l);
                    }
                    self.visit_expr(r);
                }
                _ => jsast::walk_expr(self, expr),
            }
        }
    }

    let mut scan = Scan {
        cand_arrays,
        eligible_locals,
        writes: HashMap::new(),
        load_src: HashMap::new(),
        bad: HashSet::new(),
        need_lo: HashSet::new(),
        need_hi: HashSet::new(),
    };
    scan.visit_stmts(body);

    let mut out = HashMap::new();
    for (tmp, (arr, slot)) in scan.load_src {
        if scan.writes.get(&tmp).copied() == Some(1) && !scan.bad.contains(&tmp) {
            let need_lo = scan.need_lo.contains(&tmp);
            let need_hi = scan.need_hi.contains(&tmp);
            if need_lo || need_hi {
                out.insert(
                    tmp,
                    TempInfo {
                        arr,
                        slot,
                        need_lo,
                        need_hi,
                    },
                );
            }
        }
    }
    out
}

/// Validates every occurrence of every candidate array across `body[init_idx + 1..]`, returning
/// `(used_slots, read_count, write_count)` per surviving candidate array.
fn validate_array_uses(
    body: &[Stmt],
    init_indices: &HashMap<String, usize>,
    temps: &HashMap<String, TempInfo>,
) -> HashMap<String, (BTreeSet<usize>, usize, usize)> {
    struct Validator<'a> {
        cands: &'a HashMap<String, usize>,
        temps: &'a HashMap<String, TempInfo>,
        disqualified: HashSet<String>,
        used_slots: HashMap<String, BTreeSet<usize>>,
        reads: HashMap<String, usize>,
        writes: HashMap<String, usize>,
        active_top_idx: usize,
    }

    impl Validator<'_> {
        fn record_read(&mut self, arr: &str, slot: usize) {
            if self
                .cands
                .get(arr)
                .is_none_or(|&init_idx| self.active_top_idx <= init_idx)
            {
                self.disqualified.insert(arr.to_owned());
                return;
            }
            self.used_slots
                .entry(arr.to_owned())
                .or_default()
                .insert(slot);
            *self.reads.entry(arr.to_owned()).or_default() += 1;
        }

        fn record_write(&mut self, arr: &str, slot: usize) {
            if self
                .cands
                .get(arr)
                .is_none_or(|&init_idx| self.active_top_idx <= init_idx)
            {
                self.disqualified.insert(arr.to_owned());
                return;
            }
            self.used_slots
                .entry(arr.to_owned())
                .or_default()
                .insert(slot);
            *self.writes.entry(arr.to_owned()).or_default() += 1;
        }

        fn check_top_stmt(&mut self, stmt: &Stmt) {
            if let Stmt::ExprStmt(Expr::Assign(lhs, rhs)) = stmt {
                if let Expr::Ident(name) = lhs.as_ref() {
                    if self.cands.get(name).copied() == Some(self.active_top_idx) {
                        self.visit_expr(rhs);
                        return;
                    }
                }
            }
            self.visit_stmt(stmt);
        }
    }

    impl Visit for Validator<'_> {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            if let Stmt::ExprStmt(Expr::Assign(lhs, rhs)) = stmt {
                // Case 1: `tmp = arr[K]` for a validated unpack temp.
                if let Expr::Ident(tmp) = lhs.as_ref() {
                    if let Some(info) = self.temps.get(tmp) {
                        if let Expr::Index(arr, idx) = rhs.as_ref() {
                            if let (Expr::Ident(a), Some(slot)) =
                                (arr.as_ref(), match_const_slot_index(idx))
                            {
                                if a == &info.arr && slot == info.slot {
                                    self.record_read(a, slot);
                                    return;
                                }
                            }
                        }
                    }
                }
                // Case 2: `arr[K] = pack_bigint(lo, hi) | const_bigint`.
                if let Expr::Index(arr, idx) = lhs.as_ref() {
                    if let Expr::Ident(a) = arr.as_ref() {
                        if self.cands.contains_key(a) {
                            if let Some(slot) = match_const_slot_index(idx) {
                                if parse_bigint_const(rhs).is_some()
                                    || extract_pack_bigint(rhs).is_some()
                                {
                                    self.record_write(a, slot);
                                    self.visit_expr(rhs);
                                    return;
                                }
                            }
                            self.disqualified.insert(a.clone());
                            self.visit_expr(rhs);
                            return;
                        }
                    }
                }
                self.visit_expr(lhs);
                self.visit_expr(rhs);
                return;
            }
            jsast::walk_stmt(self, stmt);
        }

        fn visit_expr(&mut self, expr: &Expr) {
            if let Some((_, Expr::Index(arr, idx))) = match_unpack_bigint_part(expr) {
                if let (Expr::Ident(a), Some(slot)) = (arr.as_ref(), match_const_slot_index(idx)) {
                    if self.cands.contains_key(a) {
                        self.record_read(a, slot);
                        return;
                    }
                }
            }
            if let Expr::Ident(id) = expr {
                if self.cands.contains_key(id) {
                    self.disqualified.insert(id.clone());
                }
                return;
            }
            jsast::walk_expr(self, expr);
        }
    }

    let mut v = Validator {
        cands: init_indices,
        temps,
        disqualified: HashSet::new(),
        used_slots: HashMap::new(),
        reads: HashMap::new(),
        writes: HashMap::new(),
        active_top_idx: 0,
    };
    for (idx, st) in body.iter().enumerate() {
        v.active_top_idx = idx;
        v.check_top_stmt(st);
    }

    let mut out = HashMap::new();
    for arr in init_indices.keys() {
        if v.disqualified.contains(arr) {
            continue;
        }
        let Some(slots) = v.used_slots.remove(arr) else {
            continue;
        };
        let r = v.reads.get(arr).copied().unwrap_or(0);
        let w = v.writes.get(arr).copied().unwrap_or(0);
        if !slots.is_empty() && (w > 0 || r > slots.len()) {
            out.insert(arr.clone(), (slots, r, w));
        }
    }
    out
}

/// Checks whether a top-level straight-line statement has no control-flow exit or non-pure call
/// that could prevent subsequent statements in `body[init_idx + 1..]` from running.
fn stmt_is_unconditional_straight_line(stmt: &Stmt) -> bool {
    fn expr_no_arbitrary_call(expr: &Expr) -> bool {
        if let Some((_, inner)) = match_unpack_bigint_part(expr) {
            return expr_no_arbitrary_call(inner);
        }
        if let Some((lo, hi)) = extract_pack_bigint(expr) {
            return expr_no_arbitrary_call(lo) && expr_no_arbitrary_call(hi);
        }
        match expr {
            Expr::Num(_)
            | Expr::RawNum(_)
            | Expr::BigInt(_)
            | Expr::Str(_)
            | Expr::Bool(_)
            | Expr::Undefined
            | Expr::Null
            | Expr::Ident(_) => true,
            Expr::Member(o, _) | Expr::Unary(_, o) => expr_no_arbitrary_call(o),
            Expr::Index(o, i)
            | Expr::Binary(_, o, i)
            | Expr::Assign(o, i)
            | Expr::CompoundAssign(_, o, i) => {
                expr_no_arbitrary_call(o) && expr_no_arbitrary_call(i)
            }
            Expr::Cond(c, t, e) => {
                expr_no_arbitrary_call(c) && expr_no_arbitrary_call(t) && expr_no_arbitrary_call(e)
            }
            Expr::Call(c, args) => {
                matches!(math_member(c), Some("imul" | "clz32"))
                    && args.iter().all(expr_no_arbitrary_call)
            }
            Expr::Array(items) | Expr::Seq(items) => items.iter().all(expr_no_arbitrary_call),
            Expr::Object(entries) => entries.iter().all(|(_, v)| expr_no_arbitrary_call(v)),
            _ => false,
        }
    }
    match stmt {
        Stmt::Comment(_) | Stmt::Loc(_) => true,
        Stmt::ExprStmt(e) => expr_no_arbitrary_call(e),
        _ => false,
    }
}

/// Computes which slots of an opaque-init array `arr` are provably unconditionally read (or
/// unconditionally written before any read) in straight-line code after `init_idx`.
/// Returns `Some(eager_unpack_slots)` iff EVERY slot in `used_slots` is proven safe.
fn prove_opaque_init_slots(
    body: &[Stmt],
    init_idx: usize,
    arr: &str,
    used_slots: &BTreeSet<usize>,
    temps: &HashMap<String, TempInfo>,
) -> Option<BTreeSet<usize>> {
    let mut written_first: BTreeSet<usize> = BTreeSet::new();
    let mut read_uncond: BTreeSet<usize> = BTreeSet::new();

    fn collect_direct_reads(expr: &Expr, arr: &str, out: &mut BTreeSet<usize>) {
        if let Some((_, Expr::Index(a, idx))) = match_unpack_bigint_part(expr) {
            if let (Expr::Ident(n), Some(slot)) = (a.as_ref(), match_const_slot_index(idx)) {
                if n == arr {
                    out.insert(slot);
                    return;
                }
            }
        }
        struct V<'a> {
            arr: &'a str,
            out: &'a mut BTreeSet<usize>,
        }
        impl Visit for V<'_> {
            fn visit_expr(&mut self, e: &Expr) {
                if let Some((_, Expr::Index(a, idx))) = match_unpack_bigint_part(e) {
                    if let (Expr::Ident(n), Some(slot)) = (a.as_ref(), match_const_slot_index(idx))
                    {
                        if n == self.arr {
                            self.out.insert(slot);
                            return;
                        }
                    }
                }
                match e {
                    Expr::Binary(BinOp::And | BinOp::Or, l, _) => self.visit_expr(l),
                    Expr::Cond(c, _, _) => self.visit_expr(c),
                    Expr::Arrow(..) => {}
                    _ => jsast::walk_expr(self, e),
                }
            }
        }
        V { arr, out }.visit_expr(expr);
    }

    for st in &body[init_idx + 1..] {
        if !stmt_is_unconditional_straight_line(st) {
            break;
        }
        if let Stmt::ExprStmt(Expr::Assign(lhs, rhs)) = st {
            let mut stmt_reads = BTreeSet::new();
            collect_direct_reads(rhs, arr, &mut stmt_reads);
            if let Expr::Ident(tmp) = lhs.as_ref() {
                if let Some(info) = temps.get(tmp) {
                    if info.arr == arr {
                        stmt_reads.insert(info.slot);
                    }
                }
            }
            for s in stmt_reads {
                if !written_first.contains(&s) {
                    read_uncond.insert(s);
                }
            }
            if let Expr::Index(a, idx) = lhs.as_ref() {
                if let (Expr::Ident(n), Some(slot)) = (a.as_ref(), match_const_slot_index(idx)) {
                    if n == arr && !read_uncond.contains(&slot) {
                        written_first.insert(slot);
                    }
                }
            }
        }
        if used_slots
            .iter()
            .all(|s| read_uncond.contains(s) || written_first.contains(s))
        {
            return Some(read_uncond);
        }
    }

    if used_slots
        .iter()
        .all(|s| read_uncond.contains(s) || written_first.contains(s))
    {
        Some(read_uncond)
    } else {
        None
    }
}

/// Identifies temps `tmp = arr[K]` in top-level straight-line code whose every read in the entire
/// function occurs before any intervening statement writes to `arr[K]`, so `tmp` can forward
/// directly to `(arr$K$lo, arr$K$hi)` with zero copy statements and zero extra locals.
fn find_direct_forward_temps(
    body: &[Stmt],
    arr: &str,
    temps: &HashMap<String, TempInfo>,
) -> HashSet<String> {
    let mut direct = HashSet::new();
    let total_reads: HashMap<&str, usize> = temps
        .keys()
        .map(|t| (t.as_str(), count_ident_reads_stmts(body, t)))
        .collect();

    for (i, stmt) in body.iter().enumerate() {
        let Stmt::ExprStmt(Expr::Assign(lhs, rhs)) = stmt else {
            continue;
        };
        let Expr::Ident(tmp) = lhs.as_ref() else {
            continue;
        };
        let Some(info) = temps.get(tmp) else {
            continue;
        };
        if info.arr != arr {
            continue;
        }
        let Expr::Index(a, idx) = rhs.as_ref() else {
            continue;
        };
        if !matches!(a.as_ref(), Expr::Ident(n) if n == arr)
            || match_const_slot_index(idx) != Some(info.slot)
        {
            continue;
        }
        let target_reads = total_reads.get(tmp.as_str()).copied().unwrap_or(0);
        if target_reads == 0 {
            direct.insert(tmp.clone());
            continue;
        }
        let mut seen = 0usize;
        for later in &body[i + 1..] {
            if matches!(later, Stmt::Loc(_) | Stmt::Comment(_)) {
                continue;
            }
            let Stmt::ExprStmt(e) = later else {
                break;
            };
            // Check if `later` writes `arr[info.slot]`. Its RHS is evaluated BEFORE `arr[slot]`
            // is updated, so reads of `tmp` inside `later`'s RHS still see the pre-write value!
            let writes_slot = if let Expr::Assign(l, r) = e {
                if let Expr::Index(la, li) = l.as_ref() {
                    if matches!(la.as_ref(), Expr::Ident(n) if n == arr)
                        && match_const_slot_index(li) == Some(info.slot)
                    {
                        seen += count_ident_reads_expr(r, tmp);
                        true
                    } else {
                        false
                    }
                } else {
                    false
                }
            } else {
                false
            };
            if writes_slot {
                break;
            }
            seen += count_ident_reads_expr(e, tmp);
            if seen == target_reads {
                break;
            }
        }
        if seen == target_reads {
            direct.insert(tmp.clone());
        }
    }
    direct
}

fn emit_assign_pair_stmts(
    dst_lo: &str,
    dst_hi: &str,
    lo_expr: Expr,
    hi_expr: Expr,
    scratch: &str,
    out: &mut Vec<Stmt>,
) {
    let hi_reads_lo = expr_mentions_ident(&hi_expr, dst_lo);
    if !hi_reads_lo {
        out.push(jsast::assign_stmt(jsast::id(dst_lo), lo_expr));
        out.push(jsast::assign_stmt(jsast::id(dst_hi), hi_expr));
        return;
    }
    if !expr_mentions_ident(&lo_expr, dst_hi) {
        out.push(jsast::assign_stmt(jsast::id(dst_hi), hi_expr));
        out.push(jsast::assign_stmt(jsast::id(dst_lo), lo_expr));
        return;
    }
    out.push(jsast::assign_stmt(jsast::id(scratch), lo_expr));
    out.push(jsast::assign_stmt(jsast::id(dst_hi), hi_expr));
    out.push(jsast::assign_stmt(jsast::id(dst_lo), jsast::id(scratch)));
}

fn emit_unpack_into_slot(
    arr: &str,
    slot: usize,
    dst_lo: &str,
    dst_hi: &str,
    tmp: &str,
) -> Vec<Stmt> {
    let as_int_n = |arg: Expr| {
        jsast::call(
            jsast::member(jsast::id("BigInt"), "asIntN"),
            vec![jsast::num(32.0), arg],
        )
    };
    vec![
        jsast::assign_stmt(
            jsast::id(tmp),
            jsast::index(jsast::id(arr), jsast::num(slot as f64)),
        ),
        jsast::assign_stmt(
            jsast::id(dst_lo),
            jsast::i32_wrap(jsast::to_number(as_int_n(jsast::id(tmp)))),
        ),
        jsast::assign_stmt(
            jsast::id(dst_hi),
            jsast::i32_wrap(jsast::to_number(as_int_n(jsast::binary(
                BinOp::Shr,
                jsast::id(tmp),
                jsast::bigint(32u32),
            )))),
        ),
    ]
}

struct BigIntArrayRewriter<'a> {
    plans: &'a HashMap<String, ArrayPlan>,
    scratch: &'a str,
    changed: bool,
}

impl BigIntArrayRewriter<'_> {
    fn resolve_temp_part(&self, tmp: &str, part: UnpackPart) -> Option<String> {
        for plan in self.plans.values() {
            if let Some(info) = plan.temps.get(tmp) {
                if plan.direct_temps.contains(tmp) {
                    let (lo, hi) = plan.slot_vars.get(&info.slot)?;
                    return Some(match part {
                        UnpackPart::Lo => lo.clone(),
                        UnpackPart::Hi => hi.clone(),
                    });
                }
                let (lo_opt, hi_opt) = plan.saved_temp_vars.get(tmp)?;
                return match part {
                    UnpackPart::Lo => lo_opt.clone(),
                    UnpackPart::Hi => hi_opt.clone(),
                };
            }
        }
        None
    }

    fn rewrite_top_block(&mut self, stmts: &mut Vec<Stmt>) {
        let mut out = Vec::with_capacity(stmts.len());
        for (idx, stmt) in std::mem::take(stmts).into_iter().enumerate() {
            if let Stmt::ExprStmt(Expr::Assign(lhs, rhs)) = &stmt {
                if let Expr::Ident(arr) = lhs.as_ref() {
                    if let Some(plan) = self.plans.get(arr) {
                        if plan.init_stmt_idx == idx {
                            self.changed = true;
                            if plan.is_literal_init {
                                if let Some(elems) = &plan.literal_elems {
                                    for (&slot, (lo_var, hi_var)) in &plan.slot_vars {
                                        if let Some((lo_e, hi_e)) = elems.get(slot) {
                                            out.push(jsast::assign_stmt(
                                                jsast::id(lo_var.as_str()),
                                                lo_e.clone(),
                                            ));
                                            out.push(jsast::assign_stmt(
                                                jsast::id(hi_var.as_str()),
                                                hi_e.clone(),
                                            ));
                                        }
                                    }
                                    continue;
                                }
                            }
                            let mut init_rhs = (**rhs).clone();
                            self.visit_expr_mut(&mut init_rhs);
                            out.push(jsast::assign_stmt(jsast::id(arr.as_str()), init_rhs));
                            for &slot in &plan.eager_unpack_slots {
                                if let Some((lo_var, hi_var)) = plan.slot_vars.get(&slot) {
                                    out.extend(emit_unpack_into_slot(
                                        arr,
                                        slot,
                                        lo_var,
                                        hi_var,
                                        self.scratch,
                                    ));
                                }
                            }
                            continue;
                        }
                    }
                }
            }
            self.rewrite_stmt(stmt, &mut out);
        }
        *stmts = out;
    }

    fn rewrite_stmt(&mut self, stmt: Stmt, out: &mut Vec<Stmt>) {
        if let Stmt::ExprStmt(Expr::Assign(lhs, rhs)) = &stmt {
            // 1. `tmp = arr[K]` for a validated temp.
            if let Expr::Ident(tmp) = lhs.as_ref() {
                for (arr, plan) in self.plans {
                    if let Some(info) = plan.temps.get(tmp) {
                        if let Expr::Index(a, idx) = rhs.as_ref() {
                            if matches!(a.as_ref(), Expr::Ident(n) if n == arr)
                                && match_const_slot_index(idx) == Some(info.slot)
                            {
                                self.changed = true;
                                if plan.direct_temps.contains(tmp) {
                                    return;
                                }
                                if let (Some((slot_lo, slot_hi)), Some((t_lo, t_hi))) = (
                                    plan.slot_vars.get(&info.slot),
                                    plan.saved_temp_vars.get(tmp),
                                ) {
                                    if let Some(lo_v) = t_lo {
                                        out.push(jsast::assign_stmt(
                                            jsast::id(lo_v.as_str()),
                                            jsast::id(slot_lo.as_str()),
                                        ));
                                    }
                                    if let Some(hi_v) = t_hi {
                                        out.push(jsast::assign_stmt(
                                            jsast::id(hi_v.as_str()),
                                            jsast::id(slot_hi.as_str()),
                                        ));
                                    }
                                }
                                return;
                            }
                        }
                    }
                }
            }
            // 2. `arr[K] = pack_bigint(lo, hi) | const_bigint`.
            if let Expr::Index(a, idx) = lhs.as_ref() {
                if let (Expr::Ident(arr), Some(slot)) = (a.as_ref(), match_const_slot_index(idx)) {
                    if let Some(plan) = self.plans.get(arr) {
                        if let Some((slot_lo, slot_hi)) = plan.slot_vars.get(&slot) {
                            let pair = if let Some((lo_c, hi_c)) = parse_bigint_const(rhs) {
                                Some((i32_lit(lo_c), i32_lit(hi_c)))
                            } else if let Some((lo_e, hi_e)) = extract_pack_bigint(rhs) {
                                let mut lo_c = lo_e.clone();
                                let mut hi_c = hi_e.clone();
                                self.visit_expr_mut(&mut lo_c);
                                self.visit_expr_mut(&mut hi_c);
                                Some((to_clean_i32_expr(lo_c), to_clean_i32_expr(hi_c)))
                            } else {
                                None
                            };
                            if let Some((lo_expr, hi_expr)) = pair {
                                self.changed = true;
                                emit_assign_pair_stmts(
                                    slot_lo,
                                    slot_hi,
                                    lo_expr,
                                    hi_expr,
                                    self.scratch,
                                    out,
                                );
                                return;
                            }
                        }
                    }
                }
            }
        }
        let mut kept = stmt;
        self.visit_stmt_mut(&mut kept);
        out.push(kept);
    }
}

impl VisitMut for BigIntArrayRewriter<'_> {
    fn visit_block_mut(&mut self, stmts: &mut Vec<Stmt>) {
        let mut out = Vec::with_capacity(stmts.len());
        for stmt in std::mem::take(stmts) {
            self.rewrite_stmt(stmt, &mut out);
        }
        *stmts = out;
    }

    fn visit_expr_mut(&mut self, expr: &mut Expr) {
        if let Some((part, inner)) = match_unpack_bigint_part(expr) {
            match inner {
                Expr::Ident(tmp) => {
                    if let Some(repl) = self.resolve_temp_part(tmp, part) {
                        *expr = jsast::id(repl);
                        self.changed = true;
                        return;
                    }
                }
                Expr::Index(a, idx) => {
                    if let (Expr::Ident(arr), Some(slot)) =
                        (a.as_ref(), match_const_slot_index(idx))
                    {
                        if let Some((lo_v, hi_v)) =
                            self.plans.get(arr).and_then(|p| p.slot_vars.get(&slot))
                        {
                            *expr = jsast::id(match part {
                                UnpackPart::Lo => lo_v.as_str(),
                                UnpackPart::Hi => hi_v.as_str(),
                            });
                            self.changed = true;
                            return;
                        }
                    }
                }
                _ => {}
            }
        }
        jsast::walk_expr_mut(self, expr);
    }
}

/// Scalarizes non-escaping constant-indexed local `BigInt` arrays into signed-`Int32` `(lo, hi)`
/// register pairs. Returns `true` if any array was scalarized.
pub(super) fn scalarize_const_bigint_arrays(
    params: &[String],
    body: &mut Vec<Stmt>,
    local_names: &mut HashSet<String>,
    extra_decls: &mut Vec<(String, Option<Expr>)>,
) -> bool {
    if local_names.contains("BigInt") || local_names.contains("Number") {
        return false;
    }
    let param_set: HashSet<&str> = params.iter().map(String::as_str).collect();

    // 1. Collect leading top-level uninitialized `let` locals.
    let mut prefix_end = 0usize;
    let mut uninit_locals: HashSet<String> = HashSet::new();
    let mut decl_counts: HashMap<String, usize> = HashMap::new();
    while prefix_end < body.len() {
        match &body[prefix_end] {
            Stmt::Let(n, init) => {
                *decl_counts.entry(n.clone()).or_default() += 1;
                if init.is_none() && !param_set.contains(n.as_str()) {
                    uninit_locals.insert(n.clone());
                }
                prefix_end += 1;
            }
            Stmt::Lets(decls) => {
                for (n, init) in decls {
                    *decl_counts.entry(n.clone()).or_default() += 1;
                    if init.is_none() && !param_set.contains(n.as_str()) {
                        uninit_locals.insert(n.clone());
                    }
                }
                prefix_end += 1;
            }
            Stmt::Const(n, _) => {
                *decl_counts.entry(n.clone()).or_default() += 1;
                prefix_end += 1;
            }
            _ => break,
        }
    }
    if uninit_locals.is_empty() {
        return false;
    }

    // 2. Bail on raw JS and exclude captured/redeclared/shadowed locals.
    let mut safety = FunctionSafetyScan::default();
    safety.visit_stmts(&body[prefix_end..]);
    if safety.has_raw {
        return false;
    }
    let eligible_locals: HashSet<String> = uninit_locals
        .into_iter()
        .filter(|n| {
            decl_counts.get(n).copied() == Some(1)
                && !safety.disqualified.contains(n)
                && !safety.declared.contains(n)
        })
        .collect();
    if eligible_locals.is_empty() {
        return false;
    }

    // 3. Find locals with a single top-level whole-variable assignment `arr = rhs;`.
    //    Also count all `arr = ...` writes anywhere in the function to reject multi-init locals.
    let mut whole_writes: HashMap<String, usize> = HashMap::new();
    let mut top_init_idx: HashMap<String, usize> = HashMap::new();
    struct WriteCount<'a> {
        eligible: &'a HashSet<String>,
        counts: &'a mut HashMap<String, usize>,
    }
    impl Visit for WriteCount<'_> {
        fn visit_expr(&mut self, e: &Expr) {
            if let Expr::Assign(l, _) | Expr::CompoundAssign(_, l, _) = e {
                if let Expr::Ident(id) = l.as_ref() {
                    if self.eligible.contains(id) {
                        *self.counts.entry(id.clone()).or_default() += 1;
                    }
                }
            }
            jsast::walk_expr(self, e);
        }
    }
    WriteCount {
        eligible: &eligible_locals,
        counts: &mut whole_writes,
    }
    .visit_stmts(&body[prefix_end..]);

    for (idx, stmt) in body.iter().enumerate().skip(prefix_end) {
        if let Stmt::ExprStmt(Expr::Assign(lhs, _)) = stmt {
            if let Expr::Ident(name) = lhs.as_ref() {
                if eligible_locals.contains(name)
                    && whole_writes.get(name).copied() == Some(1)
                    && !top_init_idx.contains_key(name)
                {
                    top_init_idx.insert(name.clone(), idx);
                }
            }
        }
    }

    // Quick pre-filter: only keep candidate arrays that actually appear in `arr[K]` indexing.
    let mut indexed_cands: HashSet<String> = HashSet::new();
    struct IdxScan<'a> {
        top: &'a HashMap<String, usize>,
        found: &'a mut HashSet<String>,
    }
    impl Visit for IdxScan<'_> {
        fn visit_expr(&mut self, e: &Expr) {
            if let Expr::Index(arr, idx) = e {
                if let (Expr::Ident(n), Some(_)) = (arr.as_ref(), match_const_slot_index(idx)) {
                    if self.top.contains_key(n) {
                        self.found.insert(n.clone());
                    }
                }
            }
            jsast::walk_expr(self, e);
        }
    }
    IdxScan {
        top: &top_init_idx,
        found: &mut indexed_cands,
    }
    .visit_stmts(&body[prefix_end..]);
    if indexed_cands.is_empty() {
        return false;
    }
    top_init_idx.retain(|k, _| indexed_cands.contains(k));

    // 4. Identify single-write unpack temps `tmp = arr[K]` and validate all array uses.
    let all_temps = collect_unpack_temps(&body[prefix_end..], &indexed_cands, &eligible_locals);
    let valid_arrays = validate_array_uses(body, &top_init_idx, &all_temps);
    if valid_arrays.is_empty() {
        return false;
    }

    // 5. Build per-array scalarization plans with strict out-of-bounds / exception soundness.
    let mut plans: HashMap<String, ArrayPlan> = HashMap::new();
    for (arr, (used_slots, _, _)) in valid_arrays {
        let init_idx = top_init_idx[&arr];
        let Stmt::ExprStmt(Expr::Assign(_, rhs)) = &body[init_idx] else {
            continue;
        };
        let arr_temps: HashMap<String, TempInfo> = all_temps
            .iter()
            .filter(|(_, info)| info.arr == arr)
            .map(|(k, v)| {
                (
                    k.clone(),
                    TempInfo {
                        arr: v.arr.clone(),
                        slot: v.slot,
                        need_lo: v.need_lo,
                        need_hi: v.need_hi,
                    },
                )
            })
            .collect();

        let (is_literal_init, literal_elems, eager_unpack_slots) =
            if let Some(elems) = extract_literal_bigint_array(rhs, &body[init_idx + 1..]) {
                if used_slots.iter().all(|&s| s < elems.len()) {
                    (true, Some(elems), BTreeSet::new())
                } else {
                    continue;
                }
            } else if let Some(eager) =
                prove_opaque_init_slots(body, init_idx, &arr, &used_slots, &arr_temps)
            {
                (false, None, eager)
            } else {
                continue;
            };

        let direct_temps = find_direct_forward_temps(body, &arr, &arr_temps);
        let mut slot_vars = BTreeMap::new();
        for &slot in &used_slots {
            let lo = alloc_fresh_local(local_names, extra_decls, &format!("${arr}_{slot}l"));
            let hi = alloc_fresh_local(local_names, extra_decls, &format!("${arr}_{slot}h"));
            slot_vars.insert(slot, (lo, hi));
        }

        let mut saved_temp_vars = HashMap::new();
        for (tmp, info) in &arr_temps {
            if !direct_temps.contains(tmp) {
                let lo_v = info
                    .need_lo
                    .then(|| alloc_fresh_local(local_names, extra_decls, &format!("${tmp}_l")));
                let hi_v = info
                    .need_hi
                    .then(|| alloc_fresh_local(local_names, extra_decls, &format!("${tmp}_h")));
                saved_temp_vars.insert(tmp.clone(), (lo_v, hi_v));
            }
        }

        plans.insert(
            arr,
            ArrayPlan {
                init_stmt_idx: init_idx,
                is_literal_init,
                literal_elems,
                eager_unpack_slots,
                slot_vars,
                temps: arr_temps,
                direct_temps,
                saved_temp_vars,
            },
        );
    }

    if plans.is_empty() {
        return false;
    }

    let scratch = alloc_fresh_local(local_names, extra_decls, "$biu");

    let mut rewriter = BigIntArrayRewriter {
        plans: &plans,
        scratch: &scratch,
        changed: false,
    };
    rewriter.rewrite_top_block(body);
    rewriter.changed
}
