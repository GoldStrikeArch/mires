//! Whole-program `BigInt` object property limb splitting (`($lo, $hi)` for 64-bit, `($l0..$l3)` for 128-bit).

use std::collections::{BTreeMap, BTreeSet};

use mires_object::jir::types::{AdtKind, FieldKey, TypeKind};
use mires_object::opts::Opts;

use crate::fast_hash::{LookupMap, LookupSet};
use crate::ptr_key::TypeTableKey;

use crate::item::{ItemKind, JsName, LinkItem};
use crate::jsast::{
    self, walk_assign_target, walk_expr, walk_stmt, ArgOrElem, ArrowBody, AssignTarget, BinOp,
    Expr, Stmt, UnOp, Visit, VisitMut,
};

use crate::lower::js::ast_util;

use super::exclusions::{collect_js_text_tokens_and_strings, ProgramExclusions};
use super::tables::{disqualify_non_lowered_refs, exact_int_lit, FirstByteMask};
use super::{
    declare_binding, par_chunks, par_for_each_indexed_mut, rhs_may_be_packed_bigint_or_copy,
    HoistRow, HoistSkippedSummary, LocalBindingState,
};

fn disqualify_raw_tokens<T>(text: &str, states: &mut BTreeMap<String, LocalBindingState<T>>) {
    let mut tokens = BTreeSet::new();
    let mut dummy = BTreeSet::new();
    collect_js_text_tokens_and_strings(text, &mut tokens, &mut dummy);
    for tok in tokens {
        states.insert(tok, LocalBindingState::Disqualified);
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum UnpackPart {
    L0,
    L1,
    L2,
    L3,
}

impl UnpackPart {
    fn is_upper_128(self) -> bool {
        matches!(self, Self::L2 | Self::L3)
    }

    fn suffix(self, quad: bool) -> &'static str {
        if quad {
            match self {
                Self::L0 => "$l0",
                Self::L1 => "$l1",
                Self::L2 => "$l2",
                Self::L3 => "$l3",
            }
        } else {
            match self {
                Self::L0 => "$lo",
                Self::L1 => "$hi",
                Self::L2 | Self::L3 => unreachable!("64-bit split cannot use L2/L3"),
            }
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum TypedBigIntField {
    U64,
    I64,
    U128,
    I128,
}

impl TypedBigIntField {
    fn is_quad(self) -> bool {
        matches!(self, Self::U128 | Self::I128)
    }

    fn is_signed(self) -> bool {
        matches!(self, Self::I64 | Self::I128)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct SplitSpec {
    quad: bool,
    /// `Some(field)` when typed whole-program proof permits reconstructing plain BigInt reads
    /// and unpacking plain BigInt writes; `None` for purely packed/unpacked properties.
    typed: Option<TypedBigIntField>,
}

impl SplitSpec {
    fn suffixes(self) -> &'static [&'static str] {
        if self.quad {
            &["$l0", "$l1", "$l2", "$l3"]
        } else {
            &["$lo", "$hi"]
        }
    }
}

fn match_bigint_shift_lit(expr: &Expr) -> Option<u32> {
    let parse = |s: &str| match s {
        "32" => Some(32),
        "64" => Some(64),
        "96" => Some(96),
        _ => None,
    };
    match expr {
        Expr::BigInt(d) => parse(d),
        Expr::Call(c, args) if matches!(&**c, Expr::Ident(n) if n == "BigInt") => {
            match args.as_slice() {
                [ArgOrElem::Value(Expr::Str(s))] => parse(s),
                [ArgOrElem::Value(Expr::Num(n))] => match *n {
                    32.0 => Some(32),
                    64.0 => Some(64),
                    96.0 => Some(96),
                    _ => None,
                },
                _ => None,
            }
        }
        _ => None,
    }
}

fn bigint_shift_expr(bits: u32, allow_bigint: bool) -> Expr {
    if allow_bigint {
        Expr::BigInt(bits.to_string())
    } else {
        jsast::to_bigint(jsast::num(f64::from(bits)))
    }
}

fn extract_bigint_call_arg(expr: &Expr) -> Option<&Expr> {
    let Expr::Call(c, args) = expr else {
        return None;
    };
    match args.as_slice() {
        [ArgOrElem::Value(arg)] if matches!(&**c, Expr::Ident(n) if n == "BigInt") => Some(arg),
        _ => None,
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct ParsedBigIntConst {
    limbs: [i32; 4],
    fits_64: bool,
}

fn parse_bigint_const_128(expr: &Expr) -> Option<ParsedBigIntConst> {
    fn parse_mag_and_neg(e: &Expr) -> Option<(u128, bool)> {
        match e {
            Expr::BigInt(s) => Some((s.parse::<u128>().ok()?, false)),
            Expr::Unary(UnOp::Neg, inner) => {
                let (mag, neg) = parse_mag_and_neg(inner)?;
                if neg {
                    return None;
                }
                if mag == 0 {
                    Some((0, false))
                } else {
                    Some((mag, true))
                }
            }
            Expr::Call(c, args) if matches!(&**c, Expr::Ident(n) if n == "BigInt") => {
                match args.as_slice() {
                    [ArgOrElem::Value(Expr::Str(s))] => {
                        if let Some(rest) = s.strip_prefix('-') {
                            let mag = rest.parse::<u128>().ok()?;
                            Some((mag, mag != 0))
                        } else {
                            Some((s.parse::<u128>().ok()?, false))
                        }
                    }
                    [ArgOrElem::Value(Expr::Num(n))] if n.is_finite() && n.fract() == 0.0 => {
                        if *n >= 0.0 && *n <= (u64::MAX as f64) {
                            Some((*n as u128, false))
                        } else if *n < 0.0 && *n >= (i64::MIN as f64) {
                            Some(((-*n) as u128, true))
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
    let (mag, neg) = parse_mag_and_neg(expr)?;
    let (bits, fits_64) = if neg {
        if mag > (1u128 << 127) {
            return None;
        }
        (mag.wrapping_neg(), mag <= (1u128 << 63))
    } else {
        (mag, mag <= u128::from(u64::MAX))
    };
    Some(ParsedBigIntConst {
        limbs: [
            bits as i32,
            (bits >> 32) as i32,
            (bits >> 64) as i32,
            (bits >> 96) as i32,
        ],
        fits_64,
    })
}

fn parse_bigint_const(expr: &Expr) -> Option<(i32, i32)> {
    let parsed = parse_bigint_const_128(expr)?;
    parsed.fits_64.then_some((parsed.limbs[0], parsed.limbs[1]))
}

fn is_pure_no_call(expr: &Expr) -> bool {
    match expr {
        Expr::Num(_)
        | Expr::BigInt(_)
        | Expr::Str(_)
        | Expr::Bool(_)
        | Expr::Undefined
        | Expr::Null
        | Expr::Ident(_) => true,
        Expr::Member(obj, _) => is_pure_no_call(obj),
        Expr::Index(obj, idx) => is_pure_no_call(obj) && is_pure_no_call(idx),
        Expr::Unary(_, inner) => is_pure_no_call(inner),
        Expr::Binary(_, l, r) => is_pure_no_call(l) && is_pure_no_call(r),
        Expr::Cond(t, c, a) => is_pure_no_call(t) && is_pure_no_call(c) && is_pure_no_call(a),
        _ => false,
    }
}

fn is_pure_literal(expr: &Expr) -> bool {
    match expr {
        Expr::Num(_)
        | Expr::BigInt(_)
        | Expr::Str(_)
        | Expr::Bool(_)
        | Expr::Undefined
        | Expr::Null => true,
        Expr::Unary(UnOp::Neg, inner) => matches!(inner.as_ref(), Expr::Num(_) | Expr::BigInt(_)),
        _ => false,
    }
}

fn is_pure_obj(expr: &Expr) -> bool {
    match expr {
        Expr::Ident(_) => true,
        Expr::Member(inner, _) => is_pure_obj(inner),
        Expr::Index(inner, idx) => {
            is_pure_obj(inner) && matches!(&**idx, Expr::Ident(_) | Expr::Num(_))
        }
        _ => false,
    }
}

fn is_unsigned_32_expr(expr: &Expr) -> bool {
    match expr {
        Expr::Binary(BinOp::UShr, _, r) => matches!(&**r, Expr::Num(n) if *n == 0.0),
        Expr::Binary(BinOp::BitAnd, l, r) => {
            exact_int_lit(l).is_some_and(|v| (0..=i64::from(i32::MAX)).contains(&v))
                || exact_int_lit(r).is_some_and(|v| (0..=i64::from(i32::MAX)).contains(&v))
        }
        Expr::Num(n) => n.is_finite() && n.fract() == 0.0 && *n >= 0.0 && *n <= (u32::MAX as f64),
        _ => false,
    }
}

/// Rejects expressions that are syntactically guaranteed to evaluate to a non-`BigInt` JS value
/// (number, string, boolean, object, array, null, undefined, etc.) so typed mixed splitting can
/// never accidentally rewrite a non-`BigInt` field on a compiler-synthesized JS object.
fn expr_may_be_bigint(expr: &Expr) -> bool {
    match expr {
        Expr::Num(_)
        | Expr::Str(_)
        | Expr::Bool(_)
        | Expr::Null
        | Expr::Undefined
        | Expr::Array(_)
        | Expr::Object(_)
        | Expr::New(..)
        | Expr::Arrow(..) => false,
        Expr::Unary(UnOp::Not | UnOp::Pos | UnOp::TypeOf | UnOp::Void, _) => false,
        Expr::Binary(
            BinOp::StrictEq
            | BinOp::StrictNe
            | BinOp::Eq
            | BinOp::Ne
            | BinOp::Lt
            | BinOp::Le
            | BinOp::Gt
            | BinOp::Ge
            | BinOp::UShr,
            ..,
        ) => false,
        Expr::Binary(_, l, r)
            if matches!(
                l.as_ref(),
                Expr::Num(_) | Expr::Str(_) | Expr::Bool(_) | Expr::Null | Expr::Undefined
            ) || matches!(
                r.as_ref(),
                Expr::Num(_) | Expr::Str(_) | Expr::Bool(_) | Expr::Null | Expr::Undefined
            ) =>
        {
            false
        }
        Expr::Call(callee, _) => match callee.as_ref() {
            Expr::Ident(n) if matches!(n.as_str(), "Number" | "String" | "Boolean") => false,
            Expr::Member(o, _) if matches!(o.as_ref(), Expr::Ident(n) if n == "Math") => false,
            _ => true,
        },
        Expr::Seq(items) => items.last().is_some_and(expr_may_be_bigint),
        Expr::Cond(_, t, e) => expr_may_be_bigint(t) && expr_may_be_bigint(e),
        _ => true,
    }
}

#[derive(Clone, Copy)]
enum PackLimbs<'a> {
    OneUnsigned(&'a Expr),
    Two {
        l0: &'a Expr,
        l1: &'a Expr,
        hi_unsigned: bool,
    },
    Four([&'a Expr; 4]),
}

fn extract_pack_bigint_limbs(expr: &Expr) -> Option<PackLimbs<'_>> {
    if let Some(arg) = extract_bigint_call_arg(expr) {
        if is_pure_no_call(arg) && is_unsigned_32_expr(arg) {
            return Some(PackLimbs::OneUnsigned(arg));
        }
        return None;
    }
    if !matches!(expr, Expr::Binary(BinOp::BitOr, ..)) {
        return None;
    }
    let mut terms: Vec<&Expr> = Vec::with_capacity(4);
    let mut stack = vec![expr];
    while let Some(cur) = stack.pop() {
        if let Expr::Binary(BinOp::BitOr, l, r) = cur {
            if terms.len() + stack.len() >= 4 {
                return None;
            }
            stack.push(r);
            stack.push(l);
        } else {
            terms.push(cur);
        }
    }
    if terms.len() != 2 && terms.len() != 4 {
        return None;
    }
    let mut slots: [Option<&Expr>; 4] = [None; 4];
    for term in terms {
        let (slot_idx, arg) = match term {
            Expr::Binary(BinOp::Shl, callee_expr, shift) => {
                let bits = match_bigint_shift_lit(shift)?;
                let idx = match bits {
                    32 => 1,
                    64 => 2,
                    96 => 3,
                    _ => return None,
                };
                (idx, extract_bigint_call_arg(callee_expr)?)
            }
            other => (0, extract_bigint_call_arg(other)?),
        };
        if slots[slot_idx].is_some() || !is_pure_no_call(arg) {
            return None;
        }
        slots[slot_idx] = Some(arg);
    }
    match slots {
        [Some(l0), Some(l1), None, None] if is_unsigned_32_expr(l0) => Some(PackLimbs::Two {
            l0,
            l1,
            hi_unsigned: is_unsigned_32_expr(l1),
        }),
        [Some(l0), Some(l1), Some(l2), Some(l3)]
            if is_unsigned_32_expr(l0) && is_unsigned_32_expr(l1) && is_unsigned_32_expr(l2) =>
        {
            Some(PackLimbs::Four([l0, l1, l2, l3]))
        }
        _ => None,
    }
}

enum PackedRhs<'a> {
    Const(ParsedBigIntConst),
    Pack(PackLimbs<'a>),
    MemberCopy(&'a Expr),
}

fn classify_prop_rhs<'a>(expr: &'a Expr, prop: &str) -> Option<PackedRhs<'a>> {
    if let Some(c) = parse_bigint_const_128(expr) {
        return Some(PackedRhs::Const(c));
    }
    if let Some(limbs) = extract_pack_bigint_limbs(expr) {
        return Some(PackedRhs::Pack(limbs));
    }
    if let Expr::Member(obj, k) = expr {
        if k == prop && is_pure_obj(obj) {
            return Some(PackedRhs::MemberCopy(obj));
        }
    }
    None
}

fn match_unpack_bigint_part(expr: &Expr) -> Option<(UnpackPart, &Expr)> {
    let inner = match expr {
        Expr::Binary(BinOp::BitOr, inner, z) if exact_int_lit(z) == Some(0) => inner.as_ref(),
        _ => expr,
    };
    let Expr::Call(num_callee, num_args) = inner else {
        return None;
    };
    if !matches!(&**num_callee, Expr::Ident(n) if n == "Number") {
        return None;
    }
    let [ArgOrElem::Value(Expr::Call(as_int_callee, as_int_args))] = num_args.as_slice() else {
        return None;
    };
    let Expr::Member(bi_obj, method) = &**as_int_callee else {
        return None;
    };
    if !matches!(&**bi_obj, Expr::Ident(n) if n == "BigInt") || method != "asIntN" {
        return None;
    }
    let [ArgOrElem::Value(Expr::Num(bits)), ArgOrElem::Value(arg)] = as_int_args.as_slice() else {
        return None;
    };
    if *bits != 32.0 {
        return None;
    }
    match arg {
        Expr::Binary(BinOp::Shr, base, shift) => match match_bigint_shift_lit(shift) {
            Some(32) => Some((UnpackPart::L1, base.as_ref())),
            Some(64) => Some((UnpackPart::L2, base.as_ref())),
            Some(96) => Some((UnpackPart::L3, base.as_ref())),
            _ => Some((UnpackPart::L0, arg)),
        },
        other => Some((UnpackPart::L0, other)),
    }
}

fn to_clean_i32_expr(mut expr: Expr) -> Expr {
    if let Expr::Binary(BinOp::UShr, inner, z) = expr {
        if matches!(&*z, Expr::Num(n) if *n == 0.0) {
            expr = *inner;
        } else {
            expr = Expr::Binary(BinOp::UShr, inner, z);
        }
    }
    match &expr {
        Expr::Num(n)
            if n.is_finite()
                && n.fract() == 0.0
                && *n >= (i32::MIN as f64)
                && *n <= (i32::MAX as f64) =>
        {
            expr
        }
        Expr::Binary(BinOp::BitOr, _, z) if matches!(&**z, Expr::Num(n) if *n == 0.0) => expr,
        _ => jsast::i32_wrap(expr),
    }
}

fn unpack_bigint_var_limb(var: &str, shift: u32, allow_bigint: bool) -> Expr {
    let shifted = if shift == 0 {
        jsast::id(var)
    } else {
        jsast::binary(
            BinOp::Shr,
            jsast::id(var),
            bigint_shift_expr(shift, allow_bigint),
        )
    };
    jsast::call(
        jsast::id("Number"),
        vec![jsast::call(
            jsast::member(jsast::id("BigInt"), "asIntN"),
            vec![jsast::num(32.0), shifted],
        )],
    )
}

fn reconstruct_bigint_member(
    obj: &Expr,
    prop: &str,
    field: TypedBigIntField,
    allow_bigint: bool,
) -> Expr {
    let limb_u32 = |suffix: &str| {
        jsast::to_bigint(jsast::u32_wrap(Expr::Member(
            Box::new(obj.clone()),
            format!("{prop}{suffix}"),
        )))
    };
    let limb_top = |suffix: &str| {
        let member = Expr::Member(Box::new(obj.clone()), format!("{prop}{suffix}"));
        if field.is_signed() {
            jsast::to_bigint(member)
        } else {
            jsast::to_bigint(jsast::u32_wrap(member))
        }
    };
    let shifted = |base: Expr, bits: u32| {
        jsast::binary(BinOp::Shl, base, bigint_shift_expr(bits, allow_bigint))
    };
    if field.is_quad() {
        let hi3 = shifted(limb_top("$l3"), 96);
        let hi2 = shifted(limb_u32("$l2"), 64);
        let hi1 = shifted(limb_u32("$l1"), 32);
        let lo0 = limb_u32("$l0");
        jsast::binary(
            BinOp::BitOr,
            jsast::binary(BinOp::BitOr, jsast::binary(BinOp::BitOr, hi3, hi2), hi1),
            lo0,
        )
    } else {
        jsast::binary(BinOp::BitOr, shifted(limb_top("$hi"), 32), limb_u32("$lo"))
    }
}

/// Fast zero-allocation pre-check returning `true` iff `body` contains any expression matching
/// `match_unpack_bigint_part` (allowing callers to skip `collect_fn_unpack_temps` on the vast
/// majority of functions that never unpack a `BigInt` limb).
fn stmts_may_have_bigint_unpack(body: &[Stmt]) -> bool {
    struct PreScan(bool);
    impl Visit for PreScan {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            if self.0 {
                return;
            }
            walk_stmt(self, stmt);
        }
        fn visit_expr(&mut self, expr: &Expr) {
            if self.0 {
                return;
            }
            if match_unpack_bigint_part(expr).is_some() {
                self.0 = true;
                return;
            }
            walk_expr(self, expr);
        }
    }
    let mut scan = PreScan(false);
    scan.visit_stmts(body);
    scan.0
}

fn collect_fn_unpack_temps(params: &[String], body: &[Stmt]) -> BTreeMap<String, String> {
    if !stmts_may_have_bigint_unpack(body) {
        return BTreeMap::new();
    }
    struct TempScan {
        states: BTreeMap<String, LocalBindingState<String>>,
    }

    struct MarkBad<'a>(&'a mut TempScan);
    impl Visit for MarkBad<'_> {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            match stmt {
                Stmt::Const(n, _) | Stmt::Let(n, _) => self.0.mark_bad(n),
                Stmt::Lets(decls) => {
                    for (n, _) in decls {
                        self.0.mark_bad(n);
                    }
                }
                Stmt::TryCatch { binding, .. } => self.0.mark_bad(binding),
                Stmt::FunctionDecl { name, params, .. } => {
                    self.0.mark_bad(name);
                    for p in params {
                        self.0.mark_bad(p);
                    }
                }
                _ => {}
            }
            walk_stmt(self, stmt);
        }
        fn visit_assign_target(&mut self, target: &AssignTarget) {
            if let AssignTarget::Ident(name) = target {
                self.0.mark_bad(name);
            }
            walk_assign_target(self, target);
        }
        fn visit_expr(&mut self, expr: &Expr) {
            match expr {
                Expr::Ident(name) => self.0.mark_bad(name),
                Expr::Arrow(params, _) => {
                    for p in params {
                        self.0.mark_bad(p);
                    }
                }
                Expr::Raw(text) => disqualify_raw_tokens(text, &mut self.0.states),
                _ => {}
            }
            walk_expr(self, expr);
        }
    }

    impl TempScan {
        fn mark_bad(&mut self, name: &str) {
            self.states
                .insert(name.to_owned(), LocalBindingState::Disqualified);
        }

        fn mark_idents_bad_in_stmts(&mut self, stmts: &[Stmt]) {
            MarkBad(self).visit_stmts(stmts);
        }

        fn mark_idents_bad_in_expr(&mut self, expr: &Expr) {
            MarkBad(self).visit_expr(expr);
        }

        fn record_assign(&mut self, name: &str, rhs: &Expr) {
            if let Expr::Member(obj, prop) = rhs {
                if is_pure_obj(obj) && !ast_util::expr_mentions_ident(obj, name) {
                    self.visit_expr(obj);
                    match self.states.get_mut(name) {
                        Some(state) => state.bind_consistent(prop.clone()),
                        None => self.mark_bad(name),
                    }
                    return;
                }
            }
            self.mark_bad(name);
            self.visit_expr(rhs);
        }
    }

    impl Visit for TempScan {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            match stmt {
                Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(name), rhs)) => {
                    self.record_assign(name, rhs);
                }
                Stmt::Const(n, e) => {
                    self.mark_bad(n);
                    self.visit_expr(e);
                }
                Stmt::Let(n, init) => {
                    declare_binding(&mut self.states, n);
                    if let Some(rhs) = init {
                        self.record_assign(n, rhs);
                    }
                }
                Stmt::Lets(decls) => {
                    for (n, init) in decls {
                        declare_binding(&mut self.states, n);
                        if let Some(rhs) = init {
                            self.record_assign(n, rhs);
                        }
                    }
                }
                Stmt::TryCatch {
                    body,
                    binding,
                    handler,
                } => {
                    self.mark_bad(binding);
                    self.visit_stmts(body);
                    self.visit_stmts(handler);
                }
                Stmt::FunctionDecl { name, params, body } => {
                    self.mark_bad(name);
                    for p in params {
                        self.mark_bad(p);
                    }
                    self.mark_idents_bad_in_stmts(body);
                }
                _ => walk_stmt(self, stmt),
            }
        }

        fn visit_assign_target(&mut self, target: &AssignTarget) {
            if let AssignTarget::Ident(name) = target {
                self.mark_bad(name);
            }
            walk_assign_target(self, target);
        }

        fn visit_expr(&mut self, expr: &Expr) {
            if let Some((_, Expr::Ident(name))) = match_unpack_bigint_part(expr) {
                match self.states.get_mut(name) {
                    Some(state) => state.record_read(),
                    None => self.mark_bad(name),
                }
                return;
            }
            match expr {
                Expr::Ident(name) => self.mark_bad(name),
                Expr::Arrow(params, body) => {
                    for p in params {
                        self.mark_bad(p);
                    }
                    match body {
                        ArrowBody::Expr(b) => self.mark_idents_bad_in_expr(b),
                        ArrowBody::Block(stmts) => self.mark_idents_bad_in_stmts(stmts),
                    }
                }
                Expr::Raw(text) => disqualify_raw_tokens(text, &mut self.states),
                _ => walk_expr(self, expr),
            }
        }
    }

    let mut scan = TempScan {
        states: params
            .iter()
            .map(|p| (p.clone(), LocalBindingState::Disqualified))
            .collect(),
    };
    scan.visit_stmts(body);

    let mut result = BTreeMap::new();
    for (name, state) in &scan.states {
        let Some(prop) = state.verified_read() else {
            continue;
        };
        if ["$lo", "$hi", "$l0", "$l1", "$l2", "$l3"]
            .iter()
            .any(|s| scan.states.contains_key(&format!("{name}{s}")))
        {
            continue;
        }
        result.insert(name.clone(), prop.clone());
    }
    result
}

fn is_fixed_blacklisted_prop(name: &str) -> bool {
    matches!(
        name,
        "_0" | "_1"
            | "_2"
            | "_3"
            | "_4"
            | "_5"
            | "_6"
            | "_7"
            | "_8"
            | "_9"
            | "TAG"
            | "buf"
            | "off"
            | "len"
            | "sc"
            | "ptr"
            | "meta"
            | mires_jsast::ptr::BUF
            | mires_jsast::ptr::OFF
            | mires_jsast::ptr::LEN
            | mires_jsast::ptr::SCALE
            | mires_jsast::ptr::WINDOW
            | mires_jsast::ptr::PTR
            | mires_jsast::ptr::META
    ) || name.ends_with("$lo")
        || name.ends_with("$hi")
        || name.ends_with("$l0")
        || name.ends_with("$l1")
        || name.ends_with("$l2")
        || name.ends_with("$l3")
}

fn is_synthetic_runtime_prop(name: &str) -> bool {
    matches!(
        name,
        "s" | "cap"
            | "pos"
            | "end"
            | "start"
            | "size"
            | "align"
            | "template"
            | "args"
            | "file"
            | "line"
            | "col"
    )
}

fn insert_excluded_prop_and_base(excluded: &mut BTreeSet<String>, name: &str) {
    excluded.insert(name.to_owned());
    if let Some(base) = name
        .strip_suffix("$lo")
        .or_else(|| name.strip_suffix("$hi"))
        .or_else(|| name.strip_suffix("$l0"))
        .or_else(|| name.strip_suffix("$l1"))
        .or_else(|| name.strip_suffix("$l2"))
        .or_else(|| name.strip_suffix("$l3"))
    {
        excluded.insert(base.to_owned());
    }
}

/// Proves across all live `TypeTable`s which named struct/enum fields have a single unambiguous
/// `u64`/`i64`/`u128`/`i128` type everywhere in the program (failing closed on conflicts or unions).
fn collect_typed_bigint_fields(
    table: &BTreeMap<JsName, LinkItem>,
    live: &BTreeSet<JsName>,
) -> BTreeMap<String, TypedBigIntField> {
    #[derive(Clone, Copy)]
    enum FieldSlot {
        Uniform(TypedBigIntField),
        Conflict,
    }

    let mut seen_tables: LookupSet<TypeTableKey<'_>> = LookupSet::new();
    let mut unique_interns: Vec<&crate::jir::Interns> = Vec::new();
    for name in live {
        let Some(item) = table.get(name) else {
            continue;
        };
        let Some(interns) = item.jir.interns() else {
            continue;
        };
        if seen_tables.insert(TypeTableKey::of(&interns.types)) {
            unique_interns.push(interns);
        }
    }
    if unique_interns.is_empty() {
        return BTreeMap::new();
    }

    fn record_field<'a>(
        fields_map: &mut LookupMap<&'a str, FieldSlot>,
        field_name: &'a str,
        kind: Option<TypedBigIntField>,
    ) {
        if is_fixed_blacklisted_prop(field_name) || is_synthetic_runtime_prop(field_name) {
            return;
        }
        match fields_map.get_mut(field_name) {
            Some(slot) => match (*slot, kind) {
                (FieldSlot::Uniform(prev), Some(next)) if prev == next => {}
                _ => *slot = FieldSlot::Conflict,
            },
            None => {
                fields_map.insert(
                    field_name,
                    match kind {
                        Some(k) => FieldSlot::Uniform(k),
                        None => FieldSlot::Conflict,
                    },
                );
            }
        }
    }

    fn scan_interns<'a>(interns: &'a crate::jir::Interns) -> Vec<(&'a str, FieldSlot)> {
        let mut fields_map: LookupMap<&'a str, FieldSlot> = LookupMap::new();
        for desc in interns.types.iter() {
            let TypeKind::Adt { kind, .. } = &desc.kind else {
                continue;
            };
            match kind {
                AdtKind::Struct { fields, .. } => {
                    for f in fields {
                        if let FieldKey::Name(sym) = f.key {
                            if let Some(fname) = interns.str(sym) {
                                let peeled = interns.types.peeled(f.ty);
                                let bi_kind = match interns.types.int_info(peeled) {
                                    Some((false, 64)) => Some(TypedBigIntField::U64),
                                    Some((true, 64)) => Some(TypedBigIntField::I64),
                                    Some((false, 128)) => Some(TypedBigIntField::U128),
                                    Some((true, 128)) => Some(TypedBigIntField::I128),
                                    _ => None,
                                };
                                record_field(&mut fields_map, fname, bi_kind);
                            }
                        }
                    }
                }
                AdtKind::Enum { variants, .. } => {
                    for v in variants {
                        for f in &v.fields {
                            if let FieldKey::Name(sym) = f.key {
                                if let Some(fname) = interns.str(sym) {
                                    let peeled = interns.types.peeled(f.ty);
                                    let bi_kind = match interns.types.int_info(peeled) {
                                        Some((false, 64)) => Some(TypedBigIntField::U64),
                                        Some((true, 64)) => Some(TypedBigIntField::I64),
                                        Some((false, 128)) => Some(TypedBigIntField::U128),
                                        Some((true, 128)) => Some(TypedBigIntField::I128),
                                        _ => None,
                                    };
                                    record_field(&mut fields_map, fname, bi_kind);
                                }
                            }
                        }
                    }
                }
                AdtKind::Union { fields, .. } => {
                    for f in fields {
                        if let FieldKey::Name(sym) = f.key {
                            if let Some(fname) = interns.str(sym) {
                                record_field(&mut fields_map, fname, None);
                            }
                        }
                    }
                }
                AdtKind::Opaque => {}
            }
        }
        fields_map.into_sorted_vec()
    }

    let partials: Vec<Vec<(&str, FieldSlot)>> =
        if unique_interns.len() > 1 && crate::par::num_threads() > 1 {
            crate::par::map(&unique_interns, |&interns| scan_interns(interns))
        } else {
            unique_interns
                .iter()
                .map(|&interns| scan_interns(interns))
                .collect()
        };

    let mut merged: LookupMap<&str, FieldSlot> = LookupMap::new();
    for part in partials {
        for (fname, slot) in part {
            match merged.get_mut(fname) {
                Some(existing) => match (*existing, slot) {
                    (FieldSlot::Uniform(a), FieldSlot::Uniform(b)) if a == b => {}
                    _ => *existing = FieldSlot::Conflict,
                },
                None => {
                    merged.insert(fname, slot);
                }
            }
        }
    }

    merged
        .into_sorted_vec()
        .into_iter()
        .filter_map(|(k, v)| match v {
            FieldSlot::Uniform(f) => Some((k.to_owned(), f)),
            FieldSlot::Conflict => None,
        })
        .collect()
}

/// Exact mirror of `prescan_item_for_hoist_consts`'s BigInt retention condition so `run` and
/// `run_sparse` make identical splitting decisions on every item.
fn item_retains_for_bigint(stmt: &Stmt) -> bool {
    struct RetainScan {
        retained: bool,
    }
    impl Visit for RetainScan {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            if self.retained {
                return;
            }
            if let Stmt::ExprStmt(Expr::Assign(AssignTarget::Member { prop: k, .. }, rhs)) = stmt {
                let k = k.as_str();
                if (!is_fixed_blacklisted_prop(k)
                    || k.ends_with("$lo")
                    || k.ends_with("$hi")
                    || k.ends_with("$l0")
                    || k.ends_with("$l1")
                    || k.ends_with("$l2")
                    || k.ends_with("$l3"))
                    && rhs_may_be_packed_bigint_or_copy(rhs, k)
                {
                    self.retained = true;
                    return;
                }
            }
            walk_stmt(self, stmt);
        }
        fn visit_expr(&mut self, expr: &Expr) {
            if self.retained {
                return;
            }
            match expr {
                Expr::Object(entries) => {
                    for (k, v) in entries {
                        let k = k.as_str();
                        if !is_fixed_blacklisted_prop(k) && rhs_may_be_packed_bigint_or_copy(v, k) {
                            self.retained = true;
                            return;
                        }
                    }
                }
                Expr::Member(obj, k)
                    if matches!(obj.as_ref(), Expr::Ident(n) if n == "BigInt") && k == "asIntN" =>
                {
                    self.retained = true;
                    return;
                }
                _ => {}
            }
            walk_expr(self, expr);
        }
    }
    let mut scan = RetainScan { retained: false };
    scan.visit_stmt(stmt);
    scan.retained
}

#[derive(Clone, Debug, Default)]
pub(super) struct BigIntPropStats {
    pub(super) unpack_reads: usize,
    pub(super) pack_writes: usize,
    pub(super) plain_reads: usize,
    pub(super) plain_writes: usize,
    pub(super) needs_quad: bool,
    pub(super) forbids_quad: bool,
}

#[derive(Debug, Default)]
pub(super) struct CachedBigIntPropScan {
    pub(super) hard_excluded: Vec<String>,
    pub(super) stats: Vec<(String, BigIntPropStats)>,
    /// Deterministic sorted `(outer_prop, nested_dep_prop)` fallback exclusion edges: if
    /// `outer_prop` ends up in `hard_excluded` (making `{ outer_prop: packed_rhs }` stay unsplit),
    /// `nested_dep_prop` (and its base) must also be excluded just as `visit_expr(packed_rhs)`
    /// would have done. Keeping these as order-independent edges guarantees identical results
    /// across `MIRES_THREADS=1` vs `N` and across cached vs cold scans.
    pub(super) conditional_exclusions: Vec<(String, String)>,
    pub(super) candidate_props: Vec<String>,
}

struct BigIntPropScanner {
    hard_excluded: LookupSet<String>,
    stats: LookupMap<String, BigIntPropStats>,
    conditional_exclusions: BTreeSet<(String, String)>,
    track_cache_meta: bool,
    member_copy_props: LookupSet<String>,
}

pub(super) fn scan_bigint_props_for_cache(stmt: &Stmt) -> CachedBigIntPropScan {
    let empty_temps = BTreeMap::new();
    let mut scanner = BigIntPropScanner {
        hard_excluded: LookupSet::new(),
        stats: LookupMap::new(),
        conditional_exclusions: BTreeSet::new(),
        track_cache_meta: true,
        member_copy_props: LookupSet::new(),
    };
    scanner.scan_stmt(stmt, &empty_temps);
    let stats = scanner.stats.into_sorted_vec();
    let mut cand_set: BTreeSet<String> = stats.iter().map(|(k, _)| k.clone()).collect();
    cand_set.extend(scanner.member_copy_props.into_sorted_vec());
    CachedBigIntPropScan {
        hard_excluded: scanner.hard_excluded.into_sorted_vec(),
        stats,
        conditional_exclusions: scanner.conditional_exclusions.into_iter().collect(),
        candidate_props: cand_set.into_iter().collect(),
    }
}

fn strip_bigint_limb_suffix(name: &str) -> Option<&str> {
    name.strip_suffix("$lo")
        .or_else(|| name.strip_suffix("$hi"))
        .or_else(|| name.strip_suffix("$l0"))
        .or_else(|| name.strip_suffix("$l1"))
        .or_else(|| name.strip_suffix("$l2"))
        .or_else(|| name.strip_suffix("$l3"))
}

/// Collects every property name that `BigIntPropStmtScan::visit_expr(val)` would add to
/// `hard_excluded` beyond what `scan_prop_rhs(k, val, ...)` already visits on the packed limbs.
fn collect_packed_fallback_exclusions(
    val: &Expr,
    packed: &PackedRhs<'_>,
    outer: &str,
    out: &mut BTreeSet<(String, String)>,
) {
    struct StrCollector<'a> {
        outer: &'a str,
        out: &'a mut BTreeSet<(String, String)>,
    }
    impl Visit for StrCollector<'_> {
        fn visit_expr(&mut self, expr: &Expr) {
            if let Expr::Str(s) = expr {
                self.out.insert((self.outer.to_owned(), s.clone()));
                return;
            }
            walk_expr(self, expr);
        }
    }

    match packed {
        PackedRhs::Const(_) => {
            StrCollector { outer, out }.visit_expr(val);
        }
        PackedRhs::Pack(limbs) => {
            let record_limb = |limb: &Expr, out: &mut BTreeSet<(String, String)>| {
                if let Expr::Member(_, m) = limb {
                    out.insert((outer.to_owned(), m.clone()));
                }
            };
            match *limbs {
                PackLimbs::OneUnsigned(a) => record_limb(a, out),
                PackLimbs::Two { l0, l1, .. } => {
                    record_limb(l0, out);
                    record_limb(l1, out);
                }
                PackLimbs::Four(ls) => {
                    for l in ls {
                        record_limb(l, out);
                    }
                }
            }
            StrCollector { outer, out }.visit_expr(val);
        }
        PackedRhs::MemberCopy(_) => {}
    }
}

impl BigIntPropScanner {
    fn exclude_prop_and_base(&mut self, name: &str) {
        if !self.hard_excluded.contains(name) {
            self.hard_excluded.insert(name.to_owned());
        }
        if let Some(base) = strip_bigint_limb_suffix(name) {
            if !self.hard_excluded.contains(base) {
                self.hard_excluded.insert(base.to_owned());
            }
        }
    }

    fn entry_mut(&mut self, name: &str) -> &mut BigIntPropStats {
        if !self.stats.contains_key(name) {
            self.stats
                .insert(name.to_owned(), BigIntPropStats::default());
        }
        self.stats.get_mut(name).expect("just inserted")
    }

    fn scan_stmt(&mut self, stmt: &Stmt, temp_props: &BTreeMap<String, String>) {
        let item_retained = item_retains_for_bigint(stmt);
        BigIntPropStmtScan {
            scanner: self,
            temp_props,
            item_retained,
            in_hoistable_fn: false,
        }
        .visit_stmt(stmt);
    }
}

struct BigIntPropStmtScan<'a, 'b> {
    scanner: &'a mut BigIntPropScanner,
    temp_props: &'b BTreeMap<String, String>,
    item_retained: bool,
    in_hoistable_fn: bool,
}

impl BigIntPropStmtScan<'_, '_> {
    fn temp_prop_load<'x>(&self, name: &str, rhs: &'x Expr) -> Option<&'x Expr> {
        match rhs {
            Expr::Member(obj, k)
                if self.temp_props.get(name).is_some_and(|p| p == k) && is_pure_obj(obj) =>
            {
                Some(obj.as_ref())
            }
            _ => None,
        }
    }

    fn exclude_member_if_direct(&mut self, expr: &Expr) {
        if let Expr::Member(_, k) = expr {
            self.scanner.exclude_prop_and_base(k);
        }
    }

    fn scan_prop_rhs(&mut self, prop: &str, rhs: &Expr, allow_plain_hoist: bool) {
        match classify_prop_rhs(rhs, prop) {
            Some(PackedRhs::Const(c)) => {
                let st = self.scanner.entry_mut(prop);
                st.pack_writes += 1;
                if !c.fits_64 {
                    st.needs_quad = true;
                }
            }
            Some(PackedRhs::Pack(limbs)) => {
                let st = self.scanner.entry_mut(prop);
                st.pack_writes += 1;
                match limbs {
                    PackLimbs::OneUnsigned(a) => self.visit_expr(a),
                    PackLimbs::Two {
                        l0,
                        l1,
                        hi_unsigned,
                    } => {
                        if !hi_unsigned {
                            st.forbids_quad = true;
                        }
                        self.visit_expr(l0);
                        self.visit_expr(l1);
                    }
                    PackLimbs::Four(ls) => {
                        st.needs_quad = true;
                        for l in ls {
                            self.visit_expr(l);
                        }
                    }
                }
            }
            Some(PackedRhs::MemberCopy(rhs_obj)) => {
                if self.scanner.track_cache_meta {
                    self.scanner.member_copy_props.insert(prop.to_owned());
                }
                self.visit_expr(rhs_obj);
            }
            None => {
                if self.item_retained
                    && expr_may_be_bigint(rhs)
                    && (allow_plain_hoist || matches!(rhs, Expr::Ident(_)))
                {
                    self.scanner.entry_mut(prop).plain_writes += 1;
                } else {
                    self.scanner.exclude_prop_and_base(prop);
                }
                self.visit_expr(rhs);
            }
        }
    }

    fn scan_object_entries(&mut self, entries: &[(jsast::PropKey, Expr)], hoistable: bool) {
        let mut dup_keys = BTreeSet::new();
        if entries.len() > 1 {
            let mut seen_keys = BTreeSet::new();
            for (k, _) in entries {
                let ks = k.as_str();
                if !seen_keys.insert(ks) {
                    dup_keys.insert(ks);
                }
            }
        }
        for (k, val) in entries {
            let k = k.as_str();
            if is_fixed_blacklisted_prop(k) || dup_keys.contains(k) {
                self.scanner.exclude_prop_and_base(k);
                self.visit_expr(val);
                continue;
            }
            if let Some(packed) = classify_prop_rhs(val, k) {
                collect_packed_fallback_exclusions(
                    val,
                    &packed,
                    k,
                    &mut self.scanner.conditional_exclusions,
                );
            }
            self.scan_prop_rhs(k, val, hoistable);
        }
    }
}

impl Visit for BigIntPropStmtScan<'_, '_> {
    fn visit_stmt(&mut self, stmt: &Stmt) {
        match stmt {
            Stmt::FunctionDecl { params, body, .. } => {
                let inner_temps = collect_fn_unpack_temps(params, body);
                BigIntPropStmtScan {
                    scanner: self.scanner,
                    temp_props: &inner_temps,
                    item_retained: self.item_retained,
                    in_hoistable_fn: true,
                }
                .visit_stmts(body);
            }
            Stmt::ExprStmt(Expr::Assign(lhs, rhs)) => match lhs {
                AssignTarget::Ident(v) => {
                    if let Some(obj) = self.temp_prop_load(v, rhs) {
                        self.visit_expr(obj);
                    } else if let Expr::Object(entries) = rhs.as_ref() {
                        self.scan_object_entries(entries, self.in_hoistable_fn);
                    } else {
                        self.visit_assign_target(lhs);
                        self.visit_expr(rhs);
                    }
                }
                AssignTarget::Member {
                    object: lhs_obj,
                    prop: k,
                } => {
                    self.visit_expr(lhs_obj);
                    if is_pure_obj(lhs_obj) {
                        self.scan_prop_rhs(k.as_str(), rhs, self.in_hoistable_fn);
                    } else {
                        self.scanner.exclude_prop_and_base(k.as_str());
                        self.visit_expr(rhs);
                    }
                }
                AssignTarget::Index(..) => {
                    self.visit_assign_target(lhs);
                    self.visit_expr(rhs);
                }
            },
            Stmt::Let(n, Some(rhs)) => {
                if let Some(obj) = self.temp_prop_load(n, rhs) {
                    self.visit_expr(obj);
                } else if let Expr::Object(entries) = rhs {
                    self.scan_object_entries(entries, self.in_hoistable_fn);
                } else {
                    self.visit_expr(rhs);
                }
            }
            Stmt::Return(Some(Expr::Object(entries))) => {
                self.scan_object_entries(entries, self.in_hoistable_fn);
            }
            Stmt::Lets(decls) => {
                for (n, init) in decls {
                    if let Some(e) = init {
                        if let Some(obj) = self.temp_prop_load(n, e) {
                            self.visit_expr(obj);
                        } else {
                            self.visit_expr(e);
                        }
                    }
                }
            }
            _ => walk_stmt(self, stmt),
        }
    }

    fn visit_assign_target(&mut self, target: &AssignTarget) {
        if let AssignTarget::Member {
            object: obj,
            prop: k,
        } = target
        {
            self.scanner.exclude_prop_and_base(k.as_str());
            self.visit_expr(obj);
            return;
        }
        walk_assign_target(self, target);
    }

    fn visit_expr(&mut self, expr: &Expr) {
        if let Some((part, inner)) = match_unpack_bigint_part(expr) {
            match inner {
                Expr::Member(obj, k) if is_pure_obj(obj) => {
                    let st = self.scanner.entry_mut(k);
                    st.unpack_reads += 1;
                    if part.is_upper_128() {
                        st.needs_quad = true;
                    }
                    self.visit_expr(obj);
                    return;
                }
                Expr::Ident(v) => {
                    if let Some(prop) = self.temp_props.get(v) {
                        let st = self.scanner.entry_mut(prop);
                        st.unpack_reads += 1;
                        if part.is_upper_128() {
                            st.needs_quad = true;
                        }
                        return;
                    }
                }
                _ => {}
            }
        }
        match expr {
            Expr::Str(s) => self.scanner.exclude_prop_and_base(s),
            Expr::Object(entries) => {
                self.scan_object_entries(entries, false);
            }
            Expr::Binary(op, l, r) => {
                let numeric_only = matches!(op, BinOp::UShr)
                    || matches!(l.as_ref(), Expr::Num(_) | Expr::Str(_) | Expr::Bool(_))
                    || matches!(r.as_ref(), Expr::Num(_) | Expr::Str(_) | Expr::Bool(_));
                if numeric_only {
                    self.exclude_member_if_direct(l);
                    self.exclude_member_if_direct(r);
                }
                self.visit_expr(l);
                self.visit_expr(r);
            }
            Expr::Index(obj, idx) => {
                self.exclude_member_if_direct(idx);
                self.visit_expr(obj);
                self.visit_expr(idx);
            }
            Expr::Call(callee, args) => {
                let non_bigint_arg = match callee.as_ref() {
                    Expr::Ident(n) if matches!(n.as_str(), "BigInt" | "Number" | "String") => true,
                    Expr::Member(o, _) if matches!(o.as_ref(), Expr::Ident(n) if n == "Math") => {
                        true
                    }
                    _ => false,
                };
                if non_bigint_arg {
                    for arg in args {
                        self.exclude_member_if_direct(arg.expr());
                    }
                }
                self.visit_expr(callee);
                for arg in args {
                    self.visit_expr(arg.expr());
                }
            }
            Expr::Member(obj, k) => {
                if self.item_retained && is_pure_obj(obj) {
                    self.scanner.entry_mut(k).plain_reads += 1;
                } else {
                    self.scanner.exclude_prop_and_base(k);
                }
                self.visit_expr(obj);
            }
            Expr::Arrow(params, body) => match body {
                ArrowBody::Expr(b) => {
                    let empty = BTreeMap::new();
                    BigIntPropStmtScan {
                        scanner: self.scanner,
                        temp_props: &empty,
                        item_retained: self.item_retained,
                        in_hoistable_fn: false,
                    }
                    .visit_expr(b);
                }
                ArrowBody::Block(stmts) => {
                    let inner_temps = collect_fn_unpack_temps(params, stmts);
                    BigIntPropStmtScan {
                        scanner: self.scanner,
                        temp_props: &inner_temps,
                        item_retained: self.item_retained,
                        in_hoistable_fn: true,
                    }
                    .visit_stmts(stmts);
                }
            },
            _ => walk_expr(self, expr),
        }
    }
}

fn collect_all_idents_in_stmts(params: &[String], body: &[Stmt]) -> BTreeSet<String> {
    struct Collector(BTreeSet<String>);
    impl Visit for Collector {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            match stmt {
                Stmt::Let(n, _) | Stmt::Const(n, _) => {
                    self.0.insert(n.clone());
                }
                Stmt::Lets(decls) => {
                    for (n, _) in decls {
                        self.0.insert(n.clone());
                    }
                }
                Stmt::TryCatch { binding, .. } => {
                    self.0.insert(binding.clone());
                }
                Stmt::FunctionDecl { name, params, .. } => {
                    self.0.insert(name.clone());
                    self.0.extend(params.iter().cloned());
                }
                _ => {}
            }
            walk_stmt(self, stmt);
        }
        fn visit_assign_target(&mut self, target: &AssignTarget) {
            if let AssignTarget::Ident(n) = target {
                self.0.insert(n.clone());
            }
            walk_assign_target(self, target);
        }
        fn visit_expr(&mut self, expr: &Expr) {
            match expr {
                Expr::Ident(n) => {
                    self.0.insert(n.clone());
                }
                Expr::Arrow(params, _) => {
                    self.0.extend(params.iter().cloned());
                }
                _ => {}
            }
            walk_expr(self, expr);
        }
    }
    let mut c = Collector(params.iter().cloned().collect());
    c.visit_stmts(body);
    c.0
}

/// Facts about function-local bindings declared once in `body` (never a parameter, never
/// shadowed, never captured/referenced inside a nested function/arrow, and read exactly once
/// across the entire function body) when the body contains no verbatim `Expr::Raw` nodes.
#[derive(Default)]
struct SingleReadLocals {
    /// Bindings (`let`/`const` anywhere at function scope, depth 0 of nested fns) read once.
    read_once: BTreeSet<String>,
    /// Subset of `read_once` with zero `Assign`/`CompoundAssign` writes (safe to drop `let`/`const`).
    read_once_no_assign: BTreeSet<String>,
}

fn collect_single_read_locals(params: &[String], body: &[Stmt]) -> SingleReadLocals {
    let param_set: BTreeSet<&str> = params.iter().map(String::as_str).collect();

    struct Scanner<'a> {
        param_set: &'a BTreeSet<&'a str>,
        nested_depth: usize,
        has_raw: bool,
        fn_decls: BTreeSet<String>,
        decl_counts: BTreeMap<String, usize>,
        read_counts: BTreeMap<String, usize>,
        assign_counts: BTreeMap<String, usize>,
        captured: BTreeSet<String>,
    }

    impl Scanner<'_> {
        fn note_decl(&mut self, name: &str, is_var_decl: bool) {
            *self.decl_counts.entry(name.to_owned()).or_insert(0) += 1;
            if is_var_decl && self.nested_depth == 0 && !self.param_set.contains(name) {
                self.fn_decls.insert(name.to_owned());
            }
        }
        fn note_read(&mut self, name: &str) {
            *self.read_counts.entry(name.to_owned()).or_insert(0) += 1;
            if self.nested_depth > 0 {
                self.captured.insert(name.to_owned());
            }
        }
    }

    impl Visit for Scanner<'_> {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            if self.has_raw {
                return;
            }
            match stmt {
                Stmt::Let(n, init) => {
                    self.note_decl(n, true);
                    if let Some(e) = init {
                        self.visit_expr(e);
                    }
                }
                Stmt::Lets(decls) => {
                    for (n, init) in decls {
                        self.note_decl(n, true);
                        if let Some(e) = init {
                            self.visit_expr(e);
                        }
                    }
                }
                Stmt::Const(n, init) => {
                    self.note_decl(n, true);
                    self.visit_expr(init);
                }
                Stmt::TryCatch {
                    body,
                    binding,
                    handler,
                } => {
                    self.note_decl(binding, false);
                    self.visit_stmts(body);
                    self.visit_stmts(handler);
                }
                Stmt::FunctionDecl {
                    name,
                    params: fn_params,
                    body,
                    ..
                } => {
                    self.note_decl(name, false);
                    for p in fn_params {
                        self.note_decl(p, false);
                    }
                    self.nested_depth += 1;
                    self.visit_stmts(body);
                    self.nested_depth -= 1;
                }
                _ => walk_stmt(self, stmt),
            }
        }

        fn visit_assign_target(&mut self, target: &AssignTarget) {
            if let AssignTarget::Ident(n) = target {
                *self.assign_counts.entry(n.clone()).or_insert(0) += 1;
                if self.nested_depth > 0 {
                    self.captured.insert(n.clone());
                }
            }
            walk_assign_target(self, target);
        }

        fn visit_expr(&mut self, expr: &Expr) {
            if self.has_raw {
                return;
            }
            match expr {
                Expr::Ident(n) => self.note_read(n),
                Expr::CompoundAssign(_, target, rhs) => {
                    if let AssignTarget::Ident(n) = target {
                        self.note_read(n);
                    }
                    self.visit_assign_target(target);
                    self.visit_expr(rhs);
                }
                Expr::Arrow(arrow_params, arrow_body) => {
                    for p in arrow_params {
                        self.note_decl(p, false);
                    }
                    self.nested_depth += 1;
                    match arrow_body {
                        ArrowBody::Expr(e) => self.visit_expr(e),
                        ArrowBody::Block(stmts) => self.visit_stmts(stmts),
                    }
                    self.nested_depth -= 1;
                }
                Expr::Raw(_) => {
                    self.has_raw = true;
                }
                _ => walk_expr(self, expr),
            }
        }
    }

    let mut scanner = Scanner {
        param_set: &param_set,
        nested_depth: 0,
        has_raw: false,
        fn_decls: BTreeSet::new(),
        decl_counts: BTreeMap::new(),
        read_counts: BTreeMap::new(),
        assign_counts: BTreeMap::new(),
        captured: BTreeSet::new(),
    };
    scanner.visit_stmts(body);
    if scanner.has_raw {
        return SingleReadLocals::default();
    }
    let mut out = SingleReadLocals::default();
    for n in scanner.fn_decls {
        if scanner.decl_counts.get(&n) == Some(&1)
            && scanner.read_counts.get(&n) == Some(&1)
            && !scanner.captured.contains(&n)
        {
            if scanner.assign_counts.get(&n).copied().unwrap_or(0) == 0 {
                out.read_once_no_assign.insert(n.clone());
            }
            out.read_once.insert(n);
        }
    }
    out
}

/// Strictly pure local arithmetic/BigInt-pack expression with zero property reads, index reads,
/// assignments, or general calls so limb writes to `lhs_obj.prop$l*` cannot alias or reorder any
/// load or observable effect.
fn expr_is_pure_local_pack(expr: &Expr) -> bool {
    match expr {
        Expr::Num(_)
        | Expr::BigInt(_)
        | Expr::Bool(_)
        | Expr::Undefined
        | Expr::Null
        | Expr::Ident(_) => true,
        Expr::Unary(_, inner) => expr_is_pure_local_pack(inner),
        Expr::Binary(_, l, r) => expr_is_pure_local_pack(l) && expr_is_pure_local_pack(r),
        Expr::Cond(c, t, e) => {
            expr_is_pure_local_pack(c) && expr_is_pure_local_pack(t) && expr_is_pure_local_pack(e)
        }
        Expr::Call(callee, args) => {
            let is_bigint_ctor = matches!(&**callee, Expr::Ident(n) if n == "BigInt")
                || matches!(
                    &**callee,
                    Expr::Member(obj, prop)
                        if matches!(&**obj, Expr::Ident(n) if n == "BigInt")
                            && matches!(prop.as_str(), "asUintN" | "asIntN")
                );
            is_bigint_ctor
                && args.iter().all(|a| match a {
                    jsast::ArgOrElem::Value(e) => expr_is_pure_local_pack(e),
                    jsast::ArgOrElem::Spread(_) => false,
                })
        }
        _ => false,
    }
}

fn pack_limbs_to_i32_exprs(spec: SplitSpec, limbs: PackLimbs<'_>) -> Vec<Expr> {
    match (spec.quad, limbs) {
        (false, PackLimbs::OneUnsigned(a)) => {
            vec![to_clean_i32_expr(a.clone()), jsast::num(0.0)]
        }
        (true, PackLimbs::OneUnsigned(a)) => vec![
            to_clean_i32_expr(a.clone()),
            jsast::num(0.0),
            jsast::num(0.0),
            jsast::num(0.0),
        ],
        (false, PackLimbs::Two { l0, l1, .. }) => {
            vec![to_clean_i32_expr(l0.clone()), to_clean_i32_expr(l1.clone())]
        }
        (true, PackLimbs::Two { l0, l1, .. }) => vec![
            to_clean_i32_expr(l0.clone()),
            to_clean_i32_expr(l1.clone()),
            jsast::num(0.0),
            jsast::num(0.0),
        ],
        (true, PackLimbs::Four(ls)) => ls
            .into_iter()
            .map(|e| to_clean_i32_expr(e.clone()))
            .collect(),
        (false, PackLimbs::Four(_)) => unreachable!("64-bit prop cannot have 4-limb pack"),
    }
}

struct BigIntPropRewriter<'a> {
    split_props: &'a BTreeMap<String, SplitSpec>,
    allow_bigint: bool,
    temp_props: BTreeMap<String, String>,
    used_idents: BTreeSet<String>,
    single_read_locals: SingleReadLocals,
    added_temps: Vec<String>,
    next_temp_id: usize,
    changed: bool,
}

impl BigIntPropRewriter<'_> {
    fn alloc_temp(&mut self) -> String {
        loop {
            let name = format!("$bp{}", self.next_temp_id);
            self.next_temp_id += 1;
            if self.used_idents.insert(name.clone()) {
                self.added_temps.push(name.clone());
                return name;
            }
        }
    }

    fn visit_fn_scope(
        &mut self,
        params: &[String],
        body: &mut Vec<Stmt>,
        next_temps: BTreeMap<String, String>,
    ) {
        let prev_temps = std::mem::replace(&mut self.temp_props, next_temps);
        let prev_idents = std::mem::replace(
            &mut self.used_idents,
            collect_all_idents_in_stmts(params, body),
        );
        let prev_single = std::mem::replace(
            &mut self.single_read_locals,
            collect_single_read_locals(params, body),
        );
        let prev_added = std::mem::take(&mut self.added_temps);
        let prev_id = std::mem::replace(&mut self.next_temp_id, 0);
        self.visit_block_mut(body);
        let new_temps = std::mem::replace(&mut self.added_temps, prev_added);
        self.temp_props = prev_temps;
        self.used_idents = prev_idents;
        self.single_read_locals = prev_single;
        self.next_temp_id = prev_id;
        if !new_temps.is_empty() {
            let decls: Vec<(String, Option<Expr>)> =
                new_temps.into_iter().map(|n| (n, None)).collect();
            if let Some(Stmt::Lets(existing)) = body.first_mut() {
                existing.extend(decls);
            } else {
                body.insert(0, Stmt::Lets(decls));
            }
        }
    }

    fn with_temp_props<F: FnOnce(&mut Self)>(&mut self, next: BTreeMap<String, String>, f: F) {
        let prev = std::mem::replace(&mut self.temp_props, next);
        f(self);
        self.temp_props = prev;
    }

    fn split_packed_or_ident_rhs(
        &mut self,
        expr: Expr,
        prop: &str,
        spec: SplitSpec,
    ) -> Option<Vec<Expr>> {
        if let Some(c) = parse_bigint_const_128(&expr) {
            return Some(if spec.quad {
                c.limbs
                    .into_iter()
                    .map(|v| jsast::num(f64::from(v)))
                    .collect()
            } else {
                vec![
                    jsast::num(f64::from(c.limbs[0])),
                    jsast::num(f64::from(c.limbs[1])),
                ]
            });
        }
        if let Some(limbs) = extract_pack_bigint_limbs(&expr) {
            let mut out = pack_limbs_to_i32_exprs(spec, limbs);
            self.with_temp_props(BTreeMap::new(), |this| {
                for limb in &mut out {
                    this.visit_expr_mut(limb);
                }
            });
            return Some(out);
        }
        if let Expr::Member(mut obj, k) = expr {
            if k == prop
                || self
                    .split_props
                    .get(&k)
                    .is_some_and(|rhs_spec| rhs_spec.quad == spec.quad && is_pure_obj(&obj))
            {
                self.with_temp_props(BTreeMap::new(), |this| {
                    this.visit_expr_mut(&mut obj);
                });
                return Some(
                    spec.suffixes()
                        .iter()
                        .map(|s| Expr::Member(obj.clone(), format!("{k}{s}")))
                        .collect(),
                );
            }
            return None;
        }
        if let Expr::Ident(v) = expr {
            let shifts: &[u32] = if spec.quad {
                &[0, 32, 64, 96]
            } else {
                &[0, 32]
            };
            return Some(
                shifts
                    .iter()
                    .map(|&sh| unpack_bigint_var_limb(&v, sh, self.allow_bigint))
                    .collect(),
            );
        }
        None
    }

    fn unpack_temp_to_limbs(&self, tmp: &str, spec: SplitSpec) -> Vec<Expr> {
        let shifts: &[u32] = if spec.quad {
            &[0, 32, 64, 96]
        } else {
            &[0, 32]
        };
        shifts
            .iter()
            .map(|&sh| unpack_bigint_var_limb(tmp, sh, self.allow_bigint))
            .collect()
    }

    fn expand_object_lit_with_hoists(
        &mut self,
        entries: Vec<(jsast::PropKey, Expr)>,
        out: &mut Vec<Stmt>,
    ) -> Expr {
        let needs_temp = |k: &str, v: &Expr| -> bool {
            let Some(&spec) = self.split_props.get(k) else {
                return false;
            };
            if parse_bigint_const_128(v).is_some()
                || extract_pack_bigint_limbs(v).is_some()
                || matches!(v, Expr::Ident(_))
            {
                return false;
            }
            if let Expr::Member(obj, rhs_k) = v {
                if rhs_k == k
                    || self
                        .split_props
                        .get(rhs_k)
                        .is_some_and(|rs| rs.quad == spec.quad && is_pure_obj(obj))
                {
                    return false;
                }
            }
            true
        };

        let last_hoist = entries.iter().rposition(|(k, v)| needs_temp(k.as_str(), v));

        let mut new_entries = Vec::with_capacity(entries.len() + 4);
        for (idx, (k, mut v)) in entries.into_iter().enumerate() {
            if let Some(&spec) = self.split_props.get(k.as_str()) {
                let k_str = k.as_str();
                self.changed = true;
                if let Some(limbs) = self.split_packed_or_ident_rhs(v.clone(), k_str, spec) {
                    if last_hoist.is_some_and(|lh| idx < lh) {
                        for (suf, limb) in spec.suffixes().iter().zip(limbs) {
                            if is_pure_literal(&limb) {
                                new_entries.push((
                                    jsast::PropKey::from_raw(format!("{k_str}{suf}")),
                                    limb,
                                ));
                            } else {
                                let tmp = self.alloc_temp();
                                out.push(Stmt::ExprStmt(jsast::assign(
                                    AssignTarget::ident(tmp.clone()),
                                    limb,
                                )));
                                new_entries.push((
                                    jsast::PropKey::from_raw(format!("{k_str}{suf}")),
                                    jsast::id(tmp),
                                ));
                            }
                        }
                    } else {
                        for (suf, limb) in spec.suffixes().iter().zip(limbs) {
                            new_entries
                                .push((jsast::PropKey::from_raw(format!("{k_str}{suf}")), limb));
                        }
                    }
                } else {
                    self.visit_expr_mut(&mut v);
                    let tmp = self.alloc_temp();
                    out.push(Stmt::ExprStmt(jsast::assign(
                        AssignTarget::ident(tmp.clone()),
                        v,
                    )));
                    let limbs = self.unpack_temp_to_limbs(&tmp, spec);
                    for (suf, limb) in spec.suffixes().iter().zip(limbs) {
                        new_entries.push((jsast::PropKey::from_raw(format!("{k_str}{suf}")), limb));
                    }
                }
            } else {
                self.visit_expr_mut(&mut v);
                if last_hoist.is_some_and(|lh| idx < lh) && !is_pure_literal(&v) {
                    let tmp = self.alloc_temp();
                    out.push(Stmt::ExprStmt(jsast::assign(
                        AssignTarget::ident(tmp.clone()),
                        v,
                    )));
                    new_entries.push((k, jsast::id(tmp)));
                } else {
                    new_entries.push((k, v));
                }
            }
        }
        Expr::Object(new_entries)
    }

    fn split_temp_decl_init(
        &mut self,
        name: &str,
        prop: &str,
        spec: SplitSpec,
        init: Option<Expr>,
    ) -> Vec<(String, Option<Expr>)> {
        self.changed = true;
        match init {
            None => spec
                .suffixes()
                .iter()
                .map(|s| (format!("{name}{s}"), None))
                .collect(),
            Some(Expr::Member(mut obj, _)) => {
                self.visit_expr_mut(&mut obj);
                spec.suffixes()
                    .iter()
                    .map(|s| {
                        (
                            format!("{name}{s}"),
                            Some(Expr::Member(obj.clone(), format!("{prop}{s}"))),
                        )
                    })
                    .collect()
            }
            Some(_) => unreachable!("validated temp init"),
        }
    }

    /// Expands statement forms that split into multiple statements into `out`.
    /// Returns `None` if `stmt` was expanded and pushed into `out`, or `Some(stmt)` otherwise.
    fn try_expand_stmt(&mut self, stmt: Stmt, out: &mut Vec<Stmt>) -> Option<Stmt> {
        match stmt {
            Stmt::Let(n, init) => {
                if let Some((p, spec)) = self
                    .temp_props
                    .get(&n)
                    .and_then(|p| self.split_props.get(p).map(|&s| (p.clone(), s)))
                {
                    let had_init = init.is_some();
                    let decls = self.split_temp_decl_init(&n, &p, spec, init);
                    if had_init {
                        for (dn, di) in decls {
                            out.push(Stmt::Let(dn, di));
                        }
                    } else {
                        out.push(Stmt::Lets(decls));
                    }
                    return None;
                }
                if let Some(Expr::Object(entries)) = init {
                    if entries
                        .iter()
                        .any(|(k, _)| self.split_props.contains_key(k.as_str()))
                    {
                        let new_obj = self.expand_object_lit_with_hoists(entries, out);
                        out.push(Stmt::Let(n, Some(new_obj)));
                        return None;
                    }
                    return Some(Stmt::Let(n, Some(Expr::Object(entries))));
                }
                Some(Stmt::Let(n, init))
            }
            Stmt::Return(Some(Expr::Object(entries))) => {
                if entries
                    .iter()
                    .any(|(k, _)| self.split_props.contains_key(k.as_str()))
                {
                    let new_obj = self.expand_object_lit_with_hoists(entries, out);
                    out.push(Stmt::Return(Some(new_obj)));
                    return None;
                }
                Some(Stmt::Return(Some(Expr::Object(entries))))
            }
            Stmt::ExprStmt(Expr::Assign(lhs, rhs)) => match (&lhs, &*rhs) {
                (AssignTarget::Ident(v), Expr::Member(obj, k))
                    if self.temp_props.get(v).is_some_and(|p| p == k)
                        && self.split_props.contains_key(k) =>
                {
                    let spec = self.split_props[k];
                    let mut obj_cloned = (**obj).clone();
                    self.visit_expr_mut(&mut obj_cloned);
                    self.changed = true;
                    for suf in spec.suffixes() {
                        out.push(Stmt::ExprStmt(jsast::assign(
                            AssignTarget::ident(format!("{v}{suf}")),
                            Expr::Member(Box::new(obj_cloned.clone()), format!("{k}{suf}")),
                        )));
                    }
                    None
                }
                (AssignTarget::Ident(_), Expr::Object(entries))
                    if entries
                        .iter()
                        .any(|(k, _)| self.split_props.contains_key(k.as_str())) =>
                {
                    let Expr::Object(entries) = *rhs else {
                        unreachable!()
                    };
                    let new_obj = self.expand_object_lit_with_hoists(entries, out);
                    out.push(Stmt::ExprStmt(Expr::Assign(lhs, Box::new(new_obj))));
                    None
                }
                (
                    AssignTarget::Member {
                        object: lhs_obj,
                        prop: k,
                    },
                    _,
                ) if self.split_props.contains_key(k.as_str()) => {
                    let spec = self.split_props[k.as_str()];
                    let mut lhs_obj = (**lhs_obj).clone();
                    self.visit_expr_mut(&mut lhs_obj);
                    let prop = k.as_str().to_owned();
                    let rhs_val = *rhs;
                    self.changed = true;
                    let can_inline_ident = matches!(&rhs_val, Expr::Ident(v) if !ast_util::expr_mentions_ident(&lhs_obj, v));
                    let limbs = if can_inline_ident || !matches!(&rhs_val, Expr::Ident(_)) {
                        self.split_packed_or_ident_rhs(rhs_val.clone(), &prop, spec)
                    } else {
                        None
                    };
                    let limbs = if let Some(limbs) = limbs {
                        limbs
                    } else {
                        let mut eval_rhs = rhs_val;
                        self.visit_expr_mut(&mut eval_rhs);
                        if expr_is_pure_local_pack(&eval_rhs)
                            && extract_pack_bigint_limbs(&eval_rhs).is_some_and(|limbs| {
                                spec.quad || !matches!(limbs, PackLimbs::Four(_))
                            })
                        {
                            pack_limbs_to_i32_exprs(
                                spec,
                                extract_pack_bigint_limbs(&eval_rhs).expect("checked above"),
                            )
                        } else {
                            let tmp = self.alloc_temp();
                            out.push(Stmt::ExprStmt(jsast::assign(
                                AssignTarget::ident(tmp.clone()),
                                eval_rhs,
                            )));
                            self.unpack_temp_to_limbs(&tmp, spec)
                        }
                    };
                    for (suf, limb) in spec.suffixes().iter().zip(limbs) {
                        let limb_prop = jsast::PropName::try_new(format!("{prop}{suf}"))
                            .expect("suffixed bigint prop is never __proto__");
                        out.push(Stmt::ExprStmt(jsast::assign(
                            AssignTarget::member_prop(lhs_obj.clone(), limb_prop),
                            limb,
                        )));
                    }
                    None
                }
                _ => Some(Stmt::ExprStmt(Expr::Assign(lhs, rhs))),
            },
            other => Some(other),
        }
    }
}

impl VisitMut for BigIntPropRewriter<'_> {
    fn visit_block_mut(&mut self, stmts: &mut Vec<Stmt>) {
        let mut src: Vec<Option<Stmt>> = std::mem::take(stmts).into_iter().map(Some).collect();
        let mut out = Vec::with_capacity(src.len());
        let mut i = 0;
        while i < src.len() {
            let Some(stmt) = src[i].take() else {
                i += 1;
                continue;
            };
            let mut next_idx = i + 1;
            while next_idx < src.len()
                && matches!(
                    src[next_idx].as_ref(),
                    Some(Stmt::Loc(_) | Stmt::Comment(_))
                )
            {
                next_idx += 1;
            }
            let packed_binding: Option<(&str, &Expr, bool)> = match &stmt {
                Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(v), pack_rhs)) => {
                    Some((v.as_str(), pack_rhs.as_ref(), false))
                }
                Stmt::Let(v, Some(pack_rhs)) | Stmt::Const(v, pack_rhs) => {
                    Some((v.as_str(), pack_rhs, true))
                }
                _ => None,
            };
            let can_fuse_packed_temp = next_idx < src.len()
                && packed_binding.is_some_and(|(v, pack_rhs, is_decl)| {
                    let allowed_binding = if is_decl {
                        self.single_read_locals.read_once_no_assign.contains(v)
                    } else {
                        self.single_read_locals.read_once.contains(v)
                    };
                    allowed_binding
                        && !self.temp_props.contains_key(v)
                        && matches!(
                            src[next_idx].as_ref(),
                            Some(Stmt::ExprStmt(Expr::Assign(
                                AssignTarget::Member {
                                    object: lhs_obj,
                                    prop,
                                },
                                rhs_val,
                            ))) if matches!(&**rhs_val, Expr::Ident(v2) if v2 == v)
                                && is_pure_obj(lhs_obj)
                                && !ast_util::expr_mentions_ident(lhs_obj, v)
                                && expr_is_pure_local_pack(pack_rhs)
                                && self.split_props.get(prop.as_str()).is_some_and(|spec| {
                                    extract_pack_bigint_limbs(pack_rhs).is_some_and(|limbs| {
                                        spec.quad || !matches!(limbs, PackLimbs::Four(_))
                                    })
                                })
                        )
                });
            if can_fuse_packed_temp {
                let pack_rhs = match stmt {
                    Stmt::ExprStmt(Expr::Assign(_, pack_rhs)) => pack_rhs,
                    Stmt::Let(_, Some(pack_rhs)) | Stmt::Const(_, pack_rhs) => Box::new(pack_rhs),
                    _ => unreachable!(),
                };
                for marker in src[(i + 1)..next_idx].iter_mut() {
                    if let Some(m) = marker.take() {
                        out.push(m);
                    }
                }
                let Some(Stmt::ExprStmt(Expr::Assign(lhs_target, _))) = src[next_idx].take() else {
                    unreachable!()
                };
                let fused = Stmt::ExprStmt(Expr::Assign(lhs_target, pack_rhs));
                if let Some(mut kept) = self.try_expand_stmt(fused, &mut out) {
                    self.visit_stmt_mut(&mut kept);
                    out.push(kept);
                }
                i = next_idx + 1;
                continue;
            }
            if let Some(mut kept) = self.try_expand_stmt(stmt, &mut out) {
                self.visit_stmt_mut(&mut kept);
                out.push(kept);
            }
            i += 1;
        }
        *stmts = out;
    }

    fn visit_stmt_mut(&mut self, stmt: &mut Stmt) {
        match stmt {
            Stmt::FunctionDecl { params, body, .. } => {
                let inner_temps = collect_fn_unpack_temps(params, body)
                    .into_iter()
                    .filter(|(_, p)| self.split_props.contains_key(p))
                    .collect();
                self.visit_fn_scope(params, body, inner_temps);
            }
            Stmt::Lets(decls) => {
                let mut new_decls = Vec::with_capacity(decls.len());
                for (n, mut init) in std::mem::take(decls) {
                    if let Some((p, spec)) = self
                        .temp_props
                        .get(&n)
                        .and_then(|p| self.split_props.get(p).map(|&s| (p.clone(), s)))
                    {
                        new_decls.extend(self.split_temp_decl_init(&n, &p, spec, init));
                    } else {
                        if let Some(e) = &mut init {
                            self.visit_expr_mut(e);
                        }
                        new_decls.push((n, init));
                    }
                }
                *decls = new_decls;
            }
            _ => jsast::walk_stmt_mut(self, stmt),
        }
    }

    fn visit_expr_mut(&mut self, expr: &mut Expr) {
        if let Some((part, inner)) = match_unpack_bigint_part(expr) {
            match inner {
                Expr::Member(obj, k) => {
                    if let Some(&spec) = self.split_props.get(k) {
                        let suffix = part.suffix(spec.quad);
                        let mut new_obj = (**obj).clone();
                        self.visit_expr_mut(&mut new_obj);
                        *expr = Expr::Member(Box::new(new_obj), format!("{k}{suffix}"));
                        self.changed = true;
                        return;
                    }
                }
                Expr::Ident(v) => {
                    if let Some(&spec) =
                        self.temp_props.get(v).and_then(|p| self.split_props.get(p))
                    {
                        let suffix = part.suffix(spec.quad);
                        *expr = Expr::Ident(format!("{v}{suffix}"));
                        self.changed = true;
                        return;
                    }
                }
                _ => {}
            }
        }
        match expr {
            Expr::Member(obj, k) if self.split_props.contains_key(k) => {
                let spec = self.split_props[k];
                let field = spec
                    .typed
                    .expect("plain read on split property requires typed field proof");
                self.visit_expr_mut(obj);
                *expr = reconstruct_bigint_member(obj, k, field, self.allow_bigint);
                self.changed = true;
            }
            Expr::Object(entries) => {
                let mut new_entries = Vec::with_capacity(entries.len());
                for (k, mut v) in std::mem::take(entries) {
                    if let Some(&spec) = self.split_props.get(k.as_str()) {
                        let k_str = k.as_str();
                        let limbs = self
                            .split_packed_or_ident_rhs(v, k_str, spec)
                            .expect("non-hoistable object literal split prop must be Const/Pack/MemberCopy/Ident");
                        for (suf, limb) in spec.suffixes().iter().zip(limbs) {
                            new_entries
                                .push((jsast::PropKey::from_raw(format!("{k_str}{suf}")), limb));
                        }
                        self.changed = true;
                    } else {
                        self.visit_expr_mut(&mut v);
                        new_entries.push((k, v));
                    }
                }
                *entries = new_entries;
            }
            Expr::Arrow(_, ArrowBody::Expr(b)) => {
                self.with_temp_props(BTreeMap::new(), |this| this.visit_expr_mut(b));
            }
            Expr::Arrow(params, ArrowBody::Block(stmts)) => {
                let inner_temps = collect_fn_unpack_temps(params, stmts)
                    .into_iter()
                    .filter(|(_, p)| self.split_props.contains_key(p))
                    .collect();
                self.visit_fn_scope(params, stmts, inner_temps);
            }
            _ => jsast::walk_expr_mut(self, expr),
        }
    }
}

fn is_pure_literal_const_array(stmt: &Stmt) -> bool {
    let Stmt::Const(_, Expr::Array(elems)) = stmt else {
        return false;
    };
    elems.iter().all(|e| {
        matches!(
            e,
            ArgOrElem::Value(
                Expr::Num(_) | Expr::Str(_) | Expr::Bool(_) | Expr::Null | Expr::Undefined
            )
        )
    })
}

#[cfg(test)]
pub(super) fn split_bigint_props<R: HoistRow>(
    table: &BTreeMap<JsName, LinkItem>,
    live: &BTreeSet<JsName>,
    lowered: &mut [R],
    exclusions: &ProgramExclusions,
    opts: &Opts,
) -> Vec<usize> {
    split_bigint_props_cached(table, live, lowered, exclusions, opts, None)
}

pub(super) fn split_bigint_props_cached<R: HoistRow>(
    table: &BTreeMap<JsName, LinkItem>,
    live: &BTreeSet<JsName>,
    lowered: &mut [R],
    exclusions: &ProgramExclusions,
    opts: &Opts,
    phase_c_cache: Option<&super::super::compile::phase_c_cache::PhaseCAnalysesMemCache>,
) -> Vec<usize> {
    let chunks = par_chunks(lowered.len());
    split_bigint_props_with_chunks(
        table,
        live,
        lowered,
        exclusions,
        opts,
        phase_c_cache,
        &chunks,
    )
}

#[expect(
    clippy::too_many_lines,
    reason = "whole-program BigInt property splitting pass with order-independent parallel scan and per-row hoist_rewrites caching"
)]
fn split_bigint_props_with_chunks<R: HoistRow>(
    table: &BTreeMap<JsName, LinkItem>,
    live: &BTreeSet<JsName>,
    lowered: &mut [R],
    exclusions: &ProgramExclusions,
    opts: &Opts,
    phase_c_cache: Option<&super::super::compile::phase_c_cache::PhaseCAnalysesMemCache>,
    chunks: &[std::ops::Range<usize>],
) -> Vec<usize> {
    let mut base_excluded_tree: BTreeSet<String> = BTreeSet::new();
    for s in exclusions
        .raw_tokens
        .iter()
        .chain(exclusions.raw_strings.iter())
        .chain(exclusions.boundary_fields.iter())
    {
        insert_excluded_prop_and_base(&mut base_excluded_tree, s);
    }
    let mut base_excluded: LookupSet<String> = LookupSet::with_capacity(base_excluded_tree.len());
    for s in base_excluded_tree {
        base_excluded.insert(s);
    }

    let allow_typed_mixed = !matches!(
        opts.profile(),
        Some(mires_object::opts::Profile::ReleaseSize)
    );

    type BigIntScanPartial = (
        Vec<String>,
        Vec<(String, BigIntPropStats)>,
        Vec<(String, String)>,
    );
    let partials: Vec<BigIntScanPartial> = crate::par::map(chunks, |range| {
        let mut scanner = BigIntPropScanner {
            hard_excluded: LookupSet::new(),
            stats: LookupMap::new(),
            conditional_exclusions: BTreeSet::new(),
            track_cache_meta: false,
            member_copy_props: LookupSet::new(),
        };
        let mut cached_excl: LookupSet<&str> = LookupSet::new();
        let mut cached_stats: LookupMap<&str, BigIntPropStats> = LookupMap::new();
        let mut cached_cond: BTreeSet<(&str, &str)> = BTreeSet::new();
        let empty = BTreeMap::new();
        for row in &lowered[range.clone()] {
            if let Some(item) = row.entry().item() {
                if let Some(cached) = item.cached_scan() {
                    let bi = &cached.bigint;
                    for excl in &bi.hard_excluded {
                        cached_excl.insert(excl.as_str());
                    }
                    for (prop, st) in &bi.stats {
                        let entry = cached_stats.entry(prop.as_str()).or_default();
                        entry.unpack_reads += st.unpack_reads;
                        entry.pack_writes += st.pack_writes;
                        entry.plain_reads += st.plain_reads;
                        entry.plain_writes += st.plain_writes;
                        entry.needs_quad |= st.needs_quad;
                        entry.forbids_quad |= st.forbids_quad;
                    }
                    for (outer, inner) in &bi.conditional_exclusions {
                        cached_cond.insert((outer.as_str(), inner.as_str()));
                    }
                    continue;
                }
                if is_pure_literal_const_array(item.decl) {
                    continue;
                }
                scanner.scan_stmt(item.decl, &empty);
            }
        }
        for s in cached_excl.into_sorted_vec() {
            if !scanner.hard_excluded.contains(s) {
                scanner.hard_excluded.insert(s.to_owned());
            }
        }
        for (prop, st) in cached_stats.into_sorted_vec() {
            let entry = scanner.entry_mut(prop);
            entry.unpack_reads += st.unpack_reads;
            entry.pack_writes += st.pack_writes;
            entry.plain_reads += st.plain_reads;
            entry.plain_writes += st.plain_writes;
            entry.needs_quad |= st.needs_quad;
            entry.forbids_quad |= st.forbids_quad;
        }
        for (outer, inner) in cached_cond {
            scanner
                .conditional_exclusions
                .insert((outer.to_owned(), inner.to_owned()));
        }
        (
            scanner.hard_excluded.into_sorted_vec(),
            scanner.stats.into_sorted_vec(),
            scanner.conditional_exclusions.into_iter().collect(),
        )
    });

    let mut hard_excluded = base_excluded;
    let mut combined_stats: BTreeMap<String, BigIntPropStats> = BTreeMap::new();
    let mut cond_edges: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    for (part_excl, part_stats, part_cond) in partials {
        for s in part_excl {
            hard_excluded.insert(s);
        }
        for (prop, st) in part_stats {
            let entry = combined_stats.entry(prop).or_default();
            entry.unpack_reads += st.unpack_reads;
            entry.pack_writes += st.pack_writes;
            entry.plain_reads += st.plain_reads;
            entry.plain_writes += st.plain_writes;
            entry.needs_quad |= st.needs_quad;
            entry.forbids_quad |= st.forbids_quad;
        }
        for (outer, inner) in part_cond {
            cond_edges.entry(outer).or_default().insert(inner);
        }
    }

    // Deterministically compute the least fixpoint of `hard_excluded` under `cond_edges` so
    // transitive exclusions from excluded object keys (`{ foo: (BigInt(x.bar) << 32n) | ... }`)
    // are 100% independent of item ordering and parallel chunk boundaries.
    if !cond_edges.is_empty() {
        let mut queue: std::collections::VecDeque<String> = cond_edges
            .keys()
            .filter(|outer| hard_excluded.contains(outer.as_str()))
            .cloned()
            .collect();
        while let Some(outer) = queue.pop_front() {
            if let Some(deps) = cond_edges.get(&outer) {
                for dep in deps {
                    if !hard_excluded.contains(dep.as_str()) {
                        hard_excluded.insert(dep.clone());
                        if cond_edges.contains_key(dep.as_str()) {
                            queue.push_back(dep.clone());
                        }
                    }
                    if let Some(base) = strip_bigint_limb_suffix(dep) {
                        if !hard_excluded.contains(base) {
                            let base_owned = base.to_owned();
                            hard_excluded.insert(base_owned.clone());
                            if cond_edges.contains_key(base) {
                                queue.push_back(base_owned);
                            }
                        }
                    }
                }
            }
        }
    }

    let needs_typed_fields = allow_typed_mixed
        && combined_stats.iter().any(|(prop, st)| {
            !is_fixed_blacklisted_prop(prop)
                && !hard_excluded.contains(prop.as_str())
                && (st.plain_reads > 0 || st.plain_writes > 0)
                && st.unpack_reads >= 2
                && (st.unpack_reads + st.pack_writes) > st.plain_reads
        });
    let typed_fields = if needs_typed_fields {
        collect_typed_bigint_fields(table, live)
    } else {
        BTreeMap::new()
    };

    let mut split_props: BTreeMap<String, SplitSpec> = BTreeMap::new();
    for (prop, st) in combined_stats {
        if is_fixed_blacklisted_prop(&prop) || hard_excluded.contains(prop.as_str()) {
            continue;
        }
        if st.plain_reads == 0 && st.plain_writes == 0 {
            if st.pack_writes == 0 {
                continue;
            }
            if st.needs_quad && st.forbids_quad {
                continue;
            }
            split_props.insert(
                prop,
                SplitSpec {
                    quad: st.needs_quad,
                    typed: None,
                },
            );
            continue;
        }
        if !allow_typed_mixed {
            continue;
        }
        let Some(&typed) = typed_fields.get(&prop) else {
            continue;
        };
        let quad = typed.is_quad();
        if (!quad && st.needs_quad) || (quad && st.forbids_quad) {
            continue;
        }
        if st.unpack_reads >= 2 && (st.unpack_reads + st.pack_writes) > st.plain_reads {
            split_props.insert(
                prop,
                SplitSpec {
                    quad,
                    typed: Some(typed),
                },
            );
        }
    }

    if split_props.is_empty() {
        return Vec::new();
    }

    let task_rows: Vec<usize> = lowered
        .iter()
        .enumerate()
        .filter_map(|(idx, row)| {
            let item = row.entry().item()?;
            if let Some(cached) = item.cached_scan() {
                let touches_split = cached
                    .bigint
                    .candidate_props
                    .iter()
                    .any(|p| split_props.contains_key(p.as_str()));
                if !touches_split {
                    return None;
                }
            } else if is_pure_literal_const_array(item.decl) {
                return None;
            }
            Some(idx)
        })
        .collect();
    if task_rows.is_empty() {
        return Vec::new();
    }

    let allow_bigint = opts.ecma_target().supports_bigint_literals();
    let cache_keys: Vec<Option<mires_object::jir::hash::Hash128>> = if phase_c_cache.is_some() {
        task_rows
            .iter()
            .map(|&row_idx| {
                let entry = lowered[row_idx].entry();
                let item = entry.item()?;
                let pre_hash = item.cached_stmt_hash()?;
                let scan = item.cached_scan()?;
                let mut h = mires_object::jir::hash::Hasher128::new();
                h.write(b"mires.hoist.bigint_props.v1\0");
                let name = entry.name().as_str();
                h.write(&(name.len() as u64).to_le_bytes());
                h.write(name.as_bytes());
                h.write(&[u8::from(allow_bigint)]);
                h.write(&pre_hash.to_bytes());
                h.write(&(scan.bigint.candidate_props.len() as u64).to_le_bytes());
                for prop in &scan.bigint.candidate_props {
                    h.write(&(prop.len() as u64).to_le_bytes());
                    h.write(prop.as_bytes());
                    match split_props.get(prop.as_str()) {
                        Some(spec) => {
                            let t_tag = match spec.typed {
                                None => 0u8,
                                Some(TypedBigIntField::U64) => 1,
                                Some(TypedBigIntField::I64) => 2,
                                Some(TypedBigIntField::U128) => 3,
                                Some(TypedBigIntField::I128) => 4,
                            };
                            h.write(&[1, u8::from(spec.quad), t_tag]);
                        }
                        None => h.write(&[0]),
                    }
                }
                Some(h.finish())
            })
            .collect()
    } else {
        vec![None; task_rows.len()]
    };

    let mut cached_hits: Vec<
        Option<std::sync::Arc<super::super::compile::phase_c_cache::CachedHoistRewrite>>,
    > = if let Some(cache) = phase_c_cache {
        let present: Vec<mires_object::jir::hash::Hash128> =
            cache_keys.iter().copied().flatten().collect();
        let mut iter = cache.get_hoist_rewrites_batch(&present).into_iter();
        cache_keys
            .iter()
            .map(|k| k.and_then(|_| iter.next().flatten()))
            .collect()
    } else {
        vec![None; task_rows.len()]
    };

    let mut changed_rows: Vec<usize> = Vec::new();
    let mut miss_tasks: Vec<(usize, (usize, Option<mires_object::jir::hash::Hash128>))> =
        Vec::new();
    for (task_pos, &row_idx) in task_rows.iter().enumerate() {
        if let Some(hit) = cached_hits[task_pos].take() {
            if let Some(ref hit_refs) = hit.refs {
                if let Some((_, mut item)) = lowered[row_idx].entry_mut() {
                    item.decl
                        .replace_with_cached_arc(std::sync::Arc::clone(&hit.ast), true);
                    *item.refs = (**hit_refs).clone();
                    changed_rows.push(row_idx);
                    continue;
                }
            }
        }
        miss_tasks.push((row_idx, (task_pos, cache_keys[task_pos])));
    }

    if !miss_tasks.is_empty() {
        let miss_rows: Vec<usize> = miss_tasks.iter().map(|&(row_idx, _)| row_idx).collect();
        let miss_changed: Vec<std::sync::atomic::AtomicBool> = (0..miss_tasks.len())
            .map(|_| std::sync::atomic::AtomicBool::new(false))
            .collect();
        type PendingHoistInsert = std::sync::Mutex<
            Option<(
                mires_object::jir::hash::Hash128,
                std::sync::Arc<super::super::compile::phase_c_cache::CachedHoistRewrite>,
            )>,
        >;
        let pending_inserts: Vec<PendingHoistInsert> = (0..miss_tasks.len())
            .map(|_| std::sync::Mutex::new(None))
            .collect();
        let miss_tasks_with_pos: Vec<(usize, (usize, Option<mires_object::jir::hash::Hash128>))> =
            miss_tasks
                .into_iter()
                .enumerate()
                .map(|(miss_pos, (row_idx, (_, key_opt)))| (row_idx, (miss_pos, key_opt)))
                .collect();
        super::par_for_each_indexed_mut(
            lowered,
            miss_tasks_with_pos,
            |item_name, mut item, (miss_pos, key_opt)| {
                let changed = item.decl.edit_if_changed(|decl| {
                    let mut rewriter = BigIntPropRewriter {
                        split_props: &split_props,
                        allow_bigint,
                        temp_props: BTreeMap::new(),
                        used_idents: BTreeSet::new(),
                        single_read_locals: SingleReadLocals::default(),
                        added_temps: Vec::new(),
                        next_temp_id: 0,
                        changed: false,
                    };
                    rewriter.visit_stmt_mut(decl);
                    rewriter.changed
                });
                if changed {
                    *item.refs = super::super::compile::refs_of(item.decl.as_stmt(), item_name);
                    miss_changed[miss_pos].store(true, std::sync::atomic::Ordering::Relaxed);
                    if let (Some(key), Some(stmt_arc)) = (key_opt, item.decl.as_stmt_arc().cloned())
                    {
                        let ast = std::sync::Arc::new(
                            super::super::compile::phase_c_cache::CachedRetainedAst::build(
                                stmt_arc,
                                allow_bigint,
                                false,
                                false,
                            ),
                        );
                        item.decl.attach_cached_ast(std::sync::Arc::clone(&ast));
                        *pending_inserts[miss_pos]
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some((
                            key,
                            std::sync::Arc::new(
                                super::super::compile::phase_c_cache::CachedHoistRewrite {
                                    ast,
                                    refs: Some(std::sync::Arc::new(item.refs.clone())),
                                },
                            ),
                        ));
                    }
                }
            },
        );
        let mut to_cache = Vec::new();
        for (miss_pos, row_idx) in miss_rows.into_iter().enumerate() {
            if miss_changed[miss_pos].load(std::sync::atomic::Ordering::Relaxed) {
                changed_rows.push(row_idx);
            }
            if let Some(ins) = pending_inserts[miss_pos]
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .take()
            {
                to_cache.push(ins);
            }
        }
        if let (Some(cache), false) = (phase_c_cache, to_cache.is_empty()) {
            cache.insert_hoist_rewrites_batch(to_cache);
        }
        changed_rows.sort_unstable();
    }
    changed_rows
}

// =============================================================================================
// Whole-program read-only `BigInt` lookup-table constant-index folding (`K64[0..79]`, etc.)
// =============================================================================================

fn is_es2018_bigint_guard(cond: &Expr) -> bool {
    matches!(
        cond,
        Expr::Binary(BinOp::StrictEq, lhs, rhs)
            if matches!(
                lhs.as_ref(),
                Expr::Unary(UnOp::TypeOf, id)
                    if matches!(id.as_ref(), Expr::Ident(n) if n == "BigInt")
            ) && matches!(rhs.as_ref(), Expr::Str(s) if s == "function")
    )
}

fn unwrap_top_level_fn_like(stmt: &Stmt) -> Option<(&str, &[String], &[Stmt])> {
    match stmt {
        Stmt::FunctionDecl { name, params, body } => Some((name.as_str(), params, body)),
        Stmt::Const(name, init) | Stmt::Let(name, Some(init)) => match init {
            Expr::Arrow(params, ArrowBody::Block(body)) => Some((name.as_str(), params, body)),
            Expr::Cond(cond, then_e, else_e)
                if is_es2018_bigint_guard(cond) && matches!(else_e.as_ref(), Expr::Undefined) =>
            {
                match then_e.as_ref() {
                    Expr::Arrow(params, ArrowBody::Block(body)) => {
                        Some((name.as_str(), params, body))
                    }
                    _ => None,
                }
            }
            _ => None,
        },
        _ => None,
    }
}

fn unwrap_top_level_fn_like_mut(stmt: &mut Stmt) -> Option<(&str, &[String], &mut Vec<Stmt>)> {
    match stmt {
        Stmt::FunctionDecl { name, params, body } => Some((name.as_str(), params, body)),
        Stmt::Const(name, init) | Stmt::Let(name, Some(init)) => match init {
            Expr::Arrow(params, ArrowBody::Block(body)) => Some((name.as_str(), params, body)),
            Expr::Cond(cond, then_e, else_e)
                if is_es2018_bigint_guard(cond) && matches!(else_e.as_ref(), Expr::Undefined) =>
            {
                match then_e.as_mut() {
                    Expr::Arrow(params, ArrowBody::Block(body)) => {
                        Some((name.as_str(), params, body))
                    }
                    _ => None,
                }
            }
            _ => None,
        },
        _ => None,
    }
}

/// Per-function lexical safety facts for forward table-alias / constant-element tracking.
struct FnLocalSafety {
    /// Top-level `let`/`const` bindings declared once, never shadowed in inner blocks/catch/fn,
    /// never captured by nested closures/arrows, and never mentioned in `Raw` JS.
    trackable_locals: BTreeSet<String>,
    /// Every identifier lexically bound anywhere in `(fn_name, params, body)`.
    all_bound_idents: BTreeSet<String>,
    /// Tokens appearing inside any `Expr::Raw` within `body`.
    raw_tokens: BTreeSet<String>,
}

struct LocalSafetyScan<'a> {
    all_bound: &'a mut BTreeSet<String>,
    disqualified: BTreeSet<String>,
    raw_tokens: BTreeSet<String>,
    depth: usize,
    in_closure: bool,
}

impl LocalSafetyScan<'_> {
    fn record_raw(&mut self, text: &str) {
        let mut toks = BTreeSet::new();
        let mut dummy = BTreeSet::new();
        collect_js_text_tokens_and_strings(text, &mut toks, &mut dummy);
        for tok in toks {
            self.disqualified.insert(tok.clone());
            self.raw_tokens.insert(tok);
        }
    }

    fn record_decl(&mut self, name: &str) {
        self.all_bound.insert(name.to_owned());
        if self.depth > 0 || self.in_closure {
            self.disqualified.insert(name.to_owned());
        }
    }
}

impl Visit for LocalSafetyScan<'_> {
    fn visit_stmt(&mut self, stmt: &Stmt) {
        match stmt {
            Stmt::Let(n, init) => {
                self.record_decl(n);
                if let Some(e) = init {
                    self.visit_expr(e);
                }
            }
            Stmt::Lets(decls) => {
                for (n, init) in decls {
                    self.record_decl(n);
                    if let Some(e) = init {
                        self.visit_expr(e);
                    }
                }
            }
            Stmt::Const(n, e) => {
                self.record_decl(n);
                self.visit_expr(e);
            }
            Stmt::TryCatch {
                body,
                binding,
                handler,
            } => {
                self.all_bound.insert(binding.clone());
                self.disqualified.insert(binding.clone());
                self.depth += 1;
                self.visit_stmts(body);
                self.visit_stmts(handler);
                self.depth -= 1;
            }
            Stmt::FunctionDecl { name, params, body } => {
                self.all_bound.insert(name.clone());
                self.disqualified.insert(name.clone());
                for p in params {
                    self.all_bound.insert(p.clone());
                    self.disqualified.insert(p.clone());
                }
                let prev_closure = self.in_closure;
                self.in_closure = true;
                self.depth += 1;
                self.visit_stmts(body);
                self.depth -= 1;
                self.in_closure = prev_closure;
            }
            Stmt::If(test, tb, eb) => {
                self.visit_expr(test);
                self.depth += 1;
                self.visit_stmts(tb);
                if let Some(e) = eb {
                    self.visit_stmts(e);
                }
                self.depth -= 1;
            }
            Stmt::Switch(disc, cases) => {
                self.visit_expr(disc);
                self.depth += 1;
                for case in cases {
                    for t in case.tests() {
                        self.visit_expr(t);
                    }
                    self.visit_stmts(case.body());
                }
                self.depth -= 1;
            }
            Stmt::While(test, b) => {
                self.visit_expr(test);
                self.depth += 1;
                self.visit_stmts(b);
                self.depth -= 1;
            }
            Stmt::LoopForever(b) | Stmt::Block(b) => {
                self.depth += 1;
                self.visit_stmts(b);
                self.depth -= 1;
            }
            Stmt::Labeled(_, inner) => {
                self.depth += 1;
                self.visit_stmt(inner);
                self.depth -= 1;
            }
            _ => walk_stmt(self, stmt),
        }
    }

    fn visit_assign_target(&mut self, target: &AssignTarget) {
        if self.in_closure {
            if let AssignTarget::Ident(id) = target {
                self.disqualified.insert(id.clone());
            }
        }
        walk_assign_target(self, target);
    }

    fn visit_expr(&mut self, expr: &Expr) {
        match expr {
            Expr::Ident(id) if self.in_closure => {
                self.disqualified.insert(id.clone());
            }
            Expr::Arrow(params, body) => {
                for p in params {
                    self.all_bound.insert(p.clone());
                    self.disqualified.insert(p.clone());
                }
                let prev_closure = self.in_closure;
                self.in_closure = true;
                self.depth += 1;
                match body {
                    ArrowBody::Expr(e) => self.visit_expr(e),
                    ArrowBody::Block(stmts) => self.visit_stmts(stmts),
                }
                self.depth -= 1;
                self.in_closure = prev_closure;
            }
            Expr::Raw(text) => self.record_raw(text),
            _ => walk_expr(self, expr),
        }
    }
}

impl FnLocalSafety {
    fn scan(fn_name: &str, params: &[String], body: &[Stmt]) -> Self {
        let mut top_decls: BTreeMap<String, usize> = BTreeMap::new();
        let mut all_bound_idents: BTreeSet<String> = BTreeSet::new();
        all_bound_idents.insert(fn_name.to_owned());
        for p in params {
            all_bound_idents.insert(p.clone());
        }
        for stmt in body {
            match stmt {
                Stmt::Let(n, _) | Stmt::Const(n, _) => {
                    *top_decls.entry(n.clone()).or_insert(0) += 1;
                    all_bound_idents.insert(n.clone());
                }
                Stmt::Lets(decls) => {
                    for (n, _) in decls {
                        *top_decls.entry(n.clone()).or_insert(0) += 1;
                        all_bound_idents.insert(n.clone());
                    }
                }
                _ => {}
            }
        }

        let mut scan = LocalSafetyScan {
            all_bound: &mut all_bound_idents,
            disqualified: BTreeSet::new(),
            raw_tokens: BTreeSet::new(),
            depth: 0,
            in_closure: false,
        };
        scan.visit_stmts(body);
        let disqualified = scan.disqualified;
        let raw_tokens = scan.raw_tokens;

        let param_set: BTreeSet<&str> = params.iter().map(String::as_str).collect();
        let trackable_locals = top_decls
            .into_iter()
            .filter(|(name, count)| {
                *count == 1
                    && name != fn_name
                    && !param_set.contains(name.as_str())
                    && !disqualified.contains(name)
            })
            .map(|(name, _)| name)
            .collect();

        Self {
            trackable_locals,
            all_bound_idents,
            raw_tokens,
        }
    }
}

fn collect_bigint_table_candidates<R: HoistRow>(
    table: &BTreeMap<JsName, LinkItem>,
    lowered: &[R],
    live: &BTreeSet<JsName>,
    exclusions: &ProgramExclusions,
) -> BTreeMap<String, Vec<(i32, i32)>> {
    let mut cand_tables: BTreeMap<String, Vec<(i32, i32)>> = BTreeMap::new();
    for row in lowered {
        let entry = row.entry();
        let item_name = entry.name();
        let Some(item) = entry.item() else { continue };
        fn unwrap_array(expr: &Expr) -> Option<&Vec<ArgOrElem>> {
            match expr {
                Expr::Array(elems) => Some(elems),
                // ES2018 target wraps top-level BigInt arrays in
                // `typeof BigInt === "function" ? [...] : []` for load safety.
                Expr::Cond(cond, then_e, else_e)
                    if is_es2018_bigint_guard(cond)
                        && matches!(else_e.as_ref(), Expr::Array(e) if e.is_empty()) =>
                {
                    match then_e.as_ref() {
                        Expr::Array(elems) => Some(elems),
                        _ => None,
                    }
                }
                _ => None,
            }
        }
        let arr_opt = match item.decl {
            Stmt::Const(n, init) | Stmt::Let(n, Some(init)) if n == item_name.as_str() => {
                unwrap_array(init)
            }
            _ => None,
        };
        let Some(elems) = arr_opt else { continue };
        if elems.len() < 2
            || !live.contains(item_name)
            || exclusions.raw_tokens.contains(item_name.as_str())
        {
            continue;
        }
        if table
            .get(item_name)
            .is_some_and(|t| t.linkage.is_exported() || t.kind == ItemKind::Import)
        {
            continue;
        }
        let mut parsed = Vec::with_capacity(elems.len());
        let mut all_bi = true;
        for e in elems {
            if let Some(pair) = e.as_value().and_then(parse_bigint_const) {
                parsed.push(pair);
            } else {
                all_bi = false;
                break;
            }
        }
        if all_bi {
            cand_tables.insert(item_name.as_str().to_owned(), parsed);
        }
    }
    if !cand_tables.is_empty() {
        disqualify_non_lowered_refs(table, lowered, live, |keep| {
            cand_tables.retain(|c, _| keep(c));
        });
    }
    cand_tables
}

/// Checks an AST subtree for strictly read-only direct `T[idx]` / `T.length` uses of `cands`
/// (with no local alias tracking; used for non-function items and nested closures/arrows).
struct PlainTableUseChecker<'a> {
    cands: &'a BTreeSet<String>,
    disqualified: &'a mut BTreeSet<String>,
}

impl PlainTableUseChecker<'_> {
    fn disqualify(&mut self, id: &str) {
        if self.cands.contains(id) {
            self.disqualified.insert(id.to_owned());
        }
    }
}

impl Visit for PlainTableUseChecker<'_> {
    fn visit_stmt(&mut self, stmt: &Stmt) {
        if self.disqualified.len() == self.cands.len() {
            return;
        }
        match stmt {
            Stmt::Const(n, _) | Stmt::Let(n, _) => self.disqualify(n),
            Stmt::Lets(decls) => {
                for (n, _) in decls {
                    self.disqualify(n);
                }
            }
            Stmt::TryCatch { binding, .. } => self.disqualify(binding),
            Stmt::FunctionDecl { name, params, .. } => {
                self.disqualify(name);
                for p in params {
                    self.disqualify(p);
                }
            }
            _ => {}
        }
        walk_stmt(self, stmt);
    }

    fn visit_assign_target(&mut self, target: &AssignTarget) {
        if self.disqualified.len() == self.cands.len() {
            return;
        }
        match target {
            AssignTarget::Ident(id) => self.disqualify(id),
            AssignTarget::Member { object: obj, .. } => self.visit_expr(obj),
            AssignTarget::Index(obj, idx) => {
                self.visit_expr(obj);
                self.visit_expr(idx);
            }
        }
    }

    fn visit_expr(&mut self, expr: &Expr) {
        if self.disqualified.len() == self.cands.len() {
            return;
        }
        match expr {
            Expr::Ident(id) => self.disqualify(id),
            Expr::Index(obj, idx) => {
                if let Expr::Ident(id) = obj.as_ref() {
                    if self.cands.contains(id) {
                        self.visit_expr(idx);
                        return;
                    }
                }
                self.visit_expr(obj);
                self.visit_expr(idx);
            }
            Expr::Member(obj, prop) => {
                if prop == "length" {
                    if let Expr::Ident(id) = obj.as_ref() {
                        if self.cands.contains(id) {
                            return;
                        }
                    }
                }
                self.visit_expr(obj);
            }
            Expr::Arrow(params, _) => {
                for p in params {
                    self.disqualify(p);
                }
                walk_expr(self, expr);
            }
            Expr::Raw(text) => {
                let mut toks = BTreeSet::new();
                let mut dummy = BTreeSet::new();
                collect_js_text_tokens_and_strings(text, &mut toks, &mut dummy);
                for tok in toks {
                    self.disqualify(&tok);
                }
            }
            _ => walk_expr(self, expr),
        }
    }
}

type AliasEnv = BTreeMap<String, BTreeSet<String>>;

#[derive(Clone, Copy, Eq, PartialEq)]
enum Flow {
    Reachable,
    Unreachable,
}

fn restore_map_entry<K: Ord, V>(map: &mut BTreeMap<K, V>, key: K, prev: Option<V>) {
    match prev {
        Some(v) => {
            map.insert(key, v);
        }
        None => {
            map.remove(&key);
        }
    }
}

fn union_alias_env(dst: &mut AliasEnv, src: &AliasEnv) {
    for (var, tables) in src {
        if tables.is_empty() {
            continue;
        }
        dst.entry(var.clone())
            .or_default()
            .extend(tables.iter().cloned());
    }
}

fn join_alias_flow(a: (Flow, AliasEnv), b: (Flow, AliasEnv)) -> (Flow, AliasEnv) {
    match (a.0, b.0) {
        (Flow::Reachable, Flow::Reachable) => {
            let mut merged = a.1;
            union_alias_env(&mut merged, &b.1);
            (Flow::Reachable, merged)
        }
        (Flow::Reachable, Flow::Unreachable) => (Flow::Reachable, a.1),
        (Flow::Unreachable, Flow::Reachable) => (Flow::Reachable, b.1),
        (Flow::Unreachable, Flow::Unreachable) => (Flow::Unreachable, AliasEnv::new()),
    }
}

/// Forward may-alias read-only verifier for a top-level function or outlined block-arrow body.
///
/// Tracks per-local candidate-table alias sets across straight-line reassignments (including
/// coalesced locals like `A = $b; A = A[0]; ... A = x + 1; return A;`), branches, switches,
/// loops (monotone fixpoint), and `try`/`catch` handlers.
struct AliasReadOnlyChecker<'a> {
    cands: &'a BTreeSet<String>,
    trackable: &'a BTreeSet<String>,
    disqualified: &'a mut BTreeSet<String>,
    breaks: BTreeMap<Option<String>, AliasEnv>,
    continues: BTreeMap<Option<String>, AliasEnv>,
    try_throw_envs: Vec<AliasEnv>,
}

impl AliasReadOnlyChecker<'_> {
    fn disqualify_ident_and_aliases(&mut self, id: &str, env: &AliasEnv) {
        if self.cands.contains(id) {
            self.disqualified.insert(id.to_owned());
        }
        if let Some(tables) = env.get(id) {
            self.disqualified.extend(tables.iter().cloned());
        }
    }

    fn record_try_point(&mut self, env: &AliasEnv) {
        if let Some(throw_env) = self.try_throw_envs.last_mut() {
            union_alias_env(throw_env, env);
        }
    }

    fn check_expr(&mut self, expr: &Expr, env: &AliasEnv) {
        struct ExprCheck<'a, 'b, 'c> {
            checker: &'a mut AliasReadOnlyChecker<'b>,
            env: &'c AliasEnv,
        }
        impl Visit for ExprCheck<'_, '_, '_> {
            fn visit_assign_target(&mut self, target: &AssignTarget) {
                match target {
                    AssignTarget::Ident(id) => {
                        if self.checker.cands.contains(id) {
                            self.checker.disqualified.insert(id.clone());
                        }
                    }
                    AssignTarget::Member { object: obj, .. } => self.visit_expr(obj),
                    AssignTarget::Index(obj, idx) => {
                        self.visit_expr(obj);
                        self.visit_expr(idx);
                    }
                }
            }
            fn visit_expr(&mut self, expr: &Expr) {
                if self.checker.disqualified.len() == self.checker.cands.len() {
                    return;
                }
                match expr {
                    Expr::Ident(id) => self.checker.disqualify_ident_and_aliases(id, self.env),
                    Expr::Index(obj, idx) => {
                        if let Expr::Ident(id) = obj.as_ref() {
                            if self.checker.cands.contains(id) || self.env.contains_key(id) {
                                self.visit_expr(idx);
                                return;
                            }
                        }
                        self.visit_expr(obj);
                        self.visit_expr(idx);
                    }
                    Expr::Member(obj, prop) => {
                        if prop == "length" {
                            if let Expr::Ident(id) = obj.as_ref() {
                                if self.checker.cands.contains(id) || self.env.contains_key(id) {
                                    return;
                                }
                            }
                        }
                        self.visit_expr(obj);
                    }
                    Expr::CompoundAssign(_, lhs, rhs) => {
                        if let AssignTarget::Ident(id) = lhs {
                            self.checker.disqualify_ident_and_aliases(id, self.env);
                        } else {
                            self.visit_assign_target(lhs);
                        }
                        self.visit_expr(rhs);
                    }
                    Expr::Arrow(..) => {
                        PlainTableUseChecker {
                            cands: self.checker.cands,
                            disqualified: self.checker.disqualified,
                        }
                        .visit_expr(expr);
                    }
                    Expr::Raw(text) => {
                        let mut toks = BTreeSet::new();
                        let mut dummy = BTreeSet::new();
                        collect_js_text_tokens_and_strings(text, &mut toks, &mut dummy);
                        for tok in toks {
                            self.checker.disqualify_ident_and_aliases(&tok, self.env);
                        }
                    }
                    _ => walk_expr(self, expr),
                }
            }
        }
        ExprCheck { checker: self, env }.visit_expr(expr);
    }

    fn check_binding_assign(&mut self, dst: &str, rhs: &Expr, env: &mut AliasEnv) {
        if self.cands.contains(dst) {
            self.disqualified.insert(dst.to_owned());
            self.check_expr(rhs, env);
            return;
        }
        if let Expr::Ident(src) = rhs {
            let src_tables: BTreeSet<String> = if self.cands.contains(src) {
                BTreeSet::from([src.clone()])
            } else {
                env.get(src).cloned().unwrap_or_default()
            };
            if !src_tables.is_empty() {
                if self.trackable.contains(dst) {
                    env.insert(dst.to_owned(), src_tables);
                } else {
                    self.disqualified.extend(src_tables);
                }
                return;
            }
        }
        self.check_expr(rhs, env);
        if self.trackable.contains(dst) {
            env.remove(dst);
        }
    }

    fn check_loop(
        &mut self,
        label: Option<&str>,
        test: Option<&Expr>,
        body: &[Stmt],
        env: &mut AliasEnv,
    ) -> Flow {
        const MAX_ITERS: usize = 16;
        let label_key = label.map(str::to_owned);
        let prev_unlabeled_brk = self.breaks.remove(&None);
        let prev_unlabeled_cont = self.continues.remove(&None);
        let prev_labeled_brk = label_key
            .as_ref()
            .and_then(|k| self.breaks.remove(&Some(k.clone())));
        let prev_labeled_cont = label_key
            .as_ref()
            .and_then(|k| self.continues.remove(&Some(k.clone())));

        let mut header_env = std::mem::take(env);
        let mut exit_env = AliasEnv::new();
        let mut any_break = false;
        let mut converged = false;

        for _ in 0..MAX_ITERS {
            let mut next_header = header_env.clone();
            if let Some(cond) = test {
                self.record_try_point(&header_env);
                self.check_expr(cond, &header_env);
            }
            let mut body_env = header_env.clone();
            let body_flow = self.check_stmts(body, &mut body_env);
            if body_flow == Flow::Reachable {
                union_alias_env(&mut next_header, &body_env);
            }
            if let Some(c_env) = self.continues.remove(&None) {
                union_alias_env(&mut next_header, &c_env);
            }
            if let Some(ref k) = label_key {
                if let Some(c_env) = self.continues.remove(&Some(k.clone())) {
                    union_alias_env(&mut next_header, &c_env);
                }
            }
            if let Some(b_env) = self.breaks.remove(&None) {
                any_break = true;
                union_alias_env(&mut exit_env, &b_env);
            }
            if let Some(ref k) = label_key {
                if let Some(b_env) = self.breaks.remove(&Some(k.clone())) {
                    any_break = true;
                    union_alias_env(&mut exit_env, &b_env);
                }
            }
            if next_header == header_env {
                converged = true;
                break;
            }
            header_env = next_header;
        }

        if !converged {
            for tables in header_env.values() {
                self.disqualified.extend(tables.iter().cloned());
            }
            let mut plain = PlainTableUseChecker {
                cands: self.cands,
                disqualified: self.disqualified,
            };
            if let Some(cond) = test {
                plain.visit_expr(cond);
            }
            plain.visit_stmts(body);
        }

        restore_map_entry(&mut self.breaks, None, prev_unlabeled_brk);
        restore_map_entry(&mut self.continues, None, prev_unlabeled_cont);
        if let Some(k) = label_key {
            restore_map_entry(&mut self.breaks, Some(k.clone()), prev_labeled_brk);
            restore_map_entry(&mut self.continues, Some(k), prev_labeled_cont);
        }

        if test.is_some() {
            union_alias_env(&mut exit_env, &header_env);
            *env = exit_env;
            Flow::Reachable
        } else if any_break {
            *env = exit_env;
            Flow::Reachable
        } else {
            env.clear();
            Flow::Unreachable
        }
    }

    fn check_switch(
        &mut self,
        label: Option<&str>,
        scrut: &Expr,
        cases: &[jsast::SwitchCase],
        env: &mut AliasEnv,
    ) -> Flow {
        self.check_expr(scrut, env);
        let label_key = label.map(str::to_owned);
        let prev_unlabeled_brk = self.breaks.remove(&None);
        let prev_labeled_brk = label_key
            .as_ref()
            .and_then(|k| self.breaks.remove(&Some(k.clone())));

        let entry_env = std::mem::take(env);
        let mut fallthrough: Option<AliasEnv> = None;
        let mut has_default = false;
        for case in cases {
            if case.test_count() == 0 {
                has_default = true;
            }
            for t in case.tests() {
                self.record_try_point(&entry_env);
                self.check_expr(t, &entry_env);
            }
            let mut cur = entry_env.clone();
            if let Some(prev) = fallthrough.take() {
                union_alias_env(&mut cur, &prev);
            }
            let flow = self.check_stmts(case.body(), &mut cur);
            if flow == Flow::Reachable {
                fallthrough = Some(cur);
            }
        }

        let mut exit_env = AliasEnv::new();
        let mut reachable = false;
        if let Some(ft) = fallthrough {
            union_alias_env(&mut exit_env, &ft);
            reachable = true;
        }
        if !has_default {
            union_alias_env(&mut exit_env, &entry_env);
            reachable = true;
        }
        if let Some(b_env) = self.breaks.remove(&None) {
            union_alias_env(&mut exit_env, &b_env);
            reachable = true;
        }
        if let Some(ref k) = label_key {
            if let Some(b_env) = self.breaks.remove(&Some(k.clone())) {
                union_alias_env(&mut exit_env, &b_env);
                reachable = true;
            }
        }

        restore_map_entry(&mut self.breaks, None, prev_unlabeled_brk);
        if let Some(k) = label_key {
            restore_map_entry(&mut self.breaks, Some(k), prev_labeled_brk);
        }

        *env = exit_env;
        if reachable {
            Flow::Reachable
        } else {
            Flow::Unreachable
        }
    }

    fn check_labeled(&mut self, lbl: &str, inner: &Stmt, env: &mut AliasEnv) -> Flow {
        match inner {
            Stmt::While(test, body) => self.check_loop(Some(lbl), Some(test), body, env),
            Stmt::LoopForever(body) => self.check_loop(Some(lbl), None, body, env),
            Stmt::Switch(scrut, cases) => self.check_switch(Some(lbl), scrut, cases, env),
            _ => {
                let key = Some(lbl.to_owned());
                let prev_brk = self.breaks.remove(&key);
                let flow = self.check_stmt(inner, env);
                let brk_env = self.breaks.remove(&key);
                restore_map_entry(&mut self.breaks, key, prev_brk);
                match (flow, brk_env) {
                    (Flow::Reachable, Some(b_env)) => {
                        union_alias_env(env, &b_env);
                        Flow::Reachable
                    }
                    (Flow::Unreachable, Some(b_env)) => {
                        *env = b_env;
                        Flow::Reachable
                    }
                    (f, None) => f,
                }
            }
        }
    }

    fn check_try_catch(
        &mut self,
        body: &[Stmt],
        binding: &str,
        handler: &[Stmt],
        env: &mut AliasEnv,
    ) -> Flow {
        self.try_throw_envs.push(env.clone());
        let mut body_env = std::mem::take(env);
        let body_flow = self.check_stmts(body, &mut body_env);
        let mut catch_env = self.try_throw_envs.pop().expect("balanced try stack");
        if body_flow == Flow::Reachable {
            union_alias_env(&mut catch_env, &body_env);
        }
        catch_env.remove(binding);
        let handler_flow = self.check_stmts(handler, &mut catch_env);
        let (flow, merged) = join_alias_flow((body_flow, body_env), (handler_flow, catch_env));
        *env = merged;
        flow
    }

    fn check_if(
        &mut self,
        test: &Expr,
        tb: &[Stmt],
        eb: Option<&[Stmt]>,
        env: &mut AliasEnv,
    ) -> Flow {
        self.check_expr(test, env);
        let mut then_env = env.clone();
        let then_flow = self.check_stmts(tb, &mut then_env);
        let mut else_env = std::mem::take(env);
        let else_flow = match eb {
            Some(stmts) => self.check_stmts(stmts, &mut else_env),
            None => Flow::Reachable,
        };
        let (flow, merged) = join_alias_flow((then_flow, then_env), (else_flow, else_env));
        *env = merged;
        flow
    }

    fn check_stmt(&mut self, stmt: &Stmt, env: &mut AliasEnv) -> Flow {
        if self.disqualified.len() == self.cands.len() {
            return Flow::Unreachable;
        }
        self.record_try_point(env);
        match stmt {
            Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(dst), rhs)) => {
                self.check_binding_assign(dst, rhs, env);
                Flow::Reachable
            }
            Stmt::ExprStmt(expr) => {
                self.check_expr(expr, env);
                Flow::Reachable
            }
            Stmt::Let(n, init) => {
                if let Some(rhs) = init {
                    self.check_binding_assign(n, rhs, env);
                } else if self.trackable.contains(n) {
                    env.remove(n);
                }
                Flow::Reachable
            }
            Stmt::Lets(decls) => {
                for (n, init) in decls {
                    if let Some(rhs) = init {
                        self.check_binding_assign(n, rhs, env);
                    } else if self.trackable.contains(n) {
                        env.remove(n);
                    }
                }
                Flow::Reachable
            }
            Stmt::Const(n, rhs) => {
                self.check_binding_assign(n, rhs, env);
                Flow::Reachable
            }
            Stmt::Return(opt) => {
                if let Some(e) = opt {
                    self.check_expr(e, env);
                }
                env.clear();
                Flow::Unreachable
            }
            Stmt::Throw(e) => {
                self.check_expr(e, env);
                env.clear();
                Flow::Unreachable
            }
            Stmt::Break(lbl) => {
                union_alias_env(self.breaks.entry(lbl.clone()).or_default(), env);
                env.clear();
                Flow::Unreachable
            }
            Stmt::Continue(lbl) => {
                union_alias_env(self.continues.entry(lbl.clone()).or_default(), env);
                env.clear();
                Flow::Unreachable
            }
            Stmt::Block(stmts) => self.check_stmts(stmts, env),
            Stmt::If(test, tb, eb) => self.check_if(test, tb, eb.as_deref(), env),
            Stmt::While(test, body) => self.check_loop(None, Some(test), body, env),
            Stmt::LoopForever(body) => self.check_loop(None, None, body, env),
            Stmt::Switch(scrut, cases) => self.check_switch(None, scrut, cases, env),
            Stmt::Labeled(lbl, inner) => self.check_labeled(lbl, inner, env),
            Stmt::TryCatch {
                body,
                binding,
                handler,
            } => self.check_try_catch(body, binding, handler, env),
            Stmt::FunctionDecl { .. } => {
                PlainTableUseChecker {
                    cands: self.cands,
                    disqualified: self.disqualified,
                }
                .visit_stmt(stmt);
                Flow::Reachable
            }
            Stmt::Comment(_) | Stmt::Loc(_) | Stmt::Import { .. } => Flow::Reachable,
        }
    }

    fn check_stmts(&mut self, stmts: &[Stmt], env: &mut AliasEnv) -> Flow {
        let mut flow = Flow::Reachable;
        for stmt in stmts {
            if self.disqualified.len() == self.cands.len() {
                return Flow::Unreachable;
            }
            if flow == Flow::Reachable {
                flow = self.check_stmt(stmt, env);
            } else {
                // Conservatively still scan syntactically unreachable statements for direct
                // non-read-only references to candidates.
                PlainTableUseChecker {
                    cands: self.cands,
                    disqualified: self.disqualified,
                }
                .visit_stmt(stmt);
            }
        }
        flow
    }
}

fn filter_readonly_bigint_tables<R: HoistRow>(
    lowered: &[R],
    cand_tables: &mut BTreeMap<String, Vec<(i32, i32)>>,
    skipped: Option<&HoistSkippedSummary>,
    binding_hints: Option<&super::BindingScanHints<'_>>,
) {
    if let Some(skipped) = skipped {
        for bound in skipped
            .live_bound_idents
            .iter()
            .chain(skipped.dead_bound_idents.iter())
        {
            cand_tables.remove(bound);
        }
    }
    let valid_names: BTreeSet<String> = cand_tables.keys().cloned().collect();
    if valid_names.is_empty() {
        return;
    }
    let mut valid_first_bytes = super::tables::FirstByteMask::default();
    for name in &valid_names {
        valid_first_bytes.insert(name.as_str());
    }
    let chunks = par_chunks(lowered.len());
    let disqualified_chunks: Vec<BTreeSet<String>> = crate::par::map(&chunks, |range| {
        let mut disqualified = BTreeSet::new();
        for idx in range.clone() {
            if disqualified.len() == valid_names.len() {
                break;
            }
            let entry = lowered[idx].entry();
            let item_name = entry.name();
            let Some(item) = entry.item() else { continue };
            if valid_names.contains(item_name.as_str()) {
                continue;
            }
            let bound_scan = item
                .cached_scan()
                .map(super::BoundScanRef::from_cached)
                .or_else(|| binding_hints.and_then(|h| h.bound_scan_for(idx)));
            if let Some(scan) = bound_scan {
                let refs_hit = item.refs.iter().any(|r| {
                    valid_first_bytes.may_contain(r.as_str()) && valid_names.contains(r.as_str())
                });
                if !refs_hit {
                    if scan.bound_first_bytes.intersects(valid_first_bytes) {
                        for b in scan.bound_idents {
                            if valid_first_bytes.may_contain(b.as_str())
                                && valid_names.contains(b.as_str())
                            {
                                disqualified.insert(b.clone());
                            }
                        }
                    }
                    for tok in scan.raw_tokens {
                        if valid_first_bytes.may_contain(tok.as_str())
                            && valid_names.contains(tok.as_str())
                        {
                            disqualified.insert(tok.clone());
                        }
                    }
                    continue;
                }
            }
            if let Some((fn_name, params, body)) = unwrap_top_level_fn_like(item.decl) {
                let safety = FnLocalSafety::scan(fn_name, params, body);
                for bound in &safety.all_bound_idents {
                    if valid_names.contains(bound) {
                        disqualified.insert(bound.clone());
                    }
                }
                for tok in &safety.raw_tokens {
                    if valid_names.contains(tok) {
                        disqualified.insert(tok.clone());
                    }
                }
                let mut checker = AliasReadOnlyChecker {
                    cands: &valid_names,
                    trackable: &safety.trackable_locals,
                    disqualified: &mut disqualified,
                    breaks: BTreeMap::new(),
                    continues: BTreeMap::new(),
                    try_throw_envs: Vec::new(),
                };
                let mut env = AliasEnv::new();
                let _ = checker.check_stmts(body, &mut env);
            } else {
                PlainTableUseChecker {
                    cands: &valid_names,
                    disqualified: &mut disqualified,
                }
                .visit_stmt(item.decl);
            }
        }
        disqualified
    });
    for part in disqualified_chunks {
        for bad in part {
            cand_tables.remove(&bad);
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
enum FoldVal {
    TableAlias(String),
    ConstPair {
        table: String,
        idx: usize,
        pair: (i32, i32),
    },
}

type FoldEnv = BTreeMap<String, FoldVal>;

fn intersect_fold_env(a: &FoldEnv, b: &FoldEnv) -> FoldEnv {
    let mut out = FoldEnv::new();
    for (k, va) in a {
        if b.get(k) == Some(va) {
            out.insert(k.clone(), va.clone());
        }
    }
    out
}

fn collect_expr_assigned_idents(expr: &Expr, out: &mut BTreeSet<String>) {
    struct V<'a>(&'a mut BTreeSet<String>);
    impl Visit for V<'_> {
        fn visit_assign_target(&mut self, target: &AssignTarget) {
            if let AssignTarget::Ident(id) = target {
                self.0.insert(id.clone());
            }
            walk_assign_target(self, target);
        }
        fn visit_expr(&mut self, expr: &Expr) {
            if matches!(expr, Expr::Arrow(..)) {
                return;
            }
            walk_expr(self, expr);
        }
    }
    V(out).visit_expr(expr);
}

fn collect_stmts_written_idents(stmts: &[Stmt], out: &mut BTreeSet<String>) {
    struct V<'a>(&'a mut BTreeSet<String>);
    impl Visit for V<'_> {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            match stmt {
                Stmt::Let(n, _) | Stmt::Const(n, _) => {
                    self.0.insert(n.clone());
                }
                Stmt::Lets(decls) => {
                    for (n, _) in decls {
                        self.0.insert(n.clone());
                    }
                }
                Stmt::TryCatch { binding, .. } => {
                    self.0.insert(binding.clone());
                }
                Stmt::FunctionDecl { .. } => return,
                _ => {}
            }
            walk_stmt(self, stmt);
        }
        fn visit_assign_target(&mut self, target: &AssignTarget) {
            if let AssignTarget::Ident(id) = target {
                self.0.insert(id.clone());
            }
            walk_assign_target(self, target);
        }
        fn visit_expr(&mut self, expr: &Expr) {
            if matches!(expr, Expr::Arrow(..)) {
                return;
            }
            walk_expr(self, expr);
        }
    }
    V(out).visit_stmts(stmts);
}

fn stmt_has_labeled_break(stmt: &Stmt, label: &str) -> bool {
    struct V<'a> {
        label: &'a str,
        found: bool,
    }
    impl Visit for V<'_> {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            if self.found {
                return;
            }
            match stmt {
                Stmt::Break(Some(lbl)) if lbl == self.label => self.found = true,
                Stmt::FunctionDecl { .. } => {}
                _ => walk_stmt(self, stmt),
            }
        }
        fn visit_expr(&mut self, _: &Expr) {}
    }
    let mut v = V {
        label,
        found: false,
    };
    v.visit_stmt(stmt);
    v.found
}

fn resolve_table_const_in_env(
    tables: &BTreeMap<String, Vec<(i32, i32)>>,
    env: &FoldEnv,
    obj: &Expr,
    idx: &Expr,
) -> Option<(String, usize, (i32, i32))> {
    let Expr::Ident(id) = obj else {
        return None;
    };
    let table_name = match env.get(id) {
        Some(FoldVal::TableAlias(t)) => t.as_str(),
        _ => id.as_str(),
    };
    let elems = tables.get(table_name)?;
    let k = usize::try_from(exact_int_lit(idx)?).ok()?;
    let pair = *elems.get(k)?;
    Some((table_name.to_owned(), k, pair))
}

struct ForwardTableFolder<'a> {
    tables: &'a BTreeMap<String, Vec<(i32, i32)>>,
    trackable: &'a BTreeSet<String>,
    changed: bool,
}

impl ForwardTableFolder<'_> {
    fn rewrite_expr_read_only(&mut self, expr: &mut Expr, env: &FoldEnv) {
        struct ExprRw<'a, 'b> {
            tables: &'a BTreeMap<String, Vec<(i32, i32)>>,
            env: &'b FoldEnv,
            changed: bool,
        }
        impl VisitMut for ExprRw<'_, '_> {
            fn visit_expr_mut(&mut self, expr: &mut Expr) {
                if let Some((part, inner)) = match_unpack_bigint_part(expr) {
                    let pair = match inner {
                        Expr::Ident(v) => match self.env.get(v) {
                            Some(FoldVal::ConstPair { pair, .. }) => Some(*pair),
                            _ => None,
                        },
                        Expr::Index(obj, idx) => {
                            resolve_table_const_in_env(self.tables, self.env, obj, idx)
                                .map(|(_, _, p)| p)
                        }
                        _ => None,
                    };
                    if let Some((lo, hi)) = pair {
                        if let Some(limb) = match part {
                            UnpackPart::L0 => Some(lo),
                            UnpackPart::L1 => Some(hi),
                            UnpackPart::L2 | UnpackPart::L3 => None,
                        } {
                            *expr = jsast::num(f64::from(limb));
                            self.changed = true;
                            return;
                        }
                    }
                }
                match expr {
                    Expr::Index(obj, idx) => {
                        if let Expr::Ident(v) = obj.as_ref() {
                            if let Some(FoldVal::TableAlias(tname)) = self.env.get(v) {
                                **obj = Expr::Ident(tname.clone());
                                self.changed = true;
                                self.visit_expr_mut(idx);
                                return;
                            }
                        }
                        self.visit_expr_mut(obj);
                        self.visit_expr_mut(idx);
                    }
                    Expr::Member(obj, prop) => {
                        if prop == "length" {
                            if let Expr::Ident(v) = obj.as_ref() {
                                if let Some(FoldVal::TableAlias(tname)) = self.env.get(v) {
                                    **obj = Expr::Ident(tname.clone());
                                    self.changed = true;
                                    return;
                                }
                            }
                        }
                        self.visit_expr_mut(obj);
                    }
                    Expr::Arrow(_, body) => {
                        let empty = FoldEnv::new();
                        match body {
                            ArrowBody::Expr(e) => {
                                let mut sub = ExprRw {
                                    tables: self.tables,
                                    env: &empty,
                                    changed: false,
                                };
                                sub.visit_expr_mut(e);
                                self.changed |= sub.changed;
                            }
                            ArrowBody::Block(stmts) => {
                                let mut inner_env = FoldEnv::new();
                                let mut inner_folder = ForwardTableFolder {
                                    tables: self.tables,
                                    trackable: &BTreeSet::new(),
                                    changed: false,
                                };
                                let _ = inner_folder.fold_stmts(stmts, &mut inner_env);
                                self.changed |= inner_folder.changed;
                            }
                        }
                    }
                    _ => jsast::walk_expr_mut(self, expr),
                }
            }
        }
        let mut rw = ExprRw {
            tables: self.tables,
            env,
            changed: false,
        };
        rw.visit_expr_mut(expr);
        self.changed |= rw.changed;
    }

    fn fold_expr(&mut self, expr: &mut Expr, env: &mut FoldEnv) {
        let mut written = BTreeSet::new();
        collect_expr_assigned_idents(expr, &mut written);
        for w in &written {
            env.remove(w);
        }
        self.rewrite_expr_read_only(expr, env);
    }

    fn fold_binding_assign(&mut self, dst: &str, rhs: &mut Expr, env: &mut FoldEnv) {
        self.fold_expr(rhs, env);
        if !self.trackable.contains(dst) {
            env.remove(dst);
            return;
        }
        match rhs {
            Expr::Ident(src) => {
                if self.tables.contains_key(src) {
                    env.insert(dst.to_owned(), FoldVal::TableAlias(src.clone()));
                } else if let Some(val) = env.get(src).cloned() {
                    match &val {
                        FoldVal::TableAlias(tname) => {
                            *rhs = Expr::Ident(tname.clone());
                            self.changed = true;
                        }
                        FoldVal::ConstPair { table, idx, .. } => {
                            *rhs = jsast::index(jsast::id(table), jsast::num(*idx as f64));
                            self.changed = true;
                        }
                    }
                    env.insert(dst.to_owned(), val);
                } else {
                    env.remove(dst);
                }
            }
            Expr::Index(obj, idx) => {
                if let Some((table, k, pair)) =
                    resolve_table_const_in_env(self.tables, env, obj, idx)
                {
                    env.insert(
                        dst.to_owned(),
                        FoldVal::ConstPair {
                            table,
                            idx: k,
                            pair,
                        },
                    );
                } else {
                    env.remove(dst);
                }
            }
            _ => {
                env.remove(dst);
            }
        }
    }

    fn fold_if(
        &mut self,
        test: &mut Expr,
        tb: &mut [Stmt],
        eb: Option<&mut Vec<Stmt>>,
        env: &mut FoldEnv,
    ) -> Flow {
        self.fold_expr(test, env);
        let mut then_env = env.clone();
        let then_flow = self.fold_stmts(tb, &mut then_env);
        let mut else_env = std::mem::take(env);
        let else_flow = match eb {
            Some(stmts) => self.fold_stmts(stmts, &mut else_env),
            None => Flow::Reachable,
        };
        match (then_flow, else_flow) {
            (Flow::Reachable, Flow::Reachable) => {
                *env = intersect_fold_env(&then_env, &else_env);
                Flow::Reachable
            }
            (Flow::Reachable, Flow::Unreachable) => {
                *env = then_env;
                Flow::Reachable
            }
            (Flow::Unreachable, Flow::Reachable) => {
                *env = else_env;
                Flow::Reachable
            }
            (Flow::Unreachable, Flow::Unreachable) => {
                env.clear();
                Flow::Unreachable
            }
        }
    }

    fn fold_loop(&mut self, test: Option<&mut Expr>, body: &mut [Stmt], env: &mut FoldEnv) {
        let mut written = BTreeSet::new();
        if let Some(ref cond) = test {
            collect_expr_assigned_idents(cond, &mut written);
        }
        collect_stmts_written_idents(body, &mut written);
        for w in &written {
            env.remove(w);
        }
        if let Some(cond) = test {
            self.rewrite_expr_read_only(cond, env);
        }
        let mut body_env = env.clone();
        let _ = self.fold_stmts(body, &mut body_env);
    }

    fn fold_switch(
        &mut self,
        scrut: &mut Expr,
        cases: &mut [jsast::SwitchCase],
        env: &mut FoldEnv,
    ) {
        self.fold_expr(scrut, env);
        let mut written = BTreeSet::new();
        for case in cases.iter() {
            for t in case.tests() {
                collect_expr_assigned_idents(t, &mut written);
            }
            collect_stmts_written_idents(case.body(), &mut written);
        }
        for w in &written {
            env.remove(w);
        }
        for case in cases {
            for t in case.tests_mut() {
                self.rewrite_expr_read_only(t, env);
            }
            let mut case_env = env.clone();
            let _ = self.fold_stmts(case.body_mut(), &mut case_env);
        }
    }

    fn fold_try_catch(
        &mut self,
        body: &mut [Stmt],
        binding: &str,
        handler: &mut [Stmt],
        env: &mut FoldEnv,
    ) {
        let mut written_try = BTreeSet::new();
        collect_stmts_written_idents(body, &mut written_try);
        let mut written_handler = BTreeSet::new();
        collect_stmts_written_idents(handler, &mut written_handler);

        let mut try_env = env.clone();
        let _ = self.fold_stmts(body, &mut try_env);

        let mut catch_env = env.clone();
        for w in &written_try {
            catch_env.remove(w);
        }
        catch_env.remove(binding);
        let _ = self.fold_stmts(handler, &mut catch_env);

        for w in written_try.iter().chain(&written_handler) {
            env.remove(w);
        }
    }

    fn fold_labeled(&mut self, lbl: &str, inner: &mut Stmt, env: &mut FoldEnv) -> Flow {
        let mut written = BTreeSet::new();
        collect_stmts_written_idents(std::slice::from_ref(inner), &mut written);
        let has_brk = stmt_has_labeled_break(inner, lbl);
        let mut inner_env = env.clone();
        let flow = self.fold_stmt(inner, &mut inner_env);
        if has_brk {
            for w in &written {
                env.remove(w);
            }
            Flow::Reachable
        } else {
            *env = inner_env;
            flow
        }
    }

    fn fold_stmt(&mut self, stmt: &mut Stmt, env: &mut FoldEnv) -> Flow {
        match stmt {
            Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(dst), rhs)) => {
                self.fold_binding_assign(dst, rhs, env);
                Flow::Reachable
            }
            Stmt::ExprStmt(expr) => {
                self.fold_expr(expr, env);
                Flow::Reachable
            }
            Stmt::Let(n, init) => {
                if let Some(rhs) = init {
                    self.fold_binding_assign(n, rhs, env);
                } else {
                    env.remove(n);
                }
                Flow::Reachable
            }
            Stmt::Lets(decls) => {
                for (n, init) in decls {
                    if let Some(rhs) = init {
                        self.fold_binding_assign(n, rhs, env);
                    } else {
                        env.remove(n);
                    }
                }
                Flow::Reachable
            }
            Stmt::Const(n, rhs) => {
                self.fold_binding_assign(n, rhs, env);
                Flow::Reachable
            }
            Stmt::Return(opt) => {
                if let Some(e) = opt {
                    self.fold_expr(e, env);
                }
                env.clear();
                Flow::Unreachable
            }
            Stmt::Throw(e) => {
                self.fold_expr(e, env);
                env.clear();
                Flow::Unreachable
            }
            Stmt::Break(_) | Stmt::Continue(_) => {
                env.clear();
                Flow::Unreachable
            }
            Stmt::Block(stmts) => self.fold_stmts(stmts, env),
            Stmt::If(test, tb, eb) => self.fold_if(test, tb, eb.as_mut(), env),
            Stmt::While(test, body) => {
                self.fold_loop(Some(test), body, env);
                Flow::Reachable
            }
            Stmt::LoopForever(body) => {
                self.fold_loop(None, body, env);
                Flow::Reachable
            }
            Stmt::Switch(scrut, cases) => {
                self.fold_switch(scrut, cases, env);
                Flow::Reachable
            }
            Stmt::TryCatch {
                body,
                binding,
                handler,
            } => {
                self.fold_try_catch(body, binding, handler, env);
                Flow::Reachable
            }
            Stmt::Labeled(lbl, inner) => self.fold_labeled(lbl, inner, env),
            Stmt::FunctionDecl { body: inner, .. } => {
                let mut inner_env = FoldEnv::new();
                let mut inner_folder = ForwardTableFolder {
                    tables: self.tables,
                    trackable: &BTreeSet::new(),
                    changed: false,
                };
                let _ = inner_folder.fold_stmts(inner, &mut inner_env);
                self.changed |= inner_folder.changed;
                Flow::Reachable
            }
            Stmt::Comment(_) | Stmt::Loc(_) | Stmt::Import { .. } => Flow::Reachable,
        }
    }

    fn fold_stmts(&mut self, stmts: &mut [Stmt], env: &mut FoldEnv) -> Flow {
        let mut flow = Flow::Reachable;
        for stmt in stmts {
            if flow == Flow::Reachable {
                flow = self.fold_stmt(stmt, env);
            }
        }
        flow
    }
}

fn is_pure_table_or_elem_read(expr: &Expr, tables: &BTreeMap<String, Vec<(i32, i32)>>) -> bool {
    match expr {
        Expr::Ident(id) => tables.contains_key(id),
        Expr::Index(obj, idx) => matches!(
            obj.as_ref(),
            Expr::Ident(id)
                if tables.get(id).is_some_and(|elems| {
                    exact_int_lit(idx)
                        .and_then(|k| usize::try_from(k).ok())
                        .is_some_and(|u| u < elems.len())
                })
        ),
        _ => false,
    }
}

fn add_expr_trackable_uses(expr: &Expr, trackable: &BTreeSet<String>, live: &mut BTreeSet<String>) {
    struct V<'a> {
        trackable: &'a BTreeSet<String>,
        live: &'a mut BTreeSet<String>,
    }
    impl Visit for V<'_> {
        fn visit_assign_target(&mut self, target: &AssignTarget) {
            if let AssignTarget::Ident(id) = target {
                if self.trackable.contains(id) {
                    self.live.insert(id.clone());
                }
            }
            walk_assign_target(self, target);
        }
        fn visit_expr(&mut self, expr: &Expr) {
            if let Expr::Ident(id) = expr {
                if self.trackable.contains(id) {
                    self.live.insert(id.clone());
                }
            }
            walk_expr(self, expr);
        }
    }
    V { trackable, live }.visit_expr(expr);
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum PruneMode {
    CollectOnly,
    Prune,
}

/// Exact backward-liveness dead-store eliminator restricted exclusively to pure read-only BigInt
/// table / constant-index assignments (`A = $b;`, `A = $b[0];`, `let y = $b[0];`).
struct DeadTableStoreElim<'a> {
    tables: &'a BTreeMap<String, Vec<(i32, i32)>>,
    trackable: &'a BTreeSet<String>,
    break_live: BTreeMap<Option<String>, BTreeSet<String>>,
    continue_live: BTreeMap<Option<String>, BTreeSet<String>>,
    try_catch_live: Vec<BTreeSet<String>>,
    changed: bool,
}

impl DeadTableStoreElim<'_> {
    fn union_try_catch(&self, live: &mut BTreeSet<String>) {
        if let Some(catch_live) = self.try_catch_live.last() {
            live.extend(catch_live.iter().cloned());
        }
    }

    fn walk_loop(
        &mut self,
        label: Option<&str>,
        test: Option<&Expr>,
        body: &mut Vec<Stmt>,
        live: &mut BTreeSet<String>,
        mode: PruneMode,
    ) {
        let label_key = label.map(str::to_owned);
        let prev_brk = self.break_live.insert(None, live.clone());
        let prev_lbl_brk = label_key
            .as_ref()
            .and_then(|k| self.break_live.insert(Some(k.clone()), live.clone()));
        let prev_cont = self.continue_live.get(&None).cloned();
        let prev_lbl_cont = label_key
            .as_ref()
            .and_then(|k| self.continue_live.get(&Some(k.clone())).cloned());

        let mut header_live = if test.is_some() {
            std::mem::take(live)
        } else {
            BTreeSet::new()
        };
        if let Some(cond) = test {
            add_expr_trackable_uses(cond, self.trackable, &mut header_live);
        }
        self.union_try_catch(&mut header_live);

        // Fixpoint in CollectOnly mode so loop-carried reads are fully discovered before pruning.
        loop {
            let before = header_live.clone();
            self.continue_live.insert(None, header_live.clone());
            if let Some(ref k) = label_key {
                self.continue_live
                    .insert(Some(k.clone()), header_live.clone());
            }
            let mut body_live = header_live.clone();
            self.walk_block(body, &mut body_live, PruneMode::CollectOnly);
            header_live.extend(body_live);
            if let Some(cond) = test {
                add_expr_trackable_uses(cond, self.trackable, &mut header_live);
            }
            self.union_try_catch(&mut header_live);
            if header_live == before {
                break;
            }
        }

        if mode == PruneMode::Prune {
            self.continue_live.insert(None, header_live.clone());
            if let Some(ref k) = label_key {
                self.continue_live
                    .insert(Some(k.clone()), header_live.clone());
            }
            let mut body_live = header_live.clone();
            self.walk_block(body, &mut body_live, PruneMode::Prune);
        }

        restore_map_entry(&mut self.break_live, None, prev_brk);
        restore_map_entry(&mut self.continue_live, None, prev_cont);
        if let Some(k) = label_key {
            restore_map_entry(&mut self.break_live, Some(k.clone()), prev_lbl_brk);
            restore_map_entry(&mut self.continue_live, Some(k), prev_lbl_cont);
        }

        *live = header_live;
    }

    fn walk_switch(
        &mut self,
        label: Option<&str>,
        scrut: &Expr,
        cases: &mut [jsast::SwitchCase],
        live: &mut BTreeSet<String>,
        mode: PruneMode,
    ) {
        let label_key = label.map(str::to_owned);
        let live_after = live.clone();
        let prev_brk = self.break_live.insert(None, live_after.clone());
        let prev_lbl_brk = label_key
            .as_ref()
            .and_then(|k| self.break_live.insert(Some(k.clone()), live_after.clone()));

        let mut has_default = false;
        let mut fallthrough = live_after.clone();
        let mut switch_in = BTreeSet::new();
        for case in cases.iter_mut().rev() {
            if case.test_count() == 0 {
                has_default = true;
            }
            let mut case_live = fallthrough;
            self.walk_block(case.body_mut(), &mut case_live, mode);
            for t in case.tests() {
                add_expr_trackable_uses(t, self.trackable, &mut case_live);
            }
            switch_in.extend(case_live.iter().cloned());
            fallthrough = case_live;
        }
        if !has_default {
            switch_in.extend(live_after);
        }
        add_expr_trackable_uses(scrut, self.trackable, &mut switch_in);
        self.union_try_catch(&mut switch_in);

        restore_map_entry(&mut self.break_live, None, prev_brk);
        if let Some(k) = label_key {
            restore_map_entry(&mut self.break_live, Some(k), prev_lbl_brk);
        }

        *live = switch_in;
    }

    fn walk_let_init(
        &mut self,
        dst: &str,
        init: &mut Option<Expr>,
        live: &mut BTreeSet<String>,
        mode: PruneMode,
    ) {
        if let Some(rhs) = init {
            if mode == PruneMode::Prune
                && !live.contains(dst)
                && self.trackable.contains(dst)
                && is_pure_table_or_elem_read(rhs, self.tables)
            {
                *init = None;
                self.changed = true;
            } else {
                live.remove(dst);
                add_expr_trackable_uses(rhs, self.trackable, live);
            }
        } else {
            live.remove(dst);
        }
    }

    fn walk_labeled(
        &mut self,
        lbl: &str,
        inner: &mut Stmt,
        live: &mut BTreeSet<String>,
        mode: PruneMode,
    ) {
        match inner {
            Stmt::While(test, body) => self.walk_loop(Some(lbl), Some(test), body, live, mode),
            Stmt::LoopForever(body) => self.walk_loop(Some(lbl), None, body, live, mode),
            Stmt::Switch(scrut, cases) => self.walk_switch(Some(lbl), scrut, cases, live, mode),
            _ => {
                let key = Some(lbl.to_owned());
                let prev_brk = self.break_live.insert(key.clone(), live.clone());
                let _ = self.walk_stmt(inner, live, mode);
                restore_map_entry(&mut self.break_live, key, prev_brk);
            }
        }
    }

    fn walk_try_catch(
        &mut self,
        body: &mut Vec<Stmt>,
        binding: &str,
        handler: &mut Vec<Stmt>,
        live: &mut BTreeSet<String>,
        mode: PruneMode,
    ) {
        let mut handler_live = live.clone();
        self.walk_block(handler, &mut handler_live, mode);
        handler_live.remove(binding);

        let mut combined_catch = self.try_catch_live.last().cloned().unwrap_or_default();
        combined_catch.extend(handler_live.iter().cloned());
        self.try_catch_live.push(combined_catch);

        let mut body_live = std::mem::take(live);
        self.walk_block(body, &mut body_live, mode);
        let _ = self.try_catch_live.pop();

        body_live.extend(handler_live);
        *live = body_live;
    }

    /// Walks one statement backward, returning `false` iff the statement is a dead pure
    /// table/element store and should be deleted (`mode == PruneMode::Prune`).
    fn walk_stmt(&mut self, stmt: &mut Stmt, live: &mut BTreeSet<String>, mode: PruneMode) -> bool {
        self.union_try_catch(live);
        match stmt {
            Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(dst), rhs)) => {
                if mode == PruneMode::Prune
                    && !live.contains(dst)
                    && self.trackable.contains(dst)
                    && is_pure_table_or_elem_read(rhs, self.tables)
                {
                    self.changed = true;
                    return false;
                }
                live.remove(dst);
                add_expr_trackable_uses(rhs, self.trackable, live);
            }
            Stmt::ExprStmt(expr) => add_expr_trackable_uses(expr, self.trackable, live),
            Stmt::Let(dst, init) => self.walk_let_init(dst, init, live, mode),
            Stmt::Lets(decls) => {
                for (dst, init) in decls.iter_mut().rev() {
                    self.walk_let_init(dst, init, live, mode);
                }
            }
            Stmt::Const(dst, rhs) => {
                live.remove(dst);
                add_expr_trackable_uses(rhs, self.trackable, live);
            }
            Stmt::Return(opt) => {
                live.clear();
                self.union_try_catch(live);
                if let Some(e) = opt {
                    add_expr_trackable_uses(e, self.trackable, live);
                }
            }
            Stmt::Throw(e) => {
                live.clear();
                self.union_try_catch(live);
                add_expr_trackable_uses(e, self.trackable, live);
            }
            Stmt::Break(lbl) => {
                *live = self
                    .break_live
                    .get(lbl)
                    .cloned()
                    .unwrap_or_else(|| self.trackable.clone());
            }
            Stmt::Continue(lbl) => {
                *live = self
                    .continue_live
                    .get(lbl)
                    .cloned()
                    .unwrap_or_else(|| self.trackable.clone());
            }
            Stmt::Block(stmts) => self.walk_block(stmts, live, mode),
            Stmt::If(test, tb, eb) => {
                let mut then_live = live.clone();
                self.walk_block(tb, &mut then_live, mode);
                let mut else_live = std::mem::take(live);
                if let Some(stmts) = eb {
                    self.walk_block(stmts, &mut else_live, mode);
                }
                then_live.extend(else_live);
                add_expr_trackable_uses(test, self.trackable, &mut then_live);
                *live = then_live;
            }
            Stmt::While(test, body) => self.walk_loop(None, Some(test), body, live, mode),
            Stmt::LoopForever(body) => self.walk_loop(None, None, body, live, mode),
            Stmt::Switch(scrut, cases) => self.walk_switch(None, scrut, cases, live, mode),
            Stmt::Labeled(lbl, inner) => self.walk_labeled(lbl, inner, live, mode),
            Stmt::TryCatch {
                body,
                binding,
                handler,
            } => self.walk_try_catch(body, binding, handler, live, mode),
            Stmt::FunctionDecl { .. } | Stmt::Comment(_) | Stmt::Loc(_) | Stmt::Import { .. } => {}
        }
        self.union_try_catch(live);
        true
    }

    fn walk_block(&mut self, stmts: &mut Vec<Stmt>, live: &mut BTreeSet<String>, mode: PruneMode) {
        let mut keep = vec![true; stmts.len()];
        for i in (0..stmts.len()).rev() {
            keep[i] = self.walk_stmt(&mut stmts[i], live, mode);
        }
        if mode == PruneMode::Prune && keep.iter().any(|&k| !k) {
            let mut idx = 0usize;
            stmts.retain(|_| {
                let k = keep[idx];
                idx += 1;
                k
            });
        }
    }
}

fn strip_dead_top_level_table_consts(
    body: &mut Vec<Stmt>,
    tables: &BTreeMap<String, Vec<(i32, i32)>>,
    trackable: &BTreeSet<String>,
) -> bool {
    let cand_consts: BTreeSet<String> = body
        .iter()
        .filter_map(|stmt| match stmt {
            Stmt::Const(n, rhs)
                if trackable.contains(n) && is_pure_table_or_elem_read(rhs, tables) =>
            {
                Some(n.clone())
            }
            _ => None,
        })
        .collect();
    if cand_consts.is_empty() {
        return false;
    }
    let mut mentioned = BTreeSet::new();
    struct MentionScan<'a> {
        cands: &'a BTreeSet<String>,
        mentioned: &'a mut BTreeSet<String>,
    }
    impl Visit for MentionScan<'_> {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            if let Stmt::Const(n, rhs) = stmt {
                if self.cands.contains(n) {
                    self.visit_expr(rhs);
                    return;
                }
            }
            walk_stmt(self, stmt);
        }
        fn visit_expr(&mut self, expr: &Expr) {
            if let Expr::Ident(id) = expr {
                if self.cands.contains(id) {
                    self.mentioned.insert(id.clone());
                }
            }
            walk_expr(self, expr);
        }
    }
    MentionScan {
        cands: &cand_consts,
        mentioned: &mut mentioned,
    }
    .visit_stmts(body);

    let dead: BTreeSet<String> = cand_consts
        .into_iter()
        .filter(|c| !mentioned.contains(c))
        .collect();
    if dead.is_empty() {
        return false;
    }
    let before = body.len();
    body.retain(|stmt| !matches!(stmt, Stmt::Const(n, _) if dead.contains(n)));
    body.len() != before
}

fn rewrite_fn_bigint_table_reads(
    fn_name: &str,
    params: &[String],
    body: &mut Vec<Stmt>,
    cand_tables: &BTreeMap<String, Vec<(i32, i32)>>,
) -> bool {
    let safety = FnLocalSafety::scan(fn_name, params, body);
    // Skip if function shadows `BigInt` or `Number`.
    if safety.all_bound_idents.contains("BigInt") || safety.all_bound_idents.contains("Number") {
        return false;
    }

    let mut folder = ForwardTableFolder {
        tables: cand_tables,
        trackable: &safety.trackable_locals,
        changed: false,
    };
    let mut env = FoldEnv::new();
    let _ = folder.fold_stmts(body, &mut env);

    let mut changed = folder.changed;
    if changed && !safety.trackable_locals.is_empty() {
        let mut elim = DeadTableStoreElim {
            tables: cand_tables,
            trackable: &safety.trackable_locals,
            break_live: BTreeMap::new(),
            continue_live: BTreeMap::new(),
            try_catch_live: Vec::new(),
            changed: false,
        };
        let mut live = BTreeSet::new();
        elim.walk_block(body, &mut live, PruneMode::Prune);
        changed |= elim.changed;
        changed |= strip_dead_top_level_table_consts(body, cand_tables, &safety.trackable_locals);
    }
    changed
}

/// Folds constant-indexed `Number(BigInt.asIntN(32, T[K]))` / `>> 32n` reads (direct or through
/// local unpack temps and table aliases, including coalesced locals and outlined block-arrow
/// helpers) of internal read-only module-level `BigInt` arrays directly into signed-`Int32`
/// literals, allowing dead tables (e.g. SHA-512's `K64` `$ms$h...`) to be tree-shaken out
/// completely.
pub(super) fn fold_readonly_bigint_tables<R: HoistRow>(
    table: &BTreeMap<JsName, LinkItem>,
    lowered: &mut [R],
    live: &BTreeSet<JsName>,
    exclusions: &ProgramExclusions,
    skipped: Option<&HoistSkippedSummary>,
    binding_hints: Option<&super::BindingScanHints<'_>>,
) {
    let mut cand_tables = collect_bigint_table_candidates(table, lowered, live, exclusions);
    if cand_tables.is_empty() {
        return;
    }
    filter_readonly_bigint_tables(lowered, &mut cand_tables, skipped, binding_hints);
    if cand_tables.is_empty() {
        return;
    }
    let mut valid_names: LookupSet<&str> = LookupSet::with_capacity(cand_tables.len());
    let mut first_bytes = FirstByteMask::default();
    for k in cand_tables.keys() {
        valid_names.insert(k.as_str());
        first_bytes.insert(k.as_str());
    }
    let tasks: Vec<(usize, ())> = lowered
        .iter()
        .enumerate()
        .filter_map(|(idx, row)| {
            let item = row.entry().item()?;
            item.refs
                .iter()
                .any(|r| first_bytes.may_contain(r.as_str()) && valid_names.contains(r.as_str()))
                .then_some((idx, ()))
        })
        .collect();
    par_for_each_indexed_mut(lowered, tasks, |item_name, mut item, ()| {
        let changed = item.decl.edit_if_changed(|decl| {
            let Some((fn_name, params, body)) = unwrap_top_level_fn_like_mut(decl) else {
                return false;
            };
            let fn_name = fn_name.to_owned();
            let params = params.to_vec();
            rewrite_fn_bigint_table_reads(&fn_name, &params, body, &cand_tables)
        });
        if changed {
            *item.refs = super::super::compile::refs_of(item.decl.as_stmt(), item_name);
        }
    });
}

#[cfg(test)]
mod determinism_tests {
    use super::*;
    use crate::lower::LoweredItem;
    use crate::opt::OptStats;

    fn mk_row(name: &str, decl: Stmt) -> super::super::LoweredRow {
        let js_name = JsName::new(name.to_owned());
        let refs = super::super::super::compile::refs_of(&decl, &js_name);
        (
            js_name,
            Ok(LoweredItem {
                decl,
                refs,
                zombies: Vec::new(),
                loc: None,
                names: Vec::new(),
                dts: None,
                js_alloc_origins: Vec::new(),
                bigints: BTreeSet::new(),
                hoisted_consts: BTreeMap::new(),
            }),
            OptStats::default(),
            None,
        )
    }

    #[test]
    fn split_bigint_props_is_chunk_and_order_independent_for_nested_object_exclusions() {
        // Row A excludes `foo` (non-BigInt write `o.foo = 1`).
        let row_exclude_foo = || {
            mk_row(
                "fn_exclude_foo",
                jsast::function(
                    "fn_exclude_foo",
                    vec!["o".to_owned()],
                    vec![jsast::expr_stmt(jsast::assign(
                        AssignTarget::member(jsast::id("o"), "foo"),
                        jsast::num(1),
                    ))],
                ),
            )
        };

        // Row B contains `{ foo: (BigInt(x.bar) << 32n) | BigInt(x.baz >>> 0) }` where `x.bar`
        // is a direct argument to `BigInt(...)` inside a packed RHS for `foo`. Because `foo` is
        // excluded globally, `{ foo: ... }` remains unsplit and `bar` MUST be transitively
        // excluded regardless of whether Row A and Row B land in the same chunk (MIRES_THREADS=1)
        // or different chunks (MIRES_THREADS=4), or in reversed order!
        let packed_foo = Expr::Binary(
            BinOp::BitOr,
            Box::new(Expr::Binary(
                BinOp::Shl,
                Box::new(jsast::to_bigint(Expr::Member(
                    Box::new(jsast::id("x")),
                    "bar".to_owned(),
                ))),
                Box::new(Expr::BigInt("32".to_owned())),
            )),
            Box::new(jsast::to_bigint(Expr::Binary(
                BinOp::UShr,
                Box::new(Expr::Member(Box::new(jsast::id("x")), "baz".to_owned())),
                Box::new(jsast::num(0)),
            ))),
        );
        let row_obj_packed_foo = || {
            mk_row(
                "fn_obj_foo",
                jsast::function(
                    "fn_obj_foo",
                    vec!["x".to_owned()],
                    vec![Stmt::Return(Some(jsast::object(vec![(
                        "foo".to_owned(),
                        packed_foo.clone(),
                    )])))],
                ),
            )
        };

        // Row C packs & unpacks `bar` (and an unrelated clean BigInt prop `qux`) so `bar` WOULD
        // be split if transitive exclusion from `foo` failed (e.g. if `bar` also had a typed
        // field or zero plain reads), while `qux` MUST still be split!
        let pack_u64 = |lo: &str, hi: &str| {
            Expr::Binary(
                BinOp::BitOr,
                Box::new(Expr::Binary(
                    BinOp::Shl,
                    Box::new(jsast::to_bigint(jsast::id(hi))),
                    Box::new(Expr::BigInt("32".to_owned())),
                )),
                Box::new(jsast::to_bigint(Expr::Binary(
                    BinOp::UShr,
                    Box::new(jsast::id(lo)),
                    Box::new(jsast::num(0)),
                ))),
            )
        };
        let unpack_lo = |prop: &str| {
            jsast::call(
                jsast::id("Number"),
                vec![jsast::call(
                    jsast::member(jsast::id("BigInt"), "asIntN"),
                    vec![
                        jsast::num(32),
                        Expr::Member(Box::new(jsast::id("s")), prop.to_owned()),
                    ],
                )],
            )
        };
        let row_bar_and_qux = || {
            mk_row(
                "fn_bar_qux",
                jsast::function(
                    "fn_bar_qux",
                    vec!["s".to_owned(), "lo".to_owned(), "hi".to_owned()],
                    vec![
                        jsast::expr_stmt(jsast::assign(
                            AssignTarget::member(jsast::id("s"), "bar"),
                            pack_u64("lo", "hi"),
                        )),
                        jsast::expr_stmt(jsast::assign(
                            AssignTarget::member(jsast::id("s"), "qux"),
                            pack_u64("lo", "hi"),
                        )),
                        Stmt::Return(Some(Expr::Binary(
                            BinOp::Add,
                            Box::new(unpack_lo("bar")),
                            Box::new(unpack_lo("qux")),
                        ))),
                    ],
                ),
            )
        };
        let row_bar_extra_unpack = || {
            mk_row(
                "fn_bar_unpack",
                jsast::function(
                    "fn_bar_unpack",
                    vec!["s".to_owned()],
                    vec![Stmt::Return(Some(unpack_lo("bar")))],
                ),
            )
        };

        // Attach a typed `u64` struct field named `bar` in `table` so `bar` WOULD qualify for
        // typed-mixed splitting if NOT transitively excluded by `foo`!
        let mut interns = mires_object::jir::interns::Interns::new();
        let u64_ty = mires_object::jir::semantic::TypeId(1);
        let st_ty = mires_object::jir::semantic::TypeId(2);
        let f_bar = interns.intern_str("bar");
        let st_name = interns.intern_str("S");
        interns.intern_type(mires_object::jir::types::TypeDescriptor {
            id: u64_ty,
            name: None,
            kind: mires_object::jir::types::TypeKind::Integer {
                signed: false,
                width: mires_object::jir::types::IntWidth::W64,
            },
            layout: mires_object::jir::types::LayoutFacts::sized(
                8,
                std::num::NonZeroU64::new(8).unwrap(),
            ),
            js: mires_object::jir::types::JsFacts::plain(u64_ty),
        });
        interns.intern_type(mires_object::jir::types::TypeDescriptor {
            id: st_ty,
            name: Some(st_name),
            kind: mires_object::jir::types::TypeKind::Adt {
                def: mires_object::jir::semantic::DefinitionId {
                    crate_id: 3,
                    local_hash: 1,
                },
                args: Vec::new(),
                abi: mires_object::jir::types::NominalAbi::Rust,
                boundary: mires_object::jir::types::PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: st_name,
                    fields: mires_object::index_vec::IndexVec::from(vec![
                        mires_object::jir::types::FieldDescriptor {
                            key: mires_object::jir::types::FieldKey::Name(f_bar),
                            ty: u64_ty,
                            offset: 0,
                        },
                    ]),
                    meta: mires_object::jir::types::StructMeta::default(),
                },
            },
            layout: mires_object::jir::types::LayoutFacts::sized(
                8,
                std::num::NonZeroU64::new(8).unwrap(),
            ),
            js: mires_object::jir::types::JsFacts {
                is_indirect: true,
                ..mires_object::jir::types::JsFacts::plain(st_ty)
            },
        });
        let mut table = BTreeMap::new();
        let holder = JsName::new("type_holder".to_owned());
        table.insert(
            holder.clone(),
            LinkItem {
                name: holder.clone(),
                kind: mires_object::object::ItemKind::Fn,
                js: String::new(),
                refs: BTreeSet::new(),
                zombies: Vec::new(),
                linkage: mires_object::object::Linkage::internal(),
                debug_path: "test::type_holder".to_owned(),
                crate_name: "test".to_owned(),
                synthesized: None,
                map: crate::item::ItemMap::default(),
                dts: None,
                optimization: Default::default(),
                allocator_provider: Default::default(),
                jir: crate::item::LinkJir::SummaryOnly {
                    summary: std::sync::Arc::new(
                        mires_object::jir::summary::ItemSummary::synthetic_available(
                            holder.clone(),
                            None,
                        ),
                    ),
                    linked_interns: Some(std::sync::Arc::new(interns)),
                },
            },
        );
        let live: BTreeSet<JsName> = [holder].into_iter().collect();
        let exclusions = ProgramExclusions {
            raw_tokens: BTreeSet::new(),
            raw_strings: BTreeSet::new(),
            boundary_fields: BTreeSet::new(),
            boundary_variants: BTreeSet::new(),
        };
        let opts = Opts::for_profile(mires_object::opts::Profile::ReleaseSpeed);

        let run_case = |rows: &mut [super::super::LoweredRow],
                        chunks: &[std::ops::Range<usize>]|
         -> BTreeMap<String, String> {
            split_bigint_props_with_chunks(&table, &live, rows, &exclusions, &opts, None, chunks);
            rows.iter()
                .map(|r| {
                    (
                        r.0.as_str().to_owned(),
                        r.1.as_ref().unwrap().decl.to_string(),
                    )
                })
                .collect()
        };

        // Case 1: Single chunk (MIRES_THREADS=1).
        let mut rows_t1 = vec![
            row_exclude_foo(),
            row_obj_packed_foo(),
            row_bar_and_qux(),
            row_bar_extra_unpack(),
        ];
        let out_t1 = run_case(&mut rows_t1, std::slice::from_ref(&(0..4)));

        // Case 2: Four chunks (MIRES_THREADS=4), separating `row_exclude_foo` and
        // `row_obj_packed_foo` across chunk boundaries.
        let mut rows_t4 = vec![
            row_exclude_foo(),
            row_obj_packed_foo(),
            row_bar_and_qux(),
            row_bar_extra_unpack(),
        ];
        let out_t4 = run_case(&mut rows_t4, &[0..1, 1..2, 2..3, 3..4]);

        // Case 3: Reversed order (packed `{ foo: ... }` BEFORE `o.foo = 1`).
        let mut rows_rev = vec![
            row_obj_packed_foo(),
            row_bar_and_qux(),
            row_bar_extra_unpack(),
            row_exclude_foo(),
        ];
        let out_rev = run_case(&mut rows_rev, std::slice::from_ref(&(0..4)));

        assert_eq!(
            out_t1, out_t4,
            "split_bigint_props must produce bit-identical JS across single-chunk (1 thread) and 4-chunk (4 threads)"
        );
        assert_eq!(
            out_t1, out_rev,
            "split_bigint_props must produce bit-identical JS regardless of row order"
        );
        assert!(
            !out_t1["fn_bar_qux"].contains("bar$lo"),
            "`bar` must be transitively excluded via excluded outer key `foo`: {}",
            out_t1["fn_bar_qux"]
        );
        assert!(
            out_t1["fn_bar_qux"].contains("qux$lo"),
            "unrelated `qux` must still be split: {}",
            out_t1["fn_bar_qux"]
        );
    }
}
