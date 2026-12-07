//! Whole-program `BigInt` object property `(lo, hi)` splitting.

use std::collections::{BTreeMap, BTreeSet};

use crate::item::{ItemKind, JsName, LinkItem};
use crate::jsast::{
    self, walk_assign_target, walk_expr, walk_stmt, ArgOrElem, ArrowBody, AssignTarget, BinOp,
    Expr, Stmt, UnOp, Visit, VisitMut,
};

use crate::lower::js::ast_util;

use super::exclusions::{collect_js_text_tokens_and_strings, ProgramExclusions};
use super::tables::{
    disqualify_non_lowered_refs, exact_int_lit, filter_readonly_array_items, stmts_bind_any,
};
use super::{
    declare_binding, par_chunks, par_for_each_lowered_mut, LocalBindingState, LoweredEntry,
    LoweredRow,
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
    Lo,
    Hi,
}

fn is_bigint_32(expr: &Expr) -> bool {
    match expr {
        Expr::BigInt(d) => d == "32",
        Expr::Call(c, args) => {
            matches!(&**c, Expr::Ident(n) if n == "BigInt")
                && matches!(
                    args.as_slice(),
                    [ArgOrElem::Value(Expr::Str(s))] if s == "32"
                )
                || matches!(&**c, Expr::Ident(n) if n == "BigInt")
                    && matches!(
                        args.as_slice(),
                        [ArgOrElem::Value(Expr::Num(n))] if *n == 32.0
                    )
        }
        _ => false,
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

fn parse_bigint_const(expr: &Expr) -> Option<(i32, i32)> {
    fn parse_i128(e: &Expr) -> Option<i128> {
        match e {
            Expr::BigInt(s) => s.parse::<i128>().ok(),
            Expr::Unary(UnOp::Neg, inner) => parse_i128(inner)?.checked_neg(),
            Expr::Call(c, args) if matches!(&**c, Expr::Ident(n) if n == "BigInt") => {
                match args.as_slice() {
                    [ArgOrElem::Value(Expr::Str(s))] => s.parse::<i128>().ok(),
                    [ArgOrElem::Value(Expr::Num(n))] if n.is_finite() && n.fract() == 0.0 => {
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

fn is_pure_no_call(expr: &Expr) -> bool {
    match expr {
        Expr::Num(_)
        | Expr::RawNum(_)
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

fn is_pure_obj(expr: &Expr) -> bool {
    match expr {
        Expr::Ident(_) => true,
        Expr::Member(inner, _) => is_pure_obj(inner),
        Expr::Index(inner, idx) => {
            is_pure_obj(inner) && matches!(&**idx, Expr::Ident(_) | Expr::Num(_) | Expr::RawNum(_))
        }
        _ => false,
    }
}

fn is_unsigned_32_expr(expr: &Expr) -> bool {
    match expr {
        Expr::Binary(BinOp::UShr, _, r) => matches!(&**r, Expr::Num(n) if *n == 0.0),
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

fn check_pack_pair<'a>(shifted: &'a Expr, low: &'a Expr) -> Option<(&'a Expr, &'a Expr)> {
    let Expr::Binary(BinOp::Shl, hi_call, shift) = shifted else {
        return None;
    };
    if !is_bigint_32(shift) {
        return None;
    }
    let hi_arg = extract_bigint_call_arg(hi_call)?;
    let lo_arg = extract_bigint_call_arg(low)?;
    if is_pure_no_call(lo_arg) && is_pure_no_call(hi_arg) && is_unsigned_32_expr(lo_arg) {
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

enum PackedRhs<'a> {
    Const,
    Pack(&'a Expr, &'a Expr),
    MemberCopy(&'a Expr),
}

fn classify_prop_rhs<'a>(expr: &'a Expr, prop: &str) -> Option<PackedRhs<'a>> {
    if parse_bigint_const(expr).is_some() {
        return Some(PackedRhs::Const);
    }
    if let Some((lo, hi)) = extract_pack_bigint(expr) {
        return Some(PackedRhs::Pack(lo, hi));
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
        Expr::Binary(BinOp::BitOr, inner, z) if matches!(&**z, Expr::Num(n) if *n == 0.0) => {
            inner.as_ref()
        }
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
        Expr::Binary(BinOp::Shr, base, shift) if is_bigint_32(shift) => {
            Some((UnpackPart::Hi, base.as_ref()))
        }
        other => Some((UnpackPart::Lo, other)),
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

fn collect_fn_unpack_temps(params: &[String], body: &[Stmt]) -> BTreeMap<String, String> {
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
                Stmt::Raw(text) => disqualify_raw_tokens(text, &mut self.0.states),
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
                Stmt::Raw(text) => disqualify_raw_tokens(text, &mut self.states),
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
        let lo_name = format!("{name}$lo");
        let hi_name = format!("{name}$hi");
        if scan.states.contains_key(&lo_name) || scan.states.contains_key(&hi_name) {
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
}

fn insert_excluded_prop_and_base(excluded: &mut BTreeSet<String>, name: &str) {
    excluded.insert(name.to_owned());
    if let Some(base) = name
        .strip_suffix("$lo")
        .or_else(|| name.strip_suffix("$hi"))
    {
        excluded.insert(base.to_owned());
    }
}

struct BigIntPropScanner<'a> {
    base_excluded: &'a BTreeSet<String>,
    excluded: BTreeSet<String>,
    has_pack_write: BTreeSet<String>,
}

impl BigIntPropScanner<'_> {
    fn exclude_prop_and_base(&mut self, name: &str) {
        insert_excluded_prop_and_base(&mut self.excluded, name);
    }

    fn is_excluded(&self, name: &str) -> bool {
        self.base_excluded.contains(name) || self.excluded.contains(name)
    }

    fn scan_stmt(&mut self, stmt: &Stmt, temp_props: &BTreeMap<String, String>) {
        struct S<'a, 'b, 'e> {
            scanner: &'a mut BigIntPropScanner<'e>,
            temp_props: &'b BTreeMap<String, String>,
        }
        impl<'a, 'b, 'e> S<'a, 'b, 'e> {
            fn temp_prop_load<'x>(&self, name: &str, rhs: &'x Expr) -> Option<&'x Expr> {
                match rhs {
                    Expr::Member(obj, k)
                        if self.temp_props.get(name).is_some_and(|p| p == k)
                            && is_pure_obj(obj) =>
                    {
                        Some(obj.as_ref())
                    }
                    _ => None,
                }
            }

            fn scan_prop_rhs(&mut self, prop: &str, rhs: &Expr) {
                match classify_prop_rhs(rhs, prop) {
                    Some(PackedRhs::Const) => {
                        self.scanner.has_pack_write.insert(prop.to_owned());
                    }
                    Some(PackedRhs::Pack(lo, hi)) => {
                        self.scanner.has_pack_write.insert(prop.to_owned());
                        self.visit_expr(lo);
                        self.visit_expr(hi);
                    }
                    Some(PackedRhs::MemberCopy(rhs_obj)) => {
                        self.visit_expr(rhs_obj);
                    }
                    None => {
                        self.scanner.exclude_prop_and_base(prop);
                        self.visit_expr(rhs);
                    }
                }
            }
        }

        impl Visit for S<'_, '_, '_> {
            fn visit_stmt(&mut self, stmt: &Stmt) {
                match stmt {
                    Stmt::FunctionDecl { params, body, .. } => {
                        let inner_temps = collect_fn_unpack_temps(params, body);
                        S {
                            scanner: self.scanner,
                            temp_props: &inner_temps,
                        }
                        .visit_stmts(body);
                    }
                    Stmt::ExprStmt(Expr::Assign(lhs, rhs)) => match lhs {
                        AssignTarget::Ident(v) => {
                            if let Some(obj) = self.temp_prop_load(v, rhs) {
                                self.visit_expr(obj);
                            } else {
                                self.visit_assign_target(lhs);
                                self.visit_expr(rhs);
                            }
                        }
                        AssignTarget::Member(lhs_obj, k) => {
                            self.visit_expr(lhs_obj);
                            if is_pure_obj(lhs_obj) {
                                self.scan_prop_rhs(k, rhs);
                            } else {
                                self.scanner.exclude_prop_and_base(k);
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
                        } else {
                            self.visit_expr(rhs);
                        }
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
                if let AssignTarget::Member(obj, k) = target {
                    self.scanner.exclude_prop_and_base(k);
                    self.visit_expr(obj);
                    return;
                }
                walk_assign_target(self, target);
            }

            fn visit_expr(&mut self, expr: &Expr) {
                if let Some((_, inner)) = match_unpack_bigint_part(expr) {
                    match inner {
                        Expr::Member(obj, _) if is_pure_obj(obj) => {
                            self.visit_expr(obj);
                            return;
                        }
                        Expr::Ident(v) if self.temp_props.contains_key(v) => return,
                        _ => {}
                    }
                }
                match expr {
                    Expr::Str(s) => self.scanner.exclude_prop_and_base(s),
                    Expr::Object(entries) => {
                        let mut seen_keys = BTreeSet::new();
                        for (k, val) in entries {
                            if !seen_keys.insert(k.as_str()) {
                                self.scanner.exclude_prop_and_base(k);
                            }
                            if is_fixed_blacklisted_prop(k) || self.scanner.is_excluded(k) {
                                self.scanner.exclude_prop_and_base(k);
                                self.visit_expr(val);
                                continue;
                            }
                            self.scan_prop_rhs(k, val);
                        }
                    }
                    Expr::Member(obj, k) => {
                        self.scanner.exclude_prop_and_base(k);
                        self.visit_expr(obj);
                    }
                    Expr::Arrow(params, body) => match body {
                        ArrowBody::Expr(b) => {
                            let empty = BTreeMap::new();
                            S {
                                scanner: self.scanner,
                                temp_props: &empty,
                            }
                            .visit_expr(b);
                        }
                        ArrowBody::Block(stmts) => {
                            let inner_temps = collect_fn_unpack_temps(params, stmts);
                            S {
                                scanner: self.scanner,
                                temp_props: &inner_temps,
                            }
                            .visit_stmts(stmts);
                        }
                    },
                    _ => walk_expr(self, expr),
                }
            }
        }
        S {
            scanner: self,
            temp_props,
        }
        .visit_stmt(stmt);
    }
}

struct BigIntPropRewriter<'a> {
    split_props: &'a BTreeSet<String>,
    temp_props: BTreeMap<String, String>,
    changed: bool,
}

impl BigIntPropRewriter<'_> {
    fn with_temp_props<F: FnOnce(&mut Self)>(&mut self, next: BTreeMap<String, String>, f: F) {
        let prev = std::mem::replace(&mut self.temp_props, next);
        f(self);
        self.temp_props = prev;
    }

    fn split_rhs_expr(&mut self, expr: Expr, prop: &str) -> (Expr, Expr) {
        if let Some((lo, hi)) = parse_bigint_const(&expr) {
            return (jsast::num(f64::from(lo)), jsast::num(f64::from(hi)));
        }
        if let Some((lo_ref, hi_ref)) = extract_pack_bigint(&expr) {
            let mut lo = to_clean_i32_expr(lo_ref.clone());
            let mut hi = to_clean_i32_expr(hi_ref.clone());
            self.with_temp_props(BTreeMap::new(), |this| {
                this.visit_expr_mut(&mut lo);
                this.visit_expr_mut(&mut hi);
            });
            return (lo, hi);
        }
        if let Expr::Member(mut obj, k) = expr {
            debug_assert_eq!(k, prop);
            self.with_temp_props(BTreeMap::new(), |this| {
                this.visit_expr_mut(&mut obj);
            });
            return (
                Expr::Member(obj.clone(), format!("{prop}$lo")),
                Expr::Member(obj, format!("{prop}$hi")),
            );
        }
        unreachable!("validated split_rhs_expr must match Const, Pack, or MemberCopy");
    }

    fn split_temp_decl_init(
        &mut self,
        name: &str,
        prop: &str,
        init: Option<Expr>,
    ) -> [(String, Option<Expr>); 2] {
        self.changed = true;
        match init {
            None => [(format!("{name}$lo"), None), (format!("{name}$hi"), None)],
            Some(Expr::Member(mut obj, _)) => {
                self.visit_expr_mut(&mut obj);
                [
                    (
                        format!("{name}$lo"),
                        Some(Expr::Member(obj.clone(), format!("{prop}$lo"))),
                    ),
                    (
                        format!("{name}$hi"),
                        Some(Expr::Member(obj, format!("{prop}$hi"))),
                    ),
                ]
            }
            Some(_) => unreachable!("validated temp init"),
        }
    }

    /// Expands statement forms that split into multiple statements into `out`.
    /// Returns `None` if `stmt` was expanded and pushed into `out`, or `Some(stmt)` otherwise.
    fn try_expand_stmt(&mut self, stmt: Stmt, out: &mut Vec<Stmt>) -> Option<Stmt> {
        match stmt {
            Stmt::Let(n, init)
                if self
                    .temp_props
                    .get(&n)
                    .is_some_and(|p| self.split_props.contains(p)) =>
            {
                let p = self.temp_props[&n].clone();
                let had_init = init.is_some();
                let [(lo_name, lo_init), (hi_name, hi_init)] =
                    self.split_temp_decl_init(&n, &p, init);
                if had_init {
                    out.push(Stmt::Let(lo_name, lo_init));
                    out.push(Stmt::Let(hi_name, hi_init));
                } else {
                    out.push(Stmt::Lets(vec![(lo_name, None), (hi_name, None)]));
                }
                None
            }
            Stmt::ExprStmt(Expr::Assign(lhs, rhs)) => match (&lhs, &*rhs) {
                (AssignTarget::Ident(v), Expr::Member(obj, k))
                    if self.temp_props.get(v).is_some_and(|p| p == k)
                        && self.split_props.contains(k) =>
                {
                    let mut obj_cloned = (**obj).clone();
                    self.visit_expr_mut(&mut obj_cloned);
                    self.changed = true;
                    out.push(Stmt::ExprStmt(jsast::assign(
                        AssignTarget::ident(format!("{v}$lo")),
                        Expr::Member(Box::new(obj_cloned.clone()), format!("{k}$lo")),
                    )));
                    out.push(Stmt::ExprStmt(jsast::assign(
                        AssignTarget::ident(format!("{v}$hi")),
                        Expr::Member(Box::new(obj_cloned), format!("{k}$hi")),
                    )));
                    None
                }
                (AssignTarget::Member(lhs_obj, k), _) if self.split_props.contains(k) => {
                    let mut lhs_obj = (**lhs_obj).clone();
                    self.visit_expr_mut(&mut lhs_obj);
                    let prop = k.clone();
                    let (lo_rhs, hi_rhs) = self.split_rhs_expr(*rhs, &prop);
                    self.changed = true;
                    out.push(Stmt::ExprStmt(jsast::assign(
                        AssignTarget::member(lhs_obj.clone(), format!("{prop}$lo")),
                        lo_rhs,
                    )));
                    out.push(Stmt::ExprStmt(jsast::assign(
                        AssignTarget::member(lhs_obj, format!("{prop}$hi")),
                        hi_rhs,
                    )));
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
        let mut out = Vec::with_capacity(stmts.len());
        for stmt in std::mem::take(stmts) {
            if let Some(mut kept) = self.try_expand_stmt(stmt, &mut out) {
                self.visit_stmt_mut(&mut kept);
                out.push(kept);
            }
        }
        *stmts = out;
    }

    fn visit_stmt_mut(&mut self, stmt: &mut Stmt) {
        match stmt {
            Stmt::FunctionDecl { params, body, .. } => {
                let inner_temps = collect_fn_unpack_temps(params, body)
                    .into_iter()
                    .filter(|(_, p)| self.split_props.contains(p))
                    .collect();
                self.with_temp_props(inner_temps, |this| this.visit_block_mut(body));
            }
            Stmt::Lets(decls) => {
                let mut new_decls = Vec::with_capacity(decls.len());
                for (n, mut init) in std::mem::take(decls) {
                    if let Some(p) = self
                        .temp_props
                        .get(&n)
                        .filter(|p| self.split_props.contains(*p))
                        .cloned()
                    {
                        new_decls.extend(self.split_temp_decl_init(&n, &p, init));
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
            let suffix = match part {
                UnpackPart::Lo => "$lo",
                UnpackPart::Hi => "$hi",
            };
            match inner {
                Expr::Member(obj, k) if self.split_props.contains(k) => {
                    let mut new_obj = (**obj).clone();
                    self.visit_expr_mut(&mut new_obj);
                    *expr = Expr::Member(Box::new(new_obj), format!("{k}{suffix}"));
                    self.changed = true;
                    return;
                }
                Expr::Ident(v)
                    if self
                        .temp_props
                        .get(v)
                        .is_some_and(|p| self.split_props.contains(p)) =>
                {
                    *expr = Expr::Ident(format!("{v}{suffix}"));
                    self.changed = true;
                    return;
                }
                _ => {}
            }
        }
        match expr {
            Expr::Object(entries) => {
                let mut new_entries = Vec::with_capacity(entries.len());
                for (k, mut v) in std::mem::take(entries) {
                    if self.split_props.contains(&k) {
                        let (lo_expr, hi_expr) = self.split_rhs_expr(v, &k);
                        new_entries.push((format!("{k}$lo"), lo_expr));
                        new_entries.push((format!("{k}$hi"), hi_expr));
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
                    .filter(|(_, p)| self.split_props.contains(p))
                    .collect();
                self.with_temp_props(inner_temps, |this| this.visit_block_mut(stmts));
            }
            _ => jsast::walk_expr_mut(self, expr),
        }
    }
}

pub(super) fn split_bigint_props(lowered: &mut [LoweredRow], exclusions: &ProgramExclusions) {
    let mut base_excluded: BTreeSet<String> = BTreeSet::new();
    for s in exclusions
        .raw_tokens
        .iter()
        .chain(exclusions.raw_strings.iter())
        .chain(exclusions.boundary_fields.iter())
    {
        insert_excluded_prop_and_base(&mut base_excluded, s);
    }

    let chunks = par_chunks(lowered.len());
    let partials: Vec<(BTreeSet<String>, BTreeSet<String>)> = crate::par::map(&chunks, |range| {
        let mut scanner = BigIntPropScanner {
            base_excluded: &base_excluded,
            excluded: BTreeSet::new(),
            has_pack_write: BTreeSet::new(),
        };
        let empty = BTreeMap::new();
        for row in &lowered[range.clone()] {
            if let Some(item) = LoweredEntry::from_row(row).item() {
                scanner.scan_stmt(&item.decl, &empty);
            }
        }
        (scanner.excluded, scanner.has_pack_write)
    });

    let mut excluded = base_excluded;
    let mut has_pack_write: BTreeSet<String> = BTreeSet::new();
    for (part_excl, part_writes) in partials {
        excluded.extend(part_excl);
        has_pack_write.extend(part_writes);
    }

    let split_props: BTreeSet<String> = has_pack_write
        .into_iter()
        .filter(|p| !is_fixed_blacklisted_prop(p) && !excluded.contains(p))
        .collect();
    if split_props.is_empty() {
        return;
    }

    par_for_each_lowered_mut(lowered, |item_name, item| {
        let mut rewriter = BigIntPropRewriter {
            split_props: &split_props,
            temp_props: BTreeMap::new(),
            changed: false,
        };
        rewriter.visit_stmt_mut(&mut item.decl);
        if rewriter.changed {
            item.refs = super::super::lane::refs_of(&item.decl, item_name);
        }
    });
}

// =============================================================================================
// Whole-program read-only `BigInt` lookup-table constant-index folding (`K64[0..79]`, etc.)
// =============================================================================================

/// Collects single-write local aliases `alias = T` inside a function body whose every use is
/// strictly read-only `alias[idx]` or `alias.length`.
fn collect_fn_table_aliases(
    params: &[String],
    body: &[Stmt],
    cands: &BTreeSet<String>,
) -> BTreeMap<String, String> {
    struct AliasScan<'a> {
        cands: &'a BTreeSet<String>,
        states: BTreeMap<String, LocalBindingState<String>>,
        in_nested: bool,
    }

    impl AliasScan<'_> {
        fn disqualify(&mut self, name: &str) {
            self.states
                .insert(name.to_owned(), LocalBindingState::Disqualified);
        }
    }

    impl Visit for AliasScan<'_> {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            match stmt {
                Stmt::ExprStmt(Expr::Assign(lhs, rhs)) => {
                    if !self.in_nested {
                        if let (AssignTarget::Ident(dst), Expr::Ident(src)) = (lhs, rhs.as_ref()) {
                            if self.cands.contains(src) && dst != src {
                                match self.states.get_mut(dst) {
                                    Some(state) => state.bind_once(src.clone()),
                                    None => self.disqualify(dst),
                                }
                                return;
                            }
                            self.disqualify(dst);
                            return;
                        }
                    }
                    self.visit_assign_target(lhs);
                    self.visit_expr(rhs);
                }
                Stmt::Let(n, init) => {
                    if let Some(e) = init {
                        self.disqualify(n);
                        self.visit_expr(e);
                    } else {
                        declare_binding(&mut self.states, n);
                    }
                }
                Stmt::Lets(decls) => {
                    for (n, init) in decls {
                        if let Some(e) = init {
                            self.disqualify(n);
                            self.visit_expr(e);
                        } else {
                            declare_binding(&mut self.states, n);
                        }
                    }
                }
                Stmt::Const(n, e) => {
                    self.disqualify(n);
                    self.visit_expr(e);
                }
                Stmt::TryCatch { binding, .. } => {
                    self.disqualify(binding);
                    walk_stmt(self, stmt);
                }
                Stmt::FunctionDecl { name, params, .. } => {
                    self.disqualify(name);
                    for p in params {
                        self.disqualify(p);
                    }
                    let prev = self.in_nested;
                    self.in_nested = true;
                    walk_stmt(self, stmt);
                    self.in_nested = prev;
                }
                Stmt::Raw(text) => disqualify_raw_tokens(text, &mut self.states),
                _ => walk_stmt(self, stmt),
            }
        }
        fn visit_assign_target(&mut self, target: &AssignTarget) {
            match target {
                AssignTarget::Ident(id) => self.disqualify(id),
                AssignTarget::Member(obj, _) => self.visit_expr(obj),
                AssignTarget::Index(obj, idx) => {
                    self.visit_expr(obj);
                    self.visit_expr(idx);
                }
            }
        }
        fn visit_expr(&mut self, expr: &Expr) {
            match expr {
                Expr::Ident(id) => self.disqualify(id),
                Expr::Index(obj, idx) => {
                    if !self.in_nested {
                        if let Expr::Ident(id) = obj.as_ref() {
                            if let Some(state) = self.states.get_mut(id) {
                                state.record_read();
                            }
                            self.visit_expr(idx);
                            return;
                        }
                    }
                    self.visit_expr(obj);
                    self.visit_expr(idx);
                }
                Expr::Member(obj, prop) => {
                    if !self.in_nested && prop == "length" {
                        if let Expr::Ident(id) = obj.as_ref() {
                            if let Some(state) = self.states.get_mut(id) {
                                state.record_read();
                            }
                            return;
                        }
                    }
                    self.visit_expr(obj);
                }
                Expr::Arrow(params, _) => {
                    for p in params {
                        self.disqualify(p);
                    }
                    let prev = self.in_nested;
                    self.in_nested = true;
                    walk_expr(self, expr);
                    self.in_nested = prev;
                }
                _ => walk_expr(self, expr),
            }
        }
    }

    let mut scan = AliasScan {
        cands,
        states: params
            .iter()
            .map(|p| (p.clone(), LocalBindingState::Disqualified))
            .collect(),
        in_nested: false,
    };
    scan.visit_stmts(body);

    scan.states
        .into_iter()
        .filter_map(|(alias, state)| state.into_bound().map(|target| (alias, target)))
        .collect()
}

fn collect_bigint_table_candidates(
    table: &BTreeMap<JsName, LinkItem>,
    lowered: &[LoweredRow],
    live: &BTreeSet<JsName>,
    exclusions: &ProgramExclusions,
) -> BTreeMap<String, Vec<(i32, i32)>> {
    let mut cand_tables: BTreeMap<String, Vec<(i32, i32)>> = BTreeMap::new();
    for row in lowered {
        let entry = LoweredEntry::from_row(row);
        let item_name = entry.name;
        let Some(item) = entry.item() else { continue };
        if !live.contains(item_name) {
            continue;
        }
        if table
            .get(item_name)
            .is_some_and(|t| t.linkage.is_exported() || t.kind == ItemKind::Import)
        {
            continue;
        }
        fn unwrap_array(expr: &Expr) -> Option<&Vec<ArgOrElem>> {
            match expr {
                Expr::Array(elems) => Some(elems),
                // ES2018 target wraps top-level BigInt arrays in
                // `typeof BigInt === "function" ? [...] : []` for load safety.
                Expr::Cond(cond, then_e, else_e)
                    if matches!(
                        cond.as_ref(),
                        Expr::Binary(BinOp::StrictEq, lhs, rhs)
                            if matches!(
                                lhs.as_ref(),
                                Expr::Unary(UnOp::TypeOf, id)
                                    if matches!(id.as_ref(), Expr::Ident(n) if n == "BigInt")
                            ) && matches!(rhs.as_ref(), Expr::Str(s) if s == "function")
                    ) && matches!(else_e.as_ref(), Expr::Array(e) if e.is_empty()) =>
                {
                    match then_e.as_ref() {
                        Expr::Array(elems) => Some(elems),
                        _ => None,
                    }
                }
                _ => None,
            }
        }
        let arr_opt = match &item.decl {
            Stmt::Const(n, init) | Stmt::Let(n, Some(init)) if n == item_name.as_str() => {
                unwrap_array(init)
            }
            _ => None,
        };
        let Some(elems) = arr_opt else { continue };
        if elems.len() < 2 || exclusions.raw_tokens.contains(item_name.as_str()) {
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

fn filter_readonly_bigint_tables(
    lowered: &[LoweredRow],
    cand_tables: &mut BTreeMap<String, Vec<(i32, i32)>>,
) {
    let mut valid_names: BTreeSet<String> = cand_tables.keys().cloned().collect();
    filter_readonly_array_items(lowered, &mut valid_names, Some(collect_fn_table_aliases));
    cand_tables.retain(|name, _| valid_names.contains(name));
}

fn rewrite_fn_bigint_table_reads(
    params: &[String],
    body: &mut Vec<Stmt>,
    cand_tables: &BTreeMap<String, Vec<(i32, i32)>>,
    valid_names: &BTreeSet<String>,
) -> bool {
    // Skip if function shadows `BigInt` or `Number`.
    if params.iter().any(|p| p == "BigInt" || p == "Number")
        || stmts_bind_any(body, &["BigInt", "Number"])
    {
        return false;
    }

    let aliases = collect_fn_table_aliases(params, body, valid_names);

    // Collect single-write temps `tmp = table_or_alias[const_K]` whose every read is
    // `Number(BigInt.asIntN(32, tmp))` or `Number(BigInt.asIntN(32, tmp >> 32n))`.
    struct ConstTempScan<'a> {
        tables: &'a BTreeMap<String, Vec<(i32, i32)>>,
        aliases: &'a BTreeMap<String, String>,
        states: BTreeMap<String, LocalBindingState<(i32, i32)>>,
        in_nested: bool,
    }
    impl ConstTempScan<'_> {
        fn disqualify(&mut self, name: &str) {
            self.states
                .insert(name.to_owned(), LocalBindingState::Disqualified);
        }

        fn resolve_table_const(&self, obj: &Expr, idx: &Expr) -> Option<(i32, i32)> {
            let Expr::Ident(id) = obj else {
                return None;
            };
            let tname = self.aliases.get(id).unwrap_or(id);
            let elems = self.tables.get(tname)?;
            let k = exact_int_lit(idx)?;
            if k < 0 {
                return None;
            }
            elems.get(usize::try_from(k).ok()?).copied()
        }
    }
    impl Visit for ConstTempScan<'_> {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            match stmt {
                Stmt::ExprStmt(Expr::Assign(lhs, rhs)) => {
                    if let AssignTarget::Ident(dst) = lhs {
                        if !self.in_nested {
                            if let Expr::Index(obj, idx) = rhs.as_ref() {
                                if let Some(pair) = self.resolve_table_const(obj, idx) {
                                    match self.states.get_mut(dst) {
                                        Some(state) => state.bind_once(pair),
                                        None => self.disqualify(dst),
                                    }
                                    return;
                                }
                            }
                        }
                        self.disqualify(dst);
                        self.visit_expr(rhs);
                        return;
                    }
                    self.visit_assign_target(lhs);
                    self.visit_expr(rhs);
                }
                Stmt::Let(n, init) => {
                    if let Some(e) = init {
                        self.disqualify(n);
                        self.visit_expr(e);
                    } else {
                        declare_binding(&mut self.states, n);
                    }
                }
                Stmt::Lets(ds) => {
                    for (n, init) in ds {
                        if let Some(e) = init {
                            self.disqualify(n);
                            self.visit_expr(e);
                        } else {
                            declare_binding(&mut self.states, n);
                        }
                    }
                }
                Stmt::Const(n, e) => {
                    self.disqualify(n);
                    self.visit_expr(e);
                }
                Stmt::TryCatch { binding, .. } => {
                    self.disqualify(binding);
                    walk_stmt(self, stmt);
                }
                Stmt::FunctionDecl { name, params, .. } => {
                    self.disqualify(name);
                    for p in params {
                        self.disqualify(p);
                    }
                    let prev = self.in_nested;
                    self.in_nested = true;
                    walk_stmt(self, stmt);
                    self.in_nested = prev;
                }
                Stmt::Raw(text) => disqualify_raw_tokens(text, &mut self.states),
                _ => walk_stmt(self, stmt),
            }
        }
        fn visit_assign_target(&mut self, target: &AssignTarget) {
            if let AssignTarget::Ident(id) = target {
                self.disqualify(id);
            }
            walk_assign_target(self, target);
        }
        fn visit_expr(&mut self, expr: &Expr) {
            if !self.in_nested {
                if let Some((_, Expr::Ident(id))) = match_unpack_bigint_part(expr) {
                    if let Some(state) = self.states.get_mut(id) {
                        state.record_read();
                    }
                    return;
                }
            }
            match expr {
                Expr::Ident(id) => self.disqualify(id),
                Expr::Arrow(params, _) => {
                    for p in params {
                        self.disqualify(p);
                    }
                    let prev = self.in_nested;
                    self.in_nested = true;
                    walk_expr(self, expr);
                    self.in_nested = prev;
                }
                _ => walk_expr(self, expr),
            }
        }
    }

    let mut tscan = ConstTempScan {
        tables: cand_tables,
        aliases: &aliases,
        states: params
            .iter()
            .map(|p| (p.clone(), LocalBindingState::Disqualified))
            .collect(),
        in_nested: false,
    };
    tscan.visit_stmts(body);

    let folded_temps: BTreeMap<String, (i32, i32)> = tscan
        .states
        .into_iter()
        .filter_map(|(tmp, state)| state.into_bound().map(|pair| (tmp, pair)))
        .collect();

    struct TableFoldRewriter<'a> {
        tables: &'a BTreeMap<String, Vec<(i32, i32)>>,
        aliases: &'a BTreeMap<String, String>,
        folded_temps: &'a BTreeMap<String, (i32, i32)>,
        changed: bool,
    }
    impl VisitMut for TableFoldRewriter<'_> {
        fn visit_block_mut(&mut self, stmts: &mut Vec<Stmt>) {
            let mut out = Vec::with_capacity(stmts.len());
            for mut stmt in std::mem::take(stmts) {
                if let Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(dst), _)) = &stmt {
                    if self.folded_temps.contains_key(dst) {
                        self.changed = true;
                        continue;
                    }
                }
                self.visit_stmt_mut(&mut stmt);
                out.push(stmt);
            }
            *stmts = out;
        }
        fn visit_expr_mut(&mut self, expr: &mut Expr) {
            if let Some((part, inner)) = match_unpack_bigint_part(expr) {
                let pair = match inner {
                    Expr::Ident(tmp) => self.folded_temps.get(tmp).copied(),
                    Expr::Index(obj, idx) => {
                        if let (Expr::Ident(id), Some(k)) = (obj.as_ref(), exact_int_lit(idx)) {
                            if k >= 0 {
                                let tname = self.aliases.get(id).unwrap_or(id);
                                self.tables
                                    .get(tname)
                                    .and_then(|elems| elems.get(usize::try_from(k).ok()?))
                                    .copied()
                            } else {
                                None
                            }
                        } else {
                            None
                        }
                    }
                    _ => None,
                };
                if let Some((lo, hi)) = pair {
                    *expr = jsast::num(f64::from(match part {
                        UnpackPart::Lo => lo,
                        UnpackPart::Hi => hi,
                    }));
                    self.changed = true;
                    return;
                }
            }
            jsast::walk_expr_mut(self, expr);
        }
    }

    let mut rw = TableFoldRewriter {
        tables: cand_tables,
        aliases: &aliases,
        folded_temps: &folded_temps,
        changed: false,
    };
    rw.visit_block_mut(body);

    // Remove now-dead local alias assignments `alias = T;` if `alias` is no longer read.
    if rw.changed && !aliases.is_empty() {
        strip_dead_table_aliases(body, &aliases);
    }
    rw.changed
}

fn strip_dead_table_aliases(body: &mut Vec<Stmt>, aliases: &BTreeMap<String, String>) {
    let mut still_read: BTreeSet<String> = BTreeSet::new();
    struct AliasReadScan<'a> {
        aliases: &'a BTreeMap<String, String>,
        still_read: &'a mut BTreeSet<String>,
    }
    impl Visit for AliasReadScan<'_> {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            if let Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(dst), rhs)) = stmt {
                if let Expr::Ident(src) = rhs.as_ref() {
                    if self.aliases.get(dst).is_some_and(|t| t == src) {
                        return;
                    }
                }
            }
            walk_stmt(self, stmt);
        }
        fn visit_assign_target(&mut self, target: &AssignTarget) {
            if let AssignTarget::Ident(id) = target {
                if self.aliases.contains_key(id) {
                    self.still_read.insert(id.clone());
                }
            }
            walk_assign_target(self, target);
        }
        fn visit_expr(&mut self, expr: &Expr) {
            if let Expr::Ident(id) = expr {
                if self.aliases.contains_key(id) {
                    self.still_read.insert(id.clone());
                }
            }
            walk_expr(self, expr);
        }
    }
    AliasReadScan {
        aliases,
        still_read: &mut still_read,
    }
    .visit_stmts(body);

    let dead_aliases: BTreeSet<String> = aliases
        .keys()
        .filter(|a| !still_read.contains(*a))
        .cloned()
        .collect();
    if !dead_aliases.is_empty() {
        struct StripAlias<'a>(&'a BTreeSet<String>);
        impl VisitMut for StripAlias<'_> {
            fn visit_block_mut(&mut self, stmts: &mut Vec<Stmt>) {
                stmts.retain(|s| {
                    if let Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(dst), _)) = s {
                        return !self.0.contains(dst);
                    }
                    true
                });
                for s in stmts.iter_mut() {
                    self.visit_stmt_mut(s);
                }
            }
        }
        StripAlias(&dead_aliases).visit_block_mut(body);
    }
}

/// Folds constant-indexed `Number(BigInt.asIntN(32, T[K]))` / `>> 32n` reads (direct or through
/// single-write unpack temps and single-write table aliases) of internal read-only module-level
/// `BigInt` arrays directly into signed-`Int32` literals, allowing dead tables (e.g. SHA-512's
/// `K64` `$ms$h...`) to be tree-shaken out completely.
pub(super) fn fold_readonly_bigint_tables(
    table: &BTreeMap<JsName, LinkItem>,
    lowered: &mut [LoweredRow],
    live: &BTreeSet<JsName>,
    exclusions: &ProgramExclusions,
) {
    let mut cand_tables = collect_bigint_table_candidates(table, lowered, live, exclusions);
    if cand_tables.is_empty() {
        return;
    }
    filter_readonly_bigint_tables(lowered, &mut cand_tables);
    if cand_tables.is_empty() {
        return;
    }
    let valid_names: BTreeSet<String> = cand_tables.keys().cloned().collect();

    par_for_each_lowered_mut(lowered, |item_name, item| {
        if !item.refs.iter().any(|r| valid_names.contains(r.as_str())) {
            return;
        }
        let Stmt::FunctionDecl { params, body, .. } = &mut item.decl else {
            return;
        };
        if rewrite_fn_bigint_table_reads(params, body, &cand_tables, &valid_names) {
            item.refs = super::super::lane::refs_of(&item.decl, item_name);
        }
    });
}
