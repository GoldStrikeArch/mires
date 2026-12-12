//! Whole-program `BigInt` object property `(lo, hi)` splitting.

use std::collections::{BTreeMap, BTreeSet};

use crate::item::{ItemKind, JsName, LinkItem};
use crate::jsast::{
    self, walk_assign_target, walk_expr, walk_stmt, ArgOrElem, ArrowBody, AssignTarget, BinOp,
    Expr, Stmt, UnOp, Visit, VisitMut,
};

use crate::lower::js::ast_util;

use super::exclusions::{collect_js_text_tokens_and_strings, ProgramExclusions};
use super::tables::{disqualify_non_lowered_refs, exact_int_lit};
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
            is_pure_obj(inner) && matches!(&**idx, Expr::Ident(_) | Expr::Num(_))
        }
        _ => false,
    }
}

fn is_unsigned_32_expr(expr: &Expr) -> bool {
    match expr {
        Expr::Binary(BinOp::UShr, _, r) => matches!(&**r, Expr::Num(n) if *n == 0.0),
        Expr::Num(n) => n.is_finite() && n.fract() == 0.0 && *n >= 0.0 && *n <= (u32::MAX as f64),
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
            item.refs = super::super::compile::refs_of(&item.decl, item_name);
        }
    });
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
            AssignTarget::Member(obj, _) => self.visit_expr(obj),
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
                    AssignTarget::Member(obj, _) => self.visit_expr(obj),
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

fn filter_readonly_bigint_tables(
    lowered: &[LoweredRow],
    cand_tables: &mut BTreeMap<String, Vec<(i32, i32)>>,
) {
    let valid_names: BTreeSet<String> = cand_tables.keys().cloned().collect();
    if valid_names.is_empty() {
        return;
    }
    let chunks = par_chunks(lowered.len());
    let disqualified_chunks: Vec<BTreeSet<String>> = crate::par::map(&chunks, |range| {
        let mut disqualified = BTreeSet::new();
        for row in &lowered[range.clone()] {
            if disqualified.len() == valid_names.len() {
                break;
            }
            let entry = LoweredEntry::from_row(row);
            let item_name = entry.name;
            let Some(item) = entry.item() else { continue };
            if valid_names.contains(item_name.as_str()) {
                continue;
            }
            if let Some((fn_name, params, body)) = unwrap_top_level_fn_like(&item.decl) {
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
                .visit_stmt(&item.decl);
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
                        *expr = jsast::num(f64::from(match part {
                            UnpackPart::Lo => lo,
                            UnpackPart::Hi => hi,
                        }));
                        self.changed = true;
                        return;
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
        let Some((fn_name, params, body)) = unwrap_top_level_fn_like_mut(&mut item.decl) else {
            return;
        };
        let fn_name = fn_name.to_owned();
        let params = params.to_vec();
        if rewrite_fn_bigint_table_reads(&fn_name, &params, body, &cand_tables) {
            item.refs = super::super::compile::refs_of(&item.decl, item_name);
        }
    });
}
