//! Loop-invariant `__rt.unwindow` and `raw_array_to_ref` hoisting and mutating-call analysis.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::ops::ControlFlow;

use mires_jsast::jsast::{
    self, ArgOrElem, AssignTarget, BinOp, Expr, Stmt, TryVisit, UnOp, Visit, VisitMut,
};
use mires_jsast::ptr::PtrProp;
use mires_runtime::rt_helper::ShimHelper;

use crate::item::JsName;
use crate::lower::js::ast_util::{
    alloc_fresh_local, collect_written_idents_expr, collect_written_idents_stmts_with,
    expr_has_side_effect, expr_mentions_ident, is_panic_callee, is_pure_math_callee, rt_shim_call,
    rt_shim_member, stmts_definitely_diverge, TypedArrayKind, WriteScanMode,
};
use crate::lower::js::loop_opt::util::{is_pure_char_callee, prop_name_written};

use super::props::is_hoistable_field_prop;
use super::{static_prop_access, HoistPropsCx, LoopHoistAnalysis};

pub(super) fn is_typed_array_ctor_name(name: &str) -> bool {
    TypedArrayKind::from_ctor_name(name).is_some()
        || matches!(name, "BigInt64Array" | "BigUint64Array")
}

pub(super) fn flatten_and_terms<'a>(expr: &'a Expr, out: &mut Vec<&'a Expr>) {
    if let Expr::Binary(BinOp::And, l, r) = expr {
        flatten_and_terms(l, out);
        flatten_and_terms(r, out);
    } else {
        out.push(expr);
    }
}

pub(super) fn is_member_of_ident(expr: &Expr, ident: &str, prop: &str) -> bool {
    matches!(expr, Expr::Member(obj, p) if p == prop && matches!(obj.as_ref(), Expr::Ident(id) if id == ident))
}

pub(super) fn expr_is_pure_raw_array_cond(
    expr: &Expr,
    p: &str,
    local_names: &HashSet<String>,
) -> bool {
    struct Checker<'a> {
        p: &'a str,
        local_names: &'a HashSet<String>,
    }
    impl TryVisit for Checker<'_> {
        type Break = ();
        fn visit_expr(&mut self, expr: &Expr) -> ControlFlow<()> {
            match expr {
                Expr::Ident(id) => {
                    if id == self.p
                        || ((id == "ArrayBuffer" || is_typed_array_ctor_name(id))
                            && !self.local_names.contains(id))
                    {
                        ControlFlow::Continue(())
                    } else {
                        ControlFlow::Break(())
                    }
                }
                Expr::Num(_) | Expr::Str(_) | Expr::Bool(_) | Expr::Null | Expr::Undefined => {
                    ControlFlow::Continue(())
                }
                Expr::Unary(UnOp::TypeOf, inner) => self.visit_expr(inner),
                Expr::Binary(
                    BinOp::And
                    | BinOp::StrictEq
                    | BinOp::StrictNe
                    | BinOp::Ge
                    | BinOp::Le
                    | BinOp::Add,
                    l,
                    r,
                ) => {
                    self.visit_expr(l)?;
                    self.visit_expr(r)
                }
                Expr::Member(obj, prop)
                    if matches!(
                        PtrProp::from_name(prop),
                        Some(PtrProp::Buf | PtrProp::Off | PtrProp::Window)
                    ) || matches!(prop.as_str(), "constructor" | "length") =>
                {
                    self.visit_expr(obj)
                }
                Expr::Call(callee, args)
                    if matches!(
                        callee.as_ref(),
                        Expr::Member(obj, prop)
                            if prop == "isView"
                                && matches!(obj.as_ref(), Expr::Ident(b) if b == "ArrayBuffer")
                                && !self.local_names.contains("ArrayBuffer")
                    ) =>
                {
                    if let [ArgOrElem::Value(arg0)] = args.as_slice() {
                        self.visit_expr(arg0)
                    } else {
                        ControlFlow::Break(())
                    }
                }
                _ => ControlFlow::Break(()),
            }
        }
    }
    Checker { p, local_names }.visit_expr(expr).is_continue()
}

pub(super) fn expr_is_raw_array_subarray(expr: &Expr, p: &str) -> bool {
    let is_subarray_call = |e: &Expr| -> bool {
        let Expr::Call(callee, args) = e else {
            return false;
        };
        let Expr::Member(obj, prop) = callee.as_ref() else {
            return false;
        };
        if prop != "subarray" || !is_member_of_ident(obj, p, mires_jsast::ptr::BUF) {
            return false;
        }
        let [ArgOrElem::Value(a0), ArgOrElem::Value(a1)] = args.as_slice() else {
            return false;
        };
        let ok_arg = |a: &Expr| -> bool {
            is_member_of_ident(a, p, mires_jsast::ptr::OFF)
                || matches!(
                    a,
                    Expr::Binary(BinOp::Add, l, r)
                        if is_member_of_ident(l, p, mires_jsast::ptr::OFF)
                            && matches!(r.as_ref(), Expr::Num(_))
                )
        };
        ok_arg(a0) && ok_arg(a1)
    };
    if is_subarray_call(expr) {
        return true;
    }
    if let Expr::Cond(cond, t, e) = expr {
        if is_member_of_ident(t, p, mires_jsast::ptr::BUF) && is_subarray_call(e) {
            if let Expr::Binary(BinOp::And, l, r) = cond.as_ref() {
                let off_zero = matches!(
                    l.as_ref(),
                    Expr::Binary(BinOp::StrictEq, a, b)
                        if is_member_of_ident(a, p, mires_jsast::ptr::OFF)
                            && matches!(b.as_ref(), Expr::Num(n) if *n == 0.0)
                );
                let len_eq = matches!(
                    r.as_ref(),
                    Expr::Binary(BinOp::StrictEq, a, b)
                        if matches!(
                            a.as_ref(),
                            Expr::Member(buf, prop)
                                if prop == "length"
                                    && is_member_of_ident(buf, p, mires_jsast::ptr::BUF)
                        ) && matches!(b.as_ref(), Expr::Num(_))
                );
                return off_zero && len_eq;
            }
        }
    }
    false
}

/// Recognizes the `raw_array_to_ref` window-slot fast-path ternary emitted by `ptr.rs` when
/// applied to an identifier `p`:
/// `p !== null && typeof p === "object" && p.$w !== void 0 && (ArrayBuffer.isView(p.$b) && ...) ? ... : __rt.array_ref(p, N[, es])`.
pub(super) fn match_raw_array_to_ref_ident<'a>(
    expr: &'a Expr,
    local_names: &HashSet<String>,
) -> Option<&'a str> {
    let Expr::Cond(cond, then_e, else_e) = expr else {
        return None;
    };
    let (ShimHelper::ArrayRef, args) = rt_shim_call(else_e)? else {
        return None;
    };
    let p = match args {
        [ArgOrElem::Value(Expr::Ident(p)), ArgOrElem::Value(Expr::Num(n))]
        | [ArgOrElem::Value(Expr::Ident(p)), ArgOrElem::Value(Expr::Num(n)), ArgOrElem::Value(Expr::Num(_))]
            if n.is_finite() && *n >= 1.0 =>
        {
            p
        }
        _ => return None,
    };
    let mut terms = Vec::new();
    flatten_and_terms(cond, &mut terms);
    if terms.len() < 5 {
        return None;
    }
    let t0_ok = matches!(
        terms[0],
        Expr::Binary(BinOp::StrictNe, l, r)
            if matches!(l.as_ref(), Expr::Ident(id) if id == p)
                && matches!(r.as_ref(), Expr::Null)
    );
    let t1_ok = matches!(
        terms[1],
        Expr::Binary(BinOp::StrictEq, l, r)
            if matches!(
                l.as_ref(),
                Expr::Unary(UnOp::TypeOf, inner)
                    if matches!(inner.as_ref(), Expr::Ident(id) if id == p)
            ) && matches!(r.as_ref(), Expr::Str(s) if s == "object")
    );
    let t2_ok = matches!(
        terms[2],
        Expr::Binary(BinOp::StrictNe, l, r)
            if is_member_of_ident(l, p, mires_jsast::ptr::WINDOW)
                && matches!(r.as_ref(), Expr::Undefined)
    );
    let t3_ok = matches!(
        terms[3],
        Expr::Call(callee, cargs)
            if matches!(
                cargs.as_slice(),
                [ArgOrElem::Value(a0)] if is_member_of_ident(a0, p, mires_jsast::ptr::BUF)
            ) && matches!(
                callee.as_ref(),
                Expr::Member(obj, prop)
                    if prop == "isView"
                        && matches!(obj.as_ref(), Expr::Ident(b) if b == "ArrayBuffer")
                        && !local_names.contains("ArrayBuffer")
            )
    );
    let t4_ok = matches!(
        terms[4],
        Expr::Binary(BinOp::StrictEq, l, r)
            if matches!(
                l.as_ref(),
                Expr::Member(buf, prop)
                    if prop == "constructor"
                        && is_member_of_ident(buf, p, mires_jsast::ptr::BUF)
            ) && matches!(
                r.as_ref(),
                Expr::Ident(ctor)
                    if is_typed_array_ctor_name(ctor) && !local_names.contains(ctor)
            )
    );
    if !(t0_ok && t1_ok && t2_ok && t3_ok && t4_ok) {
        return None;
    }
    if !expr_is_pure_raw_array_cond(cond, p, local_names) || !expr_is_raw_array_subarray(then_e, p)
    {
        return None;
    }
    Some(p.as_str())
}

pub(super) fn replace_ident_in_expr(expr: &mut Expr, from: &str, to: &str) {
    struct Renamer<'a> {
        from: &'a str,
        to: &'a str,
    }
    impl VisitMut for Renamer<'_> {
        fn visit_assign_target_mut(&mut self, target: &mut AssignTarget) {
            if let AssignTarget::Ident(id) = target {
                if id == self.from {
                    *id = self.to.to_owned();
                }
                return;
            }
            jsast::walk_assign_target_mut(self, target);
        }
        fn visit_expr_mut(&mut self, expr: &mut Expr) {
            if let Expr::Ident(id) = expr {
                if id == self.from {
                    *id = self.to.to_owned();
                }
                return;
            }
            if !matches!(expr, Expr::Arrow(..)) {
                jsast::walk_expr_mut(self, expr);
            }
        }
    }
    Renamer { from, to }.visit_expr_mut(expr);
}

pub(super) struct MutatingCallFinder<'a> {
    local_names: &'a HashSet<String>,
    readonly_callees: Option<&'a BTreeSet<JsName>>,
    skip_diverging: bool,
    in_try_body: bool,
}

impl TryVisit for MutatingCallFinder<'_> {
    type Break = ();
    fn visit_stmts(&mut self, stmts: &[Stmt]) -> ControlFlow<()> {
        for (i, stmt) in stmts.iter().enumerate() {
            if self.skip_diverging
                && matches!(stmt, Stmt::ExprStmt(_))
                && matches!(stmts.get(i + 1), Some(Stmt::Throw(_)))
            {
                continue;
            }
            self.visit_stmt(stmt)?;
        }
        ControlFlow::Continue(())
    }
    fn visit_stmt(&mut self, stmt: &Stmt) -> ControlFlow<()> {
        match stmt {
            Stmt::FunctionDecl { .. } => ControlFlow::Continue(()),
            Stmt::Throw(e) => {
                if self.in_try_body {
                    self.visit_expr(e)
                } else {
                    ControlFlow::Continue(())
                }
            }
            Stmt::TryCatch { body, handler, .. } => {
                // A `throw` or panic inside `try` can be caught and resume the enclosing loop, so
                // do not treat diverging statements or panic calls inside `try` as exiting the loop.
                let prev_skip = self.skip_diverging;
                let prev_try = self.in_try_body;
                self.skip_diverging = false;
                self.in_try_body = true;
                let res = self.visit_stmts(body);
                self.skip_diverging = prev_skip;
                self.in_try_body = prev_try;
                res?;
                self.visit_stmts(handler)
            }
            Stmt::If(c, a, b) if self.skip_diverging => {
                self.visit_expr(c)?;
                if !stmts_definitely_diverge(a) {
                    self.visit_stmts(a)?;
                }
                if let Some(eb) = b {
                    if !stmts_definitely_diverge(eb) {
                        self.visit_stmts(eb)?;
                    }
                }
                ControlFlow::Continue(())
            }
            _ => jsast::try_walk_stmt(self, stmt),
        }
    }
    fn visit_expr(&mut self, expr: &Expr) -> ControlFlow<()> {
        if match_raw_array_to_ref_ident(expr, self.local_names).is_some() {
            return ControlFlow::Continue(());
        }
        match expr {
            Expr::New(..) | Expr::Raw(_) => ControlFlow::Break(()),
            Expr::Arrow(..) => ControlFlow::Continue(()),
            Expr::Call(callee, args) => {
                if is_panic_callee(callee) {
                    if self.in_try_body {
                        return ControlFlow::Break(());
                    }
                    for a in args {
                        let Some(ae) = a.as_value() else {
                            return ControlFlow::Break(());
                        };
                        self.visit_expr(ae)?;
                    }
                    return ControlFlow::Continue(());
                }
                let is_readonly_rt = matches!(
                    rt_shim_member(callee),
                    Some(ShimHelper::Unwindow | ShimHelper::ArrayRef)
                );
                let is_pure_array_check = matches!(
                    callee.as_ref(),
                    Expr::Member(obj, prop)
                        if (prop == "isView"
                            && matches!(obj.as_ref(), Expr::Ident(b) if b == "ArrayBuffer")
                            && !self.local_names.contains("ArrayBuffer"))
                            || (prop == "isArray"
                                && matches!(obj.as_ref(), Expr::Ident(b) if b == "Array")
                                && !self.local_names.contains("Array"))
                );
                let is_readonly_user = matches!(
                    callee.as_ref(),
                    Expr::Ident(name)
                        if !self.local_names.contains(name)
                            && self
                                .readonly_callees
                                .is_some_and(|ro| ro.contains(name.as_str()))
                );
                if !is_pure_math_callee(callee)
                    && !is_pure_char_callee(callee)
                    && !is_readonly_rt
                    && !is_pure_array_check
                    && !is_readonly_user
                {
                    return ControlFlow::Break(());
                }
                for a in args {
                    let Some(ae) = a.as_value() else {
                        return ControlFlow::Break(());
                    };
                    self.visit_expr(ae)?;
                }
                ControlFlow::Continue(())
            }
            _ => jsast::try_walk_expr(self, expr),
        }
    }
}

pub(super) fn expr_has_mutating_call(
    expr: &Expr,
    local_names: &HashSet<String>,
    readonly_callees: Option<&BTreeSet<JsName>>,
) -> bool {
    MutatingCallFinder {
        local_names,
        readonly_callees,
        skip_diverging: true,
        in_try_body: false,
    }
    .visit_expr(expr)
    .is_break()
}

pub(super) fn stmts_have_mutating_call(
    stmts: &[Stmt],
    local_names: &HashSet<String>,
    readonly_callees: Option<&BTreeSet<JsName>>,
    skip_diverging: bool,
) -> bool {
    MutatingCallFinder {
        local_names,
        readonly_callees,
        skip_diverging,
        in_try_body: false,
    }
    .visit_stmts(stmts)
    .is_break()
}

pub(super) struct UnwindowFieldCollector<'a> {
    local_names: &'a HashSet<String>,
    out: &'a mut HashSet<(String, String)>,
    target_idents: HashSet<String>,
    assigned_fields: Vec<(String, String, String)>,
}

impl UnwindowFieldCollector<'_> {
    fn record_assign(&mut self, dst: &str, rhs: &Expr) {
        if let Some((Expr::Ident(obj), prop)) = static_prop_access(rhs) {
            if is_hoistable_field_prop(prop) {
                self.assigned_fields
                    .push((dst.to_owned(), obj.clone(), prop.to_owned()));
            }
        }
    }

    fn finish(self) {
        for (dst, obj, prop) in self.assigned_fields {
            if self.target_idents.contains(&dst) {
                self.out.insert((obj, prop));
            }
        }
    }
}

impl Visit for UnwindowFieldCollector<'_> {
    fn visit_stmt(&mut self, stmt: &Stmt) {
        match stmt {
            Stmt::FunctionDecl { .. } => {}
            Stmt::Let(dst, Some(rhs)) | Stmt::Const(dst, rhs) => {
                self.record_assign(dst, rhs);
                self.visit_expr(rhs);
            }
            Stmt::Lets(decls) => {
                for (dst, init) in decls {
                    if let Some(rhs) = init {
                        self.record_assign(dst, rhs);
                        self.visit_expr(rhs);
                    }
                }
            }
            _ => jsast::walk_stmt(self, stmt),
        }
    }
    fn visit_expr(&mut self, expr: &Expr) {
        if let Expr::Cond(c, t, _) = expr {
            if matches!(
                (c.as_ref(), t.as_ref()),
                (Expr::Ident(hw), Expr::Ident(hb))
                    if hw.starts_with("$hw_") && hb.starts_with("$hb_")
            ) {
                return;
            }
        }
        if let Expr::Assign(AssignTarget::Ident(dst), rhs) = expr {
            self.record_assign(dst, rhs);
        }
        if let Some(p) = match_raw_array_to_ref_ident(expr, self.local_names) {
            self.target_idents.insert(p.to_owned());
        }
        if let Some((ShimHelper::Unwindow, args)) = rt_shim_call(expr) {
            if let Some(ArgOrElem::Value(arg0)) = args.first() {
                if let Some((Expr::Ident(obj), prop)) = static_prop_access(arg0) {
                    if is_hoistable_field_prop(prop) {
                        self.out.insert((obj.clone(), prop.to_owned()));
                    }
                } else if let Expr::Ident(id) = arg0 {
                    self.target_idents.insert(id.clone());
                }
            }
        }
        if !matches!(expr, Expr::Arrow(..)) {
            jsast::walk_expr(self, expr);
        }
    }
}

pub(super) fn collect_unwindow_field_reads_expr(
    expr: &Expr,
    local_names: &HashSet<String>,
    out: &mut HashSet<(String, String)>,
) {
    let mut c = UnwindowFieldCollector {
        local_names,
        out,
        target_idents: HashSet::new(),
        assigned_fields: Vec::new(),
    };
    c.visit_expr(expr);
    c.finish();
}

pub(super) fn collect_unwindow_field_reads_stmts(
    stmts: &[Stmt],
    local_names: &HashSet<String>,
    out: &mut HashSet<(String, String)>,
) {
    let mut c = UnwindowFieldCollector {
        local_names,
        out,
        target_idents: HashSet::new(),
        assigned_fields: Vec::new(),
    };
    c.visit_stmts(stmts);
    c.finish();
}

#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(super) enum WindowTarget {
    Ident(String),
    Field(String, String),
    Field2(String, String, String),
}

pub(super) fn is_hoistable_window_base(
    obj: &str,
    assigned_in_loop: &HashSet<String>,
    local_names: &HashSet<String>,
) -> bool {
    local_names.contains(obj)
        && !assigned_in_loop.contains(obj)
        && !matches!(
            obj,
            "__rt"
                | "Math"
                | "BigInt"
                | "Object"
                | "Array"
                | "ArrayBuffer"
                | "String"
                | "Number"
                | "Reflect"
        )
}

pub(super) fn resolve_window_expr_target(
    arg: &Expr,
    assigned_in_loop: &HashSet<String>,
    any_prop_name_written: &HashSet<String>,
    local_names: &HashSet<String>,
    aliases: &HashMap<String, WindowTarget>,
) -> Option<WindowTarget> {
    if let Expr::Ident(p) = arg {
        if !assigned_in_loop.contains(p) {
            return Some(WindowTarget::Ident(p.clone()));
        }
        return aliases.get(p).cloned();
    }
    let (obj_e, prop) = static_prop_access(arg)?;
    if !is_hoistable_field_prop(prop) || prop_name_written(any_prop_name_written, prop) {
        return None;
    }
    if let Expr::Ident(obj) = obj_e {
        if is_hoistable_window_base(obj, assigned_in_loop, local_names) {
            return Some(WindowTarget::Field(obj.clone(), prop.to_owned()));
        }
        if let Some(WindowTarget::Field(root, p1)) = aliases.get(obj) {
            return Some(WindowTarget::Field2(
                root.clone(),
                p1.clone(),
                prop.to_owned(),
            ));
        }
        return None;
    }
    let (Expr::Ident(root), prop1) = static_prop_access(obj_e)? else {
        return None;
    };
    if is_hoistable_field_prop(prop1)
        && !prop_name_written(any_prop_name_written, prop1)
        && is_hoistable_window_base(root, assigned_in_loop, local_names)
    {
        return Some(WindowTarget::Field2(
            root.clone(),
            prop1.to_owned(),
            prop.to_owned(),
        ));
    }
    None
}

/// Matches `($t = __rt.unwindow(arg0[, width]), $t.$b)` + `$t.$o (+ idx)?`.
/// Returns `(temp_name, arg0)`.
pub(super) fn match_unwindow_index_parts<'a>(
    base: &'a Expr,
    key: &'a Expr,
) -> Option<(&'a str, &'a Expr)> {
    let Expr::Seq(items) = base else {
        return None;
    };
    if items.len() != 2 {
        return None;
    }
    let Expr::Assign(AssignTarget::Ident(t), rhs) = &items[0] else {
        return None;
    };
    if !is_member_of_ident(&items[1], t, mires_jsast::ptr::BUF) {
        return None;
    }
    let (ShimHelper::Unwindow, args) = rt_shim_call(rhs)? else {
        return None;
    };
    let arg0 = match args {
        [ArgOrElem::Value(a0)] if !expr_mentions_ident(a0, t) => a0,
        [ArgOrElem::Value(a0), ArgOrElem::Value(a1)]
            if !expr_mentions_ident(a0, t)
                && !expr_has_side_effect(a1)
                && !expr_mentions_ident(a1, t) =>
        {
            a0
        }
        _ => return None,
    };
    let key_ok = is_member_of_ident(key, t, mires_jsast::ptr::OFF)
        || matches!(
            key,
            Expr::Binary(BinOp::Add, l, r)
                if is_member_of_ident(l, t, mires_jsast::ptr::OFF) && !expr_mentions_ident(r, t)
        );
    key_ok.then_some((t.as_str(), arg0))
}

pub(super) const RAW_ARR_PLACEHOLDER: &str = "$__win_p__";

pub(super) fn raw_array_cand_key(
    target: &WindowTarget,
    p: &str,
    cond: &Expr,
    then_e: &Expr,
) -> (String, Expr, Expr) {
    let mut norm_cond = cond.clone();
    let mut norm_then = then_e.clone();
    replace_ident_in_expr(&mut norm_cond, p, RAW_ARR_PLACEHOLDER);
    replace_ident_in_expr(&mut norm_then, p, RAW_ARR_PLACEHOLDER);
    let key = format!("{target:?}||{norm_cond}||{norm_then}");
    (key, norm_cond, norm_then)
}

pub(super) fn is_object_check(id: &str) -> Expr {
    jsast::binary(
        BinOp::And,
        jsast::binary(BinOp::StrictNe, jsast::id(id), jsast::null()),
        jsast::binary(
            BinOp::StrictEq,
            jsast::unary(UnOp::TypeOf, jsast::id(id)),
            jsast::string("object"),
        ),
    )
}

pub(super) fn materialize_window_target(
    target: &WindowTarget,
    loop_non_null: &HashSet<String>,
    cx: &mut HoistPropsCx<'_>,
    pre_hoisted_stmts: &mut Vec<Stmt>,
    field_temps: &mut HashMap<WindowTarget, String>,
) -> String {
    if let Some(existing) = field_temps.get(target) {
        return existing.clone();
    }
    match target {
        WindowTarget::Ident(p) => p.clone(),
        WindowTarget::Field(obj, prop) => {
            let hp = alloc_fresh_local(cx.local_names, cx.extra_decls, "$hp_");
            let load = Expr::Member(Box::new(jsast::id(obj)), prop.clone());
            let rhs = if loop_non_null.contains(obj) {
                load
            } else {
                jsast::cond(is_object_check(obj), load, jsast::undefined())
            };
            pre_hoisted_stmts.push(jsast::assign_stmt(jsast::AssignTarget::ident(&hp), rhs));
            field_temps.insert(target.clone(), hp.clone());
            hp
        }
        WindowTarget::Field2(obj, p1, p2) => {
            let mid = materialize_window_target(
                &WindowTarget::Field(obj.clone(), p1.clone()),
                loop_non_null,
                cx,
                pre_hoisted_stmts,
                field_temps,
            );
            let hp = alloc_fresh_local(cx.local_names, cx.extra_decls, "$hp_");
            let rhs = jsast::cond(
                is_object_check(&mid),
                Expr::Member(Box::new(jsast::id(&mid)), p2.clone()),
                jsast::undefined(),
            );
            pre_hoisted_stmts.push(jsast::assign_stmt(jsast::AssignTarget::ident(&hp), rhs));
            field_temps.insert(target.clone(), hp.clone());
            hp
        }
    }
}

pub(super) trait WindowHandler {
    fn on_expr(&mut self, expr: &mut Expr, aliases: &HashMap<String, WindowTarget>) -> bool;
    fn on_assign_target(
        &mut self,
        target: &mut AssignTarget,
        aliases: &HashMap<String, WindowTarget>,
    ) -> bool;
}

pub(super) struct WindowAliasCfg<'a> {
    assigned_in_loop: &'a HashSet<String>,
    any_prop_name_written: &'a HashSet<String>,
    local_names: &'a HashSet<String>,
}

impl WindowAliasCfg<'_> {
    fn update_alias(&self, dst: &str, rhs: &Expr, aliases: &mut HashMap<String, WindowTarget>) {
        aliases.remove(dst);
        if let Some(target) = resolve_window_expr_target(
            rhs,
            self.assigned_in_loop,
            self.any_prop_name_written,
            self.local_names,
            aliases,
        ) {
            if !matches!(&target, WindowTarget::Ident(id) if id == dst) {
                aliases.insert(dst.to_owned(), target);
            }
        }
    }

    fn visit_assign_target_mut<H: WindowHandler>(
        &self,
        target: &mut AssignTarget,
        aliases: &HashMap<String, WindowTarget>,
        handler: &mut H,
    ) {
        if handler.on_assign_target(target, aliases) {
            return;
        }
        match target {
            AssignTarget::Ident(_) => {}
            AssignTarget::Member { object: obj, .. } => self.visit_expr_mut(obj, aliases, handler),
            AssignTarget::Index(obj, idx) => {
                self.visit_expr_mut(obj, aliases, handler);
                self.visit_expr_mut(idx, aliases, handler);
            }
        }
    }

    fn visit_expr_mut<H: WindowHandler>(
        &self,
        expr: &mut Expr,
        aliases: &HashMap<String, WindowTarget>,
        handler: &mut H,
    ) {
        if handler.on_expr(expr, aliases) || matches!(expr, Expr::Arrow(..)) {
            return;
        }
        struct Sub<'a, 'b, H> {
            cfg: &'a WindowAliasCfg<'b>,
            aliases: &'a HashMap<String, WindowTarget>,
            handler: &'a mut H,
        }
        impl<H: WindowHandler> VisitMut for Sub<'_, '_, H> {
            fn visit_assign_target_mut(&mut self, target: &mut AssignTarget) {
                self.cfg
                    .visit_assign_target_mut(target, self.aliases, self.handler);
            }
            fn visit_expr_mut(&mut self, e: &mut Expr) {
                self.cfg.visit_expr_mut(e, self.aliases, self.handler);
            }
            fn visit_stmt_mut(&mut self, _: &mut Stmt) {}
        }
        jsast::walk_expr_mut(
            &mut Sub {
                cfg: self,
                aliases,
                handler,
            },
            expr,
        );
    }

    fn step_expr_mut<H: WindowHandler>(
        &self,
        expr: &mut Expr,
        aliases: &mut HashMap<String, WindowTarget>,
        handler: &mut H,
    ) {
        match expr {
            Expr::Seq(items) => {
                for item in items {
                    self.step_expr_mut(item, aliases, handler);
                }
            }
            Expr::Assign(lhs, rhs) => {
                self.visit_expr_mut(rhs, aliases, handler);
                if let AssignTarget::Ident(dst) = lhs {
                    let dst = dst.clone();
                    self.update_alias(&dst, rhs, aliases);
                } else {
                    self.visit_assign_target_mut(lhs, aliases, handler);
                    let mut w = HashSet::new();
                    match lhs {
                        AssignTarget::Ident(_) => unreachable!(),
                        AssignTarget::Member { object: obj, .. } => {
                            collect_written_idents_expr(obj, &mut w);
                        }
                        AssignTarget::Index(obj, idx) => {
                            collect_written_idents_expr(obj, &mut w);
                            collect_written_idents_expr(idx, &mut w);
                        }
                    }
                    for k in w {
                        aliases.remove(&k);
                    }
                }
            }
            other => {
                self.visit_expr_mut(other, aliases, handler);
                let mut w = HashSet::new();
                collect_written_idents_expr(other, &mut w);
                for k in w {
                    aliases.remove(&k);
                }
            }
        }
    }

    fn visit_stmts_mut<H: WindowHandler>(
        &self,
        stmts: &mut [Stmt],
        aliases: &mut HashMap<String, WindowTarget>,
        handler: &mut H,
    ) {
        for stmt in stmts {
            self.visit_stmt_mut(stmt, aliases, handler);
        }
    }

    fn visit_stmt_mut<H: WindowHandler>(
        &self,
        stmt: &mut Stmt,
        aliases: &mut HashMap<String, WindowTarget>,
        handler: &mut H,
    ) {
        match stmt {
            Stmt::FunctionDecl { .. } => {}
            Stmt::ExprStmt(e) => self.step_expr_mut(e, aliases, handler),
            Stmt::Let(dst, Some(rhs)) | Stmt::Const(dst, rhs) => {
                self.visit_expr_mut(rhs, aliases, handler);
                let dst = dst.clone();
                self.update_alias(&dst, rhs, aliases);
            }
            Stmt::Let(dst, None) => {
                aliases.remove(dst);
            }
            Stmt::Lets(decls) => {
                for (dst, init) in decls {
                    if let Some(rhs) = init {
                        self.visit_expr_mut(rhs, aliases, handler);
                        let dst = dst.clone();
                        self.update_alias(&dst, rhs, aliases);
                    } else {
                        aliases.remove(dst);
                    }
                }
            }
            Stmt::Throw(e) | Stmt::Return(Some(e)) => {
                self.visit_expr_mut(e, aliases, handler);
                let mut w = HashSet::new();
                collect_written_idents_expr(e, &mut w);
                for k in w {
                    aliases.remove(&k);
                }
            }
            Stmt::If(c, a, b) => {
                self.visit_expr_mut(c, aliases, handler);
                let mut cw = HashSet::new();
                collect_written_idents_expr(c, &mut cw);
                for k in cw {
                    aliases.remove(&k);
                }
                let mut a_al = aliases.clone();
                self.visit_stmts_mut(a, &mut a_al, handler);
                if let Some(eb) = b {
                    let mut b_al = aliases.clone();
                    self.visit_stmts_mut(eb, &mut b_al, handler);
                }
                let mut w = HashSet::new();
                collect_written_idents_stmts_with(a, &mut w, WriteScanMode::NON_DIVERGING);
                if let Some(eb) = b {
                    collect_written_idents_stmts_with(eb, &mut w, WriteScanMode::NON_DIVERGING);
                }
                for k in w {
                    aliases.remove(&k);
                }
            }
            Stmt::Block(b) => self.visit_stmts_mut(b, aliases, handler),
            Stmt::LoopForever(b) => {
                let mut w = HashSet::new();
                collect_written_idents_stmts_with(b, &mut w, WriteScanMode::ALL);
                for k in &w {
                    aliases.remove(k);
                }
                let mut inner_al = aliases.clone();
                self.visit_stmts_mut(b, &mut inner_al, handler);
            }
            Stmt::While(c, b) => {
                let mut w = HashSet::new();
                collect_written_idents_expr(c, &mut w);
                collect_written_idents_stmts_with(b, &mut w, WriteScanMode::ALL);
                for k in &w {
                    aliases.remove(k);
                }
                self.visit_expr_mut(c, aliases, handler);
                let mut inner_al = aliases.clone();
                self.visit_stmts_mut(b, &mut inner_al, handler);
            }
            Stmt::Labeled(_, inner) => {
                match inner.as_mut() {
                    Stmt::Block(b) => {
                        let mut b_al = aliases.clone();
                        self.visit_stmts_mut(b, &mut b_al, handler);
                    }
                    other => {
                        let mut inner_al = aliases.clone();
                        self.visit_stmt_mut(other, &mut inner_al, handler);
                    }
                }
                let mut w = HashSet::new();
                collect_written_idents_stmts_with(
                    std::slice::from_ref(inner.as_ref()),
                    &mut w,
                    WriteScanMode::ALL,
                );
                for k in w {
                    aliases.remove(&k);
                }
            }
            Stmt::Switch(d, cases) => {
                self.visit_expr_mut(d, aliases, handler);
                let mut w = HashSet::new();
                collect_written_idents_expr(d, &mut w);
                for case in cases.iter() {
                    collect_written_idents_stmts_with(case.body(), &mut w, WriteScanMode::ALL);
                }
                for k in &w {
                    aliases.remove(k);
                }
                for case in cases {
                    for t in case.tests_mut() {
                        self.visit_expr_mut(t, aliases, handler);
                    }
                    let mut c_al = aliases.clone();
                    self.visit_stmts_mut(case.body_mut(), &mut c_al, handler);
                }
            }
            Stmt::TryCatch {
                body, handler: h, ..
            } => {
                aliases.clear();
                let mut b_al = HashMap::new();
                self.visit_stmts_mut(body, &mut b_al, handler);
                let mut h_al = HashMap::new();
                self.visit_stmts_mut(h, &mut h_al, handler);
            }
            other => {
                let mut w = HashSet::new();
                collect_written_idents_stmts_with(
                    std::slice::from_ref(other),
                    &mut w,
                    WriteScanMode::NON_DIVERGING,
                );
                for k in w {
                    aliases.remove(&k);
                }
            }
        }
    }

    fn visit_loop_mut<H: WindowHandler>(&self, loop_stmt: &mut Stmt, handler: &mut H) {
        if let Some(lp) = loop_stmt.as_loop_mut() {
            let mut aliases = HashMap::new();
            if let Some(c) = lp.cond {
                self.visit_expr_mut(c, &aliases, handler);
            }
            self.visit_stmts_mut(lp.body, &mut aliases, handler);
        }
    }
}

pub(super) struct WindowCollectHandler<'a> {
    cfg: &'a WindowAliasCfg<'a>,
    fn_ident_reads: &'a HashMap<String, usize>,
    unwindow_targets: &'a mut HashSet<WindowTarget>,
    raw_array_cands: &'a mut HashMap<String, (WindowTarget, Expr, Expr)>,
}

impl WindowCollectHandler<'_> {
    fn record_unwindow(
        &mut self,
        base: &Expr,
        key: &Expr,
        aliases: &HashMap<String, WindowTarget>,
    ) {
        if let Some((t, arg0)) = match_unwindow_index_parts(base, key) {
            if self.fn_ident_reads.get(t).copied() == Some(2) {
                if let Some(target) = resolve_window_expr_target(
                    arg0,
                    self.cfg.assigned_in_loop,
                    self.cfg.any_prop_name_written,
                    self.cfg.local_names,
                    aliases,
                ) {
                    self.unwindow_targets.insert(target);
                }
            }
        }
    }
}

impl WindowHandler for WindowCollectHandler<'_> {
    fn on_expr(&mut self, expr: &mut Expr, aliases: &HashMap<String, WindowTarget>) -> bool {
        if let Expr::Index(base, key) = &*expr {
            self.record_unwindow(base, key, aliases);
        }
        if let Some(p) = match_raw_array_to_ref_ident(expr, self.cfg.local_names).map(str::to_owned)
        {
            if let Some(target) = resolve_window_expr_target(
                &Expr::Ident(p.clone()),
                self.cfg.assigned_in_loop,
                self.cfg.any_prop_name_written,
                self.cfg.local_names,
                aliases,
            ) {
                if let Expr::Cond(cond, then_e, _) = &*expr {
                    let (key, norm_cond, norm_then) = raw_array_cand_key(&target, &p, cond, then_e);
                    self.raw_array_cands
                        .entry(key)
                        .or_insert((target, norm_cond, norm_then));
                }
                return true;
            }
        }
        false
    }

    fn on_assign_target(
        &mut self,
        target: &mut AssignTarget,
        aliases: &HashMap<String, WindowTarget>,
    ) -> bool {
        if let AssignTarget::Index(base, key) = target {
            self.record_unwindow(base, key, aliases);
        }
        false
    }
}

pub(super) struct WindowRewriteHandler<'a> {
    cfg: &'a WindowAliasCfg<'a>,
    fn_ident_reads: &'a HashMap<String, usize>,
    unwindow_map: &'a HashMap<WindowTarget, (String, String, String)>,
    raw_arr_map: &'a HashMap<String, String>,
}

impl WindowRewriteHandler<'_> {
    fn rewrite_unwindow_parts(
        &mut self,
        base: &mut Expr,
        key: &mut Expr,
        aliases: &HashMap<String, WindowTarget>,
    ) -> bool {
        if self.unwindow_map.is_empty() {
            return false;
        }
        let matched = match_unwindow_index_parts(base, key).and_then(|(t, arg0)| {
            if self.fn_ident_reads.get(t).copied() == Some(2) {
                let target = resolve_window_expr_target(
                    arg0,
                    self.cfg.assigned_in_loop,
                    self.cfg.any_prop_name_written,
                    self.cfg.local_names,
                    aliases,
                )?;
                self.unwindow_map.get(&target).cloned()
            } else {
                None
            }
        });
        let Some((hw, hb, ho)) = matched else {
            return false;
        };
        let orig_base = std::mem::replace(base, Expr::Undefined);
        let orig_key = std::mem::replace(key, Expr::Undefined);
        *base = jsast::cond(jsast::id(&hw), jsast::id(&hb), orig_base);
        let cfg = self.cfg;
        *key = match orig_key {
            Expr::Binary(BinOp::Add, off_member, mut idx) => {
                cfg.visit_expr_mut(&mut idx, aliases, self);
                jsast::binary(
                    BinOp::Add,
                    jsast::cond(jsast::id(&hw), jsast::id(&ho), *off_member),
                    *idx,
                )
            }
            off_member => jsast::cond(jsast::id(&hw), jsast::id(&ho), off_member),
        };
        true
    }
}

impl WindowHandler for WindowRewriteHandler<'_> {
    fn on_expr(&mut self, expr: &mut Expr, aliases: &HashMap<String, WindowTarget>) -> bool {
        if !self.raw_arr_map.is_empty() {
            if let Some(p) = match_raw_array_to_ref_ident(expr, self.cfg.local_names) {
                let p_owned = p.to_owned();
                if let Some(target) = resolve_window_expr_target(
                    &Expr::Ident(p_owned.clone()),
                    self.cfg.assigned_in_loop,
                    self.cfg.any_prop_name_written,
                    self.cfg.local_names,
                    aliases,
                ) {
                    if let Expr::Cond(cond, then_e, _) = expr {
                        let (key, _, _) = raw_array_cand_key(&target, &p_owned, cond, then_e);
                        if let Some(ha) = self.raw_arr_map.get(&key) {
                            let placeholder = Expr::Undefined;
                            let Expr::Cond(_, _, else_e) = std::mem::replace(expr, placeholder)
                            else {
                                unreachable!()
                            };
                            *expr = jsast::cond(
                                jsast::binary(BinOp::StrictNe, jsast::id(ha), jsast::undefined()),
                                jsast::id(ha),
                                *else_e,
                            );
                            return true;
                        }
                    }
                }
            }
        }
        if let Expr::Index(base, key) = expr {
            return self.rewrite_unwindow_parts(base, key, aliases);
        }
        false
    }

    fn on_assign_target(
        &mut self,
        target: &mut AssignTarget,
        aliases: &HashMap<String, WindowTarget>,
    ) -> bool {
        if let AssignTarget::Index(base, key) = target {
            return self.rewrite_unwindow_parts(base, key, aliases);
        }
        false
    }
}

/// Round 3 (mutation-free loops only): hoist loop-invariant window-slot unpackings
/// (`($t = __rt.unwindow(p), $t.$b)[$t.$o + idx]`, including direct invariant fields `H.next` and
/// flow-sensitive field aliases `T = H.dict; __rt.unwindow(T)`) and `raw_array_to_ref(p)` checks
/// out of the loop with exception-free preheader guards, eliminating per-iteration `__rt.unwindow`
/// calls, `{ $b, $o }` allocations, and repeated TypedArray validation checks.
pub(super) fn hoist_loop_window_ops(
    loop_stmt: &mut Stmt,
    analysis: &LoopHoistAnalysis,
    cx: &mut HoistPropsCx<'_>,
    pre_hoisted_stmts: &mut Vec<Stmt>,
) {
    if analysis.has_mutating_call
        || cx.fn_has_raw
        || prop_name_written(&analysis.any_prop_name_written, mires_jsast::ptr::BUF)
        || prop_name_written(&analysis.any_prop_name_written, mires_jsast::ptr::OFF)
        || prop_name_written(&analysis.any_prop_name_written, mires_jsast::ptr::WINDOW)
    {
        return;
    }

    let mut unwindow_targets: HashSet<WindowTarget> = HashSet::new();
    let mut raw_array_cands: HashMap<String, (WindowTarget, Expr, Expr)> = HashMap::new();
    {
        let cfg = WindowAliasCfg {
            assigned_in_loop: &analysis.assigned_in_loop,
            any_prop_name_written: &analysis.any_prop_name_written,
            local_names: cx.local_names,
        };
        let mut handler = WindowCollectHandler {
            cfg: &cfg,
            fn_ident_reads: &cx.fn_ident_reads,
            unwindow_targets: &mut unwindow_targets,
            raw_array_cands: &mut raw_array_cands,
        };
        cfg.visit_loop_mut(loop_stmt, &mut handler);
    }

    if unwindow_targets.is_empty() && raw_array_cands.is_empty() {
        return;
    }

    let mut field_temps: HashMap<WindowTarget, String> = HashMap::new();
    let mut unwindow_map: HashMap<WindowTarget, (String, String, String)> = HashMap::new();
    let mut unw_targets: Vec<WindowTarget> = unwindow_targets.into_iter().collect();
    unw_targets.sort();
    for target in unw_targets {
        let val_id = materialize_window_target(
            &target,
            &analysis.loop_non_null,
            cx,
            pre_hoisted_stmts,
            &mut field_temps,
        );
        let hw = alloc_fresh_local(cx.local_names, cx.extra_decls, "$hw_");
        let hb = alloc_fresh_local(cx.local_names, cx.extra_decls, "$hb_");
        let ho = alloc_fresh_local(cx.local_names, cx.extra_decls, "$ho_");
        let is_win = jsast::binary(
            BinOp::And,
            is_object_check(&val_id),
            jsast::binary(
                BinOp::StrictNe,
                jsast::member(jsast::id(&val_id), mires_jsast::ptr::WINDOW),
                jsast::undefined(),
            ),
        );
        pre_hoisted_stmts.push(jsast::assign_stmt(jsast::AssignTarget::ident(&hw), is_win));
        pre_hoisted_stmts.push(jsast::assign_stmt(
            jsast::AssignTarget::ident(&hb),
            jsast::cond(
                jsast::id(&hw),
                jsast::member(jsast::id(&val_id), mires_jsast::ptr::BUF),
                jsast::undefined(),
            ),
        ));
        pre_hoisted_stmts.push(jsast::assign_stmt(
            jsast::AssignTarget::ident(&ho),
            jsast::cond(
                jsast::id(&hw),
                jsast::member(jsast::id(&val_id), mires_jsast::ptr::OFF),
                jsast::num(0),
            ),
        ));
        unwindow_map.insert(target, (hw, hb, ho));
    }

    let mut raw_arr_map: HashMap<String, String> = HashMap::new();
    let mut raw_keys: Vec<String> = raw_array_cands.keys().cloned().collect();
    raw_keys.sort();
    for key in raw_keys {
        let (target, mut cond, mut then_e) = raw_array_cands.remove(&key).expect("key present");
        let val_id = materialize_window_target(
            &target,
            &analysis.loop_non_null,
            cx,
            pre_hoisted_stmts,
            &mut field_temps,
        );
        replace_ident_in_expr(&mut cond, RAW_ARR_PLACEHOLDER, &val_id);
        replace_ident_in_expr(&mut then_e, RAW_ARR_PLACEHOLDER, &val_id);
        let ha = alloc_fresh_local(cx.local_names, cx.extra_decls, "$ha_");
        pre_hoisted_stmts.push(jsast::assign_stmt(
            jsast::AssignTarget::ident(&ha),
            jsast::cond(cond, then_e, jsast::undefined()),
        ));
        raw_arr_map.insert(key, ha);
    }

    let cfg = WindowAliasCfg {
        assigned_in_loop: &analysis.assigned_in_loop,
        any_prop_name_written: &analysis.any_prop_name_written,
        local_names: cx.local_names,
    };
    let mut handler = WindowRewriteHandler {
        cfg: &cfg,
        fn_ident_reads: &cx.fn_ident_reads,
        unwindow_map: &unwindow_map,
        raw_arr_map: &raw_arr_map,
    };
    cfg.visit_loop_mut(loop_stmt, &mut handler);
}
