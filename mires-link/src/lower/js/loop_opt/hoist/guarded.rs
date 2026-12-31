//! Guarded and unconditional loop-invariant hoisting for:
//! - `tail_place_dynamic_untracked` + vtable PIC fast paths (`if (m === $vt) { ... } else m[k](...)`),
//! - native `Map.prototype.get` / `Set.prototype.has` lookup loops,
//! - constant integer index reads (`tuple[0..=15]`) and conditional-base nested field chains,
//! - pure IEEE-754 loop-invariant arithmetic expressions (`-r / b`, `r + d / b`, ...).
//!
//! Every speculative pre-loop load or fast-path specialization is guarded by exact runtime checks
//! (`!== null && typeof === "object"`, `constructor === Map && get === Map.prototype.get`,
//! `$m === $vt`, `typeof === "number"`, non-aliasing against numeric-index write targets) with the
//! untouched original loop in the `else` arm so 0-trip loops, untaken branches, null bases,
//! custom host `.get()` methods, and BigInt/Symbol arithmetic preserve exact JS/Rust semantics.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::ops::ControlFlow;

use mires_jsast::jsast::{
    self, ArgOrElem, AssignTarget, BinOp, Expr, Stmt, TryVisit, UnOp, Visit, VisitMut,
};
use mires_jsast::ptr::{BUF, META, OFF, PTR};
use mires_runtime::rt_helper::ShimHelper;

use crate::lower::js::ast_util::{
    alloc_fresh_local, collect_written_idents_expr, collect_written_idents_stmts_with,
    expr_has_side_effect, is_panic_callee, rt_shim_member, stmts_definitely_diverge, WriteScanMode,
};
use crate::lower::js::loop_opt::util::{
    is_nv_buf_realloc_helper, is_pure_char_callee, is_pure_math_callee_ext,
    is_readonly_shim_helper, prop_name_written, DYNAMIC_PROP_WRITE_WILDCARD,
};

use super::props::{is_hoistable_field_prop, is_slice_prop, ScannedLoop};
use super::{static_prop_access, HoistPropsCx, LicmState};

/// Maximum statement count of a loop eligible for guarded fast-path specialization (prevents
/// duplicating large loop bodies).
const MAX_GUARDED_LOOP_STMTS: usize = 160;

/// Maximum constant tuple/array index hoisted (`obj[0..=15]`).
const MAX_HOIST_CONST_INDEX: u32 = 15;

/// Counts total statements recursively inside a slice (used to bound guarded fast-path code size).
fn count_stmts(stmts: &[Stmt]) -> usize {
    let mut n = 0usize;
    for s in stmts {
        n += 1;
        match s {
            Stmt::If(_, a, b) => {
                n += count_stmts(a);
                if let Some(eb) = b {
                    n += count_stmts(eb);
                }
            }
            Stmt::Block(b) | Stmt::LoopForever(b) | Stmt::While(_, b) => n += count_stmts(b),
            Stmt::Labeled(_, inner) => n += count_stmts(std::slice::from_ref(inner)),
            Stmt::Switch(_, cases) => {
                for c in cases {
                    n += count_stmts(c.body());
                }
            }
            Stmt::TryCatch { body, handler, .. } => {
                n += count_stmts(body) + count_stmts(handler);
            }
            _ => {}
        }
    }
    n
}

fn is_non_null_object_guard(expr: &Expr) -> Expr {
    jsast::binary(
        BinOp::And,
        jsast::binary(BinOp::StrictNe, expr.clone(), jsast::null()),
        jsast::binary(
            BinOp::StrictEq,
            jsast::unary(UnOp::TypeOf, expr.clone()),
            jsast::string("object"),
        ),
    )
}

fn is_typeof_number_guard(expr: &Expr) -> Expr {
    jsast::binary(
        BinOp::StrictEq,
        jsast::unary(UnOp::TypeOf, expr.clone()),
        jsast::string("number"),
    )
}

/// Returns `Some(k)` when `expr` is `obj[K]` with `K` an exact integer in `0..=MAX_HOIST_CONST_INDEX`.
fn const_index_access(expr: &Expr) -> Option<(&Expr, u32)> {
    let Expr::Index(obj, key) = expr else {
        return None;
    };
    let Expr::Num(n) = key.as_ref() else {
        return None;
    };
    if n.is_finite() && n.fract() == 0.0 && *n >= 0.0 && *n <= f64::from(MAX_HOIST_CONST_INDEX) {
        Some((obj.as_ref(), *n as u32))
    } else {
        None
    }
}

/// One step in a loop-invariant property/constant-index access chain rooted at a loop-invariant
/// local identifier.
#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
enum AccessStep {
    Prop(String),
    Index(u32),
}

impl AccessStep {
    fn apply(&self, base: Expr) -> Expr {
        match self {
            Self::Prop(p) => Expr::Member(Box::new(base), p.clone()),
            Self::Index(k) => Expr::Index(Box::new(base), Box::new(jsast::num(f64::from(*k)))),
        }
    }
}

/// A loop-invariant rooted access path `root.step0.step1...`.
#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
struct AccessPath {
    root: String,
    steps: Vec<AccessStep>,
}

/// Distinguishes guarded native JS collection read-only method calls.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
enum NativeCollectionMethod {
    MapGet,
    SetHas,
}

impl NativeCollectionMethod {
    const fn ctor_name(self) -> &'static str {
        match self {
            Self::MapGet => "Map",
            Self::SetHas => "Set",
        }
    }

    const fn method_name(self) -> &'static str {
        match self {
            Self::MapGet => "get",
            Self::SetHas => "has",
        }
    }
}

// =================================================================================================
// Guarded Pass 1: `tail_place_dynamic_untracked` + Vtable PIC Loop Specialization
// =================================================================================================

/// Matched `tail_place_dynamic_untracked` + guarded vtable PIC sequence inside a loop body block.
struct MatchedDynPic {
    /// Block-local statement index of `v_fat = obj.field`.
    start_idx: usize,
    /// Block-local statement index of `if (v_meta === VT) { ... } else { ... }`.
    if_idx: usize,
    /// Loop-invariant object identifier (`l` / `d`).
    obj: String,
    /// Loop-invariant field name (`estimate_size`).
    field: String,
    /// Local holding the fat pointer (`o` / `g`).
    fat_var: String,
    /// Local holding `v_fat.$p` (`n` / `e`).
    ptr_var: String,
    /// Local holding the unwrapped `RcInner`/record (`w` / `u`).
    rec_var: String,
    /// Local holding the final `dyn` data pointer (`n` / `e`).
    data_var: String,
    /// Original RHS expression computing `data_var` from `rec_var` (cloned to hoist before loop).
    data_rhs: Expr,
    /// Local holding `v_fat.$m` (`o` / `g`).
    meta_var: String,
    /// Global/invariant vtable identifier (`$n`).
    vtable_ident: String,
    /// Statements in the call-free `then` arm of `if (v_meta === VT)`.
    then_body: Vec<Stmt>,
}

/// Checks that `expr` matches `var !== null && typeof var === "object" ? var.$b[var.$o] : var`.
fn is_slot_unwrap_cond(expr: &Expr, var: &str) -> bool {
    let Expr::Cond(cond, then_e, else_e) = expr else {
        return false;
    };
    if !matches!(else_e.as_ref(), Expr::Ident(id) if id == var) {
        return false;
    }
    let cond_ok = matches!(
        cond.as_ref(),
        Expr::Binary(BinOp::And, l, r)
            if matches!(
                l.as_ref(),
                Expr::Binary(BinOp::StrictNe, a, b)
                    if matches!(a.as_ref(), Expr::Ident(id) if id == var)
                        && matches!(b.as_ref(), Expr::Null)
            ) && matches!(
                r.as_ref(),
                Expr::Binary(BinOp::StrictEq, a, b)
                    if matches!(
                        a.as_ref(),
                        Expr::Unary(UnOp::TypeOf, inner)
                            if matches!(inner.as_ref(), Expr::Ident(id) if id == var)
                    ) && matches!(b.as_ref(), Expr::Str(s) if s == "object")
            )
    );
    if !cond_ok {
        return false;
    }
    matches!(
        then_e.as_ref(),
        Expr::Index(buf, off)
            if matches!(buf.as_ref(), Expr::Member(o, p) if p == BUF && matches!(o.as_ref(), Expr::Ident(id) if id == var))
                && matches!(off.as_ref(), Expr::Member(o, p) if p == OFF && matches!(o.as_ref(), Expr::Ident(id) if id == var))
    )
}

/// Checks that `expr` matches `rec !== null && typeof rec === "object" ? <pure_tail_val(rec)> : rec`.
/// Returns `Some(temp_written)` if `<pure_tail_val>` assigns a scratch temp in a comma sequence.
fn match_dyn_tail_value_unwrap(expr: &Expr, rec_var: &str) -> Option<Option<String>> {
    let Expr::Cond(cond, then_e, else_e) = expr else {
        return None;
    };
    if !matches!(else_e.as_ref(), Expr::Ident(id) if id == rec_var) {
        return None;
    }
    let cond_ok = matches!(
        cond.as_ref(),
        Expr::Binary(BinOp::And, l, r)
            if matches!(
                l.as_ref(),
                Expr::Binary(BinOp::StrictNe, a, b)
                    if matches!(a.as_ref(), Expr::Ident(id) if id == rec_var)
                        && matches!(b.as_ref(), Expr::Null)
            ) && matches!(
                r.as_ref(),
                Expr::Binary(BinOp::StrictEq, a, b)
                    if matches!(
                        a.as_ref(),
                        Expr::Unary(UnOp::TypeOf, inner)
                            if matches!(inner.as_ref(), Expr::Ident(id) if id == rec_var)
                    ) && matches!(b.as_ref(), Expr::Str(s) if s == "object")
            )
    );
    if !cond_ok {
        return None;
    }
    // Form 1 (DynTailValRepr::AlwaysIndirectObject): `rec.field`
    if let Some((Expr::Ident(obj), prop)) = static_prop_access(then_e) {
        if obj == rec_var && is_hoistable_field_prop(prop) {
            return Some(None);
        }
    }
    // Form 2 (DynTailValRepr::NonSlotOrPrimitive / Unknown):
    // `(v_tmp = rec.field, <pure_cond(v_tmp)> ? { $b: rec, $o: "field" } : v_tmp)`
    if let Expr::Seq(items) = then_e.as_ref() {
        if let [Expr::Assign(AssignTarget::Ident(v_tmp), rhs), Expr::Cond(c, t, e)] =
            items.as_slice()
        {
            let rhs_ok = matches!(
                static_prop_access(rhs),
                Some((Expr::Ident(obj), prop)) if obj == rec_var && is_hoistable_field_prop(prop)
            );
            let else_ok = matches!(e.as_ref(), Expr::Ident(id) if id == v_tmp);
            let then_ok = matches!(t.as_ref(), Expr::Object(entries) if entries.len() == 2);
            let cond_pure = !expr_has_side_effect(c) && expr_only_reads_ident(c, v_tmp);
            if rhs_ok && else_ok && then_ok && cond_pure && v_tmp != rec_var {
                return Some(Some(v_tmp.clone()));
            }
        }
    }
    None
}

fn expr_only_reads_ident(expr: &Expr, allowed: &str) -> bool {
    struct Check<'a>(&'a str);
    impl TryVisit for Check<'_> {
        type Break = ();
        fn visit_expr(&mut self, expr: &Expr) -> ControlFlow<()> {
            match expr {
                Expr::Ident(id) => {
                    if id == self.0 {
                        ControlFlow::Continue(())
                    } else {
                        ControlFlow::Break(())
                    }
                }
                Expr::Call(..)
                | Expr::New(..)
                | Expr::Assign(..)
                | Expr::CompoundAssign(..)
                | Expr::Arrow(..)
                | Expr::Raw(..) => ControlFlow::Break(()),
                _ => jsast::try_walk_expr(self, expr),
            }
        }
    }
    Check(allowed).visit_expr(expr).is_continue()
}

fn match_simple_ident_assign(stmt: &Stmt) -> Option<(&str, &Expr)> {
    match stmt {
        Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(dst), rhs)) => Some((dst.as_str(), rhs)),
        _ => None,
    }
}

/// Checks whether `stmts` (the `else` arm of a vtable PIC) is a virtual dispatch calling
/// `meta_var[slot](data_var, ...)` (optionally followed by a single block-param copy `out = tmp`).
fn is_vtable_virtual_dispatch_else(stmts: &[Stmt], meta_var: &str, data_var: &str) -> bool {
    let call_expr = match stmts {
        [Stmt::ExprStmt(expr)] => match expr {
            Expr::Assign(AssignTarget::Ident(_), rhs) => rhs.as_ref(),
            other => other,
        },
        [Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(tmp), rhs)), Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(_), copy_rhs))]
            if matches!(copy_rhs.as_ref(), Expr::Ident(src) if src == tmp) =>
        {
            rhs.as_ref()
        }
        _ => return false,
    };
    let Expr::Call(callee, args) = call_expr else {
        return false;
    };
    let callee_ok = matches!(
        callee.as_ref(),
        Expr::Index(obj, idx)
            if matches!(obj.as_ref(), Expr::Ident(id) if id == meta_var)
                && matches!(idx.as_ref(), Expr::Num(n) if n.is_finite() && *n >= 3.0)
    );
    callee_ok
        && args
            .first()
            .and_then(ArgOrElem::as_value)
            .is_some_and(|a0| matches!(a0, Expr::Ident(id) if id == data_var))
}

/// Searches a statement list for the 6-statement `tail_place_dynamic_untracked` + vtable PIC
/// sequence inside a single block.
fn find_dyn_pic_in_stmts(
    stmts: &[Stmt],
    assigned_in_loop: &HashSet<String>,
    any_prop_name_written: &HashSet<String>,
    local_names: &HashSet<String>,
) -> Option<MatchedDynPic> {
    if stmts.len() >= 6 {
        for idx in 0..=stmts.len() - 6 {
            let Some((fat_var, fat_rhs)) = match_simple_ident_assign(&stmts[idx]) else {
                continue;
            };
            let Some((Expr::Ident(obj), field)) = static_prop_access(fat_rhs) else {
                continue;
            };
            if assigned_in_loop.contains(obj)
                || !is_hoistable_field_prop(field)
                || prop_name_written(any_prop_name_written, field)
            {
                continue;
            }
            let Some((ptr_var, ptr_rhs)) = match_simple_ident_assign(&stmts[idx + 1]) else {
                continue;
            };
            if !matches!(
                static_prop_access(ptr_rhs),
                Some((Expr::Ident(o), p)) if o == fat_var && p == PTR
            ) {
                continue;
            }
            if ptr_var == fat_var {
                continue;
            }
            let Some((rec_var, rec_rhs)) = match_simple_ident_assign(&stmts[idx + 2]) else {
                continue;
            };
            if rec_var == fat_var || !is_slot_unwrap_cond(rec_rhs, ptr_var) {
                continue;
            }
            let Some((data_var, data_rhs)) = match_simple_ident_assign(&stmts[idx + 3]) else {
                continue;
            };
            if data_var == fat_var || match_dyn_tail_value_unwrap(data_rhs, rec_var).is_none() {
                continue;
            }
            let Some((meta_var, meta_rhs)) = match_simple_ident_assign(&stmts[idx + 4]) else {
                continue;
            };
            if !matches!(
                static_prop_access(meta_rhs),
                Some((Expr::Ident(o), p)) if o == fat_var && p == META
            ) {
                continue;
            }
            if meta_var == data_var {
                continue;
            }
            let Stmt::If(cond, then_body, Some(else_body)) = &stmts[idx + 5] else {
                continue;
            };
            let vtable_ident = match cond {
                Expr::Binary(BinOp::StrictEq, l, r) => match (l.as_ref(), r.as_ref()) {
                    (Expr::Ident(m), Expr::Ident(vt))
                        if m == meta_var && !local_names.contains(vt) =>
                    {
                        vt.clone()
                    }
                    (Expr::Ident(vt), Expr::Ident(m))
                        if m == meta_var && !local_names.contains(vt) =>
                    {
                        vt.clone()
                    }
                    _ => continue,
                },
                _ => continue,
            };
            if assigned_in_loop.contains(&vtable_ident)
                || !is_vtable_virtual_dispatch_else(else_body, meta_var, data_var)
            {
                continue;
            }
            // Check none of the inner deref properties is written in the loop.
            if prop_name_written(any_prop_name_written, PTR)
                || prop_name_written(any_prop_name_written, META)
                || prop_name_written(any_prop_name_written, BUF)
                || prop_name_written(any_prop_name_written, OFF)
            {
                continue;
            }
            // Also check the tail field read inside `data_rhs` is not written.
            if let Some(tail_prop) = extract_dyn_tail_field_name(data_rhs) {
                if prop_name_written(any_prop_name_written, tail_prop) {
                    continue;
                }
            }
            return Some(MatchedDynPic {
                start_idx: idx,
                if_idx: idx + 5,
                obj: obj.clone(),
                field: field.to_owned(),
                fat_var: fat_var.to_owned(),
                ptr_var: ptr_var.to_owned(),
                rec_var: rec_var.to_owned(),
                data_var: data_var.to_owned(),
                data_rhs: data_rhs.clone(),
                meta_var: meta_var.to_owned(),
                vtable_ident,
                then_body: then_body.clone(),
            });
        }
    }
    None
}

fn extract_dyn_tail_field_name(data_rhs: &Expr) -> Option<&str> {
    let Expr::Cond(_, then_e, _) = data_rhs else {
        return None;
    };
    if let Some((_, prop)) = static_prop_access(then_e) {
        return Some(prop);
    }
    if let Expr::Seq(items) = then_e.as_ref() {
        if let Some(Expr::Assign(_, rhs)) = items.first() {
            return static_prop_access(rhs).map(|(_, p)| p);
        }
    }
    None
}

/// Rewrites the matched 6-statement dyn-PIC sequence in `stmts` (recursing into `If` arms where
/// it was found) into `data_var = hoisted_data; <then_body...>`.
fn rewrite_dyn_pic_in_stmts(
    stmts: &mut Vec<Stmt>,
    assigned_in_loop: &HashSet<String>,
    any_prop_name_written: &HashSet<String>,
    local_names: &HashSet<String>,
    hoisted_data_ident: &str,
) -> Option<MatchedDynPic> {
    if let Some(matched) =
        find_dyn_pic_in_stmts(stmts, assigned_in_loop, any_prop_name_written, local_names)
    {
        let mut replacement = Vec::with_capacity(matched.then_body.len() + 1);
        replacement.push(jsast::assign_stmt(
            AssignTarget::ident(&matched.data_var),
            Expr::Ident(hoisted_data_ident.to_owned()),
        ));
        replacement.extend(matched.then_body.clone());
        stmts.splice(matched.start_idx..=matched.if_idx, replacement);
        return Some(matched);
    }
    for stmt in stmts.iter_mut() {
        match stmt {
            Stmt::If(_, a, b) => {
                if let Some(m) = rewrite_dyn_pic_in_stmts(
                    a,
                    assigned_in_loop,
                    any_prop_name_written,
                    local_names,
                    hoisted_data_ident,
                ) {
                    return Some(m);
                }
                if let Some(eb) = b {
                    if let Some(m) = rewrite_dyn_pic_in_stmts(
                        eb,
                        assigned_in_loop,
                        any_prop_name_written,
                        local_names,
                        hoisted_data_ident,
                    ) {
                        return Some(m);
                    }
                }
            }
            Stmt::Block(b) => {
                if let Some(m) = rewrite_dyn_pic_in_stmts(
                    b,
                    assigned_in_loop,
                    any_prop_name_written,
                    local_names,
                    hoisted_data_ident,
                ) {
                    return Some(m);
                }
            }
            _ => {}
        }
    }
    None
}

/// Checks whether `expr` reads any identifier in `live`.
fn expr_reads_any_ident(expr: &Expr, live: &HashSet<&str>) -> bool {
    struct Reader<'a> {
        live: &'a HashSet<&'a str>,
    }
    impl TryVisit for Reader<'_> {
        type Break = ();
        fn visit_stmt(&mut self, stmt: &Stmt) -> ControlFlow<()> {
            if matches!(stmt, Stmt::FunctionDecl { .. }) {
                return ControlFlow::Continue(());
            }
            jsast::try_walk_stmt(self, stmt)
        }
        fn visit_expr(&mut self, expr: &Expr) -> ControlFlow<()> {
            match expr {
                Expr::Ident(id) if self.live.contains(id.as_str()) => ControlFlow::Break(()),
                Expr::Assign(AssignTarget::Ident(_), rhs) => self.visit_expr(rhs),
                Expr::Arrow(..) => ControlFlow::Continue(()),
                _ => jsast::try_walk_expr(self, expr),
            }
        }
    }
    Reader { live }.visit_expr(expr).is_break()
}

/// Checks if any of `vars` may be read in `stmts` BEFORE being unconditionally overwritten on the
/// current straight-line path (allowing e.g. `g = e.len; if (!(i < g)) throw $b();` where `g` is
/// killed before its read while failing closed on any live-in read).
fn stmts_read_any_ident_before_write(stmts: &[Stmt], vars: &HashSet<&str>) -> bool {
    fn scan(stmts: &[Stmt], live: &mut HashSet<&str>) -> bool {
        for stmt in stmts {
            if live.is_empty() {
                return false;
            }
            match stmt {
                Stmt::FunctionDecl { .. } => {}
                Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(dst), rhs)) => {
                    if expr_reads_any_ident(rhs, live) {
                        return true;
                    }
                    live.remove(dst.as_str());
                }
                Stmt::ExprStmt(e) | Stmt::Throw(e) | Stmt::Return(Some(e)) => {
                    if expr_reads_any_ident(e, live) {
                        return true;
                    }
                }
                Stmt::Let(dst, init) => {
                    if let Some(rhs) = init {
                        if expr_reads_any_ident(rhs, live) {
                            return true;
                        }
                    }
                    live.remove(dst.as_str());
                }
                Stmt::Const(dst, rhs) => {
                    if expr_reads_any_ident(rhs, live) {
                        return true;
                    }
                    live.remove(dst.as_str());
                }
                Stmt::If(c, a, b) => {
                    if expr_reads_any_ident(c, live) {
                        return true;
                    }
                    let mut a_live = live.clone();
                    if scan(a, &mut a_live) {
                        return true;
                    }
                    if let Some(eb) = b {
                        let mut b_live = live.clone();
                        if scan(eb, &mut b_live) {
                            return true;
                        }
                        // Only remove an ident if BOTH arms unconditionally overwrote it.
                        live.retain(|id| a_live.contains(id) || b_live.contains(id));
                    }
                }
                Stmt::Block(b) => {
                    if scan(b, live) {
                        return true;
                    }
                }
                Stmt::Return(None) | Stmt::Break(_) | Stmt::Continue(_) => return false,
                other => {
                    // Fail closed on complex control flow inside `then_body`.
                    struct AnyRead<'a>(&'a HashSet<&'a str>);
                    impl TryVisit for AnyRead<'_> {
                        type Break = ();
                        fn visit_expr(&mut self, expr: &Expr) -> ControlFlow<()> {
                            match expr {
                                Expr::Ident(id) if self.0.contains(id.as_str()) => {
                                    ControlFlow::Break(())
                                }
                                Expr::Arrow(..) => ControlFlow::Continue(()),
                                _ => jsast::try_walk_expr(self, expr),
                            }
                        }
                    }
                    if AnyRead(live).visit_stmt(other).is_break() {
                        return true;
                    }
                }
            }
        }
        false
    }
    let mut live = vars.clone();
    scan(stmts, &mut live)
}

/// Rewrites `rec_var` -> `new_rec` and (if present) `data_var` scratch temp -> `new_tmp` inside
/// a cloned `data_rhs` expression for pre-loop hoisting.
fn rewrite_cloned_data_rhs(
    expr: &mut Expr,
    old_rec: &str,
    new_rec: &str,
    old_tmp: Option<&str>,
    new_tmp: Option<&str>,
) {
    struct Rewriter<'a> {
        old_rec: &'a str,
        new_rec: &'a str,
        old_tmp: Option<&'a str>,
        new_tmp: Option<&'a str>,
    }
    impl VisitMut for Rewriter<'_> {
        fn visit_assign_target_mut(&mut self, target: &mut AssignTarget) {
            if let AssignTarget::Ident(id) = target {
                if self.old_tmp == Some(id.as_str()) {
                    if let Some(nt) = self.new_tmp {
                        *id = nt.to_owned();
                    }
                }
                return;
            }
            jsast::walk_assign_target_mut(self, target);
        }
        fn visit_expr_mut(&mut self, expr: &mut Expr) {
            if let Expr::Ident(id) = expr {
                if id == self.old_rec {
                    *id = self.new_rec.to_owned();
                    return;
                }
                if self.old_tmp == Some(id.as_str()) {
                    if let Some(nt) = self.new_tmp {
                        *id = nt.to_owned();
                    }
                }
                return;
            }
            jsast::walk_expr_mut(self, expr);
        }
    }
    Rewriter {
        old_rec,
        new_rec,
        old_tmp,
        new_tmp,
    }
    .visit_expr_mut(expr);
}

// =================================================================================================
// Guarded Pass 2: Loop-Invariant `Map.prototype.get` / `Set.prototype.has` Specialization
// =================================================================================================

/// Resolves loop-local straight-line `x = base.prop` / `x = base[K]` chains to find all
/// loop-invariant `.get(arg)` / `.has(arg)` receiver paths in a loop.
struct MapCallPlan {
    /// Unique `(AccessPath, NativeCollectionMethod)` receivers used by `.get`/`.has` in the loop.
    receivers: BTreeMap<(AccessPath, NativeCollectionMethod), String>,
}

/// Checks whether a loop contains ANY mutating call other than 1-arg `.get`/`.has` on receivers in
/// `allowed_map_receivers` (or fresh-local `NvGrow*`/`NvBoxTrackSlot`, read-only shims, pure math,
/// `readonly_callees`).
fn loop_has_other_mutating_call(
    loop_stmt: &Stmt,
    local_names: &HashSet<String>,
    readonly_callees: Option<&BTreeSet<crate::item::JsName>>,
    loop_fresh_objs: &HashSet<String>,
    loop_fresh_bufs: &HashSet<String>,
    proven_readonly_map_idents: &HashSet<String>,
) -> bool {
    struct Checker<'a> {
        local_names: &'a HashSet<String>,
        readonly_callees: Option<&'a BTreeSet<crate::item::JsName>>,
        loop_fresh_objs: &'a HashSet<String>,
        loop_fresh_bufs: &'a HashSet<String>,
        proven_readonly_map_idents: &'a HashSet<String>,
        in_try_body: bool,
    }
    impl TryVisit for Checker<'_> {
        type Break = ();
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
                    let prev = self.in_try_body;
                    self.in_try_body = true;
                    let res = self.visit_stmts(body);
                    self.in_try_body = prev;
                    res?;
                    self.visit_stmts(handler)
                }
                Stmt::If(c, a, b) => {
                    self.visit_expr(c)?;
                    if self.in_try_body || !stmts_definitely_diverge(a) {
                        self.visit_stmts(a)?;
                    }
                    if let Some(eb) = b {
                        if self.in_try_body || !stmts_definitely_diverge(eb) {
                            self.visit_stmts(eb)?;
                        }
                    }
                    ControlFlow::Continue(())
                }
                _ => jsast::try_walk_stmt(self, stmt),
            }
        }
        fn visit_expr(&mut self, expr: &Expr) -> ControlFlow<()> {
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
                    if args.iter().any(|a| a.as_value().is_none()) {
                        return ControlFlow::Break(());
                    }
                    let shim = rt_shim_member(callee);
                    let is_ro_shim = shim.is_some_and(is_readonly_shim_helper);
                    let is_fresh_grow = !self.in_try_body
                        && shim.is_some_and(is_nv_buf_realloc_helper)
                        && matches!(
                            args.first(),
                            Some(ArgOrElem::Value(Expr::Ident(v))) if self.loop_fresh_objs.contains(v)
                        );
                    let is_fresh_track = !self.in_try_body
                        && shim == Some(ShimHelper::NvBoxTrackSlot)
                        && matches!(
                            args.first(),
                            Some(ArgOrElem::Value(a0))
                                if matches!(
                                    static_prop_access(a0),
                                    Some((Expr::Ident(v), "buf")) if self.loop_fresh_bufs.contains(v)
                                )
                        );
                    let is_pure_arr = matches!(
                        callee.as_ref(),
                        Expr::Member(obj, prop)
                            if (prop == "isView"
                                && matches!(obj.as_ref(), Expr::Ident(b) if b == "ArrayBuffer")
                                && !self.local_names.contains("ArrayBuffer"))
                                || (prop == "isArray"
                                    && matches!(obj.as_ref(), Expr::Ident(b) if b == "Array")
                                    && !self.local_names.contains("Array"))
                    );
                    let is_ro_user = matches!(
                        callee.as_ref(),
                        Expr::Ident(name)
                            if !self.local_names.contains(name)
                                && self.readonly_callees.is_some_and(|ro| ro.contains(name.as_str()))
                    );
                    let is_proven_map = args.len() == 1
                        && matches!(
                            callee.as_ref(),
                            Expr::Member(recv, prop)
                                if matches!(prop.as_str(), "get" | "has")
                                    && matches!(recv.as_ref(), Expr::Ident(r) if self.proven_readonly_map_idents.contains(r))
                        );
                    if !is_pure_math_callee_ext(callee, self.local_names)
                        && !is_pure_char_callee(callee)
                        && !is_ro_shim
                        && !is_fresh_grow
                        && !is_fresh_track
                        && !is_pure_arr
                        && !is_ro_user
                        && !is_proven_map
                    {
                        return ControlFlow::Break(());
                    }
                    for a in args {
                        self.visit_expr(a.expr())?;
                    }
                    ControlFlow::Continue(())
                }
                _ => jsast::try_walk_expr(self, expr),
            }
        }
    }
    let Some(lp) = loop_stmt.as_loop() else {
        return true;
    };
    let mut checker = Checker {
        local_names,
        readonly_callees,
        loop_fresh_objs,
        loop_fresh_bufs,
        proven_readonly_map_idents,
        in_try_body: false,
    };
    if let Some(c) = lp.cond {
        if checker.visit_expr(c).is_break() {
            return true;
        }
    }
    checker.visit_stmts(lp.body).is_break()
}

/// Forward-tracks straight-line loop-local access paths (`c = k["value"]; d = c.index;` ->
/// `d => k.value.index`) to collect and rewrite `.get(arg)` / `.has(arg)` calls on loop-invariant
/// paths.
#[expect(
    clippy::too_many_arguments,
    reason = "internal straight-line AST rewriter for guarded Map/Set lookup hoisting"
)]
fn collect_and_rewrite_map_calls_stmts(
    stmts: &mut [Stmt],
    assigned_in_loop: &HashSet<String>,
    any_prop_name_written: &HashSet<String>,
    allow_const_idx: bool,
    local_names: &HashSet<String>,
    paths: &mut HashMap<String, AccessPath>,
    plan: &mut MapCallPlan,
    alloc_tmp: &mut impl FnMut(&str) -> String,
) {
    for stmt in stmts.iter_mut() {
        match stmt {
            Stmt::ExprStmt(e) => {
                rewrite_map_calls_in_expr(
                    e,
                    assigned_in_loop,
                    any_prop_name_written,
                    allow_const_idx,
                    local_names,
                    paths,
                    plan,
                    alloc_tmp,
                );
            }
            Stmt::If(c, a, b) => {
                rewrite_map_calls_in_expr(
                    c,
                    assigned_in_loop,
                    any_prop_name_written,
                    allow_const_idx,
                    local_names,
                    paths,
                    plan,
                    alloc_tmp,
                );
                let mut a_paths = paths.clone();
                collect_and_rewrite_map_calls_stmts(
                    a,
                    assigned_in_loop,
                    any_prop_name_written,
                    allow_const_idx,
                    local_names,
                    &mut a_paths,
                    plan,
                    alloc_tmp,
                );
                if let Some(eb) = b {
                    let mut b_paths = paths.clone();
                    collect_and_rewrite_map_calls_stmts(
                        eb,
                        assigned_in_loop,
                        any_prop_name_written,
                        allow_const_idx,
                        local_names,
                        &mut b_paths,
                        plan,
                        alloc_tmp,
                    );
                }
                let mut written = HashSet::new();
                collect_written_idents_stmts_with(a, &mut written, WriteScanMode::NON_DIVERGING);
                if let Some(eb) = b {
                    collect_written_idents_stmts_with(
                        eb,
                        &mut written,
                        WriteScanMode::NON_DIVERGING,
                    );
                }
                for w in written {
                    paths.remove(&w);
                }
            }
            Stmt::Block(b) => {
                collect_and_rewrite_map_calls_stmts(
                    b,
                    assigned_in_loop,
                    any_prop_name_written,
                    allow_const_idx,
                    local_names,
                    paths,
                    plan,
                    alloc_tmp,
                );
            }
            other => {
                let mut written = HashSet::new();
                collect_written_idents_stmts_with(
                    std::slice::from_ref(other),
                    &mut written,
                    WriteScanMode::ALL,
                );
                for w in written {
                    paths.remove(&w);
                }
            }
        }
    }
}

fn resolve_access_path(
    expr: &Expr,
    assigned_in_loop: &HashSet<String>,
    any_prop_name_written: &HashSet<String>,
    allow_const_idx: bool,
    paths: &HashMap<String, AccessPath>,
) -> Option<AccessPath> {
    if let Expr::Ident(id) = expr {
        if let Some(p) = paths.get(id) {
            return Some(p.clone());
        }
        if !assigned_in_loop.contains(id) {
            return Some(AccessPath {
                root: id.clone(),
                steps: Vec::new(),
            });
        }
        return None;
    }
    if let Some((base, prop)) = static_prop_access(expr) {
        if !(is_hoistable_field_prop(prop) || is_slice_prop(prop))
            || prop_name_written(any_prop_name_written, prop)
        {
            return None;
        }
        let mut parent = resolve_access_path(
            base,
            assigned_in_loop,
            any_prop_name_written,
            allow_const_idx,
            paths,
        )?;
        if parent.steps.len() >= 4 {
            return None;
        }
        parent.steps.push(AccessStep::Prop(prop.to_owned()));
        return Some(parent);
    }
    if allow_const_idx {
        if let Some((base, idx)) = const_index_access(expr) {
            if any_prop_name_written.contains(DYNAMIC_PROP_WRITE_WILDCARD) {
                return None;
            }
            let mut parent = resolve_access_path(
                base,
                assigned_in_loop,
                any_prop_name_written,
                allow_const_idx,
                paths,
            )?;
            if parent.steps.len() >= 4 {
                return None;
            }
            parent.steps.push(AccessStep::Index(idx));
            return Some(parent);
        }
    }
    None
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal straight-line AST rewriter for guarded Map/Set lookup hoisting"
)]
fn rewrite_map_calls_in_expr(
    expr: &mut Expr,
    assigned_in_loop: &HashSet<String>,
    any_prop_name_written: &HashSet<String>,
    allow_const_idx: bool,
    local_names: &HashSet<String>,
    paths: &mut HashMap<String, AccessPath>,
    plan: &mut MapCallPlan,
    alloc_tmp: &mut impl FnMut(&str) -> String,
) {
    match expr {
        Expr::Seq(items) => {
            for item in items {
                rewrite_map_calls_in_expr(
                    item,
                    assigned_in_loop,
                    any_prop_name_written,
                    allow_const_idx,
                    local_names,
                    paths,
                    plan,
                    alloc_tmp,
                );
            }
        }
        Expr::Assign(lhs, rhs) => {
            rewrite_map_calls_in_expr(
                rhs,
                assigned_in_loop,
                any_prop_name_written,
                allow_const_idx,
                local_names,
                paths,
                plan,
                alloc_tmp,
            );
            if let AssignTarget::Ident(dst) = lhs {
                let resolved = resolve_access_path(
                    rhs,
                    assigned_in_loop,
                    any_prop_name_written,
                    allow_const_idx,
                    paths,
                );
                paths.remove(dst);
                if let Some(p) = resolved {
                    if !p.steps.is_empty() {
                        paths.insert(dst.clone(), p);
                    }
                }
            } else {
                let mut w = HashSet::new();
                collect_written_idents_expr(rhs, &mut w);
                match lhs {
                    AssignTarget::Ident(_) => unreachable!(),
                    AssignTarget::Member { object, .. } => {
                        collect_written_idents_expr(object, &mut w);
                    }
                    AssignTarget::Index(object, key) => {
                        collect_written_idents_expr(object, &mut w);
                        collect_written_idents_expr(key, &mut w);
                    }
                }
                for id in w {
                    paths.remove(&id);
                }
            }
        }
        Expr::Call(callee, args) => {
            for a in args.iter_mut() {
                rewrite_map_calls_in_expr(
                    a.expr_mut(),
                    assigned_in_loop,
                    any_prop_name_written,
                    allow_const_idx,
                    local_names,
                    paths,
                    plan,
                    alloc_tmp,
                );
            }
            if args.len() == 1 && args[0].as_value().is_some() {
                if let Expr::Member(recv, prop) = callee.as_mut() {
                    let kind = match prop.as_str() {
                        "get" if !local_names.contains("Map") => {
                            Some(NativeCollectionMethod::MapGet)
                        }
                        "has" if !local_names.contains("Set") => {
                            Some(NativeCollectionMethod::SetHas)
                        }
                        _ => None,
                    };
                    if let Some(kind) = kind {
                        if let Some(path) = resolve_access_path(
                            recv,
                            assigned_in_loop,
                            any_prop_name_written,
                            allow_const_idx,
                            paths,
                        ) {
                            let key = (path, kind);
                            let tmp = if let Some(existing) = plan.receivers.get(&key) {
                                existing.clone()
                            } else {
                                let t = alloc_tmp("$gm_");
                                plan.receivers.insert(key, t.clone());
                                t
                            };
                            *recv.as_mut() = Expr::Ident(tmp);
                        }
                    }
                }
            }
        }
        Expr::Binary(_, l, r) => {
            rewrite_map_calls_in_expr(
                l,
                assigned_in_loop,
                any_prop_name_written,
                allow_const_idx,
                local_names,
                paths,
                plan,
                alloc_tmp,
            );
            rewrite_map_calls_in_expr(
                r,
                assigned_in_loop,
                any_prop_name_written,
                allow_const_idx,
                local_names,
                paths,
                plan,
                alloc_tmp,
            );
        }
        Expr::Unary(_, inner) | Expr::Member(inner, _) => {
            rewrite_map_calls_in_expr(
                inner,
                assigned_in_loop,
                any_prop_name_written,
                allow_const_idx,
                local_names,
                paths,
                plan,
                alloc_tmp,
            );
        }
        Expr::Index(a, b) => {
            rewrite_map_calls_in_expr(
                a,
                assigned_in_loop,
                any_prop_name_written,
                allow_const_idx,
                local_names,
                paths,
                plan,
                alloc_tmp,
            );
            rewrite_map_calls_in_expr(
                b,
                assigned_in_loop,
                any_prop_name_written,
                allow_const_idx,
                local_names,
                paths,
                plan,
                alloc_tmp,
            );
        }
        Expr::Cond(c, t, e) => {
            rewrite_map_calls_in_expr(
                c,
                assigned_in_loop,
                any_prop_name_written,
                allow_const_idx,
                local_names,
                paths,
                plan,
                alloc_tmp,
            );
            rewrite_map_calls_in_expr(
                t,
                assigned_in_loop,
                any_prop_name_written,
                allow_const_idx,
                local_names,
                paths,
                plan,
                alloc_tmp,
            );
            rewrite_map_calls_in_expr(
                e,
                assigned_in_loop,
                any_prop_name_written,
                allow_const_idx,
                local_names,
                paths,
                plan,
                alloc_tmp,
            );
        }
        _ => {}
    }
}

// =================================================================================================
// Pass 3: Deep Invariant Chain + Constant Index + Pure IEEE-754 Arithmetic Hoisting
// (Runs inside a mutation-free loop — both guarded fast paths and already-mutation-free loops!)
// =================================================================================================

/// Checks if `expr` is a pure JS arithmetic/bitwise expression (containing at least one arithmetic
/// operator) whose leaf operands are only numeric literals or identifiers in `inv_idents`.
/// Collects all referenced identifier operands into `num_operands` so the caller can guard
/// `typeof id === "number"` (making the expression 100% non-throwing even against BigInt/Symbol).
fn is_pure_inv_arith_expr(
    expr: &Expr,
    inv_idents: &HashSet<String>,
    num_operands: &mut BTreeSet<String>,
) -> bool {
    fn walk(
        e: &Expr,
        inv: &HashSet<String>,
        ops: &mut usize,
        operands: &mut BTreeSet<String>,
    ) -> bool {
        match e {
            Expr::Num(_) => true,
            Expr::Ident(id) => {
                if inv.contains(id) {
                    operands.insert(id.clone());
                    true
                } else {
                    false
                }
            }
            Expr::Unary(UnOp::Neg | UnOp::Pos | UnOp::BitNot, inner) => {
                *ops += 1;
                walk(inner, inv, ops, operands)
            }
            Expr::Binary(
                BinOp::Add
                | BinOp::Sub
                | BinOp::Mul
                | BinOp::Div
                | BinOp::Rem
                | BinOp::BitOr
                | BinOp::BitAnd
                | BinOp::BitXor
                | BinOp::Shl
                | BinOp::Shr
                | BinOp::UShr,
                l,
                r,
            ) => {
                *ops += 1;
                walk(l, inv, ops, operands) && walk(r, inv, ops, operands)
            }
            _ => false,
        }
    }
    let mut ops = 0usize;
    let mut local_ops = BTreeSet::new();
    let ok = walk(expr, inv_idents, &mut ops, &mut local_ops) && ops >= 1 && !local_ops.is_empty();
    if ok {
        num_operands.extend(local_ops);
    }
    ok
}

/// Substitutes local variables mapped in `known_inv` inside a pure arithmetic/property expression.
fn subst_known_inv_expr(expr: &Expr, known_inv: &HashMap<String, String>) -> Expr {
    match expr {
        Expr::Ident(id) => Expr::Ident(known_inv.get(id).cloned().unwrap_or_else(|| id.clone())),
        Expr::Num(_) | Expr::Bool(_) | Expr::Str(_) | Expr::Null | Expr::Undefined => expr.clone(),
        Expr::Unary(op, inner) => {
            Expr::Unary(*op, Box::new(subst_known_inv_expr(inner, known_inv)))
        }
        Expr::Binary(op, l, r) => Expr::Binary(
            *op,
            Box::new(subst_known_inv_expr(l, known_inv)),
            Box::new(subst_known_inv_expr(r, known_inv)),
        ),
        _ => expr.clone(),
    }
}

/// State threaded through [`hoist_invariants_in_fast_loop_stmts`] to CSE and hoist:
/// - loop-invariant member chains (`k["value"]`, `c.index`, `c.slots`, `b.x`, `b.y`, `b.zoom`, `d.buf`, `d.len`),
/// - loop-invariant constant integer indices (`t[2]`, `t[3]`, `t[4]`, `$dd_0[0]`),
/// - loop-invariant pure IEEE-754 arithmetic (`-r / b`, `-l / b`, `r + d / b`, `l + c / b`).
struct FastLoopHoister<'a> {
    assigned_in_loop: &'a HashSet<String>,
    any_prop_name_written: &'a HashSet<String>,
    props_written_in_loop: &'a HashSet<(String, String)>,
    call_mutated_objs: &'a HashSet<String>,
    allow_const_idx: bool,
    /// Non-fresh object identifiers that undergo dynamic numeric index writes (`arr[i] = v`).
    /// Hoisting `obj[K]` requires guarding `obj !== wb` for each such base.
    numeric_write_bases: Vec<String>,
    local_names: &'a mut HashSet<String>,
    extra_decls: &'a mut Vec<(String, Option<Expr>)>,
    /// Already proven non-null before the loop (no object guard needed).
    proven_non_null: HashSet<String>,
    /// Already guarded as non-null object by an earlier hoisted step.
    guarded_non_null: HashSet<String>,
    /// Already guarded as `typeof x === "number"`.
    guarded_number: HashSet<String>,
    /// All loop-invariant identifiers (originally invariant OR freshly hoisted temps).
    inv_idents: HashSet<String>,
    /// CSE map from `AccessPath` to hoisted temp name.
    path_to_tmp: BTreeMap<AccessPath, String>,
    /// Reverse map from hoisted temp name back to its `AccessPath`.
    tmp_to_path: HashMap<String, AccessPath>,
    /// CSE map from normalized arithmetic expression string to hoisted temp name.
    arith_to_tmp: BTreeMap<String, String>,
    /// Count of hoisted pre-loop definitions (used to skip unprofitable guards).
    hoisted_count: usize,
    /// Ordered pre-loop guard predicates (evaluated left-to-right alongside `defs`).
    pre_stmts_and_guards: Vec<GuardedPreludeItem>,
    changed: bool,
}

enum GuardedPreludeItem {
    /// Assign `tmp = rhs` unconditionally (base already checked!).
    Assign(String, Expr),
    /// Require `cond` to hold to stay on the guarded fast path.
    Guard(Expr),
}

impl FastLoopHoister<'_> {
    fn is_invariant_ident(&self, id: &str) -> bool {
        self.inv_idents.contains(id)
            || (!self.assigned_in_loop.contains(id) && self.local_names.contains(id))
    }

    fn ensure_obj_guard(&mut self, ident: &str) {
        if self.proven_non_null.contains(ident) || self.guarded_non_null.contains(ident) {
            return;
        }
        self.guarded_non_null.insert(ident.to_owned());
        self.pre_stmts_and_guards
            .push(GuardedPreludeItem::Guard(is_non_null_object_guard(
                &Expr::Ident(ident.to_owned()),
            )));
    }

    fn ensure_number_guard(&mut self, ident: &str) {
        if self.guarded_number.contains(ident) {
            return;
        }
        self.guarded_number.insert(ident.to_owned());
        self.pre_stmts_and_guards
            .push(GuardedPreludeItem::Guard(is_typeof_number_guard(
                &Expr::Ident(ident.to_owned()),
            )));
    }

    fn hoist_path(&mut self, path: &AccessPath) -> Option<String> {
        if let Some(existing) = self.path_to_tmp.get(path) {
            return Some(existing.clone());
        }
        if path.steps.is_empty() {
            return Some(path.root.clone());
        }
        // Build step-by-step so parent prefixes are CSE'd and null-guarded cleanly.
        let mut cur_path = AccessPath {
            root: path.root.clone(),
            steps: Vec::new(),
        };
        let mut cur_ident = path.root.clone();
        for step in &path.steps {
            cur_path.steps.push(step.clone());
            if let Some(existing) = self.path_to_tmp.get(&cur_path) {
                cur_ident = existing.clone();
                continue;
            }
            match step {
                AccessStep::Prop(p) => {
                    if prop_name_written(self.any_prop_name_written, p)
                        || self
                            .props_written_in_loop
                            .contains(&(cur_ident.clone(), p.clone()))
                        || self.call_mutated_objs.contains(&cur_ident)
                    {
                        return None;
                    }
                    self.ensure_obj_guard(&cur_ident);
                }
                AccessStep::Index(_) => {
                    if !self.allow_const_idx
                        || self
                            .any_prop_name_written
                            .contains(DYNAMIC_PROP_WRITE_WILDCARD)
                    {
                        return None;
                    }
                    self.ensure_obj_guard(&cur_ident);
                    for wb in &self.numeric_write_bases {
                        if wb != &cur_ident {
                            self.pre_stmts_and_guards.push(GuardedPreludeItem::Guard(
                                jsast::binary(
                                    BinOp::StrictNe,
                                    Expr::Ident(cur_ident.clone()),
                                    Expr::Ident(wb.clone()),
                                ),
                            ));
                        } else {
                            return None;
                        }
                    }
                }
            }
            let prefix = match step {
                AccessStep::Prop(p) if is_slice_prop(p) => super::props::slice_prop_prefix(p),
                AccessStep::Index(_) => "$hi_",
                AccessStep::Prop(_) => "$hp_",
            };
            let tmp = alloc_fresh_local(self.local_names, self.extra_decls, prefix);
            let rhs = step.apply(Expr::Ident(cur_ident));
            self.pre_stmts_and_guards
                .push(GuardedPreludeItem::Assign(tmp.clone(), rhs));
            self.hoisted_count += 1;
            self.inv_idents.insert(tmp.clone());
            self.path_to_tmp.insert(cur_path.clone(), tmp.clone());
            self.tmp_to_path.insert(tmp.clone(), cur_path.clone());
            cur_ident = tmp;
        }
        Some(cur_ident)
    }

    fn resolve_expr_to_path(
        &self,
        expr: &Expr,
        known_inv: &HashMap<String, String>,
    ) -> Option<AccessPath> {
        if let Expr::Ident(id) = expr {
            let resolved = known_inv.get(id).map(String::as_str).unwrap_or(id.as_str());
            if let Some(p) = self.tmp_to_path.get(resolved) {
                return Some(p.clone());
            }
            if self.is_invariant_ident(resolved) {
                return Some(AccessPath {
                    root: resolved.to_owned(),
                    steps: Vec::new(),
                });
            }
            return None;
        }
        if let Some((base, prop)) = static_prop_access(expr) {
            if !(is_hoistable_field_prop(prop) || is_slice_prop(prop))
                || prop_name_written(self.any_prop_name_written, prop)
            {
                return None;
            }
            // Don't hoist reads off global namespaces (`Math`, `__rt`, `Map`, `Object`, etc.).
            if let Expr::Ident(b) = base {
                if matches!(
                    b.as_str(),
                    "__rt"
                        | "Math"
                        | "BigInt"
                        | "Object"
                        | "Array"
                        | "ArrayBuffer"
                        | "String"
                        | "Number"
                        | "Reflect"
                        | "Map"
                        | "Set"
                ) {
                    return None;
                }
            }
            let mut parent = self.resolve_expr_to_path(base, known_inv)?;
            if parent.steps.len() >= 4 {
                return None;
            }
            parent.steps.push(AccessStep::Prop(prop.to_owned()));
            return Some(parent);
        }
        if self.allow_const_idx {
            if let Some((base, idx)) = const_index_access(expr) {
                if self
                    .any_prop_name_written
                    .contains(DYNAMIC_PROP_WRITE_WILDCARD)
                {
                    return None;
                }
                let mut parent = self.resolve_expr_to_path(base, known_inv)?;
                if parent.steps.len() >= 4 {
                    return None;
                }
                parent.steps.push(AccessStep::Index(idx));
                return Some(parent);
            }
        }
        None
    }

    fn hoist_arith_expr(
        &mut self,
        expr: &Expr,
        known_inv: &HashMap<String, String>,
    ) -> Option<String> {
        let subst = subst_known_inv_expr(expr, known_inv);
        let mut operands = BTreeSet::new();
        if !is_pure_inv_arith_expr(&subst, &self.inv_idents, &mut operands) {
            return None;
        }
        let key = jsast::expr_to_string(&subst);
        if let Some(existing) = self.arith_to_tmp.get(&key) {
            return Some(existing.clone());
        }
        for op_id in &operands {
            self.ensure_number_guard(op_id);
        }
        let tmp = alloc_fresh_local(self.local_names, self.extra_decls, "$hm_");
        self.pre_stmts_and_guards
            .push(GuardedPreludeItem::Assign(tmp.clone(), subst));
        self.hoisted_count += 1;
        self.inv_idents.insert(tmp.clone());
        self.guarded_number.insert(tmp.clone());
        self.arith_to_tmp.insert(key, tmp.clone());
        Some(tmp)
    }

    fn rewrite_subexpr(&mut self, expr: &mut Expr, known_inv: &HashMap<String, String>) {
        // First try hoisting a rooted access path (`k["value"]`, `c.slots`, `t[2]`, `b.x`, `d.buf`, `d.len`).
        if matches!(expr, Expr::Member(..) | Expr::Index(..)) {
            if let Some(path) = self.resolve_expr_to_path(expr, known_inv) {
                if !path.steps.is_empty() {
                    if let Some(tmp) = self.hoist_path(&path) {
                        *expr = Expr::Ident(tmp);
                        self.changed = true;
                        return;
                    }
                }
            }
        }
        // Next try hoisting a pure loop-invariant arithmetic expression (`-r / b`, `r + d / b`).
        if matches!(expr, Expr::Unary(..) | Expr::Binary(..)) {
            if let Some(tmp) = self.hoist_arith_expr(expr, known_inv) {
                *expr = Expr::Ident(tmp);
                self.changed = true;
                return;
            }
        }
        match expr {
            Expr::Arrow(..) => {}
            Expr::Assign(lhs, rhs) | Expr::CompoundAssign(_, lhs, rhs) => {
                match lhs {
                    AssignTarget::Ident(_) => {}
                    AssignTarget::Member { object, .. } => self.rewrite_subexpr(object, known_inv),
                    AssignTarget::Index(object, key) => {
                        self.rewrite_subexpr(object, known_inv);
                        self.rewrite_subexpr(key, known_inv);
                    }
                }
                self.rewrite_subexpr(rhs, known_inv);
            }
            Expr::Member(obj, _) => self.rewrite_subexpr(obj, known_inv),
            Expr::Index(obj, key) => {
                self.rewrite_subexpr(obj, known_inv);
                self.rewrite_subexpr(key, known_inv);
            }
            Expr::Unary(_, inner) => self.rewrite_subexpr(inner, known_inv),
            Expr::Binary(_, l, r) => {
                self.rewrite_subexpr(l, known_inv);
                self.rewrite_subexpr(r, known_inv);
            }
            Expr::Cond(c, t, e) => {
                self.rewrite_subexpr(c, known_inv);
                self.rewrite_subexpr(t, known_inv);
                self.rewrite_subexpr(e, known_inv);
            }
            Expr::Call(callee, args) => {
                // Keep method receivers intact (e.g. `$gm_0.get(arg)`).
                if let Expr::Member(recv, _) = callee.as_mut() {
                    self.rewrite_subexpr(recv, known_inv);
                } else {
                    self.rewrite_subexpr(callee, known_inv);
                }
                for a in args {
                    self.rewrite_subexpr(a.expr_mut(), known_inv);
                }
            }
            Expr::Array(elems) => {
                for e in elems {
                    self.rewrite_subexpr(e.expr_mut(), known_inv);
                }
            }
            Expr::Object(entries) => {
                for (_, v) in entries {
                    self.rewrite_subexpr(v, known_inv);
                }
            }
            Expr::Seq(items) => {
                for item in items {
                    self.rewrite_subexpr(item, known_inv);
                }
            }
            Expr::Ident(_)
            | Expr::Num(_)
            | Expr::BigInt(_)
            | Expr::Str(_)
            | Expr::Bool(_)
            | Expr::Null
            | Expr::Undefined
            | Expr::New(..)
            | Expr::Raw(_) => {}
        }
    }

    fn rewrite_expr_stmt(&mut self, expr: &mut Expr, known_inv: &mut HashMap<String, String>) {
        match expr {
            Expr::Seq(items) => {
                for item in items {
                    self.rewrite_expr_stmt(item, known_inv);
                }
            }
            Expr::Assign(lhs, rhs) => {
                self.rewrite_subexpr(rhs, known_inv);
                if let AssignTarget::Ident(dst) = lhs {
                    let dst_name = dst.clone();
                    known_inv.remove(&dst_name);
                    if let Expr::Ident(src) = rhs.as_ref() {
                        if self.is_invariant_ident(src) && src != &dst_name {
                            known_inv.insert(dst_name, src.clone());
                        } else if let Some(mapped) = known_inv.get(src).cloned() {
                            if mapped != dst_name {
                                known_inv.insert(dst_name, mapped);
                            }
                        }
                    }
                } else {
                    match lhs {
                        AssignTarget::Ident(_) => unreachable!(),
                        AssignTarget::Member { object, .. } => {
                            self.rewrite_subexpr(object, known_inv);
                        }
                        AssignTarget::Index(object, key) => {
                            self.rewrite_subexpr(object, known_inv);
                            self.rewrite_subexpr(key, known_inv);
                        }
                    }
                    let mut w = HashSet::new();
                    collect_written_idents_expr(expr, &mut w);
                    for id in w {
                        known_inv.remove(&id);
                    }
                }
            }
            other => {
                self.rewrite_subexpr(other, known_inv);
                let mut w = HashSet::new();
                collect_written_idents_expr(other, &mut w);
                for id in w {
                    known_inv.remove(&id);
                }
            }
        }
    }

    fn rewrite_stmts(&mut self, stmts: &mut [Stmt], known_inv: &mut HashMap<String, String>) {
        for stmt in stmts.iter_mut() {
            match stmt {
                Stmt::ExprStmt(e) => self.rewrite_expr_stmt(e, known_inv),
                Stmt::If(c, a, b) => {
                    self.rewrite_subexpr(c, known_inv);
                    let mut cw = HashSet::new();
                    collect_written_idents_expr(c, &mut cw);
                    for w in cw {
                        known_inv.remove(&w);
                    }
                    let mut a_inv = known_inv.clone();
                    if !stmts_definitely_diverge(a) {
                        self.rewrite_stmts(a, &mut a_inv);
                    }
                    if let Some(eb) = b {
                        let mut b_inv = known_inv.clone();
                        if !stmts_definitely_diverge(eb) {
                            self.rewrite_stmts(eb, &mut b_inv);
                        }
                    }
                    let mut w = HashSet::new();
                    collect_written_idents_stmts_with(a, &mut w, WriteScanMode::NON_DIVERGING);
                    if let Some(eb) = b {
                        collect_written_idents_stmts_with(eb, &mut w, WriteScanMode::NON_DIVERGING);
                    }
                    for id in w {
                        known_inv.remove(&id);
                    }
                }
                Stmt::Block(b) => self.rewrite_stmts(b, known_inv),
                Stmt::Throw(e) | Stmt::Return(Some(e)) => {
                    self.rewrite_subexpr(e, known_inv);
                    known_inv.clear();
                }
                other => {
                    let mut w = HashSet::new();
                    collect_written_idents_stmts_with(
                        std::slice::from_ref(other),
                        &mut w,
                        WriteScanMode::ALL,
                    );
                    for id in w {
                        known_inv.remove(&id);
                    }
                }
            }
        }
    }
}

/// Builds a single short-circuiting boolean expression from ordered [`GuardedPreludeItem`]s:
/// `Assign(t, rhs)` becomes `((t = rhs), true)` only when needed, or folded into `(t = rhs, next_guard)`!
/// Because JS evaluates `&&` left-to-right, any `Guard(cond)` protects every subsequent `Assign`!
fn build_guarded_condition(
    initial_guards: Vec<Expr>,
    items: &[GuardedPreludeItem],
) -> (Expr, Vec<Stmt>) {
    // Split trailing assigns that come AFTER the last `Guard` into the `then` body prelude
    // so they are clean statements rather than comma expressions inside `if (...)`.
    let last_guard_idx = items
        .iter()
        .rposition(|it| matches!(it, GuardedPreludeItem::Guard(_)));
    let (in_cond, in_then) = match last_guard_idx {
        Some(idx) => (&items[..=idx], &items[idx + 1..]),
        None => (&items[..0], items),
    };

    let mut cond_terms: Vec<Expr> = initial_guards;
    let mut pending_assigns: Vec<Expr> = Vec::new();
    for item in in_cond {
        match item {
            GuardedPreludeItem::Assign(tmp, rhs) => {
                pending_assigns.push(jsast::assign(AssignTarget::ident(tmp), rhs.clone()));
            }
            GuardedPreludeItem::Guard(g) => {
                if pending_assigns.is_empty() {
                    cond_terms.push(g.clone());
                } else {
                    let mut seq = std::mem::take(&mut pending_assigns);
                    seq.push(g.clone());
                    cond_terms.push(Expr::Seq(seq));
                }
            }
        }
    }
    let combined_cond = cond_terms
        .into_iter()
        .reduce(|acc, term| jsast::binary(BinOp::And, acc, term))
        .unwrap_or(Expr::Bool(true));

    let then_prelude: Vec<Stmt> = in_then
        .iter()
        .filter_map(|item| match item {
            GuardedPreludeItem::Assign(tmp, rhs) => {
                Some(jsast::assign_stmt(AssignTarget::ident(tmp), rhs.clone()))
            }
            GuardedPreludeItem::Guard(_) => None,
        })
        .collect();

    (combined_cond, then_prelude)
}

/// Rewrites all occurrences of identifier `from` to `to` in `stmt` (excluding nested functions
/// and arrows).
fn replace_ident_in_stmt(stmt: &mut Stmt, from: &str, to: &str) {
    struct Renamer<'a> {
        from: &'a str,
        to: &'a str,
    }
    impl VisitMut for Renamer<'_> {
        fn visit_stmt_mut(&mut self, stmt: &mut Stmt) {
            if !matches!(stmt, Stmt::FunctionDecl { .. }) {
                jsast::walk_stmt_mut(self, stmt);
            }
        }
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
    Renamer { from, to }.visit_stmt_mut(stmt);
}

/// Collects non-fresh base identifiers written via numeric index (`obj[idx] = val`) in `loop_stmt`,
/// resolving straight-line local aliases (`i = $hb_0; i[n] = g` -> `$hb_0`), and returning `None`
/// if any non-fresh numeric index write has an opaque or multi-base target (fail closed!).
fn collect_non_fresh_numeric_write_bases(
    loop_stmt: &Stmt,
    loop_fresh_bufs: &HashSet<String>,
    assigned_in_loop: &HashSet<String>,
) -> Option<Vec<String>> {
    struct Collector<'a> {
        loop_fresh_bufs: &'a HashSet<String>,
        assigned_in_loop: &'a HashSet<String>,
        bases: BTreeSet<String>,
        opaque: bool,
    }
    impl Collector<'_> {
        fn record_alias(&self, dst: &str, rhs: &Expr, aliases: &mut HashMap<String, String>) {
            aliases.remove(dst);
            if let Expr::Ident(src) = rhs {
                if !self.assigned_in_loop.contains(src) {
                    aliases.insert(dst.to_owned(), src.clone());
                } else if let Some(mapped) = aliases.get(src).cloned() {
                    aliases.insert(dst.to_owned(), mapped);
                }
            }
        }
        fn invalidate_written(&self, stmts: &[Stmt], aliases: &mut HashMap<String, String>) {
            let mut w = HashSet::new();
            collect_written_idents_stmts_with(stmts, &mut w, WriteScanMode::ALL);
            for id in w {
                aliases.remove(&id);
            }
        }
        fn scan_stmts(&mut self, stmts: &[Stmt], aliases: &mut HashMap<String, String>) {
            for stmt in stmts {
                if self.opaque {
                    return;
                }
                match stmt {
                    Stmt::FunctionDecl { .. }
                    | Stmt::Import { .. }
                    | Stmt::Comment(_)
                    | Stmt::Loc(_)
                    | Stmt::Return(None)
                    | Stmt::Continue(_)
                    | Stmt::Break(_) => {}
                    Stmt::ExprStmt(e) => self.scan_expr(e, aliases),
                    Stmt::Const(dst, rhs) | Stmt::Let(dst, Some(rhs)) => {
                        self.scan_expr(rhs, aliases);
                        self.record_alias(dst, rhs, aliases);
                    }
                    Stmt::Let(dst, None) => {
                        aliases.remove(dst);
                    }
                    Stmt::Lets(decls) => {
                        for (dst, init) in decls {
                            if let Some(rhs) = init {
                                self.scan_expr(rhs, aliases);
                                self.record_alias(dst, rhs, aliases);
                            } else {
                                aliases.remove(dst);
                            }
                        }
                    }
                    Stmt::If(c, a, b) => {
                        self.scan_expr(c, aliases);
                        let mut a_al = aliases.clone();
                        self.scan_stmts(a, &mut a_al);
                        if let Some(eb) = b {
                            let mut b_al = aliases.clone();
                            self.scan_stmts(eb, &mut b_al);
                        }
                        self.invalidate_written(a, aliases);
                        if let Some(eb) = b {
                            self.invalidate_written(eb, aliases);
                        }
                    }
                    Stmt::Block(b) => self.scan_stmts(b, aliases),
                    Stmt::Labeled(_, inner) => {
                        self.scan_stmts(std::slice::from_ref(inner.as_ref()), aliases);
                    }
                    Stmt::Switch(disc, cases) => {
                        self.scan_expr(disc, aliases);
                        // Invalidate idents written anywhere in the switch BEFORE scanning each
                        // case so fallthrough between cases cannot inherit stale pre-switch aliases.
                        for case in cases {
                            self.invalidate_written(case.body(), aliases);
                        }
                        for case in cases {
                            for ce in case.tests() {
                                let mut c_al = aliases.clone();
                                self.scan_expr(ce, &mut c_al);
                            }
                            let mut b_al = aliases.clone();
                            self.scan_stmts(case.body(), &mut b_al);
                        }
                    }
                    Stmt::While(cond, body) => {
                        // Loop back-edges may overwrite loop-modified locals before subsequent
                        // iterations, so drop their aliases before scanning condition and body.
                        self.invalidate_written(std::slice::from_ref(stmt), aliases);
                        let mut loop_al = aliases.clone();
                        self.scan_expr(cond, &mut loop_al);
                        self.scan_stmts(body, &mut loop_al);
                    }
                    Stmt::LoopForever(body) => {
                        self.invalidate_written(std::slice::from_ref(stmt), aliases);
                        let mut loop_al = aliases.clone();
                        self.scan_stmts(body, &mut loop_al);
                    }
                    Stmt::TryCatch {
                        body,
                        binding,
                        handler,
                    } => {
                        let mut body_al = aliases.clone();
                        self.scan_stmts(body, &mut body_al);
                        self.invalidate_written(body, aliases);
                        aliases.remove(binding);
                        let mut handler_al = aliases.clone();
                        self.scan_stmts(handler, &mut handler_al);
                        self.invalidate_written(handler, aliases);
                    }
                    Stmt::Throw(e) | Stmt::Return(Some(e)) => self.scan_expr(e, aliases),
                }
            }
        }
        fn scan_expr(&mut self, expr: &Expr, aliases: &mut HashMap<String, String>) {
            if self.opaque {
                return;
            }
            match expr {
                Expr::Num(_)
                | Expr::BigInt(_)
                | Expr::Str(_)
                | Expr::Bool(_)
                | Expr::Undefined
                | Expr::Null
                | Expr::Ident(_)
                | Expr::Arrow(..) => {}
                Expr::Raw(_) => {
                    self.opaque = true;
                }
                Expr::Seq(items) => {
                    for it in items {
                        self.scan_expr(it, aliases);
                    }
                }
                Expr::Assign(lhs, rhs) | Expr::CompoundAssign(_, lhs, rhs) => {
                    let is_plain = matches!(expr, Expr::Assign(..));
                    self.scan_expr(rhs, aliases);
                    match lhs {
                        AssignTarget::Ident(dst) => {
                            if is_plain {
                                self.record_alias(dst, rhs, aliases);
                            } else {
                                aliases.remove(dst);
                            }
                        }
                        AssignTarget::Member { object, .. } => self.scan_expr(object, aliases),
                        AssignTarget::Index(obj, key) => {
                            self.scan_expr(obj, aliases);
                            self.scan_expr(key, aliases);
                            let is_non_index_str = matches!(
                                key.as_ref(),
                                Expr::Str(s) if s.parse::<u32>().is_err()
                            );
                            if !is_non_index_str {
                                if let Some((Expr::Ident(v), "buf")) = static_prop_access(obj) {
                                    if self.loop_fresh_bufs.contains(v) {
                                        return;
                                    }
                                }
                                if let Expr::Ident(id) = obj.as_ref() {
                                    if !self.assigned_in_loop.contains(id) {
                                        self.bases.insert(id.clone());
                                    } else if let Some(inv_base) = aliases.get(id) {
                                        self.bases.insert(inv_base.clone());
                                    } else {
                                        self.opaque = true;
                                    }
                                } else {
                                    self.opaque = true;
                                }
                            }
                        }
                    }
                }
                Expr::Binary(_, l, r) | Expr::Index(l, r) => {
                    self.scan_expr(l, aliases);
                    self.scan_expr(r, aliases);
                }
                Expr::Unary(_, e) | Expr::Member(e, _) => self.scan_expr(e, aliases),
                Expr::Cond(c, t, e) => {
                    self.scan_expr(c, aliases);
                    self.scan_expr(t, aliases);
                    self.scan_expr(e, aliases);
                }
                Expr::Call(c, args) | Expr::New(c, args) => {
                    self.scan_expr(c, aliases);
                    for a in args {
                        self.scan_expr(a.expr(), aliases);
                    }
                }
                Expr::Array(elems) => {
                    for e in elems {
                        self.scan_expr(e.expr(), aliases);
                    }
                }
                Expr::Object(entries) => {
                    for (_, v) in entries {
                        self.scan_expr(v, aliases);
                    }
                }
            }
        }
    }
    let lp = loop_stmt.as_loop()?;
    let mut c = Collector {
        loop_fresh_bufs,
        assigned_in_loop,
        bases: BTreeSet::new(),
        opaque: false,
    };
    let mut aliases = HashMap::new();
    if let Some(cond) = lp.cond {
        c.scan_expr(cond, &mut aliases);
    }
    c.scan_stmts(lp.body, &mut aliases);
    if c.opaque || c.bases.len() > 2 {
        None
    } else {
        Some(c.bases.into_iter().collect())
    }
}

/// Checks whether a loop contains any `try` / `catch` or nested loop.
fn loop_has_try_or_nested(loop_stmt: &Stmt) -> bool {
    struct Scan {
        depth: usize,
    }
    impl TryVisit for Scan {
        type Break = ();
        fn visit_stmt(&mut self, stmt: &Stmt) -> ControlFlow<()> {
            match stmt {
                Stmt::TryCatch { .. } => ControlFlow::Break(()),
                Stmt::While(_, b) | Stmt::LoopForever(b) => {
                    if self.depth > 0 {
                        return ControlFlow::Break(());
                    }
                    self.depth += 1;
                    let r = self.visit_stmts(b);
                    self.depth -= 1;
                    r
                }
                Stmt::FunctionDecl { .. } => ControlFlow::Continue(()),
                _ => jsast::try_walk_stmt(self, stmt),
            }
        }
    }
    Scan { depth: 0 }.visit_stmt(loop_stmt).is_break()
}

/// Entry point called from `hoist_loop_props` for leaf loops that are blocked by either:
/// 1. A loop-invariant `tail_place_dynamic_untracked` + vtable PIC virtual fallback (`$bb` / `$ba`), OR
/// 2. Loop-invariant native `Map.prototype.get` / `Set.prototype.has` lookups (`$cN`).
///
/// Returns `true` if `stmts[loop_idx]` was replaced with `if (<guards>) { <hoisted_fast_loop> } else { <orig_loop> }`.
pub(super) fn try_hoist_guarded_loop(
    stmts: &mut [Stmt],
    loop_idx: usize,
    scanned: &ScannedLoop,
    cx: &mut HoistPropsCx<'_>,
    state: &LicmState,
) -> bool {
    if !scanned.analysis.has_mutating_call || scanned.flags.has_nested_loop() {
        return false;
    }
    let orig_loop = &stmts[loop_idx];
    let Some(lp) = orig_loop.as_loop() else {
        return false;
    };
    if count_stmts(lp.body) > MAX_GUARDED_LOOP_STMTS || loop_has_try_or_nested(orig_loop) {
        return false;
    }
    let entry_guard = lp.cond.filter(|c| !expr_has_side_effect(c)).cloned();

    // Try Guarded Pass 1: `tail_place_dynamic_untracked` + vtable PIC specialization.
    if try_specialize_dyn_pic_loop(stmts, loop_idx, scanned, cx, state, entry_guard.as_ref()) {
        return true;
    }

    // Try Guarded Pass 2: `Map.prototype.get` / `Set.prototype.has` specialization.
    try_specialize_map_get_loop(stmts, loop_idx, scanned, cx, state, entry_guard.as_ref())
}

/// Zero-clone read-only probe matching the exact 6-statement dyn-PIC pattern of
/// [`find_dyn_pic_in_stmts`] across `If`/`Block` nesting.
fn has_dyn_pic_candidate_in_stmts(
    stmts: &[Stmt],
    assigned_in_loop: &HashSet<String>,
    any_prop_name_written: &HashSet<String>,
    local_names: &HashSet<String>,
) -> bool {
    if stmts.len() >= 6 {
        for idx in 0..=stmts.len() - 6 {
            let Some((fat_var, fat_rhs)) = match_simple_ident_assign(&stmts[idx]) else {
                continue;
            };
            let Some((Expr::Ident(obj), field)) = static_prop_access(fat_rhs) else {
                continue;
            };
            if assigned_in_loop.contains(obj)
                || !is_hoistable_field_prop(field)
                || prop_name_written(any_prop_name_written, field)
            {
                continue;
            }
            let Some((ptr_var, ptr_rhs)) = match_simple_ident_assign(&stmts[idx + 1]) else {
                continue;
            };
            if ptr_var == fat_var
                || !matches!(
                    static_prop_access(ptr_rhs),
                    Some((Expr::Ident(o), p)) if o == fat_var && p == PTR
                )
            {
                continue;
            }
            let Some((rec_var, rec_rhs)) = match_simple_ident_assign(&stmts[idx + 2]) else {
                continue;
            };
            if rec_var == fat_var || !is_slot_unwrap_cond(rec_rhs, ptr_var) {
                continue;
            }
            let Some((data_var, data_rhs)) = match_simple_ident_assign(&stmts[idx + 3]) else {
                continue;
            };
            if data_var == fat_var || match_dyn_tail_value_unwrap(data_rhs, rec_var).is_none() {
                continue;
            }
            let Some((meta_var, meta_rhs)) = match_simple_ident_assign(&stmts[idx + 4]) else {
                continue;
            };
            if meta_var == data_var
                || !matches!(
                    static_prop_access(meta_rhs),
                    Some((Expr::Ident(o), p)) if o == fat_var && p == META
                )
            {
                continue;
            }
            let Stmt::If(cond, _, Some(else_body)) = &stmts[idx + 5] else {
                continue;
            };
            let vtable_ident = match cond {
                Expr::Binary(BinOp::StrictEq, l, r) => match (l.as_ref(), r.as_ref()) {
                    (Expr::Ident(m), Expr::Ident(vt))
                        if m == meta_var && !local_names.contains(vt) =>
                    {
                        vt.as_str()
                    }
                    (Expr::Ident(vt), Expr::Ident(m))
                        if m == meta_var && !local_names.contains(vt) =>
                    {
                        vt.as_str()
                    }
                    _ => continue,
                },
                _ => continue,
            };
            if assigned_in_loop.contains(vtable_ident)
                || !is_vtable_virtual_dispatch_else(else_body, meta_var, data_var)
                || prop_name_written(any_prop_name_written, PTR)
                || prop_name_written(any_prop_name_written, META)
                || prop_name_written(any_prop_name_written, BUF)
                || prop_name_written(any_prop_name_written, OFF)
                || extract_dyn_tail_field_name(data_rhs)
                    .is_some_and(|p| prop_name_written(any_prop_name_written, p))
            {
                continue;
            }
            return true;
        }
    }
    for stmt in stmts {
        match stmt {
            Stmt::If(_, a, b) => {
                if has_dyn_pic_candidate_in_stmts(
                    a,
                    assigned_in_loop,
                    any_prop_name_written,
                    local_names,
                ) || b.as_deref().is_some_and(|eb| {
                    has_dyn_pic_candidate_in_stmts(
                        eb,
                        assigned_in_loop,
                        any_prop_name_written,
                        local_names,
                    )
                }) {
                    return true;
                }
            }
            Stmt::Block(b)
                if has_dyn_pic_candidate_in_stmts(
                    b,
                    assigned_in_loop,
                    any_prop_name_written,
                    local_names,
                ) =>
            {
                return true;
            }
            _ => {}
        }
    }
    false
}

/// Zero-alloc read-only probe checking whether a loop body contains any 1-arg `.get(arg)` (when
/// `Map` is unshadowed) or `.has(arg)` (when `Set` is unshadowed) call reachable by
/// [`collect_and_rewrite_map_calls_stmts`].
fn loop_has_map_get_or_set_has_call(loop_stmt: &Stmt, local_names: &HashSet<String>) -> bool {
    let allow_map = !local_names.contains("Map");
    let allow_set = !local_names.contains("Set");
    if !allow_map && !allow_set {
        return false;
    }
    let Some(lp) = loop_stmt.as_loop() else {
        return false;
    };
    struct Probe {
        allow_map: bool,
        allow_set: bool,
    }
    impl TryVisit for Probe {
        type Break = ();
        fn visit_stmt(&mut self, stmt: &Stmt) -> ControlFlow<()> {
            match stmt {
                Stmt::ExprStmt(e) => self.visit_expr(e),
                Stmt::If(c, a, b) => {
                    self.visit_expr(c)?;
                    self.visit_stmts(a)?;
                    if let Some(eb) = b {
                        self.visit_stmts(eb)?;
                    }
                    ControlFlow::Continue(())
                }
                Stmt::Block(b) => self.visit_stmts(b),
                _ => ControlFlow::Continue(()),
            }
        }
        fn visit_expr(&mut self, expr: &Expr) -> ControlFlow<()> {
            match expr {
                Expr::Arrow(..) => ControlFlow::Continue(()),
                Expr::Call(callee, args) => {
                    if args.len() == 1 && args[0].as_value().is_some() {
                        if let Expr::Member(_, prop) = callee.as_ref() {
                            if (self.allow_map && prop == "get")
                                || (self.allow_set && prop == "has")
                            {
                                return ControlFlow::Break(());
                            }
                        }
                    }
                    self.visit_expr(callee)?;
                    for a in args {
                        self.visit_expr(a.expr())?;
                    }
                    ControlFlow::Continue(())
                }
                _ => jsast::try_walk_expr(self, expr),
            }
        }
    }
    Probe {
        allow_map,
        allow_set,
    }
    .visit_stmts(lp.body)
    .is_break()
}

fn try_specialize_dyn_pic_loop(
    stmts: &mut [Stmt],
    loop_idx: usize,
    scanned: &ScannedLoop,
    cx: &mut HoistPropsCx<'_>,
    state: &LicmState,
    entry_guard: Option<&Expr>,
) -> bool {
    let Some(lp) = stmts[loop_idx].as_loop() else {
        return false;
    };
    if !has_dyn_pic_candidate_in_stmts(
        lp.body,
        &scanned.analysis.assigned_in_loop,
        &scanned.analysis.any_prop_name_written,
        cx.local_names,
    ) {
        return false;
    }
    let mut fast_loop = stmts[loop_idx].clone();
    let placeholder_data = "$dd_probe";
    let Some(fast_lp) = fast_loop.as_loop_mut() else {
        return false;
    };
    let Some(matched) = rewrite_dyn_pic_in_stmts(
        fast_lp.body,
        &scanned.analysis.assigned_in_loop,
        &scanned.analysis.any_prop_name_written,
        cx.local_names,
        placeholder_data,
    ) else {
        return false;
    };
    let inner_tmp = match_dyn_tail_value_unwrap(&matched.data_rhs, &matched.rec_var).flatten();
    // Verify the eliminated scratch variables (`fat_var`, `ptr_var`, `rec_var`, `meta_var`, and
    // optional `inner_tmp`) are not read live-in inside `matched.then_body`.
    let mut scratch_vars: HashSet<&str> = HashSet::new();
    for v in [
        matched.fat_var.as_str(),
        matched.ptr_var.as_str(),
        matched.rec_var.as_str(),
        matched.meta_var.as_str(),
    ] {
        if v != matched.data_var {
            scratch_vars.insert(v);
        }
    }
    if let Some(it) = inner_tmp.as_deref() {
        if it != matched.data_var {
            scratch_vars.insert(it);
        }
    }
    if !scratch_vars.is_empty()
        && stmts_read_any_ident_before_write(&matched.then_body, &scratch_vars)
    {
        return false;
    }
    // Check that the fast-path loop now has ZERO mutating calls!
    let empty_maps = HashSet::new();
    if loop_has_other_mutating_call(
        &fast_loop,
        cx.local_names,
        cx.readonly_callees,
        &scanned.analysis.loop_fresh_objs,
        &scanned.analysis.loop_fresh_bufs,
        &empty_maps,
    ) {
        return false;
    }

    // Allocate real hoisted locals for the dyn fat-pointer deref.
    let df_tmp = alloc_fresh_local(cx.local_names, cx.extra_decls, "$df_");
    let dp_tmp = alloc_fresh_local(cx.local_names, cx.extra_decls, "$dp_");
    let dr_tmp = alloc_fresh_local(cx.local_names, cx.extra_decls, "$dr_");
    let dd_tmp = alloc_fresh_local(cx.local_names, cx.extra_decls, "$dd_");
    let dv_tmp = inner_tmp
        .as_ref()
        .map(|_| alloc_fresh_local(cx.local_names, cx.extra_decls, "$dv_"));

    // Replace `placeholder_data` with `dd_tmp` inside `fast_loop`.
    replace_ident_in_stmt(&mut fast_loop, placeholder_data, &dd_tmp);

    // Build pre-loop guards & deref prelude for `obj.field` -> `dd_tmp`.
    let mut initial_guards = Vec::new();
    if let Some(eg) = entry_guard {
        initial_guards.push(eg.clone());
    }
    let mut prelude_items: Vec<GuardedPreludeItem> = Vec::new();
    if !state.non_null.contains(&matched.obj) {
        prelude_items.push(GuardedPreludeItem::Guard(is_non_null_object_guard(
            &Expr::Ident(matched.obj.clone()),
        )));
    }
    prelude_items.push(GuardedPreludeItem::Assign(
        df_tmp.clone(),
        Expr::Member(
            Box::new(Expr::Ident(matched.obj.clone())),
            matched.field.clone(),
        ),
    ));
    prelude_items.push(GuardedPreludeItem::Guard(is_non_null_object_guard(
        &Expr::Ident(df_tmp.clone()),
    )));
    prelude_items.push(GuardedPreludeItem::Guard(jsast::binary(
        BinOp::StrictEq,
        Expr::Member(Box::new(Expr::Ident(df_tmp.clone())), META.to_owned()),
        Expr::Ident(matched.vtable_ident.clone()),
    )));
    // Once `$m === $vt` holds, compute `$dp`, guard `$dp.$b` non-null if `$dp` is a slot object,
    // and compute `$dr` and `$dd` without any possibility of throwing on an untaken branch.
    prelude_items.push(GuardedPreludeItem::Assign(
        dp_tmp.clone(),
        Expr::Member(Box::new(Expr::Ident(df_tmp)), PTR.to_owned()),
    ));
    let dp_is_obj = is_non_null_object_guard(&Expr::Ident(dp_tmp.clone()));
    let dp_buf_ok = is_non_null_object_guard(&jsast::member(Expr::Ident(dp_tmp.clone()), BUF));
    prelude_items.push(GuardedPreludeItem::Guard(jsast::binary(
        BinOp::Or,
        jsast::unary(UnOp::Not, dp_is_obj.clone()),
        dp_buf_ok,
    )));
    prelude_items.push(GuardedPreludeItem::Assign(
        dr_tmp.clone(),
        jsast::cond(
            dp_is_obj,
            jsast::index(
                jsast::member(Expr::Ident(dp_tmp.clone()), BUF),
                jsast::member(Expr::Ident(dp_tmp.clone()), OFF),
            ),
            Expr::Ident(dp_tmp),
        ),
    ));
    let mut cloned_data_rhs = matched.data_rhs;
    rewrite_cloned_data_rhs(
        &mut cloned_data_rhs,
        &matched.rec_var,
        &dr_tmp,
        inner_tmp.as_deref(),
        dv_tmp.as_deref(),
    );
    prelude_items.push(GuardedPreludeItem::Assign(dd_tmp.clone(), cloned_data_rhs));

    // Pass A: hoist invariant named properties (`o.buf`, `o.len`, `p.buf`, `p.len`, `c.v`) first
    // so straight-line numeric write targets like `i = o.buf; i[n] = g` resolve to `$hb_0`!
    let mut fast_assigned = HashSet::new();
    if let Some(lp) = fast_loop.as_loop() {
        if let Some(c) = lp.cond {
            collect_written_idents_expr(c, &mut fast_assigned);
        }
        collect_written_idents_stmts_with(
            lp.body,
            &mut fast_assigned,
            WriteScanMode::NON_DIVERGING,
        );
    }
    let mut inv_idents: HashSet<String> = HashSet::from([dd_tmp.clone()]);
    for id in cx.local_names.iter() {
        if !fast_assigned.contains(id) {
            inv_idents.insert(id.clone());
        }
    }

    let mut hoister = FastLoopHoister {
        assigned_in_loop: &fast_assigned,
        any_prop_name_written: &scanned.analysis.any_prop_name_written,
        props_written_in_loop: &scanned.analysis.props_written_in_loop,
        call_mutated_objs: &scanned.analysis.call_mutated_objs,
        allow_const_idx: false,
        numeric_write_bases: Vec::new(),
        local_names: cx.local_names,
        extra_decls: cx.extra_decls,
        proven_non_null: state.non_null.clone(),
        guarded_non_null: HashSet::new(),
        guarded_number: HashSet::new(),
        inv_idents,
        path_to_tmp: BTreeMap::new(),
        tmp_to_path: HashMap::new(),
        arith_to_tmp: BTreeMap::new(),
        hoisted_count: 0,
        pre_stmts_and_guards: prelude_items,
        changed: false,
    };
    if let Some(lp) = fast_loop.as_loop_mut() {
        let mut known_inv = HashMap::new();
        hoister.rewrite_stmts(lp.body, &mut known_inv);
    }

    // Pass B: now that `o.buf` etc. are hoisted to invariant temps, resolve numeric-index write
    // bases and hoist constant integer indices (`$dd_0[0]`) + newly-exposed `.buf`/`.len` + pure math!
    let numeric_bases_opt = collect_non_fresh_numeric_write_bases(
        &fast_loop,
        &scanned.analysis.loop_fresh_bufs,
        &fast_assigned,
    );
    if let Some(numeric_bases) = numeric_bases_opt {
        hoister.allow_const_idx = true;
        hoister.numeric_write_bases = numeric_bases;
        if let Some(lp) = fast_loop.as_loop_mut() {
            let mut known_inv = HashMap::new();
            hoister.rewrite_stmts(lp.body, &mut known_inv);
        }
    }
    let (guard_cond, mut then_body) =
        build_guarded_condition(initial_guards, &hoister.pre_stmts_and_guards);
    then_body.push(fast_loop);
    let orig_loop = std::mem::replace(&mut stmts[loop_idx], Stmt::Block(Vec::new()));
    stmts[loop_idx] = Stmt::If(guard_cond, then_body, Some(vec![orig_loop]));
    cx.changed = true;
    true
}

fn try_specialize_map_get_loop(
    stmts: &mut [Stmt],
    loop_idx: usize,
    scanned: &ScannedLoop,
    cx: &mut HoistPropsCx<'_>,
    state: &LicmState,
    entry_guard: Option<&Expr>,
) -> bool {
    if !loop_has_map_get_or_set_has_call(&stmts[loop_idx], cx.local_names) {
        return false;
    }
    let numeric_bases_opt = collect_non_fresh_numeric_write_bases(
        &stmts[loop_idx],
        &scanned.analysis.loop_fresh_bufs,
        &scanned.analysis.assigned_in_loop,
    );
    let (allow_const_idx, numeric_bases) = match numeric_bases_opt {
        Some(bases) => (true, bases),
        None => (false, Vec::new()),
    };

    let mut fast_loop = stmts[loop_idx].clone();

    // Probe: resolve `.get`/`.has` receivers to loop-invariant paths and rewrite to temp placeholders.
    let mut plan = MapCallPlan {
        receivers: BTreeMap::new(),
    };
    let mut next_probe_id = 0usize;
    if let Some(lp) = fast_loop.as_loop_mut() {
        let mut paths = HashMap::new();
        collect_and_rewrite_map_calls_stmts(
            lp.body,
            &scanned.analysis.assigned_in_loop,
            &scanned.analysis.any_prop_name_written,
            allow_const_idx,
            cx.local_names,
            &mut paths,
            &mut plan,
            &mut |_| {
                let name = format!("$gm_probe_{next_probe_id}");
                next_probe_id += 1;
                name
            },
        );
    }
    if plan.receivers.is_empty() || plan.receivers.len() > 4 {
        return false;
    }

    let probe_idents: HashSet<String> = plan.receivers.values().cloned().collect();
    // Verify NO other mutating calls remain once those `.get`/`.has` receivers are proven native!
    if loop_has_other_mutating_call(
        &fast_loop,
        cx.local_names,
        cx.readonly_callees,
        &scanned.analysis.loop_fresh_objs,
        &scanned.analysis.loop_fresh_bufs,
        &probe_idents,
    ) {
        return false;
    }

    // Allocate real hoisted locals for each unique Map/Set receiver and rename placeholders.
    let mut real_receivers: Vec<(AccessPath, NativeCollectionMethod, String)> = Vec::new();
    for ((path, kind), probe) in plan.receivers {
        let real = alloc_fresh_local(cx.local_names, cx.extra_decls, "$gm_");
        replace_ident_in_stmt(&mut fast_loop, &probe, &real);
        real_receivers.push((path, kind, real));
    }

    let mut inv_idents: HashSet<String> = HashSet::new();
    for id in cx.local_names.iter() {
        if !scanned.analysis.assigned_in_loop.contains(id) {
            inv_idents.insert(id.clone());
        }
    }
    let mut hoister = FastLoopHoister {
        assigned_in_loop: &scanned.analysis.assigned_in_loop,
        any_prop_name_written: &scanned.analysis.any_prop_name_written,
        props_written_in_loop: &scanned.analysis.props_written_in_loop,
        call_mutated_objs: &scanned.analysis.call_mutated_objs,
        allow_const_idx,
        numeric_write_bases: numeric_bases,
        local_names: cx.local_names,
        extra_decls: cx.extra_decls,
        proven_non_null: state.non_null.clone(),
        guarded_non_null: HashSet::new(),
        guarded_number: HashSet::new(),
        inv_idents,
        path_to_tmp: BTreeMap::new(),
        tmp_to_path: HashMap::new(),
        arith_to_tmp: BTreeMap::new(),
        hoisted_count: 0,
        pre_stmts_and_guards: Vec::new(),
        changed: false,
    };

    // Hoist each Map/Set receiver path and emit its exact native-prototype guard:
    // `m !== null && typeof m === "object" && m.constructor === Map && m.get === Map.prototype.get`.
    for (path, kind, real_tmp) in &real_receivers {
        let Some(hoisted_m) = hoister.hoist_path(path) else {
            return false;
        };
        hoister.ensure_obj_guard(&hoisted_m);
        let ctor = Expr::Ident(kind.ctor_name().to_owned());
        let proto_method = Expr::Member(
            Box::new(Expr::Member(Box::new(ctor.clone()), "prototype".to_owned())),
            kind.method_name().to_owned(),
        );
        hoister
            .pre_stmts_and_guards
            .push(GuardedPreludeItem::Guard(jsast::binary(
                BinOp::StrictEq,
                Expr::Member(
                    Box::new(Expr::Ident(hoisted_m.clone())),
                    "constructor".to_owned(),
                ),
                ctor,
            )));
        hoister
            .pre_stmts_and_guards
            .push(GuardedPreludeItem::Guard(jsast::binary(
                BinOp::StrictEq,
                Expr::Member(
                    Box::new(Expr::Ident(hoisted_m.clone())),
                    kind.method_name().to_owned(),
                ),
                proto_method,
            )));
        hoister
            .pre_stmts_and_guards
            .push(GuardedPreludeItem::Assign(
                real_tmp.clone(),
                Expr::Ident(hoisted_m),
            ));
        hoister.inv_idents.insert(real_tmp.clone());
    }

    // Now hoist all other loop-invariant chains (e.g. `k["value"]`, `c.slots`, `d.buf`, `d.len`,
    // `t[2]`, `t[3]`, `t[4]`, `b.x`, `b.y`, `b.zoom`) and pure IEEE-754 float math (`-r / b`, ...)!
    if let Some(lp) = fast_loop.as_loop_mut() {
        let mut known_inv = HashMap::new();
        hoister.rewrite_stmts(lp.body, &mut known_inv);
    }

    // Only emit the guarded fast path if it actually hoisted meaningful work (`>= 2` hoisted defs).
    if hoister.hoisted_count < 2 {
        return false;
    }

    let mut initial_guards = Vec::new();
    if let Some(eg) = entry_guard {
        initial_guards.push(eg.clone());
    }
    let (guard_cond, mut then_body) =
        build_guarded_condition(initial_guards, &hoister.pre_stmts_and_guards);
    then_body.push(fast_loop);
    let orig_loop = std::mem::replace(&mut stmts[loop_idx], Stmt::Block(Vec::new()));
    stmts[loop_idx] = Stmt::If(guard_cond, then_body, Some(vec![orig_loop]));
    cx.changed = true;
    true
}

/// Unconditional pure-arithmetic and constant-index hoisting for already-mutation-free loops
/// (zero loop cloning — only hoists constant indices off proven `loop_non_null` bases when no
/// dynamic numeric writes exist, and pure arithmetic when operands are proven numeric or guarded).
pub(super) fn hoist_unconditional_const_index_and_arith(
    loop_stmt: &mut Stmt,
    scanned: &ScannedLoop,
    cx: &mut HoistPropsCx<'_>,
    pre_hoisted_stmts: &mut Vec<Stmt>,
) {
    if scanned.analysis.has_mutating_call
        || scanned.flags.has_nested_loop()
        || loop_has_try_or_nested(loop_stmt)
    {
        return;
    }
    // Only hoist constant integer index reads `obj[K]` unconditionally when `obj` is proven
    // non-null on loop entry and no non-fresh dynamic numeric index writes exist in the loop.
    let no_dyn_num_writes = collect_non_fresh_numeric_write_bases(
        loop_stmt,
        &scanned.analysis.loop_fresh_bufs,
        &scanned.analysis.assigned_in_loop,
    )
    .is_some_and(|bases| bases.is_empty());
    if !no_dyn_num_writes
        || scanned
            .analysis
            .any_prop_name_written
            .contains(DYNAMIC_PROP_WRITE_WILDCARD)
    {
        return;
    }

    // Collect constant-index reads `obj[K]` where `obj` is loop-invariant & proven non-null.
    struct IdxCollector<'a> {
        assigned: &'a HashSet<String>,
        non_null: &'a HashSet<String>,
        call_mutated: &'a HashSet<String>,
        reads: BTreeMap<(String, u32), usize>,
    }
    impl Visit for IdxCollector<'_> {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            match stmt {
                Stmt::FunctionDecl { .. } => {}
                Stmt::If(c, a, b) => {
                    self.visit_expr(c);
                    if !stmts_definitely_diverge(a) {
                        self.visit_stmts(a);
                    }
                    if let Some(eb) = b {
                        if !stmts_definitely_diverge(eb) {
                            self.visit_stmts(eb);
                        }
                    }
                }
                _ => jsast::walk_stmt(self, stmt),
            }
        }
        fn visit_expr(&mut self, expr: &Expr) {
            if matches!(expr, Expr::Arrow(..)) {
                return;
            }
            if let Some((Expr::Ident(obj), k)) = const_index_access(expr) {
                if !self.assigned.contains(obj)
                    && self.non_null.contains(obj)
                    && !self.call_mutated.contains(obj)
                {
                    *self.reads.entry((obj.clone(), k)).or_default() += 1;
                    return;
                }
            }
            if let Expr::Assign(lhs, rhs) | Expr::CompoundAssign(_, lhs, rhs) = expr {
                match lhs {
                    AssignTarget::Ident(_) => {}
                    AssignTarget::Member { object, .. } => self.visit_expr(object),
                    AssignTarget::Index(object, key) => {
                        self.visit_expr(object);
                        self.visit_expr(key);
                    }
                }
                self.visit_expr(rhs);
                return;
            }
            jsast::walk_expr(self, expr);
        }
    }
    let Some(lp) = loop_stmt.as_loop() else {
        return;
    };
    let mut collector = IdxCollector {
        assigned: &scanned.analysis.assigned_in_loop,
        non_null: &scanned.analysis.loop_non_null,
        call_mutated: &scanned.analysis.call_mutated_objs,
        reads: BTreeMap::new(),
    };
    if let Some(c) = lp.cond {
        collector.visit_expr(c);
    }
    collector.visit_stmts(lp.body);
    if collector.reads.is_empty() {
        return;
    }

    let mut subst: HashMap<(String, u32), String> = HashMap::new();
    for ((obj, k), _count) in collector.reads {
        let tmp = alloc_fresh_local(cx.local_names, cx.extra_decls, "$hi_");
        cx.escaped_locals.insert(tmp.clone());
        pre_hoisted_stmts.push(jsast::assign_stmt(
            AssignTarget::ident(&tmp),
            Expr::Index(
                Box::new(Expr::Ident(obj.clone())),
                Box::new(jsast::num(f64::from(k))),
            ),
        ));
        subst.insert((obj, k), tmp);
    }

    struct IdxRewriter<'a>(&'a HashMap<(String, u32), String>);
    impl VisitMut for IdxRewriter<'_> {
        fn visit_stmt_mut(&mut self, stmt: &mut Stmt) {
            if !matches!(stmt, Stmt::FunctionDecl { .. }) {
                jsast::walk_stmt_mut(self, stmt);
            }
        }
        fn visit_expr_mut(&mut self, expr: &mut Expr) {
            if let Some((Expr::Ident(obj), k)) = const_index_access(expr) {
                if let Some(tmp) = self.0.get(&(obj.clone(), k)) {
                    *expr = Expr::Ident(tmp.clone());
                    return;
                }
            }
            match expr {
                Expr::Arrow(..) => {}
                Expr::Assign(lhs, rhs) | Expr::CompoundAssign(_, lhs, rhs) => {
                    match lhs {
                        AssignTarget::Ident(_) => {}
                        AssignTarget::Member { object, .. } => self.visit_expr_mut(object),
                        AssignTarget::Index(object, key) => {
                            self.visit_expr_mut(object);
                            self.visit_expr_mut(key);
                        }
                    }
                    self.visit_expr_mut(rhs);
                }
                _ => jsast::walk_expr_mut(self, expr),
            }
        }
    }
    IdxRewriter(&subst).visit_stmt_mut(loop_stmt);
    cx.changed = true;
}
