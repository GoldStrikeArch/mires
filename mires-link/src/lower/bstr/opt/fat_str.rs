//! Post-lowering AST optimizations for selective fat-slice (`fat_str = true`) items when
//! `opts.is_optimized()` is active.
//!
//! Operates strictly on lowered JS ASTs without changing `&str` pointer/offset provenance:
//! - Remaps shared vtable/fn-ptr identifiers to `$fstr` clones (`vtable_remaps`).
//! - Folds `__rt.sfp(...)` double-allocations into `{ $b, $o, $l }` literals.
//! - Folds inline `__rt.addr_diff({ $b: B1, $o: O1 }, { $b: B2, $o: O2 })`.
//! - Folds decoupled universal `NativeString` (`{ s, cap }`) + fat-slice `&str` roundtrips and
//!   constant-char `encode_utf8` scratch buffers.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use mires_jsast::ptr;
use mires_runtime::rt_helper::ShimHelper;

use crate::jsast::{
    self, walk_assign_target, walk_assign_target_mut, walk_block_mut, walk_expr, walk_expr_mut,
    ArgOrElem, ArrowBody, AssignTarget, BinOp, CompoundOp, Expr, Stmt, UnOp, Visit, VisitMut,
};

use super::super::super::js::ast_util::{
    exact_u32, expr_has_side_effect, expr_mentions_ident, ident_member, is_zero_num,
    tally_ident_mentions,
};
use super::super::{rt_call as shim_rt_call, ByteStrExpr, FatStrSliceExpr};
use super::{
    collect_fn_locals, is_pure_atom_or_prop, match_method_call, match_simple_binding, rt_shim_call,
    rt_shim_member, FnScope,
};

/// Canonical semantic role of a fat-str helper function recognized by [`rewrite_decl`].
///
/// Replaces parallel per-role sets/maps on [`FatStrOptCtx`] so each JS function symbol maps to at
/// most one mutually exclusive role and every dispatch site matches exhaustively.
#[derive(Clone, Debug, PartialEq)]
pub enum FatStrFnRole {
    /// `NativeStrAsStr` / `StringAsStr`: projects `{ s, cap }` to a fat `&str` slice.
    NstrAsStr,
    /// `NativeStrFromStr`: constructs `{ s, cap }` from a fat `&str` slice.
    NstrFromStr,
    /// `NativeStrPushStr`: appends a fat `&str` slice into a `{ s, cap }` string.
    NstrPushStr,
    /// `BstrEq`: string equality predicate.
    StrEq,
    /// `BstrCmp`: three-way comparison returning the lowered `(Less, Equal, Greater)` values.
    StrCmp {
        less: Expr,
        equal: Expr,
        greater: Expr,
    },
    /// `BstrStartsWith`: prefix predicate.
    StrStartsWith,
    /// `BstrEndsWith`: suffix predicate.
    StrEndsWith,
    /// Authenticated `core::char::encode_utf8_raw*` function (and `$fstr` clones).
    EncodeUtf8,
}

/// Whole-program metadata supplied by `driver.rs` for fat-str post-lowering AST rewrites.
#[derive(Clone, Debug, Default)]
pub struct FatStrOptCtx {
    /// Hoisted fat-str constant bindings (`$fs...` -> Latin-1 byte string of UTF-8 bytes).
    pub const_bytes: BTreeMap<String, String>,
    /// True when `!byte_views.raw_byte_derefs && !heap.non_rc_raw_alloc_reachable`, so plain
    /// fat-slice `Uint8Array` buffers are never byte-retyped views.
    pub fast_direct_bytes: bool,
    /// True when `heap.string_capacity_observed`, so folded `NativeStrPushStr` sites maintain
    /// `RawVec` amortized capacity growth via `__rt.nstr_push`.
    pub track_string_capacity: bool,
    /// Single-source map from resolved JS function symbol to its mutually exclusive
    /// [`FatStrFnRole`].
    pub fn_roles: BTreeMap<String, FatStrFnRole>,
    /// Shared vtable / fn-ptr identifier remappings (`orig` -> `orig$fstr`) inside `fat_str = true` items.
    pub vtable_remaps: BTreeMap<String, String>,
}

impl FatStrOptCtx {
    /// Registers the canonical [`FatStrFnRole`] of a resolved JS function symbol.
    pub fn register_role(&mut self, name: String, role: FatStrFnRole) {
        self.fn_roles.insert(name, role);
    }

    fn role_of(&self, name: &str) -> Option<&FatStrFnRole> {
        self.fn_roles.get(name)
    }

    fn has_encode_utf8(&self) -> bool {
        self.fn_roles
            .values()
            .any(|role| matches!(role, FatStrFnRole::EncodeUtf8))
    }

    fn has_nstr_as_str(&self) -> bool {
        self.fn_roles
            .values()
            .any(|role| matches!(role, FatStrFnRole::NstrAsStr))
    }

    fn has_nstr_push_str(&self) -> bool {
        self.fn_roles
            .values()
            .any(|role| matches!(role, FatStrFnRole::NstrPushStr))
    }
}

/// Rewrites `__rt.box(x)` -> `{ $b: [x], $o: 0 }` when whole-program heap analysis proves
/// no live code can observe `_boxes` WeakMap tracking.
pub fn rewrite_plain_boxes(stmt: &mut Stmt) -> bool {
    let mut changed = false;
    jsast::visit_each_expr_mut(std::slice::from_mut(stmt), |expr| {
        if let Expr::Call(callee, args) = expr {
            if rt_shim_member(callee) == Some(ShimHelper::Box)
                && matches!(args.as_slice(), [ArgOrElem::Value(_)])
            {
                let inner = args
                    .remove(0)
                    .into_value()
                    .expect("checked single value arg");
                *expr = ptr::slot(jsast::array(vec![inner]), jsast::num(0));
                changed = true;
            }
        }
    });
    changed
}

/// Applies fat-str AST rewrites and folds to one lowered declaration in place.
pub fn rewrite_decl(stmt: &mut Stmt, ctx: &FatStrOptCtx) -> bool {
    let mut rewriter = FatStrRewriter {
        ctx,
        shadowed: BTreeSet::new(),
        fn_params: BTreeSet::new(),
        fn_ident_uses: HashMap::new(),
        in_arrow: false,
        changed: false,
    };
    rewriter.visit_stmt_mut(stmt);
    rewriter.changed
}

struct FatStrRewriter<'a> {
    ctx: &'a FatStrOptCtx,
    shadowed: BTreeSet<String>,
    fn_params: BTreeSet<String>,
    fn_ident_uses: HashMap<String, usize>,
    in_arrow: bool,
    changed: bool,
}

impl VisitMut for FatStrRewriter<'_> {
    fn visit_block_mut(&mut self, stmts: &mut Vec<Stmt>) {
        if !self.in_arrow && self.ctx.has_encode_utf8() && self.ctx.fast_direct_bytes {
            self.changed |= fold_encode_utf8_const_char(
                stmts,
                self.ctx,
                &self.shadowed,
                &self.fn_params,
                &self.fn_ident_uses,
            );
        }
        walk_block_mut(self, stmts);
        if !self.in_arrow
            && (self.ctx.has_nstr_as_str()
                || self.ctx.has_nstr_push_str()
                || !self.ctx.const_bytes.is_empty())
        {
            self.changed |= fold_nstr_as_str_temps(
                stmts,
                self.ctx,
                &self.shadowed,
                &self.fn_params,
                &self.fn_ident_uses,
            );
            self.changed |= rewrite_push_str_stmts(stmts, self.ctx, &self.shadowed);
        }
    }

    fn visit_stmt_mut(&mut self, stmt: &mut Stmt) {
        if let Stmt::FunctionDecl { params, body, .. } = stmt {
            let scope = FnScope::scan(params, body);
            let prev_shadowed = std::mem::replace(&mut self.shadowed, scope.shadowed);
            let prev_params =
                std::mem::replace(&mut self.fn_params, params.iter().cloned().collect());
            let prev_uses = std::mem::replace(&mut self.fn_ident_uses, tally_ident_mentions(body));
            let prev_arrow = std::mem::replace(&mut self.in_arrow, false);
            self.visit_block_mut(body);
            self.shadowed = prev_shadowed;
            self.fn_params = prev_params;
            self.fn_ident_uses = prev_uses;
            self.in_arrow = prev_arrow;
            return;
        }
        jsast::walk_stmt_mut(self, stmt);
    }

    fn visit_assign_target_mut(&mut self, target: &mut AssignTarget) {
        if let AssignTarget::Ident(name) = target {
            if !self.shadowed.contains(name) {
                if let Some(remapped) = self.ctx.vtable_remaps.get(name) {
                    *name = remapped.clone();
                    self.changed = true;
                }
            }
            return;
        }
        walk_assign_target_mut(self, target);
    }

    fn visit_expr_mut(&mut self, expr: &mut Expr) {
        if let Expr::Ident(name) = expr {
            if !self.shadowed.contains(name) {
                if let Some(remapped) = self.ctx.vtable_remaps.get(name) {
                    *name = remapped.clone();
                    self.changed = true;
                }
            }
            return;
        }
        if let Expr::Arrow(params, body) = expr {
            let mut arrow_shadowed = self.shadowed.clone();
            arrow_shadowed.extend(params.iter().cloned());
            if let ArrowBody::Block(stmts) = body {
                collect_fn_locals(stmts, &mut arrow_shadowed);
            }
            let prev_shadowed = std::mem::replace(&mut self.shadowed, arrow_shadowed);
            let prev_arrow = std::mem::replace(&mut self.in_arrow, true);
            walk_expr_mut(self, expr);
            self.shadowed = prev_shadowed;
            self.in_arrow = prev_arrow;
            return;
        }
        walk_expr_mut(self, expr);
        if let Some(folded) = try_fold_nstr_and_str_expr(expr, self.ctx, &self.shadowed)
            .or_else(|| try_fold_sfp(expr))
            .or_else(|| {
                self.ctx
                    .fast_direct_bytes
                    .then(|| try_fold_inline_addr_diff(expr, &self.shadowed))
                    .flatten()
            })
        {
            *expr = folded;
            self.changed = true;
        }
    }
}

/// Whether `expr` is a pure local/member/constant expression safe to duplicate in a fallback arm.
fn is_pure_simple(expr: &Expr) -> bool {
    !expr_has_side_effect(expr) && expr_node_budget(expr, 12).is_some()
}

fn expr_node_budget(expr: &Expr, budget: usize) -> Option<usize> {
    let rem = budget.checked_sub(1)?;
    match expr {
        Expr::Ident(_)
        | Expr::Num(_)
        | Expr::Bool(_)
        | Expr::Str(_)
        | Expr::Null
        | Expr::Undefined
        | Expr::BigInt(_) => Some(rem),
        Expr::Member(a, _) | Expr::Unary(_, a) => expr_node_budget(a, rem),
        Expr::Index(a, b) | Expr::Binary(_, a, b) => expr_node_budget(b, expr_node_budget(a, rem)?),
        Expr::Cond(c, t, f) => expr_node_budget(f, expr_node_budget(t, expr_node_budget(c, rem)?)?),
        _ => None,
    }
}

fn match_const_fat_str<'a>(
    expr: &Expr,
    ctx: &'a FatStrOptCtx,
    shadowed: &BTreeSet<String>,
) -> Option<&'a str> {
    let Expr::Ident(name) = expr else {
        return None;
    };
    (!shadowed.contains(name))
        .then(|| ctx.const_bytes.get(name).map(String::as_str))
        .flatten()
}

fn match_nstr_as_str_call<'a>(
    expr: &'a Expr,
    ctx: &FatStrOptCtx,
    shadowed: &BTreeSet<String>,
) -> Option<&'a Expr> {
    let Expr::Call(callee, args) = expr else {
        return None;
    };
    let Expr::Ident(name) = callee.as_ref() else {
        return None;
    };
    match args.as_slice() {
        [ArgOrElem::Value(arg)]
            if !shadowed.contains(name)
                && matches!(ctx.role_of(name), Some(FatStrFnRole::NstrAsStr)) =>
        {
            Some(arg)
        }
        _ => None,
    }
}

/// Resolves an expression known to denote a byte string (`nstr_as_str(x)` or `$fs_k`), returning
/// `(byte_str_expr, cheap_to_duplicate)`.
fn match_nstr_or_lit(
    expr: &Expr,
    ctx: &FatStrOptCtx,
    shadowed: &BTreeSet<String>,
) -> Option<(ByteStrExpr, bool)> {
    if let Some(src) = match_nstr_as_str_call(expr, ctx, shadowed) {
        return Some((
            ByteStrExpr::from_nstr_field(src.clone()),
            is_pure_atom_or_prop(src),
        ));
    }
    match_const_fat_str(expr, ctx, shadowed)
        .map(|lit| (ByteStrExpr::from_encoded_literal(lit), true))
}

fn try_fold_nstr_and_str_expr(
    expr: &Expr,
    ctx: &FatStrOptCtx,
    shadowed: &BTreeSet<String>,
) -> Option<Expr> {
    let Expr::Call(callee, args) = expr else {
        return None;
    };
    let Expr::Ident(name) = callee.as_ref() else {
        return None;
    };
    if shadowed.contains(name) {
        return None;
    }

    match ctx.role_of(name)? {
        FatStrFnRole::NstrFromStr => {
            let [ArgOrElem::Value(arg0)] = args.as_slice() else {
                return None;
            };
            if let Some(lit) = match_const_fat_str(arg0, ctx, shadowed) {
                return Some(jsast::object_of(vec![
                    ("s", ByteStrExpr::from_encoded_literal(lit).into_expr()),
                    ("cap", jsast::num(lit.chars().count() as f64)),
                ]));
            }
            let src = match_nstr_as_str_call(arg0, ctx, shadowed)?;
            if is_pure_atom_or_prop(src) {
                let s_field = ByteStrExpr::from_nstr_field(src.clone()).into_expr();
                return Some(jsast::object_of(vec![
                    ("s", s_field.clone()),
                    ("cap", jsast::member(s_field, "length")),
                ]));
            }
            None
        }
        FatStrFnRole::StrEq => {
            let [ArgOrElem::Value(arg0), ArgOrElem::Value(arg1)] = args.as_slice() else {
                return None;
            };
            if let (Some((a, _)), Some((b, _))) = (
                match_nstr_or_lit(arg0, ctx, shadowed),
                match_nstr_or_lit(arg1, ctx, shadowed),
            ) {
                return Some(jsast::binary(BinOp::StrictEq, a.into_expr(), b.into_expr()));
            }
            if ctx.fast_direct_bytes {
                let pair = match (
                    match_const_fat_str(arg0, ctx, shadowed),
                    match_const_fat_str(arg1, ctx, shadowed),
                ) {
                    (None, Some(lit)) if is_pure_atom_or_prop(arg0) => Some((arg0, lit)),
                    (Some(lit), None) if is_pure_atom_or_prop(arg1) => Some((arg1, lit)),
                    _ => None,
                };
                if let Some((h, lit)) = pair {
                    let bytes: Vec<u8> = lit.chars().map(|c| c as u8).collect();
                    let slice = FatStrSliceExpr::from_slice(h.clone());
                    return try_fold_const_byte_pred(&slice, &bytes, ByteSlicePred::Eq, expr);
                }
            }
            None
        }
        FatStrFnRole::StrCmp {
            less,
            equal,
            greater,
        } => {
            let [ArgOrElem::Value(arg0), ArgOrElem::Value(arg1)] = args.as_slice() else {
                return None;
            };
            let (Some((lhs, true)), Some((rhs, true))) = (
                match_nstr_or_lit(arg0, ctx, shadowed),
                match_nstr_or_lit(arg1, ctx, shadowed),
            ) else {
                return None;
            };
            let lhs = lhs.into_expr();
            let rhs = rhs.into_expr();
            Some(jsast::cond(
                jsast::binary(BinOp::Lt, lhs.clone(), rhs.clone()),
                less.clone(),
                jsast::cond(
                    jsast::binary(BinOp::StrictEq, lhs, rhs),
                    equal.clone(),
                    greater.clone(),
                ),
            ))
        }
        role @ (FatStrFnRole::StrStartsWith | FatStrFnRole::StrEndsWith) => {
            let [ArgOrElem::Value(arg0), ArgOrElem::Value(arg1)] = args.as_slice() else {
                return None;
            };
            let is_starts = matches!(role, FatStrFnRole::StrStartsWith);
            if let (Some(h), Some((n, _))) = (
                match_nstr_as_str_call(arg0, ctx, shadowed),
                match_nstr_or_lit(arg1, ctx, shadowed),
            ) {
                let method = if is_starts { "startsWith" } else { "endsWith" };
                return Some(jsast::method_call(
                    ByteStrExpr::from_nstr_field(h.clone()).into_expr(),
                    method,
                    vec![n.into_expr()],
                ));
            }
            if ctx.fast_direct_bytes && is_pure_atom_or_prop(arg0) {
                if let Some(lit) = match_const_fat_str(arg1, ctx, shadowed) {
                    let bytes: Vec<u8> = lit.chars().map(|c| c as u8).collect();
                    let pred = if is_starts {
                        ByteSlicePred::StartsWith
                    } else {
                        ByteSlicePred::EndsWith
                    };
                    let slice = FatStrSliceExpr::from_slice(arg0.clone());
                    return try_fold_const_byte_pred(&slice, &bytes, pred, expr);
                }
            }
            None
        }
        FatStrFnRole::NstrAsStr | FatStrFnRole::NstrPushStr | FatStrFnRole::EncodeUtf8 => None,
    }
}

fn byte_match_chain(h: &FatStrSliceExpr, base_off: Expr, bytes: &[u8]) -> Expr {
    let buf = h.buf();
    let mut cond = jsast::binary(
        BinOp::StrictEq,
        jsast::index(buf.clone(), base_off.clone()),
        jsast::num(f64::from(bytes[0])),
    );
    for (idx, &b) in bytes.iter().enumerate().skip(1) {
        let off = jsast::binary(BinOp::Add, base_off.clone(), jsast::num(idx as f64));
        let cmp = jsast::binary(
            BinOp::StrictEq,
            jsast::index(buf.clone(), off),
            jsast::num(f64::from(b)),
        );
        cond = jsast::binary(BinOp::And, cond, cmp);
    }
    cond
}

#[derive(Clone, Copy)]
enum ByteSlicePred {
    Eq,
    StartsWith,
    EndsWith,
}

fn try_fold_const_byte_pred(
    h: &FatStrSliceExpr,
    bytes: &[u8],
    pred: ByteSlicePred,
    fallback: &Expr,
) -> Option<Expr> {
    let max_len = match pred {
        ByteSlicePred::Eq => 4,
        ByteSlicePred::StartsWith | ByteSlicePred::EndsWith => 3,
    };
    if bytes.is_empty() {
        return Some(match pred {
            ByteSlicePred::Eq => jsast::binary(BinOp::StrictEq, h.len(), jsast::num(0)),
            ByteSlicePred::StartsWith | ByteSlicePred::EndsWith => jsast::boolean(true),
        });
    }
    if bytes.len() > max_len {
        return None;
    }
    let len_op = match pred {
        ByteSlicePred::Eq => BinOp::StrictEq,
        ByteSlicePred::StartsWith | ByteSlicePred::EndsWith => BinOp::Ge,
    };
    let len_ok = jsast::binary(len_op, h.len(), jsast::num(bytes.len() as f64));
    let base_off = match pred {
        ByteSlicePred::Eq | ByteSlicePred::StartsWith => h.off(),
        ByteSlicePred::EndsWith => jsast::binary(
            BinOp::Sub,
            jsast::binary(BinOp::Add, h.off(), h.len()),
            jsast::num(bytes.len() as f64),
        ),
    };
    let bytes_ok = byte_match_chain(h, base_off, bytes);
    let unscaled = jsast::binary(BinOp::StrictEq, h.scale(), jsast::undefined());
    Some(jsast::cond(
        unscaled,
        jsast::binary(BinOp::And, len_ok, bytes_ok),
        fallback.clone(),
    ))
}

/// Extracts `(buf, off, optional_len)` from a plain `{ $b, $o }` or `{ $b, $o, $l }` object
/// literal with no extra pointer metadata flags (`$s`, `$es`, `$w`, `$f`, `$pr`, `$pv`).
fn match_slot_obj(expr: &Expr) -> Option<(&Expr, &Expr, Option<&Expr>)> {
    let Expr::Object(fields) = expr else {
        return None;
    };
    if !(2..=3).contains(&fields.len()) {
        return None;
    }
    let (mut b, mut o, mut l) = (None, None, None);
    for (k, v) in fields {
        if k == ptr::BUF {
            b = Some(v);
        } else if k == ptr::OFF {
            o = Some(v);
        } else if k == ptr::LEN {
            l = Some(v);
        } else {
            return None;
        }
    }
    Some((b?, o?, l))
}

fn match_plain_slot_obj(expr: &Expr) -> Option<(&Expr, &Expr)> {
    match_slot_obj(expr).map(|(b, o, _)| (b, o))
}

/// Extracts `(buf, off)` from a 3-key `{ $b: B, $o: O, $l: N }` object literal with `N >= 1`.
fn match_positive_len_slot_obj(expr: &Expr) -> Option<(&Expr, &Expr)> {
    let (b, o, Some(Expr::Num(n))) = match_slot_obj(expr)? else {
        return None;
    };
    (*n >= 1.0 && n.is_finite()).then_some((b, o))
}

/// Simplifies `d === 0 ? base : base + d` -> `base + d` and `d === 0 ? 0 : d` -> `d`.
fn simplify_cond_offset(cond: &Expr, then_off: &Expr, else_off: &Expr) -> Expr {
    if let Expr::Binary(BinOp::StrictEq, l, r) = cond {
        let zero_var = match (l.as_ref(), r.as_ref()) {
            (Expr::Ident(v), z) | (z, Expr::Ident(v)) if is_zero_num(z) => Some(v.as_str()),
            _ => None,
        };
        if let Some(var) = zero_var {
            if is_zero_num(then_off) && matches!(else_off, Expr::Ident(v) if v == var) {
                return else_off.clone();
            }
            if let Expr::Binary(BinOp::Add, add_l, add_r) = else_off {
                if (add_l.as_ref() == then_off
                    && matches!(add_r.as_ref(), Expr::Ident(v) if v == var))
                    || (add_r.as_ref() == then_off
                        && matches!(add_l.as_ref(), Expr::Ident(v) if v == var))
                {
                    return else_off.clone();
                }
            }
        }
    }
    jsast::cond(cond.clone(), then_off.clone(), else_off.clone())
}

/// Unconditionally folds `__rt.sfp` when the backing buffer is proven to be a non-empty array or
/// slice literal (`{ $b: B, $o: O, $l: N }` with `N >= 1`), eliminating both the inner temporary
/// object allocation and the runtime call with zero code-size overhead.
///
/// Safe in both `fat_str = true` and `fat_str = false` items.
pub(super) fn try_fold_positive_len_sfp(expr: &Expr) -> Option<Expr> {
    let (ShimHelper::Sfp, [ArgOrElem::Value(ptr_arg), ArgOrElem::Value(len)]) = rt_shim_call(expr)?
    else {
        return None;
    };
    if let Some((b, o)) = match_positive_len_slot_obj(ptr_arg) {
        return Some(FatStrSliceExpr::from_parts(b.clone(), o.clone(), len.clone()).into_expr());
    }
    if let Expr::Cond(cond, t, f) = ptr_arg {
        if is_pure_simple(cond)
            && (match_positive_len_slot_obj(t).is_some()
                || match_positive_len_slot_obj(f).is_some())
        {
            if let (Some((b1, o1)), Some((b2, o2))) =
                (match_plain_slot_obj(t), match_plain_slot_obj(f))
            {
                if b1 == b2 && is_pure_simple(b1) && is_pure_simple(o1) && is_pure_simple(o2) {
                    let off = simplify_cond_offset(cond, o1, o2);
                    return Some(
                        FatStrSliceExpr::from_parts(b1.clone(), off, len.clone()).into_expr(),
                    );
                }
            }
        }
    }
    None
}

fn is_object_non_null(buf: Expr) -> Expr {
    jsast::binary(
        BinOp::And,
        jsast::binary(
            BinOp::StrictEq,
            jsast::unary(UnOp::TypeOf, buf.clone()),
            jsast::string("object"),
        ),
        jsast::binary(BinOp::StrictNe, buf, jsast::null()),
    )
}

/// Folds `__rt.sfp(...)` double-allocations into direct `{ $b, $o, $l }` literals guarded by
/// `typeof B === "object" && B !== null`.
fn try_fold_sfp(expr: &Expr) -> Option<Expr> {
    if let Some(folded) = try_fold_positive_len_sfp(expr) {
        return Some(folded);
    }
    let (ShimHelper::Sfp, [ArgOrElem::Value(ptr_arg), ArgOrElem::Value(len)]) = rt_shim_call(expr)?
    else {
        return None;
    };
    if !is_pure_simple(len) {
        return None;
    }
    if let Some((b, o)) = match_plain_slot_obj(ptr_arg) {
        if is_pure_atom_or_prop(b) && is_pure_simple(o) {
            let fast = FatStrSliceExpr::from_parts(b.clone(), o.clone(), len.clone()).into_expr();
            return Some(jsast::cond(
                is_object_non_null(b.clone()),
                fast,
                expr.clone(),
            ));
        }
        return None;
    }
    let Expr::Cond(cond, t, f) = ptr_arg else {
        return None;
    };
    if !is_pure_simple(cond) {
        return None;
    }
    if let (Some((b1, o1)), Some((b2, o2))) = (match_plain_slot_obj(t), match_plain_slot_obj(f)) {
        if b1 == b2 && is_pure_atom_or_prop(b1) && is_pure_simple(o1) && is_pure_simple(o2) {
            let off = simplify_cond_offset(cond, o1, o2);
            let fast =
                FatStrSliceExpr::from_parts(b1.clone(), off.clone(), len.clone()).into_expr();
            let fallback = shim_rt_call(
                ShimHelper::Sfp,
                vec![ptr::slot(b1.clone(), off), len.clone()],
            );
            return Some(jsast::cond(is_object_non_null(b1.clone()), fast, fallback));
        }
    }
    // `cond ? x : { $b: x.$b, $o: O2 }` or symmetric
    let (x, other, x_is_then) = match (t.as_ref(), f.as_ref()) {
        (Expr::Ident(x), other) => (x.as_str(), other, true),
        (other, Expr::Ident(x)) => (x.as_str(), other, false),
        _ => return None,
    };
    let (b, o) = match_plain_slot_obj(other)?;
    let x_buf = ptr::slot_buf(jsast::id(x));
    if b != &x_buf || !is_pure_simple(o) {
        return None;
    }
    let x_off = ptr::slot_off(jsast::id(x));
    let off = if x_is_then {
        simplify_cond_offset(cond, &x_off, o)
    } else {
        jsast::cond(cond.as_ref().clone(), o.clone(), x_off)
    };
    let guard = jsast::binary(BinOp::And, jsast::id(x), is_object_non_null(x_buf.clone()));
    let fast = FatStrSliceExpr::from_parts(x_buf, off, len.clone()).into_expr();
    Some(jsast::cond(guard, fast, expr.clone()))
}

/// Folds `__rt.addr_diff({ $b: B1, $o: O1 }, { $b: B2, $o: O2 })` when both arguments are plain
/// `{ $b, $o }` / `{ $b, $o, $l }` literals, avoiding temporary allocations on `Uint8Array`.
fn try_fold_inline_addr_diff(expr: &Expr, shadowed: &BTreeSet<String>) -> Option<Expr> {
    if shadowed.contains("ArrayBuffer") || shadowed.contains("Uint8Array") {
        return None;
    }
    let (ShimHelper::AddrDiff, [ArgOrElem::Value(a), ArgOrElem::Value(b)]) = rt_shim_call(expr)?
    else {
        return None;
    };
    let (b1, o1) = match_plain_slot_obj(a)?;
    let (b2, o2) = match_plain_slot_obj(b)?;
    if !is_pure_atom_or_prop(b1)
        || !is_pure_atom_or_prop(b2)
        || !is_pure_simple(o1)
        || !is_pure_simple(o2)
    {
        return None;
    }
    let is_u8 = jsast::binary(
        BinOp::And,
        jsast::method_call(jsast::id("ArrayBuffer"), "isView", vec![b1.clone()]),
        jsast::binary(
            BinOp::StrictEq,
            jsast::member(b1.clone(), "constructor"),
            jsast::id("Uint8Array"),
        ),
    );
    let guard = if b1 == b2 {
        is_u8
    } else {
        jsast::binary(
            BinOp::And,
            jsast::binary(BinOp::StrictEq, b1.clone(), b2.clone()),
            is_u8,
        )
    };
    let fast = jsast::u32_wrap(jsast::binary(BinOp::Sub, o1.clone(), o2.clone()));
    Some(jsast::cond(guard, fast, expr.clone()))
}

fn count_ident_uses_in_stmt(stmt: &Stmt, target: &str) -> usize {
    let mut count = 0usize;
    jsast::visit_idents(stmt, &mut |n| count += usize::from(n == target));
    count
}

fn count_ident_uses_in_stmts(stmts: &[Stmt], target: &str) -> usize {
    stmts
        .iter()
        .map(|s| count_ident_uses_in_stmt(s, target))
        .sum()
}

fn match_as_str_binding<'a>(
    stmt: &'a Stmt,
    ctx: &FatStrOptCtx,
    shadowed: &BTreeSet<String>,
) -> Option<(&'a str, bool, &'a Expr, &'a Expr)> {
    let (name, is_decl, rhs) = match_simple_binding(stmt)?;
    let src = match_nstr_as_str_call(rhs, ctx, shadowed)?;
    is_pure_atom_or_prop(src).then_some((name, is_decl, src, rhs))
}

fn temp_is_sole_use(
    name: &str,
    is_decl: bool,
    remaining_stmts: &[Stmt],
    consumer_stmt: &Stmt,
    fn_params: &BTreeSet<String>,
    fn_ident_uses: &HashMap<String, usize>,
) -> bool {
    if fn_params.contains(name) || count_ident_uses_in_stmt(consumer_stmt, name) != 1 {
        return false;
    }
    if is_decl {
        count_ident_uses_in_stmts(remaining_stmts, name) == 1
    } else {
        // Function-hoisted `let a, b; ... t = as_str(x); consumer(t);`: require exactly 2 total
        // identifier occurrences across the function body (1 LHS assign + 1 consumer read).
        fn_ident_uses.get(name).copied().unwrap_or(usize::MAX) == 2
    }
}

fn replace_ident_in_expr(expr: &mut Expr, target: &str, replacement: &Expr) -> bool {
    struct Replacer<'a> {
        target: &'a str,
        replacement: &'a Expr,
        replaced: bool,
    }
    impl VisitMut for Replacer<'_> {
        fn visit_expr_mut(&mut self, expr: &mut Expr) {
            if matches!(expr, Expr::Ident(n) if n == self.target) {
                *expr = self.replacement.clone();
                self.replaced = true;
                return;
            }
            walk_expr_mut(self, expr);
        }
    }
    let mut r = Replacer {
        target,
        replacement,
        replaced: false,
    };
    r.visit_expr_mut(expr);
    r.replaced
}

fn next_real_stmt_idx(stmts: &[Stmt], from: usize) -> Option<usize> {
    (from..stmts.len()).find(|&idx| !matches!(stmts[idx], Stmt::Loc(_) | Stmt::Comment(_)))
}

/// Forward-folds adjacent single-use `t = nstr_as_str(src)` bindings into an immediately following
/// `nstr_from_str`, `nstr_push_str`, `str_eq`, `str_cmp`, `str_starts_with`, or `str_ends_with`
/// consumer statement (skipping `Stmt::Loc` / `Stmt::Comment` markers).
fn fold_nstr_as_str_temps(
    stmts: &mut Vec<Stmt>,
    ctx: &FatStrOptCtx,
    shadowed: &BTreeSet<String>,
    fn_params: &BTreeSet<String>,
    fn_ident_uses: &HashMap<String, usize>,
) -> bool {
    if !ctx.has_nstr_as_str() || stmts.len() < 2 {
        return false;
    }
    let mut changed = false;
    let mut i = 0;
    while i < stmts.len() {
        let Some((t1, is_decl1, src1, rhs1)) = match_as_str_binding(&stmts[i], ctx, shadowed)
        else {
            i += 1;
            continue;
        };
        let Some(j) = next_real_stmt_idx(stmts, i + 1) else {
            break;
        };
        let (t1, src1, rhs1) = (t1.to_owned(), src1.clone(), rhs1.clone());

        let can_inline =
            |stmts: &[Stmt], name: &str, is_decl: bool, src: &Expr, consumer_idx: usize| {
                temp_is_sole_use(
                    name,
                    is_decl,
                    &stmts[consumer_idx..],
                    &stmts[consumer_idx],
                    fn_params,
                    fn_ident_uses,
                ) && !stmt_mutates_src_before_use(&stmts[consumer_idx], src)
            };

        // 2-temp pair: `t1 = as_str(a); [Loc...] t2 = as_str(b); [Loc...] consumer(t1, t2)`.
        if let Some(k) = next_real_stmt_idx(stmts, j + 1) {
            if let Some((t2, is_decl2, src2, rhs2)) = match_as_str_binding(&stmts[j], ctx, shadowed)
            {
                let (t2, rhs2) = (t2.to_owned(), rhs2.clone());
                if t1 != t2
                    && !expr_mentions_ident(src2, &t1)
                    && can_inline(stmts, &t1, is_decl1, &src1, k)
                    && can_inline(stmts, &t2, is_decl2, src2, k)
                    && try_fold_consumer_stmt(
                        &mut stmts[k],
                        &[(&t1, &rhs1), (&t2, &rhs2)],
                        ctx,
                        shadowed,
                    )
                {
                    stmts.remove(j);
                    stmts.remove(i);
                    changed = true;
                    continue;
                }
            }
        }

        // Single-temp case: `t1 = as_str(src1); [Loc...] consumer(t1)`.
        if can_inline(stmts, &t1, is_decl1, &src1, j)
            && try_fold_consumer_stmt(&mut stmts[j], &[(&t1, &rhs1)], ctx, shadowed)
        {
            stmts.remove(i);
            changed = true;
            continue;
        }
        i += 1;
    }
    changed
}

fn expr_may_mutate_src(
    expr: &Expr,
    base_ident: &str,
    src_prop: Option<&str>,
    allow_outer_call: bool,
) -> bool {
    if allow_outer_call {
        if let Expr::Call(callee, args) = expr {
            return expr_may_mutate_src(callee, base_ident, src_prop, false)
                || args
                    .iter()
                    .any(|a| expr_may_mutate_src(a.expr(), base_ident, src_prop, false));
        }
    }
    let prop_matches = |p: &str| p == "s" || src_prop == Some(p);
    jsast::any_expr(expr, |e| match e {
        Expr::Assign(lhs, _) | Expr::CompoundAssign(_, lhs, _) => match lhs {
            AssignTarget::Ident(n) => n == base_ident,
            AssignTarget::Member { prop, .. } => prop_matches(prop.as_str()),
            AssignTarget::Index(_, key) => match key.as_ref() {
                Expr::Str(p) => prop_matches(p),
                _ => true,
            },
        },
        Expr::Call(..) | Expr::New(..) | Expr::Raw(_) => true,
        _ => false,
    })
}

fn stmt_mutates_src_before_use(stmt: &Stmt, src: &Expr) -> bool {
    let (base_ident, src_prop) = match src {
        Expr::Ident(n) => (n.as_str(), None),
        Expr::Member(obj, prop) => match obj.as_ref() {
            Expr::Ident(n) => (n.as_str(), Some(prop.as_str())),
            _ => return true,
        },
        _ => return true,
    };
    match stmt {
        Stmt::Const(name, init) | Stmt::Let(name, Some(init)) => {
            name == base_ident || expr_may_mutate_src(init, base_ident, src_prop, true)
        }
        Stmt::Let(name, None) => name == base_ident,
        Stmt::ExprStmt(Expr::Assign(lhs, rhs)) => {
            let lhs_mutates = match lhs {
                AssignTarget::Ident(_) => false,
                AssignTarget::Member { object: obj, .. } => {
                    expr_may_mutate_src(obj, base_ident, src_prop, false)
                }
                AssignTarget::Index(obj, key) => {
                    expr_may_mutate_src(obj, base_ident, src_prop, false)
                        || expr_may_mutate_src(key, base_ident, src_prop, false)
                }
            };
            lhs_mutates || expr_may_mutate_src(rhs, base_ident, src_prop, true)
        }
        Stmt::ExprStmt(expr) | Stmt::Return(Some(expr)) => {
            expr_may_mutate_src(expr, base_ident, src_prop, true)
        }
        Stmt::Return(None) => false,
        _ => true,
    }
}

/// Folds `nstr_push_str(dst, $fs_k)` / `nstr_push_str(dst, nstr_as_str(src))`, returning
/// `Some(None)` to delete a no-op empty push, or `Some(Some(stmt))` to replace.
fn try_fold_push_str_call(
    expr: &Expr,
    ctx: &FatStrOptCtx,
    shadowed: &BTreeSet<String>,
) -> Option<Option<Stmt>> {
    let Expr::Call(callee, args) = expr else {
        return None;
    };
    let Expr::Ident(name) = callee.as_ref() else {
        return None;
    };
    let [ArgOrElem::Value(dst), ArgOrElem::Value(rhs)] = args.as_slice() else {
        return None;
    };
    if shadowed.contains(name) || !matches!(ctx.role_of(name), Some(FatStrFnRole::NstrPushStr)) {
        return None;
    }
    if let Some(lit) = match_const_fat_str(rhs, ctx, shadowed) {
        if lit.is_empty() {
            return Some(expr_has_side_effect(dst).then(|| jsast::expr_stmt(dst.clone())));
        }
        let lit_expr = ByteStrExpr::from_encoded_literal(lit).into_expr();
        let stmt = if ctx.track_string_capacity {
            jsast::expr_stmt(shim_rt_call(
                ShimHelper::NstrPush,
                vec![dst.clone(), lit_expr],
            ))
        } else {
            jsast::expr_stmt(jsast::compound_assign(
                CompoundOp::Add,
                AssignTarget::member(dst.clone(), "s"),
                lit_expr,
            ))
        };
        return Some(Some(stmt));
    }
    let src = match_nstr_as_str_call(rhs, ctx, shadowed)?;
    let src_expr = ByteStrExpr::from_nstr_field(src.clone()).into_expr();
    let stmt = if ctx.track_string_capacity {
        jsast::expr_stmt(shim_rt_call(
            ShimHelper::NstrPush,
            vec![dst.clone(), src_expr],
        ))
    } else {
        jsast::expr_stmt(jsast::compound_assign(
            CompoundOp::Add,
            AssignTarget::member(dst.clone(), "s"),
            src_expr,
        ))
    };
    Some(Some(stmt))
}

fn try_fold_consumer_stmt(
    stmt: &mut Stmt,
    subs: &[(&str, &Expr)],
    ctx: &FatStrOptCtx,
    shadowed: &BTreeSet<String>,
) -> bool {
    let is_plain_expr_stmt = matches!(stmt, Stmt::ExprStmt(e) if !matches!(e, Expr::Assign(_, _)));
    let target_expr: &mut Expr = match stmt {
        Stmt::Return(Some(e)) | Stmt::Const(_, e) | Stmt::Let(_, Some(e)) => e,
        Stmt::ExprStmt(Expr::Assign(_, rhs)) => rhs.as_mut(),
        Stmt::ExprStmt(e) => e,
        _ => return false,
    };
    let mut candidate = target_expr.clone();
    for &(name, rhs) in subs {
        if !replace_ident_in_expr(&mut candidate, name, rhs) {
            return false;
        }
    }
    if is_plain_expr_stmt {
        if let Some(Some(new_stmt)) = try_fold_push_str_call(&candidate, ctx, shadowed) {
            *stmt = new_stmt;
            return true;
        }
    }
    if let Some(folded) = try_fold_nstr_and_str_expr(&candidate, ctx, shadowed) {
        *target_expr = folded;
        return true;
    }
    false
}

/// Rewrites `nstr_push_str(dst, $fs_k)` -> `dst.s += "<lit>"` (or drops if `lit` is empty)
/// and `nstr_push_str(dst, nstr_as_str(src))` -> `dst.s += src.s`.
fn rewrite_push_str_stmts(
    stmts: &mut Vec<Stmt>,
    ctx: &FatStrOptCtx,
    shadowed: &BTreeSet<String>,
) -> bool {
    if !ctx.has_nstr_push_str() {
        return false;
    }
    let mut changed = false;
    let mut i = 0;
    while i < stmts.len() {
        let replacement = match &stmts[i] {
            Stmt::ExprStmt(e) => try_fold_push_str_call(e, ctx, shadowed),
            _ => None,
        };
        match replacement {
            Some(None) => {
                stmts.remove(i);
                changed = true;
            }
            Some(Some(new_stmt)) => {
                stmts[i] = new_stmt;
                changed = true;
                i += 1;
            }
            None => i += 1,
        }
    }
    changed
}

/// Recognizes `buf = new Array(N).fill(0)` / `let buf = new Array(N).fill(0)` (`4 <= N <= 64`).
fn match_zero_array_alloc(stmt: &Stmt) -> Option<(String, bool, u32)> {
    let (name, is_decl, rhs) = match_simple_binding(stmt)?;
    let (new_arr, fill_args) = match_method_call(rhs, "fill")?;
    let [ArgOrElem::Value(fill_arg)] = fill_args else {
        return None;
    };
    if !is_zero_num(fill_arg) {
        return None;
    }
    let Expr::New(ctor, ctor_args) = new_arr else {
        return None;
    };
    let [ArgOrElem::Value(len_arg)] = ctor_args.as_slice() else {
        return None;
    };
    if !matches!(ctor.as_ref(), Expr::Ident(id) if id == "Array") {
        return None;
    }
    let n = exact_u32(len_arg)?;
    (4..=64).contains(&n).then(|| (name.to_owned(), is_decl, n))
}

/// Recognizes `res = encode_utf8(CHAR_LIT, { $b: buf, $o: 0, $l: N })` where `buf == expected_buf`.
fn match_encode_utf8_call(
    stmt: &Stmt,
    expected_buf: &str,
    expected_len: u32,
    ctx: &FatStrOptCtx,
    shadowed: &BTreeSet<String>,
) -> Option<(String, bool, char)> {
    let (name, is_decl, rhs) = match_simple_binding(stmt)?;
    let Expr::Call(callee, args) = rhs else {
        return None;
    };
    let Expr::Ident(fn_name) = callee.as_ref() else {
        return None;
    };
    let [ArgOrElem::Value(arg0), ArgOrElem::Value(arg1)] = args.as_slice() else {
        return None;
    };
    if shadowed.contains(fn_name) || !matches!(ctx.role_of(fn_name), Some(FatStrFnRole::EncodeUtf8))
    {
        return None;
    }
    let ch = char::from_u32(exact_u32(arg0)?)?;
    let (b, o) = match_positive_len_slot_obj(arg1)?;
    if !matches!(b, Expr::Ident(id) if id == expected_buf) || !is_zero_num(o) {
        return None;
    }
    let mut tmp = [0u8; 4];
    let needed = ch.encode_utf8(&mut tmp).len() as u32;
    (expected_len >= needed).then(|| (name.to_owned(), is_decl, ch))
}

enum NeedleCall<'a> {
    StartsWith(&'a Expr),
    EndsWith(&'a Expr),
    Eq { h: &'a Expr, h_first: bool },
}

fn classify_needle_call<'a>(
    callee: &Expr,
    args: &'a [ArgOrElem],
    target: &str,
    ctx: &FatStrOptCtx,
    shadowed: &BTreeSet<String>,
) -> Option<NeedleCall<'a>> {
    let Expr::Ident(fn_name) = callee else {
        return None;
    };
    let [ArgOrElem::Value(arg0), ArgOrElem::Value(arg1)] = args else {
        return None;
    };
    if shadowed.contains(fn_name) {
        return None;
    }
    let is_target = |e: &Expr| matches!(e, Expr::Ident(id) if id == target);
    match ctx.role_of(fn_name)? {
        FatStrFnRole::StrStartsWith if is_target(arg1) && is_pure_atom_or_prop(arg0) => {
            Some(NeedleCall::StartsWith(arg0))
        }
        FatStrFnRole::StrEndsWith if is_target(arg1) && is_pure_atom_or_prop(arg0) => {
            Some(NeedleCall::EndsWith(arg0))
        }
        FatStrFnRole::StrEq => {
            if is_target(arg1) && is_pure_atom_or_prop(arg0) {
                Some(NeedleCall::Eq {
                    h: arg0,
                    h_first: true,
                })
            } else if is_target(arg0) && is_pure_atom_or_prop(arg1) {
                Some(NeedleCall::Eq {
                    h: arg1,
                    h_first: false,
                })
            } else {
                None
            }
        }
        FatStrFnRole::NstrAsStr
        | FatStrFnRole::NstrFromStr
        | FatStrFnRole::NstrPushStr
        | FatStrFnRole::StrCmp { .. }
        | FatStrFnRole::StrStartsWith
        | FatStrFnRole::StrEndsWith
        | FatStrFnRole::EncodeUtf8 => None,
    }
}

/// Eliminates constant-char `encode_utf8_raw` scratch array allocations inside fat-slice functions
/// when `buf` is dead after `encode_utf8` and every use of `res` is `res.$l` or a read-only
/// `str_eq` / `str_starts_with` / `str_ends_with` call on a pure receiver.
fn fold_encode_utf8_const_char(
    stmts: &mut Vec<Stmt>,
    ctx: &FatStrOptCtx,
    shadowed: &BTreeSet<String>,
    fn_params: &BTreeSet<String>,
    fn_ident_uses: &HashMap<String, usize>,
) -> bool {
    struct UseValidator<'a> {
        target: &'a str,
        ctx: &'a FatStrOptCtx,
        shadowed: &'a BTreeSet<String>,
        valid_uses: usize,
        invalid: bool,
    }
    impl Visit for UseValidator<'_> {
        fn visit_assign_target(&mut self, target: &AssignTarget) {
            if self.invalid {
                return;
            }
            if matches!(target, AssignTarget::Ident(id) if id == self.target) {
                self.invalid = true;
                return;
            }
            walk_assign_target(self, target);
        }

        fn visit_expr(&mut self, expr: &Expr) {
            if self.invalid {
                return;
            }
            if ident_member(expr, ptr::LEN) == Some(self.target) {
                self.valid_uses += 1;
                return;
            }
            if let Expr::Call(callee, args) = expr {
                if let Some(call) =
                    classify_needle_call(callee, args, self.target, self.ctx, self.shadowed)
                {
                    self.valid_uses += 1;
                    let h = match call {
                        NeedleCall::StartsWith(h)
                        | NeedleCall::EndsWith(h)
                        | NeedleCall::Eq { h, .. } => h,
                    };
                    self.visit_expr(h);
                    return;
                }
            }
            if matches!(expr, Expr::Ident(id) if id == self.target) {
                self.invalid = true;
                return;
            }
            walk_expr(self, expr);
        }
    }

    struct UseRewriter<'a> {
        target: &'a str,
        bytes: &'a [u8],
        ctx: &'a FatStrOptCtx,
        shadowed: &'a BTreeSet<String>,
    }
    impl VisitMut for UseRewriter<'_> {
        fn visit_expr_mut(&mut self, expr: &mut Expr) {
            if ident_member(expr, ptr::LEN) == Some(self.target) {
                *expr = jsast::num(self.bytes.len() as f64);
                return;
            }
            if let Expr::Call(callee, args) = expr {
                if let Some(call) =
                    classify_needle_call(callee, args, self.target, self.ctx, self.shadowed)
                {
                    let fb_slice = FatStrSliceExpr::from_parts(
                        jsast::array(
                            self.bytes
                                .iter()
                                .map(|&b| jsast::num(f64::from(b)))
                                .collect(),
                        ),
                        jsast::num(0),
                        jsast::num(self.bytes.len() as f64),
                    )
                    .into_expr();
                    let (h, pred, fb_args) = match call {
                        NeedleCall::StartsWith(h) => {
                            (h, ByteSlicePred::StartsWith, vec![h.clone(), fb_slice])
                        }
                        NeedleCall::EndsWith(h) => {
                            (h, ByteSlicePred::EndsWith, vec![h.clone(), fb_slice])
                        }
                        NeedleCall::Eq { h, h_first } => (
                            h,
                            ByteSlicePred::Eq,
                            if h_first {
                                vec![h.clone(), fb_slice]
                            } else {
                                vec![fb_slice, h.clone()]
                            },
                        ),
                    };
                    let fb = jsast::call(callee.as_ref().clone(), fb_args);
                    let slice = FatStrSliceExpr::from_slice(h.clone());
                    if let Some(new_expr) = try_fold_const_byte_pred(&slice, self.bytes, pred, &fb)
                    {
                        *expr = new_expr;
                        return;
                    }
                }
            }
            walk_expr_mut(self, expr);
        }
    }

    let mut changed = false;
    let mut i = 0;
    while i < stmts.len() {
        let Some((buf_name, buf_is_decl, buf_len)) = match_zero_array_alloc(&stmts[i]) else {
            i += 1;
            continue;
        };
        let expected_buf_uses = if buf_is_decl { 1 } else { 2 };
        if fn_params.contains(&buf_name)
            || fn_ident_uses.get(&buf_name).copied().unwrap_or(0) != expected_buf_uses
        {
            i += 1;
            continue;
        }
        let Some(j) = next_real_stmt_idx(stmts, i + 1) else {
            i += 1;
            continue;
        };
        let Some((res_name, res_is_decl, ch)) =
            match_encode_utf8_call(&stmts[j], &buf_name, buf_len, ctx, shadowed)
        else {
            i += 1;
            continue;
        };
        if fn_params.contains(&res_name) || res_name == buf_name {
            i += 1;
            continue;
        }
        let mut utf8_buf = [0u8; 4];
        let utf8_bytes = ch.encode_utf8(&mut utf8_buf).as_bytes();
        if utf8_bytes.is_empty() || utf8_bytes.len() > 3 {
            i += 1;
            continue;
        }
        let mut validator = UseValidator {
            target: &res_name,
            ctx,
            shadowed,
            valid_uses: 0,
            invalid: false,
        };
        for stmt in &stmts[j + 1..] {
            validator.visit_stmt(stmt);
            if validator.invalid {
                break;
            }
        }
        let total_res_uses = fn_ident_uses.get(&res_name).copied().unwrap_or(0);
        let lhs_count = usize::from(!res_is_decl);
        if validator.invalid
            || validator.valid_uses == 0
            || validator.valid_uses + lhs_count != total_res_uses
        {
            i += 1;
            continue;
        }
        let mut rewriter = UseRewriter {
            target: &res_name,
            bytes: utf8_bytes,
            ctx,
            shadowed,
        };
        rewriter.visit_stmts_mut(&mut stmts[j + 1..]);
        stmts.remove(j);
        stmts.remove(i);
        changed = true;
    }
    changed
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_ctx() -> FatStrOptCtx {
        let mut ctx = FatStrOptCtx::default();
        ctx.fn_roles
            .insert("as_str".to_owned(), FatStrFnRole::NstrAsStr);
        ctx.fn_roles
            .insert("push_str".to_owned(), FatStrFnRole::NstrPushStr);
        ctx.fn_roles
            .insert("str_eq".to_owned(), FatStrFnRole::StrEq);
        ctx
    }

    #[test]
    fn stmt_mutates_src_before_use_scans_expr_stmt_and_return_subexpressions() {
        let src = jsast::id("src");
        let assign_src_s = jsast::assign(
            AssignTarget::member(jsast::id("src"), "s"),
            jsast::string("x"),
        );

        // Mutating comma subexpression inside ExprStmt call arg -> MUST return true.
        let mut_expr_stmt = Stmt::ExprStmt(jsast::call(
            jsast::id("push_str"),
            vec![
                Expr::Seq(vec![assign_src_s.clone(), jsast::id("dst")]),
                jsast::id("t"),
            ],
        ));
        assert!(stmt_mutates_src_before_use(&mut_expr_stmt, &src));

        // Nested call inside ExprStmt arg -> MUST return true.
        let call_arg_stmt = Stmt::ExprStmt(jsast::call(
            jsast::id("push_str"),
            vec![
                jsast::call(jsast::id("mutate"), vec![jsast::id("src")]),
                jsast::id("t"),
            ],
        ));
        assert!(stmt_mutates_src_before_use(&call_arg_stmt, &src));

        // Mutating comma subexpression inside Return -> MUST return true.
        let mut_ret_stmt = Stmt::Return(Some(jsast::call(
            jsast::id("str_eq"),
            vec![
                Expr::Seq(vec![assign_src_s, jsast::id("other")]),
                jsast::id("t"),
            ],
        )));
        assert!(stmt_mutates_src_before_use(&mut_ret_stmt, &src));

        // Pure consumer call `push_str(dst, t)` -> returns false and folds cleanly.
        let pure_stmt = Stmt::ExprStmt(jsast::call(
            jsast::id("push_str"),
            vec![jsast::id("dst"), jsast::id("t")],
        ));
        assert!(!stmt_mutates_src_before_use(&pure_stmt, &src));

        let ctx = mk_ctx();
        let shadowed = BTreeSet::new();
        let params = BTreeSet::from(["src".to_owned(), "dst".to_owned(), "other".to_owned()]);

        let mut blocked = vec![
            jsast::let_(
                "t",
                jsast::call(jsast::id("as_str"), vec![jsast::id("src")]),
            ),
            mut_expr_stmt,
        ];
        let blocked_uses = tally_ident_mentions(&blocked);
        assert!(!fold_nstr_as_str_temps(
            &mut blocked,
            &ctx,
            &shadowed,
            &params,
            &blocked_uses,
        ));

        let mut allowed = vec![
            jsast::let_(
                "t",
                jsast::call(jsast::id("as_str"), vec![jsast::id("src")]),
            ),
            pure_stmt,
        ];
        let allowed_uses = tally_ident_mentions(&allowed);
        assert!(fold_nstr_as_str_temps(
            &mut allowed,
            &ctx,
            &shadowed,
            &params,
            &allowed_uses,
        ));
        let printed = jsast::stmt_to_string(&Stmt::Block(allowed));
        assert!(printed.contains("dst.s += src.s;"), "{printed}");

        // When `track_string_capacity` is enabled, folded pushes must route through `__rt.nstr_push`.
        let mut tracked_ctx = mk_ctx();
        tracked_ctx.track_string_capacity = true;
        tracked_ctx
            .const_bytes
            .insert("$fs_hi".to_owned(), "foobar".to_owned());
        let mut tracked_from_str = vec![
            jsast::let_(
                "t",
                jsast::call(jsast::id("as_str"), vec![jsast::id("src")]),
            ),
            Stmt::ExprStmt(jsast::call(
                jsast::id("push_str"),
                vec![jsast::id("dst"), jsast::id("t")],
            )),
        ];
        let tracked_uses = tally_ident_mentions(&tracked_from_str);
        assert!(fold_nstr_as_str_temps(
            &mut tracked_from_str,
            &tracked_ctx,
            &shadowed,
            &params,
            &tracked_uses,
        ));
        let tracked_printed = jsast::stmt_to_string(&Stmt::Block(tracked_from_str));
        assert!(
            tracked_printed.contains("__rt.nstr_push(dst, src.s);"),
            "{tracked_printed}"
        );
        let mut tracked_lit = vec![Stmt::ExprStmt(jsast::call(
            jsast::id("push_str"),
            vec![jsast::id("dst"), jsast::id("$fs_hi")],
        ))];
        assert!(rewrite_push_str_stmts(
            &mut tracked_lit,
            &tracked_ctx,
            &shadowed
        ));
        let tracked_lit_printed = jsast::stmt_to_string(&Stmt::Block(tracked_lit));
        assert!(
            tracked_lit_printed.contains("__rt.nstr_push(dst, \"foobar\");"),
            "{tracked_lit_printed}"
        );
    }
}
