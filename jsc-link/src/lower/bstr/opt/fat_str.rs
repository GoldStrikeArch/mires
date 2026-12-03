//! Post-lowering AST optimizations for selective fat-slice (`fat_str = true`) items when
//! `js-str=bytes` and `opts.is_optimized()` are active.
//!
//! Operates strictly on lowered JS ASTs without changing `&str` pointer/offset provenance:
//! - Rewrites inline `__rt.str_bytes("lit")` to `__rt.bstr_bytes(byte_string("lit"))` so
//!   constant `&str` buffers are `Uint8Array`-backed (enabling `ArrayBuffer.isView` fast paths
//!   in `__rt.addr_diff`, `copy_nonoverlapping`, and `_bstr_src` zero-copy `bstr_of` slicing).
//! - Folds `__rt.sfp(...)` double-allocations (`{ $b, $o }` wrapped by `sfp`) into single
//!   `{ $b, $o, $l }` literals guarded by `typeof B === "object" && B !== null`.
//! - Folds inline `__rt.addr_diff({ $b: B1, $o: O1 }, { $b: B2, $o: O2 })` without allocating
//!   temporary `{ $b, $o }` objects.
//! - Folds decoupled universal `NativeString` (`{ s, cap }`) + fat-slice `&str` roundtrips
//!   (`nstr_from_str($fs_k)`, `nstr_from_str(nstr_as_str(s))`, `nstr_push_str(dst, $fs_k)`,
//!   `nstr_push_str(dst, nstr_as_str(s))`, `str_eq`/`str_cmp`/`str_starts_with`/`str_ends_with`
//!   on `nstr_as_str(...)` or tiny constant needles `$fs_k`).

use std::collections::{BTreeMap, BTreeSet};

use rcgjs_object::ptr;

use crate::jsast::{self, walk_expr_mut, walk_stmt_mut, BinOp, CompoundOp, Expr, Stmt, VisitMut};

use super::super::super::js::ast_util::{expr_has_side_effect, rt_member};
use super::super::byte_string;

/// Whole-program metadata supplied by `driver.rs` for fat-str post-lowering AST rewrites.
#[derive(Clone, Debug, Default)]
pub struct FatStrOptCtx {
    /// Hoisted fat-str constant bindings (`$fs...` -> Latin-1 byte string of UTF-8 bytes).
    pub const_bytes: BTreeMap<String, String>,
    /// True when `!byte_views.raw_byte_derefs && !heap.non_rc_raw_alloc_reachable`, so plain
    /// fat-slice `Uint8Array` buffers are never byte-retyped views.
    pub fast_direct_bytes: bool,
    /// Resolved JS function names for `NativeStrAsStr` / `StringAsStr`.
    pub nstr_as_str: BTreeSet<String>,
    /// Resolved JS function names for `NativeStrFromStr`.
    pub nstr_from_str: BTreeSet<String>,
    /// Resolved JS function names for `NativeStrPushStr`.
    pub nstr_push_str: BTreeSet<String>,
    /// Resolved JS function names for `BstrEq`.
    pub str_eq: BTreeSet<String>,
    /// Resolved JS function names for `BstrCmp` mapped to `(Less, Equal, Greater)` enum values.
    pub str_cmp: BTreeMap<String, (Expr, Expr, Expr)>,
    /// Resolved JS function names for `BstrStartsWith`.
    pub str_starts_with: BTreeSet<String>,
    /// Resolved JS function names for `BstrEndsWith`.
    pub str_ends_with: BTreeSet<String>,
    /// Shared vtable / fn-ptr identifier remappings (`orig` -> `orig$fstr`) inside `fat_str = true` items.
    pub vtable_remaps: BTreeMap<String, String>,
    /// Authenticated `core::char::encode_utf8_raw*` function names (and `$fstr` clones).
    pub encode_utf8: BTreeSet<String>,
}

/// Rewrites `__rt.box(x)` -> `{ $b: [x], $o: 0 }` when whole-program heap analysis proves
/// no live code can observe `_boxes` WeakMap tracking.
pub fn rewrite_plain_boxes(stmt: &mut Stmt) {
    struct PlainBoxRewriter;
    impl VisitMut for PlainBoxRewriter {
        fn visit_expr_mut(&mut self, expr: &mut Expr) {
            walk_expr_mut(self, expr);
            let Expr::Call(callee, args) = expr else {
                return;
            };
            if rt_member(callee) == Some("box") && args.len() == 1 {
                let inner = args.remove(0);
                *expr = jsast::object_of(vec![
                    (ptr::BUF, jsast::array(vec![inner])),
                    (ptr::OFF, jsast::num(0)),
                ]);
            }
        }
    }
    PlainBoxRewriter.visit_stmt_mut(stmt);
}

/// Applies fat-str AST rewrites and folds to one lowered declaration in place.
pub fn rewrite_decl(stmt: &mut Stmt, ctx: &FatStrOptCtx) {
    FatStrRewriter {
        ctx,
        shadowed: BTreeSet::new(),
        fn_params: BTreeSet::new(),
        fn_ident_uses: BTreeMap::new(),
    }
    .visit_stmt_mut(stmt);
}

/// Rewrites `__rt.bytes_str(b, o, l)` -> `__rt.bstr_of(b, o, l)` inside a statement slice.
///
/// Used by `driver.rs` on committed `NativeMap` bodies when `fat_str && native_string_enabled`:
/// `NativeMap` stores `String` keys as Latin-1 byte strings (`arg.s`), so `KeyLowering::FatStrRef`
/// must extract raw byte strings (`bstr_of`) rather than UTF-16 strings (`bytes_str`) so non-ASCII
/// keys match identically.
pub fn rewrite_bytes_str_to_bstr_of(stmts: &mut [Stmt]) {
    struct BytesStrToBstrOf;
    impl VisitMut for BytesStrToBstrOf {
        fn visit_expr_mut(&mut self, expr: &mut Expr) {
            walk_expr_mut(self, expr);
            if let Expr::Call(callee, args) = expr {
                if rt_member(callee) == Some("bytes_str") && args.len() == 3 {
                    **callee = jsast::member(jsast::id("__rt"), "bstr_of");
                }
            }
        }
    }
    let mut pass = BytesStrToBstrOf;
    for stmt in stmts {
        pass.visit_stmt_mut(stmt);
    }
}

struct FatStrRewriter<'a> {
    ctx: &'a FatStrOptCtx,
    shadowed: BTreeSet<String>,
    fn_params: BTreeSet<String>,
    fn_ident_uses: BTreeMap<String, usize>,
}

impl VisitMut for FatStrRewriter<'_> {
    fn visit_stmt_mut(&mut self, stmt: &mut Stmt) {
        if let Stmt::FunctionDecl { params, body, .. } = stmt {
            let prev = std::mem::take(&mut self.shadowed);
            let prev_params = std::mem::take(&mut self.fn_params);
            let prev_uses = std::mem::take(&mut self.fn_ident_uses);
            let mut fn_shadowed: BTreeSet<String> = params.iter().cloned().collect();
            super::collect_fn_locals(body, &mut fn_shadowed);
            self.fn_params = params.iter().cloned().collect();
            self.shadowed = fn_shadowed;
            self.fn_ident_uses = collect_ident_counts_in_stmts(body);
            self.visit_block_stmts(body);
            self.shadowed = prev;
            self.fn_params = prev_params;
            self.fn_ident_uses = prev_uses;
            return;
        }
        match stmt {
            Stmt::Block(stmts) | Stmt::LoopForever(_, stmts) => self.visit_block_stmts(stmts),
            Stmt::If(cond, then_branch, else_branch) => {
                self.visit_expr_mut(cond);
                self.visit_block_stmts(then_branch);
                if let Some(el) = else_branch {
                    self.visit_block_stmts(el);
                }
            }
            Stmt::While(cond, body) => {
                self.visit_expr_mut(cond);
                self.visit_block_stmts(body);
            }
            Stmt::Labeled(_, inner) => self.visit_stmt_mut(inner),
            Stmt::Switch(discriminant, cases) => {
                self.visit_expr_mut(discriminant);
                for case in cases {
                    for test in &mut case.tests {
                        self.visit_expr_mut(test);
                    }
                    self.visit_block_stmts(&mut case.body);
                }
            }
            Stmt::TryCatch { body, handler, .. } => {
                self.visit_block_stmts(body);
                self.visit_block_stmts(handler);
            }
            _ => walk_stmt_mut(self, stmt),
        }
    }

    fn visit_expr_mut(&mut self, expr: &mut Expr) {
        if let Expr::Ident(name) = expr {
            if !self.shadowed.contains(name) {
                if let Some(remapped) = self.ctx.vtable_remaps.get(name) {
                    *name = remapped.clone();
                }
            }
            return;
        }
        walk_expr_mut(self, expr);
        if rewrite_inline_str_bytes(expr) {
            return;
        }
        if let Some(folded) = try_fold_nstr_and_str_expr(expr, self.ctx, &self.shadowed) {
            *expr = folded;
            return;
        }
        if let Some(folded) = try_fold_sfp(expr) {
            *expr = folded;
            return;
        }
        if self.ctx.fast_direct_bytes {
            if let Some(folded) = try_fold_inline_addr_diff(expr, &self.shadowed) {
                *expr = folded;
            }
        }
    }
}

impl FatStrRewriter<'_> {
    fn visit_block_stmts(&mut self, stmts: &mut Vec<Stmt>) {
        if !self.ctx.encode_utf8.is_empty() && self.ctx.fast_direct_bytes {
            fold_encode_utf8_const_char(
                stmts,
                self.ctx,
                &self.shadowed,
                &self.fn_params,
                &self.fn_ident_uses,
            );
        }
        for stmt in stmts.iter_mut() {
            self.visit_stmt_mut(stmt);
        }
        if !self.ctx.nstr_as_str.is_empty()
            || !self.ctx.nstr_push_str.is_empty()
            || !self.ctx.const_bytes.is_empty()
        {
            fold_nstr_as_str_temps(
                stmts,
                self.ctx,
                &self.shadowed,
                &self.fn_params,
                &self.fn_ident_uses,
            );
            rewrite_push_str_stmts(stmts, self.ctx, &self.shadowed);
        }
    }
}

/// Rewrites `__rt.str_bytes("text")` -> `__rt.bstr_bytes(byte_string("text"))` so constant
/// `&str` literals use `Uint8Array` buffers and populate `_bstr_src`, and rewrites
/// `__rt.parse_{f32,f64}(__rt.bytes_str(b, o, l))` -> `__rt.parse_{f32,f64}(__rt.bstr_of(b, o, l))`.
fn rewrite_inline_str_bytes(expr: &mut Expr) -> bool {
    let Expr::Call(callee, args) = expr else {
        return false;
    };
    if matches!(rt_member(callee), Some("str_bytes" | "str_bytes_mut")) && args.len() == 1 {
        let target = if rt_member(callee) == Some("str_bytes_mut") {
            "bstr_bytes_mut"
        } else {
            "bstr_bytes"
        };
        if let Expr::Str(text) = &args[0] {
            let encoded = byte_string(text);
            **callee = jsast::member(jsast::id("__rt"), target);
            args[0] = Expr::Str(encoded);
            return true;
        }
    }
    if matches!(rt_member(callee), Some("parse_f64" | "parse_f32")) && args.len() == 1 {
        if let Expr::Call(inner_callee, inner_args) = &mut args[0] {
            if rt_member(inner_callee) == Some("bytes_str") && inner_args.len() == 3 {
                **inner_callee = jsast::member(jsast::id("__rt"), "bstr_of");
                return true;
            }
        }
    }
    false
}

/// Whether `expr` is a pure identifier or 1-hop property read (`a` or `a.b`) safe to evaluate
/// multiple times without side effects or code bloat.
fn is_pure_atom_or_prop(expr: &Expr) -> bool {
    match expr {
        Expr::Ident(_) => true,
        Expr::Member(obj, _) => matches!(obj.as_ref(), Expr::Ident(_)),
        _ => false,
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
        | Expr::RawNum(_)
        | Expr::Bool(_)
        | Expr::Str(_)
        | Expr::Null
        | Expr::Undefined
        | Expr::BigInt(_) => Some(rem),
        Expr::Member(a, _) | Expr::Unary(_, a) => expr_node_budget(a, rem),
        Expr::Index(a, b) | Expr::Binary(_, a, b) => {
            let rem = expr_node_budget(a, rem)?;
            expr_node_budget(b, rem)
        }
        Expr::Cond(c, t, f) => {
            let rem = expr_node_budget(c, rem)?;
            let rem = expr_node_budget(t, rem)?;
            expr_node_budget(f, rem)
        }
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
    if shadowed.contains(name) {
        return None;
    }
    ctx.const_bytes.get(name).map(String::as_str)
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
    if args.len() == 1 && !shadowed.contains(name) && ctx.nstr_as_str.contains(name) {
        Some(&args[0])
    } else {
        None
    }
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

    // `nstr_from_str($fs_k)` -> `{ s: "<lit>", cap: N }`
    // `nstr_from_str(nstr_as_str(src))` -> `{ s: src.s, cap: src.s.length }`
    if ctx.nstr_from_str.contains(name) && args.len() == 1 {
        if let Some(lit) = match_const_fat_str(&args[0], ctx, shadowed) {
            let byte_len = lit.chars().count();
            return Some(jsast::object_of(vec![
                ("s", jsast::string(lit)),
                ("cap", jsast::num(byte_len as f64)),
            ]));
        }
        if let Some(src) = match_nstr_as_str_call(&args[0], ctx, shadowed) {
            if is_pure_atom_or_prop(src) {
                let s_field = jsast::member(src.clone(), "s");
                return Some(jsast::object_of(vec![
                    ("s", s_field.clone()),
                    ("cap", jsast::member(s_field, "length")),
                ]));
            }
        }
    }

    // `str_eq(...)`
    if ctx.str_eq.contains(name) && args.len() == 2 {
        let a_str = match_nstr_as_str_call(&args[0], ctx, shadowed);
        let b_str = match_nstr_as_str_call(&args[1], ctx, shadowed);
        let a_lit = match_const_fat_str(&args[0], ctx, shadowed);
        let b_lit = match_const_fat_str(&args[1], ctx, shadowed);
        match (a_str, b_str, a_lit, b_lit) {
            (Some(a), Some(b), _, _) => {
                return Some(jsast::binary(
                    BinOp::StrictEq,
                    jsast::member(a.clone(), "s"),
                    jsast::member(b.clone(), "s"),
                ));
            }
            (Some(a), None, _, Some(lit)) => {
                return Some(jsast::binary(
                    BinOp::StrictEq,
                    jsast::member(a.clone(), "s"),
                    jsast::string(lit),
                ));
            }
            (None, Some(b), Some(lit), _) => {
                return Some(jsast::binary(
                    BinOp::StrictEq,
                    jsast::string(lit),
                    jsast::member(b.clone(), "s"),
                ));
            }
            (None, None, None, Some(lit))
                if ctx.fast_direct_bytes && is_pure_atom_or_prop(&args[0]) =>
            {
                return try_fold_const_eq_fat_slice(&args[0], lit, expr);
            }
            (None, None, Some(lit), None)
                if ctx.fast_direct_bytes && is_pure_atom_or_prop(&args[1]) =>
            {
                return try_fold_const_eq_fat_slice(&args[1], lit, expr);
            }
            _ => {}
        }
    }

    // `str_cmp(...)`
    if let Some((less, equal, greater)) = ctx.str_cmp.get(name) {
        if args.len() == 2 {
            let a_str = match_nstr_as_str_call(&args[0], ctx, shadowed);
            let b_str = match_nstr_as_str_call(&args[1], ctx, shadowed);
            let a_lit = match_const_fat_str(&args[0], ctx, shadowed);
            let b_lit = match_const_fat_str(&args[1], ctx, shadowed);
            let pair = match (a_str, b_str, a_lit, b_lit) {
                (Some(a), Some(b), _, _) if is_pure_atom_or_prop(a) && is_pure_atom_or_prop(b) => {
                    Some((jsast::member(a.clone(), "s"), jsast::member(b.clone(), "s")))
                }
                (Some(a), None, _, Some(lit)) if is_pure_atom_or_prop(a) => {
                    Some((jsast::member(a.clone(), "s"), jsast::string(lit)))
                }
                (None, Some(b), Some(lit), _) if is_pure_atom_or_prop(b) => {
                    Some((jsast::string(lit), jsast::member(b.clone(), "s")))
                }
                _ => None,
            };
            if let Some((lhs, rhs)) = pair {
                return Some(jsast::cond(
                    jsast::binary(BinOp::Lt, lhs.clone(), rhs.clone()),
                    less.clone(),
                    jsast::cond(
                        jsast::binary(BinOp::StrictEq, lhs, rhs),
                        equal.clone(),
                        greater.clone(),
                    ),
                ));
            }
        }
    }

    // `str_starts_with(h, needle)` / `str_ends_with(h, needle)`
    let is_starts = ctx.str_starts_with.contains(name);
    let is_ends = !is_starts && ctx.str_ends_with.contains(name);
    if (is_starts || is_ends) && args.len() == 2 {
        let method = if is_starts { "startsWith" } else { "endsWith" };
        let h_str = match_nstr_as_str_call(&args[0], ctx, shadowed);
        let n_str = match_nstr_as_str_call(&args[1], ctx, shadowed);
        let n_lit = match_const_fat_str(&args[1], ctx, shadowed);
        match (h_str, n_str, n_lit) {
            (Some(h), Some(n), _) => {
                return Some(jsast::method_call(
                    jsast::member(h.clone(), "s"),
                    method,
                    vec![jsast::member(n.clone(), "s")],
                ));
            }
            (Some(h), None, Some(lit)) => {
                return Some(jsast::method_call(
                    jsast::member(h.clone(), "s"),
                    method,
                    vec![jsast::string(lit)],
                ));
            }
            (None, None, Some(lit)) if ctx.fast_direct_bytes && is_pure_atom_or_prop(&args[0]) => {
                return try_fold_const_prefix_suffix(&args[0], lit, is_starts, expr);
            }
            _ => {}
        }
    }

    None
}

fn byte_match_chain(h: &Expr, base_off: Expr, bytes: &[u8]) -> Expr {
    let buf = jsast::member(h.clone(), ptr::BUF);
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

fn try_fold_const_eq_fat_slice(h: &Expr, lit: &str, fallback: &Expr) -> Option<Expr> {
    let bytes: Vec<u8> = lit.chars().map(|c| c as u8).collect();
    if bytes.is_empty() {
        return Some(jsast::binary(
            BinOp::StrictEq,
            jsast::member(h.clone(), ptr::LEN),
            jsast::num(0),
        ));
    }
    if bytes.len() > 4 {
        return None;
    }
    let len_ok = jsast::binary(
        BinOp::StrictEq,
        jsast::member(h.clone(), ptr::LEN),
        jsast::num(bytes.len() as f64),
    );
    let bytes_ok = byte_match_chain(h, jsast::member(h.clone(), ptr::OFF), &bytes);
    let unscaled = jsast::binary(
        BinOp::StrictEq,
        jsast::member(h.clone(), ptr::SCALE),
        jsast::undefined(),
    );
    Some(jsast::cond(
        unscaled,
        jsast::binary(BinOp::And, len_ok, bytes_ok),
        fallback.clone(),
    ))
}

fn try_fold_const_prefix_suffix(
    h: &Expr,
    lit: &str,
    is_starts: bool,
    fallback: &Expr,
) -> Option<Expr> {
    let bytes: Vec<u8> = lit.chars().map(|c| c as u8).collect();
    if bytes.is_empty() {
        return Some(jsast::boolean(true));
    }
    if bytes.len() > 3 {
        return None;
    }
    let len_ok = jsast::binary(
        BinOp::Ge,
        jsast::member(h.clone(), ptr::LEN),
        jsast::num(bytes.len() as f64),
    );
    let base_off = if is_starts {
        jsast::member(h.clone(), ptr::OFF)
    } else {
        jsast::binary(
            BinOp::Sub,
            jsast::binary(
                BinOp::Add,
                jsast::member(h.clone(), ptr::OFF),
                jsast::member(h.clone(), ptr::LEN),
            ),
            jsast::num(bytes.len() as f64),
        )
    };
    let bytes_ok = byte_match_chain(h, base_off, &bytes);
    let unscaled = jsast::binary(
        BinOp::StrictEq,
        jsast::member(h.clone(), ptr::SCALE),
        jsast::undefined(),
    );
    Some(jsast::cond(
        unscaled,
        jsast::binary(BinOp::And, len_ok, bytes_ok),
        fallback.clone(),
    ))
}

/// Extracts `(buf, off)` from a plain `{ $b: B, $o: O }` or `{ $b: B, $o: O, $l: L }` object
/// literal with no extra pointer metadata flags (`$s`, `$es`, `$w`, `$f`, `$pr`, `$pv`).
fn match_plain_slot_obj(expr: &Expr) -> Option<(&Expr, &Expr)> {
    let Expr::Object(fields) = expr else {
        return None;
    };
    if fields.len() != 2 && fields.len() != 3 {
        return None;
    }
    let mut b = None;
    let mut o = None;
    for (k, v) in fields {
        if k == ptr::BUF {
            b = Some(v);
        } else if k == ptr::OFF {
            o = Some(v);
        } else if k == ptr::LEN {
            // Ignored by `sfp` (overwritten with the new length) and `addr_diff`.
        } else {
            return None;
        }
    }
    b.zip(o)
}

/// Extracts `(buf, off)` from a 3-key `{ $b: B, $o: O, $l: N }` object literal whose `$l` is a
/// positive finite numeric literal (`N >= 1`), which only originates from a non-empty array/slice
/// whose `$b` is unconditionally a live JS Array or TypedArray object.
fn match_positive_len_slot_obj(expr: &Expr) -> Option<(&Expr, &Expr)> {
    let Expr::Object(fields) = expr else {
        return None;
    };
    if fields.len() != 3 {
        return None;
    }
    let mut b = None;
    let mut o = None;
    let mut pos_len = false;
    for (k, v) in fields {
        if k == ptr::BUF {
            b = Some(v);
        } else if k == ptr::OFF {
            o = Some(v);
        } else if k == ptr::LEN {
            if let Expr::Num(n) = v {
                pos_len = *n >= 1.0 && n.is_finite();
            }
        } else {
            return None;
        }
    }
    if pos_len {
        b.zip(o)
    } else {
        None
    }
}

/// Simplifies `d === 0 ? base : base + d` -> `base + d` and `d === 0 ? 0 : d` -> `d`.
fn simplify_cond_offset(cond: &Expr, then_off: &Expr, else_off: &Expr) -> Expr {
    if let Expr::Binary(BinOp::StrictEq, l, r) = cond {
        let zero_var = match (l.as_ref(), r.as_ref()) {
            (Expr::Ident(v), Expr::Num(n)) | (Expr::Num(n), Expr::Ident(v)) if *n == 0.0 => {
                Some(v.as_str())
            }
            _ => None,
        };
        if let Some(var) = zero_var {
            if matches!(then_off, Expr::Num(n) if *n == 0.0)
                && matches!(else_off, Expr::Ident(v) if v == var)
            {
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
    let Expr::Call(callee, args) = expr else {
        return None;
    };
    if rt_member(callee) != Some("sfp") || args.len() != 2 {
        return None;
    }
    let len = &args[1];
    if let Some((b, o)) = match_positive_len_slot_obj(&args[0]) {
        return Some(jsast::object_of(vec![
            (ptr::BUF, b.clone()),
            (ptr::OFF, o.clone()),
            (ptr::LEN, len.clone()),
        ]));
    }
    if let Expr::Cond(cond, t, f) = &args[0] {
        if is_pure_simple(cond)
            && (match_positive_len_slot_obj(t).is_some()
                || match_positive_len_slot_obj(f).is_some())
        {
            if let (Some((b1, o1)), Some((b2, o2))) =
                (match_plain_slot_obj(t), match_plain_slot_obj(f))
            {
                if b1 == b2 && is_pure_simple(b1) && is_pure_simple(o1) && is_pure_simple(o2) {
                    let off = simplify_cond_offset(cond, o1, o2);
                    return Some(jsast::object_of(vec![
                        (ptr::BUF, b1.clone()),
                        (ptr::OFF, off),
                        (ptr::LEN, len.clone()),
                    ]));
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
            jsast::unary(jsast::UnOp::TypeOf, buf.clone()),
            jsast::string("object"),
        ),
        jsast::binary(BinOp::StrictNe, buf, jsast::null()),
    )
}

/// Folds `__rt.sfp(...)` double-allocations:
/// - Positive-length 3-key literals fold unconditionally via [`try_fold_positive_len_sfp`].
/// - `__rt.sfp({ $b: B, $o: O }, L)` ->
///   `typeof B === "object" && B !== null ? { $b: B, $o: O, $l: L } : __rt.sfp({ $b: B, $o: O }, L)`
/// - `__rt.sfp(cond ? { $b: B, $o: O1 } : { $b: B, $o: O2 }, L)` ->
///   `typeof B === "object" && B !== null ? { $b: B, $o: off, $l: L } : __rt.sfp({ $b: B, $o: off }, L)`
/// - `__rt.sfp(cond ? x : { $b: x.$b, $o: O2 }, L)` (and symmetric) ->
///   `x && typeof x.$b === "object" && x.$b !== null ? { $b: x.$b, $o: off, $l: L } : __rt.sfp(...)`
fn try_fold_sfp(expr: &Expr) -> Option<Expr> {
    if let Some(folded) = try_fold_positive_len_sfp(expr) {
        return Some(folded);
    }
    let Expr::Call(callee, args) = expr else {
        return None;
    };
    if rt_member(callee) != Some("sfp") || args.len() != 2 {
        return None;
    }
    let len = &args[1];
    if !is_pure_simple(len) {
        return None;
    }
    match &args[0] {
        obj if match_plain_slot_obj(obj).is_some() => {
            let (b, o) = match_plain_slot_obj(obj)?;
            if !is_pure_atom_or_prop(b) || !is_pure_simple(o) {
                return None;
            }
            let fast = jsast::object_of(vec![
                (ptr::BUF, b.clone()),
                (ptr::OFF, o.clone()),
                (ptr::LEN, len.clone()),
            ]);
            Some(jsast::cond(
                is_object_non_null(b.clone()),
                fast,
                expr.clone(),
            ))
        }
        Expr::Cond(cond, t, f) if is_pure_simple(cond) => {
            if let (Some((b1, o1)), Some((b2, o2))) =
                (match_plain_slot_obj(t), match_plain_slot_obj(f))
            {
                if b1 == b2 && is_pure_atom_or_prop(b1) && is_pure_simple(o1) && is_pure_simple(o2)
                {
                    let off = simplify_cond_offset(cond, o1, o2);
                    let fast = jsast::object_of(vec![
                        (ptr::BUF, b1.clone()),
                        (ptr::OFF, off.clone()),
                        (ptr::LEN, len.clone()),
                    ]);
                    let fallback = jsast::rt_call(
                        "sfp",
                        vec![
                            jsast::object_of(vec![(ptr::BUF, b1.clone()), (ptr::OFF, off)]),
                            len.clone(),
                        ],
                    );
                    return Some(jsast::cond(is_object_non_null(b1.clone()), fast, fallback));
                }
            }
            // `cond ? x : { $b: x.$b, $o: O2 }` or `cond ? { $b: x.$b, $o: O1 } : x`
            let matched = match (t.as_ref(), f.as_ref()) {
                (Expr::Ident(x), other) => {
                    let (b, o2) = match_plain_slot_obj(other)?;
                    let x_buf = jsast::member(jsast::id(x.clone()), ptr::BUF);
                    if b == &x_buf && is_pure_simple(o2) {
                        let x_off = jsast::member(jsast::id(x.clone()), ptr::OFF);
                        Some((x.as_str(), x_buf, simplify_cond_offset(cond, &x_off, o2)))
                    } else {
                        None
                    }
                }
                (other, Expr::Ident(x)) => {
                    let (b, o1) = match_plain_slot_obj(other)?;
                    let x_buf = jsast::member(jsast::id(x.clone()), ptr::BUF);
                    if b == &x_buf && is_pure_simple(o1) {
                        let x_off = jsast::member(jsast::id(x.clone()), ptr::OFF);
                        Some((
                            x.as_str(),
                            x_buf,
                            jsast::cond(cond.as_ref().clone(), o1.clone(), x_off),
                        ))
                    } else {
                        None
                    }
                }
                _ => None,
            };
            if let Some((x, x_buf, off)) = matched {
                let guard =
                    jsast::binary(BinOp::And, jsast::id(x), is_object_non_null(x_buf.clone()));
                let fast = jsast::object_of(vec![
                    (ptr::BUF, x_buf),
                    (ptr::OFF, off),
                    (ptr::LEN, len.clone()),
                ]);
                return Some(jsast::cond(guard, fast, expr.clone()));
            }
            None
        }
        _ => None,
    }
}

/// Folds `__rt.addr_diff({ $b: B1, $o: O1 }, { $b: B2, $o: O2 })` when both arguments are plain
/// 2-key `{ $b, $o }` object literals (zero extra pointer flags), avoiding both temporary object
/// allocations and the runtime call on `Uint8Array` buffers.
/// Folds `__rt.addr_diff({ $b: B1, $o: O1 }, { $b: B2, $o: O2 })` when both arguments are plain
/// `{ $b, $o }` / `{ $b, $o, $l }` object literals (zero extra pointer flags), avoiding both
/// temporary object allocations and the runtime call on `Uint8Array` buffers.
fn try_fold_inline_addr_diff(expr: &Expr, shadowed: &BTreeSet<String>) -> Option<Expr> {
    if shadowed.contains("ArrayBuffer") || shadowed.contains("Uint8Array") {
        return None;
    }
    let Expr::Call(callee, args) = expr else {
        return None;
    };
    if rt_member(callee) != Some("addr_diff") || args.len() != 2 {
        return None;
    }
    let (b1, o1) = match_plain_slot_obj(&args[0])?;
    let (b2, o2) = match_plain_slot_obj(&args[1])?;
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
    let fast = jsast::binary(
        BinOp::UShr,
        jsast::binary(BinOp::Sub, o1.clone(), o2.clone()),
        jsast::num(0),
    );
    Some(jsast::cond(guard, fast, expr.clone()))
}

/// Counts free identifier references to `target` inside a statement list.
fn count_ident_uses_in_stmts(stmts: &[Stmt], target: &str) -> usize {
    stmts
        .iter()
        .map(|s| count_ident_uses_in_stmt(s, target))
        .sum()
}

fn count_ident_uses_in_stmt(stmt: &Stmt, target: &str) -> usize {
    struct IdentCounter<'a> {
        target: &'a str,
        count: usize,
    }
    impl crate::jsast::Visit for IdentCounter<'_> {
        fn visit_expr(&mut self, expr: &Expr) {
            if let Expr::Ident(n) = expr {
                if n == self.target {
                    self.count += 1;
                }
            }
            crate::jsast::walk_expr(self, expr);
        }
    }
    let mut c = IdentCounter { target, count: 0 };
    crate::jsast::Visit::visit_stmt(&mut c, stmt);
    c.count
}

fn count_ident_uses_in_expr(expr: &Expr, target: &str) -> usize {
    struct IdentCounter<'a> {
        target: &'a str,
        count: usize,
    }
    impl crate::jsast::Visit for IdentCounter<'_> {
        fn visit_expr(&mut self, expr: &Expr) {
            if let Expr::Ident(n) = expr {
                if n == self.target {
                    self.count += 1;
                }
            }
            crate::jsast::walk_expr(self, expr);
        }
    }
    let mut c = IdentCounter { target, count: 0 };
    crate::jsast::Visit::visit_expr(&mut c, expr);
    c.count
}

fn collect_ident_counts_in_stmts(stmts: &[Stmt]) -> BTreeMap<String, usize> {
    struct Counter {
        counts: BTreeMap<String, usize>,
    }
    impl crate::jsast::Visit for Counter {
        fn visit_expr(&mut self, expr: &Expr) {
            if let Expr::Ident(name) = expr {
                *self.counts.entry(name.clone()).or_default() += 1;
            }
            crate::jsast::walk_expr(self, expr);
        }
    }
    let mut c = Counter {
        counts: BTreeMap::new(),
    };
    for stmt in stmts {
        crate::jsast::Visit::visit_stmt(&mut c, stmt);
    }
    c.counts
}

/// Checks if a single statement is `const t = nstr_as_str(src);`, `let t = nstr_as_str(src);`,
/// or `t = nstr_as_str(src);` where `src` is a pure ident/prop. Returns `(name, is_decl, src, rhs)`.
fn match_as_str_binding<'a>(
    stmt: &'a Stmt,
    ctx: &FatStrOptCtx,
    shadowed: &BTreeSet<String>,
) -> Option<(&'a str, bool, &'a Expr, &'a Expr)> {
    let (lhs_name, is_decl, rhs) = match stmt {
        Stmt::Const(name, rhs) | Stmt::Let(name, Some(rhs)) => (name.as_str(), true, rhs),
        Stmt::ExprStmt(Expr::Assign(lhs, rhs)) => {
            let Expr::Ident(name) = lhs.as_ref() else {
                return None;
            };
            (name.as_str(), false, rhs.as_ref())
        }
        _ => return None,
    };
    let src = match_nstr_as_str_call(rhs, ctx, shadowed)?;
    if !is_pure_atom_or_prop(src) {
        return None;
    }
    Some((lhs_name, is_decl, src, rhs))
}

fn temp_is_sole_use(
    name: &str,
    is_decl: bool,
    remaining_stmts: &[Stmt],
    consumer_stmt: &Stmt,
    fn_params: &BTreeSet<String>,
    fn_ident_uses: &BTreeMap<String, usize>,
) -> bool {
    if fn_params.contains(name) {
        return false;
    }
    if count_ident_uses_in_stmt(consumer_stmt, name) != 1 {
        return false;
    }
    if is_decl {
        count_ident_uses_in_stmts(remaining_stmts, name) == 1
    } else {
        // For a function-hoisted `let a, b; ... t = as_str(x); consumer(t);`, require `t` to have
        // exactly 2 total identifier occurrences across the entire function body (1 LHS assign +
        // 1 consumer read) so it cannot be observed in any outer/sibling block or loop back-edge.
        fn_ident_uses.get(name).copied().unwrap_or(usize::MAX) == 2
    }
}

fn replace_ident_in_expr(expr: &mut Expr, target: &str, replacement: &Expr) -> bool {
    let mut replaced = false;
    struct Replacer<'a> {
        target: &'a str,
        replacement: &'a Expr,
        replaced: bool,
    }
    impl VisitMut for Replacer<'_> {
        fn visit_expr_mut(&mut self, expr: &mut Expr) {
            if let Expr::Ident(name) = expr {
                if name == self.target {
                    *expr = self.replacement.clone();
                    self.replaced = true;
                    return;
                }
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
    replaced |= r.replaced;
    replaced
}

fn is_trivia_stmt(stmt: &Stmt) -> bool {
    matches!(stmt, Stmt::Loc(_) | Stmt::Comment(_))
}

fn next_real_stmt_idx(stmts: &[Stmt], from: usize) -> Option<usize> {
    (from..stmts.len()).find(|&idx| !is_trivia_stmt(&stmts[idx]))
}

/// Forward-folds adjacent single-use `t = nstr_as_str(src)` bindings into an immediately following
/// `nstr_from_str`, `nstr_push_str`, `str_eq`, `str_cmp`, `str_starts_with`, or `str_ends_with`
/// consumer statement (skipping `Stmt::At` / `Stmt::Comment` markers), eliminating the
/// `bstr_bytes` allocation completely.
fn fold_nstr_as_str_temps(
    stmts: &mut Vec<Stmt>,
    ctx: &FatStrOptCtx,
    shadowed: &BTreeSet<String>,
    fn_params: &BTreeSet<String>,
    fn_ident_uses: &BTreeMap<String, usize>,
) {
    if ctx.nstr_as_str.is_empty() || stmts.len() < 2 {
        return;
    }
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
        let t1 = t1.to_owned();
        let src1 = src1.clone();
        let rhs1 = rhs1.clone();

        // Check for a 2-temp pair: `t1 = as_str(a); [At...] t2 = as_str(b); [At...] consumer(t1, t2)`.
        if let Some(k) = next_real_stmt_idx(stmts, j + 1) {
            if let Some((t2, is_decl2, src2, rhs2)) = match_as_str_binding(&stmts[j], ctx, shadowed)
            {
                let t2 = t2.to_owned();
                let rhs2 = rhs2.clone();
                let src2_uses_t1 = count_ident_uses_in_expr(src2, &t1) > 0;
                if t1 != t2
                    && !src2_uses_t1
                    && temp_is_sole_use(
                        &t1,
                        is_decl1,
                        &stmts[k..],
                        &stmts[k],
                        fn_params,
                        fn_ident_uses,
                    )
                    && temp_is_sole_use(
                        &t2,
                        is_decl2,
                        &stmts[k..],
                        &stmts[k],
                        fn_params,
                        fn_ident_uses,
                    )
                    && !stmt_mutates_src_before_use(&stmts[k], &src1)
                    && !stmt_mutates_src_before_use(&stmts[k], src2)
                    && try_fold_consumer_stmt(
                        &mut stmts[k],
                        &[(&t1, &rhs1), (&t2, &rhs2)],
                        ctx,
                        shadowed,
                    )
                {
                    stmts.remove(j);
                    stmts.remove(i);
                    continue;
                }
            }
        }

        // Single-temp case: `t1 = as_str(src1); [At...] consumer(t1)`.
        if temp_is_sole_use(
            &t1,
            is_decl1,
            &stmts[j..],
            &stmts[j],
            fn_params,
            fn_ident_uses,
        ) && !stmt_mutates_src_before_use(&stmts[j], &src1)
            && try_fold_consumer_stmt(&mut stmts[j], &[(&t1, &rhs1)], ctx, shadowed)
        {
            stmts.remove(i);
            continue;
        }
        i += 1;
    }
}

fn stmt_mutates_src_before_use(stmt: &Stmt, src: &Expr) -> bool {
    let base_ident = match src {
        Expr::Ident(n) => n.as_str(),
        Expr::Member(obj, _) => match obj.as_ref() {
            Expr::Ident(n) => n.as_str(),
            _ => return true,
        },
        _ => return true,
    };
    // Only allow simple expression/return/assign/const/let statements (no loops/branches).
    match stmt {
        Stmt::Const(name, _) | Stmt::Let(name, _) => name == base_ident,
        Stmt::ExprStmt(_) | Stmt::Return(_) => false,
        _ => true,
    }
}

fn try_fold_consumer_stmt(
    stmt: &mut Stmt,
    subs: &[(&str, &Expr)],
    ctx: &FatStrOptCtx,
    shadowed: &BTreeSet<String>,
) -> bool {
    // Handle `nstr_push_str(dst, t1)` directly as a statement.
    if let Stmt::ExprStmt(Expr::Call(callee, args)) = stmt {
        if let Expr::Ident(name) = callee.as_ref() {
            if !shadowed.contains(name) && ctx.nstr_push_str.contains(name) && args.len() == 2 {
                if let Expr::Ident(arg_name) = &args[1] {
                    if let Some((_, rhs)) = subs.iter().find(|(k, _)| *k == arg_name.as_str()) {
                        if let Some(src) = match_nstr_as_str_call(rhs, ctx, shadowed) {
                            let dst = args[0].clone();
                            *stmt = jsast::expr_stmt(jsast::compound_assign(
                                CompoundOp::Add,
                                jsast::member(dst, "s"),
                                jsast::member(src.clone(), "s"),
                            ));
                            return true;
                        }
                    }
                }
            }
        }
    }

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
    if let Some(folded) = try_fold_nstr_and_str_expr(&candidate, ctx, shadowed) {
        *target_expr = folded;
        return true;
    }
    false
}

/// Rewrites `nstr_push_str(dst, $fs_k)` -> `dst.s += "<lit>"` (or drops if `lit` is empty)
/// and `nstr_push_str(dst, nstr_as_str(src))` -> `dst.s += src.s`.
fn rewrite_push_str_stmts(stmts: &mut Vec<Stmt>, ctx: &FatStrOptCtx, shadowed: &BTreeSet<String>) {
    if ctx.nstr_push_str.is_empty() {
        return;
    }
    let mut i = 0;
    while i < stmts.len() {
        let replacement = match &stmts[i] {
            Stmt::ExprStmt(Expr::Call(callee, args)) if args.len() == 2 => {
                if let Expr::Ident(name) = callee.as_ref() {
                    if !shadowed.contains(name) && ctx.nstr_push_str.contains(name) {
                        if let Some(lit) = match_const_fat_str(&args[1], ctx, shadowed) {
                            if lit.is_empty() {
                                if !expr_has_side_effect(&args[0]) {
                                    Some(None)
                                } else {
                                    Some(Some(jsast::expr_stmt(args[0].clone())))
                                }
                            } else {
                                Some(Some(jsast::expr_stmt(jsast::compound_assign(
                                    CompoundOp::Add,
                                    jsast::member(args[0].clone(), "s"),
                                    jsast::string(lit),
                                ))))
                            }
                        } else {
                            match_nstr_as_str_call(&args[1], ctx, shadowed).map(|src| {
                                Some(jsast::expr_stmt(jsast::compound_assign(
                                    CompoundOp::Add,
                                    jsast::member(args[0].clone(), "s"),
                                    jsast::member(src.clone(), "s"),
                                )))
                            })
                        }
                    } else {
                        None
                    }
                } else {
                    None
                }
            }
            _ => None,
        };
        match replacement {
            Some(None) => {
                stmts.remove(i);
            }
            Some(Some(new_stmt)) => {
                stmts[i] = new_stmt;
                i += 1;
            }
            None => i += 1,
        }
    }
}

/// Recognizes `buf = new Array(N).fill(0)` / `let buf = new Array(N).fill(0)` (`N >= 4`) and
/// returns `(buf_name, is_decl, len)`.
fn match_zero_array_alloc(stmt: &Stmt) -> Option<(String, bool, u32)> {
    let (name, is_decl, rhs) = match stmt {
        Stmt::Const(name, rhs) | Stmt::Let(name, Some(rhs)) => (name.clone(), true, rhs),
        Stmt::ExprStmt(Expr::Assign(lhs, rhs)) => {
            let Expr::Ident(name) = lhs.as_ref() else {
                return None;
            };
            (name.clone(), false, rhs.as_ref())
        }
        _ => return None,
    };
    let Expr::Call(callee, fill_args) = rhs else {
        return None;
    };
    if fill_args.len() != 1 || !matches!(&fill_args[0], Expr::Num(n) if *n == 0.0) {
        return None;
    }
    let Expr::Member(new_arr, method) = callee.as_ref() else {
        return None;
    };
    if method != "fill" {
        return None;
    }
    let Expr::New(ctor, ctor_args) = new_arr.as_ref() else {
        return None;
    };
    if !matches!(ctor.as_ref(), Expr::Ident(id) if id == "Array") || ctor_args.len() != 1 {
        return None;
    }
    let Expr::Num(n) = &ctor_args[0] else {
        return None;
    };
    if !n.is_finite() || *n < 4.0 || n.fract() != 0.0 || *n > 64.0 {
        return None;
    }
    Some((name, is_decl, *n as u32))
}

/// Recognizes `res = encode_utf8(CHAR_LIT, { $b: buf, $o: 0, $l: N })` where `buf == expected_buf`.
fn match_encode_utf8_call(
    stmt: &Stmt,
    expected_buf: &str,
    expected_len: u32,
    ctx: &FatStrOptCtx,
    shadowed: &BTreeSet<String>,
) -> Option<(String, bool, char)> {
    let (name, is_decl, rhs) = match stmt {
        Stmt::Const(name, rhs) | Stmt::Let(name, Some(rhs)) => (name.clone(), true, rhs),
        Stmt::ExprStmt(Expr::Assign(lhs, rhs)) => {
            let Expr::Ident(name) = lhs.as_ref() else {
                return None;
            };
            (name.clone(), false, rhs.as_ref())
        }
        _ => return None,
    };
    let Expr::Call(callee, args) = rhs else {
        return None;
    };
    let Expr::Ident(fn_name) = callee.as_ref() else {
        return None;
    };
    if args.len() != 2 || shadowed.contains(fn_name) || !ctx.encode_utf8.contains(fn_name) {
        return None;
    }
    let Expr::Num(code_f) = &args[0] else {
        return None;
    };
    if !code_f.is_finite() || *code_f < 0.0 || code_f.fract() != 0.0 || *code_f > 0x10_FFFF as f64 {
        return None;
    }
    let ch = char::from_u32(*code_f as u32)?;
    let (b, o) = match_positive_len_slot_obj(&args[1])?;
    if !matches!(b, Expr::Ident(id) if id == expected_buf)
        || !matches!(o, Expr::Num(off) if *off == 0.0)
    {
        return None;
    }
    // Check buffer length >= encoded char UTF-8 length (and matches allocated array length).
    let mut tmp = [0u8; 4];
    let needed = ch.encode_utf8(&mut tmp).len() as u32;
    if expected_len < needed {
        return None;
    }
    Some((name, is_decl, ch))
}

/// Eliminates constant-char `encode_utf8_raw` scratch array allocations inside fat-slice functions
/// (such as `str::strip_prefix('"')` / `str::strip_suffix('"')` in `toml_parser`):
///
/// ```js
/// a = new Array(4).fill(0);
/// N = encode_utf8(34, { $b: a, $o: 0, $l: 4 });
/// if (str_starts_with(e, N)) { t = N.$l; ... }
/// ```
///
/// When `a` is dead after `encode_utf8` and every use of `N` in the function is `N.$l` or a
/// read-only `str_eq` / `str_starts_with` / `str_ends_with` call on a pure receiver, both the
/// scratch allocation and `encode_utf8` call are deleted and all uses are folded to direct byte
/// comparisons / constant length.
fn fold_encode_utf8_const_char(
    stmts: &mut Vec<Stmt>,
    ctx: &FatStrOptCtx,
    shadowed: &BTreeSet<String>,
    fn_params: &BTreeSet<String>,
    fn_ident_uses: &BTreeMap<String, usize>,
) {
    struct UseValidator<'a> {
        target: &'a str,
        ctx: &'a FatStrOptCtx,
        shadowed: &'a BTreeSet<String>,
        valid_uses: usize,
        invalid: bool,
    }
    impl crate::jsast::Visit for UseValidator<'_> {
        fn visit_expr(&mut self, expr: &Expr) {
            if self.invalid {
                return;
            }
            if let Expr::Member(obj, prop) = expr {
                if prop == ptr::LEN && matches!(obj.as_ref(), Expr::Ident(id) if id == self.target)
                {
                    self.valid_uses += 1;
                    return;
                }
            }
            if let Expr::Call(callee, args) = expr {
                if let Expr::Ident(fn_name) = callee.as_ref() {
                    if !self.shadowed.contains(fn_name) && args.len() == 2 {
                        let is_pred = self.ctx.str_starts_with.contains(fn_name)
                            || self.ctx.str_ends_with.contains(fn_name);
                        let is_eq = self.ctx.str_eq.contains(fn_name);
                        if (is_pred || is_eq)
                            && matches!(&args[1], Expr::Ident(id) if id == self.target)
                            && is_pure_atom_or_prop(&args[0])
                        {
                            self.valid_uses += 1;
                            self.visit_expr(&args[0]);
                            return;
                        }
                        if is_eq
                            && matches!(&args[0], Expr::Ident(id) if id == self.target)
                            && is_pure_atom_or_prop(&args[1])
                        {
                            self.valid_uses += 1;
                            self.visit_expr(&args[1]);
                            return;
                        }
                    }
                }
            }
            if let Expr::Ident(id) = expr {
                if id == self.target {
                    self.invalid = true;
                    return;
                }
            }
            crate::jsast::walk_expr(self, expr);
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
            if let Expr::Member(obj, prop) = expr {
                if prop == ptr::LEN && matches!(obj.as_ref(), Expr::Ident(id) if id == self.target)
                {
                    *expr = jsast::num(self.bytes.len() as f64);
                    return;
                }
            }
            if let Expr::Call(callee, args) = expr {
                if let Expr::Ident(fn_name) = callee.as_ref() {
                    if !self.shadowed.contains(fn_name) && args.len() == 2 {
                        let is_starts = self.ctx.str_starts_with.contains(fn_name);
                        let is_ends = !is_starts && self.ctx.str_ends_with.contains(fn_name);
                        let is_eq = !is_starts && !is_ends && self.ctx.str_eq.contains(fn_name);
                        let fallback_slice = || {
                            jsast::object_of(vec![
                                (
                                    ptr::BUF,
                                    jsast::array(
                                        self.bytes
                                            .iter()
                                            .map(|&b| jsast::num(f64::from(b)))
                                            .collect(),
                                    ),
                                ),
                                (ptr::OFF, jsast::num(0)),
                                (ptr::LEN, jsast::num(self.bytes.len() as f64)),
                            ])
                        };
                        if (is_starts || is_ends)
                            && matches!(&args[1], Expr::Ident(id) if id == self.target)
                            && is_pure_atom_or_prop(&args[0])
                        {
                            let h = args[0].clone();
                            let fb = jsast::call(
                                callee.as_ref().clone(),
                                vec![h.clone(), fallback_slice()],
                            );
                            let len_ok = jsast::binary(
                                BinOp::Ge,
                                jsast::member(h.clone(), ptr::LEN),
                                jsast::num(self.bytes.len() as f64),
                            );
                            let base_off = if is_starts {
                                jsast::member(h.clone(), ptr::OFF)
                            } else {
                                jsast::binary(
                                    BinOp::Sub,
                                    jsast::binary(
                                        BinOp::Add,
                                        jsast::member(h.clone(), ptr::OFF),
                                        jsast::member(h.clone(), ptr::LEN),
                                    ),
                                    jsast::num(self.bytes.len() as f64),
                                )
                            };
                            let bytes_ok = byte_match_chain(&h, base_off, self.bytes);
                            let unscaled = jsast::binary(
                                BinOp::StrictEq,
                                jsast::member(h, ptr::SCALE),
                                jsast::undefined(),
                            );
                            *expr = jsast::cond(
                                unscaled,
                                jsast::binary(BinOp::And, len_ok, bytes_ok),
                                fb,
                            );
                            return;
                        }
                        if is_eq {
                            let h_opt = if matches!(&args[1], Expr::Ident(id) if id == self.target)
                                && is_pure_atom_or_prop(&args[0])
                            {
                                Some((args[0].clone(), true))
                            } else if matches!(&args[0], Expr::Ident(id) if id == self.target)
                                && is_pure_atom_or_prop(&args[1])
                            {
                                Some((args[1].clone(), false))
                            } else {
                                None
                            };
                            if let Some((h, h_first)) = h_opt {
                                let fb_args = if h_first {
                                    vec![h.clone(), fallback_slice()]
                                } else {
                                    vec![fallback_slice(), h.clone()]
                                };
                                let fb = jsast::call(callee.as_ref().clone(), fb_args);
                                let len_ok = jsast::binary(
                                    BinOp::StrictEq,
                                    jsast::member(h.clone(), ptr::LEN),
                                    jsast::num(self.bytes.len() as f64),
                                );
                                let bytes_ok = byte_match_chain(
                                    &h,
                                    jsast::member(h.clone(), ptr::OFF),
                                    self.bytes,
                                );
                                let unscaled = jsast::binary(
                                    BinOp::StrictEq,
                                    jsast::member(h, ptr::SCALE),
                                    jsast::undefined(),
                                );
                                *expr = jsast::cond(
                                    unscaled,
                                    jsast::binary(BinOp::And, len_ok, bytes_ok),
                                    fb,
                                );
                                return;
                            }
                        }
                    }
                }
            }
            walk_expr_mut(self, expr);
        }
    }

    let mut i = 0;
    while i < stmts.len() {
        let Some((buf_name, buf_is_decl, buf_len)) = match_zero_array_alloc(&stmts[i]) else {
            i += 1;
            continue;
        };
        if fn_params.contains(&buf_name) {
            i += 1;
            continue;
        }
        let expected_buf_uses = if buf_is_decl { 1 } else { 2 };
        if fn_ident_uses.get(&buf_name).copied().unwrap_or(0) != expected_buf_uses {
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
            crate::jsast::Visit::visit_stmt(&mut validator, stmt);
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
        for stmt in &mut stmts[j + 1..] {
            rewriter.visit_stmt_mut(stmt);
        }
        stmts.remove(j);
        stmts.remove(i);
    }
}
