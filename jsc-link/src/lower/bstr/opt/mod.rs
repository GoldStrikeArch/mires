//! Post-lowering AST rewrite and optimization passes for `js-str=bytes`.

mod elide_ascii;
mod elide_bytes;
mod elide_sub;
pub mod fat_str;
mod fold_slice;

use std::collections::BTreeSet;

use jsc_runtime::rt_helper::ShimHelper;

use crate::jsast::{self, walk_expr_mut, walk_stmt_mut, BinOp, Expr, Stmt, VisitMut};

use super::super::js::ast_util::{
    collect_closure_captured_btree, is_zero_num, rt_call, rt_member, visit_local_writes_stmts_with,
    LocalWrite, WriteScanMode,
};
use super::rt_member_expr;

#[cfg(test)]
pub(super) use elide_ascii::{
    elide_ascii_only_bstr_in, elide_ascii_only_bstr_in_with_statics, elide_known_ascii_bstr_out,
};
#[cfg(test)]
pub(super) use elide_bytes::elide_readonly_bstr_bytes;
#[cfg(test)]
pub(super) use elide_sub::elide_proven_bstr_sub;

/// The byte-string twin of a hybrid helper, or `None` when `member` is not one.
fn twin(member: &str) -> Option<&'static str> {
    if let Some(shim) = ShimHelper::from_name(member) {
        return Some(
            match shim {
                ShimHelper::StrBytes => ShimHelper::BstrBytes,
                ShimHelper::StrBytesMut => ShimHelper::BstrBytesMut,
                ShimHelper::BytesStr => ShimHelper::BstrOf,
                ShimHelper::StrToLowercase => ShimHelper::BstrToLowercase,
                ShimHelper::StrToUppercase => ShimHelper::BstrToUppercase,
                _ => return None,
            }
            .name(),
        );
    }
    Some(match member {
        "native_str_is_char_boundary" => ShimHelper::BstrBoundary.name(),
        "native_str_utf16_index" | "native_str_byte_index" => "bstr_index",
        _ => return None,
    })
}

/// The hybrid helpers no byte-string program may call once [`rewrite`] has run.
const HYBRID_HELPERS: &[&str] = &[
    ShimHelper::StrBytes.name(),
    ShimHelper::StrBytesMut.name(),
    ShimHelper::BytesStr.name(),
    ShimHelper::StrLen.name(),
    "native_str_wf",
    "native_str_is_char_boundary",
    "native_str_utf16_index",
    "native_str_byte_index",
    ShimHelper::StrToLowercase.name(),
    ShimHelper::StrToUppercase.name(),
];

/// The first hybrid helper `js` still names, if any.
pub fn leftover_helper(js: &str) -> Option<&'static str> {
    HYBRID_HELPERS.iter().copied().find(|helper| {
        let needle = format!("__rt.{helper}");
        js.match_indices(&needle).any(|(at, _)| {
            let next = js[at + needle.len()..].chars().next();
            !next.is_some_and(|c| c.is_ascii_alphanumeric() || c == '_' || c == '$')
        })
    })
}

/// Rewrites one installed declaration from the hybrid helpers to the byte-string ones.
pub fn rewrite(stmt: &mut Stmt, opts: &crate::opts::Opts) {
    let empty = BTreeSet::new();
    let _ = rewrite_with_ascii_statics(stmt, opts, &empty);
}

/// Like [`rewrite`], also propagating the set of module-level hoisted static identifiers known to
/// hold all-ASCII string constants (either bare `"ASCII"` or single-element `["ASCII"]` arrays
/// indexed at `[0]`) so `elide_ascii` and inline ASCII comparisons elide `__rt.bstr_in`.
///
/// Returns `true` iff any AST node in `stmt` was rewritten.
pub fn rewrite_with_ascii_statics(
    stmt: &mut Stmt,
    opts: &crate::opts::Opts,
    ascii_statics: &BTreeSet<String>,
) -> bool {
    let mut rewriter = Rewriter {
        is_optimized: opts.is_optimized(),
        ascii_statics,
        shadowed: BTreeSet::new(),
        changed: false,
    };
    rewriter.visit_stmt_mut(stmt);
    rewriter.changed
}

struct Rewriter<'a> {
    is_optimized: bool,
    ascii_statics: &'a BTreeSet<String>,
    shadowed: BTreeSet<String>,
    changed: bool,
}

impl VisitMut for Rewriter<'_> {
    fn visit_stmt_mut(&mut self, stmt: &mut Stmt) {
        if let Stmt::FunctionDecl { params, body, .. } = stmt {
            let mut scope = FnScope::scan(params, body);
            let prev_shadowed = std::mem::replace(&mut self.shadowed, scope.shadowed);
            self.visit_stmts_mut(body);
            scope.shadowed = std::mem::replace(&mut self.shadowed, prev_shadowed);
            if self.is_optimized {
                self.changed |= elide_bytes::elide_readonly_bstr_bytes_in(body, &scope.locals);
                let (known_ascii, ascii_changed) =
                    elide_ascii::elide_ascii_passes(body, &scope, self.ascii_statics);
                self.changed |= ascii_changed;
                self.changed |= elide_sub::elide_proven_bstr_sub_in(body, &scope, &known_ascii);
            }
            return;
        }
        walk_stmt_mut(self, stmt);
    }

    fn visit_expr_mut(&mut self, expr: &mut Expr) {
        // Children first, so a helper's argument is already a byte-string expression.
        walk_expr_mut(self, expr);
        if rewrite_hybrid_rt_call(expr, &mut self.changed) {
            return;
        }
        if let Some(folded) = fold_slice::try_fold_bstr_slice_roundtrip(expr) {
            *expr = fold_slice::try_fold_bstr_const_expr(&folded).unwrap_or(folded);
            self.changed = true;
            return;
        }
        if let Some(folded) = fold_slice::try_fold_bstr_const_expr(expr) {
            *expr = folded;
            self.changed = true;
            return;
        }
        if self.is_optimized {
            if let Some(folded) = fat_str::try_fold_positive_len_sfp(expr) {
                *expr = folded;
                self.changed = true;
                return;
            }
        }
        self.changed |= unwrap_inline_bstr_in(expr, self.ascii_statics, &self.shadowed);
    }
}

fn rewrite_hybrid_rt_call(expr: &mut Expr, changed: &mut bool) -> bool {
    let Expr::Call(callee, args) = expr else {
        return false;
    };
    let Some(member) = rt_member(callee) else {
        return false;
    };
    if ShimHelper::from_name(member) == Some(ShimHelper::StrLen)
        && matches!(args.as_slice(), [jsast::ArgOrElem::Value(_)])
    {
        let string = args
            .pop()
            .and_then(jsast::ArgOrElem::into_value)
            .expect("one value argument");
        *expr = match string {
            Expr::Str(text) => jsast::num(text.chars().count() as f64),
            string => jsast::member(string, "length"),
        };
        *changed = true;
        return true;
    }
    if member == "native_str_wf" && matches!(args.as_slice(), [jsast::ArgOrElem::Value(_)]) {
        *expr = args
            .pop()
            .and_then(jsast::ArgOrElem::into_value)
            .expect("one value argument");
        *changed = true;
        return true;
    }
    if let Some(twin_name) = twin(member) {
        **callee = match ShimHelper::from_name(twin_name) {
            Some(helper) => rt_member_expr(helper),
            None => jsast::member(jsast::id("__rt"), twin_name),
        };
        *changed = true;
    }
    false
}

/// Unwraps `__rt.bstr_in(x)` directly inside ASCII-invariant expressions:
/// - `__rt.bstr_in(x) ===/!== <const_ascii>`
/// - `__rt.bstr_in(x).{startsWith,endsWith,includes}(<const_ascii>)`
/// - `__rt.bstr_in(x).charCodeAt(0) <op> K` for ASCII-invariant bounds
/// - `__rt.bstr_in(x).length ===/!==/> 0`
fn unwrap_inline_bstr_in(
    expr: &mut Expr,
    ascii_statics: &BTreeSet<String>,
    shadowed: &BTreeSet<String>,
) -> bool {
    let unwrap_slot = |slot: &mut Expr| -> bool {
        if let Some(arg) = unwrap_rt_unary(slot, ShimHelper::BstrIn).cloned() {
            *slot = arg;
            true
        } else {
            false
        }
    };

    match expr {
        Expr::Binary(op, l, r) => {
            if matches!(op, BinOp::StrictEq | BinOp::StrictNe) {
                if is_const_ascii_expr(r, ascii_statics, shadowed) && unwrap_slot(l) {
                    return true;
                }
                if is_const_ascii_expr(l, ascii_statics, shadowed) && unwrap_slot(r) {
                    return true;
                }
            }
            if let Some(target_is_lhs) = ascii_charcode0_or_emptiness_side(*op, l, r) {
                let side = if target_is_lhs {
                    l.as_mut()
                } else {
                    r.as_mut()
                };
                match side {
                    Expr::Call(callee, _) => {
                        if let Expr::Member(obj, _) = callee.as_mut() {
                            return unwrap_slot(obj);
                        }
                    }
                    Expr::Member(obj, _) => {
                        return unwrap_slot(obj);
                    }
                    _ => {}
                }
            }
            false
        }
        Expr::Call(callee, args) if matches!(args.as_slice(), [jsast::ArgOrElem::Value(arg)] if is_const_ascii_expr(arg, ascii_statics, shadowed)) =>
        {
            if let Expr::Member(obj, method) = callee.as_mut() {
                if matches!(method.as_str(), "startsWith" | "endsWith" | "includes") {
                    return unwrap_slot(obj);
                }
            }
            false
        }
        _ => false,
    }
}

// =================================================================================================
// Shared scope & AST pattern helpers for `bstr/opt/*` (built on `lower::js::ast_util`)
// =================================================================================================

/// Lexical scope summary for one function body, computed once and shared across `bstr/opt/*`.
pub(super) struct FnScope {
    /// Local `let` / `const` bindings declared in the function body (outside nested closures).
    pub locals: BTreeSet<String>,
    /// Subset of `locals` referenced inside any nested `Arrow` or `FunctionDecl` (or all on `Raw`).
    pub captured: BTreeSet<String>,
    /// All names shadowing module-level statics (params + `locals` + catch/inner fn bindings).
    pub shadowed: BTreeSet<String>,
}

impl FnScope {
    pub fn scan(params: &[String], body: &[Stmt]) -> Self {
        let mut locals = BTreeSet::new();
        let mut shadowed: BTreeSet<String> = params.iter().cloned().collect();
        visit_local_writes_stmts_with(
            body,
            WriteScanMode::LOCAL_ONLY,
            |name, kind, _| match kind {
                LocalWrite::LetInit(_) | LocalWrite::LetUninit | LocalWrite::ConstInit(_) => {
                    locals.insert(name.to_owned());
                    shadowed.insert(name.to_owned());
                }
                LocalWrite::CatchBinding | LocalWrite::FunctionDecl => {
                    shadowed.insert(name.to_owned());
                }
                LocalWrite::Assign(_) | LocalWrite::CompoundAssign => {}
            },
        );
        let mut captured = BTreeSet::new();
        collect_closure_captured_btree(body, &locals, &mut captured);
        Self {
            locals,
            captured,
            shadowed,
        }
    }
}

/// Collects all local `let`/`const` binding names declared in `stmts` (outside nested closures).
pub(super) fn collect_fn_locals(stmts: &[Stmt], out: &mut BTreeSet<String>) {
    visit_local_writes_stmts_with(stmts, WriteScanMode::LOCAL_ONLY, |name, kind, _| {
        if matches!(
            kind,
            LocalWrite::LetInit(_) | LocalWrite::LetUninit | LocalWrite::ConstInit(_)
        ) {
            out.insert(name.to_owned());
        }
    });
}

/// Collects all local variables initialized, assigned, compound-assigned, or catch-bound in `stmts`
/// (outside nested closures).
pub(super) fn collect_written_locals(stmts: &[Stmt], out: &mut BTreeSet<String>) {
    visit_local_writes_stmts_with(stmts, WriteScanMode::LOCAL_ONLY, |name, kind, _| {
        if !matches!(kind, LocalWrite::LetUninit | LocalWrite::FunctionDecl) {
            out.insert(name.to_owned());
        }
    });
}

pub(super) fn is_ascii_str_lit(expr: &Expr) -> bool {
    matches!(expr, Expr::Str(s) if s.bytes().all(|b| b < 128))
}

pub(super) fn is_const_ascii_expr(
    expr: &Expr,
    ascii_statics: &BTreeSet<String>,
    shadowed: &BTreeSet<String>,
) -> bool {
    if is_ascii_str_lit(expr) {
        return true;
    }
    if let Expr::Ident(name) = expr {
        return ascii_statics.contains(name) && !shadowed.contains(name);
    }
    // Matches `["ASCII"][0]` (unboxed single-element `&str` slot constant) and hoisted static
    // single-element ASCII arrays `$ms$...[0]`.
    if let Expr::Index(arr, idx) = expr {
        if is_zero_num(idx) {
            return match arr.as_ref() {
                Expr::Array(items) => {
                    matches!(items.as_slice(), [jsast::ArgOrElem::Value(item)] if is_ascii_str_lit(item))
                }
                Expr::Ident(name) => ascii_statics.contains(name) && !shadowed.contains(name),
                _ => false,
            };
        }
    }
    false
}

/// If `expr` is `__rt.<member>` for a canonical [`ShimHelper`], returns that helper.
pub(super) fn rt_shim_member(expr: &Expr) -> Option<ShimHelper> {
    rt_member(expr).and_then(ShimHelper::from_name)
}

/// If `expr` is `__rt.<helper>(args...)` for a canonical [`ShimHelper`], returns `(helper, args)`.
pub(super) fn rt_shim_call(expr: &Expr) -> Option<(ShimHelper, &[jsast::ArgOrElem])> {
    let (member, args) = rt_call(expr)?;
    Some((ShimHelper::from_name(member)?, args))
}

/// If `expr` is `__rt.<helper>(arg)` (single non-spread argument), returns `Some(arg)`.
pub(super) fn unwrap_rt_unary(expr: &Expr, helper: ShimHelper) -> Option<&Expr> {
    let (actual, args) = rt_shim_call(expr)?;
    match args {
        [jsast::ArgOrElem::Value(arg)] if actual == helper => Some(arg),
        _ => None,
    }
}

/// If `expr` is `<recv>.<method>(args...)`, returns `Some((recv, args))`.
pub(super) fn match_method_call<'a>(
    expr: &'a Expr,
    method: &str,
) -> Option<(&'a Expr, &'a [jsast::ArgOrElem])> {
    let Expr::Call(callee, args) = expr else {
        return None;
    };
    match callee.as_ref() {
        Expr::Member(obj, m) if m == method => Some((obj.as_ref(), args.as_slice())),
        _ => None,
    }
}

/// Strips a trailing `>>> 0` unsigned 32-bit coercion wrapper if present.
pub(super) fn strip_u32_wrap(expr: &Expr) -> &Expr {
    match expr {
        Expr::Binary(BinOp::UShr, l, r) if is_zero_num(r) => l.as_ref(),
        other => other,
    }
}

/// Reverses a comparison operator (`a <op> b` <=> `b <flipped> a`).
pub(super) fn flip_cmp_op(op: BinOp) -> Option<BinOp> {
    Some(match op {
        BinOp::StrictEq => BinOp::StrictEq,
        BinOp::StrictNe => BinOp::StrictNe,
        BinOp::Lt => BinOp::Gt,
        BinOp::Le => BinOp::Ge,
        BinOp::Gt => BinOp::Lt,
        BinOp::Ge => BinOp::Le,
        _ => return None,
    })
}

/// Whether `c <op> k` produces the same boolean on a UTF-16 `charCodeAt(0)` and a UTF-8 byte
/// string `charCodeAt(0)` (for any JS string, including empty and non-ASCII/surrogate strings).
pub(super) fn is_ascii_charcode_bound(op: BinOp, k: f64) -> bool {
    if !k.is_finite() || k.fract() != 0.0 || k < 0.0 {
        return false;
    }
    match op {
        BinOp::StrictEq | BinOp::StrictNe | BinOp::Le | BinOp::Gt => k <= 127.0,
        BinOp::Lt | BinOp::Ge => k <= 128.0,
        _ => false,
    }
}

fn match_charcode0_recv(expr: &Expr) -> Option<&Expr> {
    let (recv, args) = match_method_call(expr, "charCodeAt")?;
    match args {
        [jsast::ArgOrElem::Value(arg)] if is_zero_num(arg) => Some(recv),
        _ => None,
    }
}

fn match_length_recv(expr: &Expr) -> Option<&Expr> {
    match expr {
        Expr::Member(obj, prop) if prop == "length" => Some(obj.as_ref()),
        _ => None,
    }
}

/// Returns `Some(true)` if `l` (or `Some(false)` if `r`) is the `<recv>.charCodeAt(0)` or
/// `<recv>.length` operand of an ASCII-invariant `charCodeAt(0)` or emptiness comparison.
fn ascii_charcode0_or_emptiness_side(op: BinOp, l: &Expr, r: &Expr) -> Option<bool> {
    let check = |cmp: BinOp, target: &Expr, num: &Expr| -> bool {
        let Expr::Num(k) = num else {
            return false;
        };
        if match_charcode0_recv(target).is_some() && is_ascii_charcode_bound(cmp, *k) {
            return true;
        }
        match_length_recv(target).is_some()
            && *k == 0.0
            && matches!(cmp, BinOp::StrictEq | BinOp::StrictNe | BinOp::Gt)
    };
    if check(op, l, r) {
        return Some(true);
    }
    if let Some(flipped) = flip_cmp_op(op) {
        if check(flipped, r, l) {
            return Some(false);
        }
    }
    None
}

/// If `l <op> r` is an ASCII-invariant `recv.charCodeAt(0) <op> K` or `recv.length <op> 0`
/// comparison, returns `Some(recv)`.
pub(super) fn match_ascii_charcode0_or_emptiness_recv<'a>(
    op: BinOp,
    l: &'a Expr,
    r: &'a Expr,
) -> Option<&'a Expr> {
    let side = if ascii_charcode0_or_emptiness_side(op, l, r)? {
        l
    } else {
        r
    };
    match_charcode0_recv(side).or_else(|| match_length_recv(side))
}

/// Matches a simple single-variable binding statement: `const n = rhs;`, `let n = rhs;`, or
/// `n = rhs;`, returning `(name, is_decl, rhs)`.
pub(super) fn match_simple_binding(stmt: &Stmt) -> Option<(&str, bool, &Expr)> {
    match stmt {
        Stmt::Const(name, rhs) | Stmt::Let(name, Some(rhs)) => Some((name.as_str(), true, rhs)),
        Stmt::ExprStmt(Expr::Assign(jsast::AssignTarget::Ident(name), rhs)) => {
            Some((name.as_str(), false, rhs.as_ref()))
        }
        _ => None,
    }
}

/// Whether `expr` is a pure identifier or 1-hop property read (`a` or `a.b`) safe to evaluate
/// multiple times without side effects or code bloat.
pub(super) fn is_pure_atom_or_prop(expr: &Expr) -> bool {
    match expr {
        Expr::Ident(_) => true,
        Expr::Member(obj, _) => matches!(obj.as_ref(), Expr::Ident(_)),
        _ => false,
    }
}
