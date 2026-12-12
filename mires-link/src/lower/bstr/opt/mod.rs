//! Post-lowering AST rewrite and optimization passes for `js-str=bytes`.

pub mod fat_str;
mod fold_slice;

use std::collections::BTreeSet;

use mires_runtime::rt_helper::ShimHelper;

use crate::jsast::{self, walk_expr_mut, BinOp, Expr, Stmt, VisitMut};

use super::super::js::ast_util::{
    is_zero_num, rt_call, rt_member, visit_local_writes_stmts_with, LocalWrite, WriteScanMode,
};
use super::rt_member_expr;

/// Applies post-lowering ByteStr AST optimizations to one declaration.
///
/// Returns `true` iff any AST node in `stmt` was rewritten.
pub fn rewrite(stmt: &mut Stmt, opts: &crate::opts::Opts) -> bool {
    let mut rewriter = Rewriter {
        is_optimized: opts.is_optimized(),
        changed: false,
    };
    rewriter.visit_stmt_mut(stmt);
    rewriter.changed
}

struct Rewriter {
    is_optimized: bool,
    changed: bool,
}

impl VisitMut for Rewriter {
    fn visit_expr_mut(&mut self, expr: &mut Expr) {
        // Children first, so inner expressions are already simplified.
        walk_expr_mut(self, expr);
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
            }
        }
    }
}

// =================================================================================================
// Shared AST Helpers for `bstr/opt/*`
// =================================================================================================

/// Lexical scope summary for one function body, shared with `bstr/opt/fat_str`.
pub(super) struct FnScope {
    /// All names shadowing module-level statics (params + locals + catch/inner fn bindings).
    pub shadowed: BTreeSet<String>,
}

impl FnScope {
    pub fn scan(params: &[String], body: &[Stmt]) -> Self {
        let mut shadowed: BTreeSet<String> = params.iter().cloned().collect();
        visit_local_writes_stmts_with(
            body,
            WriteScanMode::LOCAL_ONLY,
            |name, kind, _| match kind {
                LocalWrite::LetInit(_)
                | LocalWrite::LetUninit
                | LocalWrite::ConstInit(_)
                | LocalWrite::CatchBinding
                | LocalWrite::FunctionDecl => {
                    shadowed.insert(name.to_owned());
                }
                LocalWrite::Assign(_) | LocalWrite::CompoundAssign => {}
            },
        );
        Self { shadowed }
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

pub(super) fn is_ascii_str_lit(expr: &Expr) -> bool {
    matches!(expr, Expr::Str(s) if s.bytes().all(|b| b < 128))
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
