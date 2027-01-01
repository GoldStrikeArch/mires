//! Loop-local slice alias propagation, iter0 non-null proof extraction, escape/write scans, and rewriters.

use std::collections::{HashMap, HashSet};

use mires_jsast::jsast::{
    self, ArgOrElem, ArrowBody, AssignTarget, BinOp, Expr, Stmt, Visit, VisitMut,
};
use mires_runtime::rt_helper::ShimHelper;

use crate::lower::js::ast_util::{
    collect_written_idents_expr, collect_written_idents_stmts_with, expr_has_side_effect,
    expr_mentions_ident, is_panic_callee, is_pure_math_callee, negate_bool_expr, rt_member,
    rt_shim_member, stmts_definitely_diverge, WriteScanMode,
};
use crate::lower::js::loop_opt::util::{expr_has_non_panic_call, stmts_definitely_exit_loop};

use super::props::{
    collect_unconditional_prop_bases_expr, is_non_null_rt_helper, is_non_null_rt_method_name,
    is_slice_prop,
};
use super::window::{expr_has_mutating_call, match_raw_array_to_ref_ident, replace_ident_in_expr};
use super::{static_prop_access, static_target_prop_access};

/// Propagates straight-line loop-local invariant aliases (`G = $hp_0; an = G.buf, ao = G.len;` ->
/// `an = $hp_0.buf, ao = $hp_0.len;`, plus `__rt.unwindow(ai)` / `raw_array_to_ref(g)` ->
/// `$hp_1`) so 2nd-level slice-prop and window-slot LICM passes see invariant bases.
pub(super) fn propagate_loop_slice_aliases_expr(
    expr: &mut Expr,
    aliases: &HashMap<String, String>,
    local_names: &HashSet<String>,
) {
    struct Rewriter<'a> {
        aliases: &'a HashMap<String, String>,
        local_names: &'a HashSet<String>,
    }
    impl VisitMut for Rewriter<'_> {
        fn visit_expr_mut(&mut self, expr: &mut Expr) {
            if let Some(p_name) = match_raw_array_to_ref_ident(expr, self.local_names) {
                if let Some(inv) = self.aliases.get(p_name) {
                    let from = p_name.to_owned();
                    let to = inv.clone();
                    replace_ident_in_expr(expr, &from, &to);
                    return;
                }
            }
            if let Expr::Call(callee, args) = expr {
                if rt_shim_member(callee) == Some(ShimHelper::Unwindow)
                    && matches!(args.len(), 1 | 2)
                {
                    if let ArgOrElem::Value(Expr::Ident(id)) = &mut args[0] {
                        if let Some(inv) = self.aliases.get(id) {
                            *id = inv.clone();
                        }
                    }
                    for a in args.iter_mut().skip(1) {
                        self.visit_expr_mut(a.expr_mut());
                    }
                    return;
                }
            }
            match expr {
                Expr::Member(obj, prop) if is_slice_prop(prop) => {
                    if let Expr::Ident(id) = obj.as_mut() {
                        if let Some(inv) = self.aliases.get(id) {
                            *id = inv.clone();
                            return;
                        }
                    }
                }
                Expr::Index(obj, key) if matches!(key.as_ref(), Expr::Str(prop) if is_slice_prop(prop)) => {
                    if let Expr::Ident(id) = obj.as_mut() {
                        if let Some(inv) = self.aliases.get(id) {
                            *id = inv.clone();
                            return;
                        }
                    }
                }
                _ => {}
            }
            match expr {
                Expr::Arrow(..) => {}
                Expr::Assign(lhs, rhs) | Expr::CompoundAssign(_, lhs, rhs) => {
                    match lhs {
                        AssignTarget::Ident(_) => {}
                        AssignTarget::Member { object: base, .. } => self.visit_expr_mut(base),
                        AssignTarget::Index(base, key) => {
                            self.visit_expr_mut(base);
                            if !matches!(key.as_ref(), Expr::Str(_)) {
                                self.visit_expr_mut(key);
                            }
                        }
                    }
                    self.visit_expr_mut(rhs);
                }
                _ => jsast::walk_expr_mut(self, expr),
            }
        }
    }
    Rewriter {
        aliases,
        local_names,
    }
    .visit_expr_mut(expr);
}

pub(super) fn propagate_loop_slice_aliases_assign(
    expr: &mut Expr,
    assigned_in_loop: &HashSet<String>,
    local_names: &HashSet<String>,
    aliases: &mut HashMap<String, String>,
) {
    match expr {
        Expr::Seq(items) => {
            for item in items {
                propagate_loop_slice_aliases_assign(item, assigned_in_loop, local_names, aliases);
            }
        }
        Expr::Assign(lhs, rhs) => {
            propagate_loop_slice_aliases_expr(rhs, aliases, local_names);
            match lhs {
                AssignTarget::Ident(dst) => {
                    let dst = dst.clone();
                    aliases.remove(&dst);
                    if let Expr::Ident(src) = rhs.as_ref() {
                        if !assigned_in_loop.contains(src) && src != &dst {
                            aliases.insert(dst, src.clone());
                        }
                    }
                }
                AssignTarget::Member { object: base, .. } => {
                    propagate_loop_slice_aliases_expr(base, aliases, local_names);
                    let mut w = HashSet::new();
                    collect_written_idents_expr(base, &mut w);
                    for k in w {
                        aliases.remove(&k);
                    }
                }
                AssignTarget::Index(base, key) => {
                    propagate_loop_slice_aliases_expr(base, aliases, local_names);
                    if !matches!(key.as_ref(), Expr::Str(_)) {
                        propagate_loop_slice_aliases_expr(key, aliases, local_names);
                    }
                    let mut w = HashSet::new();
                    collect_written_idents_expr(base, &mut w);
                    collect_written_idents_expr(key, &mut w);
                    for k in w {
                        aliases.remove(&k);
                    }
                }
            }
        }
        other => {
            propagate_loop_slice_aliases_expr(other, aliases, local_names);
            let mut w = HashSet::new();
            collect_written_idents_expr(other, &mut w);
            for k in w {
                aliases.remove(&k);
            }
        }
    }
}

pub(super) fn propagate_loop_slice_aliases_stmts(
    stmts: &mut [Stmt],
    assigned_in_loop: &HashSet<String>,
    local_names: &HashSet<String>,
    aliases: &mut HashMap<String, String>,
) {
    for stmt in stmts.iter_mut() {
        match stmt {
            Stmt::ExprStmt(e) => {
                propagate_loop_slice_aliases_assign(e, assigned_in_loop, local_names, aliases);
            }
            Stmt::Const(dst, rhs) | Stmt::Let(dst, Some(rhs)) => {
                propagate_loop_slice_aliases_expr(rhs, aliases, local_names);
                let dst = dst.clone();
                aliases.remove(&dst);
                if let Expr::Ident(src) = rhs {
                    if !assigned_in_loop.contains(src) && src != &dst {
                        aliases.insert(dst, src.clone());
                    }
                }
            }
            Stmt::Throw(e) | Stmt::Return(Some(e)) => {
                propagate_loop_slice_aliases_expr(e, aliases, local_names);
                let mut w = HashSet::new();
                collect_written_idents_expr(e, &mut w);
                for k in w {
                    aliases.remove(&k);
                }
            }
            Stmt::If(c, a, b) => {
                propagate_loop_slice_aliases_expr(c, aliases, local_names);
                let mut cw = HashSet::new();
                collect_written_idents_expr(c, &mut cw);
                for k in cw {
                    aliases.remove(&k);
                }
                let mut a_al = aliases.clone();
                propagate_loop_slice_aliases_stmts(a, assigned_in_loop, local_names, &mut a_al);
                if let Some(b) = b {
                    let mut b_al = aliases.clone();
                    propagate_loop_slice_aliases_stmts(b, assigned_in_loop, local_names, &mut b_al);
                }
                let mut w = HashSet::new();
                collect_written_idents_stmts_with(a, &mut w, WriteScanMode::NON_DIVERGING);
                if let Some(b) = b {
                    collect_written_idents_stmts_with(b, &mut w, WriteScanMode::NON_DIVERGING);
                }
                for k in w {
                    aliases.remove(&k);
                }
            }
            Stmt::Block(b) => {
                propagate_loop_slice_aliases_stmts(b, assigned_in_loop, local_names, aliases);
            }
            Stmt::LoopForever(b) => {
                let mut w = HashSet::new();
                collect_written_idents_stmts_with(b, &mut w, WriteScanMode::ALL);
                for k in &w {
                    aliases.remove(k);
                }
                let mut inner_al = aliases.clone();
                propagate_loop_slice_aliases_stmts(b, assigned_in_loop, local_names, &mut inner_al);
            }
            Stmt::While(c, b) => {
                let mut w = HashSet::new();
                collect_written_idents_expr(c, &mut w);
                collect_written_idents_stmts_with(b, &mut w, WriteScanMode::ALL);
                for k in &w {
                    aliases.remove(k);
                }
                propagate_loop_slice_aliases_expr(c, aliases, local_names);
                let mut inner_al = aliases.clone();
                propagate_loop_slice_aliases_stmts(b, assigned_in_loop, local_names, &mut inner_al);
            }
            Stmt::Labeled(_, inner) => {
                match inner.as_mut() {
                    Stmt::Block(b) => {
                        let mut b_al = aliases.clone();
                        propagate_loop_slice_aliases_stmts(
                            b,
                            assigned_in_loop,
                            local_names,
                            &mut b_al,
                        );
                    }
                    Stmt::LoopForever(b) => {
                        let mut w = HashSet::new();
                        collect_written_idents_stmts_with(b, &mut w, WriteScanMode::ALL);
                        for k in &w {
                            aliases.remove(k);
                        }
                        let mut inner_al = aliases.clone();
                        propagate_loop_slice_aliases_stmts(
                            b,
                            assigned_in_loop,
                            local_names,
                            &mut inner_al,
                        );
                    }
                    Stmt::While(c, b) => {
                        let mut w = HashSet::new();
                        collect_written_idents_expr(c, &mut w);
                        collect_written_idents_stmts_with(b, &mut w, WriteScanMode::ALL);
                        for k in &w {
                            aliases.remove(k);
                        }
                        propagate_loop_slice_aliases_expr(c, aliases, local_names);
                        let mut inner_al = aliases.clone();
                        propagate_loop_slice_aliases_stmts(
                            b,
                            assigned_in_loop,
                            local_names,
                            &mut inner_al,
                        );
                    }
                    _ => {}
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
}

/// Collects object identifiers whose property is unconditionally evaluated before any possible
/// exception, short-circuit, or side effect when `expr` begins executing. Returns `true` iff
/// evaluating `expr` completed without any possible exception or short-circuit.
pub(super) fn collect_first_eval_prop_bases_expr(
    expr: &Expr,
    local_names: &HashSet<String>,
    out: &mut HashSet<String>,
) -> bool {
    match expr {
        Expr::Num(_) | Expr::Str(_) | Expr::Bool(_) | Expr::Null | Expr::Undefined => true,
        Expr::Ident(id) => local_names.contains(id),
        Expr::Member(obj, _) => {
            if !collect_first_eval_prop_bases_expr(obj, local_names, out) {
                return false;
            }
            if let Expr::Ident(id) = obj.as_ref() {
                if local_names.contains(id) {
                    if out.contains(id) {
                        return true;
                    }
                    out.insert(id.clone());
                }
            }
            false
        }
        Expr::Index(obj, idx) => {
            if !collect_first_eval_prop_bases_expr(obj, local_names, out) {
                return false;
            }
            if matches!(idx.as_ref(), Expr::Str(_) | Expr::Num(_)) {
                if let Expr::Ident(id) = obj.as_ref() {
                    if local_names.contains(id) {
                        if out.contains(id) {
                            return true;
                        }
                        out.insert(id.clone());
                    }
                }
                return false;
            }
            collect_first_eval_prop_bases_expr(idx, local_names, out);
            false
        }
        Expr::Unary(_, inner) => collect_first_eval_prop_bases_expr(inner, local_names, out),
        Expr::Binary(op, l, r) => {
            if !collect_first_eval_prop_bases_expr(l, local_names, out) {
                return false;
            }
            if matches!(op, BinOp::And | BinOp::Or) {
                return false;
            }
            collect_first_eval_prop_bases_expr(r, local_names, out)
        }
        Expr::Assign(AssignTarget::Ident(id), rhs) if local_names.contains(id) => {
            collect_first_eval_prop_bases_expr(rhs, local_names, out)
        }
        Expr::Seq(items) => {
            for item in items {
                if !collect_first_eval_prop_bases_expr(item, local_names, out) {
                    return false;
                }
            }
            true
        }
        Expr::Call(callee, args) => {
            let callee_safe = rt_member(callee).is_some()
                || is_pure_math_callee(callee)
                || collect_first_eval_prop_bases_expr(callee, local_names, out);
            if callee_safe {
                for a in args {
                    let Some(ae) = a.as_value() else {
                        break;
                    };
                    if !collect_first_eval_prop_bases_expr(ae, local_names, out) {
                        break;
                    }
                }
            }
            false
        }
        _ => false,
    }
}

/// Collects object identifiers unconditionally dereferenced along the non-diverging leading prefix
/// of a guaranteed-iteration-0 loop body (`body0`), stepping past read-only runtime helpers
/// (such as `__rt.unwindow` / `raw_array_to_ref`) and diverging guard branches.
pub(super) fn collect_iter0_non_null_stmts(
    stmts: &[Stmt],
    local_names: &HashSet<String>,
    out: &mut HashSet<String>,
) -> bool {
    for s in stmts {
        match s {
            Stmt::ExprStmt(e) | Stmt::Const(_, e) | Stmt::Let(_, Some(e)) => {
                // Pass `None` for `readonly_callees`: a read-only user call may still unwind or
                // abort on iteration 0 before subsequent statements dereference later objects.
                if !expr_has_mutating_call(e, local_names, None) {
                    collect_unconditional_prop_bases_expr(e, out);
                } else {
                    collect_first_eval_prop_bases_expr(e, local_names, out);
                    return false;
                }
            }
            Stmt::Block(b) => {
                if !collect_iter0_non_null_stmts(b, local_names, out) {
                    return false;
                }
            }
            Stmt::If(cond, then_b, None) if !expr_has_mutating_call(cond, local_names, None) => {
                collect_unconditional_prop_bases_expr(cond, out);
                if !stmts_definitely_diverge(then_b) {
                    return false;
                }
            }
            Stmt::If(cond, then_b, Some(else_b))
                if !expr_has_mutating_call(cond, local_names, None) =>
            {
                collect_unconditional_prop_bases_expr(cond, out);
                if stmts_definitely_diverge(else_b) {
                    if !collect_iter0_non_null_stmts(then_b, local_names, out) {
                        return false;
                    }
                } else if stmts_definitely_diverge(then_b) {
                    if !collect_iter0_non_null_stmts(else_b, local_names, out) {
                        return false;
                    }
                } else {
                    return false;
                }
            }
            _ => return false,
        }
    }
    true
}

pub(super) fn extract_iter0_guard_and_bases(stmt: &Stmt) -> Option<(Expr, HashSet<String>)> {
    let lp = stmt.as_loop()?;
    let (guard, body0): (Expr, &[Stmt]) = if let Some(c) = lp.cond {
        if expr_has_side_effect(c) {
            return None;
        }
        (c.clone(), lp.body)
    } else {
        match lp.body {
            [Stmt::If(c, then_b, Some(else_b))]
                if !expr_has_side_effect(c) && stmts_definitely_exit_loop(else_b, lp.label) =>
            {
                (c.clone(), then_b.as_slice())
            }
            [Stmt::ExprStmt(Expr::Assign(fl, fr)), Stmt::If(Expr::Ident(fu), then_b, Some(else_b))]
                if matches!(fl, AssignTarget::Ident(fn_) if fn_ == fu)
                    && !expr_has_side_effect(fr)
                    && !expr_mentions_ident(fr, fu)
                    && stmts_definitely_exit_loop(else_b, lp.label) =>
            {
                (fr.as_ref().clone(), then_b.as_slice())
            }
            [Stmt::If(c, exit_b, None), rest @ ..]
                if !rest.is_empty()
                    && !expr_has_side_effect(c)
                    && stmts_definitely_exit_loop(exit_b, lp.label) =>
            {
                (negate_bool_expr(c), rest)
            }
            _ => return None,
        }
    };
    let mut bases = HashSet::new();
    for s in body0 {
        match s {
            Stmt::ExprStmt(e) | Stmt::Const(_, e) | Stmt::Let(_, Some(e))
                if !expr_has_non_panic_call(e) =>
            {
                collect_unconditional_prop_bases_expr(e, &mut bases);
            }
            Stmt::If(cond, then_b, None)
                if stmts_definitely_diverge(then_b) && !expr_has_non_panic_call(cond) =>
            {
                collect_unconditional_prop_bases_expr(cond, &mut bases);
                break;
            }
            Stmt::If(cond, _, _) if !expr_has_non_panic_call(cond) => {
                collect_unconditional_prop_bases_expr(cond, &mut bases);
                break;
            }
            _ => break,
        }
    }
    (!bases.is_empty()).then_some((guard, bases))
}

pub(super) fn is_fresh_unaliased_rhs(expr: &Expr) -> bool {
    match expr {
        Expr::Object(_) | Expr::Array(_) | Expr::New(..) => true,
        Expr::Call(callee, _) => match callee.as_ref() {
            Expr::Ident(n) => n
                .strip_prefix("$rt_")
                .is_some_and(is_non_null_rt_method_name),
            _ => rt_shim_member(callee).is_some_and(is_non_null_rt_helper),
        },
        _ => false,
    }
}

/// Returns `true` iff `expr` constructs a fresh `NativeVec`-shaped object whose `.buf` storage
/// is also freshly allocated (or a frozen empty sentinel replaced on first grow) and therefore
/// cannot alias any other object's array storage until `.buf` escapes.
pub(super) fn is_fresh_vec_with_fresh_buf_rhs(expr: &Expr) -> bool {
    match expr {
        Expr::Call(callee, _) => rt_shim_member(callee).is_some_and(|h| {
            matches!(
                h,
                ShimHelper::NvWithCapU8
                    | ShimHelper::NvWithCapI8
                    | ShimHelper::NvWithCapU16
                    | ShimHelper::NvWithCapI16
                    | ShimHelper::NvWithCapU32
                    | ShimHelper::NvWithCapI32
                    | ShimHelper::NvWithCapF32
                    | ShimHelper::NvWithCapF64
                    | ShimHelper::NvWithCapArr
                    | ShimHelper::NvZeroedU8
                    | ShimHelper::NvZeroedI8
                    | ShimHelper::NvZeroedU16
                    | ShimHelper::NvZeroedI16
                    | ShimHelper::NvZeroedU32
                    | ShimHelper::NvZeroedI32
                    | ShimHelper::NvZeroedF32
                    | ShimHelper::NvZeroedF64
                    | ShimHelper::NvZeroedArr
                    | ShimHelper::NvZeroedArrP
                    | ShimHelper::NvZeroedArrFn
                    | ShimHelper::NvZeroedArrFnP
            )
        }),
        Expr::Object(entries) => entries.iter().any(|(k, v)| {
            k == "buf"
                && match v {
                    Expr::Array(_) | Expr::New(..) => true,
                    Expr::Call(callee, _) => rt_shim_member(callee).is_some_and(|h| {
                        matches!(
                            h,
                            ShimHelper::NvEa
                                | ShimHelper::NvEt
                                | ShimHelper::TAllocArr
                                | ShimHelper::ArrRepeat
                        )
                    }),
                    _ => false,
                }
        }),
        _ => false,
    }
}

/// Removes from `fresh_objs` / `fresh_bufs` any identifier whose object or `.buf` storage escapes
/// inside `expr` (allowing only non-escaping slice/vec operations: `.buf`/`.len`/`.off`/`$b`/`$o`/`$l`
/// property accesses, `NvGrow*`/`NvReserve*` on `id`, and `id.buf[idx]` / `id.buf.length` /
/// `NvBoxTrackSlot(id.buf, ...)`).
pub(super) fn prune_escaped_fresh_expr(
    expr: &Expr,
    fresh_objs: &mut HashSet<String>,
    fresh_bufs: &mut HashSet<String>,
) {
    if fresh_objs.is_empty() && fresh_bufs.is_empty() {
        return;
    }
    struct Pruner<'a> {
        fresh_objs: &'a mut HashSet<String>,
        fresh_bufs: &'a mut HashSet<String>,
    }
    impl Pruner<'_> {
        fn escape_obj(&mut self, id: &str) {
            self.fresh_objs.remove(id);
            self.fresh_bufs.remove(id);
        }
        fn escape_buf(&mut self, id: &str) {
            self.fresh_bufs.remove(id);
        }
    }
    impl Visit for Pruner<'_> {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            if !matches!(stmt, Stmt::FunctionDecl { .. }) {
                jsast::walk_stmt(self, stmt);
            }
        }
        fn visit_assign_target(&mut self, target: &AssignTarget) {
            match target {
                AssignTarget::Ident(_) => {}
                AssignTarget::Member { object, prop } => {
                    if let Expr::Ident(id) = object.as_ref() {
                        if is_slice_prop(prop.as_str()) {
                            if prop.as_str() == "buf" {
                                self.escape_buf(id);
                            }
                            return;
                        }
                    }
                    self.visit_expr(object);
                }
                AssignTarget::Index(object, key) => {
                    if let (Expr::Ident(id), Expr::Str(prop)) = (object.as_ref(), key.as_ref()) {
                        if is_slice_prop(prop) {
                            if prop == "buf" {
                                self.escape_buf(id);
                            }
                            return;
                        }
                    }
                    // `id.buf[idx] = val` does not escape `id` or `id.buf`.
                    if let Some((Expr::Ident(_), "buf")) = static_prop_access(object) {
                        self.visit_expr(key);
                        return;
                    }
                    self.visit_expr(object);
                    self.visit_expr(key);
                }
            }
        }
        fn visit_expr(&mut self, expr: &Expr) {
            if self.fresh_objs.is_empty() && self.fresh_bufs.is_empty() {
                return;
            }
            // `id.buf.length` does not escape `id` or `id.buf`.
            if let Expr::Member(inner, prop) = expr {
                if prop == "length" {
                    if let Some((Expr::Ident(_), "buf")) = static_prop_access(inner) {
                        return;
                    }
                }
            }
            // `id.buf[idx]` does not escape `id` or `id.buf`.
            if let Expr::Index(inner, key) = expr {
                if let Some((Expr::Ident(_), "buf")) = static_prop_access(inner) {
                    self.visit_expr(key);
                    return;
                }
            }
            // `id.len` / `id.off` / `id.$o` / `id.$l`: neither `id` nor `id.buf` escapes.
            // `id.buf` / `id.$b` read in arbitrary context: `id` stays non-escaping, `id.buf` escapes.
            if let Some((Expr::Ident(id), prop)) = static_prop_access(expr) {
                if is_slice_prop(prop) {
                    if prop == "buf" || prop == mires_jsast::ptr::BUF {
                        self.escape_buf(id);
                    }
                    return;
                }
            }
            match expr {
                Expr::Ident(id) => {
                    self.escape_obj(id);
                }
                Expr::Call(callee, args) => {
                    if let Some(shim) = rt_shim_member(callee) {
                        if crate::lower::js::loop_opt::util::is_nv_buf_realloc_helper(shim) {
                            if let Some(ArgOrElem::Value(Expr::Ident(_))) = args.first() {
                                for a in args.iter().skip(1) {
                                    self.visit_expr(a.expr());
                                }
                                return;
                            }
                        }
                        if shim == ShimHelper::NvBoxTrackSlot {
                            if let Some(ArgOrElem::Value(a0)) = args.first() {
                                if matches!(static_prop_access(a0), Some((Expr::Ident(_), "buf"))) {
                                    for a in args.iter().skip(1) {
                                        self.visit_expr(a.expr());
                                    }
                                    return;
                                }
                            }
                        }
                    }
                    self.visit_expr(callee);
                    for a in args {
                        self.visit_expr(a.expr());
                    }
                }
                Expr::Assign(lhs, rhs) | Expr::CompoundAssign(_, lhs, rhs) => {
                    self.visit_assign_target(lhs);
                    self.visit_expr(rhs);
                }
                Expr::Arrow(..) => {
                    // Conservatively mark any captured fresh ident as escaped inside closures.
                    jsast::walk_expr(self, expr);
                }
                _ => jsast::walk_expr(self, expr),
            }
        }
    }
    Pruner {
        fresh_objs,
        fresh_bufs,
    }
    .visit_expr(expr);
}

/// Removes from `fresh_objs` / `fresh_bufs` any identifier escaped or overwritten in an assignment
/// target (e.g. `v.buf = shared` escapes `v.buf`; `arr[v] = 1` escapes `v`).
pub(super) fn prune_escaped_fresh_assign_target(
    target: &AssignTarget,
    fresh_objs: &mut HashSet<String>,
    fresh_bufs: &mut HashSet<String>,
) {
    if fresh_objs.is_empty() && fresh_bufs.is_empty() {
        return;
    }
    match target {
        AssignTarget::Ident(_) => {}
        AssignTarget::Member { object, prop } => {
            if let Expr::Ident(id) = object.as_ref() {
                if is_slice_prop(prop.as_str()) {
                    if prop.as_str() == "buf" || prop.as_str() == mires_jsast::ptr::BUF {
                        fresh_bufs.remove(id);
                    }
                    return;
                }
            }
            prune_escaped_fresh_expr(object, fresh_objs, fresh_bufs);
        }
        AssignTarget::Index(object, key) => {
            if let (Expr::Ident(id), Expr::Str(prop)) = (object.as_ref(), key.as_ref()) {
                if is_slice_prop(prop) {
                    if prop == "buf" || prop == mires_jsast::ptr::BUF {
                        fresh_bufs.remove(id);
                    }
                    return;
                }
            }
            if let Some((Expr::Ident(_), "buf")) = static_prop_access(object) {
                prune_escaped_fresh_expr(key, fresh_objs, fresh_bufs);
                return;
            }
            prune_escaped_fresh_expr(object, fresh_objs, fresh_bufs);
            prune_escaped_fresh_expr(key, fresh_objs, fresh_bufs);
        }
    }
}

pub(super) fn prune_escaped_fresh_stmts(
    stmts: &[Stmt],
    fresh_objs: &mut HashSet<String>,
    fresh_bufs: &mut HashSet<String>,
) {
    if fresh_objs.is_empty() && fresh_bufs.is_empty() {
        return;
    }
    for stmt in stmts {
        match stmt {
            Stmt::FunctionDecl { .. } => {}
            Stmt::ExprStmt(e) | Stmt::Throw(e) | Stmt::Const(_, e) => {
                prune_escaped_fresh_expr(e, fresh_objs, fresh_bufs);
            }
            Stmt::Let(_, Some(e)) | Stmt::Return(Some(e)) => {
                prune_escaped_fresh_expr(e, fresh_objs, fresh_bufs);
            }
            Stmt::Lets(decls) => {
                for (_, init) in decls {
                    if let Some(e) = init {
                        prune_escaped_fresh_expr(e, fresh_objs, fresh_bufs);
                    }
                }
            }
            Stmt::If(c, a, b) => {
                prune_escaped_fresh_expr(c, fresh_objs, fresh_bufs);
                prune_escaped_fresh_stmts(a, fresh_objs, fresh_bufs);
                if let Some(eb) = b {
                    prune_escaped_fresh_stmts(eb, fresh_objs, fresh_bufs);
                }
            }
            Stmt::While(c, b) => {
                prune_escaped_fresh_expr(c, fresh_objs, fresh_bufs);
                prune_escaped_fresh_stmts(b, fresh_objs, fresh_bufs);
            }
            Stmt::Block(b) | Stmt::LoopForever(b) => {
                prune_escaped_fresh_stmts(b, fresh_objs, fresh_bufs);
            }
            Stmt::Labeled(_, inner) => {
                prune_escaped_fresh_stmts(std::slice::from_ref(inner), fresh_objs, fresh_bufs);
            }
            Stmt::Switch(d, cases) => {
                prune_escaped_fresh_expr(d, fresh_objs, fresh_bufs);
                for c in cases {
                    for t in c.tests() {
                        prune_escaped_fresh_expr(t, fresh_objs, fresh_bufs);
                    }
                    prune_escaped_fresh_stmts(c.body(), fresh_objs, fresh_bufs);
                }
            }
            Stmt::TryCatch { body, handler, .. } => {
                prune_escaped_fresh_stmts(body, fresh_objs, fresh_bufs);
                prune_escaped_fresh_stmts(handler, fresh_objs, fresh_bufs);
            }
            Stmt::Let(_, None)
            | Stmt::Return(None)
            | Stmt::Break(_)
            | Stmt::Continue(_)
            | Stmt::Import { .. }
            | Stmt::Comment(_)
            | Stmt::Loc(_) => {}
        }
    }
}

pub(super) fn collect_escaped_idents_stmts(
    stmts: &[Stmt],
    local_names: &HashSet<String>,
    escaped: &mut HashSet<String>,
) {
    struct EscapedCollector<'a> {
        escaped: &'a mut HashSet<String>,
        fresh_defs: HashSet<String>,
        non_fresh_defs: HashSet<String>,
    }
    impl EscapedCollector<'_> {
        fn record_def(&mut self, dst: &str, rhs: &Expr) {
            if is_fresh_unaliased_rhs(rhs) {
                self.fresh_defs.insert(dst.to_owned());
            } else {
                self.non_fresh_defs.insert(dst.to_owned());
            }
        }
    }
    impl Visit for EscapedCollector<'_> {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            match stmt {
                Stmt::FunctionDecl { .. } => {}
                Stmt::Let(n, Some(rhs)) | Stmt::Const(n, rhs) => {
                    self.record_def(n, rhs);
                    self.visit_expr(rhs);
                }
                Stmt::Lets(decls) => {
                    for (n, init) in decls {
                        if let Some(rhs) = init {
                            self.record_def(n, rhs);
                            self.visit_expr(rhs);
                        }
                    }
                }
                _ => jsast::walk_stmt(self, stmt),
            }
        }
        fn visit_expr(&mut self, expr: &Expr) {
            if let Some((Expr::Ident(_), prop)) = static_prop_access(expr) {
                if is_slice_prop(prop) {
                    return;
                }
            }
            match expr {
                Expr::Ident(id) => {
                    self.escaped.insert(id.clone());
                }
                Expr::Assign(l, r) | Expr::CompoundAssign(_, l, r) => {
                    match l {
                        AssignTarget::Ident(dst) => {
                            self.record_def(dst, r);
                        }
                        _ if matches!(
                            static_target_prop_access(l),
                            Some((Expr::Ident(_), p)) if is_slice_prop(p)
                        ) => {}
                        _ => {
                            self.visit_assign_target(l);
                        }
                    }
                    if !matches!(static_prop_access(r.as_ref()), Some((Expr::Ident(_), p)) if is_slice_prop(p))
                    {
                        self.visit_expr(r);
                    }
                }
                Expr::Call(c, args) | Expr::New(c, args) => {
                    if !is_panic_callee(c) {
                        self.visit_expr(c);
                        for a in args {
                            self.visit_expr(a.expr());
                        }
                    }
                }
                Expr::Arrow(params, ArrowBody::Expr(body)) => {
                    let mut inner = HashSet::new();
                    let mut sub = EscapedCollector {
                        escaped: &mut inner,
                        fresh_defs: HashSet::new(),
                        non_fresh_defs: HashSet::new(),
                    };
                    sub.visit_expr(body);
                    for id in inner {
                        if !params.iter().any(|p| p == &id) {
                            self.escaped.insert(id);
                        }
                    }
                }
                Expr::Arrow(_, ArrowBody::Block(_)) => {}
                _ => jsast::walk_expr(self, expr),
            }
        }
    }
    let mut collector = EscapedCollector {
        escaped,
        fresh_defs: HashSet::new(),
        non_fresh_defs: HashSet::new(),
    };
    collector.visit_stmts(stmts);
    // Any local that is never initialized from a fresh allocation (e.g. a function parameter) or
    // is ever assigned a non-fresh expression (e.g. `b = a.entries`, `b = arr[i]`, `b = helper()`)
    // may already alias another reference to the same JS object at birth.
    for id in local_names {
        if !collector.fresh_defs.contains(id) || collector.non_fresh_defs.contains(id) {
            collector.escaped.insert(id.clone());
        }
    }
}

pub(super) struct PropWriteCollector<'a>(&'a mut HashSet<(String, String)>);
impl Visit for PropWriteCollector<'_> {
    fn visit_stmt(&mut self, stmt: &Stmt) {
        if !matches!(stmt, Stmt::FunctionDecl { .. }) {
            jsast::walk_stmt(self, stmt);
        }
    }
    fn visit_expr(&mut self, expr: &Expr) {
        if matches!(expr, Expr::Arrow(..)) {
            return;
        }
        if let Expr::Assign(lhs, _) | Expr::CompoundAssign(_, lhs, _) = expr {
            match lhs {
                AssignTarget::Member { object: obj, prop } => {
                    if let Expr::Ident(id) = obj.as_ref() {
                        self.0.insert((id.clone(), prop.as_str().to_owned()));
                    }
                }
                AssignTarget::Index(obj, key) => {
                    if let (Expr::Ident(id), Expr::Str(prop)) = (obj.as_ref(), key.as_ref()) {
                        self.0.insert((id.clone(), prop.clone()));
                    }
                }
                AssignTarget::Ident(_) => {}
            }
        }
        jsast::walk_expr(self, expr);
    }
}

pub(super) fn collect_prop_writes_expr(expr: &Expr, out: &mut HashSet<(String, String)>) {
    PropWriteCollector(out).visit_expr(expr);
}

pub(super) fn collect_prop_writes_stmts(stmts: &[Stmt], out: &mut HashSet<(String, String)>) {
    PropWriteCollector(out).visit_stmts(stmts);
}

pub(super) fn replace_hoisted_props_stmt(
    stmt: &mut Stmt,
    subst: &HashMap<(String, String), String>,
) {
    struct Rewriter<'a>(&'a HashMap<(String, String), String>);
    impl VisitMut for Rewriter<'_> {
        fn visit_stmt_mut(&mut self, stmt: &mut Stmt) {
            if !matches!(stmt, Stmt::FunctionDecl { .. }) {
                jsast::walk_stmt_mut(self, stmt);
            }
        }
        fn visit_expr_mut(&mut self, expr: &mut Expr) {
            if let Some((Expr::Ident(id), prop)) = static_prop_access(expr) {
                if let Some(tmp) = self.0.get(&(id.clone(), prop.to_owned())) {
                    *expr = Expr::Ident(tmp.clone());
                    return;
                }
            }
            match expr {
                Expr::Arrow(..) => {}
                Expr::Assign(lhs, rhs) | Expr::CompoundAssign(_, lhs, rhs) => {
                    match lhs {
                        AssignTarget::Ident(_) => {}
                        AssignTarget::Member { object: base, .. } => self.visit_expr_mut(base),
                        AssignTarget::Index(base, key) => {
                            self.visit_expr_mut(base);
                            if !matches!(key.as_ref(), Expr::Str(_)) {
                                self.visit_expr_mut(key);
                            }
                        }
                    }
                    self.visit_expr_mut(rhs);
                }
                _ => jsast::walk_expr_mut(self, expr),
            }
        }
    }
    Rewriter(subst).visit_stmt_mut(stmt);
}

pub(super) fn count_all_ident_reads_in_fn(stmts: &[Stmt]) -> (HashMap<String, usize>, bool) {
    struct Counter {
        reads: HashMap<String, usize>,
        has_raw: bool,
    }
    impl Visit for Counter {
        fn visit_expr(&mut self, expr: &Expr) {
            match expr {
                Expr::Raw(_) => {
                    self.has_raw = true;
                }
                Expr::Ident(id) => {
                    *self.reads.entry(id.clone()).or_default() += 1;
                }
                Expr::Assign(lhs, rhs) => {
                    if !matches!(lhs, AssignTarget::Ident(_)) {
                        self.visit_assign_target(lhs);
                    }
                    self.visit_expr(rhs);
                }
                Expr::CompoundAssign(_, lhs, rhs) => {
                    if let AssignTarget::Ident(id) = lhs {
                        *self.reads.entry(id.clone()).or_default() += 1;
                    } else {
                        self.visit_assign_target(lhs);
                    }
                    self.visit_expr(rhs);
                }
                _ => jsast::walk_expr(self, expr),
            }
        }
    }
    let mut c = Counter {
        reads: HashMap::new(),
        has_raw: false,
    };
    c.visit_stmts(stmts);
    (c.reads, c.has_raw)
}
