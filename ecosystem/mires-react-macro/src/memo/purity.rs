//! Early-return, hook, render side-effect, impurity, and moved-identifier walkers.

use std::collections::BTreeSet;

use syn::{BinOp, Block, Expr, Stmt};

use crate::rsx::{
    self, AttrValue, ComponentAttr, ComponentElement, Fragment, HtmlAttr, HtmlElement, KeyValue,
    RsxChild, RsxElse, RsxIf, RsxNode,
};

use super::bindings::is_callback_new_call;
use super::places::{collect_pat_idents, is_rsx_macro, path_ends_with, unwrap_expr};
use super::{BindingEnv, BindingState};

pub(crate) fn is_diverging_tail(stmts: &[Stmt]) -> bool {
    let Some(last) = stmts.last() else {
        return false;
    };
    let path = match last {
        Stmt::Expr(Expr::Macro(m), _) => &m.mac.path,
        Stmt::Macro(m) => &m.mac.path,
        _ => return false,
    };
    ["todo", "unimplemented", "panic", "unreachable"]
        .iter()
        .any(|name| path_ends_with(path, name))
}

pub(crate) fn contains_early_return(block: &Block) -> bool {
    block.stmts.iter().any(stmt_has_early_return)
}

pub(crate) fn hooks_precede_early_returns(block: &Block) -> bool {
    let mut saw_early_return = false;
    for stmt in &block.stmts {
        let has_hook = stmt_has_hook(stmt);
        let has_ret = stmt_has_early_return(stmt);
        if has_hook && (saw_early_return || has_ret) {
            return false;
        }
        if has_ret {
            saw_early_return = true;
        }
    }
    true
}

pub(super) fn stmt_has_early_return(stmt: &Stmt) -> bool {
    match stmt {
        Stmt::Local(l) => l.init.as_ref().is_some_and(|init| {
            expr_has_early_return(&init.expr)
                || init
                    .diverge
                    .as_ref()
                    .is_some_and(|(_, e)| expr_has_early_return(e))
        }),
        Stmt::Expr(e, _) => expr_has_early_return(e),
        Stmt::Item(_) | Stmt::Macro(_) => false,
    }
}

pub(crate) fn expr_has_early_return(expr: &Expr) -> bool {
    match expr {
        Expr::Return(_) => true,
        // Closures have their own return target.
        Expr::Closure(_) => false,
        Expr::Block(eb) => contains_early_return(&eb.block),
        Expr::If(ei) => {
            expr_has_early_return(&ei.cond)
                || contains_early_return(&ei.then_branch)
                || ei
                    .else_branch
                    .as_ref()
                    .is_some_and(|(_, e)| expr_has_early_return(e))
        }
        Expr::Match(em) => {
            expr_has_early_return(&em.expr)
                || em.arms.iter().any(|arm| {
                    arm.guard
                        .as_ref()
                        .is_some_and(|(_, g)| expr_has_early_return(g))
                        || expr_has_early_return(&arm.body)
                })
        }
        Expr::Loop(el) => contains_early_return(&el.body),
        Expr::While(ew) => expr_has_early_return(&ew.cond) || contains_early_return(&ew.body),
        Expr::ForLoop(ef) => expr_has_early_return(&ef.expr) || contains_early_return(&ef.body),
        Expr::Call(ec) => {
            expr_has_early_return(&ec.func) || ec.args.iter().any(expr_has_early_return)
        }
        Expr::MethodCall(mc) => {
            expr_has_early_return(&mc.receiver) || mc.args.iter().any(expr_has_early_return)
        }
        Expr::Binary(eb) => expr_has_early_return(&eb.left) || expr_has_early_return(&eb.right),
        Expr::Unary(eu) => expr_has_early_return(&eu.expr),
        Expr::Paren(ep) => expr_has_early_return(&ep.expr),
        Expr::Group(eg) => expr_has_early_return(&eg.expr),
        Expr::Tuple(et) => et.elems.iter().any(expr_has_early_return),
        Expr::Array(ea) => ea.elems.iter().any(expr_has_early_return),
        Expr::Assign(ea) => expr_has_early_return(&ea.left) || expr_has_early_return(&ea.right),
        Expr::Let(el) => expr_has_early_return(&el.expr),
        _ => false,
    }
}

pub(crate) fn block_has_hook(block: &Block) -> bool {
    block.stmts.iter().any(stmt_has_hook)
}

pub(crate) fn stmt_has_hook(stmt: &Stmt) -> bool {
    match stmt {
        Stmt::Local(l) => l.init.as_ref().is_some_and(|init| {
            expr_has_hook(&init.expr)
                || init.diverge.as_ref().is_some_and(|(_, e)| expr_has_hook(e))
        }),
        Stmt::Expr(e, _) => expr_has_hook(e),
        Stmt::Item(_) | Stmt::Macro(_) => false,
    }
}

pub(crate) fn direct_hook_callee_name(expr: &Expr) -> Option<String> {
    let Expr::Call(call) = unwrap_expr(expr) else {
        return None;
    };
    let Expr::Path(p) = unwrap_expr(&call.func) else {
        return None;
    };
    let last = p.path.segments.last()?.ident.to_string();
    if last.starts_with("use_") {
        Some(last)
    } else {
        None
    }
}

pub(crate) fn expr_has_hook(expr: &Expr) -> bool {
    if direct_hook_callee_name(expr).is_some() {
        return true;
    }
    match expr {
        Expr::Call(ec) => expr_has_hook(&ec.func) || ec.args.iter().any(expr_has_hook),
        Expr::MethodCall(mc) => expr_has_hook(&mc.receiver) || mc.args.iter().any(expr_has_hook),
        Expr::Block(eb) => block_has_hook(&eb.block),
        Expr::If(ei) => {
            expr_has_hook(&ei.cond)
                || block_has_hook(&ei.then_branch)
                || ei
                    .else_branch
                    .as_ref()
                    .is_some_and(|(_, e)| expr_has_hook(e))
        }
        Expr::Match(em) => {
            expr_has_hook(&em.expr)
                || em.arms.iter().any(|arm| {
                    arm.guard.as_ref().is_some_and(|(_, g)| expr_has_hook(g))
                        || expr_has_hook(&arm.body)
                })
        }
        Expr::Closure(cl) => expr_has_hook(&cl.body),
        Expr::Tuple(et) => et.elems.iter().any(expr_has_hook),
        Expr::Array(ea) => ea.elems.iter().any(expr_has_hook),
        Expr::Binary(eb) => expr_has_hook(&eb.left) || expr_has_hook(&eb.right),
        Expr::Unary(eu) => expr_has_hook(&eu.expr),
        Expr::Paren(ep) => expr_has_hook(&ep.expr),
        Expr::Group(eg) => expr_has_hook(&eg.expr),
        Expr::Reference(er) => expr_has_hook(&er.expr),
        Expr::Field(ef) => expr_has_hook(&ef.base),
        Expr::Index(ei) => expr_has_hook(&ei.expr) || expr_has_hook(&ei.index),
        Expr::Cast(ec) => expr_has_hook(&ec.expr),
        Expr::Let(el) => expr_has_hook(&el.expr),
        Expr::Assign(ea) => expr_has_hook(&ea.left) || expr_has_hook(&ea.right),
        Expr::ForLoop(ef) => expr_has_hook(&ef.expr) || block_has_hook(&ef.body),
        Expr::While(ew) => expr_has_hook(&ew.cond) || block_has_hook(&ew.body),
        Expr::Loop(el) => block_has_hook(&el.body),
        Expr::Struct(es) => {
            es.fields.iter().any(|f| expr_has_hook(&f.expr))
                || es.rest.as_ref().is_some_and(|r| expr_has_hook(r))
        }
        _ => false,
    }
}

pub(crate) fn stmt_has_cfg(stmt: &Stmt) -> bool {
    let attrs = match stmt {
        Stmt::Local(l) => &l.attrs,
        Stmt::Expr(e, _) => expr_attrs(e),
        Stmt::Macro(m) => &m.attrs,
        Stmt::Item(_) => return false,
    };
    attrs
        .iter()
        .any(|a| a.path().is_ident("cfg") || a.path().is_ident("cfg_attr"))
}

pub(super) fn expr_attrs(expr: &Expr) -> &[syn::Attribute] {
    match expr {
        Expr::Block(e) => &e.attrs,
        Expr::Call(e) => &e.attrs,
        Expr::MethodCall(e) => &e.attrs,
        Expr::Macro(e) => &e.attrs,
        Expr::If(e) => &e.attrs,
        Expr::Match(e) => &e.attrs,
        _ => &[],
    }
}

pub(crate) fn stmt_has_render_side_effect(stmt: &Stmt, env: &BindingEnv) -> bool {
    match stmt {
        Stmt::Local(l) => l
            .init
            .as_ref()
            .is_some_and(|i| expr_is_impure(&i.expr, env, false)),
        Stmt::Expr(e, Some(_)) => expr_is_impure(e, env, false) || matches!(e, Expr::Call(_)),
        Stmt::Expr(e, None) => expr_is_impure(e, env, false),
        Stmt::Macro(m) => path_ends_with(&m.mac.path, "js"),
        Stmt::Item(_) => false,
    }
}

pub(super) fn expr_is_impure(expr: &Expr, env: &BindingEnv, deferred_closure: bool) -> bool {
    let mut local_muts = BTreeSet::new();
    expr_is_impure_inner(expr, env, &mut local_muts, deferred_closure)
}

pub(super) fn expr_is_impure_inner(
    expr: &Expr,
    env: &BindingEnv,
    local_muts: &mut BTreeSet<String>,
    deferred: bool,
) -> bool {
    if direct_hook_callee_name(expr).is_some() {
        return true;
    }
    match expr {
        Expr::Macro(mac) => {
            if path_ends_with(&mac.mac.path, "js") {
                return true;
            }
            if is_rsx_macro(mac) {
                if let Ok(node) = rsx::parse_rsx_tokens(mac.mac.tokens.clone()) {
                    return rsx_node_is_impure(&node, env);
                }
            }
            false
        }
        Expr::Path(p) => {
            if p.qself.is_none() && p.path.leading_colon.is_none() && p.path.segments.len() == 1 {
                let name = p.path.segments[0].ident.to_string();
                if env
                    .bindings
                    .get(&name)
                    .is_some_and(|b| matches!(b, BindingState::ImpureRef))
                {
                    return true;
                }
            }
            false
        }
        Expr::Assign(ea) => {
            (!deferred && !expr_targets_only_local_mut(&ea.left, local_muts))
                || expr_is_impure_inner(&ea.left, env, local_muts, deferred)
                || expr_is_impure_inner(&ea.right, env, local_muts, deferred)
        }
        Expr::Binary(eb) => {
            (!deferred
                && is_assign_binop(&eb.op)
                && !expr_targets_only_local_mut(&eb.left, local_muts))
                || expr_is_impure_inner(&eb.left, env, local_muts, deferred)
                || expr_is_impure_inner(&eb.right, env, local_muts, deferred)
        }
        Expr::Reference(er) => {
            (!deferred
                && er.mutability.is_some()
                && !expr_targets_only_local_mut(&er.expr, local_muts))
                || expr_is_impure_inner(&er.expr, env, local_muts, deferred)
        }
        Expr::MethodCall(mc) => {
            let mname = mc.method.to_string();
            let mutating_method = matches!(
                mname.as_str(),
                "with_mut"
                    | "set"
                    | "update"
                    | "replace"
                    | "emit"
                    | "push"
                    | "pop"
                    | "insert"
                    | "remove"
                    | "clear"
                    | "sort"
                    | "sort_by"
                    | "sort_unstable"
                    | "extend"
                    | "retain"
                    | "append"
                    | "swap"
                    | "reverse"
                    | "truncate"
                    | "drain"
                    | "push_str"
                    | "prevent_default"
                    | "stop_propagation"
                    | "call0"
                    | "call1"
                    | "call2"
                    | "call3"
                    | "call4"
            );
            if !deferred
                && mutating_method
                && !expr_targets_only_local_mut(&mc.receiver, local_muts)
            {
                return true;
            }
            expr_is_impure_inner(&mc.receiver, env, local_muts, deferred)
                || mc
                    .args
                    .iter()
                    .any(|a| expr_is_impure_inner(a, env, local_muts, deferred))
        }
        Expr::Call(ec) => {
            let arg_deferred = deferred || is_callback_new_call(expr);
            expr_is_impure_inner(&ec.func, env, local_muts, deferred)
                || ec
                    .args
                    .iter()
                    .any(|a| expr_is_impure_inner(a, env, local_muts, arg_deferred))
        }
        Expr::Closure(cl) => {
            let mut sub_muts = local_muts.clone();
            for pat in &cl.inputs {
                let mut ids = Vec::new();
                collect_pat_idents(pat, &mut ids);
                for (id, is_mut) in ids {
                    if is_mut {
                        sub_muts.insert(id.to_string());
                    }
                }
            }
            expr_is_impure_inner(&cl.body, env, &mut sub_muts, deferred)
        }
        Expr::Block(eb) => block_is_impure(&eb.block, env, local_muts, deferred),
        Expr::If(ei) => {
            expr_is_impure_inner(&ei.cond, env, local_muts, deferred)
                || block_is_impure(&ei.then_branch, env, local_muts, deferred)
                || ei
                    .else_branch
                    .as_ref()
                    .is_some_and(|(_, e)| expr_is_impure_inner(e, env, local_muts, deferred))
        }
        Expr::Match(em) => {
            expr_is_impure_inner(&em.expr, env, local_muts, deferred)
                || em.arms.iter().any(|arm| {
                    arm.guard
                        .as_ref()
                        .is_some_and(|(_, g)| expr_is_impure_inner(g, env, local_muts, deferred))
                        || expr_is_impure_inner(&arm.body, env, local_muts, deferred)
                })
        }
        Expr::ForLoop(ef) => {
            expr_is_impure_inner(&ef.expr, env, local_muts, deferred)
                || block_is_impure(&ef.body, env, local_muts, deferred)
        }
        Expr::While(ew) => {
            expr_is_impure_inner(&ew.cond, env, local_muts, deferred)
                || block_is_impure(&ew.body, env, local_muts, deferred)
        }
        Expr::Loop(el) => block_is_impure(&el.body, env, local_muts, deferred),
        Expr::Tuple(et) => et
            .elems
            .iter()
            .any(|e| expr_is_impure_inner(e, env, local_muts, deferred)),
        Expr::Array(ea) => ea
            .elems
            .iter()
            .any(|e| expr_is_impure_inner(e, env, local_muts, deferred)),
        Expr::Unary(eu) => expr_is_impure_inner(&eu.expr, env, local_muts, deferred),
        Expr::Paren(ep) => expr_is_impure_inner(&ep.expr, env, local_muts, deferred),
        Expr::Group(eg) => expr_is_impure_inner(&eg.expr, env, local_muts, deferred),
        Expr::Field(ef) => expr_is_impure_inner(&ef.base, env, local_muts, deferred),
        Expr::Index(ei) => {
            expr_is_impure_inner(&ei.expr, env, local_muts, deferred)
                || expr_is_impure_inner(&ei.index, env, local_muts, deferred)
        }
        Expr::Cast(ec) => expr_is_impure_inner(&ec.expr, env, local_muts, deferred),
        Expr::Let(el) => expr_is_impure_inner(&el.expr, env, local_muts, deferred),
        Expr::Struct(es) => {
            es.fields
                .iter()
                .any(|f| expr_is_impure_inner(&f.expr, env, local_muts, deferred))
                || es
                    .rest
                    .as_ref()
                    .is_some_and(|r| expr_is_impure_inner(r, env, local_muts, deferred))
        }
        _ => false,
    }
}

pub(super) fn block_is_impure(
    block: &Block,
    env: &BindingEnv,
    outer_muts: &BTreeSet<String>,
    deferred: bool,
) -> bool {
    let mut local_muts = outer_muts.clone();
    for stmt in &block.stmts {
        match stmt {
            Stmt::Local(l) => {
                if let Some(init) = &l.init {
                    if expr_is_impure_inner(&init.expr, env, &mut local_muts, deferred) {
                        return true;
                    }
                    if let Some((_, div)) = &init.diverge {
                        if expr_is_impure_inner(div, env, &mut local_muts, deferred) {
                            return true;
                        }
                    }
                }
                let mut ids = Vec::new();
                collect_pat_idents(&l.pat, &mut ids);
                for (id, is_mut) in ids {
                    if is_mut {
                        local_muts.insert(id.to_string());
                    }
                }
            }
            Stmt::Expr(e, _) => {
                if expr_is_impure_inner(e, env, &mut local_muts, deferred) {
                    return true;
                }
            }
            Stmt::Macro(m) => {
                if path_ends_with(&m.mac.path, "js") {
                    return true;
                }
            }
            Stmt::Item(_) => {}
        }
    }
    false
}

pub(super) fn rsx_node_is_impure(node: &RsxNode, env: &BindingEnv) -> bool {
    match node {
        RsxNode::Html(HtmlElement {
            attrs,
            key,
            children,
            ..
        }) => {
            key.as_ref().is_some_and(|k| match k {
                KeyValue::Expr(e) => expr_is_impure(e, env, false),
                KeyValue::Lit(_) => false,
            }) || attrs.iter().any(|attr| match attr {
                HtmlAttr::Prop {
                    value: AttrValue::Expr(e),
                    ..
                } => expr_is_impure(e, env, false),
                HtmlAttr::Prop { .. } => false,
                HtmlAttr::Event { handler, .. } => expr_is_impure(handler, env, true),
                HtmlAttr::Spread(e) => expr_is_impure(e, env, false),
            }) || children.iter().any(|c| rsx_child_is_impure(c, env))
        }
        RsxNode::Component(ComponentElement {
            attrs,
            key,
            children,
            ..
        }) => {
            key.as_ref().is_some_and(|k| match k {
                KeyValue::Expr(e) => expr_is_impure(e, env, false),
                KeyValue::Lit(_) => false,
            }) || attrs.iter().any(|a| match a {
                ComponentAttr::Prop(p) => match &p.value {
                    AttrValue::Expr(e) => expr_is_impure(e, env, false),
                    _ => false,
                },
                ComponentAttr::Spread(e) => expr_is_impure(e, env, false),
            }) || children.iter().any(|c| rsx_child_is_impure(c, env))
        }
        RsxNode::Fragment(Fragment { children }) => {
            children.iter().any(|c| rsx_child_is_impure(c, env))
        }
    }
}

fn rsx_if_is_impure(rsx_if: &RsxIf, env: &BindingEnv) -> bool {
    expr_is_impure(&rsx_if.cond, env, false)
        || rsx_if
            .then_children
            .iter()
            .any(|c| rsx_child_is_impure(c, env))
        || rsx_if.else_branch.as_ref().is_some_and(|e| match e {
            RsxElse::ElseIf(nested) => rsx_if_is_impure(nested, env),
            RsxElse::Else(children) => children.iter().any(|c| rsx_child_is_impure(c, env)),
        })
}

pub(super) fn rsx_child_is_impure(child: &RsxChild, env: &BindingEnv) -> bool {
    match child {
        RsxChild::Node(n) => rsx_node_is_impure(n, env),
        RsxChild::Expr(e) => expr_is_impure(e, env, false),
        RsxChild::Text(_) => false,
        RsxChild::If(rsx_if) => rsx_if_is_impure(rsx_if, env),
        RsxChild::For(rsx_for) => {
            expr_is_impure(&rsx_for.iter, env, false)
                || rsx_for.body.iter().any(|c| rsx_child_is_impure(c, env))
        }
    }
}

pub(super) fn expr_targets_only_local_mut(expr: &Expr, local_muts: &BTreeSet<String>) -> bool {
    match unwrap_expr(expr) {
        Expr::Path(p)
            if p.qself.is_none()
                && p.path.leading_colon.is_none()
                && p.path.segments.len() == 1 =>
        {
            local_muts.contains(&p.path.segments[0].ident.to_string())
        }
        Expr::Field(ef) => expr_targets_only_local_mut(&ef.base, local_muts),
        Expr::Index(ei) => expr_targets_only_local_mut(&ei.expr, local_muts),
        Expr::Unary(eu) => expr_targets_only_local_mut(&eu.expr, local_muts),
        _ => false,
    }
}

pub(super) fn is_assign_binop(op: &BinOp) -> bool {
    matches!(
        op,
        BinOp::AddAssign(_)
            | BinOp::SubAssign(_)
            | BinOp::MulAssign(_)
            | BinOp::DivAssign(_)
            | BinOp::RemAssign(_)
            | BinOp::BitXorAssign(_)
            | BinOp::BitAndAssign(_)
            | BinOp::BitOrAssign(_)
            | BinOp::ShlAssign(_)
            | BinOp::ShrAssign(_)
    )
}

pub(crate) fn expr_contains_rsx(expr: &Expr) -> bool {
    match expr {
        Expr::Macro(m) => is_rsx_macro(m),
        Expr::Call(c) => c.args.iter().any(expr_contains_rsx),
        Expr::MethodCall(mc) => {
            expr_contains_rsx(&mc.receiver) || mc.args.iter().any(expr_contains_rsx)
        }
        Expr::Closure(cl) => expr_contains_rsx(&cl.body),
        Expr::If(ei) => {
            ei.then_branch.stmts.iter().any(stmt_contains_rsx)
                || ei
                    .else_branch
                    .as_ref()
                    .is_some_and(|(_, e)| expr_contains_rsx(e))
        }
        Expr::Match(em) => em.arms.iter().any(|a| expr_contains_rsx(&a.body)),
        Expr::Block(eb) => eb.block.stmts.iter().any(stmt_contains_rsx),
        Expr::ForLoop(ef) => ef.body.stmts.iter().any(stmt_contains_rsx),
        Expr::Tuple(et) => et.elems.iter().any(expr_contains_rsx),
        Expr::Array(ea) => ea.elems.iter().any(expr_contains_rsx),
        Expr::Paren(p) => expr_contains_rsx(&p.expr),
        Expr::Group(g) => expr_contains_rsx(&g.expr),
        _ => false,
    }
}

pub(crate) fn stmt_contains_rsx(stmt: &Stmt) -> bool {
    match stmt {
        Stmt::Local(l) => l.init.as_ref().is_some_and(|i| expr_contains_rsx(&i.expr)),
        Stmt::Expr(e, _) => expr_contains_rsx(e),
        Stmt::Macro(m) => path_ends_with(&m.mac.path, "rsx"),
        Stmt::Item(_) => false,
    }
}

/// Conservatively collects identifiers that appear in potential move positions across `stmts`
/// (anything other than `&ident` or the receiver of a known read-only method call).
pub(crate) fn collect_moved_idents(stmts: &[Stmt]) -> BTreeSet<String> {
    let mut moved = BTreeSet::new();
    for stmt in stmts {
        scan_moved_stmt(stmt, &mut moved);
    }
    moved
}

pub(super) fn scan_moved_stmt(stmt: &Stmt, moved: &mut BTreeSet<String>) {
    match stmt {
        Stmt::Local(l) => {
            if let Some(init) = &l.init {
                scan_moved_expr(&init.expr, moved);
                if let Some((_, div)) = &init.diverge {
                    scan_moved_expr(div, moved);
                }
            }
        }
        Stmt::Expr(e, _) => scan_moved_expr(e, moved),
        Stmt::Macro(sm) => {
            if path_ends_with(&sm.mac.path, "rsx") {
                if let Ok(node) = rsx::parse_rsx_tokens(sm.mac.tokens.clone()) {
                    scan_moved_rsx_node(&node, moved);
                }
            }
        }
        Stmt::Item(_) => {}
    }
}

pub(super) fn scan_moved_expr(expr: &Expr, moved: &mut BTreeSet<String>) {
    match expr {
        Expr::Path(p)
            if p.qself.is_none()
                && p.path.leading_colon.is_none()
                && p.path.segments.len() == 1 =>
        {
            moved.insert(p.path.segments[0].ident.to_string());
        }
        Expr::Reference(er) => {
            // `&x` borrows `x` without moving it.
            if !is_bare_ident_expr(&er.expr) {
                scan_moved_expr(&er.expr, moved);
            }
        }
        Expr::MethodCall(mc) => {
            let borrowing_method = matches!(
                mc.method.to_string().as_str(),
                "get" | "with" | "clone" | "len" | "is_empty" | "as_str" | "iter" | "trim"
            );
            if !(borrowing_method && is_bare_ident_expr(&mc.receiver)) {
                scan_moved_expr(&mc.receiver, moved);
            }
            for arg in &mc.args {
                scan_moved_expr(arg, moved);
            }
        }
        Expr::Field(ef) => {
            if !is_bare_ident_expr(&ef.base) {
                scan_moved_expr(&ef.base, moved);
            }
        }
        Expr::Call(ec) => {
            scan_moved_expr(&ec.func, moved);
            for arg in &ec.args {
                scan_moved_expr(arg, moved);
            }
        }
        Expr::Block(eb) => {
            for s in &eb.block.stmts {
                scan_moved_stmt(s, moved);
            }
        }
        Expr::If(ei) => {
            scan_moved_expr(&ei.cond, moved);
            for s in &ei.then_branch.stmts {
                scan_moved_stmt(s, moved);
            }
            if let Some((_, e)) = &ei.else_branch {
                scan_moved_expr(e, moved);
            }
        }
        Expr::Match(em) => {
            scan_moved_expr(&em.expr, moved);
            for arm in &em.arms {
                if let Some((_, g)) = &arm.guard {
                    scan_moved_expr(g, moved);
                }
                scan_moved_expr(&arm.body, moved);
            }
        }
        Expr::Closure(cl) => {
            // A `move |...|` closure may move any captured variable, UNLESS only read via `&`/method.
            if cl.capture.is_some() {
                scan_moved_expr(&cl.body, moved);
            }
        }
        Expr::Binary(eb) => {
            // Binary operators on Copy primitives don't move `State<T>` etc., still scan subexprs
            // except bare idents in comparisons/arithmetic.
            if !is_bare_ident_expr(&eb.left) {
                scan_moved_expr(&eb.left, moved);
            }
            if !is_bare_ident_expr(&eb.right) {
                scan_moved_expr(&eb.right, moved);
            }
        }
        Expr::Unary(eu) => {
            if !is_bare_ident_expr(&eu.expr) {
                scan_moved_expr(&eu.expr, moved);
            }
        }
        Expr::Cast(ec) => {
            if !is_bare_ident_expr(&ec.expr) {
                scan_moved_expr(&ec.expr, moved);
            }
        }
        Expr::Paren(ep) => scan_moved_expr(&ep.expr, moved),
        Expr::Group(eg) => scan_moved_expr(&eg.expr, moved),
        Expr::Tuple(et) => {
            for e in &et.elems {
                scan_moved_expr(e, moved);
            }
        }
        Expr::Array(ea) => {
            for e in &ea.elems {
                scan_moved_expr(e, moved);
            }
        }
        Expr::Struct(es) => {
            for f in &es.fields {
                scan_moved_expr(&f.expr, moved);
            }
            if let Some(r) = &es.rest {
                scan_moved_expr(r, moved);
            }
        }
        Expr::ForLoop(ef) => {
            scan_moved_expr(&ef.expr, moved);
            for s in &ef.body.stmts {
                scan_moved_stmt(s, moved);
            }
        }
        Expr::Macro(mac) if is_rsx_macro(mac) => {
            if let Ok(node) = rsx::parse_rsx_tokens(mac.mac.tokens.clone()) {
                scan_moved_rsx_node(&node, moved);
            }
        }
        _ => {}
    }
}

fn scan_moved_rsx_node(node: &RsxNode, moved: &mut BTreeSet<String>) {
    match node {
        RsxNode::Html(HtmlElement {
            attrs,
            key,
            children,
            ..
        }) => {
            if let Some(KeyValue::Expr(e)) = key {
                scan_moved_expr(e, moved);
            }
            for attr in attrs {
                match attr {
                    HtmlAttr::Prop {
                        value: AttrValue::Expr(e),
                        ..
                    }
                    | HtmlAttr::Event { handler: e, .. }
                    | HtmlAttr::Spread(e) => scan_moved_expr(e, moved),
                    HtmlAttr::Prop { .. } => {}
                }
            }
            for child in children {
                scan_moved_rsx_child(child, moved);
            }
        }
        RsxNode::Component(ComponentElement {
            attrs,
            key,
            children,
            ..
        }) => {
            if let Some(KeyValue::Expr(e)) = key {
                scan_moved_expr(e, moved);
            }
            for attr in attrs {
                match attr {
                    ComponentAttr::Prop(p) => {
                        if let AttrValue::Expr(e) = &p.value {
                            scan_moved_expr(e, moved);
                        }
                    }
                    ComponentAttr::Spread(e) => scan_moved_expr(e, moved),
                }
            }
            for child in children {
                scan_moved_rsx_child(child, moved);
            }
        }
        RsxNode::Fragment(Fragment { children }) => {
            for child in children {
                scan_moved_rsx_child(child, moved);
            }
        }
    }
}

fn scan_moved_rsx_if(rsx_if: &RsxIf, moved: &mut BTreeSet<String>) {
    scan_moved_expr(&rsx_if.cond, moved);
    for child in &rsx_if.then_children {
        scan_moved_rsx_child(child, moved);
    }
    if let Some(else_br) = &rsx_if.else_branch {
        match else_br {
            RsxElse::ElseIf(nested) => scan_moved_rsx_if(nested, moved),
            RsxElse::Else(children) => {
                for child in children {
                    scan_moved_rsx_child(child, moved);
                }
            }
        }
    }
}

fn scan_moved_rsx_child(child: &RsxChild, moved: &mut BTreeSet<String>) {
    match child {
        RsxChild::Node(n) => scan_moved_rsx_node(n, moved),
        RsxChild::Expr(e) => scan_moved_expr(e, moved),
        RsxChild::Text(_) => {}
        RsxChild::If(rsx_if) => scan_moved_rsx_if(rsx_if, moved),
        RsxChild::For(rsx_for) => {
            scan_moved_expr(&rsx_for.iter, moved);
            for c in &rsx_for.body {
                scan_moved_rsx_child(c, moved);
            }
        }
    }
}

pub(super) fn is_bare_ident_expr(expr: &Expr) -> bool {
    matches!(
        unwrap_expr(expr),
        Expr::Path(p)
            if p.qself.is_none() && p.path.leading_colon.is_none() && p.path.segments.len() == 1
    )
}

pub(super) fn expr_has_mut_ref_or_closure(expr: &Expr) -> bool {
    match expr {
        Expr::Closure(_) => true,
        Expr::Reference(er) => er.mutability.is_some() || expr_has_mut_ref_or_closure(&er.expr),
        Expr::Call(ec) => {
            expr_has_mut_ref_or_closure(&ec.func) || ec.args.iter().any(expr_has_mut_ref_or_closure)
        }
        Expr::MethodCall(mc) => {
            expr_has_mut_ref_or_closure(&mc.receiver)
                || mc.args.iter().any(expr_has_mut_ref_or_closure)
        }
        Expr::Block(eb) => eb.block.stmts.iter().any(|s| match s {
            Stmt::Local(l) => l
                .init
                .as_ref()
                .is_some_and(|i| expr_has_mut_ref_or_closure(&i.expr)),
            Stmt::Expr(e, _) => expr_has_mut_ref_or_closure(e),
            _ => false,
        }),
        Expr::If(ei) => {
            expr_has_mut_ref_or_closure(&ei.cond)
                || ei.then_branch.stmts.iter().any(|s| match s {
                    Stmt::Local(l) => l
                        .init
                        .as_ref()
                        .is_some_and(|i| expr_has_mut_ref_or_closure(&i.expr)),
                    Stmt::Expr(e, _) => expr_has_mut_ref_or_closure(e),
                    _ => false,
                })
                || ei
                    .else_branch
                    .as_ref()
                    .is_some_and(|(_, e)| expr_has_mut_ref_or_closure(e))
        }
        Expr::Tuple(et) => et.elems.iter().any(expr_has_mut_ref_or_closure),
        Expr::Array(ea) => ea.elems.iter().any(expr_has_mut_ref_or_closure),
        Expr::Binary(eb) => {
            expr_has_mut_ref_or_closure(&eb.left) || expr_has_mut_ref_or_closure(&eb.right)
        }
        Expr::Unary(eu) => expr_has_mut_ref_or_closure(&eu.expr),
        Expr::Paren(ep) => expr_has_mut_ref_or_closure(&ep.expr),
        Expr::Group(eg) => expr_has_mut_ref_or_closure(&eg.expr),
        Expr::Field(ef) => expr_has_mut_ref_or_closure(&ef.base),
        Expr::Index(ei) => {
            expr_has_mut_ref_or_closure(&ei.expr) || expr_has_mut_ref_or_closure(&ei.index)
        }
        Expr::Cast(ec) => expr_has_mut_ref_or_closure(&ec.expr),
        Expr::Struct(es) => {
            es.fields
                .iter()
                .any(|f| expr_has_mut_ref_or_closure(&f.expr))
                || es
                    .rest
                    .as_ref()
                    .is_some_and(|r| expr_has_mut_ref_or_closure(r))
        }
        _ => false,
    }
}

pub(crate) fn stmts_mutate_ident(stmts: &[Stmt], target: &str) -> bool {
    let mut target_set = BTreeSet::new();
    target_set.insert(target.to_owned());
    stmts.iter().any(|s| stmt_mutates_any(s, &target_set))
}

fn stmt_mutates_any(stmt: &Stmt, targets: &BTreeSet<String>) -> bool {
    match stmt {
        Stmt::Local(l) => l.init.as_ref().is_some_and(|i| {
            expr_mutates_any(&i.expr, targets)
                || i.diverge
                    .as_ref()
                    .is_some_and(|(_, e)| expr_mutates_any(e, targets))
        }),
        Stmt::Expr(e, _) => expr_mutates_any(e, targets),
        Stmt::Item(_) | Stmt::Macro(_) => false,
    }
}

fn expr_mutates_any(expr: &Expr, targets: &BTreeSet<String>) -> bool {
    match expr {
        Expr::Assign(ea) => {
            expr_targets_only_local_mut(&ea.left, targets)
                || expr_mutates_any(&ea.left, targets)
                || expr_mutates_any(&ea.right, targets)
        }
        Expr::Binary(eb) => {
            (is_assign_binop(&eb.op) && expr_targets_only_local_mut(&eb.left, targets))
                || expr_mutates_any(&eb.left, targets)
                || expr_mutates_any(&eb.right, targets)
        }
        Expr::Reference(er) => {
            (er.mutability.is_some() && expr_targets_only_local_mut(&er.expr, targets))
                || expr_mutates_any(&er.expr, targets)
        }
        Expr::MethodCall(mc) => {
            let mname = mc.method.to_string();
            let mutating = matches!(
                mname.as_str(),
                "push"
                    | "pop"
                    | "insert"
                    | "remove"
                    | "clear"
                    | "sort"
                    | "sort_by"
                    | "sort_unstable"
                    | "extend"
                    | "retain"
                    | "append"
                    | "swap"
                    | "reverse"
                    | "truncate"
                    | "drain"
                    | "iter_mut"
            );
            (mutating && expr_targets_only_local_mut(&mc.receiver, targets))
                || expr_mutates_any(&mc.receiver, targets)
                || mc.args.iter().any(|a| expr_mutates_any(a, targets))
        }
        Expr::Call(ec) => {
            expr_mutates_any(&ec.func, targets)
                || ec.args.iter().any(|a| expr_mutates_any(a, targets))
        }
        Expr::Block(eb) => eb.block.stmts.iter().any(|s| stmt_mutates_any(s, targets)),
        Expr::If(ei) => {
            expr_mutates_any(&ei.cond, targets)
                || ei
                    .then_branch
                    .stmts
                    .iter()
                    .any(|s| stmt_mutates_any(s, targets))
                || ei
                    .else_branch
                    .as_ref()
                    .is_some_and(|(_, e)| expr_mutates_any(e, targets))
        }
        Expr::Match(em) => {
            expr_mutates_any(&em.expr, targets)
                || em.arms.iter().any(|a| {
                    a.guard
                        .as_ref()
                        .is_some_and(|(_, g)| expr_mutates_any(g, targets))
                        || expr_mutates_any(&a.body, targets)
                })
        }
        Expr::ForLoop(ef) => {
            expr_mutates_any(&ef.expr, targets)
                || ef.body.stmts.iter().any(|s| stmt_mutates_any(s, targets))
        }
        Expr::While(ew) => {
            expr_mutates_any(&ew.cond, targets)
                || ew.body.stmts.iter().any(|s| stmt_mutates_any(s, targets))
        }
        Expr::Loop(el) => el.body.stmts.iter().any(|s| stmt_mutates_any(s, targets)),
        Expr::Closure(cl) => expr_mutates_any(&cl.body, targets),
        Expr::Paren(ep) => expr_mutates_any(&ep.expr, targets),
        Expr::Group(eg) => expr_mutates_any(&eg.expr, targets),
        Expr::Tuple(et) => et.elems.iter().any(|e| expr_mutates_any(e, targets)),
        Expr::Array(ea) => ea.elems.iter().any(|e| expr_mutates_any(e, targets)),
        Expr::Field(ef) => expr_mutates_any(&ef.base, targets),
        Expr::Index(ei) => {
            expr_mutates_any(&ei.expr, targets) || expr_mutates_any(&ei.index, targets)
        }
        _ => false,
    }
}
