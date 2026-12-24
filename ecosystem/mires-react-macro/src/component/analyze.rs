//! Hook signature hashing and flattening eligibility analysis for `#[component]`.

use syn::ItemFn;

pub(super) struct FlattenPlan {
    pub(super) fresh_html_tail: bool,
}

pub(super) fn collect_hook_signature_hash(block: &syn::Block) -> Option<String> {
    let mut hooks = Vec::new();
    collect_hooks_in_block(block, &mut hooks);
    if hooks.is_empty() {
        return None;
    }
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for (idx, name) in hooks.iter().enumerate() {
        if idx > 0 {
            hash ^= u64::from(b'|');
            hash = hash.wrapping_mul(0x0100_0000_01b3);
        }
        for &b in name.as_bytes() {
            hash ^= u64::from(b);
            hash = hash.wrapping_mul(0x0100_0000_01b3);
        }
    }
    Some(format!("h:{hash:016x}"))
}

fn collect_hooks_in_block(block: &syn::Block, out: &mut Vec<String>) {
    for stmt in &block.stmts {
        match stmt {
            syn::Stmt::Local(local) => {
                if let Some(init) = &local.init {
                    collect_hooks_in_expr(&init.expr, out);
                    if let Some((_, div)) = &init.diverge {
                        collect_hooks_in_expr(div, out);
                    }
                }
            }
            syn::Stmt::Expr(expr, _) => collect_hooks_in_expr(expr, out),
            syn::Stmt::Item(_) | syn::Stmt::Macro(_) => {}
        }
    }
}

fn collect_hooks_in_expr(expr: &syn::Expr, out: &mut Vec<String>) {
    match expr {
        syn::Expr::Call(ec) => {
            if let syn::Expr::Path(p) = &*ec.func {
                if let Some(seg) = p.path.segments.last() {
                    let name = seg.ident.to_string();
                    if name.starts_with("use_") {
                        out.push(name);
                    }
                }
            }
            collect_hooks_in_expr(&ec.func, out);
            for arg in &ec.args {
                collect_hooks_in_expr(arg, out);
            }
        }
        syn::Expr::MethodCall(mc) => {
            collect_hooks_in_expr(&mc.receiver, out);
            for arg in &mc.args {
                collect_hooks_in_expr(arg, out);
            }
        }
        syn::Expr::Block(eb) => collect_hooks_in_block(&eb.block, out),
        syn::Expr::If(ei) => {
            collect_hooks_in_expr(&ei.cond, out);
            collect_hooks_in_block(&ei.then_branch, out);
            if let Some((_, e)) = &ei.else_branch {
                collect_hooks_in_expr(e, out);
            }
        }
        syn::Expr::Match(em) => {
            collect_hooks_in_expr(&em.expr, out);
            for arm in &em.arms {
                if let Some((_, g)) = &arm.guard {
                    collect_hooks_in_expr(g, out);
                }
                collect_hooks_in_expr(&arm.body, out);
            }
        }
        syn::Expr::Paren(ep) => collect_hooks_in_expr(&ep.expr, out),
        syn::Expr::Group(eg) => collect_hooks_in_expr(&eg.expr, out),
        syn::Expr::Tuple(et) => {
            for e in &et.elems {
                collect_hooks_in_expr(e, out);
            }
        }
        syn::Expr::Array(ea) => {
            for e in &ea.elems {
                collect_hooks_in_expr(e, out);
            }
        }
        syn::Expr::Binary(eb) => {
            collect_hooks_in_expr(&eb.left, out);
            collect_hooks_in_expr(&eb.right, out);
        }
        syn::Expr::Unary(eu) => collect_hooks_in_expr(&eu.expr, out),
        syn::Expr::Reference(er) => collect_hooks_in_expr(&er.expr, out),
        syn::Expr::Field(ef) => collect_hooks_in_expr(&ef.base, out),
        syn::Expr::Index(ei) => {
            collect_hooks_in_expr(&ei.expr, out);
            collect_hooks_in_expr(&ei.index, out);
        }
        syn::Expr::Cast(ec) => collect_hooks_in_expr(&ec.expr, out),
        syn::Expr::Let(el) => collect_hooks_in_expr(&el.expr, out),
        syn::Expr::Assign(ea) => {
            collect_hooks_in_expr(&ea.left, out);
            collect_hooks_in_expr(&ea.right, out);
        }
        syn::Expr::Return(er) => {
            if let Some(v) = &er.expr {
                collect_hooks_in_expr(v, out);
            }
        }
        syn::Expr::ForLoop(ef) => {
            collect_hooks_in_expr(&ef.expr, out);
            collect_hooks_in_block(&ef.body, out);
        }
        syn::Expr::While(ew) => {
            collect_hooks_in_expr(&ew.cond, out);
            collect_hooks_in_block(&ew.body, out);
        }
        syn::Expr::Loop(el) => collect_hooks_in_block(&el.body, out),
        syn::Expr::Struct(es) => {
            for f in &es.fields {
                collect_hooks_in_expr(&f.expr, out);
            }
            if let Some(r) = &es.rest {
                collect_hooks_in_expr(r, out);
            }
        }
        // Do not descend into closures (event handlers / effect bodies do not call component hooks).
        _ => {}
    }
}

fn unwrap_expr(mut expr: &syn::Expr) -> &syn::Expr {
    loop {
        match expr {
            syn::Expr::Group(g) => expr = &g.expr,
            syn::Expr::Paren(p) => expr = &p.expr,
            _ => return expr,
        }
    }
}

pub(super) fn block_has_hook(block: &syn::Block) -> bool {
    block.stmts.iter().any(stmt_has_hook)
}

fn stmt_has_hook(stmt: &syn::Stmt) -> bool {
    match stmt {
        syn::Stmt::Local(l) => l.init.as_ref().is_some_and(|init| {
            expr_has_hook(&init.expr)
                || init.diverge.as_ref().is_some_and(|(_, e)| expr_has_hook(e))
        }),
        syn::Stmt::Expr(e, _) => expr_has_hook(e),
        syn::Stmt::Item(_) | syn::Stmt::Macro(_) => false,
    }
}

fn direct_hook_callee_name(expr: &syn::Expr) -> Option<String> {
    let syn::Expr::Call(call) = unwrap_expr(expr) else {
        return None;
    };
    let syn::Expr::Path(p) = unwrap_expr(&call.func) else {
        return None;
    };
    let last = p.path.segments.last()?.ident.to_string();
    last.starts_with("use_").then_some(last)
}

fn expr_has_hook(expr: &syn::Expr) -> bool {
    if direct_hook_callee_name(expr).is_some() {
        return true;
    }
    match expr {
        syn::Expr::Call(ec) => expr_has_hook(&ec.func) || ec.args.iter().any(expr_has_hook),
        syn::Expr::MethodCall(mc) => {
            expr_has_hook(&mc.receiver) || mc.args.iter().any(expr_has_hook)
        }
        syn::Expr::Block(eb) => block_has_hook(&eb.block),
        syn::Expr::If(ei) => {
            expr_has_hook(&ei.cond)
                || block_has_hook(&ei.then_branch)
                || ei
                    .else_branch
                    .as_ref()
                    .is_some_and(|(_, e)| expr_has_hook(e))
        }
        syn::Expr::Match(em) => {
            expr_has_hook(&em.expr)
                || em.arms.iter().any(|arm| {
                    arm.guard.as_ref().is_some_and(|(_, g)| expr_has_hook(g))
                        || expr_has_hook(&arm.body)
                })
        }
        syn::Expr::Closure(cl) => expr_has_hook(&cl.body),
        syn::Expr::Tuple(et) => et.elems.iter().any(expr_has_hook),
        syn::Expr::Array(ea) => ea.elems.iter().any(expr_has_hook),
        syn::Expr::Binary(eb) => expr_has_hook(&eb.left) || expr_has_hook(&eb.right),
        syn::Expr::Unary(eu) => expr_has_hook(&eu.expr),
        syn::Expr::Paren(ep) => expr_has_hook(&ep.expr),
        syn::Expr::Group(eg) => expr_has_hook(&eg.expr),
        syn::Expr::Reference(er) => expr_has_hook(&er.expr),
        syn::Expr::Field(ef) => expr_has_hook(&ef.base),
        syn::Expr::Index(ei) => expr_has_hook(&ei.expr) || expr_has_hook(&ei.index),
        syn::Expr::Cast(ec) => expr_has_hook(&ec.expr),
        syn::Expr::Let(el) => expr_has_hook(&el.expr),
        syn::Expr::Assign(ea) => expr_has_hook(&ea.left) || expr_has_hook(&ea.right),
        syn::Expr::ForLoop(ef) => expr_has_hook(&ef.expr) || block_has_hook(&ef.body),
        syn::Expr::While(ew) => expr_has_hook(&ew.cond) || block_has_hook(&ew.body),
        syn::Expr::Loop(el) => block_has_hook(&el.body),
        syn::Expr::Struct(es) => {
            es.fields.iter().any(|f| expr_has_hook(&f.expr))
                || es.rest.as_ref().is_some_and(|r| expr_has_hook(r))
        }
        _ => false,
    }
}

fn block_tail_is_fresh_unkeyed_html_rsx(block: &syn::Block) -> bool {
    let Some(last) = block.stmts.last() else {
        return false;
    };
    let tokens = match last {
        syn::Stmt::Expr(expr, None) => match unwrap_expr(expr) {
            syn::Expr::Macro(mac) if path_ends_with(&mac.mac.path, "rsx") => {
                Some(mac.mac.tokens.clone())
            }
            _ => None,
        },
        syn::Stmt::Macro(sm) if sm.semi_token.is_none() && path_ends_with(&sm.mac.path, "rsx") => {
            Some(sm.mac.tokens.clone())
        }
        _ => None,
    };
    let Some(tokens) = tokens else {
        return false;
    };
    matches!(
        crate::rsx::parse_rsx_tokens(tokens),
        Ok(crate::rsx::RsxNode::Html(crate::rsx::HtmlElement {
            key: None,
            ..
        }))
    )
}

pub(super) fn build_flatten_plan(orig_fn: &ItemFn) -> FlattenPlan {
    let fresh_html_tail = block_tail_is_fresh_unkeyed_html_rsx(&orig_fn.block);
    FlattenPlan { fresh_html_tail }
}

pub(crate) fn is_diverging_tail(stmts: &[syn::Stmt]) -> bool {
    let Some(last) = stmts.last() else {
        return false;
    };
    let path = match last {
        syn::Stmt::Expr(syn::Expr::Macro(m), _) => &m.mac.path,
        syn::Stmt::Macro(m) => &m.mac.path,
        _ => return false,
    };
    ["todo", "unimplemented", "panic", "unreachable"]
        .iter()
        .any(|name| path_ends_with(path, name))
}

pub(crate) fn contains_early_return(block: &syn::Block) -> bool {
    block.stmts.iter().any(stmt_has_early_return)
}

fn stmt_has_early_return(stmt: &syn::Stmt) -> bool {
    match stmt {
        syn::Stmt::Local(l) => l.init.as_ref().is_some_and(|init| {
            expr_has_early_return(&init.expr)
                || init
                    .diverge
                    .as_ref()
                    .is_some_and(|(_, e)| expr_has_early_return(e))
        }),
        syn::Stmt::Expr(e, _) => expr_has_early_return(e),
        syn::Stmt::Item(_) | syn::Stmt::Macro(_) => false,
    }
}

fn expr_has_early_return(expr: &syn::Expr) -> bool {
    match expr {
        syn::Expr::Return(_) => true,
        // Closures have their own return target.
        syn::Expr::Closure(_) => false,
        syn::Expr::Block(eb) => contains_early_return(&eb.block),
        syn::Expr::If(ei) => {
            expr_has_early_return(&ei.cond)
                || contains_early_return(&ei.then_branch)
                || ei
                    .else_branch
                    .as_ref()
                    .is_some_and(|(_, e)| expr_has_early_return(e))
        }
        syn::Expr::Match(em) => {
            expr_has_early_return(&em.expr)
                || em.arms.iter().any(|arm| {
                    arm.guard
                        .as_ref()
                        .is_some_and(|(_, g)| expr_has_early_return(g))
                        || expr_has_early_return(&arm.body)
                })
        }
        syn::Expr::Loop(el) => contains_early_return(&el.body),
        syn::Expr::While(ew) => expr_has_early_return(&ew.cond) || contains_early_return(&ew.body),
        syn::Expr::ForLoop(ef) => {
            expr_has_early_return(&ef.expr) || contains_early_return(&ef.body)
        }
        syn::Expr::Call(ec) => {
            expr_has_early_return(&ec.func) || ec.args.iter().any(expr_has_early_return)
        }
        syn::Expr::MethodCall(mc) => {
            expr_has_early_return(&mc.receiver) || mc.args.iter().any(expr_has_early_return)
        }
        syn::Expr::Binary(eb) => {
            expr_has_early_return(&eb.left) || expr_has_early_return(&eb.right)
        }
        syn::Expr::Unary(eu) => expr_has_early_return(&eu.expr),
        syn::Expr::Paren(ep) => expr_has_early_return(&ep.expr),
        syn::Expr::Group(eg) => expr_has_early_return(&eg.expr),
        syn::Expr::Tuple(et) => et.elems.iter().any(expr_has_early_return),
        syn::Expr::Array(ea) => ea.elems.iter().any(expr_has_early_return),
        syn::Expr::Assign(ea) => {
            expr_has_early_return(&ea.left) || expr_has_early_return(&ea.right)
        }
        syn::Expr::Let(el) => expr_has_early_return(&el.expr),
        _ => false,
    }
}

pub(crate) fn path_ends_with(path: &syn::Path, name: &str) -> bool {
    path.segments.last().is_some_and(|s| s.ident == name)
}
