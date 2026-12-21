//! Compiled direct-to-HTML SSR companion codegen for `#[component]` and `rsx!`.
//!
//! For every SSR-eligible `#[component]`, generates a hidden companion function
//! `__mires_ssr_<Name>(...) -> SsrHtml` whose `rsx!` invocations expand into pre-fused
//! compile-time HTML string concatenation (omitting event-handler closures, skipping VDOM object
//! allocations, and rewriting `ctx.provider(val, body)` into `ssr_with_context(&ctx, val, || body)`
//! so nested child SSR calls observe the provided context value).

use proc_macro2::TokenStream;
use quote::{format_ident, quote, quote_spanned};
use syn::{Block, Expr, Ident, ItemFn, Stmt, Type};

use crate::props_common::strip_raw_ident;
use crate::rsx::{
    self, AttrValue, ComponentAttr, ComponentElement, HtmlAttr, HtmlElement, RsxChild, RsxElse,
    RsxFor, RsxIf, RsxMatch, RsxNode, TextSegment,
};

/// Returns `true` when `item_fn` can compile to a direct-to-HTML SSR companion function.
pub(crate) fn is_ssr_eligible(item_fn: &ItemFn) -> bool {
    !item_fn.block.stmts.is_empty() && !is_diverging_tail(&item_fn.block.stmts)
}

/// Returns `true` when `item_fn` is safe to register as a top-level `fn.__miresSsr` entry point
/// for `render_to_string(<Comp ... />)`.
///
/// Components whose parameters mention `ReactNode` or `Element` could receive pre-built VDOM or
/// unescaped text nodes constructed outside an active SSR pass when rendered as the root; they
/// still emit `__mires_ssr_render` for internal calls from parent SSR functions where `SSR_ACTIVE`
/// is already set. Components directly calling `use_id()` skip root registration so they go
/// straight to `react-dom/server` without throwing a bailout.
pub(crate) fn can_register_root_ssr(item_fn: &ItemFn, param_tys: &[&Type]) -> bool {
    if !is_ssr_eligible(item_fn) || block_calls_use_id(&item_fn.block) {
        return false;
    }
    !param_tys
        .iter()
        .any(|ty| type_mentions_react_node_or_el(ty))
}

/// Generates the hidden companion SSR function `__mires_ssr_<Name>(...) -> SsrHtml`.
pub(crate) fn generate_ssr_companion(
    orig_fn: &ItemFn,
    ssr_fn_ident: &Ident,
    cfg_attrs: &[&syn::Attribute],
) -> TokenStream {
    let mut ssr_fn = orig_fn.clone();
    ssr_fn.vis = syn::Visibility::Inherited;
    ssr_fn
        .attrs
        .retain(|a| a.path().is_ident("cfg") || a.path().is_ident("cfg_attr"));
    ssr_fn.sig.ident = ssr_fn_ident.clone();
    ssr_fn.sig.output = syn::parse_quote!(-> ::mires_react::__private::SsrHtml);

    let direct_html_tail =
        !contains_early_return(&ssr_fn.block) && try_rewrite_block_as_ssr_html(&mut ssr_fn.block);
    if !direct_html_tail {
        rewrite_block_for_ssr(&mut ssr_fn.block);
        let rewritten_block = &ssr_fn.block;
        *ssr_fn.block = syn::parse_quote! {{
            let __mires_ssr_el: ::mires_react::__private::Element =
                (|| -> ::mires_react::__private::Element #rewritten_block)();
            ::mires_react::__private::ssr_child(__mires_ssr_el)
        }};
    }

    quote! {
        #(#cfg_attrs)*
        #[doc(hidden)]
        #[allow(
            non_snake_case,
            unused_variables,
            unused_mut,
            dead_code,
            unreachable_code,
            clippy::all,
            reason = "generated direct-to-HTML SSR companion function"
        )]
        #ssr_fn
    }
}

fn type_mentions_react_node_or_el(ty: &Type) -> bool {
    match ty {
        Type::Path(tp) => tp.path.segments.iter().any(|seg| {
            let name = seg.ident.to_string();
            if name == "ReactNode" || name == "Element" {
                return true;
            }
            if let syn::PathArguments::AngleBracketed(ab) = &seg.arguments {
                ab.args.iter().any(|arg| match arg {
                    syn::GenericArgument::Type(inner) => type_mentions_react_node_or_el(inner),
                    _ => false,
                })
            } else {
                false
            }
        }),
        Type::Reference(r) => type_mentions_react_node_or_el(&r.elem),
        Type::Tuple(t) => t.elems.iter().any(type_mentions_react_node_or_el),
        Type::Array(a) => type_mentions_react_node_or_el(&a.elem),
        Type::Slice(s) => type_mentions_react_node_or_el(&s.elem),
        Type::Group(g) => type_mentions_react_node_or_el(&g.elem),
        Type::Paren(p) => type_mentions_react_node_or_el(&p.elem),
        _ => false,
    }
}

fn block_calls_use_id(block: &Block) -> bool {
    block.stmts.iter().any(|stmt| match stmt {
        Stmt::Local(l) => l.init.as_ref().is_some_and(|i| {
            expr_calls_use_id(&i.expr)
                || i.diverge
                    .as_ref()
                    .is_some_and(|(_, e)| expr_calls_use_id(e))
        }),
        Stmt::Expr(e, _) => expr_calls_use_id(e),
        Stmt::Item(_) | Stmt::Macro(_) => false,
    })
}

fn expr_calls_use_id(expr: &Expr) -> bool {
    match expr {
        Expr::Call(ec) => {
            if let Expr::Path(p) = &*ec.func {
                if p.path.segments.last().is_some_and(|s| {
                    matches!(
                        s.ident.to_string().as_str(),
                        "use_id" | "use_promise" | "use_js"
                    )
                }) {
                    return true;
                }
            }
            expr_calls_use_id(&ec.func) || ec.args.iter().any(expr_calls_use_id)
        }
        Expr::MethodCall(mc) => {
            expr_calls_use_id(&mc.receiver) || mc.args.iter().any(expr_calls_use_id)
        }
        Expr::Block(eb) => block_calls_use_id(&eb.block),
        Expr::If(ei) => {
            expr_calls_use_id(&ei.cond)
                || block_calls_use_id(&ei.then_branch)
                || ei
                    .else_branch
                    .as_ref()
                    .is_some_and(|(_, e)| expr_calls_use_id(e))
        }
        Expr::Match(em) => {
            expr_calls_use_id(&em.expr)
                || em.arms.iter().any(|a| {
                    a.guard.as_ref().is_some_and(|(_, g)| expr_calls_use_id(g))
                        || expr_calls_use_id(&a.body)
                })
        }
        Expr::Closure(cl) => expr_calls_use_id(&cl.body),
        Expr::Paren(ep) => expr_calls_use_id(&ep.expr),
        Expr::Group(eg) => expr_calls_use_id(&eg.expr),
        Expr::Tuple(et) => et.elems.iter().any(expr_calls_use_id),
        Expr::Array(ea) => ea.elems.iter().any(expr_calls_use_id),
        _ => false,
    }
}

// ---------------------------------------------------------------------------------------------
// AST Rewriter for SSR Companion Body
// ---------------------------------------------------------------------------------------------

fn rewrite_stmt_for_ssr(stmt: &mut Stmt) {
    match stmt {
        Stmt::Local(local) => {
            if let Some(init) = &mut local.init {
                rewrite_expr_for_ssr(&mut init.expr);
                if let Some((_, div)) = &mut init.diverge {
                    rewrite_expr_for_ssr(div);
                }
            }
        }
        Stmt::Expr(expr, _) => {
            rewrite_expr_for_ssr(expr);
        }
        Stmt::Macro(sm) if path_ends_with(&sm.mac.path, "rsx") => {
            if let Ok(node) = rsx::parse_rsx_tokens(sm.mac.tokens.clone()) {
                let expanded = expand_rsx_node_ssr(&node);
                if let Ok(expr) = syn::parse2::<Expr>(expanded) {
                    *stmt = Stmt::Expr(expr, sm.semi_token);
                }
            }
        }
        Stmt::Item(_) | Stmt::Macro(_) => {}
    }
}

fn rewrite_block_for_ssr(block: &mut Block) {
    for stmt in &mut block.stmts {
        rewrite_stmt_for_ssr(stmt);
    }
}

/// Attempts to rewrite `block` so its tail expression evaluates directly to [`SsrHtml`] without
/// wrapping through [`Element`]. Returns `false` (leaving `block` untouched) if the tail is not
/// a direct `rsx!` / `ctx.provider(..., rsx! { ... })` expression.
fn try_rewrite_block_as_ssr_html(block: &mut Block) -> bool {
    let mut candidate = block.clone();
    let Some((last, init)) = candidate.stmts.split_last_mut() else {
        return false;
    };
    let tail_ok = match last {
        Stmt::Expr(expr, None) => try_rewrite_expr_as_ssr_html(expr),
        Stmt::Macro(sm) if sm.semi_token.is_none() && path_ends_with(&sm.mac.path, "rsx") => {
            let Ok(node) = rsx::parse_rsx_tokens(sm.mac.tokens.clone()) else {
                return false;
            };
            let expanded = expand_rsx_node_ssr_html(&node);
            let Ok(expr) = syn::parse2::<Expr>(expanded) else {
                return false;
            };
            *last = Stmt::Expr(expr, None);
            true
        }
        _ => false,
    };
    if !tail_ok {
        return false;
    }
    for stmt in init {
        rewrite_stmt_for_ssr(stmt);
    }
    *block = candidate;
    true
}

fn try_rewrite_expr_as_ssr_html(expr: &mut Expr) -> bool {
    match expr {
        Expr::Macro(mac) if path_ends_with(&mac.mac.path, "rsx") => {
            let Ok(node) = rsx::parse_rsx_tokens(mac.mac.tokens.clone()) else {
                return false;
            };
            let expanded = expand_rsx_node_ssr_html(&node);
            let Ok(parsed) = syn::parse2::<Expr>(expanded) else {
                return false;
            };
            *expr = parsed;
            true
        }
        Expr::MethodCall(mc) if mc.method == "provider" && mc.args.len() == 2 => {
            let mut body_arg = mc.args[1].clone();
            if !try_rewrite_expr_as_ssr_html(&mut body_arg) {
                return false;
            }
            let mut recv = (*mc.receiver).clone();
            let mut val_arg = mc.args[0].clone();
            rewrite_expr_for_ssr(&mut recv);
            rewrite_expr_for_ssr(&mut val_arg);
            let Ok(rewritten) = syn::parse2::<Expr>(quote! {
                ::mires_react::__private::ssr_with_context(&(#recv), #val_arg, || #body_arg)
            }) else {
                return false;
            };
            *expr = rewritten;
            true
        }
        Expr::Paren(ep) => try_rewrite_expr_as_ssr_html(&mut ep.expr),
        Expr::Group(eg) => try_rewrite_expr_as_ssr_html(&mut eg.expr),
        Expr::Block(eb) if eb.label.is_none() => try_rewrite_block_as_ssr_html(&mut eb.block),
        _ => false,
    }
}

fn rewrite_expr_for_ssr(expr: &mut Expr) {
    match expr {
        Expr::Macro(mac) if path_ends_with(&mac.mac.path, "rsx") => {
            if let Ok(node) = rsx::parse_rsx_tokens(mac.mac.tokens.clone()) {
                let expanded = expand_rsx_node_ssr(&node);
                if let Ok(parsed) = syn::parse2::<Expr>(expanded) {
                    *expr = parsed;
                }
            }
        }
        Expr::MethodCall(mc) if mc.method == "provider" && mc.args.len() == 2 => {
            rewrite_expr_for_ssr(&mut mc.receiver);
            for arg in &mut mc.args {
                rewrite_expr_for_ssr(arg);
            }
            let recv = &mc.receiver;
            let val_arg = &mc.args[0];
            let body_arg = &mc.args[1];
            if let Ok(rewritten) = syn::parse2::<Expr>(quote! {
                ::mires_react::__private::ssr_with_context(&(#recv), #val_arg, || #body_arg)
            }) {
                *expr = rewritten;
            }
        }
        Expr::MethodCall(mc) => {
            rewrite_expr_for_ssr(&mut mc.receiver);
            for arg in &mut mc.args {
                rewrite_expr_for_ssr(arg);
            }
        }
        Expr::Call(ec) => {
            rewrite_expr_for_ssr(&mut ec.func);
            for arg in &mut ec.args {
                rewrite_expr_for_ssr(arg);
            }
        }
        Expr::Block(eb) => rewrite_block_for_ssr(&mut eb.block),
        Expr::If(ei) => {
            rewrite_expr_for_ssr(&mut ei.cond);
            rewrite_block_for_ssr(&mut ei.then_branch);
            if let Some((_, else_expr)) = &mut ei.else_branch {
                rewrite_expr_for_ssr(else_expr);
            }
        }
        Expr::Match(em) => {
            rewrite_expr_for_ssr(&mut em.expr);
            for arm in &mut em.arms {
                if let Some((_, g)) = &mut arm.guard {
                    rewrite_expr_for_ssr(g);
                }
                rewrite_expr_for_ssr(&mut arm.body);
            }
        }
        Expr::Closure(cl) => rewrite_expr_for_ssr(&mut cl.body),
        Expr::Paren(ep) => rewrite_expr_for_ssr(&mut ep.expr),
        Expr::Group(eg) => rewrite_expr_for_ssr(&mut eg.expr),
        Expr::Tuple(et) => {
            for e in &mut et.elems {
                rewrite_expr_for_ssr(e);
            }
        }
        Expr::Array(ea) => {
            for e in &mut ea.elems {
                rewrite_expr_for_ssr(e);
            }
        }
        Expr::Binary(eb) => {
            rewrite_expr_for_ssr(&mut eb.left);
            rewrite_expr_for_ssr(&mut eb.right);
        }
        Expr::Unary(eu) => rewrite_expr_for_ssr(&mut eu.expr),
        Expr::Reference(er) => rewrite_expr_for_ssr(&mut er.expr),
        Expr::Field(ef) => rewrite_expr_for_ssr(&mut ef.base),
        Expr::Index(ei) => {
            rewrite_expr_for_ssr(&mut ei.expr);
            rewrite_expr_for_ssr(&mut ei.index);
        }
        Expr::Cast(ec) => rewrite_expr_for_ssr(&mut ec.expr),
        Expr::Let(el) => rewrite_expr_for_ssr(&mut el.expr),
        Expr::Assign(ea) => {
            rewrite_expr_for_ssr(&mut ea.left);
            rewrite_expr_for_ssr(&mut ea.right);
        }
        Expr::Return(er) => {
            if let Some(val) = &mut er.expr {
                rewrite_expr_for_ssr(val);
            }
        }
        Expr::ForLoop(ef) => {
            rewrite_expr_for_ssr(&mut ef.expr);
            rewrite_block_for_ssr(&mut ef.body);
        }
        Expr::While(ew) => {
            rewrite_expr_for_ssr(&mut ew.cond);
            rewrite_block_for_ssr(&mut ew.body);
        }
        Expr::Loop(el) => rewrite_block_for_ssr(&mut el.body),
        Expr::Struct(es) => {
            for f in &mut es.fields {
                rewrite_expr_for_ssr(&mut f.expr);
            }
            if let Some(rest) = &mut es.rest {
                rewrite_expr_for_ssr(rest);
            }
        }
        _ => {}
    }
}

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

fn stmt_has_early_return(stmt: &Stmt) -> bool {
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

fn expr_has_early_return(expr: &Expr) -> bool {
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

pub(crate) fn path_ends_with(path: &syn::Path, name: &str) -> bool {
    path.segments.last().is_some_and(|s| s.ident == name)
}

// ---------------------------------------------------------------------------------------------
// Compile-time fused HTML string expansion for `rsx!`
// ---------------------------------------------------------------------------------------------

enum SsrPart {
    Static(String),
    Dyn(TokenStream),
}

#[derive(Default)]
struct SsrParts {
    parts: Vec<SsrPart>,
}

impl SsrParts {
    fn push_static(&mut self, s: &str) {
        if s.is_empty() {
            return;
        }
        if let Some(SsrPart::Static(prev)) = self.parts.last_mut() {
            prev.push_str(s);
        } else {
            self.parts.push(SsrPart::Static(s.to_owned()));
        }
    }

    fn push_dyn(&mut self, tokens: TokenStream) {
        self.parts.push(SsrPart::Dyn(tokens));
    }

    fn into_ssr_html_tokens(self) -> TokenStream {
        let mut iter = self.parts.into_iter().map(|part| match part {
            SsrPart::Static(s) => quote! { ::mires_react::__private::ssr_html_from_str(#s) },
            SsrPart::Dyn(t) => t,
        });
        let Some(first) = iter.next() else {
            return quote! { ::mires_react::__private::SsrHtml::empty() };
        };
        iter.fold(first, |acc, next| {
            quote! { ::mires_react::__private::ssr_add(#acc, #next) }
        })
    }
}

fn expand_rsx_node_ssr_html(node: &RsxNode) -> TokenStream {
    let mut parts = SsrParts::default();
    emit_node_into_parts(node, &mut parts);
    parts.into_ssr_html_tokens()
}

fn expand_rsx_node_ssr(node: &RsxNode) -> TokenStream {
    let html = expand_rsx_node_ssr_html(node);
    quote! { ::mires_react::__private::ssr_html_element(#html) }
}

fn emit_node_into_parts(node: &RsxNode, parts: &mut SsrParts) {
    match node {
        RsxNode::Html(el) => emit_html_into_parts(el, parts),
        RsxNode::Fragment(frag) => {
            emit_children_into_parts(&frag.children, parts);
        }
        RsxNode::Component(comp) => {
            parts.push_dyn(expand_component_ssr(comp));
        }
    }
}

fn emit_html_into_parts(el: &HtmlElement, parts: &mut SsrParts) {
    // `<textarea>` / `<select>` map `value`/`defaultValue` to inner content or `<option selected>`
    // in React SSR; bail out to `react-dom/server` for exact fidelity.
    if matches!(el.tag.as_str(), "textarea" | "select")
        || el.attrs.iter().any(|a| matches!(a, HtmlAttr::Spread(_)))
    {
        parts.push_dyn(quote! { ::mires_react::__private::ssr_bailout() });
        return;
    }

    parts.push_static("<");
    parts.push_static(&el.tag);

    for attr in &el.attrs {
        match attr {
            HtmlAttr::Event { .. } | HtmlAttr::Spread(_) => {
                // Event handlers are omitted during SSR; spreads already bailed out above.
            }
            HtmlAttr::Prop { js_name, value } => {
                if matches!(js_name.as_str(), "ref" | "key" | "children") {
                    continue;
                }
                if js_name == "dangerouslySetInnerHTML" {
                    parts.push_dyn(quote! { ::mires_react::__private::ssr_bailout() });
                    return;
                }
                if js_name == "style" {
                    match value {
                        AttrValue::Expr(expr) => {
                            let mut rewritten = expr.clone();
                            rewrite_expr_for_ssr(&mut rewritten);
                            parts.push_dyn(quote! {
                                ::mires_react::__private::ssr_attr_style(#rewritten)
                            });
                        }
                        AttrValue::Lit(lit) => {
                            parts.push_dyn(quote! {
                                ::mires_react::__private::ssr_attr_style(#lit)
                            });
                        }
                        AttrValue::BoolTrue(span) => {
                            parts.push_dyn(quote_spanned! { *span =>
                                ::mires_react::__private::ssr_attr_style(true)
                            });
                        }
                    }
                    continue;
                }
                let html_name = react_prop_to_html_attr(js_name);
                let is_bool_attr = is_html_boolean_attr(html_name);
                let is_data_aria = html_name.starts_with("aria-") || html_name.starts_with("data-");

                match value {
                    AttrValue::Lit(lit) => {
                        parts.push_static(" ");
                        parts.push_static(html_name);
                        parts.push_static("=\"");
                        parts.push_static(&escape_html_static(&lit.value()));
                        parts.push_static("\"");
                    }
                    AttrValue::BoolTrue(_) => {
                        if is_bool_attr {
                            parts.push_static(" ");
                            parts.push_static(html_name);
                            parts.push_static("=\"\"");
                        } else if is_data_aria {
                            parts.push_static(" ");
                            parts.push_static(html_name);
                            parts.push_static("=\"true\"");
                        }
                    }
                    AttrValue::Expr(expr) => {
                        let mut rewritten = expr.clone();
                        rewrite_expr_for_ssr(&mut rewritten);
                        if is_bool_attr {
                            let static_attr = format!(" {html_name}=\"\"");
                            parts.push_dyn(quote! {
                                ::mires_react::__private::ssr_attr_bool(#static_attr, #rewritten)
                            });
                        } else if is_data_aria {
                            let prefix = format!(" {html_name}=\"");
                            parts.push_dyn(quote! {
                                ::mires_react::__private::ssr_attr_data_aria(#prefix, #rewritten)
                            });
                        } else {
                            let prefix = format!(" {html_name}=\"");
                            parts.push_dyn(quote! {
                                ::mires_react::__private::ssr_attr_normal(#prefix, #rewritten)
                            });
                        }
                    }
                }
            }
        }
    }

    if is_void_html_tag(&el.tag) {
        parts.push_static("/>");
        return;
    }

    parts.push_static(">");
    emit_children_into_parts(&el.children, parts);
    parts.push_static("</");
    parts.push_static(&el.tag);
    parts.push_static(">");
}

fn is_guaranteed_html_element(child: &RsxChild) -> bool {
    matches!(child, RsxChild::Node(RsxNode::Html(_)))
}

fn child_to_ssr_html_tokens(child: &RsxChild) -> TokenStream {
    let mut sub = SsrParts::default();
    emit_child_into_parts(child, &mut sub);
    sub.into_ssr_html_tokens()
}

fn emit_children_into_parts(children: &[RsxChild], parts: &mut SsrParts) {
    let mut idx = 0;
    while idx < children.len() {
        if is_guaranteed_html_element(&children[idx]) {
            emit_child_into_parts(&children[idx], parts);
            idx += 1;
            continue;
        }
        let run_start = idx;
        while idx < children.len() && !is_guaranteed_html_element(&children[idx]) {
            idx += 1;
        }
        let run = &children[run_start..idx];
        if run.len() == 1 {
            emit_child_into_parts(&run[0], parts);
        } else if run.iter().all(|c| matches!(c, RsxChild::Text(_))) {
            let mut emitted_nonempty = false;
            for c in run {
                if let RsxChild::Text(lit) = c {
                    let text = lit.value();
                    if text.is_empty() {
                        continue;
                    }
                    if emitted_nonempty {
                        parts.push_static("<!-- -->");
                    }
                    parts.push_static(&escape_html_static(&text));
                    emitted_nonempty = true;
                }
            }
        } else {
            let mut iter = run.iter().map(child_to_ssr_html_tokens);
            let first = iter.next().expect("run has >= 2 children");
            let joined = iter.fold(first, |acc, next| {
                quote! { ::mires_react::__private::ssr_join_child(#acc, #next) }
            });
            parts.push_dyn(joined);
        }
    }
}

fn expand_ssr_children(children: &[RsxChild]) -> TokenStream {
    let mut parts = SsrParts::default();
    emit_children_into_parts(children, &mut parts);
    parts.into_ssr_html_tokens()
}

fn expand_rsx_if_ssr(rsx_if: &RsxIf) -> TokenStream {
    let mut cond = rsx_if.cond.clone();
    rewrite_expr_for_ssr(&mut cond);
    let then_html = expand_ssr_children(&rsx_if.then_children);
    match &rsx_if.else_branch {
        None => quote! {
            if #cond {
                #then_html
            } else {
                ::mires_react::__private::SsrHtml::empty()
            }
        },
        Some(RsxElse::ElseIf(nested)) => {
            let nested_if = expand_rsx_if_ssr(nested);
            quote! {
                if #cond {
                    #then_html
                } else #nested_if
            }
        }
        Some(RsxElse::Else(children)) => {
            let else_html = expand_ssr_children(children);
            quote! {
                if #cond {
                    #then_html
                } else {
                    #else_html
                }
            }
        }
    }
}

fn expand_rsx_for_ssr(rsx_for: &RsxFor) -> TokenStream {
    let pat = &rsx_for.pat;
    let mut iter = rsx_for.iter.clone();
    rewrite_expr_for_ssr(&mut iter);
    let body_html = expand_ssr_children(&rsx_for.body);
    let acc_ident = format_ident!("__mires_ssr_for");
    let body_is_html =
        !rsx_for.body.is_empty() && rsx_for.body.iter().all(is_guaranteed_html_element);
    let combine = if body_is_html {
        quote! { ::mires_react::__private::ssr_add(#acc_ident, #body_html) }
    } else {
        quote! { ::mires_react::__private::ssr_join_child(#acc_ident, #body_html) }
    };
    quote! {{
        let mut #acc_ident = ::mires_react::__private::SsrHtml::empty();
        for #pat in #iter {
            #acc_ident = #combine;
        }
        #acc_ident
    }}
}

fn expand_rsx_match_ssr(rsx_match: &RsxMatch) -> TokenStream {
    let mut expr = rsx_match.expr.clone();
    rewrite_expr_for_ssr(&mut expr);
    let arms = rsx_match.arms.iter().map(|arm| {
        let pat = &arm.pat;
        let guard = arm.guard.as_ref().map(|g| {
            let mut rewritten = g.clone();
            rewrite_expr_for_ssr(&mut rewritten);
            quote! { if #rewritten }
        });
        let body = expand_ssr_children(&arm.body);
        quote! { #pat #guard => { #body } }
    });
    quote! {
        match #expr {
            #(#arms)*
        }
    }
}

fn emit_child_into_parts(child: &RsxChild, parts: &mut SsrParts) {
    match child {
        RsxChild::Node(node) => emit_node_into_parts(node, parts),
        RsxChild::Text(lit) => parts.push_static(&escape_html_static(&lit.value())),
        RsxChild::InterpolatedText(segments) => {
            for seg in segments {
                match seg {
                    TextSegment::Static(s) => parts.push_static(&escape_html_static(s)),
                    TextSegment::Expr(expr) => {
                        let mut rewritten = expr.clone();
                        rewrite_expr_for_ssr(&mut rewritten);
                        parts.push_dyn(quote! {
                            ::mires_react::__private::text_part_ssr(&(#rewritten))
                        });
                    }
                }
            }
        }
        RsxChild::Expr(expr) => {
            let mut rewritten = expr.clone();
            rewrite_expr_for_ssr(&mut rewritten);
            parts.push_dyn(quote! { ::mires_react::__private::ssr_child(#rewritten) });
        }
        RsxChild::If(rsx_if) => parts.push_dyn(expand_rsx_if_ssr(rsx_if)),
        RsxChild::For(rsx_for) => parts.push_dyn(expand_rsx_for_ssr(rsx_for)),
        RsxChild::Match(rsx_match) => parts.push_dyn(expand_rsx_match_ssr(rsx_match)),
    }
}

fn expand_component_ssr(comp: &ComponentElement) -> TokenStream {
    if comp.attrs.iter().any(|a| {
        matches!(
            a,
            ComponentAttr::Spread(_) | ComponentAttr::DataOrAria { .. }
        )
    }) {
        return quote! { ::mires_react::__private::ssr_bailout() };
    }
    let path = &comp.path;
    let turbofish = comp.turbofish.as_ref();
    let prop_calls: Vec<TokenStream> = comp
        .attrs
        .iter()
        .map(|attr| match attr {
            ComponentAttr::Prop(prop) => {
                let ident = &prop.ident;
                match &prop.value {
                    AttrValue::Lit(lit) => {
                        let raw = strip_raw_ident(ident);
                        let lit_setter = format_ident!("__mires_lit_{raw}", span = ident.span());
                        quote_spanned! { lit.span() => .#lit_setter(#lit) }
                    }
                    AttrValue::Expr(expr) => {
                        let mut rewritten = expr.clone();
                        rewrite_expr_for_ssr(&mut rewritten);
                        quote! { .#ident(#rewritten) }
                    }
                    AttrValue::BoolTrue(span) => quote_spanned! { *span => .#ident(true) },
                }
            }
            ComponentAttr::Spread(_) | ComponentAttr::DataOrAria { .. } => {
                unreachable!("component spread and data/aria attrs bail out above")
            }
        })
        .collect();

    let children_call = if comp.children.is_empty() {
        quote! {}
    } else {
        let html = expand_ssr_children(&comp.children);
        quote! { .children(::mires_react::__private::ssr_html_node(#html)) }
    };

    quote! {
        #path::__mires_ssr_render(
            #path::__mires_props_builder #turbofish()
                #(#prop_calls)*
                #children_call
                .build()
        )
    }
}

fn react_prop_to_html_attr(js_name: &str) -> &str {
    match js_name {
        "className" => "class",
        "htmlFor" => "for",
        "tabIndex" => "tabindex",
        "readOnly" => "readonly",
        "allowFullScreen" => "allowfullscreen",
        "formNoValidate" => "formnovalidate",
        "autoFocus" => "autofocus",
        "autoComplete" => "autocomplete",
        "maxLength" => "maxlength",
        "minLength" => "minlength",
        "colSpan" => "colspan",
        "rowSpan" => "rowspan",
        "contentEditable" => "contenteditable",
        "crossOrigin" => "crossorigin",
        "spellCheck" => "spellcheck",
        "noValidate" => "novalidate",
        "autoPlay" => "autoplay",
        "playsInline" => "playsinline",
        "defaultValue" => "value",
        "defaultChecked" => "checked",
        other => other,
    }
}

fn is_html_boolean_attr(html_name: &str) -> bool {
    matches!(
        html_name,
        "disabled"
            | "checked"
            | "readonly"
            | "allowfullscreen"
            | "selected"
            | "hidden"
            | "required"
            | "multiple"
            | "open"
            | "autofocus"
            | "novalidate"
            | "autoplay"
            | "playsinline"
            | "controls"
            | "loop"
            | "muted"
            | "defer"
            | "async"
            | "reversed"
            | "ismap"
            | "default"
            | "formnovalidate"
    )
}

fn is_void_html_tag(tag: &str) -> bool {
    matches!(
        tag,
        "area"
            | "base"
            | "br"
            | "col"
            | "embed"
            | "hr"
            | "img"
            | "input"
            | "link"
            | "meta"
            | "param"
            | "source"
            | "track"
            | "wbr"
    )
}

fn escape_html_static(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for ch in input.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&#x27;"),
            other => out.push(other),
        }
    }
    out
}
