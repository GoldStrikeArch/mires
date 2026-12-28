//! Code generation lowering parsed `RsxNode` trees to `mires-react` JSX runtime calls.

use proc_macro2::{Span, TokenStream};
use quote::{format_ident, quote, quote_spanned};
use syn::spanned::Spanned;
use syn::{Expr, Ident};

use crate::props_common::{
    is_single_arg_closure_expr, is_zero_arg_closure_expr, strip_raw_ident, MAX_INLINE_OBJ_ENTRIES,
};

use super::ast::{
    AttrValue, ComponentAttr, ComponentElement, Fragment, HtmlAttr, HtmlElement, KeyValue,
    ReactEventKind, RsxChild, RsxElse, RsxFor, RsxIf, RsxMatch, RsxNode, TextSegment,
};

const MAX_INLINE_ARRAY_CHILDREN: usize = 16;

/// Expansion hook for customizing `rsx!` subtree lowering (e.g., deferred boundary children).
pub(super) trait NodeExpander: Sized {
    fn expand_node(&mut self, node: &RsxNode) -> TokenStream {
        expand_node_default(node, self)
    }

    fn expand_expr(&mut self, expr: &Expr) -> TokenStream {
        quote! { #expr }
    }

    fn expand_for(&mut self, rsx_for: &RsxFor) -> TokenStream {
        expand_rsx_for_default(rsx_for, self)
    }

    /// When `true` (inside `<ErrorBoundary>` or `<Suspense>`), child components emit deferred
    /// React elements instead of eagerly flattening into the parent's render body.
    fn defer_components(&self) -> bool {
        false
    }
}

/// Non-generic expander wrapper enforcing deferred React element creation for boundary subtrees
/// (`<ErrorBoundary>` and `<Suspense>`).
struct DeferredExpander<'a>(&'a mut dyn FnMut(&Expr) -> TokenStream);

impl NodeExpander for DeferredExpander<'_> {
    fn expand_expr(&mut self, expr: &Expr) -> TokenStream {
        (self.0)(expr)
    }

    fn defer_components(&self) -> bool {
        true
    }
}

/// Default `rsx!` expander.
#[derive(Default)]
pub(super) struct PlainExpander {
    defer: bool,
}

impl NodeExpander for PlainExpander {
    fn defer_components(&self) -> bool {
        self.defer
    }
}

fn expand_node_default<E: NodeExpander>(node: &RsxNode, expander: &mut E) -> TokenStream {
    match node {
        RsxNode::Html(el) => expand_html(el, expander),
        RsxNode::Component(comp) => expand_component(comp, expander),
        RsxNode::Fragment(frag) => expand_fragment(frag, expander),
    }
}

fn expand_html_prop_value<E: NodeExpander>(
    js_name: &str,
    value: &AttrValue,
    expander: &mut E,
) -> TokenStream {
    let val_tokens = expand_html_attr_value(value, expander);
    if js_name == "style" {
        quote! { ::mires_react::__private::style_val(#val_tokens) }
    } else {
        quote! { ::mires_react::__private::prop_val(#val_tokens) }
    }
}

fn expand_html_event_value<E: NodeExpander>(
    event_kind: ReactEventKind,
    handler: &Expr,
    expander: &mut E,
) -> TokenStream {
    let event_ty = event_kind.type_ident();
    let handler_tokens = expander.expand_expr(handler);
    let val_fn = if is_closure_expr(handler) {
        quote! { ::mires_react::__private::event_closure_val }
    } else {
        quote! { ::mires_react::__private::event_val }
    };
    quote! {
        #val_fn::<::mires_react::__private::#event_ty, _>(#handler_tokens)
    }
}

fn expand_non_spread_html_attr<'a, E: NodeExpander>(
    attr: &'a HtmlAttr,
    expander: &mut E,
) -> (&'a str, TokenStream) {
    match attr {
        HtmlAttr::Spread(_) => unreachable!("spread handled above"),
        HtmlAttr::Prop { js_name, value } => {
            (js_name, expand_html_prop_value(js_name, value, expander))
        }
        HtmlAttr::Event {
            js_name,
            event_kind,
            handler,
        } => (
            js_name,
            expand_html_event_value(*event_kind, handler, expander),
        ),
    }
}

enum ExpandedChildren {
    Empty,
    Inline(TokenStream),
    OverflowSlice(Vec<TokenStream>),
}

fn expand_html_children<E: NodeExpander>(
    children: &[RsxChild],
    expander: &mut E,
) -> ExpandedChildren {
    match children {
        [] => ExpandedChildren::Empty,
        [single] => ExpandedChildren::Inline(expand_child_node_val(single, expander)),
        many if many.len() <= MAX_INLINE_ARRAY_CHILDREN => {
            ExpandedChildren::Inline(expand_inline_children_array(many, expander))
        }
        many => ExpandedChildren::OverflowSlice(
            many.iter()
                .map(|c| expand_child_into_react_node(c, expander))
                .collect(),
        ),
    }
}

fn emit_props_children_stmt(props_ident: &Ident, children: &ExpandedChildren) -> TokenStream {
    match children {
        ExpandedChildren::Empty => quote! {},
        ExpandedChildren::Inline(val) => {
            quote! { ::mires_react::__private::prop_set(&#props_ident, "children", #val); }
        }
        ExpandedChildren::OverflowSlice(child_exprs) => quote! {
            ::mires_react::__private::props_set_children_slice(
                &#props_ident,
                &[#(#child_exprs),*],
            );
        },
    }
}

fn expand_html_key<E: NodeExpander>(
    key: Option<&KeyValue>,
    expander: &mut E,
) -> (Option<TokenStream>, Option<TokenStream>) {
    match key {
        Some(k) => {
            let key_ident = Ident::new("__mires_key", Span::mixed_site());
            let key_expr = expand_key_val(k, expander);
            (
                Some(quote! { let #key_ident = #key_expr; }),
                Some(quote! { #key_ident }),
            )
        }
        None => (None, None),
    }
}

fn expand_html<E: NodeExpander>(el: &HtmlElement, expander: &mut E) -> TokenStream {
    let many_children = el.children.len() >= 2;
    let has_spread = el.attrs.iter().any(|a| matches!(a, HtmlAttr::Spread(_)));
    let ref_positions: Vec<usize> = el
        .attrs
        .iter()
        .enumerate()
        .filter_map(|(idx, a)| match a {
            HtmlAttr::Prop { js_name, .. } if js_name == "ref" => Some(idx),
            _ => None,
        })
        .collect();
    let has_ref = has_spread || !ref_positions.is_empty();
    let (key_stmt, key_arg) = expand_html_key(el.key.as_ref(), expander);

    if has_spread {
        // Sole spread with no other attributes and no children (`<div {...rest} />`): pass the
        // spread object straight to `react/jsx-runtime`'s `jsx` (which copies own properties into
        // the element's fresh `props` object) without allocating `{}` + `Object.assign`.
        if el.attrs.len() == 1 && el.children.is_empty() {
            if let HtmlAttr::Spread(expr) = &el.attrs[0] {
                let spread_tokens = expander.expand_expr(expr);
                let spread_in = Ident::new("__mires_spread_in", Span::mixed_site());
                let props_ident = Ident::new("__mires_props", Span::mixed_site());
                let jsx_call = emit_html_jsx_call(
                    &el.tag,
                    quote! { #props_ident },
                    false,
                    HtmlRefMode::Runtime,
                    key_arg,
                );
                return quote! {{
                    #key_stmt
                    let #spread_in = #spread_tokens;
                    let #props_ident = ::mires_react::__private::single_spread_probe(&#spread_in)
                        .into_single_spread(#spread_in);
                    #jsx_call
                }};
            }
        }
        let props_ident = Ident::new("__mires_props", Span::mixed_site());
        // Batch leading unique static-key attributes before the first spread into a single
        // `objN(...)` JS object literal, preserving exact source evaluation and override order.
        let mut leading_entries: Vec<(&str, TokenStream)> = Vec::new();
        let mut seen_leading_keys: std::collections::BTreeSet<&str> =
            std::collections::BTreeSet::new();
        let mut split_idx = 0usize;
        for (idx, attr) in el.attrs.iter().enumerate() {
            if leading_entries.len() >= MAX_INLINE_OBJ_ENTRIES {
                break;
            }
            let js_name = match attr {
                HtmlAttr::Prop { js_name, .. } | HtmlAttr::Event { js_name, .. } => {
                    js_name.as_str()
                }
                HtmlAttr::Spread(_) => break,
            };
            if !seen_leading_keys.insert(js_name) {
                break;
            }
            leading_entries.push(expand_non_spread_html_attr(attr, expander));
            split_idx = idx + 1;
        }
        let init_props = build_obj_literal(&leading_entries);
        let attr_stmts: Vec<TokenStream> = el.attrs[split_idx..]
            .iter()
            .map(|attr| match attr {
                HtmlAttr::Spread(expr) => {
                    let spread_tokens = expander.expand_expr(expr);
                    quote! {
                        ::mires_react::__private::props_assign(&#props_ident, #spread_tokens);
                    }
                }
                HtmlAttr::Prop { js_name, value } => {
                    let v = expand_html_prop_value(js_name, value, expander);
                    quote! {
                        ::mires_react::__private::prop_set(&#props_ident, #js_name, #v);
                    }
                }
                HtmlAttr::Event {
                    js_name,
                    event_kind,
                    handler,
                } => {
                    let v = expand_html_event_value(*event_kind, handler, expander);
                    quote! {
                        ::mires_react::__private::prop_set(&#props_ident, #js_name, #v);
                    }
                }
            })
            .collect();
        let children_stmt =
            emit_props_children_stmt(&props_ident, &expand_html_children(&el.children, expander));
        let jsx_call = emit_html_jsx_call(
            &el.tag,
            quote! { #props_ident },
            many_children,
            HtmlRefMode::Runtime,
            key_arg,
        );
        return quote! {{
            #key_stmt
            let #props_ident = #init_props;
            #(#attr_stmts)*
            #children_stmt
            #jsx_call
        }};
    }

    let single_ref_pos = (ref_positions.len() == 1).then(|| ref_positions[0]);
    let mut pre_stmts: Vec<TokenStream> = Vec::new();
    let mut entries: Vec<(&str, TokenStream)> = Vec::with_capacity(el.attrs.len() + 1);
    let mut direct_el_ref: Option<Ident> = None;

    for (idx, attr) in el.attrs.iter().enumerate() {
        if single_ref_pos == Some(idx) {
            let HtmlAttr::Prop { js_name, value } = attr else {
                unreachable!("single_ref_pos points to a ref HtmlAttr::Prop");
            };
            let raw_ref = expand_html_attr_value(value, expander);
            let ref_in = Ident::new("__mires_ref_in", Span::mixed_site());
            let ref_prop = Ident::new("__mires_ref_prop", Span::mixed_site());
            let el_ref = Ident::new("__mires_el_ref", Span::mixed_site());
            pre_stmts.push(quote! {
                let #ref_in = #raw_ref;
                let (#ref_prop, #el_ref) =
                    ::mires_react::__private::ref_prop_probe(&#ref_in).into_ref_pair(#ref_in);
            });
            entries.push((js_name, quote! { #ref_prop }));
            direct_el_ref = Some(el_ref);
            continue;
        }
        let (js_name, val) = expand_non_spread_html_attr(attr, expander);
        if single_ref_pos.is_some_and(|rp| idx < rp) {
            let pre_ident = format_ident!("__mires_pre_prop_{idx}", span = Span::mixed_site());
            pre_stmts.push(quote! { let #pre_ident = #val; });
            entries.push((js_name, quote! { #pre_ident }));
        } else {
            entries.push((js_name, val));
        }
    }

    let ref_mode = match direct_el_ref {
        Some(el_ref) => HtmlRefMode::Direct(el_ref),
        None if has_ref => HtmlRefMode::Runtime,
        None => HtmlRefMode::None,
    };

    let overflow_children = match expand_html_children(&el.children, expander) {
        ExpandedChildren::Empty => None,
        ExpandedChildren::Inline(val) => {
            entries.push(("children", val));
            None
        }
        overflow @ ExpandedChildren::OverflowSlice(_) => Some(overflow),
    };

    if entries.len() <= MAX_INLINE_OBJ_ENTRIES && overflow_children.is_none() {
        let props_expr = build_obj_literal(&entries);
        let jsx_call = emit_html_jsx_call(&el.tag, props_expr, many_children, ref_mode, key_arg);
        return if key_stmt.is_some() || !pre_stmts.is_empty() {
            quote! {{
                #key_stmt
                #(#pre_stmts)*
                #jsx_call
            }}
        } else {
            jsx_call
        };
    }

    let props_ident = Ident::new("__mires_props", Span::mixed_site());
    let init_count = entries.len().min(MAX_INLINE_OBJ_ENTRIES);
    let init_props = build_obj_literal(&entries[..init_count]);
    let overflow_prop_stmts = entries[init_count..].iter().map(|(k, v)| {
        quote! {
            ::mires_react::__private::prop_set(&#props_ident, #k, #v);
        }
    });
    let overflow_children_stmt = overflow_children
        .as_ref()
        .map(|children| emit_props_children_stmt(&props_ident, children));
    let jsx_call = emit_html_jsx_call(
        &el.tag,
        quote! { #props_ident },
        many_children,
        ref_mode,
        key_arg,
    );

    quote! {{
        #key_stmt
        #(#pre_stmts)*
        let #props_ident = #init_props;
        #(#overflow_prop_stmts)*
        #overflow_children_stmt
        #jsx_call
    }}
}

fn build_obj_literal(entries: &[(&str, TokenStream)]) -> TokenStream {
    debug_assert!(entries.len() <= MAX_INLINE_OBJ_ENTRIES);
    let obj_fn = format_ident!("obj{}", entries.len());
    let args = entries.iter().flat_map(|(k, v)| [quote! { #k }, v.clone()]);
    quote! { ::mires_react::__private::#obj_fn(#(#args),*) }
}

fn expand_inline_children_array<E: NodeExpander>(
    children: &[RsxChild],
    expander: &mut E,
) -> TokenStream {
    debug_assert!((2..=MAX_INLINE_ARRAY_CHILDREN).contains(&children.len()));
    let arr_fn = format_ident!("arr{}", children.len());
    let items = children.iter().map(|c| expand_child_node_val(c, expander));
    quote! { ::mires_react::__private::#arr_fn(#(#items),*) }
}

enum HtmlRefMode {
    None,
    Direct(Ident),
    Runtime,
}

fn emit_html_jsx_call(
    tag: &str,
    props_expr: TokenStream,
    many_children: bool,
    ref_mode: HtmlRefMode,
    key_arg: Option<TokenStream>,
) -> TokenStream {
    match (ref_mode, many_children, key_arg) {
        (HtmlRefMode::None, false, None) => quote! {
            ::mires_react::__private::jsx_tag_unkeyed(#tag, #props_expr)
        },
        (HtmlRefMode::None, false, Some(key_expr)) => quote! {
            ::mires_react::__private::jsx_tag_keyed(#tag, #props_expr, #key_expr)
        },
        (HtmlRefMode::None, true, None) => quote! {
            ::mires_react::__private::jsxs_tag_unkeyed(#tag, #props_expr)
        },
        (HtmlRefMode::None, true, Some(key_expr)) => quote! {
            ::mires_react::__private::jsxs_tag_keyed(#tag, #props_expr, #key_expr)
        },
        (HtmlRefMode::Direct(el_ref), false, None) => quote! {
            ::mires_react::__private::jsx_tag_with_ref_direct_unkeyed(#tag, #props_expr, #el_ref)
        },
        (HtmlRefMode::Direct(el_ref), false, Some(key_expr)) => quote! {
            ::mires_react::__private::jsx_tag_with_ref_direct_keyed(#tag, #props_expr, #key_expr, #el_ref)
        },
        (HtmlRefMode::Direct(el_ref), true, None) => quote! {
            ::mires_react::__private::jsxs_tag_with_ref_direct_unkeyed(#tag, #props_expr, #el_ref)
        },
        (HtmlRefMode::Direct(el_ref), true, Some(key_expr)) => quote! {
            ::mires_react::__private::jsxs_tag_with_ref_direct_keyed(#tag, #props_expr, #key_expr, #el_ref)
        },
        (HtmlRefMode::Runtime, false, None) => quote! {
            ::mires_react::__private::jsx_tag_with_ref_unkeyed(#tag, #props_expr)
        },
        (HtmlRefMode::Runtime, false, Some(key_expr)) => quote! {
            ::mires_react::__private::jsx_tag_with_ref_keyed(#tag, #props_expr, #key_expr)
        },
        (HtmlRefMode::Runtime, true, None) => quote! {
            ::mires_react::__private::jsxs_tag_with_ref_unkeyed(#tag, #props_expr)
        },
        (HtmlRefMode::Runtime, true, Some(key_expr)) => quote! {
            ::mires_react::__private::jsxs_tag_with_ref_keyed(#tag, #props_expr, #key_expr)
        },
    }
}

fn expand_fragment<E: NodeExpander>(frag: &Fragment, expander: &mut E) -> TokenStream {
    let expanded = expand_html_children(&frag.children, expander);
    match expanded {
        ExpandedChildren::Empty => quote! {
            ::mires_react::__private::jsx_fragment_unkeyed(::mires_react::__private::obj0())
        },
        ExpandedChildren::Inline(val) if frag.children.len() == 1 => quote! {
            ::mires_react::__private::jsx_fragment_unkeyed(
                ::mires_react::__private::obj1("children", #val)
            )
        },
        ExpandedChildren::Inline(val) => quote! {
            ::mires_react::__private::jsxs_fragment_unkeyed(
                ::mires_react::__private::obj1("children", #val)
            )
        },
        overflow @ ExpandedChildren::OverflowSlice(_) => {
            let props_ident = Ident::new("__mires_props", Span::mixed_site());
            let children_stmt = emit_props_children_stmt(&props_ident, &overflow);
            quote! {{
                let #props_ident = ::mires_react::__private::obj0();
                #children_stmt
                ::mires_react::__private::jsxs_fragment_unkeyed(#props_ident)
            }}
        }
    }
}

fn is_boundary_component(comp: &ComponentElement) -> bool {
    comp.path
        .segments
        .last()
        .is_some_and(|seg| seg.ident == "ErrorBoundary" || seg.ident == "Suspense")
}

fn expand_component_props<E: NodeExpander>(
    comp: &ComponentElement,
    expander: &mut E,
) -> TokenStream {
    expand_component_props_inner(comp, None, expander)
}

fn wrap_lit_children_probe(
    builder_expr: TokenStream,
    lit: &syn::LitStr,
    tail: TokenStream,
) -> TokenStream {
    let b_ident = Ident::new("__mires_b", Span::mixed_site());
    let c_ident = Ident::new("__mires_c", Span::mixed_site());
    let probe_call = quote_spanned! { lit.span() => #b_ident.__mires_lit_children_probe() };
    let conv_call = quote_spanned! { lit.span() => .into_lit_child(#lit) };
    let set_call = quote_spanned! { lit.span() => #b_ident.__mires_lit_children(#c_ident) };
    quote! {
        match #builder_expr {
            #b_ident => {
                let #c_ident = #probe_call #conv_call;
                #set_call #tail
            }
        }
    }
}

fn expand_component_props_inner<E: NodeExpander>(
    comp: &ComponentElement,
    custom_children: Option<TokenStream>,
    expander: &mut E,
) -> TokenStream {
    let path = &comp.path;
    let turbofish = comp.turbofish.as_ref();
    let mut builder_expr = quote! { #path::__mires_props_builder #turbofish() };
    for attr in &comp.attrs {
        match attr {
            ComponentAttr::Prop(prop) => {
                let ident = &prop.ident;
                match &prop.value {
                    AttrValue::Lit(lit) => {
                        let raw = strip_raw_ident(ident);
                        if raw == "children" {
                            builder_expr = wrap_lit_children_probe(builder_expr, lit, quote! {});
                        } else {
                            let call = quote_spanned! { lit.span() => .#ident(#lit) };
                            builder_expr = quote! {
                                ::mires_react::__private::into_lit_builder(#builder_expr) #call
                            };
                        }
                    }
                    AttrValue::Expr(expr) => {
                        let expr_tokens = expander.expand_expr(expr);
                        if is_single_arg_closure_expr(expr) {
                            builder_expr = quote! {
                                ::mires_react::__private::into_closure_builder(#builder_expr) .#ident(#expr_tokens)
                            };
                        } else if is_zero_arg_closure_expr(expr) {
                            builder_expr = quote! {
                                ::mires_react::__private::into_closure0_builder(#builder_expr) .#ident(#expr_tokens)
                            };
                        } else {
                            builder_expr = quote! { #builder_expr .#ident(#expr_tokens) };
                        }
                    }
                    AttrValue::BoolTrue(span) => {
                        let call = quote_spanned! { *span => .#ident(true) };
                        builder_expr = quote! { #builder_expr #call };
                    }
                }
            }
            ComponentAttr::DataOrAria { js_name, value } => {
                let val_tokens = expand_html_attr_value(value, expander);
                builder_expr = quote! {
                    #builder_expr .__mires_attr(#js_name, ::mires_react::__private::prop_val(#val_tokens))
                };
            }
            ComponentAttr::Spread(expr) => {
                let expr_tokens = expander.expand_expr(expr);
                builder_expr = quote! { #builder_expr .__mires_spread(#expr_tokens) };
            }
        }
    }

    let build_call = quote_spanned! { path.span() => .build() };
    if custom_children.is_none() {
        if let [RsxChild::Text(lit)] = comp.children.as_slice() {
            return wrap_lit_children_probe(builder_expr, lit, build_call);
        }
    }

    let children_call = if let Some(ch_expr) = custom_children {
        quote! { .children(#ch_expr) }
    } else if is_boundary_component(comp) && !comp.children.is_empty() {
        let mut expand_expr = |expr: &Expr| expander.expand_expr(expr);
        let mut deferred = DeferredExpander(&mut expand_expr);
        expand_component_children(&comp.children, &mut deferred)
    } else {
        expand_component_children(&comp.children, expander)
    };

    quote! {
        #builder_expr
            #children_call
            #build_call
    }
}

fn expand_component_children<E: NodeExpander>(
    children: &[RsxChild],
    expander: &mut E,
) -> TokenStream {
    match children {
        [] => quote! {},
        [RsxChild::Text(_)] => {
            unreachable!("single literal text children are lowered via wrap_lit_children_probe")
        }
        [single] => {
            let child_expr = expand_child_into_react_node(single, expander);
            quote! { .children(#child_expr) }
        }
        many if many.len() <= MAX_INLINE_ARRAY_CHILDREN => {
            let arr = expand_inline_children_array(many, expander);
            quote! { .children(::mires_react::__private::ReactNode::from_value(#arr)) }
        }
        many => {
            let child_exprs = many
                .iter()
                .map(|c| expand_child_into_react_node(c, expander));
            quote! {
                .children(::mires_react::__private::children_from_slice(&[#(#child_exprs),*]))
            }
        }
    }
}

fn expand_component<E: NodeExpander>(comp: &ComponentElement, expander: &mut E) -> TokenStream {
    let path = &comp.path;
    let defer = expander.defer_components();
    let many_children = comp.children.len() >= 2;

    match comp.key.as_ref() {
        None => {
            let built_props = expand_component_props(comp, expander);
            match (defer, many_children) {
                (true, true) => {
                    quote! { #path::__mires_render_boundary_many_unkeyed(#built_props) }
                }
                (true, false) => quote! { #path::__mires_render_boundary_unkeyed(#built_props) },
                (false, true) => quote! { #path::__mires_render_many_unkeyed(#built_props) },
                (false, false) => quote! { #path::__mires_render_unkeyed(#built_props) },
            }
        }
        Some(key) => {
            let key_ident = Ident::new("__mires_key", Span::mixed_site());
            let key_expr = expand_key_val(key, expander);
            let built_props = expand_component_props(comp, expander);
            let call = match (defer, many_children) {
                (true, true) => {
                    quote! { #path::__mires_render_boundary_many_keyed(#built_props, #key_ident) }
                }
                (true, false) => {
                    quote! { #path::__mires_render_boundary_keyed(#built_props, #key_ident) }
                }
                (false, true) => {
                    quote! { #path::__mires_render_many_keyed(#built_props, #key_ident) }
                }
                (false, false) => quote! { #path::__mires_render_keyed(#built_props, #key_ident) },
            };
            quote! {{
                let #key_ident = #key_expr;
                #call
            }}
        }
    }
}

fn is_closure_expr(mut expr: &Expr) -> bool {
    loop {
        match expr {
            Expr::Closure(_) => return true,
            Expr::Group(group) => expr = &group.expr,
            Expr::Paren(paren) => expr = &paren.expr,
            _ => return false,
        }
    }
}

fn expand_html_attr_value<E: NodeExpander>(value: &AttrValue, expander: &mut E) -> TokenStream {
    match value {
        AttrValue::Lit(lit) => quote! { #lit },
        AttrValue::Expr(expr) => expander.expand_expr(expr),
        AttrValue::BoolTrue(span) => quote_spanned! { *span => true },
    }
}

fn expand_key_val<E: NodeExpander>(key: &KeyValue, expander: &mut E) -> TokenStream {
    match key {
        KeyValue::Lit(lit) => quote! { ::mires_react::__private::into_key(#lit) },
        KeyValue::Expr(expr) => {
            let expr_tokens = expander.expand_expr(expr);
            quote! { ::mires_react::__private::into_key(#expr_tokens) }
        }
    }
}

fn expand_children_to_react_node<E: NodeExpander>(
    children: &[RsxChild],
    expander: &mut E,
) -> TokenStream {
    match children {
        [] => quote! { ::mires_react::__private::ReactNode::empty() },
        [single] => expand_child_into_react_node(single, expander),
        many if many.len() <= MAX_INLINE_ARRAY_CHILDREN => {
            let arr = expand_inline_children_array(many, expander);
            quote! { ::mires_react::__private::ReactNode::from_value(#arr) }
        }
        many => {
            let child_exprs = many
                .iter()
                .map(|c| expand_child_into_react_node(c, expander));
            quote! {
                ::mires_react::__private::children_from_slice(&[#(#child_exprs),*])
            }
        }
    }
}

fn expand_rsx_if_react_node<E: NodeExpander>(rsx_if: &RsxIf, expander: &mut E) -> TokenStream {
    let cond = expander.expand_expr(&rsx_if.cond);
    let mut plain = PlainExpander {
        defer: expander.defer_components(),
    };
    let then_node = expand_children_to_react_node(&rsx_if.then_children, &mut plain);
    match &rsx_if.else_branch {
        None => quote! {
            if #cond {
                #then_node
            } else {
                ::mires_react::__private::ReactNode::empty()
            }
        },
        Some(RsxElse::ElseIf(nested)) => {
            let nested_if = expand_rsx_if_react_node(nested, &mut plain);
            quote! {
                if #cond {
                    #then_node
                } else #nested_if
            }
        }
        Some(RsxElse::Else(children)) => {
            let else_node = expand_children_to_react_node(children, &mut plain);
            quote! {
                if #cond {
                    #then_node
                } else {
                    #else_node
                }
            }
        }
    }
}

fn expand_rsx_for_default<E: NodeExpander>(rsx_for: &RsxFor, expander: &mut E) -> TokenStream {
    let pat = &rsx_for.pat;
    let iter = expander.expand_expr(&rsx_for.iter);
    let arr_ident = Ident::new("__mires_for_arr", Span::mixed_site());
    let mut plain = PlainExpander {
        defer: expander.defer_components(),
    };
    let push_stmts: Vec<TokenStream> = rsx_for
        .body
        .iter()
        .map(|child| {
            let val = expand_child_node_val(child, &mut plain);
            quote! { #arr_ident.push(#val); }
        })
        .collect();
    quote! {{
        let mut #arr_ident =
            ::mires_react::__private::mires::JsArray::<::mires_react::__private::mires::JsValue>::new();
        for #pat in #iter {
            #(#push_stmts)*
        }
        ::mires_react::__private::ReactNode::from_value(#arr_ident.as_value())
    }}
}

fn expand_rsx_match_react_node<E: NodeExpander>(
    rsx_match: &RsxMatch,
    expander: &mut E,
) -> TokenStream {
    let expr = expander.expand_expr(&rsx_match.expr);
    let mut plain = PlainExpander {
        defer: expander.defer_components(),
    };
    let arms = rsx_match.arms.iter().map(|arm| {
        let pat = &arm.pat;
        let guard = arm.guard.as_ref().map(|g| {
            let g_tokens = plain.expand_expr(g);
            quote! { if #g_tokens }
        });
        let body = expand_children_to_react_node(&arm.body, &mut plain);
        quote! { #pat #guard => { #body } }
    });
    quote! {
        match #expr {
            #(#arms)*
        }
    }
}

fn expand_interpolated_text_js<E: NodeExpander>(
    segments: &[TextSegment],
    expander: &mut E,
) -> TokenStream {
    let mut iter = segments.iter().map(|seg| match seg {
        TextSegment::Static(s) => quote! { ::mires_react::__private::text_static(#s) },
        TextSegment::Expr(expr) => {
            let expr_tokens = expander.expand_expr(expr);
            quote! { ::mires_react::__private::text_part_js(&(#expr_tokens)) }
        }
    });
    let Some(first) = iter.next() else {
        return quote! { ::mires_react::__private::text_static("") };
    };
    iter.fold(first, |acc, next| {
        quote! { ::mires_react::__private::text_add(#acc, #next) }
    })
}

fn expand_child_node_val<E: NodeExpander>(child: &RsxChild, expander: &mut E) -> TokenStream {
    match child {
        RsxChild::Node(node) => {
            let node_tokens = expander.expand_node(node);
            quote! { ::mires_react::__private::node_val(#node_tokens) }
        }
        RsxChild::Expr(expr) => {
            let expr_tokens = expander.expand_expr(expr);
            quote! { ::mires_react::__private::node_val(#expr_tokens) }
        }
        RsxChild::Text(lit) => {
            quote! { ::mires_react::__private::node_val(#lit) }
        }
        RsxChild::InterpolatedText(segments) => expand_interpolated_text_js(segments, expander),
        RsxChild::If(rsx_if) => {
            let node = expand_rsx_if_react_node(rsx_if, expander);
            quote! { (#node).as_value() }
        }
        RsxChild::For(rsx_for) => {
            let node = expander.expand_for(rsx_for);
            quote! { (#node).as_value() }
        }
        RsxChild::Match(rsx_match) => {
            let node = expand_rsx_match_react_node(rsx_match, expander);
            quote! { (#node).as_value() }
        }
    }
}

fn expand_child_into_react_node<E: NodeExpander>(
    child: &RsxChild,
    expander: &mut E,
) -> TokenStream {
    match child {
        RsxChild::Node(node) => {
            let node_tokens = expander.expand_node(node);
            quote! { ::mires_react::__private::into_react_node(#node_tokens) }
        }
        RsxChild::Expr(expr) => {
            let expr_tokens = expander.expand_expr(expr);
            quote! { ::mires_react::__private::into_react_node(#expr_tokens) }
        }
        RsxChild::Text(lit) => {
            quote! { ::mires_react::__private::into_react_node(#lit) }
        }
        RsxChild::InterpolatedText(segments) => {
            let js_str = expand_interpolated_text_js(segments, expander);
            quote! { ::mires_react::__private::ReactNode::from_value(#js_str) }
        }
        RsxChild::If(rsx_if) => expand_rsx_if_react_node(rsx_if, expander),
        RsxChild::For(rsx_for) => expander.expand_for(rsx_for),
        RsxChild::Match(rsx_match) => expand_rsx_match_react_node(rsx_match, expander),
    }
}
