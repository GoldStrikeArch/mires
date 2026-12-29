//! Recursive-descent parser and HTML/event attribute normalization for `rsx!`.

use std::collections::BTreeSet;

use proc_macro2::{Span, TokenStream};
use syn::ext::IdentExt as _;
use syn::parse::{Parse, ParseStream};
use syn::spanned::Spanned;
use syn::{Expr, ExprBlock, Ident, LitStr, Path, PathSegment, Token};

use crate::props_common::strip_raw_ident;

use super::ast::{
    AttrValue, ComponentAttr, ComponentElement, ComponentProp, Fragment, HtmlAttr, HtmlElement,
    KeyValue, ReactEventKind, RsxChild, RsxElse, RsxFor, RsxIf, RsxMatch, RsxMatchArm, RsxNode,
    TextSegment,
};
use super::validate::{
    classify_and_validate_tag, validate_event_attr, validate_prop_attr, TagNamespace,
};

/// Parses an `rsx!(...)` token stream into its structured [`RsxNode`] AST.
pub(crate) fn parse_rsx_tokens(input: TokenStream) -> syn::Result<RsxNode> {
    if input.is_empty() {
        return Err(syn::Error::new(
            Span::call_site(),
            "`rsx!` expects a root HTML element, custom component, or fragment `<>...</>`",
        ));
    }
    let root: RsxRoot = syn::parse2(input)?;
    Ok(root.node)
}

/// Top-level `rsx!` input: exactly one root JSX-like node.
struct RsxRoot {
    node: RsxNode,
}

impl Parse for RsxRoot {
    fn parse(input: ParseStream<'_>) -> syn::Result<Self> {
        let node = parse_node(input)?;
        if !input.is_empty() {
            return Err(syn::Error::new(
                input.span(),
                "`rsx!` expects a single root node; wrap sibling elements in a fragment `<>...</>`",
            ));
        }
        Ok(Self { node })
    }
}

/// Parsed opening or closing tag header distinguishing HTML tags from custom Rust components.
enum TagHead {
    Html {
        name: String,
        display: String,
        explicit_tag: bool,
        span: Span,
    },
    Component {
        path: Path,
        turbofish: Option<syn::AngleBracketedGenericArguments>,
        display: String,
        span: Span,
    },
}

impl TagHead {
    fn display(&self) -> &str {
        match self {
            Self::Html { display, .. } | Self::Component { display, .. } => display,
        }
    }

    fn span(&self) -> Span {
        match self {
            Self::Html { span, .. } | Self::Component { span, .. } => *span,
        }
    }
}

enum TagEnd {
    SelfClosing,
    Open,
}

fn format_path_display(path: &Path) -> String {
    let mut out = String::new();
    if path.leading_colon.is_some() {
        out.push_str("::");
    }
    for (idx, seg) in path.segments.iter().enumerate() {
        if idx > 0 {
            out.push_str("::");
        }
        out.push_str(&seg.ident.to_string());
    }
    out
}

fn paths_match(a: &Path, b: &Path) -> bool {
    a.leading_colon.is_some() == b.leading_colon.is_some()
        && a.segments.len() == b.segments.len()
        && a.segments
            .iter()
            .zip(b.segments.iter())
            .all(|(sa, sb)| sa.ident == sb.ident)
}

fn parse_node(input: ParseStream<'_>) -> syn::Result<RsxNode> {
    let lt: Token![<] = input.parse().map_err(|_| {
        syn::Error::new(
            input.span(),
            "expected `<` to start an HTML element, component, or fragment `<>`",
        )
    })?;

    // Fragment: `<>...</>`
    if input.peek(Token![>]) {
        input.parse::<Token![>]>()?;
        let children = parse_fragment_children(input, lt.span())?;
        return Ok(RsxNode::Fragment(Fragment { children }));
    }

    let head = parse_tag_head(input, true)?;
    match head {
        TagHead::Html { .. } => parse_html_element(input, head),
        TagHead::Component { .. } => parse_component_element(input, head),
    }
}

fn peek_turbofish(input: ParseStream<'_>) -> bool {
    let fork = input.fork();
    fork.parse::<Token![::]>().is_ok() && fork.peek(Token![<])
}

/// Parses either a Rust component path (`Counter`, `ui::TodoRow`, `crate::Card`, `::foo::Bar`)
/// or an HTML tag name (`div`, `svg`, `linearGradient`, `use`, `my-widget`).
fn parse_tag_head(input: ParseStream<'_>, validate_component_case: bool) -> syn::Result<TagHead> {
    let leading_colon: Option<Token![::]> = input.parse()?;
    let first = Ident::parse_any(input)?;
    let start_span = leading_colon
        .as_ref()
        .map_or_else(|| first.span(), Spanned::span);

    if leading_colon.is_some() || (input.peek(Token![::]) && !peek_turbofish(input)) {
        let mut segments = syn::punctuated::Punctuated::new();
        segments.push_value(PathSegment::from(first));
        while input.peek(Token![::]) && !peek_turbofish(input) {
            let colon2: Token![::] = input.parse()?;
            segments.push_punct(colon2);
            let seg_ident = Ident::parse_any(input)?;
            segments.push_value(PathSegment::from(seg_ident));
        }
        let path = Path {
            leading_colon,
            segments,
        };
        let display = format_path_display(&path);
        let last = path.segments.last().expect("path has at least one segment");
        let last_name = strip_raw_ident(&last.ident);
        if validate_component_case
            && !last_name
                .chars()
                .next()
                .is_some_and(|ch| ch.is_ascii_uppercase())
        {
            return Err(syn::Error::new(
                last.ident.span(),
                format!(
                    "component path `{display}` must end with an uppercase identifier \
                     (React components start with an uppercase ASCII letter)"
                ),
            ));
        }
        let turbofish = if peek_turbofish(input) {
            Some(syn::AngleBracketedGenericArguments::parse_turbofish(input)?)
        } else {
            None
        };
        return Ok(TagHead::Component {
            span: path.span(),
            path,
            turbofish,
            display,
        });
    }

    let first_name = strip_raw_ident(&first);

    // Explicit unknown/experimental intrinsic tag escape hatch: `<tag:custom ...></tag:custom>`
    if input.peek(Token![:]) && !input.peek2(Token![:]) {
        let colon: Token![:] = input.parse()?;
        if first_name != "tag" {
            return Err(syn::Error::new(
                start_span.join(colon.span()).unwrap_or(start_span),
                format!(
                    "unknown tag prefix `{first_name}:`; use `<tag:...>` to bypass HTML/SVG tag validation"
                ),
            ));
        }
        let tag_first = Ident::parse_any(input)?;
        let mut name = strip_raw_ident(&tag_first);
        let mut end_span = tag_first.span();
        while input.peek(Token![-]) {
            input.parse::<Token![-]>()?;
            let seg = Ident::parse_any(input)?;
            end_span = seg.span();
            name.push('-');
            name.push_str(&strip_raw_ident(&seg));
        }
        let span = start_span.join(end_span).unwrap_or(start_span);
        let display = format!("tag:{name}");
        return Ok(TagHead::Html {
            name,
            display,
            explicit_tag: true,
            span,
        });
    }

    if first_name
        .chars()
        .next()
        .is_some_and(|ch| ch.is_ascii_uppercase())
    {
        if input.peek(Token![-]) {
            let hyphen: Token![-] = input.parse()?;
            return Err(syn::Error::new(
                hyphen.span(),
                format!("custom component name `{first_name}` cannot contain `-`"),
            ));
        }
        let turbofish = if peek_turbofish(input) {
            Some(syn::AngleBracketedGenericArguments::parse_turbofish(input)?)
        } else {
            None
        };
        let path = Path::from(first);
        let display = format_path_display(&path);
        return Ok(TagHead::Component {
            span: start_span,
            path,
            turbofish,
            display,
        });
    }

    let mut name = first_name;
    let mut end_span = first.span();
    while input.peek(Token![-]) {
        input.parse::<Token![-]>()?;
        let seg = Ident::parse_any(input)?;
        end_span = seg.span();
        name.push('-');
        name.push_str(&strip_raw_ident(&seg));
    }
    let span = start_span.join(end_span).unwrap_or(start_span);
    let display = name.clone();
    Ok(TagHead::Html {
        name,
        display,
        explicit_tag: false,
        span,
    })
}

fn parse_html_element(input: ParseStream<'_>, head: TagHead) -> syn::Result<RsxNode> {
    let mut attrs = Vec::new();
    let mut key: Option<KeyValue> = None;
    let mut has_children_attr: Option<Span> = None;
    let open_span = head.span();
    let (tag_name, explicit_tag) = match &head {
        TagHead::Html {
            name, explicit_tag, ..
        } => (name.as_str(), *explicit_tag),
        TagHead::Component { .. } => unreachable!("parse_html_element called with TagHead::Html"),
    };
    let ns = if explicit_tag {
        TagNamespace::Explicit
    } else {
        classify_and_validate_tag(tag_name, open_span)?
    };

    let end = loop {
        if input.is_empty() {
            return Err(syn::Error::new(
                open_span,
                format!(
                    "unclosed opening tag `<{}>`; expected `>` or `/>`",
                    head.display()
                ),
            ));
        }
        if input.peek(Token![/]) && input.peek2(Token![>]) {
            input.parse::<Token![/]>()?;
            input.parse::<Token![>]>()?;
            break TagEnd::SelfClosing;
        }
        if input.peek(Token![>]) {
            input.parse::<Token![>]>()?;
            break TagEnd::Open;
        }

        if input.peek(syn::token::Brace) {
            let spread_expr = parse_spread_attr(input)?;
            attrs.push(HtmlAttr::Spread(spread_expr));
            continue;
        }

        let attr_name = parse_html_attr_name(input)?;
        let value = parse_attr_value(input, attr_name.span())?;
        classify_html_attr(
            tag_name,
            ns,
            attr_name,
            value,
            &mut key,
            &mut has_children_attr,
            &mut attrs,
        )?;
    };

    let children = match end {
        TagEnd::SelfClosing => Vec::new(),
        TagEnd::Open => parse_element_children(input, &head)?,
    };

    let TagHead::Html { name: tag, .. } = head else {
        unreachable!("parse_html_element called with TagHead::Html");
    };

    if let (Some(attr_span), false) = (has_children_attr, children.is_empty()) {
        return Err(syn::Error::new(
            attr_span,
            format!("cannot specify both a `children` attribute and child nodes on `<{tag}>`"),
        ));
    }

    Ok(RsxNode::Html(HtmlElement {
        tag,
        attrs,
        key,
        children,
    }))
}

fn require_event_handler_expr(raw_name: &str, value: AttrValue) -> syn::Result<Expr> {
    match value {
        AttrValue::Expr(expr) => Ok(expr),
        AttrValue::Lit(lit) => Err(syn::Error::new(
            lit.span(),
            format!(
                "event handler `{raw_name}` expects a braced Rust closure or callback \
                 expression `{{{raw_name}_handler}}`, not a string literal"
            ),
        )),
        AttrValue::BoolTrue(span) => Err(syn::Error::new(
            span,
            format!(
                "event handler `{raw_name}` requires a value, e.g. `{raw_name}={{move |e| ...}}`"
            ),
        )),
    }
}

fn classify_html_attr(
    tag: &str,
    ns: TagNamespace,
    attr_name: ParsedHtmlAttrName,
    value: AttrValue,
    key: &mut Option<KeyValue>,
    has_children_attr: &mut Option<Span>,
    attrs: &mut Vec<HtmlAttr>,
) -> syn::Result<()> {
    let (raw_name, attr_span) = match attr_name {
        ParsedHtmlAttrName::ExplicitAttr { name, .. } => {
            attrs.push(HtmlAttr::Prop {
                js_name: name,
                value,
            });
            return Ok(());
        }
        ParsedHtmlAttrName::ExplicitEvent { name, span } => {
            let display = format!("on:{name}");
            let handler = require_event_handler_expr(&display, value)?;
            let js_name = format_explicit_event_name(&name, span)?;
            attrs.push(HtmlAttr::Event {
                js_name,
                event_kind: ReactEventKind::Synthetic,
                handler,
            });
            return Ok(());
        }
        ParsedHtmlAttrName::Normal { raw, span } => (raw, span),
    };

    if raw_name == "key" {
        if key.is_some() {
            return Err(syn::Error::new(
                attr_span,
                "duplicate `key` attribute on element",
            ));
        }
        *key = Some(attr_value_to_key(value, attr_span)?);
        return Ok(());
    }

    if raw_name == "children" {
        *has_children_attr = Some(attr_span);
    }

    if let Some((js_event_name, event_kind)) = parse_event_attr(tag, &raw_name) {
        validate_event_attr(tag, ns, &raw_name, &js_event_name, attr_span)?;
        let handler = require_event_handler_expr(&raw_name, value)?;
        attrs.push(HtmlAttr::Event {
            js_name: js_event_name,
            event_kind,
            handler,
        });
        return Ok(());
    }

    if matches!(raw_name.as_str(), "ref" | "node_ref") {
        if let AttrValue::BoolTrue(span) = value {
            return Err(syn::Error::new(
                span,
                format!("`{raw_name}` attribute requires a value, e.g. `{raw_name}={{my_ref}}`"),
            ));
        }
    }

    let js_name = if ns == TagNamespace::CustomElement {
        map_custom_element_attr_name(&raw_name)
    } else {
        map_html_attr_name(&raw_name)
    };
    validate_prop_attr(tag, ns, &raw_name, &js_name, attr_span)?;
    attrs.push(HtmlAttr::Prop { js_name, value });
    Ok(())
}

fn parse_component_element(input: ParseStream<'_>, head: TagHead) -> syn::Result<RsxNode> {
    let mut attrs = Vec::new();
    let mut seen_props = BTreeSet::new();
    let mut key: Option<KeyValue> = None;
    let mut has_children_prop: Option<Span> = None;
    let open_span = head.span();

    let end = loop {
        if input.is_empty() {
            return Err(syn::Error::new(
                open_span,
                format!(
                    "unclosed component tag `<{}>`; expected `>` or `/>`",
                    head.display()
                ),
            ));
        }
        if input.peek(Token![/]) && input.peek2(Token![>]) {
            input.parse::<Token![/]>()?;
            input.parse::<Token![>]>()?;
            break TagEnd::SelfClosing;
        }
        if input.peek(Token![>]) {
            input.parse::<Token![>]>()?;
            break TagEnd::Open;
        }

        if input.peek(syn::token::Brace) {
            let spread_expr = parse_spread_attr(input)?;
            attrs.push(ComponentAttr::Spread(spread_expr));
            continue;
        }

        match parse_component_prop_name(input)? {
            ComponentPropName::Ident(prop_ident) => {
                let prop_span = prop_ident.span();
                let value = parse_attr_value(input, prop_span)?;

                if prop_ident == "key" {
                    if key.is_some() {
                        return Err(syn::Error::new(
                            prop_span,
                            format!("duplicate `key` attribute on `<{}>`", head.display()),
                        ));
                    }
                    key = Some(attr_value_to_key(value, prop_span)?);
                    continue;
                }

                let prop_name = prop_ident.to_string();
                if !seen_props.insert(prop_name.clone()) {
                    return Err(syn::Error::new(
                        prop_span,
                        format!("duplicate prop `{prop_name}` on `<{}>`", head.display()),
                    ));
                }
                if prop_ident == "children" {
                    has_children_prop = Some(prop_span);
                }
                attrs.push(ComponentAttr::Prop(ComponentProp {
                    ident: prop_ident,
                    value,
                }));
            }
            ComponentPropName::DataOrAria { js_name, span } => {
                let value = parse_attr_value(input, span)?;
                if !seen_props.insert(js_name.clone()) {
                    return Err(syn::Error::new(
                        span,
                        format!("duplicate prop `{js_name}` on `<{}>`", head.display()),
                    ));
                }
                attrs.push(ComponentAttr::DataOrAria { js_name, value });
            }
        }
    };

    let children = match end {
        TagEnd::SelfClosing => Vec::new(),
        TagEnd::Open => parse_element_children(input, &head)?,
    };

    let TagHead::Component {
        path,
        turbofish,
        display,
        ..
    } = head
    else {
        unreachable!("parse_component_element called with TagHead::Component");
    };

    if let (Some(prop_span), false) = (has_children_prop, children.is_empty()) {
        return Err(syn::Error::new(
            prop_span,
            format!("cannot specify both `children` prop and child elements on `<{display}>`"),
        ));
    }

    Ok(RsxNode::Component(ComponentElement {
        path,
        turbofish,
        attrs,
        key,
        children,
    }))
}

fn parse_spread_attr(input: ParseStream<'_>) -> syn::Result<Expr> {
    let content;
    let brace = syn::braced!(content in input);
    if !content.peek(Token![...]) {
        return Err(syn::Error::new(
            brace.span.join(),
            "expected `{...expr}` spread attribute inside element tag",
        ));
    }
    content.parse::<Token![...]>()?;
    if content.is_empty() {
        return Err(syn::Error::new(
            content.span(),
            "expected a Rust expression after `...` in `{...expr}` spread attribute",
        ));
    }
    let expr: Expr = content.parse()?;
    if !content.is_empty() {
        return Err(syn::Error::new(
            content.span(),
            "unexpected trailing tokens inside `{...expr}` spread attribute",
        ));
    }
    Ok(expr)
}

enum ParsedHtmlAttrName {
    Normal { raw: String, span: Span },
    ExplicitAttr { name: String, span: Span },
    ExplicitEvent { name: String, span: Span },
}

impl ParsedHtmlAttrName {
    fn span(&self) -> Span {
        match self {
            Self::Normal { span, .. }
            | Self::ExplicitAttr { span, .. }
            | Self::ExplicitEvent { span, .. } => *span,
        }
    }
}

fn parse_escaped_attr_tail(
    input: ParseStream<'_>,
    allow_colon: bool,
) -> syn::Result<(String, Span)> {
    let first = Ident::parse_any(input)?;
    let start_span = first.span();
    let mut end_span = start_span;
    let mut name = strip_raw_ident(&first);

    loop {
        if input.peek(Token![-]) {
            input.parse::<Token![-]>()?;
            let next = Ident::parse_any(input)?;
            end_span = next.span();
            name.push('-');
            name.push_str(&strip_raw_ident(&next));
        } else if allow_colon && input.peek(Token![:]) && !input.peek2(Token![:]) {
            input.parse::<Token![:]>()?;
            let next = Ident::parse_any(input)?;
            end_span = next.span();
            name.push(':');
            name.push_str(&strip_raw_ident(&next));
        } else {
            break;
        }
    }

    let span = start_span.join(end_span).unwrap_or(start_span);
    Ok((name, span))
}

fn parse_html_attr_name(input: ParseStream<'_>) -> syn::Result<ParsedHtmlAttrName> {
    let first = Ident::parse_any(input)?;
    let start_span = first.span();
    let first_str = strip_raw_ident(&first);

    if input.peek(Token![:]) && !input.peek2(Token![:]) {
        input.parse::<Token![:]>()?;
        let allow_colon = first_str != "on";
        let (rest, rest_span) = parse_escaped_attr_tail(input, allow_colon)?;
        let span = start_span.join(rest_span).unwrap_or(start_span);
        return match first_str.as_str() {
            "attr" => Ok(ParsedHtmlAttrName::ExplicitAttr { name: rest, span }),
            "on" => Ok(ParsedHtmlAttrName::ExplicitEvent { name: rest, span }),
            other => {
                let full = format!("{other}:{rest}");
                let react_snake = match full.as_str() {
                    "xml:lang" => Some("xml_lang"),
                    "xml:space" => Some("xml_space"),
                    "xml:base" => Some("xml_base"),
                    "xlink:href" => Some("xlink_href"),
                    "xlink:actuate" => Some("xlink_actuate"),
                    "xlink:arcrole" => Some("xlink_arcrole"),
                    "xlink:role" => Some("xlink_role"),
                    "xlink:show" => Some("xlink_show"),
                    "xlink:title" => Some("xlink_title"),
                    "xlink:type" => Some("xlink_type"),
                    "xmlns:xlink" => Some("xmlns_xlink"),
                    _ => None,
                };
                let msg = if let Some(snake) = react_snake {
                    format!("unknown attribute prefix `{other}:`; use `attr:{full}` or `{snake}`")
                } else {
                    format!(
                        "unknown attribute prefix `{other}:`; use `attr:{full}` for custom \
                         attributes or `on:{rest}` for custom events"
                    )
                };
                Err(syn::Error::new(span, msg))
            }
        };
    }

    let mut end_span = start_span;
    let mut name = first_str;
    while input.peek(Token![-]) {
        input.parse::<Token![-]>()?;
        let next = Ident::parse_any(input)?;
        end_span = next.span();
        name.push('-');
        name.push_str(&strip_raw_ident(&next));
    }

    let span = start_span.join(end_span).unwrap_or(start_span);
    Ok(ParsedHtmlAttrName::Normal { raw: name, span })
}

enum ComponentPropName {
    Ident(Ident),
    DataOrAria { js_name: String, span: Span },
}

fn parse_component_prop_name(input: ParseStream<'_>) -> syn::Result<ComponentPropName> {
    let ident = match input.parse::<Ident>() {
        Ok(id) => id,
        Err(err) => {
            if let Ok(kw) = Ident::parse_any(input) {
                return Err(syn::Error::new(
                    kw.span(),
                    format!(
                        "Rust keyword `{kw}` cannot be used directly as a component prop name; \
                         use `r#{kw}` if the component parameter is a raw identifier"
                    ),
                ));
            }
            return Err(err);
        }
    };
    if input.peek(Token![-]) {
        if ident == "data" || ident == "aria" {
            let start_span = ident.span();
            let mut end_span = start_span;
            let mut js_name = ident.to_string();
            while input.peek(Token![-]) {
                input.parse::<Token![-]>()?;
                let seg = Ident::parse_any(input)?;
                end_span = seg.span();
                js_name.push('-');
                js_name.push_str(&strip_raw_ident(&seg));
            }
            let span = start_span.join(end_span).unwrap_or(start_span);
            return Ok(ComponentPropName::DataOrAria { js_name, span });
        }
        let hyphen: Token![-] = input.parse()?;
        return Err(syn::Error::new(
            hyphen.span(),
            format!(
                "custom component prop `{ident}-...` cannot contain `-`; \
                 component prop names must be valid Rust identifiers (except `data-*` and `aria-*`)"
            ),
        ));
    }
    Ok(ComponentPropName::Ident(ident))
}

fn parse_attr_value(input: ParseStream<'_>, attr_span: Span) -> syn::Result<AttrValue> {
    if !input.peek(Token![=]) {
        return Ok(AttrValue::BoolTrue(attr_span));
    }
    input.parse::<Token![=]>()?;
    if input.peek(LitStr) {
        let lit: LitStr = input.parse()?;
        return Ok(AttrValue::Lit(lit));
    }
    if input.peek(syn::token::Brace) {
        let expr = parse_braced_expr(input)?;
        return Ok(AttrValue::Expr(expr));
    }
    Err(syn::Error::new(
        input.span(),
        "expected a string literal `\"...\"` or braced Rust expression `{ ... }` after `=`",
    ))
}

fn attr_value_to_key(value: AttrValue, attr_span: Span) -> syn::Result<KeyValue> {
    match value {
        AttrValue::Lit(lit) => Ok(KeyValue::Lit(lit)),
        AttrValue::Expr(expr) => Ok(KeyValue::Expr(expr)),
        AttrValue::BoolTrue(_) => Err(syn::Error::new(
            attr_span,
            "`key` attribute requires a value (`key={...}` or `key=\"...\"`)",
        )),
    }
}

fn parse_braced_expr(input: ParseStream<'_>) -> syn::Result<Expr> {
    let content;
    let brace_token = syn::braced!(content in input);
    if content.is_empty() {
        return Err(syn::Error::new(
            brace_token.span.join(),
            "expected a Rust expression inside `{ ... }`",
        ));
    }
    let fork = content.fork();
    if fork.parse::<Expr>().is_ok() && fork.is_empty() {
        let expr: Expr = content.parse()?;
        return Ok(expr);
    }
    let stmts = syn::Block::parse_within(&content)?;
    Ok(Expr::Block(ExprBlock {
        attrs: Vec::new(),
        label: None,
        block: syn::Block { brace_token, stmts },
    }))
}

fn parse_fragment_children(input: ParseStream<'_>, open_span: Span) -> syn::Result<Vec<RsxChild>> {
    let mut children = Vec::new();
    loop {
        if input.is_empty() {
            return Err(syn::Error::new(
                open_span,
                "unclosed fragment `<>`; expected `</>`",
            ));
        }
        if input.peek(Token![<]) && input.peek2(Token![/]) {
            input.parse::<Token![<]>()?;
            input.parse::<Token![/]>()?;
            if input.peek(Token![>]) {
                input.parse::<Token![>]>()?;
                return Ok(children);
            }
            let err_span = input.span();
            let (wrong, span) = match parse_tag_head(input, false) {
                Ok(head) => (format!("</{}>", head.display()), head.span()),
                Err(_) => (String::from("</...>"), err_span),
            };
            return Err(syn::Error::new(
                span,
                format!("mismatched closing tag `{wrong}` for fragment `<>`; expected `</>`"),
            ));
        }
        children.push(parse_child(input)?);
    }
}

fn parse_element_children(input: ParseStream<'_>, open: &TagHead) -> syn::Result<Vec<RsxChild>> {
    let mut children = Vec::new();
    loop {
        if input.is_empty() {
            return Err(syn::Error::new(
                open.span(),
                format!("unclosed `<{0}>`; expected `</{0}>`", open.display()),
            ));
        }
        if input.peek(Token![<]) && input.peek2(Token![/]) {
            let lt: Token![<] = input.parse()?;
            input.parse::<Token![/]>()?;
            if input.peek(Token![>]) {
                let gt: Token![>] = input.parse()?;
                let span = lt.span().join(gt.span()).unwrap_or(lt.span());
                return Err(syn::Error::new(
                    span,
                    format!(
                        "unexpected fragment closing tag `</>` for `<{0}>`; expected `</{0}>`",
                        open.display()
                    ),
                ));
            }
            let close = parse_tag_head(input, false)?;
            input.parse::<Token![>]>()?;
            validate_closing_tag(open, &close)?;
            return Ok(children);
        }
        children.push(parse_child(input)?);
    }
}

fn validate_closing_tag(open: &TagHead, close: &TagHead) -> syn::Result<()> {
    let matched = match (open, close) {
        (
            TagHead::Html {
                name: a,
                explicit_tag: ea,
                ..
            },
            TagHead::Html {
                name: b,
                explicit_tag: eb,
                ..
            },
        ) => a == b && ea == eb,
        (TagHead::Component { path: a, .. }, TagHead::Component { path: b, .. }) => {
            paths_match(a, b)
        }
        _ => false,
    };
    if matched {
        Ok(())
    } else {
        Err(syn::Error::new(
            close.span(),
            format!(
                "mismatched closing tag `</{}>`; expected `</{}>`",
                close.display(),
                open.display()
            ),
        ))
    }
}

fn parse_child(input: ParseStream<'_>) -> syn::Result<RsxChild> {
    if input.peek(Token![<]) {
        return Ok(RsxChild::Node(parse_node(input)?));
    }
    if input.peek(Token![if]) {
        return Ok(RsxChild::If(parse_rsx_if(input)?));
    }
    if input.peek(Token![for]) {
        return Ok(RsxChild::For(parse_rsx_for(input)?));
    }
    if input.peek(Token![match]) {
        return Ok(RsxChild::Match(parse_rsx_match(input)?));
    }
    if input.peek(syn::token::Brace) {
        return Ok(RsxChild::Expr(parse_braced_expr(input)?));
    }
    if input.peek(LitStr) {
        let lit: LitStr = input.parse()?;
        return parse_text_child(lit);
    }
    Err(syn::Error::new(
        input.span(),
        "unexpected token in `rsx!` children; expected a child element, fragment `<>...</>`, \
         `if ... { ... }`, `for ... in ... { ... }`, `match ... { ... }`, string literal `\"...\"`, \
         or braced Rust expression `{ ... }`",
    ))
}

fn parse_rsx_match(input: ParseStream<'_>) -> syn::Result<RsxMatch> {
    input.parse::<Token![match]>()?;
    let expr = Expr::parse_without_eager_brace(input)?;
    let content;
    syn::braced!(content in input);
    let mut arms = Vec::new();
    while !content.is_empty() {
        let pat = syn::Pat::parse_multi_with_leading_vert(&content)?;
        let guard = if content.peek(Token![if]) {
            content.parse::<Token![if]>()?;
            Some(content.parse::<Expr>()?)
        } else {
            None
        };
        content.parse::<Token![=>]>()?;
        let (body, is_braced) = if content.peek(syn::token::Brace) {
            (parse_braced_children(&content)?, true)
        } else {
            (vec![parse_child(&content)?], false)
        };
        if content.peek(Token![,]) {
            content.parse::<Token![,]>()?;
        } else if !is_braced && !content.is_empty() {
            return Err(syn::Error::new(
                content.span(),
                "expected `,` after non-braced `match` arm in `rsx!`",
            ));
        }
        arms.push(RsxMatchArm { pat, guard, body });
    }
    Ok(RsxMatch { expr, arms })
}

fn parse_text_child(lit: LitStr) -> syn::Result<RsxChild> {
    let raw = lit.value();
    if !raw.contains('{') && !raw.contains('}') {
        return Ok(RsxChild::Text(lit));
    }
    let span = lit.span();
    let mut segments: Vec<TextSegment> = Vec::new();
    let mut static_buf = String::new();
    let mut chars = raw.char_indices().peekable();
    let mut has_expr = false;

    while let Some((idx, ch)) = chars.next() {
        match ch {
            '{' => {
                if let Some(&(_, '{')) = chars.peek() {
                    chars.next();
                    static_buf.push('{');
                    continue;
                }
                if !static_buf.is_empty() {
                    segments.push(TextSegment::Static(core::mem::take(&mut static_buf)));
                }
                let expr_start = idx + 1;
                let mut depth = 1_usize;
                let mut in_str = false;
                let mut escape = false;
                let mut expr_end = None;
                for (j, c) in chars.by_ref() {
                    if in_str {
                        if escape {
                            escape = false;
                        } else if c == '\\' {
                            escape = true;
                        } else if c == '"' {
                            in_str = false;
                        }
                        continue;
                    }
                    match c {
                        '"' => in_str = true,
                        '{' => depth += 1,
                        '}' => {
                            depth -= 1;
                            if depth == 0 {
                                expr_end = Some(j);
                                break;
                            }
                        }
                        _ => {}
                    }
                }
                let Some(end_idx) = expr_end else {
                    return Err(syn::Error::new(
                        span,
                        "unclosed `{` in `rsx!` text literal; use `{{` for a literal `{`",
                    ));
                };
                let inner = raw[expr_start..end_idx].trim();
                if inner.is_empty() {
                    return Err(syn::Error::new(
                        span,
                        "empty `{}` interpolation in `rsx!` text literal; provide a Rust \
                         expression like `{count}` or escape with `{{}}`",
                    ));
                }
                let expr: Expr = syn::parse_str(inner).map_err(|err| {
                    syn::Error::new(
                        span,
                        format!(
                            "invalid Rust expression `{inner}` inside `rsx!` text interpolation: \
                             {err}"
                        ),
                    )
                })?;
                has_expr = true;
                segments.push(TextSegment::Expr(expr));
            }
            '}' => {
                if let Some(&(_, '}')) = chars.peek() {
                    chars.next();
                    static_buf.push('}');
                    continue;
                }
                return Err(syn::Error::new(
                    span,
                    "unmatched `}` in `rsx!` text literal; use `}}` for a literal `}`",
                ));
            }
            other => static_buf.push(other),
        }
    }

    if !has_expr {
        return Ok(RsxChild::Text(LitStr::new(&static_buf, span)));
    }
    if !static_buf.is_empty() {
        segments.push(TextSegment::Static(static_buf));
    }
    Ok(RsxChild::InterpolatedText(segments))
}

fn parse_braced_children(input: ParseStream<'_>) -> syn::Result<Vec<RsxChild>> {
    let content;
    syn::braced!(content in input);
    let mut children = Vec::new();
    while !content.is_empty() {
        children.push(parse_child(&content)?);
    }
    Ok(children)
}

fn parse_rsx_if(input: ParseStream<'_>) -> syn::Result<RsxIf> {
    input.parse::<Token![if]>()?;
    let cond = Expr::parse_without_eager_brace(input)?;
    let then_children = parse_braced_children(input)?;
    let else_branch = if input.peek(Token![else]) {
        input.parse::<Token![else]>()?;
        if input.peek(Token![if]) {
            Some(RsxElse::ElseIf(Box::new(parse_rsx_if(input)?)))
        } else {
            Some(RsxElse::Else(parse_braced_children(input)?))
        }
    } else {
        None
    };
    Ok(RsxIf {
        cond,
        then_children,
        else_branch,
    })
}

fn parse_rsx_for(input: ParseStream<'_>) -> syn::Result<RsxFor> {
    input.parse::<Token![for]>()?;
    let pat = syn::Pat::parse_multi(input)?;
    input.parse::<Token![in]>()?;
    let iter = Expr::parse_without_eager_brace(input)?;
    let body = parse_braced_children(input)?;
    Ok(RsxFor { pat, iter, body })
}

/// Maps standard global React HTML prop names on hyphenated custom elements (`<my-widget>`) while
/// preserving SVG/tag-specific and custom attribute names (such as `font_size`) verbatim.
fn map_custom_element_attr_name(name: &str) -> String {
    match name {
        "class" => String::from("className"),
        "for" | "html_for" => String::from("htmlFor"),
        "tab_index" => String::from("tabIndex"),
        "read_only" => String::from("readOnly"),
        "auto_focus" => String::from("autoFocus"),
        "auto_complete" => String::from("autoComplete"),
        "content_editable" => String::from("contentEditable"),
        "spell_check" => String::from("spellCheck"),
        "input_mode" => String::from("inputMode"),
        "enter_key_hint" => String::from("enterKeyHint"),
        "ref" | "node_ref" => String::from("ref"),
        other => other.to_owned(),
    }
}

/// Maps an HTML/SVG attribute name (with any `r#` prefix already stripped) to its React 19 prop
/// name.
pub(super) fn map_html_attr_name(name: &str) -> String {
    if name.contains('-') {
        return name.to_owned();
    }
    match name {
        // Global HTML / React 19 special props
        "class" | "class_name" => String::from("className"),
        "node_ref" | "ref" => String::from("ref"),
        "tab_index" => String::from("tabIndex"),
        "auto_focus" => String::from("autoFocus"),
        "auto_capitalize" => String::from("autoCapitalize"),
        "auto_correct" => String::from("autoCorrect"),
        "auto_save" => String::from("autoSave"),
        "access_key" => String::from("accessKey"),
        "content_editable" => String::from("contentEditable"),
        "context_menu" => String::from("contextMenu"),
        "enter_key_hint" => String::from("enterKeyHint"),
        "input_mode" => String::from("inputMode"),
        "item_id" => String::from("itemID"),
        "item_prop" => String::from("itemProp"),
        "item_ref" => String::from("itemRef"),
        "item_scope" => String::from("itemScope"),
        "item_type" => String::from("itemType"),
        "popover_target" => String::from("popoverTarget"),
        "popover_target_action" => String::from("popoverTargetAction"),
        "radio_group" => String::from("radioGroup"),
        "spell_check" => String::from("spellCheck"),
        "virtual_keyboard_policy" => String::from("virtualKeyboardPolicy"),
        "writing_suggestions" => String::from("writingSuggestions"),
        "default_value" => String::from("defaultValue"),
        "default_checked" => String::from("defaultChecked"),
        "dangerously_set_inner_html" => String::from("dangerouslySetInnerHTML"),
        "suppress_content_editable_warning" => String::from("suppressContentEditableWarning"),
        "suppress_hydration_warning" => String::from("suppressHydrationWarning"),
        // Tag-specific HTML props
        "for" | "html_for" => String::from("htmlFor"),
        "read_only" => String::from("readOnly"),
        "auto_complete" => String::from("autoComplete"),
        "max_length" => String::from("maxLength"),
        "min_length" => String::from("minLength"),
        "col_span" => String::from("colSpan"),
        "row_span" => String::from("rowSpan"),
        "cross_origin" => String::from("crossOrigin"),
        "no_validate" => String::from("noValidate"),
        "auto_play" => String::from("autoPlay"),
        "plays_inline" => String::from("playsInline"),
        "allow_full_screen" => String::from("allowFullScreen"),
        "allow_payment_request" => String::from("allowPaymentRequest"),
        "allow_transparency" => String::from("allowTransparency"),
        "accept_charset" => String::from("acceptCharset"),
        "char_set" => String::from("charSet"),
        "class_id" => String::from("classID"),
        "dir_name" => String::from("dirName"),
        "http_equiv" => String::from("httpEquiv"),
        "href_lang" => String::from("hrefLang"),
        "key_params" => String::from("keyParams"),
        "key_type" => String::from("keyType"),
        "media_group" => String::from("mediaGroup"),
        "referrer_policy" => String::from("referrerPolicy"),
        "fetch_priority" => String::from("fetchPriority"),
        "form_action" => String::from("formAction"),
        "form_enc_type" => String::from("formEncType"),
        "form_method" => String::from("formMethod"),
        "form_no_validate" => String::from("formNoValidate"),
        "form_target" => String::from("formTarget"),
        "enc_type" => String::from("encType"),
        "src_set" => String::from("srcSet"),
        "src_doc" => String::from("srcDoc"),
        "src_lang" => String::from("srcLang"),
        "use_map" => String::from("useMap"),
        "is_map" => String::from("isMap"),
        "date_time" => String::from("dateTime"),
        "no_module" => String::from("noModule"),
        "controls_list" => String::from("controlsList"),
        "disable_picture_in_picture" => String::from("disablePictureInPicture"),
        "disable_remote_playback" => String::from("disableRemotePlayback"),
        "image_sizes" => String::from("imageSizes"),
        "image_src_set" => String::from("imageSrcSet"),
        "cell_padding" => String::from("cellPadding"),
        "cell_spacing" => String::from("cellSpacing"),
        "frame_border" => String::from("frameBorder"),
        "margin_height" => String::from("marginHeight"),
        "margin_width" => String::from("marginWidth"),
        "shadow_root_mode" => String::from("shadowRootMode"),
        "shadow_root_delegates_focus" => String::from("shadowRootDelegatesFocus"),
        "shadow_root_clonable" => String::from("shadowRootClonable"),
        "shadow_root_serializable" => String::from("shadowRootSerializable"),
        "command_for" => String::from("commandFor"),
        // SVG props
        "view_box" => String::from("viewBox"),
        "preserve_aspect_ratio" => String::from("preserveAspectRatio"),
        "stroke_width" => String::from("strokeWidth"),
        "stroke_linecap" => String::from("strokeLinecap"),
        "stroke_linejoin" => String::from("strokeLinejoin"),
        "stroke_dasharray" => String::from("strokeDasharray"),
        "stroke_dashoffset" => String::from("strokeDashoffset"),
        "stroke_miterlimit" => String::from("strokeMiterlimit"),
        "stroke_opacity" => String::from("strokeOpacity"),
        "fill_opacity" => String::from("fillOpacity"),
        "fill_rule" => String::from("fillRule"),
        "clip_rule" => String::from("clipRule"),
        "clip_path" => String::from("clipPath"),
        "clip_path_units" => String::from("clipPathUnits"),
        "text_anchor" => String::from("textAnchor"),
        "text_decoration" => String::from("textDecoration"),
        "text_length" => String::from("textLength"),
        "text_rendering" => String::from("textRendering"),
        "dominant_baseline" => String::from("dominantBaseline"),
        "alignment_baseline" => String::from("alignmentBaseline"),
        "baseline_shift" => String::from("baselineShift"),
        "stop_color" => String::from("stopColor"),
        "stop_opacity" => String::from("stopOpacity"),
        "gradient_units" => String::from("gradientUnits"),
        "gradient_transform" => String::from("gradientTransform"),
        "spread_method" => String::from("spreadMethod"),
        "pattern_units" => String::from("patternUnits"),
        "pattern_content_units" => String::from("patternContentUnits"),
        "pattern_transform" => String::from("patternTransform"),
        "marker_start" => String::from("markerStart"),
        "marker_mid" => String::from("markerMid"),
        "marker_end" => String::from("markerEnd"),
        "marker_units" => String::from("markerUnits"),
        "marker_width" => String::from("markerWidth"),
        "marker_height" => String::from("markerHeight"),
        "mask_units" => String::from("maskUnits"),
        "mask_content_units" => String::from("maskContentUnits"),
        "mask_type" => String::from("maskType"),
        "filter_units" => String::from("filterUnits"),
        "primitive_units" => String::from("primitiveUnits"),
        "vector_effect" => String::from("vectorEffect"),
        "pointer_events" => String::from("pointerEvents"),
        "shape_rendering" => String::from("shapeRendering"),
        "image_rendering" => String::from("imageRendering"),
        "color_interpolation" => String::from("colorInterpolation"),
        "color_interpolation_filters" => String::from("colorInterpolationFilters"),
        "color_rendering" => String::from("colorRendering"),
        "flood_color" => String::from("floodColor"),
        "flood_opacity" => String::from("floodOpacity"),
        "lighting_color" => String::from("lightingColor"),
        "font_family" => String::from("fontFamily"),
        "font_size" => String::from("fontSize"),
        "font_size_adjust" => String::from("fontSizeAdjust"),
        "font_stretch" => String::from("fontStretch"),
        "font_style" => String::from("fontStyle"),
        "font_variant" => String::from("fontVariant"),
        "font_weight" => String::from("fontWeight"),
        "letter_spacing" => String::from("letterSpacing"),
        "word_spacing" => String::from("wordSpacing"),
        "writing_mode" => String::from("writingMode"),
        "paint_order" => String::from("paintOrder"),
        "path_length" => String::from("pathLength"),
        "start_offset" => String::from("startOffset"),
        "length_adjust" => String::from("lengthAdjust"),
        "ref_x" => String::from("refX"),
        "ref_y" => String::from("refY"),
        "std_deviation" => String::from("stdDeviation"),
        "base_frequency" => String::from("baseFrequency"),
        "num_octaves" => String::from("numOctaves"),
        "surface_scale" => String::from("surfaceScale"),
        "specular_constant" => String::from("specularConstant"),
        "specular_exponent" => String::from("specularExponent"),
        "diffuse_constant" => String::from("diffuseConstant"),
        "kernel_matrix" => String::from("kernelMatrix"),
        "kernel_unit_length" => String::from("kernelUnitLength"),
        "target_x" => String::from("targetX"),
        "target_y" => String::from("targetY"),
        "edge_mode" => String::from("edgeMode"),
        "preserve_alpha" => String::from("preserveAlpha"),
        "stitch_tiles" => String::from("stitchTiles"),
        "x_channel_selector" => String::from("xChannelSelector"),
        "y_channel_selector" => String::from("yChannelSelector"),
        "table_values" => String::from("tableValues"),
        "attribute_name" => String::from("attributeName"),
        "attribute_type" => String::from("attributeType"),
        "repeat_count" => String::from("repeatCount"),
        "repeat_dur" => String::from("repeatDur"),
        "calc_mode" => String::from("calcMode"),
        "key_times" => String::from("keyTimes"),
        "key_splines" => String::from("keySplines"),
        "key_points" => String::from("keyPoints"),
        "xlink_actuate" => String::from("xlinkActuate"),
        "xlink_arcrole" => String::from("xlinkArcrole"),
        "xlink_href" => String::from("xlinkHref"),
        "xlink_role" => String::from("xlinkRole"),
        "xlink_show" => String::from("xlinkShow"),
        "xlink_title" => String::from("xlinkTitle"),
        "xlink_type" => String::from("xlinkType"),
        "xmlns_xlink" => String::from("xmlnsXlink"),
        "xml_base" => String::from("xmlBase"),
        "xml_lang" => String::from("xmlLang"),
        "xml_space" => String::from("xmlSpace"),
        "mix_blend_mode" => String::from("mixBlendMode"),
        "transform_box" => String::from("transformBox"),
        "transform_origin" => String::from("transformOrigin"),
        other => other.to_owned(),
    }
}

fn format_explicit_event_name(name: &str, span: Span) -> syn::Result<String> {
    if name.contains('-') {
        return Ok(format!("on{name}"));
    }
    if is_camel_case_event(name) {
        return Ok(name.to_owned());
    }
    snake_to_camel_event(name)
        .ok_or_else(|| syn::Error::new(span, format!("invalid custom event name `on:{name}`")))
}

/// Recognizes React event handler attributes (`on_snake_case` or camelCase `onX...`) and returns
/// `(js_event_name, event_kind)` specialized for `tag`.
fn parse_event_attr(tag: &str, name: &str) -> Option<(String, ReactEventKind)> {
    if name.contains('-') {
        return None;
    }
    let js_name = if let Some(rest) = name.strip_prefix("on_") {
        snake_to_camel_event(rest)?
    } else if is_camel_case_event(name) {
        name.to_owned()
    } else {
        return None;
    };
    let event_kind = ReactEventKind::from_js_event_name_for_tag(tag, &js_name);
    Some((js_name, event_kind))
}

fn is_camel_case_event(name: &str) -> bool {
    name.starts_with("on") && name.as_bytes().get(2).is_some_and(u8::is_ascii_uppercase)
}

fn snake_to_camel_event(rest: &str) -> Option<String> {
    let mut out = String::from("on");
    let mut wrote_any = false;
    for part in rest.split('_') {
        if part.is_empty() {
            continue;
        }
        let mut chars = part.chars();
        if let Some(first) = chars.next() {
            out.push(first.to_ascii_uppercase());
            out.push_str(chars.as_str());
            wrote_any = true;
        }
    }
    if wrote_any {
        Some(out)
    } else {
        None
    }
}
