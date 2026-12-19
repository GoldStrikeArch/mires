//! Implementation of the `rsx!` procedural macro for `mires-react`.

use std::collections::BTreeSet;

use proc_macro2::{Span, TokenStream};
use quote::{format_ident, quote, quote_spanned};
use syn::ext::IdentExt as _;
use syn::parse::{Parse, ParseStream};
use syn::spanned::Spanned;
use syn::{Expr, ExprBlock, Ident, LitStr, Path, PathSegment, Token};

/// Expands an `rsx!(...)` invocation into `::mires_react::__private::*` object-literal/JSX calls.
pub(crate) fn expand_rsx(input: TokenStream) -> syn::Result<TokenStream> {
    let node = parse_rsx_tokens(input)?;
    let mut plain = PlainExpander::default();
    Ok(plain.expand_node(&node))
}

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

/// Expansion hook for customizing `rsx!` subtree lowering (e.g., deferred boundary children).
pub(crate) trait NodeExpander: Sized {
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
pub(crate) struct PlainExpander {
    defer: bool,
}

impl NodeExpander for PlainExpander {
    fn defer_components(&self) -> bool {
        self.defer
    }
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

/// One JSX-like node: HTML element, custom Rust component, or fragment.
pub(crate) enum RsxNode {
    Html(HtmlElement),
    Component(ComponentElement),
    Fragment(Fragment),
}

pub(crate) struct HtmlElement {
    pub(crate) tag: String,
    pub(crate) attrs: Vec<HtmlAttr>,
    pub(crate) key: Option<KeyValue>,
    pub(crate) children: Vec<RsxChild>,
}

pub(crate) struct ComponentElement {
    pub(crate) path: Path,
    pub(crate) turbofish: Option<syn::AngleBracketedGenericArguments>,
    pub(crate) attrs: Vec<ComponentAttr>,
    pub(crate) key: Option<KeyValue>,
    pub(crate) children: Vec<RsxChild>,
}

pub(crate) struct Fragment {
    pub(crate) children: Vec<RsxChild>,
}

pub(crate) enum RsxChild {
    Node(RsxNode),
    Expr(Expr),
    Text(LitStr),
    InterpolatedText(Vec<TextSegment>),
    If(RsxIf),
    For(RsxFor),
    Match(RsxMatch),
}

pub(crate) enum TextSegment {
    Static(String),
    Expr(Expr),
}

pub(crate) struct RsxMatch {
    pub(crate) expr: Expr,
    pub(crate) arms: Vec<RsxMatchArm>,
}

pub(crate) struct RsxMatchArm {
    pub(crate) pat: syn::Pat,
    pub(crate) guard: Option<Expr>,
    pub(crate) body: Vec<RsxChild>,
}

pub(crate) struct RsxIf {
    pub(crate) cond: Expr,
    pub(crate) then_children: Vec<RsxChild>,
    pub(crate) else_branch: Option<RsxElse>,
}

pub(crate) enum RsxElse {
    ElseIf(Box<RsxIf>),
    Else(Vec<RsxChild>),
}

pub(crate) struct RsxFor {
    pub(crate) pat: syn::Pat,
    pub(crate) iter: Expr,
    pub(crate) body: Vec<RsxChild>,
}

pub(crate) enum KeyValue {
    Lit(LitStr),
    Expr(Expr),
}

pub(crate) enum AttrValue {
    Lit(LitStr),
    Expr(Expr),
    BoolTrue(Span),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ReactEventKind {
    Mouse,
    Change,
    Form,
    Keyboard,
    Focus,
    Synthetic,
}

impl ReactEventKind {
    fn from_js_event_name(js_event_name: &str) -> Self {
        match js_event_name {
            "onClick" | "onDoubleClick" | "onMouseDown" | "onMouseUp" | "onMouseEnter"
            | "onMouseLeave" | "onMouseMove" => Self::Mouse,
            "onChange" | "onInput" => Self::Change,
            "onSubmit" => Self::Form,
            "onKeyDown" | "onKeyUp" | "onKeyPress" => Self::Keyboard,
            "onFocus" | "onBlur" => Self::Focus,
            _ => Self::Synthetic,
        }
    }

    const fn type_name(self) -> &'static str {
        match self {
            Self::Mouse => "MouseEvent",
            Self::Change => "ChangeEvent",
            Self::Form => "FormEvent",
            Self::Keyboard => "KeyboardEvent",
            Self::Focus => "FocusEvent",
            Self::Synthetic => "SyntheticEvent",
        }
    }

    pub(crate) fn type_ident(self) -> Ident {
        format_ident!("{}", self.type_name())
    }
}

pub(crate) enum HtmlAttr {
    Prop {
        js_name: String,
        value: AttrValue,
    },
    Event {
        js_name: String,
        event_kind: ReactEventKind,
        handler: Expr,
    },
    Spread(Expr),
}

pub(crate) enum ComponentAttr {
    Prop(ComponentProp),
    DataOrAria { js_name: String, value: AttrValue },
    Spread(Expr),
}

pub(crate) struct ComponentProp {
    pub(crate) ident: Ident,
    pub(crate) value: AttrValue,
}

/// Parsed opening or closing tag header distinguishing HTML tags from custom Rust components.
enum TagHead {
    Html {
        name: String,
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
            Self::Html { name, .. } => name,
            Self::Component { display, .. } => display,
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

pub(crate) fn strip_raw_ident(ident: &Ident) -> String {
    let raw = ident.to_string();
    raw.strip_prefix("r#").unwrap_or(&raw).to_owned()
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
    Ok(TagHead::Html { name, span })
}

fn parse_html_element(input: ParseStream<'_>, head: TagHead) -> syn::Result<RsxNode> {
    let mut attrs = Vec::new();
    let mut key: Option<KeyValue> = None;
    let mut has_children_attr: Option<Span> = None;
    let open_span = head.span();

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

        let (raw_name, attr_span) = parse_html_attr_name(input)?;
        let value = parse_attr_value(input, attr_span)?;
        classify_html_attr(
            &raw_name,
            attr_span,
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

fn classify_html_attr(
    raw_name: &str,
    attr_span: Span,
    value: AttrValue,
    key: &mut Option<KeyValue>,
    has_children_attr: &mut Option<Span>,
    attrs: &mut Vec<HtmlAttr>,
) -> syn::Result<()> {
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

    if let Some((js_event_name, event_kind)) = parse_event_attr(raw_name) {
        let handler = match value {
            AttrValue::Expr(expr) => expr,
            AttrValue::Lit(lit) => {
                return Err(syn::Error::new(
                    lit.span(),
                    format!(
                        "event handler `{raw_name}` expects a braced Rust closure or callback \
                         expression `{{{raw_name}_handler}}`, not a string literal"
                    ),
                ));
            }
            AttrValue::BoolTrue(span) => {
                return Err(syn::Error::new(
                    span,
                    format!(
                        "event handler `{raw_name}` requires a value, e.g. `{raw_name}={{move |e| ...}}`"
                    ),
                ));
            }
        };
        attrs.push(HtmlAttr::Event {
            js_name: js_event_name,
            event_kind,
            handler,
        });
        return Ok(());
    }

    if matches!(raw_name, "ref" | "node_ref") {
        if let AttrValue::BoolTrue(span) = value {
            return Err(syn::Error::new(
                span,
                format!("`{raw_name}` attribute requires a value, e.g. `{raw_name}={{my_ref}}`"),
            ));
        }
    }

    let js_name = map_html_attr_name(raw_name);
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

fn parse_html_attr_name(input: ParseStream<'_>) -> syn::Result<(String, Span)> {
    let first = Ident::parse_any(input)?;
    let start_span = first.span();
    let mut end_span = start_span;
    let mut name = strip_raw_ident(&first);

    while input.peek(Token![-]) {
        input.parse::<Token![-]>()?;
        let next = Ident::parse_any(input)?;
        end_span = next.span();
        name.push('-');
        name.push_str(&strip_raw_ident(&next));
    }

    let span = start_span.join(end_span).unwrap_or(start_span);
    Ok((name, span))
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
        (TagHead::Html { name: a, .. }, TagHead::Html { name: b, .. }) => a == b,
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

/// Maps an HTML attribute name (with any `r#` prefix already stripped) to its React 19 prop name.
fn map_html_attr_name(name: &str) -> String {
    if name.contains('-') {
        return name.to_owned();
    }
    match name {
        "class" => String::from("className"),
        "for" | "html_for" => String::from("htmlFor"),
        "tab_index" => String::from("tabIndex"),
        "read_only" => String::from("readOnly"),
        "auto_focus" => String::from("autoFocus"),
        "auto_complete" => String::from("autoComplete"),
        "max_length" => String::from("maxLength"),
        "min_length" => String::from("minLength"),
        "col_span" => String::from("colSpan"),
        "row_span" => String::from("rowSpan"),
        "default_value" => String::from("defaultValue"),
        "default_checked" => String::from("defaultChecked"),
        "content_editable" => String::from("contentEditable"),
        "cross_origin" => String::from("crossOrigin"),
        "spell_check" => String::from("spellCheck"),
        "no_validate" => String::from("noValidate"),
        "auto_play" => String::from("autoPlay"),
        "plays_inline" => String::from("playsInline"),
        "node_ref" | "ref" => String::from("ref"),
        other => other.to_owned(),
    }
}

/// Recognizes React event handler attributes (`on_snake_case` or camelCase `onX...`) and returns
/// `(js_event_name, event_kind)`.
fn parse_event_attr(name: &str) -> Option<(String, ReactEventKind)> {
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
    let event_kind = ReactEventKind::from_js_event_name(&js_name);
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

const MAX_INLINE_OBJ_ENTRIES: usize = 12;
const MAX_INLINE_ARRAY_CHILDREN: usize = 16;

pub(crate) fn expand_node_default<E: NodeExpander>(
    node: &RsxNode,
    expander: &mut E,
) -> TokenStream {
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

fn expand_html<E: NodeExpander>(el: &HtmlElement, expander: &mut E) -> TokenStream {
    expand_html_inner(el, expander, None)
}

fn expand_html_inner<E: NodeExpander>(
    el: &HtmlElement,
    expander: &mut E,
    precomputed_key: Option<&Ident>,
) -> TokenStream {
    let many_children = el.children.len() >= 2;
    let has_spread = el.attrs.iter().any(|a| matches!(a, HtmlAttr::Spread(_)));
    let has_ref = has_spread
        || el
            .attrs
            .iter()
            .any(|a| matches!(a, HtmlAttr::Prop { js_name, .. } if js_name == "ref"));

    if has_spread {
        let props_ident = Ident::new("__mires_props", Span::mixed_site());
        let attr_stmts: Vec<TokenStream> = el
            .attrs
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
        let children_stmt = match el.children.as_slice() {
            [] => quote! {},
            [single] => {
                let child = expand_child_node_val(single, expander);
                quote! { ::mires_react::__private::prop_set(&#props_ident, "children", #child); }
            }
            many if many.len() <= MAX_INLINE_ARRAY_CHILDREN => {
                let arr = expand_inline_children_array(many, expander);
                quote! { ::mires_react::__private::prop_set(&#props_ident, "children", #arr); }
            }
            many => {
                let child_exprs = many
                    .iter()
                    .map(|c| expand_child_into_react_node(c, expander));
                quote! {
                    ::mires_react::__private::props_set_children_slice(
                        &#props_ident,
                        &[#(#child_exprs),*],
                    );
                }
            }
        };
        let (key_stmt, key_arg) = match (precomputed_key, el.key.as_ref()) {
            (Some(key_ident), _) => (quote! {}, Some(quote! { #key_ident })),
            (None, Some(k)) => {
                let key_ident = Ident::new("__mires_key", Span::mixed_site());
                let key_expr = expand_key_val(k, expander);
                (
                    quote! { let #key_ident = #key_expr; },
                    Some(quote! { #key_ident }),
                )
            }
            (None, None) => (quote! {}, None),
        };
        let jsx_call = emit_html_jsx_call(
            &el.tag,
            quote! { #props_ident },
            many_children,
            has_ref,
            key_arg,
        );
        return quote! {{
            #key_stmt
            let #props_ident = ::mires_react::__private::obj0();
            #(#attr_stmts)*
            #children_stmt
            #jsx_call
        }};
    }

    let (key_stmt, key_arg) = match (precomputed_key, el.key.as_ref()) {
        (Some(key_ident), _) => (None, Some(quote! { #key_ident })),
        (None, Some(k)) => {
            let key_ident = Ident::new("__mires_key", Span::mixed_site());
            let key_expr = expand_key_val(k, expander);
            (
                Some(quote! { let #key_ident = #key_expr; }),
                Some(quote! { #key_ident }),
            )
        }
        (None, None) => (None, None),
    };

    let mut entries: Vec<(String, TokenStream)> = Vec::with_capacity(el.attrs.len() + 1);
    for attr in &el.attrs {
        match attr {
            HtmlAttr::Prop { js_name, value } => {
                entries.push((
                    js_name.clone(),
                    expand_html_prop_value(js_name, value, expander),
                ));
            }
            HtmlAttr::Event {
                js_name,
                event_kind,
                handler,
            } => {
                entries.push((
                    js_name.clone(),
                    expand_html_event_value(*event_kind, handler, expander),
                ));
            }
            HtmlAttr::Spread(_) => unreachable!("spread handled above"),
        }
    }

    let overflow_children = match el.children.as_slice() {
        [] => false,
        [single] => {
            entries.push((
                String::from("children"),
                expand_child_node_val(single, expander),
            ));
            false
        }
        many if many.len() <= MAX_INLINE_ARRAY_CHILDREN => {
            entries.push((
                String::from("children"),
                expand_inline_children_array(many, expander),
            ));
            false
        }
        _ => true,
    };

    if entries.len() <= MAX_INLINE_OBJ_ENTRIES && !overflow_children {
        let props_expr = build_obj_literal(&entries);
        let jsx_call = emit_html_jsx_call(&el.tag, props_expr, many_children, has_ref, key_arg);
        return match key_stmt {
            Some(stmt) => quote! {{ #stmt #jsx_call }},
            None => jsx_call,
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
    let overflow_children_stmt = if overflow_children {
        let child_exprs = el
            .children
            .iter()
            .map(|c| expand_child_into_react_node(c, expander));
        quote! {
            ::mires_react::__private::props_set_children_slice(
                &#props_ident,
                &[#(#child_exprs),*],
            );
        }
    } else {
        quote! {}
    };
    let jsx_call = emit_html_jsx_call(
        &el.tag,
        quote! { #props_ident },
        many_children,
        has_ref,
        key_arg,
    );

    quote! {{
        #key_stmt
        let #props_ident = #init_props;
        #(#overflow_prop_stmts)*
        #overflow_children_stmt
        #jsx_call
    }}
}

fn build_obj_literal(entries: &[(String, TokenStream)]) -> TokenStream {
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

fn emit_html_jsx_call(
    tag: &str,
    props_expr: TokenStream,
    many_children: bool,
    has_ref: bool,
    key_arg: Option<TokenStream>,
) -> TokenStream {
    match (has_ref, many_children, key_arg) {
        (false, false, None) => quote! {
            ::mires_react::__private::jsx_tag_unkeyed(#tag, #props_expr)
        },
        (false, false, Some(key_expr)) => quote! {
            ::mires_react::__private::jsx_tag_keyed(#tag, #props_expr, #key_expr)
        },
        (false, true, None) => quote! {
            ::mires_react::__private::jsxs_tag_unkeyed(#tag, #props_expr)
        },
        (false, true, Some(key_expr)) => quote! {
            ::mires_react::__private::jsxs_tag_keyed(#tag, #props_expr, #key_expr)
        },
        (true, false, None) => quote! {
            ::mires_react::__private::jsx_tag_with_ref_unkeyed(#tag, #props_expr)
        },
        (true, false, Some(key_expr)) => quote! {
            ::mires_react::__private::jsx_tag_with_ref_keyed(#tag, #props_expr, #key_expr)
        },
        (true, true, None) => quote! {
            ::mires_react::__private::jsxs_tag_with_ref_unkeyed(#tag, #props_expr)
        },
        (true, true, Some(key_expr)) => quote! {
            ::mires_react::__private::jsxs_tag_with_ref_keyed(#tag, #props_expr, #key_expr)
        },
    }
}

fn expand_fragment<E: NodeExpander>(frag: &Fragment, expander: &mut E) -> TokenStream {
    match frag.children.as_slice() {
        [] => quote! {
            ::mires_react::__private::jsx_fragment_unkeyed(::mires_react::__private::obj0())
        },
        [single] => {
            let child_val = expand_child_node_val(single, expander);
            quote! {
                ::mires_react::__private::jsx_fragment_unkeyed(
                    ::mires_react::__private::obj1("children", #child_val)
                )
            }
        }
        many if many.len() <= MAX_INLINE_ARRAY_CHILDREN => {
            let arr = expand_inline_children_array(many, expander);
            quote! {
                ::mires_react::__private::jsxs_fragment_unkeyed(
                    ::mires_react::__private::obj1("children", #arr)
                )
            }
        }
        many => {
            let props_ident = Ident::new("__mires_props", Span::mixed_site());
            let child_exprs = many
                .iter()
                .map(|c| expand_child_into_react_node(c, expander));
            quote! {{
                let #props_ident = ::mires_react::__private::obj0();
                ::mires_react::__private::props_set_children_slice(
                    &#props_ident,
                    &[#(#child_exprs),*],
                );
                ::mires_react::__private::jsxs_fragment_unkeyed(#props_ident)
            }}
        }
    }
}

pub(crate) fn is_boundary_component(comp: &ComponentElement) -> bool {
    comp.path
        .segments
        .last()
        .is_some_and(|seg| seg.ident == "ErrorBoundary" || seg.ident == "Suspense")
}

pub(crate) fn expand_component_props<E: NodeExpander>(
    comp: &ComponentElement,
    expander: &mut E,
) -> TokenStream {
    expand_component_props_inner(comp, None, expander)
}

fn expand_component_props_inner<E: NodeExpander>(
    comp: &ComponentElement,
    custom_children: Option<TokenStream>,
    expander: &mut E,
) -> TokenStream {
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
                        let expr_tokens = expander.expand_expr(expr);
                        quote! { .#ident(#expr_tokens) }
                    }
                    AttrValue::BoolTrue(span) => quote_spanned! { *span => .#ident(true) },
                }
            }
            ComponentAttr::DataOrAria { js_name, value } => {
                let val_tokens = expand_html_attr_value(value, expander);
                quote! { .__mires_attr(#js_name, ::mires_react::__private::prop_val(#val_tokens)) }
            }
            ComponentAttr::Spread(expr) => {
                let expr_tokens = expander.expand_expr(expr);
                quote! { .__mires_spread(#expr_tokens) }
            }
        })
        .collect();

    let children_call = if let Some(ch_expr) = custom_children {
        quote! { .children(#ch_expr) }
    } else if is_boundary_component(comp) && !comp.children.is_empty() {
        let mut expand_expr = |expr: &Expr| expander.expand_expr(expr);
        let mut deferred = DeferredExpander(&mut expand_expr);
        expand_component_children(&comp.children, &mut deferred)
    } else {
        expand_component_children(&comp.children, expander)
    };

    let build_call = quote_spanned! { path.span() => .build() };
    quote! {
        #path::__mires_props_builder #turbofish()
            #(#prop_calls)*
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

pub(crate) fn is_closure_expr(mut expr: &Expr) -> bool {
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

pub(crate) fn expand_key_val<E: NodeExpander>(key: &KeyValue, expander: &mut E) -> TokenStream {
    match key {
        KeyValue::Lit(lit) => quote! { ::mires_react::__private::into_key(#lit) },
        KeyValue::Expr(expr) => {
            let expr_tokens = expander.expand_expr(expr);
            quote! { ::mires_react::__private::into_key(#expr_tokens) }
        }
    }
}

pub(crate) fn expand_children_to_react_node<E: NodeExpander>(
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

pub(crate) fn expand_rsx_for_default<E: NodeExpander>(
    rsx_for: &RsxFor,
    expander: &mut E,
) -> TokenStream {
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

#[cfg(test)]
mod tests {
    use super::*;

    fn expand_ok(src: &str) -> String {
        let tokens: TokenStream = src.parse().expect("test input lexes");
        let expanded = expand_rsx(tokens).expect("rsx! expands");
        // Every rsx! expansion must parse as a valid Rust expression.
        syn::parse2::<Expr>(expanded.clone()).expect("expansion is a valid Rust expression");
        let text = expanded.to_string();
        assert!(
            !text.contains("unsafe"),
            "rsx! expansion must never emit `unsafe`:\n{text}"
        );
        text
    }

    fn expand_err(src: &str) -> String {
        let tokens: TokenStream = src.parse().expect("test input lexes");
        expand_rsx(tokens)
            .expect_err("expected rsx! to fail")
            .to_string()
    }

    #[test]
    fn html_self_closing_and_boolean_and_keyword_and_hyphenated_attrs() {
        let out = expand_ok(
            r#"<input type="text" r#for="email" for="other" class="field" disabled
                data-testid="email-input" aria-label="Email" aria-checked={checked}
                tab_index={0} read_only auto_focus auto_complete="email"
                max_length={64} min_length={2} col_span={2} row_span={3}
                default_value="a" default_checked content_editable={false}
                cross_origin="anonymous" spell_check={true} no_validate
                auto_play plays_inline node_ref={input_ref} ref={other_ref}
                r#type="email" http-equiv="refresh" />"#,
        );
        // >12 props: first 12 packed in `obj12`, remaining assigned via `prop_set`.
        assert!(out.contains("obj12 ("), "{out}");
        assert!(out.contains("prop_set (& __mires_props"), "{out}");
        assert!(!out.contains("props_new"), "{out}");

        // First 12 entries live inside `obj12(...)`.
        for pair in [
            r#""type" , :: mires_react :: __private :: prop_val ("text")"#,
            r#""htmlFor" , :: mires_react :: __private :: prop_val ("email")"#,
            r#""htmlFor" , :: mires_react :: __private :: prop_val ("other")"#,
            r#""className" , :: mires_react :: __private :: prop_val ("field")"#,
            r#""disabled" , :: mires_react :: __private :: prop_val (true)"#,
            r#""data-testid" , :: mires_react :: __private :: prop_val ("email-input")"#,
            r#""aria-label" , :: mires_react :: __private :: prop_val ("Email")"#,
            r#""aria-checked" , :: mires_react :: __private :: prop_val (checked)"#,
            r#""tabIndex" , :: mires_react :: __private :: prop_val (0)"#,
            r#""readOnly" , :: mires_react :: __private :: prop_val (true)"#,
            r#""autoFocus" , :: mires_react :: __private :: prop_val (true)"#,
            r#""autoComplete" , :: mires_react :: __private :: prop_val ("email")"#,
        ] {
            assert!(out.contains(pair), "missing `{pair}` in:\n{out}");
        }

        // Remaining overflow entries use `prop_set(&__mires_props, k, prop_val(v))`.
        for (js_name, val) in [
            ("maxLength", "64"),
            ("minLength", "2"),
            ("colSpan", "2"),
            ("rowSpan", "3"),
            ("defaultValue", r#""a""#),
            ("defaultChecked", "true"),
            ("contentEditable", "false"),
            ("crossOrigin", r#""anonymous""#),
            ("spellCheck", "true"),
            ("noValidate", "true"),
            ("autoPlay", "true"),
            ("playsInline", "true"),
            ("ref", "input_ref"),
            ("ref", "other_ref"),
            ("type", r#""email""#),
            ("http-equiv", r#""refresh""#),
        ] {
            let needle = format!(
                r#"prop_set (& __mires_props , "{js_name}" , :: mires_react :: __private :: prop_val ({val}))"#
            );
            assert!(out.contains(&needle), "missing `{needle}` in:\n{out}");
        }

        assert!(
            out.contains(r#"jsx_tag_with_ref_unkeyed ("input" , __mires_props)"#),
            "{out}"
        );
        assert!(!out.contains("props_set_children"), "{out}");
    }

    #[test]
    fn html_event_handlers_map_snake_and_camel_to_typed_events() {
        let out = expand_ok(
            r#"<form
                on_click={h_click}
                on_double_click={h_dbl}
                on_mouse_down={h_md}
                on_mouse_up={h_mu}
                on_mouse_enter={h_me}
                on_mouse_leave={h_ml}
                on_mouse_move={h_mm}
                on_change={h_ch}
                on_input={h_in}
                on_submit={h_sub}
                on_key_down={h_kd}
                on_key_up={h_ku}
                on_key_press={h_kp}
                on_focus={h_f}
                on_blur={h_b}
                on_foo_bar={h_custom}
                onClick={h_camel_click}
                onScroll={h_scroll}
            />"#,
        );
        assert!(out.contains("obj12 ("), "{out}");
        for (ty, js, var) in [
            ("MouseEvent", "onClick", "h_click"),
            ("MouseEvent", "onDoubleClick", "h_dbl"),
            ("MouseEvent", "onMouseDown", "h_md"),
            ("MouseEvent", "onMouseUp", "h_mu"),
            ("MouseEvent", "onMouseEnter", "h_me"),
            ("MouseEvent", "onMouseLeave", "h_ml"),
            ("MouseEvent", "onMouseMove", "h_mm"),
            ("ChangeEvent", "onChange", "h_ch"),
            ("ChangeEvent", "onInput", "h_in"),
            ("FormEvent", "onSubmit", "h_sub"),
            ("KeyboardEvent", "onKeyDown", "h_kd"),
            ("KeyboardEvent", "onKeyUp", "h_ku"),
            ("KeyboardEvent", "onKeyPress", "h_kp"),
            ("FocusEvent", "onFocus", "h_f"),
            ("FocusEvent", "onBlur", "h_b"),
            ("SyntheticEvent", "onFooBar", "h_custom"),
            ("MouseEvent", "onClick", "h_camel_click"),
            ("SyntheticEvent", "onScroll", "h_scroll"),
        ] {
            let needle = format!(
                r#""{js}" , :: mires_react :: __private :: event_val :: < :: mires_react :: __private :: {ty} , _ > ({var})"#
            );
            assert!(out.contains(&needle), "missing `{needle}` in:\n{out}");
        }
    }

    #[test]
    fn html_static_child_count_dispatches_jsx_vs_jsxs_and_extracts_key() {
        let zero = expand_ok(r#"<div key="k0"></div>"#);
        assert!(zero.contains("jsx_tag_keyed"), "{zero}");
        assert!(!zero.contains("jsxs_tag"), "{zero}");
        assert!(zero.contains("obj0 ()"), "{zero}");
        assert!(!zero.contains("Option ::"), "{zero}");
        assert!(
            !zero.contains(r#""key""#),
            "key must not be put in props:\n{zero}"
        );
        assert!(
            zero.contains(r#":: mires_react :: __private :: into_key ("k0")"#),
            "{zero}"
        );

        let one = expand_ok(r#"<li key={item.id}>"hello"</li>"#);
        assert!(one.contains("jsx_tag_keyed"), "{one}");
        assert!(!one.contains("jsxs_tag"), "{one}");
        assert!(
            one.contains(
                r#"obj1 ("children" , :: mires_react :: __private :: node_val ("hello"))"#
            ),
            "{one}"
        );
        assert!(
            one.contains(":: mires_react :: __private :: into_key (item . id)"),
            "{one}"
        );

        let two = expand_ok(r#"<div><span>"a"</span>{count}</div>"#);
        assert!(two.contains("jsxs_tag_unkeyed"), "{two}");
        assert!(
            two.contains("obj1 (\"children\" , :: mires_react :: __private :: arr2 ("),
            "{two}"
        );
        assert!(!two.contains("props_set_children_slice"), "{two}");

        // >16 static children fall back cleanly to `props_set_children_slice`.
        let seventeen = expand_ok(
            r#"<ul>
                <li>"1"</li><li>"2"</li><li>"3"</li><li>"4"</li><li>"5"</li>
                <li>"6"</li><li>"7"</li><li>"8"</li><li>"9"</li><li>"10"</li>
                <li>"11"</li><li>"12"</li><li>"13"</li><li>"14"</li><li>"15"</li>
                <li>"16"</li><li>"17"</li>
            </ul>"#,
        );
        assert!(seventeen.contains("jsxs_tag_unkeyed"), "{seventeen}");
        assert!(
            seventeen.contains("props_set_children_slice"),
            "{seventeen}"
        );
    }

    #[test]
    fn svg_and_keyword_tags_and_block_expr_children() {
        let svg =
            expand_ok(r##"<svg viewBox="0 0 24 24"><path d="M0 0" /><use href="#icon" /></svg>"##);
        assert!(svg.contains(r#"jsx_tag_unkeyed ("path""#), "{svg}");
        assert!(svg.contains(r#"jsx_tag_unkeyed ("use""#), "{svg}");
        assert!(svg.contains(r#"jsxs_tag_unkeyed ("svg""#), "{svg}");
        assert!(
            svg.contains(r#"obj2 ("viewBox" , :: mires_react :: __private :: prop_val ("0 0 24 24") , "children" , :: mires_react :: __private :: arr2"#),
            "{svg}"
        );

        let block_child = expand_ok(r#"<div>{ let x = 1; x + 2 }</div>"#);
        assert!(block_child.contains("let x = 1 ; x + 2"), "{block_child}");
    }

    #[test]
    fn fragments_support_zero_one_and_many_children_including_compact_tokens() {
        let empty = expand_ok("<> </>");
        assert!(
            empty.contains("jsx_fragment_unkeyed (:: mires_react :: __private :: obj0 ())"),
            "{empty}"
        );
        assert!(!empty.contains("jsxs_fragment"), "{empty}");

        let compact_empty = expand_ok("<></>");
        assert!(
            compact_empty.contains("jsx_fragment_unkeyed"),
            "{compact_empty}"
        );

        let one = expand_ok(r#"<>{"only"}</>"#);
        assert!(one.contains("jsx_fragment_unkeyed"), "{one}");
        assert!(
            one.contains(r#"obj1 ("children" , :: mires_react :: __private :: node_val ("only"))"#),
            "{one}"
        );

        let many = expand_ok(r#"<><h1 class="t">"Hi"</h1><p>{body}</p></>"#);
        assert!(many.contains("jsxs_fragment_unkeyed"), "{many}");
        assert!(many.contains("arr2 ("), "{many}");
        assert!(!many.contains("props_set_children_slice"), "{many}");

        // >16 fragment children fall back to `props_set_children_slice`.
        let many_overflow = expand_ok(
            r#"<>
                <span>"1"</span><span>"2"</span><span>"3"</span><span>"4"</span>
                <span>"5"</span><span>"6"</span><span>"7"</span><span>"8"</span>
                <span>"9"</span><span>"10"</span><span>"11"</span><span>"12"</span>
                <span>"13"</span><span>"14"</span><span>"15"</span><span>"16"</span>
                <span>"17"</span>
            </>"#,
        );
        assert!(
            many_overflow.contains("jsxs_fragment_unkeyed"),
            "{many_overflow}"
        );
        assert!(
            many_overflow.contains("props_set_children_slice"),
            "{many_overflow}"
        );
    }

    #[test]
    fn custom_components_support_paths_props_keys_and_children() {
        let self_closing =
            expand_ok(r#"<ui::TodoRow key={item.id} title="Buy milk" done on_toggle={cb} />"#);
        assert!(
            self_closing.contains("ui :: TodoRow :: __mires_render_keyed"),
            "{self_closing}"
        );
        assert!(
            self_closing.contains("ui :: TodoRow :: __mires_props_builder ()"),
            "{self_closing}"
        );
        assert!(
            self_closing.contains(r#". __mires_lit_title ("Buy milk")"#),
            "{self_closing}"
        );
        assert!(self_closing.contains(". done (true)"), "{self_closing}");
        assert!(self_closing.contains(". on_toggle (cb)"), "{self_closing}");
        assert!(self_closing.contains(". build ()"), "{self_closing}");
        assert!(
            self_closing.contains("into_key (item . id)"),
            "{self_closing}"
        );
        assert!(!self_closing.contains("Option ::"), "{self_closing}");

        let one_child = expand_ok(r#"<crate::Card title="Hi"><p>{"Body"}</p></crate::Card>"#);
        assert!(
            one_child.contains("crate :: Card :: __mires_render_unkeyed"),
            "{one_child}"
        );
        assert!(
            one_child.contains(". children (:: mires_react :: __private :: into_react_node"),
            "{one_child}"
        );
        assert!(!one_child.contains("children_from_slice"), "{one_child}");

        let multi_child = expand_ok(r#"<Card title="Hi"><p>"A"</p><p>"B"</p></Card>"#);
        assert!(
            multi_child.contains(
                ". children (:: mires_react :: __private :: ReactNode :: from_value (:: mires_react :: __private :: arr2 ("
            ),
            "{multi_child}"
        );
        assert!(
            !multi_child.contains("children_from_slice"),
            "{multi_child}"
        );

        // >16 component children fall back cleanly to `children_from_slice`.
        let overflow_child = expand_ok(
            r#"<Card title="Many">
                <p>"1"</p><p>"2"</p><p>"3"</p><p>"4"</p>
                <p>"5"</p><p>"6"</p><p>"7"</p><p>"8"</p>
                <p>"9"</p><p>"10"</p><p>"11"</p><p>"12"</p>
                <p>"13"</p><p>"14"</p><p>"15"</p><p>"16"</p>
                <p>"17"</p>
            </Card>"#,
        );
        assert!(
            overflow_child.contains("children_from_slice"),
            "{overflow_child}"
        );

        // Verify all Rust path prefixes and raw ident prop names.
        for path in ["super::Header", "self::Badge", "::ext::Modal"] {
            let src = format!(r#"<{path} r#type="primary" />"#);
            let out = expand_ok(&src);
            assert!(out.contains("__mires_lit_type (\"primary\")"), "{out}");
        }
    }

    #[test]
    fn non_event_on_attrs_closures_custom_html_tags_and_keywords() {
        let out = expand_ok(
            r#"<my-widget once open on-custom="x" in="a" as="b" loop match={m} html_for="f">
                <button on_click={move |e| { e.prevent_default(); }}>"Go"</button>
            </my-widget>"#,
        );
        assert!(out.contains("obj9 ("), "{out}");
        for pair in [
            r#""once" , :: mires_react :: __private :: prop_val (true)"#,
            r#""open" , :: mires_react :: __private :: prop_val (true)"#,
            r#""on-custom" , :: mires_react :: __private :: prop_val ("x")"#,
            r#""in" , :: mires_react :: __private :: prop_val ("a")"#,
            r#""as" , :: mires_react :: __private :: prop_val ("b")"#,
            r#""loop" , :: mires_react :: __private :: prop_val (true)"#,
            r#""match" , :: mires_react :: __private :: prop_val (m)"#,
            r#""htmlFor" , :: mires_react :: __private :: prop_val ("f")"#,
        ] {
            assert!(out.contains(pair), "missing `{pair}` in:\n{out}");
        }
        assert!(
            out.contains(r#""onClick" , :: mires_react :: __private :: event_closure_val :: < :: mires_react :: __private :: MouseEvent , _ > (move | e | { e . prevent_default () ; })"#),
            "{out}"
        );
        assert!(out.contains(r#"jsx_tag_unkeyed ("my-widget""#), "{out}");

        // Compact no-whitespace self-closing tags and nested rsx! inside braced expressions.
        let compact = expand_ok(
            r#"<div><span/><Counter/>{items.iter().map(|i| rsx!(<li key={i.id}>{i.name.clone()}</li>)).collect::<Vec<_>>()}</div>"#,
        );
        assert!(compact.contains(r#"jsx_tag_unkeyed ("span""#), "{compact}");
        assert!(
            compact.contains("Counter :: __mires_render_unkeyed"),
            "{compact}"
        );
        assert!(compact.contains(r#"jsxs_tag_unkeyed ("div""#), "{compact}");
        assert!(compact.contains("arr3 ("), "{compact}");
    }

    #[test]
    fn rsx_rejects_invalid_syntax_with_clear_errors() {
        assert!(expand_err("").contains("expects a root"));
        assert!(expand_err("<div></div><span></span>").contains("single root node"));
        assert!(expand_err("<div></span>")
            .contains("mismatched closing tag `</span>`; expected `</div>`"));
        assert!(expand_err("<crate::Card></Card>")
            .contains("mismatched closing tag `</Card>`; expected `</crate::Card>`"));
        assert!(expand_err("<div>").contains("unclosed `<div>`; expected `</div>`"));
        assert!(expand_err(r#"<div class="a""#).contains("unclosed opening tag `<div>`"));
        assert!(expand_err("<>").contains("unclosed fragment `<>`; expected `</>`"));
        assert!(
            expand_err("<></div>").contains("mismatched closing tag `</div>` for fragment `<>`")
        );
        assert!(expand_err("<div></>").contains("unexpected fragment closing tag `</>`"));
        assert!(expand_err(r#"<div key="a" key="b" />"#).contains("duplicate `key`"));
        assert!(expand_err(r#"<Counter key="a" key="b" />"#).contains("duplicate `key`"));
        assert!(expand_err("<div key />").contains("`key` attribute requires a value"));
        assert!(expand_err("<div ref />").contains("`ref` attribute requires a value"));
        assert!(expand_err("<div node_ref />").contains("`node_ref` attribute requires a value"));
        assert!(
            expand_err("<div on_click />").contains("event handler `on_click` requires a value")
        );
        assert!(expand_err(r#"<div on_click="nope" />"#).contains("not a string literal"));
        assert!(expand_err("<div id=123 />").contains("expected a string literal"));
        assert!(expand_err("<div>bare text</div>").contains("unexpected token in `rsx!` children"));
        assert!(expand_err("<ui::button />").contains("must end with an uppercase identifier"));
        assert!(expand_err(r#"<Counter foo-bar="1" />"#).contains("cannot contain `-`"));
        assert!(expand_err(r#"<Counter data-id="1" data-id="2" />"#)
            .contains("duplicate prop `data-id`"));
        assert!(expand_err(r#"<Counter type="x" />"#).contains("use `r#type`"));
        assert!(expand_err("<Counter a={1} a={2} />").contains("duplicate prop `a`"));
        assert!(expand_err(r#"<Card children={x}><p>"hi"</p></Card>"#)
            .contains("cannot specify both `children` prop and child elements"));
        assert!(expand_err(r#"<div children={x}><p>"hi"</p></div>"#)
            .contains("cannot specify both a `children` attribute and child nodes"));
        assert!(expand_err("<div>{}</div>").contains("expected a Rust expression inside `{ ... }`"));
        assert!(expand_err("<div {extra} />").contains("expected `{...expr}` spread attribute"));
        assert!(expand_err("<div {...} />").contains("expected a Rust expression after `...`"));
    }

    #[test]
    fn style_spread_and_inline_if_for_expand_cleanly() {
        let styled = expand_ok(r#"<div style={my_style} class="card">"ok"</div>"#);
        assert!(styled.contains("style_val (my_style)"), "{styled}");
        assert!(
            styled.contains(r#""className" , :: mires_react :: __private :: prop_val ("card")"#),
            "{styled}"
        );

        let spread_html = expand_ok(r#"<button class="base" {...extra} disabled>"Go"</button>"#);
        assert!(
            spread_html.contains("props_assign (& __mires_props , extra)"),
            "{spread_html}"
        );
        assert!(
            spread_html.contains(r#"prop_set (& __mires_props , "className""#),
            "{spread_html}"
        );
        assert!(
            spread_html.contains(r#"prop_set (& __mires_props , "disabled""#),
            "{spread_html}"
        );

        let spread_comp =
            expand_ok(r#"<MuiButton variant="contained" {...extra}>"Go"</MuiButton>"#);
        assert!(
            spread_comp.contains(". __mires_spread (extra)"),
            "{spread_comp}"
        );

        let control_flow = expand_ok(
            r#"<ul>
                if show_title {
                    <li>"Title"</li>
                } else if show_alt {
                    <li>"Alt"</li>
                } else {
                    <li>"None"</li>
                }
                if let Some(note) = opt_note {
                    <li>{note}</li>
                }
                for item in items.iter() {
                    <li key={item.id}>{item.name.as_str()}</li>
                }
            </ul>"#,
        );
        assert!(control_flow.contains("if show_title"), "{control_flow}");
        assert!(control_flow.contains("else if show_alt"), "{control_flow}");
        assert!(
            control_flow.contains("if let Some (note) = opt_note"),
            "{control_flow}"
        );
        assert!(
            control_flow.contains("for item in items . iter ()"),
            "{control_flow}"
        );
    }

    #[test]
    fn multi_child_component_uses_many_render_path_for_jsxs() {
        let single_child = expand_ok(r#"<Dialog><span>"Only one"</span></Dialog>"#);
        assert!(
            single_child.contains("__mires_render_unkeyed"),
            "{single_child}"
        );
        assert!(
            !single_child.contains("__mires_render_many_unkeyed"),
            "{single_child}"
        );

        let many_unkeyed = expand_ok(r#"<Dialog><span>"One"</span><span>"Two"</span></Dialog>"#);
        assert!(
            many_unkeyed.contains("__mires_render_many_unkeyed"),
            "{many_unkeyed}"
        );

        let many_keyed =
            expand_ok(r#"<Dialog key="dlg"><span>"One"</span><span>"Two"</span></Dialog>"#);
        assert!(
            many_keyed.contains("__mires_render_many_keyed"),
            "{many_keyed}"
        );
    }

    #[test]
    fn component_turbofish_data_aria_match_and_text_interpolation() {
        let generic = expand_ok(
            r#"<ui::Table::<Row, 4> items={rows} data-testid="tbl" aria-label={lbl} aria-busy />"#,
        );
        assert!(
            generic.contains("ui :: Table :: __mires_props_builder :: < Row , 4 > ()"),
            "{generic}"
        );
        assert!(
            generic.contains(r#". __mires_attr ("data-testid" , :: mires_react :: __private :: prop_val ("tbl"))"#),
            "{generic}"
        );
        assert!(
            generic.contains(
                r#". __mires_attr ("aria-label" , :: mires_react :: __private :: prop_val (lbl))"#
            ),
            "{generic}"
        );
        assert!(
            generic.contains(
                r#". __mires_attr ("aria-busy" , :: mires_react :: __private :: prop_val (true))"#
            ),
            "{generic}"
        );

        let matched = expand_ok(
            r#"<div>
                match status {
                    Status::Loading => { <span>"Loading"</span> }
                    Status::Ready(msg) if !msg.is_empty() => <p>{msg}</p>,
                    Status::Empty | Status::Ready(_) => "None",
                }
            </div>"#,
        );
        assert!(matched.contains("match status"), "{matched}");
        assert!(matched.contains("if ! msg . is_empty ()"), "{matched}");
        assert!(
            matched.contains("Status :: Empty | Status :: Ready (_)"),
            "{matched}"
        );

        let interp = expand_ok(r#"<p>"Count: {count} ({user.name}) — literal {{ok}}"</p>"#);
        assert!(interp.contains(r#"text_static ("Count: ")"#), "{interp}");
        assert!(interp.contains("text_part_js (& (count))"), "{interp}");
        assert!(
            interp.contains("text_part_js (& (user . name))"),
            "{interp}"
        );
        assert!(
            interp.contains(r#"text_static (") — literal {ok}")"#),
            "{interp}"
        );
        assert!(interp.contains("text_add"), "{interp}");

        // Escaped braces with no expressions collapse to a pure static literal.
        let escaped_only = expand_ok(r#"<p>"Literal {{braces}}"</p>"#);
        assert!(
            escaped_only.contains(r#"node_val ("Literal {braces}")"#),
            "{escaped_only}"
        );
        assert!(!escaped_only.contains("text_add"), "{escaped_only}");

        // Invalid interpolation syntax produces clear compile errors.
        assert!(expand_err(r#"<p>"Unclosed {count"</p>"#).contains("unclosed `{`"));
        assert!(expand_err(r#"<p>"Stray }"</p>"#).contains("unmatched `}`"));
        assert!(expand_err(r#"<p>"Empty {}"</p>"#).contains("empty `{}`"));
        assert!(expand_err(r#"<p>"Bad {1 + }"</p>"#).contains("invalid Rust expression"));
    }
}
