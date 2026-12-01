//! Implementation of the `rsx!` procedural macro for `mires-react`.

use std::collections::HashSet;

use proc_macro2::{Span, TokenStream};
use quote::{format_ident, quote, quote_spanned};
use syn::ext::IdentExt as _;
use syn::parse::{Parse, ParseStream};
use syn::spanned::Spanned;
use syn::{Expr, ExprBlock, Ident, LitStr, Path, PathSegment, Token};

/// Expands an `rsx!(...)` invocation into `::mires_react::__private::*` builder/JSX calls.
pub(crate) fn expand_rsx(input: TokenStream) -> syn::Result<TokenStream> {
    if input.is_empty() {
        return Err(syn::Error::new(
            Span::call_site(),
            "`rsx!` expects a root HTML element, custom component, or fragment `<>...</>`",
        ));
    }
    let root: RsxRoot = syn::parse2(input)?;
    Ok(expand_node(&root.node))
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
enum RsxNode {
    Html(HtmlElement),
    Component(ComponentElement),
    Fragment(Fragment),
}

struct HtmlElement {
    tag: String,
    attrs: Vec<HtmlAttr>,
    key: Option<KeyValue>,
    children: Vec<RsxChild>,
}

struct ComponentElement {
    path: Path,
    props: Vec<ComponentProp>,
    key: Option<KeyValue>,
    children: Vec<RsxChild>,
}

struct Fragment {
    children: Vec<RsxChild>,
}

enum RsxChild {
    Node(RsxNode),
    Expr(Expr),
    Text(LitStr),
}

enum KeyValue {
    Lit(LitStr),
    Expr(Expr),
}

enum AttrValue {
    Lit(LitStr),
    Expr(Expr),
    BoolTrue(Span),
}

enum HtmlAttr {
    Prop {
        js_name: String,
        value: AttrValue,
    },
    Event {
        js_name: String,
        event_ty: Ident,
        handler: Expr,
    },
}

struct ComponentProp {
    ident: Ident,
    value: AttrValue,
}

/// Parsed tag header distinguishing HTML tags from custom Rust components.
enum TagHead {
    Html {
        name: String,
        span: Span,
    },
    Component {
        path: Path,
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

enum OpenTagRef<'a> {
    Html {
        name: &'a str,
        span: Span,
    },
    Component {
        path: &'a Path,
        display: &'a str,
        span: Span,
    },
}

impl OpenTagRef<'_> {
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

fn strip_raw_ident(ident: &Ident) -> String {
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
        TagHead::Html { name, span } => parse_html_element(input, name, span),
        TagHead::Component {
            path,
            display,
            span,
        } => parse_component_element(input, path, display, span),
    }
}

/// Parses either a Rust component path (`Counter`, `ui::TodoRow`, `crate::Card`, `::foo::Bar`)
/// or an HTML tag name (`div`, `svg`, `linearGradient`, `use`, `my-widget`).
fn parse_tag_head(input: ParseStream<'_>, validate_component_case: bool) -> syn::Result<TagHead> {
    let leading_colon: Option<Token![::]> = input.parse()?;
    let first = Ident::parse_any(input)?;
    let start_span = leading_colon
        .as_ref()
        .map_or_else(|| first.span(), Spanned::span);

    if leading_colon.is_some() || input.peek(Token![::]) {
        let mut segments = syn::punctuated::Punctuated::new();
        segments.push_value(PathSegment::from(first));
        while input.peek(Token![::]) {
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
        return Ok(TagHead::Component {
            span: path.span(),
            path,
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
        let path = Path::from(first);
        let display = format_path_display(&path);
        return Ok(TagHead::Component {
            span: start_span,
            path,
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

fn parse_html_element(
    input: ParseStream<'_>,
    tag: String,
    open_span: Span,
) -> syn::Result<RsxNode> {
    let mut attrs = Vec::new();
    let mut key: Option<KeyValue> = None;
    let mut has_children_attr: Option<Span> = None;

    let end = loop {
        if input.is_empty() {
            return Err(syn::Error::new(
                open_span,
                format!("unclosed opening tag `<{tag}>`; expected `>` or `/>`"),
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
        TagEnd::Open => parse_element_children(
            input,
            &OpenTagRef::Html {
                name: &tag,
                span: open_span,
            },
        )?,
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

    if let Some((js_event_name, event_ty)) = parse_event_attr(raw_name) {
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
            event_ty,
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

fn parse_component_element(
    input: ParseStream<'_>,
    path: Path,
    display: String,
    open_span: Span,
) -> syn::Result<RsxNode> {
    let mut props = Vec::new();
    let mut seen_props = HashSet::new();
    let mut key: Option<KeyValue> = None;
    let mut has_children_prop: Option<Span> = None;

    let end = loop {
        if input.is_empty() {
            return Err(syn::Error::new(
                open_span,
                format!("unclosed component tag `<{display}>`; expected `>` or `/>`"),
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

        let prop_ident = parse_component_prop_ident(input)?;
        let prop_span = prop_ident.span();
        let value = parse_attr_value(input, prop_span)?;

        if prop_ident == "key" {
            if key.is_some() {
                return Err(syn::Error::new(
                    prop_span,
                    format!("duplicate `key` attribute on `<{display}>`"),
                ));
            }
            key = Some(attr_value_to_key(value, prop_span)?);
            continue;
        }

        let prop_name = prop_ident.to_string();
        if !seen_props.insert(prop_name.clone()) {
            return Err(syn::Error::new(
                prop_span,
                format!("duplicate prop `{prop_name}` on `<{display}>`"),
            ));
        }
        if prop_ident == "children" {
            has_children_prop = Some(prop_span);
        }
        props.push(ComponentProp {
            ident: prop_ident,
            value,
        });
    };

    let children = match end {
        TagEnd::SelfClosing => Vec::new(),
        TagEnd::Open => parse_element_children(
            input,
            &OpenTagRef::Component {
                path: &path,
                display: &display,
                span: open_span,
            },
        )?,
    };

    if let (Some(prop_span), false) = (has_children_prop, children.is_empty()) {
        return Err(syn::Error::new(
            prop_span,
            format!("cannot specify both `children` prop and child elements on `<{display}>`"),
        ));
    }

    Ok(RsxNode::Component(ComponentElement {
        path,
        props,
        key,
        children,
    }))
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

fn parse_component_prop_ident(input: ParseStream<'_>) -> syn::Result<Ident> {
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
        let hyphen: Token![-] = input.parse()?;
        return Err(syn::Error::new(
            hyphen.span(),
            format!(
                "custom component prop `{ident}-...` cannot contain `-`; \
                 component prop names must be valid Rust identifiers"
            ),
        ));
    }
    Ok(ident)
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

fn parse_element_children(
    input: ParseStream<'_>,
    open: &OpenTagRef<'_>,
) -> syn::Result<Vec<RsxChild>> {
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

fn validate_closing_tag(open: &OpenTagRef<'_>, close: &TagHead) -> syn::Result<()> {
    let matched = match (open, close) {
        (OpenTagRef::Html { name: a, .. }, TagHead::Html { name: b, .. }) => *a == b,
        (OpenTagRef::Component { path: a, .. }, TagHead::Component { path: b, .. }) => {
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
    if input.peek(syn::token::Brace) {
        return Ok(RsxChild::Expr(parse_braced_expr(input)?));
    }
    if input.peek(LitStr) {
        let lit: LitStr = input.parse()?;
        return Ok(RsxChild::Text(lit));
    }
    Err(syn::Error::new(
        input.span(),
        "unexpected token in `rsx!` children; expected a child element, fragment `<>...</>`, \
         string literal `\"...\"`, or braced Rust expression `{ ... }`",
    ))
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
/// `(js_event_name, event_type_ident)`.
fn parse_event_attr(name: &str) -> Option<(String, Ident)> {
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
    let event_ty = event_type_ident(&js_name);
    Some((js_name, event_ty))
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

fn event_type_ident(js_event_name: &str) -> Ident {
    let ty_name = match js_event_name {
        "onClick" | "onDoubleClick" | "onMouseDown" | "onMouseUp" | "onMouseEnter"
        | "onMouseLeave" | "onMouseMove" => "MouseEvent",
        "onChange" | "onInput" => "ChangeEvent",
        "onSubmit" => "FormEvent",
        "onKeyDown" | "onKeyUp" | "onKeyPress" => "KeyboardEvent",
        "onFocus" | "onBlur" => "FocusEvent",
        _ => "SyntheticEvent",
    };
    format_ident!("{ty_name}")
}

fn expand_node(node: &RsxNode) -> TokenStream {
    match node {
        RsxNode::Html(el) => expand_html(el),
        RsxNode::Component(comp) => expand_component(comp),
        RsxNode::Fragment(frag) => expand_fragment(frag),
    }
}

fn expand_html(el: &HtmlElement) -> TokenStream {
    let props_ident = Ident::new("__mires_props", Span::mixed_site());
    let tag = &el.tag;
    let attr_stmts = el.attrs.iter().map(|attr| match attr {
        HtmlAttr::Prop { js_name, value } => {
            let val_tokens = expand_html_attr_value(value);
            quote! {
                ::mires_react::__private::props_set(&#props_ident, #js_name, #val_tokens);
            }
        }
        HtmlAttr::Event {
            js_name,
            event_ty,
            handler,
        } => {
            let setter = if is_closure_expr(handler) {
                quote! { ::mires_react::__private::props_set_event_closure }
            } else {
                quote! { ::mires_react::__private::props_set_event }
            };
            quote! {
                #setter::<::mires_react::__private::#event_ty, _>(
                    &#props_ident, #js_name, #handler
                );
            }
        }
    });

    let children_stmt = expand_props_children_stmt(&props_ident, &el.children);
    let key_tokens = expand_key(el.key.as_ref());
    let jsx_fn = if el.children.len() >= 2 {
        quote! { ::mires_react::__private::jsxs_tag }
    } else {
        quote! { ::mires_react::__private::jsx_tag }
    };

    quote! {{
        let #props_ident = ::mires_react::__private::props_new();
        #(#attr_stmts)*
        #children_stmt
        #jsx_fn(#tag, #props_ident, #key_tokens)
    }}
}

fn expand_fragment(frag: &Fragment) -> TokenStream {
    let props_ident = Ident::new("__mires_props", Span::mixed_site());
    let children_stmt = expand_props_children_stmt(&props_ident, &frag.children);
    let jsx_fn = if frag.children.len() >= 2 {
        quote! { ::mires_react::__private::jsxs_fragment }
    } else {
        quote! { ::mires_react::__private::jsx_fragment }
    };

    quote! {{
        let #props_ident = ::mires_react::__private::props_new();
        #children_stmt
        #jsx_fn(#props_ident, ::core::option::Option::None)
    }}
}

fn expand_component(comp: &ComponentElement) -> TokenStream {
    let path = &comp.path;
    let prop_calls = comp.props.iter().map(|prop| {
        let ident = &prop.ident;
        match &prop.value {
            AttrValue::Lit(lit) => {
                let raw = strip_raw_ident(ident);
                let lit_setter = format_ident!("__mires_lit_{raw}", span = ident.span());
                quote_spanned! { lit.span() => .#lit_setter(#lit) }
            }
            AttrValue::Expr(expr) => quote! { .#ident(#expr) },
            AttrValue::BoolTrue(span) => quote_spanned! { *span => .#ident(true) },
        }
    });

    let children_call = match comp.children.as_slice() {
        [] => quote! {},
        [single] => {
            let child_expr = expand_child_into_react_node(single);
            quote! { .children(#child_expr) }
        }
        many => {
            let child_exprs = many.iter().map(expand_child_into_react_node);
            quote! {
                .children(::mires_react::__private::children_from_slice(&[#(#child_exprs),*]))
            }
        }
    };

    let key_tokens = expand_key(comp.key.as_ref());

    quote! {
        #path::__mires_render(
            #path::__mires_props_builder()
                #(#prop_calls)*
                #children_call
                .build(),
            #key_tokens,
        )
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

fn expand_html_attr_value(value: &AttrValue) -> TokenStream {
    match value {
        AttrValue::Lit(lit) => quote! { #lit },
        AttrValue::Expr(expr) => quote! { #expr },
        AttrValue::BoolTrue(span) => quote_spanned! { *span => true },
    }
}

fn expand_key(key: Option<&KeyValue>) -> TokenStream {
    match key {
        None => quote! { ::core::option::Option::None },
        Some(KeyValue::Lit(lit)) => {
            quote! { ::core::option::Option::Some(::mires_react::__private::into_key(#lit)) }
        }
        Some(KeyValue::Expr(expr)) => {
            quote! { ::core::option::Option::Some(::mires_react::__private::into_key(#expr)) }
        }
    }
}

fn expand_props_children_stmt(props_ident: &Ident, children: &[RsxChild]) -> TokenStream {
    match children {
        [] => quote! {},
        [single] => {
            let child_expr = expand_child_into_react_node(single);
            quote! {
                ::mires_react::__private::props_set_children(&#props_ident, #child_expr);
            }
        }
        many => {
            let child_exprs = many.iter().map(expand_child_into_react_node);
            quote! {
                ::mires_react::__private::props_set_children_slice(
                    &#props_ident,
                    &[#(#child_exprs),*],
                );
            }
        }
    }
}

fn expand_child_into_react_node(child: &RsxChild) -> TokenStream {
    match child {
        RsxChild::Node(node) => {
            let node_tokens = expand_node(node);
            quote! { ::mires_react::__private::into_react_node(#node_tokens) }
        }
        RsxChild::Expr(expr) => {
            quote! { ::mires_react::__private::into_react_node(#expr) }
        }
        RsxChild::Text(lit) => {
            quote! { ::mires_react::__private::into_react_node(#lit) }
        }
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
        assert!(
            out.contains(r#"props_set (& __mires_props , "type" , "text")"#),
            "{out}"
        );
        assert!(
            out.contains(r#"props_set (& __mires_props , "htmlFor" , "email")"#),
            "{out}"
        );
        assert!(
            out.contains(r#"props_set (& __mires_props , "htmlFor" , "other")"#),
            "{out}"
        );
        assert!(
            out.contains(r#"props_set (& __mires_props , "className" , "field")"#),
            "{out}"
        );
        assert!(
            out.contains(r#"props_set (& __mires_props , "disabled" , true)"#),
            "{out}"
        );
        assert!(
            out.contains(r#"props_set (& __mires_props , "data-testid" , "email-input")"#),
            "{out}"
        );
        assert!(
            out.contains(r#"props_set (& __mires_props , "aria-label" , "Email")"#),
            "{out}"
        );
        assert!(
            out.contains(r#"props_set (& __mires_props , "aria-checked" , checked)"#),
            "{out}"
        );
        assert!(
            out.contains(r#"props_set (& __mires_props , "tabIndex" , 0)"#),
            "{out}"
        );
        assert!(
            out.contains(r#"props_set (& __mires_props , "readOnly" , true)"#),
            "{out}"
        );
        assert!(
            out.contains(r#"props_set (& __mires_props , "autoFocus" , true)"#),
            "{out}"
        );
        assert!(
            out.contains(r#"props_set (& __mires_props , "autoComplete" , "email")"#),
            "{out}"
        );
        assert!(
            out.contains(r#"props_set (& __mires_props , "maxLength" , 64)"#),
            "{out}"
        );
        assert!(
            out.contains(r#"props_set (& __mires_props , "minLength" , 2)"#),
            "{out}"
        );
        assert!(
            out.contains(r#"props_set (& __mires_props , "colSpan" , 2)"#),
            "{out}"
        );
        assert!(
            out.contains(r#"props_set (& __mires_props , "rowSpan" , 3)"#),
            "{out}"
        );
        assert!(
            out.contains(r#"props_set (& __mires_props , "defaultValue" , "a")"#),
            "{out}"
        );
        assert!(
            out.contains(r#"props_set (& __mires_props , "defaultChecked" , true)"#),
            "{out}"
        );
        assert!(
            out.contains(r#"props_set (& __mires_props , "contentEditable" , false)"#),
            "{out}"
        );
        assert!(
            out.contains(r#"props_set (& __mires_props , "crossOrigin" , "anonymous")"#),
            "{out}"
        );
        assert!(
            out.contains(r#"props_set (& __mires_props , "spellCheck" , true)"#),
            "{out}"
        );
        assert!(
            out.contains(r#"props_set (& __mires_props , "noValidate" , true)"#),
            "{out}"
        );
        assert!(
            out.contains(r#"props_set (& __mires_props , "autoPlay" , true)"#),
            "{out}"
        );
        assert!(
            out.contains(r#"props_set (& __mires_props , "playsInline" , true)"#),
            "{out}"
        );
        assert!(
            out.contains(r#"props_set (& __mires_props , "ref" , input_ref)"#),
            "{out}"
        );
        assert!(
            out.contains(r#"props_set (& __mires_props , "ref" , other_ref)"#),
            "{out}"
        );
        assert!(
            out.contains(r#"props_set (& __mires_props , "type" , "email")"#),
            "{out}"
        );
        assert!(
            out.contains(r#"props_set (& __mires_props , "http-equiv" , "refresh")"#),
            "{out}"
        );
        assert!(
            out.contains(
                r#"jsx_tag ("input" , __mires_props , :: core :: option :: Option :: None)"#
            ),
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
                r#"props_set_event :: < :: mires_react :: __private :: {ty} , _ > (& __mires_props , "{js}" , {var})"#
            );
            assert!(out.contains(&needle), "missing `{needle}` in:\n{out}");
        }
    }

    #[test]
    fn html_static_child_count_dispatches_jsx_vs_jsxs_and_extracts_key() {
        let zero = expand_ok(r#"<div key="k0"></div>"#);
        assert!(zero.contains("jsx_tag"), "{zero}");
        assert!(!zero.contains("jsxs_tag"), "{zero}");
        assert!(!zero.contains("props_set_children"), "{zero}");
        assert!(
            !zero.contains(r#""key""#),
            "key must not be put in props:\n{zero}"
        );
        assert!(
            zero.contains(r#"Option :: Some (:: mires_react :: __private :: into_key ("k0"))"#),
            "{zero}"
        );

        let one = expand_ok(r#"<li key={item.id}>"hello"</li>"#);
        assert!(one.contains("jsx_tag"), "{one}");
        assert!(!one.contains("jsxs_tag"), "{one}");
        assert!(
            one.contains(r#"props_set_children (& __mires_props , :: mires_react :: __private :: into_react_node ("hello"))"#),
            "{one}"
        );
        assert!(
            one.contains("Option :: Some (:: mires_react :: __private :: into_key (item . id))"),
            "{one}"
        );

        let two = expand_ok(r#"<div><span>"a"</span>{count}</div>"#);
        assert!(two.contains("jsxs_tag"), "{two}");
        assert!(two.contains("props_set_children_slice"), "{two}");
    }

    #[test]
    fn svg_and_keyword_tags_and_block_expr_children() {
        let svg =
            expand_ok(r##"<svg viewBox="0 0 24 24"><path d="M0 0" /><use href="#icon" /></svg>"##);
        assert!(svg.contains(r#"jsx_tag ("path""#), "{svg}");
        assert!(svg.contains(r#"jsx_tag ("use""#), "{svg}");
        assert!(svg.contains(r#"jsxs_tag ("svg""#), "{svg}");
        assert!(
            svg.contains(r#"props_set (& __mires_props , "viewBox" , "0 0 24 24")"#),
            "{svg}"
        );

        let block_child = expand_ok(r#"<div>{ let x = 1; x + 2 }</div>"#);
        assert!(block_child.contains("let x = 1 ; x + 2"), "{block_child}");
    }

    #[test]
    fn fragments_support_zero_one_and_many_children_including_compact_tokens() {
        let empty = expand_ok("<> </>");
        assert!(empty.contains("jsx_fragment"), "{empty}");
        assert!(!empty.contains("jsxs_fragment"), "{empty}");
        assert!(!empty.contains("props_set_children"), "{empty}");

        let compact_empty = expand_ok("<></>");
        assert!(compact_empty.contains("jsx_fragment"), "{compact_empty}");

        let one = expand_ok(r#"<>{"only"}</>"#);
        assert!(one.contains("jsx_fragment"), "{one}");
        assert!(one.contains("props_set_children"), "{one}");

        let many = expand_ok(r#"<><h1 class="t">"Hi"</h1><p>{body}</p></>"#);
        assert!(many.contains("jsxs_fragment"), "{many}");
        assert!(many.contains("props_set_children_slice"), "{many}");
    }

    #[test]
    fn custom_components_support_paths_props_keys_and_children() {
        let self_closing =
            expand_ok(r#"<ui::TodoRow key={item.id} title="Buy milk" done on_toggle={cb} />"#);
        assert!(
            self_closing.contains("ui :: TodoRow :: __mires_render"),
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

        let one_child = expand_ok(r#"<crate::Card title="Hi"><p>{"Body"}</p></crate::Card>"#);
        assert!(
            one_child.contains("crate :: Card :: __mires_render"),
            "{one_child}"
        );
        assert!(
            one_child.contains(". children (:: mires_react :: __private :: into_react_node"),
            "{one_child}"
        );
        assert!(!one_child.contains("children_from_slice"), "{one_child}");

        let multi_child = expand_ok(r#"<Card title="Hi"><p>"A"</p><p>"B"</p></Card>"#);
        assert!(
            multi_child
                .contains(". children (:: mires_react :: __private :: children_from_slice (& ["),
            "{multi_child}"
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
        assert!(
            out.contains(r#"props_set (& __mires_props , "once" , true)"#),
            "{out}"
        );
        assert!(
            out.contains(r#"props_set (& __mires_props , "open" , true)"#),
            "{out}"
        );
        assert!(
            out.contains(r#"props_set (& __mires_props , "on-custom" , "x")"#),
            "{out}"
        );
        assert!(
            out.contains(r#"props_set (& __mires_props , "in" , "a")"#),
            "{out}"
        );
        assert!(
            out.contains(r#"props_set (& __mires_props , "as" , "b")"#),
            "{out}"
        );
        assert!(
            out.contains(r#"props_set (& __mires_props , "loop" , true)"#),
            "{out}"
        );
        assert!(
            out.contains(r#"props_set (& __mires_props , "match" , m)"#),
            "{out}"
        );
        assert!(
            out.contains(r#"props_set (& __mires_props , "htmlFor" , "f")"#),
            "{out}"
        );
        assert!(
            out.contains(r#"props_set_event_closure :: < :: mires_react :: __private :: MouseEvent , _ > (& __mires_props , "onClick" , move | e | { e . prevent_default () ; })"#),
            "{out}"
        );
        assert!(out.contains(r#"jsx_tag ("my-widget""#), "{out}");

        // Compact no-whitespace self-closing tags and nested rsx! inside braced expressions.
        let compact = expand_ok(
            r#"<div><span/><Counter/>{items.iter().map(|i| rsx!(<li key={i.id}>{i.name.clone()}</li>)).collect::<Vec<_>>()}</div>"#,
        );
        assert!(compact.contains(r#"jsx_tag ("span""#), "{compact}");
        assert!(compact.contains("Counter :: __mires_render"), "{compact}");
        assert!(compact.contains(r#"jsxs_tag ("div""#), "{compact}");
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
        assert!(expand_err(r#"<Counter data-id="1" />"#).contains("cannot contain `-`"));
        assert!(expand_err(r#"<Counter type="x" />"#).contains("use `r#type`"));
        assert!(expand_err("<Counter a={1} a={2} />").contains("duplicate prop `a`"));
        assert!(expand_err(r#"<Card children={x}><p>"hi"</p></Card>"#)
            .contains("cannot specify both `children` prop and child elements"));
        assert!(expand_err(r#"<div children={x}><p>"hi"</p></div>"#)
            .contains("cannot specify both a `children` attribute and child nodes"));
        assert!(expand_err("<div>{}</div>").contains("expected a Rust expression inside `{ ... }`"));
    }
}
