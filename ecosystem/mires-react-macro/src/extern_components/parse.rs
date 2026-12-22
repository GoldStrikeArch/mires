//! Parsing, validation, and prop-key mapping for `extern_components!`.

use std::collections::BTreeSet;

use proc_macro2::Span;
use syn::parse::{Parse, ParseStream};
use syn::punctuated::Punctuated;
use syn::spanned::Spanned;
use syn::{Attribute, FnArg, Ident, LitStr, Pat, ReturnType, Signature, Token, Visibility};

use crate::props_common::{strip_raw_ident, ParsedGenerics, PropShape, RenameProps};

use super::setters::is_element_type;

pub(super) struct ExternComponentsBlock {
    pub(super) module: Option<LitStr>,
    pub(super) rename_props: RenameProps,
    pub(super) items: Vec<ExternComponentItem>,
}

pub(super) struct ExternComponentItem {
    pub(super) cfg_attrs: Vec<Attribute>,
    pub(super) doc_attrs: Vec<Attribute>,
    pub(super) vis: Visibility,
    pub(super) sig: Signature,
    pub(super) generics: ParsedGenerics,
    pub(super) js_attr: ComponentJsAttr,
    pub(super) mixins: Vec<PropsMixin>,
    pub(super) params: Vec<ExternPropParam>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum PropsMixin {
    Html(Option<String>),
    Svg,
}

pub(super) enum JsExportName {
    Default,
    Named(LitStr),
}

pub(super) enum JsSourceOverride {
    Module(LitStr),
    Global,
}

#[derive(Default)]
pub(super) struct ComponentJsAttr {
    pub(super) export_name: Option<(Span, JsExportName)>,
    pub(super) source: Option<JsSourceOverride>,
    pub(super) rename_props: Option<RenameProps>,
}

pub(super) struct ExternPropParam {
    pub(super) ident: Ident,
    pub(super) shape: PropShape,
    js_rename: Option<String>,
}

impl ExternPropParam {
    pub(super) fn js_key(&self, rename_mode: RenameProps) -> String {
        self.js_rename
            .clone()
            .unwrap_or_else(|| map_prop_key(&strip_raw_ident(&self.ident), rename_mode))
    }
}

impl Parse for ExternComponentsBlock {
    fn parse(input: ParseStream<'_>) -> syn::Result<Self> {
        let mut module: Option<LitStr> = None;
        let mut rename_props: Option<RenameProps> = None;
        let mut items = Vec::new();

        while !input.is_empty() {
            // Block headers: `module = "...";` or `rename_props = "...";`
            if input.peek(Ident) && input.peek2(Token![=]) {
                let key: Ident = input.parse()?;
                input.parse::<Token![=]>()?;
                let lit: LitStr = input.parse()?;
                input.parse::<Token![;]>()?;
                match key.to_string().as_str() {
                    "module" => {
                        if !items.is_empty() {
                            return Err(syn::Error::new(
                                key.span(),
                                "`module = \"...\"` header must appear before component declarations",
                            ));
                        }
                        if module.is_some() {
                            return Err(syn::Error::new(
                                key.span(),
                                "duplicate `module` header in `extern_components!`",
                            ));
                        }
                        if lit.value().is_empty() {
                            return Err(syn::Error::new(
                                lit.span(),
                                "`module` specifier in `extern_components!` must not be empty",
                            ));
                        }
                        module = Some(lit);
                    }
                    "rename_props" => {
                        if !items.is_empty() {
                            return Err(syn::Error::new(
                                key.span(),
                                "`rename_props = \"...\"` header must appear before component declarations",
                            ));
                        }
                        if rename_props.is_some() {
                            return Err(syn::Error::new(
                                key.span(),
                                "duplicate `rename_props` header in `extern_components!`",
                            ));
                        }
                        rename_props = Some(RenameProps::parse_lit(&lit)?);
                    }
                    other => {
                        return Err(syn::Error::new(
                            key.span(),
                            format!(
                                "unknown `extern_components!` header `{other}`; expected `module` \
                                 or `rename_props`"
                            ),
                        ));
                    }
                }
                continue;
            }

            items.push(input.parse::<ExternComponentItem>()?);
        }

        Ok(Self {
            module,
            rename_props: rename_props.unwrap_or(RenameProps::CamelCase),
            items,
        })
    }
}

impl Parse for ExternComponentItem {
    fn parse(input: ParseStream<'_>) -> syn::Result<Self> {
        let attrs = input.call(Attribute::parse_outer)?;
        let vis: Visibility = input.parse()?;
        let sig: Signature = input.parse()?;
        input.parse::<Token![;]>()?;

        if let Some(kw) = &sig.asyncness {
            return Err(syn::Error::new(
                kw.span(),
                "`extern_components!` does not support `async fn`",
            ));
        }
        if let Some(kw) = &sig.constness {
            return Err(syn::Error::new(
                kw.span(),
                "`extern_components!` does not support `const fn`",
            ));
        }
        if let Some(kw) = &sig.unsafety {
            return Err(syn::Error::new(
                kw.span(),
                "`extern_components!` does not support `unsafe fn`",
            ));
        }
        if let Some(abi) = &sig.abi {
            return Err(syn::Error::new(
                abi.span(),
                "`extern_components!` does not support `extern` ABI declarations",
            ));
        }
        let generics = ParsedGenerics::from_syn(
            &sig.generics,
            "`extern_components!` does not support lifetime parameters on component \
             declarations; use elided lifetimes on individual prop types like `Option<&str>`",
        )?;
        if let ReturnType::Type(_, ret_ty) = &sig.output {
            if !is_element_type(ret_ty) {
                return Err(syn::Error::new(
                    ret_ty.span(),
                    "`extern_components!` declarations must omit the return type or return `Element`",
                ));
            }
        }

        let mut cfg_attrs = Vec::new();
        let mut doc_attrs = Vec::new();
        let mut js_attr = ComponentJsAttr::default();
        let mut saw_js_attr = false;
        let mut mixins = Vec::new();
        for attr in attrs {
            if attr.path().is_ident("cfg") || attr.path().is_ident("cfg_attr") {
                cfg_attrs.push(attr);
            } else if attr.path().is_ident("doc") {
                doc_attrs.push(attr);
            } else if attr.path().is_ident("js") {
                if saw_js_attr {
                    return Err(syn::Error::new(
                        attr.span(),
                        "duplicate `#[js(...)]` attribute on external component declaration",
                    ));
                }
                saw_js_attr = true;
                js_attr = attr.parse_args::<ComponentJsAttr>()?;
            } else if attr.path().is_ident("props") {
                let parsed = attr.parse_args_with(parse_props_mixin_list)?;
                if parsed.is_empty() {
                    return Err(syn::Error::new(
                        attr.span(),
                        "`#[props(...)]` requires at least one mixin (`html`, `html = \"tag\"`, or `svg`)",
                    ));
                }
                mixins.extend(parsed);
            } else {
                return Err(syn::Error::new(
                    attr.span(),
                    "unsupported attribute in `extern_components!`; expected `#[js(...)]`, \
                     `#[props(...)]`, `#[cfg(...)]`, or doc comments",
                ));
            }
        }

        let mut params = Vec::with_capacity(sig.inputs.len());
        let mut seen_names = BTreeSet::new();
        for arg in &sig.inputs {
            match arg {
                FnArg::Receiver(recv) => {
                    return Err(syn::Error::new(
                        recv.span(),
                        "`extern_components!` declarations cannot take a `self` receiver",
                    ));
                }
                FnArg::Typed(pat_ty) => {
                    let ident = match pat_ty.pat.as_ref() {
                        Pat::Ident(pi) if pi.by_ref.is_none() && pi.subpat.is_none() => {
                            pi.ident.clone()
                        }
                        other => {
                            return Err(syn::Error::new(
                                other.span(),
                                "`extern_components!` parameters must be simple identifiers (`name: Type`)",
                            ));
                        }
                    };
                    if ident == "key" {
                        return Err(syn::Error::new(
                            ident.span(),
                            "`key` is reserved by React for list reconciliation and handled automatically by `rsx!`",
                        ));
                    }
                    if ident == "build" {
                        return Err(syn::Error::new(
                            ident.span(),
                            "`build` is reserved by the generated props builder",
                        ));
                    }
                    let raw = strip_raw_ident(&ident);
                    if !seen_names.insert(raw.clone()) {
                        return Err(syn::Error::new(
                            ident.span(),
                            format!("duplicate prop parameter `{raw}`"),
                        ));
                    }
                    let js_rename = parse_param_js_rename(&pat_ty.attrs)?;
                    let shape = PropShape::from_type((*pat_ty.ty).clone(), None);
                    params.push(ExternPropParam {
                        ident,
                        shape,
                        js_rename,
                    });
                }
            }
        }

        Ok(Self {
            cfg_attrs,
            doc_attrs,
            vis,
            sig,
            generics,
            js_attr,
            mixins,
            params,
        })
    }
}

fn parse_props_mixin_list(input: ParseStream<'_>) -> syn::Result<Vec<PropsMixin>> {
    let mut out = Vec::new();
    for entry in Punctuated::<PropsMixin, Token![,]>::parse_terminated(input)? {
        out.push(entry);
    }
    Ok(out)
}

impl Parse for PropsMixin {
    fn parse(input: ParseStream<'_>) -> syn::Result<Self> {
        let key: Ident = input.parse()?;
        match key.to_string().as_str() {
            "html" => {
                if input.peek(Token![=]) {
                    input.parse::<Token![=]>()?;
                    let lit: LitStr = input.parse()?;
                    let tag = lit.value();
                    if tag.is_empty() {
                        return Err(syn::Error::new(
                            lit.span(),
                            "`#[props(html = \"..\")]` tag name must not be empty",
                        ));
                    }
                    if tag == "svg" {
                        Ok(Self::Svg)
                    } else {
                        Ok(Self::Html(Some(tag)))
                    }
                } else {
                    Ok(Self::Html(None))
                }
            }
            "svg" => {
                if input.peek(Token![=]) {
                    return Err(syn::Error::new(
                        key.span(),
                        "`#[props(svg)]` takes no value",
                    ));
                }
                Ok(Self::Svg)
            }
            other => Err(syn::Error::new(
                key.span(),
                format!(
                    "unknown `#[props(...)]` mixin `{other}`; expected `html`, `html = \"tag\"`, or `svg`"
                ),
            )),
        }
    }
}

enum JsAttrEntry {
    Name(Span, LitStr),
    Default(Span),
    Module(Span, LitStr),
    Global(Span),
    RenameProps(Span, RenameProps),
}

impl Parse for JsAttrEntry {
    fn parse(input: ParseStream<'_>) -> syn::Result<Self> {
        let key: Ident = input.parse()?;
        match key.to_string().as_str() {
            "name" => {
                input.parse::<Token![=]>()?;
                let lit: LitStr = input.parse()?;
                if lit.value().is_empty() {
                    return Err(syn::Error::new(
                        lit.span(),
                        "`#[js(name = \"..\")]` must not be empty",
                    ));
                }
                Ok(Self::Name(key.span(), lit))
            }
            "default" => {
                if input.peek(Token![=]) {
                    return Err(syn::Error::new(
                        key.span(),
                        "`#[js(default)]` takes no value",
                    ));
                }
                Ok(Self::Default(key.span()))
            }
            "module" => {
                input.parse::<Token![=]>()?;
                let lit: LitStr = input.parse()?;
                Ok(Self::Module(key.span(), lit))
            }
            "global" => {
                if input.peek(Token![=]) {
                    return Err(syn::Error::new(
                        key.span(),
                        "`#[js(global)]` takes no value",
                    ));
                }
                Ok(Self::Global(key.span()))
            }
            "rename_props" => {
                input.parse::<Token![=]>()?;
                let lit: LitStr = input.parse()?;
                Ok(Self::RenameProps(key.span(), RenameProps::parse_lit(&lit)?))
            }
            other => Err(syn::Error::new(
                key.span(),
                format!(
                    "unknown `#[js(...)]` argument `{other}` in `extern_components!`; expected \
                     `name = \"..\"`, `default`, `module = \"..\"`, `global`, or `rename_props = \"..\"`"
                ),
            )),
        }
    }
}

impl Parse for ComponentJsAttr {
    fn parse(input: ParseStream<'_>) -> syn::Result<Self> {
        let mut export_name: Option<(Span, JsExportName)> = None;
        let mut module: Option<(Span, LitStr)> = None;
        let mut global: Option<Span> = None;
        let mut rename_props: Option<RenameProps> = None;

        for entry in Punctuated::<JsAttrEntry, Token![,]>::parse_terminated(input)? {
            match entry {
                JsAttrEntry::Name(span, lit) => match &export_name {
                    Some((_, JsExportName::Named(_))) => {
                        return Err(syn::Error::new(span, "duplicate `name` in `#[js(...)]`"));
                    }
                    Some((_, JsExportName::Default)) => {
                        return Err(syn::Error::new(
                            span,
                            "cannot combine `name = \"..\"` and `default` in `#[js(...)]`",
                        ));
                    }
                    None => export_name = Some((span, JsExportName::Named(lit))),
                },
                JsAttrEntry::Default(span) => match &export_name {
                    Some((_, JsExportName::Default)) => {
                        return Err(syn::Error::new(span, "duplicate `default` in `#[js(...)]`"));
                    }
                    Some((name_span, JsExportName::Named(_))) => {
                        return Err(syn::Error::new(
                            *name_span,
                            "cannot combine `name = \"..\"` and `default` in `#[js(...)]`",
                        ));
                    }
                    None => export_name = Some((span, JsExportName::Default)),
                },
                JsAttrEntry::Module(span, lit) => {
                    if module.is_some() {
                        return Err(syn::Error::new(span, "duplicate `module` in `#[js(...)]`"));
                    }
                    module = Some((span, lit));
                }
                JsAttrEntry::Global(span) => {
                    if global.is_some() {
                        return Err(syn::Error::new(span, "duplicate `global` in `#[js(...)]`"));
                    }
                    global = Some(span);
                }
                JsAttrEntry::RenameProps(span, mode) => {
                    if rename_props.is_some() {
                        return Err(syn::Error::new(
                            span,
                            "duplicate `rename_props` in `#[js(...)]`",
                        ));
                    }
                    rename_props = Some(mode);
                }
            }
        }

        if let (Some(g_span), Some((_, mod_lit))) = (global, &module) {
            if !mod_lit.value().is_empty() {
                return Err(syn::Error::new(
                    g_span,
                    "cannot combine `global` with a non-empty `module = \"..\"`",
                ));
            }
        }
        if let (Some((def_span, JsExportName::Default)), Some(_)) = (&export_name, global) {
            return Err(syn::Error::new(
                *def_span,
                "`#[js(default)]` requires an ES module import and cannot be combined with `global`",
            ));
        }

        let source = if global.is_some() {
            Some(JsSourceOverride::Global)
        } else if let Some((_, mod_lit)) = module {
            if mod_lit.value().is_empty() {
                Some(JsSourceOverride::Global)
            } else {
                Some(JsSourceOverride::Module(mod_lit))
            }
        } else {
            None
        };

        Ok(Self {
            export_name,
            source,
            rename_props,
        })
    }
}

fn parse_param_js_rename(attrs: &[Attribute]) -> syn::Result<Option<String>> {
    let mut rename: Option<String> = None;
    for attr in attrs {
        if attr.path().is_ident("doc") {
            continue;
        }
        if !attr.path().is_ident("js") {
            return Err(syn::Error::new(
                attr.span(),
                "only `#[js(rename = \"..\")]` is supported on `extern_components!` parameters",
            ));
        }
        let lit: LitStr = attr.parse_args_with(|input: ParseStream<'_>| {
            let key: Ident = input.parse()?;
            if key != "rename" {
                return Err(syn::Error::new(
                    key.span(),
                    "expected `#[js(rename = \"..\")]` on parameter",
                ));
            }
            input.parse::<Token![=]>()?;
            let lit: LitStr = input.parse()?;
            if !input.is_empty() {
                return Err(syn::Error::new(
                    input.span(),
                    "unexpected trailing tokens in `#[js(rename = \"..\")]`",
                ));
            }
            Ok(lit)
        })?;
        if lit.value().is_empty() {
            return Err(syn::Error::new(
                lit.span(),
                "`#[js(rename = \"..\")]` must not be empty",
            ));
        }
        if rename.is_some() {
            return Err(syn::Error::new(
                attr.span(),
                "duplicate `#[js(rename = \"..\")]` on parameter",
            ));
        }
        rename = Some(lit.value());
    }
    Ok(rename)
}

fn map_prop_key(rust_name: &str, mode: RenameProps) -> String {
    match mode {
        RenameProps::None => rust_name.to_owned(),
        RenameProps::CamelCase => {
            if rust_name == "class" {
                return String::from("className");
            }
            if rust_name == "for" || rust_name == "html_for" {
                return String::from("htmlFor");
            }
            snake_to_camel(rust_name)
        }
    }
}

fn snake_to_camel(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut upper_next = false;
    for ch in input.chars() {
        if ch == '_' {
            if !out.is_empty() {
                upper_next = true;
            }
        } else if upper_next {
            out.push(ch.to_ascii_uppercase());
            upper_next = false;
        } else {
            out.push(ch);
        }
    }
    out
}
