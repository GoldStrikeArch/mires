//! Type-attached `js_bindings!` (`type Foo; impl Foo { ... }`) parsing and expansion.
//!
//! Extends `js_bindings! { ... }` to accept a mix of:
//! - Optional block-level `module = "..";` and `crate = <path>;` headers
//! - Free `fn` declarations carrying `#[js(..)]` (expanded through [`crate::marker`])
//! - Opaque host-handle `type Foo;` / `type Signal<T>;` declarations (expanded through
//!   [`crate::opaque::expand_opaque`] with automatic `Clone` / `Copy` and `HostValue`)
//! - Inherent `impl Foo { ... }` / `impl<T> Signal<T> { ... }` blocks declaring constructors,
//!   instance methods, getters, setters, indexers, and static methods/getters/setters (expanded
//!   through [`crate::inline_marker`] with zero duplicated descriptor logic).

use std::collections::{BTreeSet, HashMap};

use mires_marker_abi::descriptor::Shape;
use mires_marker_abi::export::RenameRule;
use proc_macro2::{Span, TokenStream};
use quote::{format_ident, quote};
use syn::{
    parse::{Parse, ParseStream},
    punctuated::Punctuated,
    spanned::Spanned,
    Attribute, FnArg, GenericArgument, GenericParam, Generics, Ident, LitStr, Pat, Path,
    PathArguments, ReturnType, Signature, Token, Type, TypeParamBound, TypePath, Visibility,
    WhereClause, WherePredicate,
};

use crate::export::{rt_support_path, unwrap_type_group};
use crate::{inline_marker, is_js_name, marker, opaque, JsAttr};

/// A safe JavaScript bindings block parsed from `js_bindings! { ... }`.
pub(crate) struct Bindings {
    module: String,
    crate_path: Option<Path>,
    items: Vec<BindingItem>,
}

/// One top-level declaration inside `js_bindings! { ... }`.
enum BindingItem {
    Fn(BindingFn),
    Type(BindingType),
    Impl(BindingImpl),
}

/// One free function declaration in `js_bindings!`.
struct BindingFn {
    attrs: Vec<Attribute>,
    visibility: Visibility,
    signature: Signature,
}

/// One opaque host-handle `type Foo;` / `type Signal<T>;` declaration in `js_bindings!`.
struct BindingType {
    attrs: Vec<Attribute>,
    visibility: Visibility,
    ident: Ident,
    generics: Generics,
}

/// One inherent `impl Type { ... }` block in `js_bindings!`.
struct BindingImpl {
    attrs: Vec<Attribute>,
    generics: Generics,
    self_ty: Type,
    methods: Vec<BindingMethod>,
}

/// One method declaration inside a `js_bindings! { impl ... }` block.
struct BindingMethod {
    attrs: Vec<Attribute>,
    visibility: Visibility,
    signature: Signature,
}

impl Parse for Bindings {
    fn parse(input: ParseStream<'_>) -> syn::Result<Self> {
        let mut module: Option<String> = None;
        let mut crate_path: Option<Path> = None;

        while (input.peek(Ident) || input.peek(Token![crate])) && input.peek2(Token![=]) {
            if input.peek(Token![crate]) {
                let kw = input.parse::<Token![crate]>()?;
                if crate_path.is_some() {
                    return Err(syn::Error::new(
                        kw.span(),
                        "duplicate `crate = ..;` header in `js_bindings!`",
                    ));
                }
                input.parse::<Token![=]>()?;
                let path: Path = input.parse()?;
                input.parse::<Token![;]>()?;
                crate_path = Some(path);
            } else {
                let key: Ident = input.parse()?;
                if key != "module" {
                    return Err(syn::Error::new(
                        key.span(),
                        "the bindings header is `module = \"..\";` or `crate = <path>;`",
                    ));
                }
                if module.is_some() {
                    return Err(syn::Error::new(
                        key.span(),
                        "duplicate `module = \"..\";` header in `js_bindings!`",
                    ));
                }
                input.parse::<Token![=]>()?;
                let value = input.parse::<LitStr>()?.value();
                input.parse::<Token![;]>()?;
                module = Some(value);
            }
        }

        let mut items = Vec::new();
        while !input.is_empty() {
            items.push(input.parse()?);
        }

        Ok(Self {
            module: module.unwrap_or_default(),
            crate_path,
            items,
        })
    }
}

impl Parse for BindingItem {
    fn parse(input: ParseStream<'_>) -> syn::Result<Self> {
        let attrs = input.call(Attribute::parse_outer)?;

        if input.peek(Token![unsafe]) && input.peek2(Token![impl]) {
            let kw: Token![unsafe] = input.parse()?;
            return Err(syn::Error::new(
                kw.span(),
                "`unsafe impl` is not supported in `js_bindings!`",
            ));
        }

        if input.peek(Token![impl]) {
            return parse_binding_impl(attrs, input).map(Self::Impl);
        }

        let visibility: Visibility = input.parse()?;
        if input.peek(Token![impl]) {
            let kw: Token![impl] = input.parse()?;
            return Err(syn::Error::new(
                kw.span(),
                "an `impl` block in `js_bindings!` cannot have a visibility modifier",
            ));
        }

        if input.peek(Token![type]) {
            return parse_binding_type(attrs, visibility, input).map(Self::Type);
        }

        let signature: Signature = input.parse()?;
        if input.peek(syn::token::Brace) {
            return Err(syn::Error::new(
                input.span(),
                "functions inside `js_bindings!` are declarations ending with `;`, not function \
                 bodies",
            ));
        }
        input.parse::<Token![;]>()?;
        Ok(Self::Fn(BindingFn {
            attrs,
            visibility,
            signature,
        }))
    }
}

fn parse_binding_type(
    attrs: Vec<Attribute>,
    visibility: Visibility,
    input: ParseStream<'_>,
) -> syn::Result<BindingType> {
    input.parse::<Token![type]>()?;
    let ident: Ident = input.parse()?;
    let mut generics: Generics = input.parse()?;
    if input.peek(Token![=]) {
        let eq: Token![=] = input.parse()?;
        return Err(syn::Error::new(
            eq.span(),
            "opaque `type` declarations in `js_bindings!` do not take `= ..`; write `pub type Foo;`",
        ));
    }
    generics.where_clause = input.parse()?;
    if input.peek(Token![=]) {
        let eq: Token![=] = input.parse()?;
        return Err(syn::Error::new(
            eq.span(),
            "opaque `type` declarations in `js_bindings!` do not take `= ..`; write `pub type Foo;`",
        ));
    }
    input.parse::<Token![;]>()?;
    Ok(BindingType {
        attrs,
        visibility,
        ident,
        generics,
    })
}

fn parse_binding_impl(attrs: Vec<Attribute>, input: ParseStream<'_>) -> syn::Result<BindingImpl> {
    input.parse::<Token![impl]>()?;
    let mut generics: Generics = input.parse()?;
    let self_ty: Type = input.parse()?;
    if input.peek(Token![for]) {
        let kw: Token![for] = input.parse()?;
        return Err(syn::Error::new(
            kw.span(),
            "`js_bindings!` only supports inherent `impl Type { ... }` blocks, not trait impls",
        ));
    }
    generics.where_clause = input.parse()?;
    let content;
    syn::braced!(content in input);
    let mut methods = Vec::new();
    while !content.is_empty() {
        methods.push(content.parse()?);
    }
    Ok(BindingImpl {
        attrs,
        generics,
        self_ty,
        methods,
    })
}

impl Parse for BindingMethod {
    fn parse(input: ParseStream<'_>) -> syn::Result<Self> {
        let attrs = input.call(Attribute::parse_outer)?;
        let visibility: Visibility = input.parse()?;
        if (input.peek(Token![const]) && !input.peek2(Token![fn])) || input.peek(Token![type]) {
            return Err(syn::Error::new(
                input.span(),
                "only `fn` method declarations are supported inside `js_bindings! { impl ... }`",
            ));
        }
        let signature: Signature = input.parse()?;
        if input.peek(syn::token::Brace) {
            return Err(syn::Error::new(
                input.span(),
                "methods inside `js_bindings! { impl ... }` are declarations ending with `;`, \
                 not function bodies",
            ));
        }
        input.parse::<Token![;]>()?;
        Ok(Self {
            attrs,
            visibility,
            signature,
        })
    }
}

/// Module override explicitly specified on a `type`, `impl`, or method.
#[derive(Clone, Debug, Eq, PartialEq)]
enum ModuleOverride {
    /// Non-empty ES module specifier (`module = "chart.js"`).
    Module(String),
    /// Explicitly cleared to browser global (`global` or `module = ""`).
    Global,
}

impl ModuleOverride {
    fn from_flags(
        global: Option<Span>,
        module: Option<(Span, String)>,
    ) -> syn::Result<Option<Self>> {
        if let (Some(span), Some((_, value))) = (global, &module) {
            if !value.is_empty() {
                return Err(syn::Error::new(
                    span,
                    format!("`global` and `module = \"{value}\"` name two different roots"),
                ));
            }
        }
        if global.is_some() {
            return Ok(Some(Self::Global));
        }
        Ok(module.map(|(_, value)| {
            if value.is_empty() {
                Self::Global
            } else {
                Self::Module(value)
            }
        }))
    }
}

/// Resolves the most specific module specifier across method, `impl`, `type`, and block levels.
fn resolve_module<'a>(
    method: Option<&'a ModuleOverride>,
    impl_level: Option<&'a ModuleOverride>,
    type_level: Option<&'a ModuleOverride>,
    block_module: &'a str,
) -> &'a str {
    if let Some(override_spec) = [method, impl_level, type_level]
        .into_iter()
        .flatten()
        .next()
    {
        return match override_spec {
            ModuleOverride::Module(module) => module.as_str(),
            ModuleOverride::Global => "",
        };
    }
    block_module
}

/// Metadata remembered for each `type Foo;` declared in the same `js_bindings!` block.
struct DeclaredTypeInfo {
    module: Option<ModuleOverride>,
    js_name: Option<String>,
}

/// Parses a single base type path inside `extends = <TypePath>` or `extends(<TypePath>, ..)`.
fn parse_extends_base(input: ParseStream<'_>, fallback_span: Span) -> syn::Result<TypePath> {
    if input.is_empty() || input.peek(Token![,]) {
        return Err(syn::Error::new(
            fallback_span,
            "expected a Rust type path in `extends`, e.g. `#[js(extends = BaseWidget)]`",
        ));
    }
    if input.peek(LitStr) {
        let lit: LitStr = input.parse()?;
        return Err(syn::Error::new(
            lit.span(),
            "`extends` expects a Rust type path, not a string literal, \
             e.g. `#[js(extends = BaseWidget)]`",
        ));
    }
    input.parse::<TypePath>()
}

/// Parses `extends = Base` or `extends(Base1, Base2)` inside a type's `#[js(..)]`.
fn parse_extends_arg(key_span: Span, input: ParseStream<'_>) -> syn::Result<Vec<TypePath>> {
    if input.peek(Token![=]) {
        let eq = input.parse::<Token![=]>()?;
        if input.peek(syn::token::Paren) {
            let content;
            let paren = syn::parenthesized!(content in input);
            return Err(syn::Error::new(
                paren.span.join(),
                "use `extends(Base1, Base2)` without `=` for multiple base types",
            ));
        }
        let base = parse_extends_base(input, eq.span())?;
        Ok(vec![base])
    } else if input.peek(syn::token::Paren) {
        let content;
        let paren = syn::parenthesized!(content in input);
        let mut bases = Vec::new();
        while !content.is_empty() {
            bases.push(parse_extends_base(&content, paren.span.join())?);
            if content.is_empty() {
                break;
            }
            content.parse::<Token![,]>()?;
        }
        if bases.is_empty() {
            return Err(syn::Error::new(
                paren.span.join(),
                "`extends(..)` in `#[js(..)]` requires at least one base type, \
                 e.g. `#[js(extends(Element, Node))]`",
            ));
        }
        Ok(bases)
    } else {
        Err(syn::Error::new(
            key_span,
            "`extends` in `#[js(..)]` requires a base type or parenthesized list, \
             e.g. `#[js(extends = BaseWidget)]` or `#[js(extends(Element, Node))]`",
        ))
    }
}

/// One entry inside `#[js(..)]` on a `type Foo;` declaration.
enum TypeJsEntry {
    Ts(Span, String),
    Module(Span, String),
    Global(Span),
    JsName(Span, String),
    Extends(Vec<TypePath>),
    Crate(Span, Path),
}

impl Parse for TypeJsEntry {
    fn parse(input: ParseStream<'_>) -> syn::Result<Self> {
        if input.peek(Token![crate]) {
            let kw = input.parse::<Token![crate]>()?;
            if !input.peek(Token![=]) {
                return Err(syn::Error::new(
                    kw.span(),
                    "`crate` in `#[js(..)]` requires a crate path, e.g. `#[js(crate = mires_js)]`",
                ));
            }
            input.parse::<Token![=]>()?;
            let path: Path = input.parse()?;
            return Ok(Self::Crate(kw.span(), path));
        }

        let key: Ident = input.parse()?;
        match key.to_string().as_str() {
            "ts" => {
                let lit = parse_required_str(
                    key.span(),
                    input,
                    "`ts` in `#[js(..)]` requires a TypeScript type string, e.g. `#[js(ts = \"Chart\")]`",
                )?;
                Ok(Self::Ts(lit.span(), lit.value()))
            }
            "module" => {
                let lit = parse_required_str(
                    key.span(),
                    input,
                    "`module` in `#[js(..)]` requires a module specifier string, e.g. `#[js(module = \"chart.js\")]`",
                )?;
                Ok(Self::Module(lit.span(), lit.value()))
            }
            "global" => {
                reject_flag_value(key.span(), input, "global")?;
                Ok(Self::Global(key.span()))
            }
            "js_name" => {
                let lit = parse_required_str(
                    key.span(),
                    input,
                    "`js_name` in `#[js(..)]` requires a JavaScript name string, e.g. `#[js(js_name = \"Chart\")]`",
                )?;
                Ok(Self::JsName(lit.span(), lit.value()))
            }
            "extends" => parse_extends_arg(key.span(), input).map(Self::Extends),
            other => Err(syn::Error::new(
                key.span(),
                format!(
                    "unknown `type` attribute `{other}` in `#[js(..)]`; expected `ts = \"..\"`, \
                     `module = \"..\"`, `global`, `js_name = \"..\"`, `extends = <Type>`, \
                     `extends(<Type>, ..)`, or `crate = <path>`"
                ),
            )),
        }
    }
}

/// Parsed `#[js(..)]` options for one `type Foo;` declaration.
#[derive(Default)]
struct TypeAttr {
    ts: Option<String>,
    module: Option<ModuleOverride>,
    js_name: Option<String>,
    extends: Vec<TypePath>,
    crate_path: Option<Path>,
}

fn parse_type_attrs(attrs: &[Attribute]) -> syn::Result<(TypeAttr, Vec<&Attribute>)> {
    let mut ts: Option<String> = None;
    let mut module: Option<(Span, String)> = None;
    let mut global: Option<Span> = None;
    let mut js_name: Option<String> = None;
    let mut extends = Vec::new();
    let mut seen_extends = Vec::<String>::new();
    let mut crate_path: Option<Path> = None;
    let mut kept_attrs = Vec::new();

    for attr in attrs {
        if !attr.path().is_ident("js") {
            kept_attrs.push(attr);
            continue;
        }
        let entries =
            attr.parse_args_with(Punctuated::<TypeJsEntry, Token![,]>::parse_terminated)?;
        for entry in entries {
            match entry {
                TypeJsEntry::Ts(span, value) => {
                    if ts.is_some() {
                        return Err(syn::Error::new(span, "duplicate `ts` in `#[js(..)]`"));
                    }
                    if !value.is_empty() && value.trim().is_empty() {
                        return Err(syn::Error::new(
                            span,
                            "`ts` in `#[js(ts = \"..\")]` must not be whitespace-only; use \
                             `ts = \"\"` for a distinct branded opaque type",
                        ));
                    }
                    ts = Some(value);
                }
                TypeJsEntry::Module(span, value) => {
                    if module.is_some() {
                        return Err(syn::Error::new(span, "duplicate `module` in `#[js(..)]`"));
                    }
                    module = Some((span, value));
                }
                TypeJsEntry::Global(span) => {
                    if global.is_some() {
                        return Err(syn::Error::new(span, "duplicate `global` in `#[js(..)]`"));
                    }
                    global = Some(span);
                }
                TypeJsEntry::JsName(span, value) => {
                    if js_name.is_some() {
                        return Err(syn::Error::new(span, "duplicate `js_name` in `#[js(..)]`"));
                    }
                    if !is_js_name(&value) {
                        return Err(syn::Error::new(
                            span,
                            format!("`{value}` is not a valid JavaScript name"),
                        ));
                    }
                    js_name = Some(value);
                }
                TypeJsEntry::Extends(bases) => {
                    for base in bases {
                        let key = quote!(#base).to_string();
                        if seen_extends.contains(&key) {
                            return Err(syn::Error::new(
                                base.span(),
                                "duplicate base type in `extends` of `#[js(..)]`",
                            ));
                        }
                        seen_extends.push(key);
                        extends.push(base);
                    }
                }
                TypeJsEntry::Crate(span, path) => {
                    if crate_path.is_some() {
                        return Err(syn::Error::new(span, "duplicate `crate` in `#[js(..)]`"));
                    }
                    crate_path = Some(path);
                }
            }
        }
    }

    let resolved_module = ModuleOverride::from_flags(global, module)?;
    Ok((
        TypeAttr {
            ts,
            module: resolved_module,
            js_name,
            extends,
            crate_path,
        },
        kept_attrs,
    ))
}

/// One entry inside `#[js(..)]` on an `impl Foo` block.
enum ImplJsEntry {
    Module(Span, String),
    Global(Span),
    JsName(Span, String),
    RenameAll(Span, String),
    Crate(Span, Path),
}

impl Parse for ImplJsEntry {
    fn parse(input: ParseStream<'_>) -> syn::Result<Self> {
        if input.peek(Token![crate]) {
            let kw = input.parse::<Token![crate]>()?;
            if !input.peek(Token![=]) {
                return Err(syn::Error::new(
                    kw.span(),
                    "`crate` in `#[js(..)]` requires a crate path, e.g. `#[js(crate = mires_js)]`",
                ));
            }
            input.parse::<Token![=]>()?;
            let path: Path = input.parse()?;
            return Ok(Self::Crate(kw.span(), path));
        }

        let key: Ident = input.parse()?;
        match key.to_string().as_str() {
            "module" => {
                let lit = parse_required_str(
                    key.span(),
                    input,
                    "`module` in `#[js(..)]` requires a module specifier string, e.g. `#[js(module = \"chart.js\")]`",
                )?;
                Ok(Self::Module(lit.span(), lit.value()))
            }
            "global" => {
                reject_flag_value(key.span(), input, "global")?;
                Ok(Self::Global(key.span()))
            }
            "js_name" => {
                let lit = parse_required_str(
                    key.span(),
                    input,
                    "`js_name` in `#[js(..)]` requires a JavaScript name string, e.g. `#[js(js_name = \"Chart\")]`",
                )?;
                Ok(Self::JsName(lit.span(), lit.value()))
            }
            "rename_all" => {
                let lit = parse_required_str(
                    key.span(),
                    input,
                    "`rename_all` in `#[js(..)]` requires a convention string, e.g. `#[js(rename_all = \"camelCase\")]`",
                )?;
                Ok(Self::RenameAll(lit.span(), lit.value()))
            }
            other => Err(syn::Error::new(
                key.span(),
                format!(
                    "unknown `impl` attribute `{other}` in `#[js(..)]`; expected \
                     `module = \"..\"`, `global`, `js_name = \"..\"`, `rename_all = \"..\"`, \
                     or `crate = <path>`"
                ),
            )),
        }
    }
}

/// Parsed `#[js(..)]` options on an `impl Foo` block.
#[derive(Default)]
struct ImplAttr {
    module: Option<ModuleOverride>,
    js_name: Option<String>,
    rename_all: Option<RenameRule>,
    crate_path: Option<Path>,
}

fn parse_impl_attrs(attrs: &[Attribute]) -> syn::Result<(ImplAttr, Vec<&Attribute>)> {
    let mut module: Option<(Span, String)> = None;
    let mut global: Option<Span> = None;
    let mut js_name: Option<String> = None;
    let mut rename_all: Option<RenameRule> = None;
    let mut crate_path: Option<Path> = None;
    let mut kept_attrs = Vec::new();

    for attr in attrs {
        if !attr.path().is_ident("js") {
            kept_attrs.push(attr);
            continue;
        }
        let entries =
            attr.parse_args_with(Punctuated::<ImplJsEntry, Token![,]>::parse_terminated)?;
        for entry in entries {
            match entry {
                ImplJsEntry::Module(span, value) => {
                    if module.is_some() {
                        return Err(syn::Error::new(span, "duplicate `module` in `#[js(..)]`"));
                    }
                    module = Some((span, value));
                }
                ImplJsEntry::Global(span) => {
                    if global.is_some() {
                        return Err(syn::Error::new(span, "duplicate `global` in `#[js(..)]`"));
                    }
                    global = Some(span);
                }
                ImplJsEntry::JsName(span, value) => {
                    if js_name.is_some() {
                        return Err(syn::Error::new(span, "duplicate `js_name` in `#[js(..)]`"));
                    }
                    if !is_js_name(&value) {
                        return Err(syn::Error::new(
                            span,
                            format!("`{value}` is not a valid JavaScript name"),
                        ));
                    }
                    js_name = Some(value);
                }
                ImplJsEntry::RenameAll(span, value) => {
                    if rename_all.is_some() {
                        return Err(syn::Error::new(
                            span,
                            "duplicate `rename_all` in `#[js(..)]`",
                        ));
                    }
                    let rule = RenameRule::parse(&value).ok_or_else(|| {
                        syn::Error::new(
                            span,
                            format!(
                                "unknown `rename_all` convention `{value}`; expected \
                                 `\"camelCase\"`, `\"snake_case\"`, `\"PascalCase\"`, \
                                 `\"kebab-case\"`, or `\"SCREAMING_SNAKE_CASE\"`"
                            ),
                        )
                    })?;
                    rename_all = Some(rule);
                }
                ImplJsEntry::Crate(span, path) => {
                    if crate_path.is_some() {
                        return Err(syn::Error::new(span, "duplicate `crate` in `#[js(..)]`"));
                    }
                    crate_path = Some(path);
                }
            }
        }
    }

    let resolved_module = ModuleOverride::from_flags(global, module)?;
    Ok((
        ImplAttr {
            module: resolved_module,
            js_name,
            rename_all,
            crate_path,
        },
        kept_attrs,
    ))
}

/// Method-level binding shape keyword inside `js_bindings! { impl ... }`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum MethodShapeKind {
    Constructor,
    Method,
    Getter,
    Get,
    Setter,
    Set,
    Index,
    IndexSet,
    Has,
    ComputedMethod,
    StaticMethod,
    Call,
    StaticGetter,
    StaticSetter,
}

impl MethodShapeKind {
    fn label(self) -> &'static str {
        match self {
            Self::Constructor => "constructor",
            Self::Method => "method",
            Self::Getter => "getter",
            Self::Get => "get",
            Self::Setter => "setter",
            Self::Set => "set",
            Self::Index => "index",
            Self::IndexSet => "index_set",
            Self::Has => "has",
            Self::ComputedMethod => "computed_method",
            Self::StaticMethod => "static_method",
            Self::Call => "call",
            Self::StaticGetter => "static_getter",
            Self::StaticSetter => "static_setter",
        }
    }
}

/// One entry inside a method's `#[js(..)]` attribute within `impl`.
enum MethodJsEntry {
    Shape(Span, MethodShapeKind, Option<String>),
    Nullable(Span),
    Fallible(Span),
    Variadic(Span),
    Global(Span),
    Module(Span, String),
}

impl Parse for MethodJsEntry {
    fn parse(input: ParseStream<'_>) -> syn::Result<Self> {
        let key: Ident = input.parse()?;
        match key.to_string().as_str() {
            "nullable" => {
                reject_flag_value(key.span(), input, "nullable")?;
                return Ok(Self::Nullable(key.span()));
            }
            "fallible" => {
                reject_flag_value(key.span(), input, "fallible")?;
                return Ok(Self::Fallible(key.span()));
            }
            "variadic" => {
                reject_flag_value(key.span(), input, "variadic")?;
                return Ok(Self::Variadic(key.span()));
            }
            "global" => {
                reject_flag_value(key.span(), input, "global")?;
                return Ok(Self::Global(key.span()));
            }
            "module" => {
                let lit = parse_required_str(
                    key.span(),
                    input,
                    "`module` takes a module specifier string",
                )?;
                return Ok(Self::Module(lit.span(), lit.value()));
            }
            "rename_all" => {
                return Err(syn::Error::new(
                    key.span(),
                    "`rename_all` belongs on the `impl` block, not on individual methods",
                ));
            }
            _ => {}
        }

        let value = if input.peek(Token![=]) {
            input.parse::<Token![=]>()?;
            Some(input.parse::<LitStr>()?.value())
        } else {
            None
        };

        let kind = match key.to_string().as_str() {
            "constructor" | "new" => MethodShapeKind::Constructor,
            "method" => MethodShapeKind::Method,
            "getter" => MethodShapeKind::Getter,
            "get" => MethodShapeKind::Get,
            "setter" => MethodShapeKind::Setter,
            "set" => MethodShapeKind::Set,
            "index" => MethodShapeKind::Index,
            "index_set" => MethodShapeKind::IndexSet,
            "has" => MethodShapeKind::Has,
            "computed_method" => MethodShapeKind::ComputedMethod,
            "static_method" => MethodShapeKind::StaticMethod,
            "call" => MethodShapeKind::Call,
            "static_getter" => MethodShapeKind::StaticGetter,
            "static_setter" => MethodShapeKind::StaticSetter,
            other => {
                return Err(syn::Error::new(
                    key.span(),
                    format!("`{other}` is not a valid method `#[js(..)]` entry"),
                ));
            }
        };

        Ok(Self::Shape(key.span(), kind, value))
    }
}

/// Parsed `#[js(..)]` options for one method inside `impl`.
#[derive(Default)]
struct MethodAttr {
    shape: Option<(Span, MethodShapeKind, Option<String>)>,
    nullable: Option<Span>,
    fallible: Option<Span>,
    variadic: Option<Span>,
    global: Option<Span>,
    module: Option<(Span, String)>,
}

fn parse_method_attrs(attrs: &[Attribute]) -> syn::Result<(MethodAttr, Vec<&Attribute>)> {
    let mut parsed = MethodAttr::default();
    let mut kept_attrs = Vec::new();

    for attr in attrs {
        if !attr.path().is_ident("js") {
            kept_attrs.push(attr);
            continue;
        }
        let entries =
            attr.parse_args_with(Punctuated::<MethodJsEntry, Token![,]>::parse_terminated)?;
        for entry in entries {
            match entry {
                MethodJsEntry::Shape(span, kind, value) => {
                    if parsed.shape.is_some() {
                        return Err(syn::Error::new(span, "a method has at most one shape"));
                    }
                    parsed.shape = Some((span, kind, value));
                }
                MethodJsEntry::Nullable(span) => {
                    if parsed.nullable.is_some() {
                        return Err(syn::Error::new(span, "duplicate `nullable` in `#[js(..)]`"));
                    }
                    parsed.nullable = Some(span);
                }
                MethodJsEntry::Fallible(span) => {
                    if parsed.fallible.is_some() {
                        return Err(syn::Error::new(span, "duplicate `fallible` in `#[js(..)]`"));
                    }
                    parsed.fallible = Some(span);
                }
                MethodJsEntry::Variadic(span) => {
                    if parsed.variadic.is_some() {
                        return Err(syn::Error::new(span, "duplicate `variadic` in `#[js(..)]`"));
                    }
                    parsed.variadic = Some(span);
                }
                MethodJsEntry::Global(span) => {
                    if parsed.global.is_some() {
                        return Err(syn::Error::new(span, "duplicate `global` in `#[js(..)]`"));
                    }
                    parsed.global = Some(span);
                }
                MethodJsEntry::Module(span, value) => {
                    if parsed.module.is_some() {
                        return Err(syn::Error::new(span, "duplicate `module` in `#[js(..)]`"));
                    }
                    parsed.module = Some((span, value));
                }
            }
        }
    }

    Ok((parsed, kept_attrs))
}

fn parse_required_str(
    key_span: Span,
    input: ParseStream<'_>,
    message: &str,
) -> syn::Result<LitStr> {
    if !input.peek(Token![=]) {
        return Err(syn::Error::new(key_span, message));
    }
    input.parse::<Token![=]>()?;
    input.parse::<LitStr>()
}

fn reject_flag_value(key_span: Span, input: ParseStream<'_>, name: &str) -> syn::Result<()> {
    if input.peek(Token![=]) {
        return Err(syn::Error::new(
            key_span,
            format!("`{name}` takes no value"),
        ));
    }
    Ok(())
}

/// Expands a `js_bindings! { ... }` block containing any mix of free functions, `type`
/// declarations, and inherent `impl` blocks.
pub(crate) fn expand_bindings(bindings: &Bindings) -> syn::Result<TokenStream> {
    // Pass 1: parse all `type` attributes first so `impl Foo` blocks can inherit `Foo`'s
    // `module` / `js_name` regardless of declaration order inside the block.
    let mut type_registry = HashMap::<String, DeclaredTypeInfo>::new();
    let mut parsed_types = Vec::new();
    for item in &bindings.items {
        if let BindingItem::Type(binding_type) = item {
            let (type_attr, kept_attrs) = parse_type_attrs(&binding_type.attrs)?;
            type_registry.insert(
                binding_type.ident.to_string(),
                DeclaredTypeInfo {
                    module: type_attr.module.clone(),
                    js_name: type_attr.js_name.clone(),
                },
            );
            parsed_types.push((type_attr, kept_attrs));
        }
    }

    // Pass 2: expand every item in source order.
    let mut parsed_type_iter = parsed_types.into_iter();
    let mut out = TokenStream::new();
    for item in &bindings.items {
        match item {
            BindingItem::Fn(function) => {
                out.extend(marker(
                    &bindings.module,
                    &function.attrs,
                    &function.visibility,
                    &function.signature,
                )?);
            }
            BindingItem::Type(binding_type) => {
                let (type_attr, kept_attrs) = parsed_type_iter
                    .next()
                    .expect("pass 1 parsed every BindingItem::Type");
                out.extend(expand_binding_type(
                    binding_type,
                    &type_attr,
                    &kept_attrs,
                    bindings.crate_path.as_ref(),
                )?);
            }
            BindingItem::Impl(binding_impl) => {
                out.extend(expand_binding_impl(
                    binding_impl,
                    &bindings.module,
                    &type_registry,
                )?);
            }
        }
    }
    Ok(out)
}

/// Inspects existing `#[derive(..)]` attributes and returns `(has_clone, has_copy)`.
fn check_existing_clone_copy(attrs: &[&Attribute]) -> (bool, bool) {
    let mut has_clone = false;
    let mut has_copy = false;
    for attr in attrs {
        if !attr.path().is_ident("derive") {
            continue;
        }
        let Ok(paths) = attr.parse_args_with(Punctuated::<Path, Token![,]>::parse_terminated)
        else {
            continue;
        };
        for path in paths {
            if let Some(last) = path.segments.last() {
                if last.ident == "Clone" {
                    has_clone = true;
                } else if last.ident == "Copy" {
                    has_copy = true;
                }
            }
        }
    }
    (has_clone, has_copy)
}

/// Appends one predicate to an optional `where` clause.
fn where_clause_with_predicate(
    base: Option<&WhereClause>,
    predicate: WherePredicate,
) -> WhereClause {
    let mut clause = base.cloned().unwrap_or_else(|| syn::parse_quote!(where));
    clause.predicates.push(predicate);
    clause
}

/// Expands one `pub type Foo;` / `pub type Signal<T>;` declaration by delegating to
/// [`opaque::expand_opaque`] and emitting `Clone` / `Copy` without extraneous bounds on generics.
fn expand_binding_type(
    binding_type: &BindingType,
    type_attr: &TypeAttr,
    kept_attrs: &[&Attribute],
    block_crate_path: Option<&Path>,
) -> syn::Result<TokenStream> {
    let mut phantom_elems = Vec::<TokenStream>::new();
    let mut ts_type_params = Vec::<String>::new();
    for param in &binding_type.generics.params {
        match param {
            GenericParam::Type(tp) => {
                let ident = &tp.ident;
                phantom_elems.push(quote! { #ident });
                ts_type_params.push(strip_raw_ident(ident).to_owned());
            }
            GenericParam::Lifetime(lt) => {
                let lifetime = &lt.lifetime;
                phantom_elems.push(quote! { &#lifetime () });
            }
            GenericParam::Const(cp) => {
                return Err(syn::Error::new(
                    cp.span(),
                    "const generic parameters are not supported on opaque `type` declarations in \
                     `js_bindings!`",
                ));
            }
        }
    }

    let effective_crate = type_attr.crate_path.as_ref().or(block_crate_path);
    let rt = rt_support_path(effective_crate);
    let ident = &binding_type.ident;
    let raw_ident = strip_raw_ident(ident);

    // Default `ts` is the type name (or `js_name`, plus `<T, ..>` for generic types); explicit
    // `ts = ""` maps to branded opaque by omitting `ts` when delegating to `expand_opaque`.
    let ts_for_opaque: Option<String> = match type_attr.ts.as_deref() {
        Some("") => None,
        Some(explicit) => Some(explicit.to_owned()),
        None => {
            let base = type_attr.js_name.as_deref().unwrap_or(&raw_ident);
            if ts_type_params.is_empty() {
                Some(base.to_owned())
            } else {
                Some(format!("{base}<{}>", ts_type_params.join(", ")))
            }
        }
    };

    let mut opaque_parts = Vec::<TokenStream>::new();
    if let Some(ts) = ts_for_opaque {
        opaque_parts.push(quote! { ts = #ts });
    }
    if !type_attr.extends.is_empty() {
        let bases = &type_attr.extends;
        opaque_parts.push(quote! { extends(#(#bases),*) });
    }
    if let Some(path) = effective_crate {
        opaque_parts.push(quote! { crate = #path });
    }
    let opaque_attr = quote! { #(#opaque_parts),* };

    let vis = &binding_type.visibility;
    let is_generic = !binding_type.generics.params.is_empty();
    let (has_clone, has_copy) = check_existing_clone_copy(kept_attrs);

    let struct_tokens = if is_generic {
        let phantom_tuple = match phantom_elems.as_slice() {
            [single] => quote! { (#single,) },
            many => quote! { (#(#many),*) },
        };
        let generics = &binding_type.generics;
        let where_clause = &binding_type.generics.where_clause;
        quote! {
            #(#kept_attrs)*
            #vis struct #ident #generics (
                #rt::HostHandle,
                ::core::marker::PhantomData<fn() -> #phantom_tuple>,
            ) #where_clause;
        }
    } else {
        let derive_attr = match (has_clone, has_copy) {
            (true, true) => quote! {},
            (true, false) => quote! { #[derive(::core::marker::Copy)] },
            (false, true) => quote! { #[derive(::core::clone::Clone)] },
            (false, false) => quote! { #[derive(::core::clone::Clone, ::core::marker::Copy)] },
        };
        quote! {
            #(#kept_attrs)*
            #derive_attr
            #vis struct #ident(#rt::HostHandle);
        }
    };

    let mut expanded = opaque::expand_opaque(opaque_attr, struct_tokens)?;

    if is_generic {
        let (impl_generics, ty_generics, where_clause) = binding_type.generics.split_for_impl();
        if !has_clone {
            let clone_where = if has_copy {
                Some(where_clause_with_predicate(
                    where_clause,
                    syn::parse_quote!(Self: ::core::marker::Copy),
                ))
            } else {
                where_clause.cloned()
            };
            expanded.extend(quote! {
                impl #impl_generics ::core::clone::Clone for #ident #ty_generics #clone_where {
                    #[inline]
                    fn clone(&self) -> Self {
                        *self
                    }
                }
            });
        }
        if !has_copy {
            let copy_where = if has_clone {
                Some(where_clause_with_predicate(
                    where_clause,
                    syn::parse_quote!(Self: ::core::clone::Clone),
                ))
            } else {
                where_clause.cloned()
            };
            expanded.extend(quote! {
                impl #impl_generics ::core::marker::Copy for #ident #ty_generics #copy_where {}
            });
        }
    }

    Ok(expanded)
}

/// Extracts the trailing type identifier and whether the path is an unqualified single segment.
fn extract_impl_type_ident(self_ty: &Type) -> syn::Result<(&Ident, bool)> {
    let mut ty = self_ty;
    loop {
        ty = unwrap_type_group(ty);
        if let Type::Paren(paren) = ty {
            ty = &paren.elem;
        } else {
            break;
        }
    }
    let Type::Path(type_path) = ty else {
        return Err(syn::Error::new(
            self_ty.span(),
            "expected a named type path in `impl` inside `js_bindings!`",
        ));
    };
    if type_path.qself.is_some() {
        return Err(syn::Error::new(
            self_ty.span(),
            "expected a named type path in `impl` inside `js_bindings!`",
        ));
    }
    let Some(last) = type_path.path.segments.last() else {
        return Err(syn::Error::new(
            self_ty.span(),
            "expected a named type path in `impl` inside `js_bindings!`",
        ));
    };
    let is_local_ident =
        type_path.path.leading_colon.is_none() && type_path.path.segments.len() == 1;
    Ok((&last.ident, is_local_ident))
}

/// Shared context for expanding all methods inside one `impl Type { ... }` block.
struct ImplContext<'a> {
    type_ident: &'a Ident,
    self_ty: &'a Type,
    impl_generics: &'a Generics,
    js_name: String,
    rename_all: Option<RenameRule>,
    impl_module: Option<&'a ModuleOverride>,
    type_module: Option<&'a ModuleOverride>,
    block_module: &'a str,
}

/// Expands one inherent `impl Type { ... }` block inside `js_bindings!`.
fn expand_binding_impl(
    binding_impl: &BindingImpl,
    block_module: &str,
    type_registry: &HashMap<String, DeclaredTypeInfo>,
) -> syn::Result<TokenStream> {
    let (impl_attr, kept_attrs) = parse_impl_attrs(&binding_impl.attrs)?;
    // Touch `crate_path` intentionally: accepted and validated on `impl` for API symmetry.
    let _ = &impl_attr.crate_path;

    let (type_ident, is_local_ident) = extract_impl_type_ident(&binding_impl.self_ty)?;
    let declared_info = if is_local_ident {
        type_registry.get(&type_ident.to_string())
    } else {
        None
    };

    let js_name = impl_attr
        .js_name
        .clone()
        .or_else(|| declared_info.and_then(|info| info.js_name.clone()))
        .unwrap_or_else(|| strip_raw_ident(type_ident));

    let ctx = ImplContext {
        type_ident,
        self_ty: &binding_impl.self_ty,
        impl_generics: &binding_impl.generics,
        js_name,
        rename_all: impl_attr.rename_all,
        impl_module: impl_attr.module.as_ref(),
        type_module: declared_info.and_then(|info| info.module.as_ref()),
        block_module,
    };

    let mut expanded_methods = Vec::with_capacity(binding_impl.methods.len());
    for method in &binding_impl.methods {
        expanded_methods.push(expand_impl_method(method, &ctx)?);
    }

    let (impl_generics, _, where_clause) = binding_impl.generics.split_for_impl();
    let self_ty = &binding_impl.self_ty;
    Ok(quote! {
        #(#kept_attrs)*
        #[allow(unexpected_cfgs, reason = "mires target cfg is supplied by cargo-mires")]
        impl #impl_generics #self_ty #where_clause {
            #(#expanded_methods)*
        }
    })
}

fn explicit_or(
    span: Span,
    explicit: Option<&str>,
    label: &str,
    fallback: String,
) -> syn::Result<String> {
    if let Some(name) = explicit {
        require_non_empty(span, name, label)?;
        Ok(name.to_owned())
    } else {
        Ok(fallback)
    }
}

/// Resolves a method that has a `self` receiver into `(Shape, Option<String>)`.
fn resolve_instance_shape(
    attr_shape: Option<&(Span, MethodShapeKind, Option<String>)>,
    raw_fn: &str,
    non_receiver_args: usize,
    inputs_span: Span,
    rename_all: Option<RenameRule>,
) -> syn::Result<(Shape, Option<String>)> {
    let rename = |name: &str| match rename_all {
        Some(rule) => rule.apply(name),
        None => name.to_owned(),
    };

    match attr_shape {
        None => Ok((Shape::Method, Some(rename(raw_fn)))),
        Some((span, MethodShapeKind::Constructor, _)) => Err(syn::Error::new(
            *span,
            "`constructor` cannot take a `self` receiver",
        )),
        Some((span, MethodShapeKind::StaticGetter, _)) => Err(syn::Error::new(
            *span,
            "`static_getter` cannot take a `self` receiver; use `getter` for an instance \
             property getter",
        )),
        Some((span, MethodShapeKind::StaticSetter, _)) => Err(syn::Error::new(
            *span,
            "`static_setter` cannot take a `self` receiver; use `setter` for an instance \
             property setter",
        )),
        Some((span, MethodShapeKind::StaticMethod, _)) => Err(syn::Error::new(
            *span,
            "`static_method` cannot take a `self` receiver; use `method` for an instance method",
        )),
        Some((span, MethodShapeKind::Call, _)) => Err(syn::Error::new(
            *span,
            "`call` cannot take a `self` receiver; use `method` for an instance method",
        )),
        Some((span, MethodShapeKind::Method, explicit)) => {
            let target = explicit_or(*span, explicit.as_deref(), "method", rename(raw_fn))?;
            Ok((Shape::Method, Some(target)))
        }
        Some((span, kind @ (MethodShapeKind::Getter | MethodShapeKind::Get), explicit)) => {
            if non_receiver_args != 0 {
                return Err(syn::Error::new(
                    inputs_span,
                    "a property getter takes no arguments other than `self`",
                ));
            }
            let target = explicit_or(*span, explicit.as_deref(), kind.label(), rename(raw_fn))?;
            Ok((Shape::Get, Some(target)))
        }
        Some((span, kind @ (MethodShapeKind::Setter | MethodShapeKind::Set), explicit)) => {
            if non_receiver_args != 1 {
                return Err(syn::Error::new(
                    inputs_span,
                    "a property setter takes `self` and exactly 1 value argument",
                ));
            }
            let fallback = rename(strip_set_prefix(raw_fn));
            let target = explicit_or(*span, explicit.as_deref(), kind.label(), fallback)?;
            Ok((Shape::Set, Some(target)))
        }
        Some((_, kind @ (MethodShapeKind::Index | MethodShapeKind::Has), explicit)) => {
            if non_receiver_args != 1 {
                return Err(syn::Error::new(
                    inputs_span,
                    format!("`{}` takes `self` and exactly 1 key argument", kind.label()),
                ));
            }
            let wire_shape = if *kind == MethodShapeKind::Index {
                Shape::Index
            } else {
                Shape::Has
            };
            Ok((wire_shape, explicit.clone()))
        }
        Some((_, MethodShapeKind::IndexSet, explicit)) => {
            if non_receiver_args != 2 {
                return Err(syn::Error::new(
                    inputs_span,
                    "`index_set` takes `self`, a key argument, and a value argument",
                ));
            }
            Ok((Shape::IndexSet, explicit.clone()))
        }
        Some((_, MethodShapeKind::ComputedMethod, explicit)) => {
            Ok((Shape::ComputedMethod, explicit.clone()))
        }
    }
}

/// Resolves a method with no `self` receiver (constructor or static member) into `(Shape, Option<String>)`.
fn resolve_static_shape(
    attr_shape: Option<&(Span, MethodShapeKind, Option<String>)>,
    raw_fn: &str,
    non_receiver_args: usize,
    inputs_span: Span,
    ctx: &ImplContext<'_>,
) -> syn::Result<(Shape, Option<String>)> {
    let rename = |name: &str| match ctx.rename_all {
        Some(rule) => rule.apply(name),
        None => name.to_owned(),
    };

    match attr_shape {
        None => Ok((
            Shape::Call,
            Some(format!("{}.{}", ctx.js_name, rename(raw_fn))),
        )),
        Some((span, MethodShapeKind::Constructor, explicit)) => {
            let target = explicit_or(
                *span,
                explicit.as_deref(),
                "constructor",
                ctx.js_name.clone(),
            )?;
            Ok((Shape::New, Some(target)))
        }
        Some((span, MethodShapeKind::Method, _)) => Err(syn::Error::new(
            *span,
            "`method` inside `impl` requires a `self` receiver; use `static_method` or `call` \
             for static methods",
        )),
        Some((span, MethodShapeKind::Getter, _)) => Err(syn::Error::new(
            *span,
            "`getter` requires a `self` receiver; use `static_getter` for a static property \
             getter",
        )),
        Some((span, MethodShapeKind::Setter, _)) => Err(syn::Error::new(
            *span,
            "`setter` requires a `self` receiver; use `static_setter` for a static property \
             setter",
        )),
        Some((
            span,
            kind @ (MethodShapeKind::Index
            | MethodShapeKind::IndexSet
            | MethodShapeKind::Has
            | MethodShapeKind::ComputedMethod),
            _,
        )) => Err(syn::Error::new(
            *span,
            format!(
                "`{}` inside `impl` requires a `self` receiver",
                kind.label()
            ),
        )),
        Some((span, MethodShapeKind::Get, explicit)) => {
            let Some(name) = explicit else {
                return Err(syn::Error::new(
                    *span,
                    "`get` without a `self` receiver requires an explicit path like \
                     `#[js(get = \"Type.prop\")]`, or use `#[js(static_getter)]`",
                ));
            };
            require_non_empty(*span, name, "get")?;
            if non_receiver_args != 0 {
                return Err(syn::Error::new(
                    inputs_span,
                    "a static property getter takes no arguments",
                ));
            }
            Ok((Shape::Get, Some(name.clone())))
        }
        Some((span, MethodShapeKind::StaticGetter, explicit)) => {
            if non_receiver_args != 0 {
                return Err(syn::Error::new(
                    inputs_span,
                    "a static property getter takes no arguments",
                ));
            }
            let member = explicit_or(*span, explicit.as_deref(), "static_getter", rename(raw_fn))?;
            Ok((Shape::Get, Some(format!("{}.{member}", ctx.js_name))))
        }
        Some((span, MethodShapeKind::Set, explicit)) => {
            let Some(name) = explicit else {
                return Err(syn::Error::new(
                    *span,
                    "`set` without a `self` receiver requires an explicit path like \
                     `#[js(set = \"Type.prop\")]`, or use `#[js(static_setter)]`",
                ));
            };
            require_non_empty(*span, name, "set")?;
            if non_receiver_args != 1 {
                return Err(syn::Error::new(
                    inputs_span,
                    "a static property setter takes exactly 1 value argument",
                ));
            }
            Ok((Shape::Set, Some(name.clone())))
        }
        Some((span, MethodShapeKind::StaticSetter, explicit)) => {
            if non_receiver_args != 1 {
                return Err(syn::Error::new(
                    inputs_span,
                    "a static property setter takes exactly 1 value argument",
                ));
            }
            let fallback = rename(strip_set_prefix(raw_fn));
            let member = explicit_or(*span, explicit.as_deref(), "static_setter", fallback)?;
            Ok((Shape::Set, Some(format!("{}.{member}", ctx.js_name))))
        }
        Some((span, MethodShapeKind::StaticMethod, explicit)) => {
            let member = explicit_or(*span, explicit.as_deref(), "static_method", rename(raw_fn))?;
            Ok((Shape::Call, Some(format!("{}.{member}", ctx.js_name))))
        }
        Some((span, MethodShapeKind::Call, explicit)) => {
            let fallback = format!("{}.{}", ctx.js_name, rename(raw_fn));
            let target = explicit_or(*span, explicit.as_deref(), "call", fallback)?;
            Ok((Shape::Call, Some(target)))
        }
    }
}

/// Resolves a method's `#[js(..)]` attribute, receiver presence, and argument count into the
/// exact [`JsAttr`] passed to [`inline_marker`].
fn resolve_method_spec(
    attr: &MethodAttr,
    fn_ident: &Ident,
    has_receiver: bool,
    non_receiver_args: usize,
    inputs_span: Span,
    ctx: &ImplContext<'_>,
) -> syn::Result<JsAttr> {
    let raw_fn_owned = strip_raw_ident(fn_ident);
    let raw_fn = raw_fn_owned.as_str();

    let (shape, name) = if has_receiver {
        resolve_instance_shape(
            attr.shape.as_ref(),
            raw_fn,
            non_receiver_args,
            inputs_span,
            ctx.rename_all,
        )?
    } else {
        resolve_static_shape(
            attr.shape.as_ref(),
            raw_fn,
            non_receiver_args,
            inputs_span,
            ctx,
        )?
    };

    if let Some(span) = attr.variadic {
        if !shape.supports_variadic() {
            return Err(syn::Error::new(
                span,
                "`variadic` applies only to `call`, `new`, `method` or `computed_method`",
            ));
        }
    }

    let (global, module_override) = if has_receiver {
        if let Some(span) = attr.global {
            return Err(syn::Error::new(
                span,
                "`global` cannot be used on an instance method taking `self`",
            ));
        }
        if let Some((span, _)) = &attr.module {
            return Err(syn::Error::new(
                *span,
                "`module` cannot be used on an instance method taking `self`",
            ));
        }
        (false, None)
    } else {
        let method_override = ModuleOverride::from_flags(attr.global, attr.module.clone())?;
        let effective = resolve_module(
            method_override.as_ref(),
            ctx.impl_module,
            ctx.type_module,
            ctx.block_module,
        );
        if effective.is_empty() {
            (true, None)
        } else {
            (false, Some(effective.to_owned()))
        }
    };

    Ok(JsAttr {
        shape,
        name,
        nullable: attr.nullable.is_some(),
        fallible: attr.fallible.is_some(),
        global,
        variadic: attr.variadic.is_some(),
        module: module_override,
    })
}

/// Expands one method inside `impl Type { ... }` into an `#[inline]` inherent method delegating
/// to a private inline marker function emitted via [`inline_marker`].
fn expand_impl_method(method: &BindingMethod, ctx: &ImplContext<'_>) -> syn::Result<TokenStream> {
    let (method_attr, kept_attrs) = parse_method_attrs(&method.attrs)?;
    let sig = &method.signature;

    if let Some(constness) = sig.constness {
        return Err(syn::Error::new(
            constness.span(),
            "`const fn` is not supported inside `js_bindings! { impl ... }`",
        ));
    }
    if let Some(asyncness) = sig.asyncness {
        return Err(syn::Error::new(
            asyncness.span(),
            "`async fn` is not supported in `js_bindings!`; return `Promise` or \
             `TypedPromise<T>` instead",
        ));
    }
    if let Some(abi) = &sig.abi {
        return Err(syn::Error::new(
            abi.span(),
            "`extern` ABI is not supported inside `js_bindings! { impl ... }`",
        ));
    }
    if let Some(variadic) = &sig.variadic {
        return Err(syn::Error::new(
            variadic.span(),
            "C variadic parameters are not supported; use `#[js(variadic)]` with a slice or \
             `JsArray` parameter",
        ));
    }

    let mut outer_sig = sig.clone();
    let mut marker_inputs: Punctuated<FnArg, Token![,]> = Punctuated::new();
    let mut call_args = Vec::<TokenStream>::new();
    let mut used_param_names = BTreeSet::<String>::new();
    let mut has_receiver = false;
    let mut non_receiver_args = 0usize;
    let mut has_impl_trait_param = false;

    for (index, input) in outer_sig.inputs.iter_mut().enumerate() {
        match input {
            FnArg::Receiver(receiver) => {
                if receiver.colon_token.is_some() {
                    return Err(syn::Error::new(
                        receiver.span(),
                        "custom `self` receiver types are not supported in `js_bindings!` impl \
                         methods; use `&self`, `&mut self`, or `self`",
                    ));
                }
                has_receiver = true;
                let (js_attrs, other_attrs) = split_js_attrs(&receiver.attrs);
                receiver.attrs = other_attrs;
                if receiver.reference.is_none() {
                    receiver.mutability = None;
                }
                let self_ty = ctx.self_ty;
                let this_param: FnArg = syn::parse_quote! {
                    #(#js_attrs)*
                    __mires_this: #self_ty
                };
                marker_inputs.push(this_param);
                if receiver.reference.is_some() {
                    call_args.push(quote! { *self });
                } else {
                    call_args.push(quote! { self });
                }
            }
            FnArg::Typed(pat_type) => {
                let arg_index = non_receiver_args;
                non_receiver_args += 1;

                let (js_attrs, other_attrs) = split_js_attrs(&pat_type.attrs);
                pat_type.attrs = other_attrs;

                let call_ident = match pat_type.pat.as_mut() {
                    Pat::Ident(pat_ident)
                        if pat_ident.subpat.is_none() && pat_ident.by_ref.is_none() =>
                    {
                        pat_ident.mutability = None;
                        used_param_names.insert(pat_ident.ident.to_string());
                        pat_ident.ident.clone()
                    }
                    _ => {
                        let synthetic = format_ident!("__mires_arg{arg_index}");
                        *pat_type.pat = syn::parse_quote!(#synthetic);
                        used_param_names.insert(synthetic.to_string());
                        synthetic
                    }
                };
                call_args.push(quote! { #call_ident });

                let mut marker_ty = (*pat_type.ty).clone();
                replace_self_type(&mut marker_ty, ctx.self_ty);
                if type_contains_impl_trait(&marker_ty) {
                    has_impl_trait_param = true;
                }
                let marker_param_ident = format_ident!("__mires_p{index}");
                let marker_param: FnArg = syn::parse_quote! {
                    #(#js_attrs)*
                    #marker_param_ident: #marker_ty
                };
                marker_inputs.push(marker_param);
            }
        }
    }

    let js_attr = resolve_method_spec(
        &method_attr,
        &sig.ident,
        has_receiver,
        non_receiver_args,
        sig.inputs.span(),
        ctx,
    )?;

    let marker_ident = choose_marker_ident(&used_param_names);
    let (marker_generics, turbofish_args) =
        combine_generics(ctx.impl_generics, &sig.generics, ctx.self_ty);

    let mut marker_output = sig.output.clone();
    if let ReturnType::Type(_, ret_ty) = &mut marker_output {
        replace_self_type(ret_ty, ctx.self_ty);
    }

    let marker_sig = Signature {
        constness: None,
        asyncness: None,
        unsafety: None,
        abi: None,
        fn_token: sig.fn_token,
        ident: marker_ident.clone(),
        generics: marker_generics,
        paren_token: sig.paren_token,
        inputs: marker_inputs,
        variadic: None,
        output: marker_output,
    };

    let display_name = format!(
        "{}::{}",
        strip_raw_ident(ctx.type_ident),
        strip_raw_ident(&sig.ident)
    );
    let marker_fn = inline_marker("", js_attr, &marker_sig, &display_name)?;

    let call_expr = if !turbofish_args.is_empty() && !has_impl_trait_param {
        quote! { #marker_ident::<#(#turbofish_args),*>(#(#call_args),*) }
    } else {
        quote! { #marker_ident(#(#call_args),*) }
    };

    let inline_attr = if kept_attrs.iter().any(|attr| attr.path().is_ident("inline")) {
        quote! {}
    } else {
        quote! { #[inline] }
    };
    let vis = &method.visibility;

    Ok(quote! {
        #(#kept_attrs)*
        #inline_attr
        #vis #outer_sig {
            #marker_fn
            #call_expr
        }
    })
}

fn split_js_attrs(attrs: &[Attribute]) -> (Vec<Attribute>, Vec<Attribute>) {
    let mut js_attrs = Vec::new();
    let mut other_attrs = Vec::new();
    for attr in attrs {
        if attr.path().is_ident("js") {
            js_attrs.push(attr.clone());
        } else {
            other_attrs.push(attr.clone());
        }
    }
    (js_attrs, other_attrs)
}

fn choose_marker_ident(used_param_names: &BTreeSet<String>) -> Ident {
    let mut candidate = String::from("__mires_bind");
    while used_param_names.contains(&candidate) {
        candidate.push('_');
    }
    Ident::new(&candidate, Span::call_site())
}

/// Combines `impl` generics and method generics into one marker `Generics` list (placing
/// lifetimes before type/const parameters) and returns the type/const turbofish argument idents.
fn combine_generics(
    impl_generics: &Generics,
    method_generics: &Generics,
    self_ty: &Type,
) -> (Generics, Vec<Ident>) {
    let mut lifetimes = Vec::<GenericParam>::new();
    let mut non_lifetimes = Vec::<GenericParam>::new();
    let mut turbofish_args = Vec::<Ident>::new();

    for param in impl_generics
        .params
        .iter()
        .chain(method_generics.params.iter())
    {
        match param {
            GenericParam::Lifetime(lt) => lifetimes.push(GenericParam::Lifetime(lt.clone())),
            GenericParam::Type(tp) => {
                let mut cleaned = tp.clone();
                cleaned.eq_token = None;
                cleaned.default = None;
                for bound in &mut cleaned.bounds {
                    replace_self_in_bound(bound, self_ty);
                }
                turbofish_args.push(cleaned.ident.clone());
                non_lifetimes.push(GenericParam::Type(cleaned));
            }
            GenericParam::Const(cp) => {
                let mut cleaned = cp.clone();
                cleaned.eq_token = None;
                cleaned.default = None;
                replace_self_type(&mut cleaned.ty, self_ty);
                turbofish_args.push(cleaned.ident.clone());
                non_lifetimes.push(GenericParam::Const(cleaned));
            }
        }
    }

    let mut params = Punctuated::new();
    for param in lifetimes.into_iter().chain(non_lifetimes) {
        params.push(param);
    }

    let mut predicates = Punctuated::new();
    for clause in [
        impl_generics.where_clause.as_ref(),
        method_generics.where_clause.as_ref(),
    ]
    .into_iter()
    .flatten()
    {
        for predicate in &clause.predicates {
            let mut updated = predicate.clone();
            replace_self_in_where_predicate(&mut updated, self_ty);
            predicates.push(updated);
        }
    }

    let where_clause = if predicates.is_empty() {
        None
    } else {
        Some(WhereClause {
            where_token: Token![where](Span::call_site()),
            predicates,
        })
    };

    let has_params = !params.is_empty();
    let generics = Generics {
        lt_token: has_params.then(|| Token![<](Span::call_site())),
        params,
        gt_token: has_params.then(|| Token![>](Span::call_site())),
        where_clause,
    };

    (generics, turbofish_args)
}

/// Rewrites `Self` type occurrences inside `ty` to `self_ty` so inner marker functions (which
/// cannot name an enclosing `impl`'s `Self`) compile cleanly.
fn replace_self_type(ty: &mut Type, self_ty: &Type) {
    match ty {
        Type::Path(type_path) => {
            if type_path.qself.is_none()
                && type_path.path.leading_colon.is_none()
                && type_path.path.segments.len() == 1
                && type_path.path.segments[0].ident == "Self"
                && matches!(type_path.path.segments[0].arguments, PathArguments::None)
            {
                *ty = self_ty.clone();
                return;
            }
            if type_path.qself.is_none()
                && type_path.path.leading_colon.is_none()
                && type_path.path.segments.len() > 1
                && type_path
                    .path
                    .segments
                    .first()
                    .is_some_and(|seg| seg.ident == "Self")
            {
                let mut rest_segments: Punctuated<syn::PathSegment, Token![::]> = Punctuated::new();
                for seg in type_path.path.segments.iter().skip(1) {
                    let mut seg = seg.clone();
                    replace_self_in_path_arguments(&mut seg.arguments, self_ty);
                    rest_segments.push(seg);
                }
                *ty = syn::parse_quote!(<#self_ty>::#rest_segments);
                return;
            }
            if let Some(qself) = &mut type_path.qself {
                replace_self_type(&mut qself.ty, self_ty);
            }
            for seg in &mut type_path.path.segments {
                replace_self_in_path_arguments(&mut seg.arguments, self_ty);
            }
        }
        Type::Reference(reference) => replace_self_type(&mut reference.elem, self_ty),
        Type::Slice(slice) => replace_self_type(&mut slice.elem, self_ty),
        Type::Array(array) => replace_self_type(&mut array.elem, self_ty),
        Type::Ptr(ptr) => replace_self_type(&mut ptr.elem, self_ty),
        Type::Paren(paren) => replace_self_type(&mut paren.elem, self_ty),
        Type::Group(group) => replace_self_type(&mut group.elem, self_ty),
        Type::Tuple(tuple) => {
            for elem in &mut tuple.elems {
                replace_self_type(elem, self_ty);
            }
        }
        Type::BareFn(bare_fn) => {
            for arg in &mut bare_fn.inputs {
                replace_self_type(&mut arg.ty, self_ty);
            }
            if let ReturnType::Type(_, ret) = &mut bare_fn.output {
                replace_self_type(ret, self_ty);
            }
        }
        Type::ImplTrait(impl_trait) => {
            for bound in &mut impl_trait.bounds {
                replace_self_in_bound(bound, self_ty);
            }
        }
        Type::TraitObject(trait_object) => {
            for bound in &mut trait_object.bounds {
                replace_self_in_bound(bound, self_ty);
            }
        }
        _ => {}
    }
}

fn replace_self_in_path_arguments(args: &mut PathArguments, self_ty: &Type) {
    match args {
        PathArguments::AngleBracketed(bracketed) => {
            for arg in &mut bracketed.args {
                match arg {
                    GenericArgument::Type(inner) => replace_self_type(inner, self_ty),
                    GenericArgument::AssocType(assoc) => replace_self_type(&mut assoc.ty, self_ty),
                    GenericArgument::Constraint(constraint) => {
                        for bound in &mut constraint.bounds {
                            replace_self_in_bound(bound, self_ty);
                        }
                    }
                    _ => {}
                }
            }
        }
        PathArguments::Parenthesized(paren) => {
            for input in &mut paren.inputs {
                replace_self_type(input, self_ty);
            }
            if let ReturnType::Type(_, ret) = &mut paren.output {
                replace_self_type(ret, self_ty);
            }
        }
        PathArguments::None => {}
    }
}

fn replace_self_in_bound(bound: &mut TypeParamBound, self_ty: &Type) {
    if let TypeParamBound::Trait(trait_bound) = bound {
        for seg in &mut trait_bound.path.segments {
            replace_self_in_path_arguments(&mut seg.arguments, self_ty);
        }
    }
}

fn replace_self_in_where_predicate(predicate: &mut WherePredicate, self_ty: &Type) {
    if let WherePredicate::Type(pred_ty) = predicate {
        replace_self_type(&mut pred_ty.bounded_ty, self_ty);
        for bound in &mut pred_ty.bounds {
            replace_self_in_bound(bound, self_ty);
        }
    }
}

/// Whether `ty` contains an `impl Trait` in argument position (disallowing turbofish on calls).
fn type_contains_impl_trait(ty: &Type) -> bool {
    match ty {
        Type::ImplTrait(_) => true,
        Type::Reference(r) => type_contains_impl_trait(&r.elem),
        Type::Slice(s) => type_contains_impl_trait(&s.elem),
        Type::Array(a) => type_contains_impl_trait(&a.elem),
        Type::Ptr(p) => type_contains_impl_trait(&p.elem),
        Type::Paren(p) => type_contains_impl_trait(&p.elem),
        Type::Group(g) => type_contains_impl_trait(&g.elem),
        Type::Tuple(t) => t.elems.iter().any(type_contains_impl_trait),
        Type::Path(tp) => tp.path.segments.iter().any(|seg| match &seg.arguments {
            PathArguments::AngleBracketed(ab) => ab.args.iter().any(|arg| match arg {
                GenericArgument::Type(inner) => type_contains_impl_trait(inner),
                GenericArgument::AssocType(assoc) => type_contains_impl_trait(&assoc.ty),
                _ => false,
            }),
            PathArguments::Parenthesized(p) => {
                p.inputs.iter().any(type_contains_impl_trait)
                    || matches!(&p.output, ReturnType::Type(_, ret) if type_contains_impl_trait(ret))
            }
            PathArguments::None => false,
        }),
        _ => false,
    }
}

fn strip_raw_ident(ident: &Ident) -> String {
    let text = ident.to_string();
    text.strip_prefix("r#").unwrap_or(&text).to_owned()
}

fn strip_set_prefix(name: &str) -> &str {
    name.strip_prefix("set_")
        .filter(|rest| !rest.is_empty())
        .unwrap_or(name)
}

fn require_non_empty(span: Span, value: &str, attr_name: &str) -> syn::Result<()> {
    if value.is_empty() {
        return Err(syn::Error::new(
            span,
            format!("`{attr_name}` name must not be empty"),
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use mires_marker_abi::descriptor::{Descriptor, Fact, ReturnKind, Root, RootSpec, Shape, Slot};

    use super::*;

    fn expand_str(source: &str) -> Result<String, String> {
        let bindings: Bindings = syn::parse_str(source).map_err(|err| err.to_string())?;
        expand_bindings(&bindings)
            .map(|tokens| tokens.to_string())
            .map_err(|err| err.to_string())
    }

    /// Extracts every `rcgjs.ext.*` link_section descriptor emitted in `expanded` and decodes it.
    fn extract_descriptors(expanded: &str) -> Vec<(String, Descriptor)> {
        let mut results = Vec::new();
        let mut rest = expanded;
        while let Some(idx) = rest.find(mires_marker_abi::descriptor::PREFIX) {
            let tail = &rest[idx..];
            let end = tail.find('"').expect("descriptor ends at closing quote");
            let full = &tail[..end];
            let body = full
                .strip_prefix(mires_marker_abi::descriptor::PREFIX)
                .expect("prefix matches");
            let decoded = Descriptor::decode(body).expect("emitted descriptor decodes cleanly");
            results.push((full.to_owned(), decoded));
            rest = &tail[end..];
        }
        results
    }

    /// Verifies that no `unsafe` token appears outside `cfg_attr (mires , unsafe (link_section = ...))`.
    fn assert_no_unsafe_outside_link_section(expanded: &str) {
        let scrubbed = expanded.replace("cfg_attr (mires , unsafe (link_section =", "");
        assert!(
            !scrubbed.contains("unsafe"),
            "unexpected `unsafe` token outside cfg_attr(mires, unsafe(link_section = ...)):\n{expanded}"
        );
    }

    #[test]
    fn full_chart_type_and_impl_with_module_header() {
        let expanded = expand_str(
            r#"
            module = "chart.js";

            /// A Chart.js instance handle.
            #[js(ts = "Chart", extends = BaseWidget)]
            pub type Chart;

            impl Chart {
                /// Constructs a new Chart.
                #[js(constructor)]
                pub fn new(target: JsValue, config: JsValue) -> Chart;

                #[js(constructor = "Chart")]
                pub fn from_canvas(canvas: JsValue) -> Self;

                #[js(new = "Chart")]
                pub fn with_opts(opts: JsValue) -> Self;

                /// Resizes the chart.
                pub fn resize(&self, width: f64, height: f64);

                #[js(method = "toBase64Image")]
                pub fn to_data_url(&self) -> JsString;

                #[js(method = "push", variadic)]
                pub fn push_datasets(&self, datasets: &[JsValue]) -> usize;

                #[js(getter)]
                pub fn title(&self) -> JsString;

                #[js(getter = "canvas", nullable)]
                pub fn maybe_canvas(&self) -> Option<JsValue>;

                #[js(setter)]
                pub fn set_title(&self, value: &str);

                #[js(set = "width")]
                pub fn set_w(&mut self, value: f64);

                #[js(index)]
                pub fn at(&self, idx: usize) -> JsValue;

                #[js(index_set)]
                pub fn set_at(&self, idx: usize, value: JsValue);

                pub fn register(plugin: JsValue);

                #[js(static_method = "getChart")]
                pub fn lookup(id: &str) -> Option<Chart>;

                #[js(call = "Chart.unregister")]
                pub fn unregister(plugin: JsValue);

                #[js(static_getter)]
                pub fn version() -> JsString;

                #[js(static_getter = "defaults")]
                pub fn default_config() -> JsValue;

                #[js(get = "Chart.overrides")]
                pub fn overrides() -> JsValue;

                #[js(static_setter)]
                pub fn set_defaults(value: JsValue);
            }
            "#,
        )
        .unwrap();

        syn::parse_file(&expanded).expect("expanded Chart bindings parse as valid Rust");
        assert_no_unsafe_outside_link_section(&expanded);

        // Type expansion checks (delegated to #[js_opaque] + Clone/Copy).
        assert!(expanded.contains("# [repr (transparent)]"), "{expanded}");
        assert!(
            expanded.contains("# [derive (:: core :: clone :: Clone , :: core :: marker :: Copy)]"),
            "{expanded}"
        );
        assert!(
            expanded.contains("pub struct Chart (:: mires :: __export :: HostHandle) ;"),
            "{expanded}"
        );
        assert!(
            expanded.contains(r#"pub const __MIRES_TS_TYPE : & 'static str = "Chart" ;"#),
            "{expanded}"
        );
        assert!(
            expanded.contains("From < Chart > for BaseWidget"),
            "{expanded}"
        );
        assert!(
            expanded.contains("From < Chart > for :: mires :: __export :: JsValue"),
            "{expanded}"
        );

        // `Self` rewritten to `Chart` inside inner markers.
        assert!(
            expanded.contains("fn __mires_bind (__mires_p0 : JsValue) -> Chart"),
            "{expanded}"
        );

        // Docs and #[inline] preserved on wrapper methods.
        assert!(expanded.contains("Constructs a new Chart."), "{expanded}");
        assert!(expanded.contains("# [inline]"), "{expanded}");

        let descriptors = extract_descriptors(&expanded);
        assert_eq!(descriptors.len(), 19, "{descriptors:#?}");

        struct ExpectedDesc {
            shape: Shape,
            ret: ReturnKind,
            root: Root,
            module: Option<&'static str>,
            variadic: bool,
            name: &'static str,
        }
        let expected = [
            ExpectedDesc {
                shape: Shape::New,
                ret: ReturnKind::Plain,
                root: Root::Module,
                module: Some("chart.js"),
                variadic: false,
                name: "Chart",
            },
            ExpectedDesc {
                shape: Shape::New,
                ret: ReturnKind::Plain,
                root: Root::Module,
                module: Some("chart.js"),
                variadic: false,
                name: "Chart",
            },
            ExpectedDesc {
                shape: Shape::New,
                ret: ReturnKind::Plain,
                root: Root::Module,
                module: Some("chart.js"),
                variadic: false,
                name: "Chart",
            },
            ExpectedDesc {
                shape: Shape::Method,
                ret: ReturnKind::Plain,
                root: Root::Argument,
                module: None,
                variadic: false,
                name: "resize",
            },
            ExpectedDesc {
                shape: Shape::Method,
                ret: ReturnKind::Plain,
                root: Root::Argument,
                module: None,
                variadic: false,
                name: "toBase64Image",
            },
            ExpectedDesc {
                shape: Shape::Method,
                ret: ReturnKind::Plain,
                root: Root::Argument,
                module: None,
                variadic: true,
                name: "push",
            },
            ExpectedDesc {
                shape: Shape::Get,
                ret: ReturnKind::Plain,
                root: Root::Argument,
                module: None,
                variadic: false,
                name: "title",
            },
            ExpectedDesc {
                shape: Shape::Get,
                ret: ReturnKind::Nullable,
                root: Root::Argument,
                module: None,
                variadic: false,
                name: "canvas",
            },
            ExpectedDesc {
                shape: Shape::Set,
                ret: ReturnKind::Plain,
                root: Root::Argument,
                module: None,
                variadic: false,
                name: "title",
            },
            ExpectedDesc {
                shape: Shape::Set,
                ret: ReturnKind::Plain,
                root: Root::Argument,
                module: None,
                variadic: false,
                name: "width",
            },
            ExpectedDesc {
                shape: Shape::Index,
                ret: ReturnKind::Plain,
                root: Root::Argument,
                module: None,
                variadic: false,
                name: "",
            },
            ExpectedDesc {
                shape: Shape::IndexSet,
                ret: ReturnKind::Plain,
                root: Root::Argument,
                module: None,
                variadic: false,
                name: "",
            },
            ExpectedDesc {
                shape: Shape::Call,
                ret: ReturnKind::Plain,
                root: Root::Module,
                module: Some("chart.js"),
                variadic: false,
                name: "Chart.register",
            },
            ExpectedDesc {
                shape: Shape::Call,
                ret: ReturnKind::Plain,
                root: Root::Module,
                module: Some("chart.js"),
                variadic: false,
                name: "Chart.getChart",
            },
            ExpectedDesc {
                shape: Shape::Call,
                ret: ReturnKind::Plain,
                root: Root::Module,
                module: Some("chart.js"),
                variadic: false,
                name: "Chart.unregister",
            },
            ExpectedDesc {
                shape: Shape::Get,
                ret: ReturnKind::Plain,
                root: Root::Module,
                module: Some("chart.js"),
                variadic: false,
                name: "Chart.version",
            },
            ExpectedDesc {
                shape: Shape::Get,
                ret: ReturnKind::Plain,
                root: Root::Module,
                module: Some("chart.js"),
                variadic: false,
                name: "Chart.defaults",
            },
            ExpectedDesc {
                shape: Shape::Get,
                ret: ReturnKind::Plain,
                root: Root::Module,
                module: Some("chart.js"),
                variadic: false,
                name: "Chart.overrides",
            },
            ExpectedDesc {
                shape: Shape::Set,
                ret: ReturnKind::Plain,
                root: Root::Module,
                module: Some("chart.js"),
                variadic: false,
                name: "Chart.defaults",
            },
        ];

        for (i, ((raw, desc), exp)) in descriptors.iter().zip(expected.iter()).enumerate() {
            assert_eq!(desc.shape, exp.shape, "method #{i}: {raw}");
            assert_eq!(desc.return_kind, exp.ret, "method #{i}: {raw}");
            assert_eq!(desc.root(), exp.root, "method #{i}: {raw}");
            assert_eq!(desc.module(), exp.module, "method #{i}: {raw}");
            assert_eq!(desc.variadic, exp.variadic, "method #{i}: {raw}");
            assert_eq!(desc.name, exp.name, "method #{i}: {raw}");
        }
    }

    #[test]
    fn module_inheritance_per_type_impl_and_browser_global() {
        let expanded = expand_str(
            r#"
            module = "default-pkg";

            // Inherits block module ("default-pkg")
            pub type Alpha;

            // Overrides with per-type module ("chart.js")
            #[js(module = "chart.js")]
            pub type Chart;

            // Explicitly clears block module to browser global
            #[js(global)]
            pub type URL;

            impl Alpha {
                #[js(constructor)]
                pub fn new() -> Self;
            }

            impl Chart {
                #[js(constructor)]
                pub fn new(el: JsValue) -> Self;

                pub fn register(p: JsValue);

                // Method-level `global` overrides type module
                #[js(global, static_getter)]
                pub fn global_flag() -> bool;
            }

            impl URL {
                #[js(constructor)]
                pub fn new(input: &str) -> Self;

                #[js(static_method = "canParse")]
                pub fn can_parse(input: &str) -> bool;

                #[js(static_getter)]
                pub fn version() -> JsString;
            }

            // Impl-level module overrides type-level module
            #[js(module = "custom-chart", js_name = "ChartJS")]
            impl Chart {
                #[js(constructor)]
                pub fn from_custom() -> Self;
            }
            "#,
        )
        .unwrap();

        syn::parse_file(&expanded).expect("module inheritance expansion parses as valid Rust");
        assert_no_unsafe_outside_link_section(&expanded);

        let descriptors = extract_descriptors(&expanded);
        assert_eq!(descriptors.len(), 8, "{descriptors:#?}");

        // Alpha::new -> default-pkg
        assert_eq!(
            descriptors[0].1.root_spec,
            RootSpec::Module("default-pkg".into())
        );
        assert_eq!(descriptors[0].1.name, "Alpha");

        // Chart::new -> chart.js (inherited from `#[js(module = "chart.js")] pub type Chart;`)
        assert_eq!(
            descriptors[1].1.root_spec,
            RootSpec::Module("chart.js".into())
        );
        assert_eq!(descriptors[1].1.name, "Chart");

        // Chart::register -> chart.js
        assert_eq!(
            descriptors[2].1.root_spec,
            RootSpec::Module("chart.js".into())
        );
        assert_eq!(descriptors[2].1.name, "Chart.register");

        // Chart::global_flag -> Global (method-level override)
        assert_eq!(descriptors[3].1.root_spec, RootSpec::Global);
        assert_eq!(descriptors[3].1.name, "Chart.global_flag");

        // URL::new -> Global (inherited from `#[js(global)] pub type URL;`)
        assert_eq!(descriptors[4].1.root_spec, RootSpec::Global);
        assert_eq!(descriptors[4].1.name, "URL");

        // URL::can_parse -> Global
        assert_eq!(descriptors[5].1.root_spec, RootSpec::Global);
        assert_eq!(descriptors[5].1.name, "URL.canParse");

        // URL::version -> Global static getter works with 0 args
        assert_eq!(descriptors[6].1.root_spec, RootSpec::Global);
        assert_eq!(descriptors[6].1.shape, Shape::Get);
        assert_eq!(descriptors[6].1.name, "URL.version");

        // Chart::from_custom -> custom-chart, js_name = ChartJS
        assert_eq!(
            descriptors[7].1.root_spec,
            RootSpec::Module("custom-chart".into())
        );
        assert_eq!(descriptors[7].1.name, "ChartJS");
    }

    #[test]
    fn browser_global_without_any_module_header_sets_global_automatically() {
        let expanded = expand_str(
            r#"
            pub type URL;

            impl URL {
                #[js(constructor)]
                pub fn new(s: &str) -> URL;

                #[js(getter)]
                pub fn href(&self) -> JsString;

                #[js(static_getter)]
                pub fn prototype() -> JsValue;

                pub fn create_object_url(blob: JsValue) -> JsString;
            }
            "#,
        )
        .unwrap();

        syn::parse_file(&expanded).expect("browser global expansion parses as valid Rust");
        assert_no_unsafe_outside_link_section(&expanded);

        let descriptors = extract_descriptors(&expanded);
        assert_eq!(descriptors.len(), 4);

        assert_eq!(descriptors[0].1.shape, Shape::New);
        assert_eq!(descriptors[0].1.root_spec, RootSpec::Global);
        assert_eq!(descriptors[0].1.name, "URL");

        assert_eq!(descriptors[1].1.shape, Shape::Get);
        assert_eq!(descriptors[1].1.root_spec, RootSpec::Default);
        assert_eq!(descriptors[1].1.root(), Root::Argument);
        assert_eq!(descriptors[1].1.name, "href");

        assert_eq!(descriptors[2].1.shape, Shape::Get);
        assert_eq!(descriptors[2].1.root_spec, RootSpec::Global);
        assert_eq!(descriptors[2].1.root(), Root::Global);
        assert_eq!(descriptors[2].1.name, "URL.prototype");

        assert_eq!(descriptors[3].1.shape, Shape::Call);
        assert_eq!(descriptors[3].1.root_spec, RootSpec::Global);
        assert_eq!(descriptors[3].1.name, "URL.create_object_url");
    }

    #[test]
    fn rename_all_camel_case_on_impl_methods_getters_setters_and_statics() {
        let expanded = expand_str(
            r#"
            #[js(rename_all = "camelCase")]
            impl CanvasContext {
                #[js(setter)]
                pub fn set_line_width(&self, width: f64);

                #[js(set)]
                pub fn set_fill_style(&self, style: &str);

                // Explicit setter override is not transformed by rename_all.
                #[js(setter = "stroke_style_raw")]
                pub fn set_stroke(&self, style: &str);

                pub fn get_bounds(&self) -> JsValue;

                #[js(getter)]
                pub fn is_active(&self) -> bool;

                #[js(getter)]
                pub fn r#type(&self) -> JsString;

                pub fn create_from_image(img: JsValue) -> Self;

                #[js(static_getter)]
                pub fn max_texture_size() -> u32;

                #[js(static_setter)]
                pub fn set_default_dpi(dpi: f64);
            }
            "#,
        )
        .unwrap();

        syn::parse_file(&expanded).expect("rename_all expansion parses as valid Rust");
        assert_no_unsafe_outside_link_section(&expanded);

        let descriptors = extract_descriptors(&expanded);
        let names: Vec<(&str, Shape)> = descriptors
            .iter()
            .map(|(_, d)| (d.name.as_str(), d.shape))
            .collect();
        assert_eq!(
            names,
            vec![
                ("lineWidth", Shape::Set),
                ("fillStyle", Shape::Set),
                ("stroke_style_raw", Shape::Set),
                ("getBounds", Shape::Method),
                ("isActive", Shape::Get),
                ("type", Shape::Get),
                ("CanvasContext.createFromImage", Shape::Call),
                ("CanvasContext.maxTextureSize", Shape::Get),
                ("CanvasContext.defaultDpi", Shape::Set),
            ]
        );
    }

    #[test]
    fn generic_type_and_generic_impl_with_extends_and_crate_override() {
        let expanded = expand_str(
            r#"
            crate = crate;
            module = "solid-js";

            #[js(ts = "Signal<T>", extends = BaseSignal)]
            pub type Signal<T>;

            #[js(ts = "", crate = mires_js)]
            pub type BrandedHandle<A, B> where A: 'static;

            #[js(crate = mires_js)]
            impl<T> Signal<T>
            where
                T: 'static,
            {
                #[js(constructor)]
                pub fn new(initial: T) -> Self;

                pub fn get(&self) -> T;

                pub fn set(&self, value: T);

                pub fn map<U>(&self, f: JsValue) -> Signal<U>
                where
                    U: 'static;

                pub fn borrow_with_lifetime<'a>(&self, label: &'a str) -> T;

                pub fn consume(self) -> T;

                pub fn count() -> usize;
            }
            "#,
        )
        .unwrap();

        syn::parse_file(&expanded).expect("generic expansion parses as valid Rust");
        assert_no_unsafe_outside_link_section(&expanded);

        // Generic Signal<T> uses PhantomData<fn() -> (T,)> and manual Clone/Copy (no T: Copy).
        assert!(
            expanded.contains(
                "pub struct Signal < T > (crate :: __export :: HostHandle , :: core :: marker :: PhantomData < fn () -> (T ,) > ,) ;"
            ),
            "{expanded}"
        );
        assert!(
            expanded.contains("impl < T > :: core :: clone :: Clone for Signal < T >"),
            "{expanded}"
        );
        assert!(
            expanded.contains("impl < T > :: core :: marker :: Copy for Signal < T > { }"),
            "{expanded}"
        );
        assert!(
            expanded.contains(r#"pub const __MIRES_TS_TYPE : & 'static str = "Signal<T>" ;"#),
            "{expanded}"
        );
        assert!(
            expanded
                .contains("impl < T > :: core :: convert :: From < Signal < T > > for BaseSignal"),
            "{expanded}"
        );

        // Explicit `ts = ""` creates a branded opaque with empty __MIRES_TS_TYPE and crate override.
        assert!(
            expanded.contains(r#"pub const __MIRES_TS_TYPE : & 'static str = "" ;"#),
            "{expanded}"
        );
        assert!(
            expanded.contains("mires_js :: __export :: HostHandle"),
            "{expanded}"
        );
        assert!(
            expanded.contains(
                "pub struct BrandedHandle < A , B > (mires_js :: __export :: HostHandle , :: core :: marker :: PhantomData < fn () -> (A , B) > ,) where A : 'static ;"
            ),
            "{expanded}"
        );

        // Generic method marker places lifetime `'a` before type parameter `T` and uses turbofish.
        assert!(
            expanded.contains("fn __mires_bind < 'a , T >"),
            "{expanded}"
        );
        assert!(
            expanded.contains("__mires_bind :: < T > (* self , label)"),
            "{expanded}"
        );
        assert!(
            expanded.contains("__mires_bind :: < T , U > (* self , f)"),
            "{expanded}"
        );
        // Consuming `self` passes `self` rather than `*self`.
        assert!(
            expanded.contains("__mires_bind :: < T > (self)"),
            "{expanded}"
        );
        // Static method on generic impl passes turbofish `::<T>()` so `T` needs no inference.
        assert!(expanded.contains("__mires_bind :: < T > ()"), "{expanded}");
    }

    #[test]
    fn mixed_free_functions_types_and_impls_with_slot_facts_and_fallible() {
        let expanded = expand_str(
            r#"
            module = "my-lib";

            #[js(call = "initLib")]
            pub fn init_lib();

            pub type Sink;

            impl Sink {
                #[js(constructor, fallible)]
                pub fn open(#[js(reads, accepts(host_string))] path: &str) -> Result<Self, JsValue>;

                pub fn write(
                    &self,
                    #[js(reads, accepts(host_string, scalar))] text: &str,
                    #[js(retains, mutates)] buf: &mut [u8],
                );

                #[js(has)]
                pub fn contains(&self, key: &str) -> bool;

                #[js(computed_method)]
                pub fn invoke(&self, key: &str, arg: JsValue) -> JsValue;

                #[js(method = "ping")]
                pub fn ignored_param(&self, _: u32, __mires_bind: u32);
            }

            // Free function after type + impl still works identically.
            #[js(global, call = "Math.max")]
            pub fn max(a: f64, b: f64) -> f64;
            "#,
        )
        .unwrap();

        syn::parse_file(&expanded).expect("mixed bindings expansion parses as valid Rust");
        assert_no_unsafe_outside_link_section(&expanded);

        // No `#[js(..)]` survives in generated Rust tokens.
        assert!(!expanded.contains("# [js"), "{expanded}");

        // Parameter named `__mires_bind` does not shadow the inner marker fn.
        assert!(expanded.contains("fn __mires_bind_"), "{expanded}");

        let descriptors = extract_descriptors(&expanded);
        assert_eq!(descriptors.len(), 7, "{descriptors:#?}");

        // 0: free fn init_lib
        assert_eq!(descriptors[0].0, "rcgjs.ext.3.c-.-.6,7.my-libinitLib");

        // 1: Sink::open (fallible constructor + param 0 slot facts)
        assert_eq!(descriptors[1].1.shape, Shape::New);
        assert_eq!(descriptors[1].1.return_kind, ReturnKind::Fallible);
        assert_eq!(descriptors[1].1.module(), Some("my-lib"));
        assert_eq!(descriptors[1].1.name, "Sink");
        let slot0 = descriptors[1].1.slot(Slot::Parameter(0)).unwrap();
        assert!(slot0.has(Fact::Reads));
        assert!(slot0.has(Fact::HostString));

        // 2: Sink::write (slot 1 and slot 2 because slot 0 is `__mires_this`)
        assert_eq!(descriptors[2].0, "rcgjs.ext.3.s-.1hcr,2mt.0,5.write");

        // 3: Sink::contains (`has`)
        assert_eq!(descriptors[3].1.shape, Shape::Has);
        assert_eq!(descriptors[3].1.root(), Root::Argument);

        // 4: Sink::invoke (`computed_method`)
        assert_eq!(descriptors[4].1.shape, Shape::ComputedMethod);
        assert_eq!(descriptors[4].1.root(), Root::Argument);

        // 5: Sink::ignored_param (`ping`)
        assert_eq!(descriptors[5].1.shape, Shape::Method);
        assert_eq!(descriptors[5].1.name, "ping");

        // 6: free fn Math.max
        assert_eq!(descriptors[6].0, "rcgjs.ext.3.cg.-.0,8.Math.max");
    }

    #[test]
    fn impl_on_existing_external_type_and_type_declared_after_impl() {
        let expanded = expand_str(
            r#"
            impl crate::existing::JsObject {
                #[js(method = "hasOwnProperty")]
                pub fn has_own(&self, key: &str) -> bool;
            }

            impl LateType {
                #[js(constructor)]
                pub fn new() -> Self;
            }

            #[js(module = "late-mod", js_name = "LateJS")]
            pub type LateType;
            "#,
        )
        .unwrap();

        syn::parse_file(&expanded).expect("external/late type expansion parses as valid Rust");
        assert_no_unsafe_outside_link_section(&expanded);

        let descriptors = extract_descriptors(&expanded);
        assert_eq!(descriptors.len(), 2);
        assert_eq!(descriptors[0].1.shape, Shape::Method);
        assert_eq!(descriptors[0].1.name, "hasOwnProperty");
        assert_eq!(descriptors[1].1.shape, Shape::New);
        assert_eq!(descriptors[1].1.module(), Some("late-mod"));
        assert_eq!(descriptors[1].1.name, "LateJS");
    }

    #[test]
    fn supports_index_paths_variadic_statics_impl_trait_and_derive_dedup() {
        let expanded = expand_str(
            r#"
            module = "pkg";

            #[derive(Debug, Clone)]
            #[js(module = "")]
            pub type ArrayLike<T>;

            impl<T> ArrayLike<T> {
                #[js(constructor, variadic)]
                pub fn from_items(items: &[JsValue]) -> Self;

                #[js(static_method, variadic)]
                pub fn of(items: &[JsValue]) -> Self;

                #[js(index = "data.items", nullable)]
                pub fn item_at(&self, idx: usize) -> Option<T>;

                #[js(index_set = "data.items")]
                pub fn set_item_at(&self, idx: usize, val: T);

                pub fn for_each(&self, cb: impl Fn(T));

                #[inline(always)]
                pub fn raw_value(mut self) -> JsValue;
            }
            "#,
        )
        .unwrap();

        syn::parse_file(&expanded).expect("advanced edge cases parse as valid Rust");
        assert_no_unsafe_outside_link_section(&expanded);

        // User already derived `Clone`, so only `Copy` is manually emitted (with `Self: Clone`).
        assert!(
            !expanded.contains("impl < T > :: core :: clone :: Clone for ArrayLike"),
            "{expanded}"
        );
        assert!(
            expanded.contains(
                "impl < T > :: core :: marker :: Copy for ArrayLike < T > where Self : :: core :: clone :: Clone"
            ),
            "{expanded}"
        );

        // `impl Trait` parameter omits turbofish on the marker call.
        assert!(
            expanded.contains("__mires_bind (* self , cb)"),
            "{expanded}"
        );

        // Existing `#[inline(always)]` is not duplicated with `#[inline]`.
        assert!(expanded.contains("# [inline (always)]"), "{expanded}");
        assert!(
            !expanded.contains("# [inline (always)] # [inline]"),
            "{expanded}"
        );

        // `mut self` is normalized to `self` on outer signature to prevent `unused_mut`.
        assert!(
            expanded.contains("pub fn raw_value (self) -> JsValue"),
            "{expanded}"
        );

        let descriptors = extract_descriptors(&expanded);
        assert_eq!(descriptors.len(), 6, "{descriptors:#?}");

        // `module = ""` cleared block module to Global.
        assert_eq!(descriptors[0].1.shape, Shape::New);
        assert_eq!(descriptors[0].1.root_spec, RootSpec::Global);
        assert!(descriptors[0].1.variadic);
        assert_eq!(descriptors[0].1.name, "ArrayLike");

        assert_eq!(descriptors[1].1.shape, Shape::Call);
        assert_eq!(descriptors[1].1.root_spec, RootSpec::Global);
        assert!(descriptors[1].1.variadic);
        assert_eq!(descriptors[1].1.name, "ArrayLike.of");

        assert_eq!(descriptors[2].1.shape, Shape::Index);
        assert_eq!(descriptors[2].1.return_kind, ReturnKind::Nullable);
        assert_eq!(descriptors[2].1.name, "data.items");

        assert_eq!(descriptors[3].1.shape, Shape::IndexSet);
        assert_eq!(descriptors[3].1.name, "data.items");
    }

    #[test]
    fn rejects_invalid_method_and_attribute_combinations() {
        for (source, expected) in [
            (
                "impl Foo { #[js(constructor)] pub fn new(&self) -> Foo; }",
                "`constructor` cannot take a `self` receiver",
            ),
            (
                "impl Foo { #[js(new)] pub fn new(&self) -> Foo; }",
                "`constructor` cannot take a `self` receiver",
            ),
            (
                "impl Foo { #[js(getter)] pub fn title() -> JsString; }",
                "`getter` requires a `self` receiver",
            ),
            (
                "impl Foo { #[js(getter)] pub fn title(&self, extra: u32) -> JsString; }",
                "takes no arguments other than `self`",
            ),
            (
                "impl Foo { #[js(get)] pub fn title() -> JsString; }",
                "`get` without a `self` receiver requires an explicit path",
            ),
            (
                "impl Foo { #[js(static_getter)] pub fn version(&self) -> JsString; }",
                "`static_getter` cannot take a `self` receiver",
            ),
            (
                "impl Foo { #[js(static_getter)] pub fn version(x: u32) -> JsString; }",
                "a static property getter takes no arguments",
            ),
            (
                "impl Foo { #[js(setter)] pub fn set_title(&self); }",
                "takes `self` and exactly 1 value argument",
            ),
            (
                "impl Foo { #[js(setter)] pub fn set_title(&self, a: u32, b: u32); }",
                "takes `self` and exactly 1 value argument",
            ),
            (
                "impl Foo { #[js(setter)] pub fn set_title(v: &str); }",
                "`setter` requires a `self` receiver",
            ),
            (
                "impl Foo { #[js(static_setter)] pub fn set_x(&self, v: u32); }",
                "`static_setter` cannot take a `self` receiver",
            ),
            (
                "impl Foo { #[js(static_setter)] pub fn set_x(); }",
                "a static property setter takes exactly 1 value argument",
            ),
            (
                "impl Foo { #[js(method)] pub fn foo(); }",
                "`method` inside `impl` requires a `self` receiver",
            ),
            (
                "impl Foo { #[js(static_method)] pub fn foo(&self); }",
                "`static_method` cannot take a `self` receiver",
            ),
            (
                "impl Foo { #[js(call = \"Foo.bar\")] pub fn bar(&self); }",
                "`call` cannot take a `self` receiver",
            ),
            (
                "impl Foo { #[js(index)] pub fn at(i: usize) -> JsValue; }",
                "`index` inside `impl` requires a `self` receiver",
            ),
            (
                "impl Foo { #[js(index)] pub fn at(&self) -> JsValue; }",
                "`index` takes `self` and exactly 1 key argument",
            ),
            (
                "impl Foo { #[js(index_set)] pub fn set_at(&self, i: usize); }",
                "`index_set` takes `self`, a key argument, and a value argument",
            ),
            (
                "impl Foo { #[js(getter, setter)] pub fn x(&self) -> u32; }",
                "a method has at most one shape",
            ),
            (
                "impl Foo { #[js(getter)] #[js(method = \"x\")] pub fn x(&self) -> u32; }",
                "a method has at most one shape",
            ),
            (
                "impl Foo { #[js(getter, variadic)] pub fn x(&self) -> u32; }",
                "`variadic` applies only to",
            ),
            (
                "impl Foo { #[js(setter, nullable)] pub fn set_x(&self, v: u32); }",
                "this shape returns none",
            ),
            (
                "impl Foo { #[js(module = \"pkg\")] pub fn resize(&self); }",
                "`module` cannot be used on an instance method taking `self`",
            ),
            (
                "impl Foo { #[js(global)] pub fn resize(&self); }",
                "`global` cannot be used on an instance method taking `self`",
            ),
            (
                "impl Foo { #[js(global, module = \"pkg\")] pub fn make(); }",
                "name two different roots",
            ),
            (
                "impl Foo { #[js(rename_all = \"camelCase\")] pub fn f(&self); }",
                "`rename_all` belongs on the `impl` block",
            ),
            (
                "impl Foo { pub async fn load(&self) -> JsValue; }",
                "`async fn` is not supported in `js_bindings!`",
            ),
            (
                "impl Foo { pub const fn id(&self) -> u32; }",
                "`const fn` is not supported",
            ),
            (
                "impl Foo { pub fn bad(&self) {} }",
                "declarations ending with `;`, not function bodies",
            ),
            (
                "impl Trait for Foo { pub fn f(&self); }",
                "only supports inherent `impl Type { ... }` blocks, not trait impls",
            ),
            (
                "unsafe impl Foo { pub fn f(&self); }",
                "`unsafe impl` is not supported",
            ),
            (
                "pub impl Foo { pub fn f(&self); }",
                "cannot have a visibility modifier",
            ),
            ("pub type Foo = Bar;", "do not take `= ..`"),
            (
                "pub type Foo<const N: usize>;",
                "const generic parameters are not supported",
            ),
            (
                "#[js(ts = \"   \")] pub type Foo;",
                "must not be whitespace-only",
            ),
            (
                "#[js(global, module = \"x\")] pub type Foo;",
                "name two different roots",
            ),
            ("#[js(extends = Foo)] pub type Foo;", "cannot extend itself"),
            (
                "#[js(rename_all = \"unknownCase\")] impl Foo { pub fn f(&self); }",
                "unknown `rename_all` convention",
            ),
            (
                "#[js(js_name = \"not-valid\")] impl Foo { pub fn f(&self); }",
                "not a valid JavaScript name",
            ),
            (
                "module = \"a\"; module = \"b\";",
                "duplicate `module = \"..\";` header",
            ),
            ("crate = a; crate = b;", "duplicate `crate = ..;` header"),
            (
                "foo = \"bar\";",
                "the bindings header is `module = \"..\";`",
            ),
            (
                "impl Foo { #[js(fallible)] pub fn parse(s: &str) -> Foo; }",
                "returns `Result<T, JsValue>`",
            ),
        ] {
            let err = expand_str(source).unwrap_err();
            assert!(
                err.contains(expected),
                "expected `{expected}` for `{source}`, got `{err}`"
            );
        }
    }
}
