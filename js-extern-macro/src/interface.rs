//! `#[js_interface]` expansion for zero-allocation typed JavaScript object/props views.

use std::collections::{BTreeMap, BTreeSet};

use mires_marker_abi::descriptor::{Descriptor, ReturnKind, RootSpec, Shape};
use mires_marker_abi::export::{RenameRule, OPAQUE_TS_CONST_NAME};
use proc_macro2::{Span, TokenStream};
use quote::{format_ident, quote};
use syn::{
    parse::{Parse, ParseStream},
    punctuated::Punctuated,
    spanned::Spanned,
    Attribute, Field, Fields, GenericArgument, GenericParam, Generics, Ident, Item, LitStr, Path,
    PathArguments, Token, Type, TypePath, Visibility, WhereClause, WherePredicate,
};

use crate::export::{rt_support_path, unwrap_type_group};
use crate::is_js_ident;

/// Arguments parsed from `#[js_interface(..)]`.
struct InterfaceAttr {
    ts: Option<String>,
    rename_all: Option<RenameRule>,
    mutable: bool,
    extends: Vec<TypePath>,
    crate_path: Option<Path>,
}

/// One entry inside `#[js_interface(..)]`.
enum InterfaceEntry {
    Ts(Span, String),
    RenameAll(Span, String),
    Mutable(Span),
    Extends(Vec<TypePath>),
    Crate(Span, Path),
}

/// Parses a single base type path inside `extends = <TypePath>` or `extends(<TypePath>, ..)`.
fn parse_extends_base(input: ParseStream<'_>, fallback_span: Span) -> syn::Result<TypePath> {
    if input.is_empty() || input.peek(Token![,]) {
        return Err(syn::Error::new(
            fallback_span,
            "expected a Rust type path in `extends`, e.g. `#[js_interface(extends = BaseProps)]`",
        ));
    }
    if input.peek(LitStr) {
        let lit: LitStr = input.parse()?;
        return Err(syn::Error::new(
            lit.span(),
            "`extends` expects a Rust type path, not a string literal, \
             e.g. `#[js_interface(extends = BaseProps)]`",
        ));
    }
    let base: TypePath = input.parse()?;
    Ok(base)
}

/// Parses the value following `extends` in `#[js_interface(..)]`.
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
                "`extends(..)` in `#[js_interface(..)]` requires at least one base type, \
                 e.g. `#[js_interface(extends(BaseA, BaseB))]`",
            ));
        }
        Ok(bases)
    } else {
        Err(syn::Error::new(
            key_span,
            "`extends` in `#[js_interface(..)]` requires a base type or parenthesized \
             list, e.g. `#[js_interface(extends = BaseProps)]` or \
             `#[js_interface(extends(BaseA, BaseB))]`",
        ))
    }
}

impl Parse for InterfaceEntry {
    fn parse(input: ParseStream<'_>) -> syn::Result<Self> {
        if input.peek(Token![crate]) {
            let kw = input.parse::<Token![crate]>()?;
            if !input.peek(Token![=]) {
                return Err(syn::Error::new(
                    kw.span(),
                    "`crate` in `#[js_interface(..)]` requires a crate path, \
                     e.g. `#[js_interface(crate = mires_js)]`",
                ));
            }
            input.parse::<Token![=]>()?;
            let path: Path = input.parse()?;
            return Ok(Self::Crate(kw.span(), path));
        }

        let key: Ident = input.parse()?;
        match key.to_string().as_str() {
            "ts" => {
                if !input.peek(Token![=]) {
                    return Err(syn::Error::new(
                        key.span(),
                        "`ts` in `#[js_interface(..)]` requires a TypeScript type string, \
                         e.g. `#[js_interface(ts = \"CounterProps\")]`",
                    ));
                }
                input.parse::<Token![=]>()?;
                let lit: LitStr = input.parse()?;
                Ok(Self::Ts(lit.span(), lit.value()))
            }
            "rename_all" => {
                if !input.peek(Token![=]) {
                    return Err(syn::Error::new(
                        key.span(),
                        "`rename_all` in `#[js_interface(..)]` requires a convention string, \
                         e.g. `#[js_interface(rename_all = \"camelCase\")]`",
                    ));
                }
                input.parse::<Token![=]>()?;
                let lit: LitStr = input.parse()?;
                Ok(Self::RenameAll(lit.span(), lit.value()))
            }
            "mutable" => {
                if input.peek(Token![=]) {
                    return Err(syn::Error::new(
                        key.span(),
                        "`mutable` in `#[js_interface(..)]` takes no value",
                    ));
                }
                Ok(Self::Mutable(key.span()))
            }
            "extends" => parse_extends_arg(key.span(), input).map(Self::Extends),
            other => Err(syn::Error::new(
                key.span(),
                format!(
                    "unknown `#[js_interface]` argument `{other}`; expected `ts = \"..\"`, \
                     `rename_all = \"..\"`, `mutable`, `extends = <Type>`, `extends(<Type>, ..)`, \
                     or `crate = <path>`"
                ),
            )),
        }
    }
}

impl Parse for InterfaceAttr {
    fn parse(input: ParseStream<'_>) -> syn::Result<Self> {
        let mut ts = None;
        let mut rename_all = None;
        let mut mutable = false;
        let mut extends = Vec::new();
        let mut seen_extends = Vec::<String>::new();
        let mut crate_path = None;

        for entry in Punctuated::<InterfaceEntry, Token![,]>::parse_terminated(input)? {
            match entry {
                InterfaceEntry::Ts(span, value) => {
                    if ts.is_some() {
                        return Err(syn::Error::new(
                            span,
                            "duplicate `ts` in `#[js_interface(..)]`",
                        ));
                    }
                    if value.trim().is_empty() {
                        return Err(syn::Error::new(
                            span,
                            "`ts` in `#[js_interface(ts = \"..\")]` must not be empty; omit `ts` \
                             to synthesize an inline TypeScript interface",
                        ));
                    }
                    ts = Some(value);
                }
                InterfaceEntry::RenameAll(span, value) => {
                    if rename_all.is_some() {
                        return Err(syn::Error::new(
                            span,
                            "duplicate `rename_all` in `#[js_interface(..)]`",
                        ));
                    }
                    let parsed = RenameRule::parse(&value).ok_or_else(|| {
                        syn::Error::new(
                            span,
                            format!(
                                "unknown `rename_all` convention `{value}`; expected \
                                 `\"camelCase\"`, `\"snake_case\"`, `\"PascalCase\"`, \
                                 `\"kebab-case\"`, or `\"SCREAMING_SNAKE_CASE\"`"
                            ),
                        )
                    })?;
                    rename_all = Some(parsed);
                }
                InterfaceEntry::Mutable(span) => {
                    if mutable {
                        return Err(syn::Error::new(
                            span,
                            "duplicate `mutable` in `#[js_interface(..)]`",
                        ));
                    }
                    mutable = true;
                }
                InterfaceEntry::Extends(bases) => {
                    for base in bases {
                        let key = quote!(#base).to_string();
                        if seen_extends.contains(&key) {
                            return Err(syn::Error::new(
                                base.span(),
                                "duplicate base type in `extends` of `#[js_interface(..)]`",
                            ));
                        }
                        seen_extends.push(key);
                        extends.push(base);
                    }
                }
                InterfaceEntry::Crate(span, path) => {
                    if crate_path.is_some() {
                        return Err(syn::Error::new(
                            span,
                            "duplicate `crate` in `#[js_interface(..)]`",
                        ));
                    }
                    crate_path = Some(path);
                }
            }
        }

        Ok(Self {
            ts,
            rename_all,
            mutable,
            extends,
            crate_path,
        })
    }
}

/// One entry inside a field-level `#[js(..)]` attribute on a `#[js_interface]` struct.
enum FieldJsEntry {
    Rename(Span, String),
    Mutable(Span),
    Readonly(Span),
}

impl Parse for FieldJsEntry {
    fn parse(input: ParseStream<'_>) -> syn::Result<Self> {
        let key: Ident = input.parse()?;
        match key.to_string().as_str() {
            "rename" => {
                if !input.peek(Token![=]) {
                    return Err(syn::Error::new(
                        key.span(),
                        "`rename` in field `#[js(..)]` requires a JavaScript property name \
                         string, e.g. `#[js(rename = \"data-id\")]`",
                    ));
                }
                input.parse::<Token![=]>()?;
                let lit: LitStr = input.parse()?;
                Ok(Self::Rename(lit.span(), lit.value()))
            }
            "mutable" => {
                if input.peek(Token![=]) {
                    return Err(syn::Error::new(
                        key.span(),
                        "`mutable` in field `#[js(..)]` takes no value",
                    ));
                }
                Ok(Self::Mutable(key.span()))
            }
            "readonly" => {
                if input.peek(Token![=]) {
                    return Err(syn::Error::new(
                        key.span(),
                        "`readonly` in field `#[js(..)]` takes no value",
                    ));
                }
                Ok(Self::Readonly(key.span()))
            }
            other => Err(syn::Error::new(
                key.span(),
                format!(
                    "unknown `#[js_interface]` field attribute `{other}`; expected \
                     `rename = \"..\"`, `mutable`, or `readonly`"
                ),
            )),
        }
    }
}

/// Parsed field-level `#[js(..)]` options for one `#[js_interface]` field.
#[derive(Default)]
struct FieldJsOpts {
    rename: Option<(Span, String)>,
    mutable: Option<Span>,
    readonly: Option<Span>,
}

fn parse_field_js_opts(attrs: &[Attribute]) -> syn::Result<FieldJsOpts> {
    let mut opts = FieldJsOpts::default();
    for attr in attrs {
        if !attr.path().is_ident("js") {
            continue;
        }
        let entries =
            attr.parse_args_with(Punctuated::<FieldJsEntry, Token![,]>::parse_terminated)?;
        for entry in entries {
            match entry {
                FieldJsEntry::Rename(span, value) => {
                    if opts.rename.is_some() {
                        return Err(syn::Error::new(span, "duplicate `rename` in `#[js(..)]`"));
                    }
                    if value.is_empty() {
                        return Err(syn::Error::new(
                            span,
                            "`rename` in `#[js(rename = \"..\")]` must not be empty",
                        ));
                    }
                    opts.rename = Some((span, value));
                }
                FieldJsEntry::Mutable(span) => {
                    if opts.mutable.is_some() {
                        return Err(syn::Error::new(span, "duplicate `mutable` in `#[js(..)]`"));
                    }
                    opts.mutable = Some(span);
                }
                FieldJsEntry::Readonly(span) => {
                    if opts.readonly.is_some() {
                        return Err(syn::Error::new(span, "duplicate `readonly` in `#[js(..)]`"));
                    }
                    opts.readonly = Some(span);
                }
            }
        }
    }
    if let (Some(_), Some(readonly_span)) = (opts.mutable, opts.readonly) {
        return Err(syn::Error::new(
            readonly_span,
            "`mutable` and `readonly` cannot be combined on the same `#[js_interface]` field",
        ));
    }
    Ok(opts)
}

/// Validated generic type parameters on a `#[js_interface]` struct.
struct ParsedGenerics<'a> {
    generics: &'a Generics,
    type_param_idents: Vec<Ident>,
    type_param_names: BTreeSet<String>,
}

impl<'a> ParsedGenerics<'a> {
    fn is_generic(&self) -> bool {
        !self.type_param_idents.is_empty()
    }

    fn phantom_tuple(&self) -> TokenStream {
        match self.type_param_idents.as_slice() {
            [single] => quote! { (#single,) },
            many => quote! { (#(#many),*) },
        }
    }

    fn type_path_prefix(&self, ident: &Ident) -> TokenStream {
        if self.is_generic() {
            let (_, ty_generics, _) = self.generics.split_for_impl();
            quote! { <#ident #ty_generics> }
        } else {
            quote! { #ident }
        }
    }
}

/// Validates that `generics` contains only type parameters (rejecting lifetimes and const params).
fn parse_generics(generics: &Generics) -> syn::Result<ParsedGenerics<'_>> {
    let mut type_param_idents = Vec::new();
    let mut type_param_names = BTreeSet::new();
    for param in &generics.params {
        match param {
            GenericParam::Type(tp) => {
                type_param_names.insert(tp.ident.to_string());
                type_param_idents.push(tp.ident.clone());
            }
            GenericParam::Lifetime(lt) => {
                return Err(syn::Error::new(
                    lt.span(),
                    "`#[js_interface]` does not support lifetime parameters",
                ));
            }
            GenericParam::Const(cp) => {
                return Err(syn::Error::new(
                    cp.span(),
                    "`#[js_interface]` does not support const generic parameters",
                ));
            }
        }
    }
    Ok(ParsedGenerics {
        generics,
        type_param_idents,
        type_param_names,
    })
}

/// How a `#[js_interface]` field's core value converts to a `JsValue` in builders and setters.
#[derive(Clone, Copy)]
enum FieldValueLowering {
    /// Converts via `#rt::JsValue::erase(v)` (`HostValue` types and direct type parameters).
    HostValue { needs_host_bound: bool },
    /// Converts via `v.as_value()` (`HostBox<T>`, `TypedPromise<T>`).
    AsValue,
    /// Converts via `v.forget().as_value()` (`DisposableCallback<Args, Ret>`), transferring
    /// ownership to JavaScript so Rust's `Drop` does not immediately dispose the callback.
    DisposableCallback,
    /// Converts via `#rt::JsObject::__erase_array(v)` (`JsArray<T>` for any element type `T`).
    JsArray,
}

/// Normalized field description for code generation and TypeScript synthesis.
struct InterfaceField {
    vis: Visibility,
    ident: Ident,
    raw_name: String,
    ty: Type,
    option_inner: Option<Type>,
    lowering: FieldValueLowering,
    js_key: String,
    mutable: bool,
    docs: Vec<Attribute>,
}

impl InterfaceField {
    fn core_ty(&self) -> &Type {
        self.option_inner.as_ref().unwrap_or(&self.ty)
    }

    fn erase_expr(&self, expr: TokenStream, rt: &TokenStream) -> TokenStream {
        match self.lowering {
            FieldValueLowering::HostValue { .. } => quote! { #rt::JsValue::erase(#expr) },
            FieldValueLowering::AsValue => quote! { #expr.as_value() },
            FieldValueLowering::DisposableCallback => quote! { #expr.forget().as_value() },
            FieldValueLowering::JsArray => quote! { #rt::JsObject::__erase_array(#expr) },
        }
    }

    fn host_value_where(&self, rt: &TokenStream) -> TokenStream {
        if matches!(
            self.lowering,
            FieldValueLowering::HostValue {
                needs_host_bound: true,
            }
        ) {
            let core_ty = self.core_ty();
            quote! { where #core_ty: #rt::HostValue }
        } else {
            quote! {}
        }
    }
}

/// Returns whether `ty` syntactically mentions any type parameter in `type_params`.
fn type_mentions_any_param(ty: &Type, type_params: &BTreeSet<String>) -> bool {
    if type_params.is_empty() {
        return false;
    }
    match unwrap_type(ty) {
        Type::Path(type_path) => {
            if let Some(qself) = &type_path.qself {
                if type_mentions_any_param(&qself.ty, type_params) {
                    return true;
                }
            } else if type_path.path.segments.len() == 1 {
                let seg = &type_path.path.segments[0];
                if matches!(seg.arguments, PathArguments::None)
                    && type_params.contains(&seg.ident.to_string())
                {
                    return true;
                }
            }
            type_path
                .path
                .segments
                .iter()
                .any(|seg| match &seg.arguments {
                    PathArguments::None => false,
                    PathArguments::AngleBracketed(bracketed) => {
                        bracketed.args.iter().any(|arg| match arg {
                            GenericArgument::Type(inner) => {
                                type_mentions_any_param(inner, type_params)
                            }
                            GenericArgument::AssocType(assoc) => {
                                type_mentions_any_param(&assoc.ty, type_params)
                            }
                            _ => false,
                        })
                    }
                    PathArguments::Parenthesized(paren) => {
                        paren
                            .inputs
                            .iter()
                            .any(|input| type_mentions_any_param(input, type_params))
                            || matches!(
                                &paren.output,
                                syn::ReturnType::Type(_, ret)
                                    if type_mentions_any_param(ret, type_params)
                            )
                    }
                })
        }
        Type::Tuple(tuple) => tuple
            .elems
            .iter()
            .any(|elem| type_mentions_any_param(elem, type_params)),
        Type::Array(array) => type_mentions_any_param(&array.elem, type_params),
        Type::Slice(slice) => type_mentions_any_param(&slice.elem, type_params),
        Type::Reference(reference) => type_mentions_any_param(&reference.elem, type_params),
        Type::Ptr(ptr) => type_mentions_any_param(&ptr.elem, type_params),
        Type::BareFn(bare_fn) => {
            bare_fn
                .inputs
                .iter()
                .any(|input| type_mentions_any_param(&input.ty, type_params))
                || matches!(
                    &bare_fn.output,
                    syn::ReturnType::Type(_, ret) if type_mentions_any_param(ret, type_params)
                )
        }
        _ => false,
    }
}

/// Classifies how a field's core (non-`Option`) type converts to `JsValue`.
fn classify_field_lowering(core_ty: &Type, type_params: &BTreeSet<String>) -> FieldValueLowering {
    if let Type::Path(type_path) = unwrap_type(core_ty) {
        if type_path.qself.is_none() {
            if let Some(last) = type_path.path.segments.last() {
                let ident = last.ident.to_string();
                if type_path.path.segments.len() == 1
                    && matches!(last.arguments, PathArguments::None)
                    && type_params.contains(&ident)
                {
                    return FieldValueLowering::HostValue {
                        needs_host_bound: true,
                    };
                }
                return match ident.as_str() {
                    "HostBox" | "TypedPromise" => FieldValueLowering::AsValue,
                    "DisposableCallback" => FieldValueLowering::DisposableCallback,
                    "JsArray" => FieldValueLowering::JsArray,
                    "JsFn" => FieldValueLowering::HostValue {
                        needs_host_bound: false,
                    },
                    _ => FieldValueLowering::HostValue {
                        needs_host_bound: type_mentions_any_param(core_ty, type_params),
                    },
                };
            }
        }
    }
    FieldValueLowering::HostValue {
        needs_host_bound: type_mentions_any_param(core_ty, type_params),
    }
}

fn parse_fields(
    named: &syn::FieldsNamed,
    args: &InterfaceAttr,
    type_params: &BTreeSet<String>,
) -> syn::Result<Vec<InterfaceField>> {
    let mut parsed = Vec::with_capacity(named.named.len());
    let mut seen_keys = BTreeSet::new();

    for field in &named.named {
        let item = parse_one_field(field, args, type_params)?;
        if !seen_keys.insert(item.js_key.clone()) {
            return Err(syn::Error::new(
                field.span(),
                format!(
                    "duplicate JavaScript property name `{}` in `#[js_interface]` struct",
                    item.js_key
                ),
            ));
        }
        parsed.push(item);
    }

    Ok(parsed)
}

fn parse_one_field(
    field: &Field,
    args: &InterfaceAttr,
    type_params: &BTreeSet<String>,
) -> syn::Result<InterfaceField> {
    let ident = field
        .ident
        .clone()
        .expect("named field in `#[js_interface]` struct has an identifier");
    let full_name = ident.to_string();
    let raw_name = full_name
        .strip_prefix("r#")
        .unwrap_or(&full_name)
        .to_owned();
    let opts = parse_field_js_opts(&field.attrs)?;
    let js_key = if let Some((_, renamed)) = opts.rename {
        renamed
    } else if let Some(rule) = args.rename_all {
        rule.apply(&raw_name)
    } else {
        raw_name.clone()
    };
    let mutable = opts.mutable.is_some() || (args.mutable && opts.readonly.is_none());
    let option_inner = extract_option_inner(&field.ty).cloned();
    let core_ty = option_inner.as_ref().unwrap_or(&field.ty);
    let lowering = classify_field_lowering(core_ty, type_params);
    let docs = field
        .attrs
        .iter()
        .filter(|attr| attr.path().is_ident("doc"))
        .cloned()
        .collect();

    Ok(InterfaceField {
        vis: field.vis.clone(),
        ident,
        raw_name,
        ty: field.ty.clone(),
        option_inner,
        lowering,
        js_key,
        mutable,
        docs,
    })
}

/// Unwraps invisible proc-macro `Type::Group` and `Type::Paren` wrappers around `ty`.
fn unwrap_type(mut ty: &Type) -> &Type {
    loop {
        ty = unwrap_type_group(ty);
        if let Type::Paren(paren) = ty {
            ty = &paren.elem;
        } else {
            return ty;
        }
    }
}

/// If `ty` syntactically names `Option<Inner>` (with one type argument), returns `Some(Inner)`.
fn extract_option_inner(ty: &Type) -> Option<&Type> {
    let Type::Path(type_path) = unwrap_type(ty) else {
        return None;
    };
    if type_path.qself.is_some() {
        return None;
    }
    let last = type_path.path.segments.last()?;
    if last.ident != "Option" {
        return None;
    }
    let PathArguments::AngleBracketed(args) = &last.arguments else {
        return None;
    };
    if args.args.len() != 1 {
        return None;
    }
    match args.args.first()? {
        GenericArgument::Type(inner) => Some(inner),
        _ => None,
    }
}

/// If `ty` syntactically names `Result<Ok, Err>` (with two type arguments), returns `Some(Ok)`.
fn extract_result_ok(ty: &Type) -> Option<&Type> {
    let Type::Path(type_path) = unwrap_type(ty) else {
        return None;
    };
    if type_path.qself.is_some() {
        return None;
    }
    let last = type_path.path.segments.last()?;
    if last.ident != "Result" {
        return None;
    }
    let type_args = angle_type_args(&last.arguments);
    if type_args.len() != 2 {
        return None;
    }
    type_args.first().copied()
}

/// Inspects existing `#[repr(..)]` attributes on the struct, rejecting conflicting reprs and
/// returning whether `#[repr(transparent)]` is already present.
fn check_existing_repr(attrs: &[Attribute]) -> syn::Result<bool> {
    let mut has_transparent = false;
    for attr in attrs {
        if !attr.path().is_ident("repr") {
            continue;
        }
        attr.parse_nested_meta(|meta| {
            if meta.path.is_ident("transparent") {
                has_transparent = true;
                Ok(())
            } else {
                Err(syn::Error::new(
                    meta.path.span(),
                    "`#[js_interface]` requires `#[repr(transparent)]` and conflicts with \
                     existing `#[repr(..)]`",
                ))
            }
        })?;
    }
    Ok(has_transparent)
}

/// Inspects existing `#[derive(..)]` attributes and returns `(has_clone, has_copy)`.
fn check_existing_clone_copy(attrs: &[Attribute]) -> (bool, bool) {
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

/// Formats a TypeScript object property key, quoting names that are not plain JS identifiers.
fn format_ts_prop_key(name: &str) -> String {
    if is_js_ident(name) {
        name.to_owned()
    } else {
        format!("\"{}\"", name.replace('\\', "\\\\").replace('"', "\\\""))
    }
}

/// Formats a TypeScript array type, parenthesizing unions, intersections, and function types.
fn ts_array_type(inner: String) -> String {
    if inner.contains(" | ") || inner.contains(" & ") || inner.contains(" => ") {
        format!("({inner})[]")
    } else {
        format!("{inner}[]")
    }
}

/// Whether `ty` is the unit tuple `()`.
fn is_unit_type(ty: &Type) -> bool {
    matches!(unwrap_type(ty), Type::Tuple(tuple) if tuple.elems.is_empty())
}

/// Extracts angle-bracketed type arguments from the last path segment.
fn angle_type_args(args: &PathArguments) -> Vec<&Type> {
    let PathArguments::AngleBracketed(bracketed) = args else {
        return Vec::new();
    };
    bracketed
        .args
        .iter()
        .filter_map(|arg| match arg {
            GenericArgument::Type(ty) => Some(ty),
            _ => None,
        })
        .collect()
}

/// Formats the `(arg0: A, ...) => Ret` TypeScript function type shared by `JsFn` and
/// `DisposableCallback`.
fn format_ts_fn_type(type_args: &[&Type], type_params: &BTreeSet<String>) -> String {
    let params = match type_args.first() {
        Some(args_ty) => match unwrap_type(args_ty) {
            Type::Tuple(tuple) => tuple
                .elems
                .iter()
                .enumerate()
                .map(|(idx, elem)| format!("arg{idx}: {}", rust_type_to_ts(elem, type_params)))
                .collect::<Vec<_>>()
                .join(", "),
            other => format!("arg0: {}", rust_type_to_ts(other, type_params)),
        },
        None => String::new(),
    };
    let ret = match type_args.get(1) {
        Some(ret_ty) if is_unit_type(ret_ty) => "void".to_owned(),
        Some(ret_ty) => rust_type_to_ts(ret_ty, type_params),
        None => "void".to_owned(),
    };
    format!("({params}) => {ret}")
}

/// Synthesizes a TypeScript type spelling for a Rust field type without requiring `TyCtxt`.
fn rust_type_to_ts(ty: &Type, type_params: &BTreeSet<String>) -> String {
    match unwrap_type(ty) {
        Type::Never(_) => "never".to_owned(),
        Type::Tuple(tuple) if tuple.elems.is_empty() => "undefined".to_owned(),
        Type::Tuple(tuple) => {
            let elems: Vec<String> = tuple
                .elems
                .iter()
                .map(|elem| rust_type_to_ts(elem, type_params))
                .collect();
            format!("[{}]", elems.join(", "))
        }
        Type::Reference(reference) => {
            if reference.mutability.is_none() {
                match unwrap_type(&reference.elem) {
                    Type::Path(p) if p.qself.is_none() && p.path.is_ident("str") => {
                        return "string".to_owned();
                    }
                    Type::Slice(slice) => {
                        return ts_array_type(rust_type_to_ts(&slice.elem, type_params));
                    }
                    _ => {}
                }
            }
            "unknown".to_owned()
        }
        Type::Slice(slice) => ts_array_type(rust_type_to_ts(&slice.elem, type_params)),
        Type::Array(array) => ts_array_type(rust_type_to_ts(&array.elem, type_params)),
        Type::Path(type_path) if type_path.qself.is_none() => {
            let Some(last) = type_path.path.segments.last() else {
                return "unknown".to_owned();
            };
            let ident_name = last.ident.to_string();
            if type_path.path.segments.len() == 1
                && matches!(last.arguments, PathArguments::None)
                && type_params.contains(&ident_name)
            {
                return ident_name;
            }
            let type_args = angle_type_args(&last.arguments);
            match ident_name.as_str() {
                "bool" => "boolean".to_owned(),
                "i8" | "i16" | "i32" | "isize" | "u8" | "u16" | "u32" | "usize" | "f32" | "f64"
                | "char" => "number".to_owned(),
                "i64" | "i128" | "u64" | "u128" => "bigint".to_owned(),
                "JsString" | "String" | "str" => "string".to_owned(),
                "JsUint8Array" => "Uint8Array".to_owned(),
                "JsValue" | "HostHandle" => "unknown".to_owned(),
                "JsObject" => "Record<string, unknown>".to_owned(),
                "HostBox" => match type_args.first() {
                    Some(inner) => format!("HostBox<{}>", rust_type_to_ts(inner, type_params)),
                    None => "HostBox<unknown>".to_owned(),
                },
                "JsArray" | "Vec" => {
                    let elem = type_args
                        .first()
                        .map(|t| rust_type_to_ts(t, type_params))
                        .unwrap_or_else(|| "unknown".to_owned());
                    ts_array_type(elem)
                }
                "Promise" => "Promise<unknown>".to_owned(),
                "TypedPromise" => match type_args.first() {
                    Some(inner) => {
                        let resolved = extract_result_ok(inner).unwrap_or(inner);
                        if is_unit_type(resolved) {
                            "Promise<void>".to_owned()
                        } else {
                            format!("Promise<{}>", rust_type_to_ts(resolved, type_params))
                        }
                    }
                    None => "Promise<unknown>".to_owned(),
                },
                "Option" => {
                    let inner = type_args
                        .first()
                        .map(|t| rust_type_to_ts(t, type_params))
                        .unwrap_or_else(|| "unknown".to_owned());
                    if inner.contains(" => ") || inner.contains(" & ") {
                        format!("({inner}) | undefined")
                    } else {
                        format!("{inner} | undefined")
                    }
                }
                "JsFn" => format_ts_fn_type(&type_args, type_params),
                "DisposableCallback" => {
                    format!(
                        "({}) & {{ dispose(): void }}",
                        format_ts_fn_type(&type_args, type_params)
                    )
                }
                _ => "unknown".to_owned(),
            }
        }
        _ => "unknown".to_owned(),
    }
}

/// Formats one `extends` base type path as a TypeScript type reference (preserving generic args).
fn format_extends_base_ts(base: &TypePath, type_params: &BTreeSet<String>) -> String {
    let Some(last) = base.path.segments.last() else {
        return "unknown".to_owned();
    };
    let name = last.ident.to_string();
    let type_args = angle_type_args(&last.arguments);
    if type_args.is_empty() {
        if name == "JsObject" {
            "Record<string, unknown>".to_owned()
        } else {
            name
        }
    } else {
        let rendered: Vec<String> = type_args
            .into_iter()
            .map(|arg| rust_type_to_ts(arg, type_params))
            .collect();
        format!("{name}<{}>", rendered.join(", "))
    }
}

/// Synthesizes an inline TypeScript interface (or intersection with `extends` bases) from the
/// parsed fields and base types.
fn synthesize_ts_interface(
    fields: &[InterfaceField],
    extends: &[TypePath],
    type_params: &BTreeSet<String>,
) -> String {
    let object_body = if fields.is_empty() {
        None
    } else {
        let members: Vec<String> = fields
            .iter()
            .map(|field| {
                let prefix = if field.mutable { "" } else { "readonly " };
                let key = format_ts_prop_key(&field.js_key);
                if let Some(inner) = &field.option_inner {
                    format!("{prefix}{key}?: {}", rust_type_to_ts(inner, type_params))
                } else {
                    format!("{prefix}{key}: {}", rust_type_to_ts(&field.ty, type_params))
                }
            })
            .collect();
        Some(format!("{{ {} }}", members.join("; ")))
    };

    if extends.is_empty() {
        return object_body.unwrap_or_else(|| "{}".to_owned());
    }

    let mut parts: Vec<String> = extends
        .iter()
        .map(|base| format_extends_base_ts(base, type_params))
        .collect();
    if let Some(body) = object_body {
        parts.push(body);
    }
    parts.join(" & ")
}

/// Encodes a `#[js_extern]` / `js_bindings!` descriptor section string for one property op.
fn encode_property_descriptor(shape: Shape, return_kind: ReturnKind, name: String) -> String {
    Descriptor {
        shape,
        return_kind,
        root_spec: RootSpec::Default,
        variadic: false,
        name,
        slots: BTreeMap::new(),
    }
    .encode()
}

/// Emits the lazy property getter method for one `#[js_interface]` field.
fn emit_field_getter(
    struct_ident: &Ident,
    generics: &Generics,
    field: &InterfaceField,
) -> TokenStream {
    let (impl_generics, ty_generics, where_clause) = generics.split_for_impl();
    let field_vis = &field.vis;
    let field_ident = &field.ident;
    let field_ty = &field.ty;
    let field_docs = &field.docs;
    let js_key = &field.js_key;
    let return_kind = if field.option_inner.is_some() {
        ReturnKind::Nullable
    } else {
        ReturnKind::Plain
    };
    let unreachable_msg = format!(
        "mires JS interface property '{struct_ident}.{js_key}' is only available on the mires JS \
         target"
    );

    if is_js_ident(js_key) {
        let section = encode_property_descriptor(Shape::Get, return_kind, js_key.clone());
        quote! {
            #(#field_docs)*
            #[must_use]
            #[allow(unexpected_cfgs, reason = "mires target cfg is supplied by cargo-mires")]
            #field_vis fn #field_ident(&self) -> #field_ty {
                #[cfg_attr(mires, unsafe(link_section = #section))]
                #[inline(never)]
                #[allow(
                    unused_variables,
                    reason = "marker body is a placeholder lowered by rustc_codegen_js"
                )]
                fn __mires_get #impl_generics (obj: #struct_ident #ty_generics) -> #field_ty #where_clause {
                    ::core::unreachable!(#unreachable_msg)
                }
                __mires_get(*self)
            }
        }
    } else {
        let section = encode_property_descriptor(Shape::Index, return_kind, String::new());
        quote! {
            #(#field_docs)*
            #[must_use]
            #[allow(unexpected_cfgs, reason = "mires target cfg is supplied by cargo-mires")]
            #field_vis fn #field_ident(&self) -> #field_ty {
                #[cfg_attr(mires, unsafe(link_section = #section))]
                #[inline(never)]
                #[allow(
                    unused_variables,
                    reason = "marker body is a placeholder lowered by rustc_codegen_js"
                )]
                fn __mires_get #impl_generics (obj: #struct_ident #ty_generics, key: &str) -> #field_ty #where_clause {
                    ::core::unreachable!(#unreachable_msg)
                }
                __mires_get(*self, #js_key)
            }
        }
    }
}

/// Emits the mutable property setter method (`set_<field>`) for a mutable `#[js_interface]` field.
fn emit_field_setter(
    struct_ident: &Ident,
    generics: &Generics,
    field: &InterfaceField,
    rt: &TokenStream,
) -> TokenStream {
    let (impl_generics, ty_generics, where_clause) = generics.split_for_impl();
    let field_vis = &field.vis;
    let setter_ident = format_ident!("set_{}", field.raw_name);
    let field_ty = &field.ty;
    let js_key = &field.js_key;
    let unreachable_msg = format!(
        "mires JS interface property setter '{struct_ident}.{js_key}' is only available on the \
         mires JS target"
    );

    let (marker_val_ty, arg_prep, method_where) = if field.option_inner.is_some() {
        let some_expr = field.erase_expr(quote! { v }, rt);
        (
            quote! { #rt::JsValue },
            quote! {
                let __mires_val = match value {
                    ::core::option::Option::Some(v) => #some_expr,
                    ::core::option::Option::None => #rt::JsValue::undefined(),
                };
            },
            field.host_value_where(rt),
        )
    } else if matches!(
        field.lowering,
        FieldValueLowering::AsValue | FieldValueLowering::DisposableCallback
    ) {
        let erased = field.erase_expr(quote! { value }, rt);
        (
            quote! { #rt::JsValue },
            quote! { let __mires_val = #erased; },
            quote! {},
        )
    } else {
        (
            quote! { #field_ty },
            quote! { let __mires_val = value; },
            quote! {},
        )
    };

    if is_js_ident(js_key) {
        let section = encode_property_descriptor(Shape::Set, ReturnKind::Plain, js_key.clone());
        quote! {
            #[allow(unexpected_cfgs, reason = "mires target cfg is supplied by cargo-mires")]
            #field_vis fn #setter_ident(&self, value: #field_ty) #method_where {
                #[cfg_attr(mires, unsafe(link_section = #section))]
                #[inline(never)]
                #[allow(
                    unused_variables,
                    reason = "marker body is a placeholder lowered by rustc_codegen_js"
                )]
                fn __mires_set #impl_generics (obj: #struct_ident #ty_generics, val: #marker_val_ty) #where_clause {
                    ::core::unreachable!(#unreachable_msg)
                }
                #arg_prep
                __mires_set(*self, __mires_val);
            }
        }
    } else {
        let section = encode_property_descriptor(Shape::IndexSet, ReturnKind::Plain, String::new());
        quote! {
            #[allow(unexpected_cfgs, reason = "mires target cfg is supplied by cargo-mires")]
            #field_vis fn #setter_ident(&self, value: #field_ty) #method_where {
                #[cfg_attr(mires, unsafe(link_section = #section))]
                #[inline(never)]
                #[allow(
                    unused_variables,
                    reason = "marker body is a placeholder lowered by rustc_codegen_js"
                )]
                fn __mires_set #impl_generics (obj: #struct_ident #ty_generics, key: &str, val: #marker_val_ty) #where_clause {
                    ::core::unreachable!(#unreachable_msg)
                }
                #arg_prep
                __mires_set(*self, #js_key, __mires_val);
            }
        }
    }
}

/// Emits the value and reactive `_getter` builder methods for one `#[js_interface]` field.
fn emit_builder_field_methods(field: &InterfaceField, rt: &TokenStream) -> TokenStream {
    let field_vis = &field.vis;
    let field_ident = &field.ident;
    let getter_ident = format_ident!("{}_getter", field.raw_name);
    let field_ty = &field.ty;
    let js_key = &field.js_key;
    let method_where = field.host_value_where(rt);

    if field.option_inner.is_some() {
        let some_expr = field.erase_expr(quote! { v }, rt);
        quote! {
            #[must_use]
            #field_vis fn #field_ident(self, value: #field_ty) -> Self #method_where {
                let __mires_val = match value {
                    ::core::option::Option::Some(v) => #some_expr,
                    ::core::option::Option::None => #rt::JsValue::undefined(),
                };
                let _ = self.obj.set(#js_key, __mires_val);
                self
            }

            #[must_use]
            #field_vis fn #getter_ident<__MiresF: ::core::ops::Fn() -> #field_ty + 'static>(
                self,
                getter: __MiresF,
            ) -> Self #method_where {
                self.obj.define_getter(#js_key, move || match getter() {
                    ::core::option::Option::Some(v) => #some_expr,
                    ::core::option::Option::None => #rt::JsValue::undefined(),
                });
                self
            }
        }
    } else if matches!(field.lowering, FieldValueLowering::HostValue { .. }) {
        quote! {
            #[must_use]
            #field_vis fn #field_ident(self, value: #field_ty) -> Self #method_where {
                let _ = self.obj.set(#js_key, #rt::JsValue::erase(value));
                self
            }

            #[must_use]
            #field_vis fn #getter_ident<__MiresF: #rt::IntoJsCallback<(), #field_ty>>(
                self,
                getter: __MiresF,
            ) -> Self #method_where {
                self.obj.define_getter(#js_key, getter);
                self
            }
        }
    } else {
        let value_expr = field.erase_expr(quote! { value }, rt);
        let getter_expr = field.erase_expr(quote! { getter() }, rt);
        quote! {
            #[must_use]
            #field_vis fn #field_ident(self, value: #field_ty) -> Self {
                let _ = self.obj.set(#js_key, #value_expr);
                self
            }

            #[must_use]
            #field_vis fn #getter_ident<__MiresF: ::core::ops::Fn() -> #field_ty + 'static>(
                self,
                getter: __MiresF,
            ) -> Self {
                self.obj.define_getter(#js_key, move || #getter_expr);
                self
            }
        }
    }
}

/// Emits the typed, getter-capable `<StructName>Builder` type and impls.
fn emit_builder(
    struct_ident: &Ident,
    builder_ident: &Ident,
    vis: &Visibility,
    parsed_generics: &ParsedGenerics<'_>,
    fields: &[InterfaceField],
    rt: &TokenStream,
) -> TokenStream {
    let generics = parsed_generics.generics;
    let (impl_generics, ty_generics, where_clause) = generics.split_for_impl();
    let methods: Vec<TokenStream> = fields
        .iter()
        .map(|field| emit_builder_field_methods(field, rt))
        .collect();
    let struct_prefix = parsed_generics.type_path_prefix(struct_ident);

    let (builder_marker_field, builder_marker_init) = if parsed_generics.is_generic() {
        let phantom_tuple = parsed_generics.phantom_tuple();
        (
            quote! { _marker: ::core::marker::PhantomData<fn() -> #phantom_tuple>, },
            quote! { _marker: ::core::marker::PhantomData, },
        )
    } else {
        (quote! {}, quote! {})
    };

    quote! {
        #vis struct #builder_ident #generics #where_clause {
            obj: #rt::JsObject,
            #builder_marker_field
        }

        impl #impl_generics #builder_ident #ty_generics #where_clause {
            /// Creates a new empty builder backed by a fresh JavaScript object.
            #[must_use]
            #vis fn new() -> Self {
                Self {
                    obj: #rt::JsObject::new(),
                    #builder_marker_init
                }
            }

            #(#methods)*

            /// Finalizes the builder and returns the typed JavaScript interface view.
            #[must_use]
            #vis fn build(self) -> #struct_ident #ty_generics {
                #struct_prefix::from_value_unchecked(self.obj.as_value())
            }
        }

        impl #impl_generics ::core::default::Default for #builder_ident #ty_generics #where_clause {
            fn default() -> Self {
                Self::new()
            }
        }
    }
}

/// Returns `base` with an additional `where` predicate appended.
fn where_clause_with_predicate(
    base: Option<&WhereClause>,
    predicate: WherePredicate,
) -> WhereClause {
    let mut clause = base.cloned().unwrap_or_else(|| syn::parse_quote!(where));
    clause.predicates.push(predicate);
    clause
}

/// Whether `extends` already explicitly includes `JsObject` (so we avoid a duplicate `From` impl).
fn extends_contains_js_object(extends: &[TypePath]) -> bool {
    extends.iter().any(|base| {
        base.qself.is_none()
            && base.path.segments.last().is_some_and(|seg| {
                seg.ident == "JsObject" && matches!(seg.arguments, PathArguments::None)
            })
    })
}

/// Emits zero-cost safe `From<Self> for Base` upcast impls for each `extends` base type.
fn emit_extends_impls(
    ident: &Ident,
    generics: &Generics,
    extends: &[TypePath],
) -> syn::Result<Vec<TokenStream>> {
    let (impl_generics, ty_generics, where_clause) = generics.split_for_impl();
    let self_rendered = quote!(#ident #ty_generics).to_string();
    let mut impls = Vec::with_capacity(extends.len());
    for base in extends {
        let is_self = base.qself.is_none()
            && (base.path.is_ident(ident)
                || (base.path.segments.len() == 1
                    && base.path.segments[0].ident == *ident
                    && quote!(#base).to_string() == self_rendered));
        if is_self {
            return Err(syn::Error::new(
                base.span(),
                format!("`#[js_interface]` type `{ident}` cannot extend itself"),
            ));
        }
        let needs_angle_brackets = base.qself.is_some()
            || base
                .path
                .segments
                .iter()
                .any(|seg| !matches!(seg.arguments, PathArguments::None));
        let from_call = if needs_angle_brackets {
            quote! { <#base>::from_value_unchecked(value.as_value()) }
        } else {
            quote! { #base::from_value_unchecked(value.as_value()) }
        };
        impls.push(quote! {
            impl #impl_generics ::core::convert::From<#ident #ty_generics> for #base #where_clause {
                #[inline]
                fn from(value: #ident #ty_generics) -> Self {
                    #from_call
                }
            }
        });
    }
    Ok(impls)
}

/// Emits `#[derive(..)]` (for non-generic structs) or manual `Clone`/`Copy` impls (for generic
/// structs), along with `HostSealed` and `HostValue` impls.
struct CloneCopyAndHostTokens {
    derive_attr: TokenStream,
    clone_copy_impls: TokenStream,
    host_impls: TokenStream,
    accessors_need_copy_bound: bool,
}

fn emit_clone_copy_and_host_impls(
    ident: &Ident,
    parsed_generics: &ParsedGenerics<'_>,
    attrs: &[Attribute],
    rt: &TokenStream,
) -> CloneCopyAndHostTokens {
    let generics = parsed_generics.generics;
    let (impl_generics, ty_generics, where_clause) = generics.split_for_impl();
    let (has_clone, has_copy) = check_existing_clone_copy(attrs);

    if !parsed_generics.is_generic() {
        let derive_attr = match (has_clone, has_copy) {
            (true, true) => quote! {},
            (true, false) => quote! { #[derive(::core::marker::Copy)] },
            (false, true) => quote! { #[derive(::core::clone::Clone)] },
            (false, false) => quote! { #[derive(::core::clone::Clone, ::core::marker::Copy)] },
        };
        let host_impls = quote! {
            impl #impl_generics #rt::HostSealed for #ident #ty_generics #where_clause {}

            impl #impl_generics #rt::HostValue for #ident #ty_generics #where_clause {
                fn accepts(value: #rt::JsValue) -> bool {
                    value.is_object()
                }
            }
        };
        return CloneCopyAndHostTokens {
            derive_attr,
            clone_copy_impls: quote! {},
            host_impls,
            accessors_need_copy_bound: false,
        };
    }

    let clone_impl = if has_clone {
        quote! {}
    } else if has_copy {
        let clone_where = where_clause_with_predicate(
            where_clause,
            syn::parse_quote!(Self: ::core::marker::Copy),
        );
        quote! {
            impl #impl_generics ::core::clone::Clone for #ident #ty_generics #clone_where {
                fn clone(&self) -> Self {
                    *self
                }
            }
        }
    } else {
        quote! {
            impl #impl_generics ::core::clone::Clone for #ident #ty_generics #where_clause {
                fn clone(&self) -> Self {
                    *self
                }
            }
        }
    };

    let copy_impl = if has_copy {
        quote! {}
    } else if has_clone {
        let copy_where = where_clause_with_predicate(
            where_clause,
            syn::parse_quote!(Self: ::core::clone::Clone),
        );
        quote! {
            impl #impl_generics ::core::marker::Copy for #ident #ty_generics #copy_where {}
        }
    } else {
        quote! {
            impl #impl_generics ::core::marker::Copy for #ident #ty_generics #where_clause {}
        }
    };

    let accessors_need_copy_bound = has_clone || has_copy;
    let host_impls = if accessors_need_copy_bound {
        let hv_where = where_clause_with_predicate(
            where_clause,
            syn::parse_quote!(Self: ::core::marker::Copy),
        );
        quote! {
            impl #impl_generics #rt::HostSealed for #ident #ty_generics #hv_where {}

            impl #impl_generics #rt::HostValue for #ident #ty_generics #hv_where {
                fn accepts(value: #rt::JsValue) -> bool {
                    value.is_object()
                }
            }
        }
    } else {
        quote! {
            impl #impl_generics #rt::HostSealed for #ident #ty_generics #where_clause {}

            impl #impl_generics #rt::HostValue for #ident #ty_generics #where_clause {
                fn accepts(value: #rt::JsValue) -> bool {
                    value.is_object()
                }
            }
        }
    };

    CloneCopyAndHostTokens {
        derive_attr: quote! {},
        clone_copy_impls: quote! {
            #clone_impl
            #copy_impl
        },
        host_impls,
        accessors_need_copy_bound,
    }
}

/// Entry point for `#[js_interface]`.
pub(crate) fn expand_interface(attr: TokenStream, item: TokenStream) -> syn::Result<TokenStream> {
    let args: InterfaceAttr = syn::parse2(attr)?;
    let parsed: Item = syn::parse2(item)?;
    let Item::Struct(item_struct) = parsed else {
        return Err(syn::Error::new(
            parsed.span(),
            "`#[js_interface]` can only be applied to structs with named fields",
        ));
    };

    let parsed_generics = parse_generics(&item_struct.generics)?;
    let Fields::Named(named_fields) = &item_struct.fields else {
        return Err(syn::Error::new(
            item_struct.fields.span(),
            "`#[js_interface]` requires a struct with named fields, \
             e.g. `pub struct Props { pub count: i32 }`",
        ));
    };

    for attr in &item_struct.attrs {
        if attr.path().is_ident("js") {
            return Err(syn::Error::new(
                attr.span(),
                "place container options inside `#[js_interface(..)]` rather than a separate \
                 `#[js(..)]` attribute",
            ));
        }
    }

    let has_transparent = check_existing_repr(&item_struct.attrs)?;
    let repr_attr = if has_transparent {
        quote! {}
    } else {
        quote! { #[repr(transparent)] }
    };

    let fields = parse_fields(named_fields, &args, &parsed_generics.type_param_names)?;
    let rt = rt_support_path(args.crate_path.as_ref());
    let ident = &item_struct.ident;
    let vis = &item_struct.vis;
    let kept_attrs = &item_struct.attrs;
    let generics = &item_struct.generics;
    let (impl_generics, ty_generics, where_clause) = generics.split_for_impl();
    let builder_ident = format_ident!("{ident}Builder");
    let builder_prefix = parsed_generics.type_path_prefix(&builder_ident);
    let ts_const_ident = Ident::new(OPAQUE_TS_CONST_NAME, Span::call_site());
    let ts_type = args.ts.unwrap_or_else(|| {
        synthesize_ts_interface(&fields, &args.extends, &parsed_generics.type_param_names)
    });

    let extends_impls = emit_extends_impls(ident, generics, &args.extends)?;
    let from_js_object_impl = if extends_contains_js_object(&args.extends) {
        quote! {}
    } else {
        quote! {
            impl #impl_generics ::core::convert::From<#ident #ty_generics> for #rt::JsObject #where_clause {
                fn from(value: #ident #ty_generics) -> Self {
                    value.as_object()
                }
            }
        }
    };

    let CloneCopyAndHostTokens {
        derive_attr,
        clone_copy_impls,
        host_impls,
        accessors_need_copy_bound,
    } = emit_clone_copy_and_host_impls(ident, &parsed_generics, kept_attrs, &rt);

    let (marker_field, marker_init) = if parsed_generics.is_generic() {
        let phantom_tuple = parsed_generics.phantom_tuple();
        (
            quote! { _marker: ::core::marker::PhantomData<fn() -> #phantom_tuple>, },
            quote! { _marker: ::core::marker::PhantomData, },
        )
    } else {
        (quote! {}, quote! {})
    };

    let mut accessors = Vec::with_capacity(fields.len() * 2);
    for field in &fields {
        accessors.push(emit_field_getter(ident, generics, field));
        if field.mutable {
            accessors.push(emit_field_setter(ident, generics, field, &rt));
        }
    }
    let (inline_accessors, copy_bounded_accessors) = if accessors_need_copy_bound {
        let acc_where = where_clause_with_predicate(
            where_clause,
            syn::parse_quote!(Self: ::core::marker::Copy),
        );
        (
            quote! {},
            quote! {
                impl #impl_generics #ident #ty_generics #acc_where {
                    #(#accessors)*
                }
            },
        )
    } else {
        (quote! { #(#accessors)* }, quote! {})
    };

    let builder_tokens = emit_builder(ident, &builder_ident, vis, &parsed_generics, &fields, &rt);
    let mut ts_dep_tys: Vec<TokenStream> =
        args.extends.iter().map(|base| quote! { #base }).collect();
    for field in &fields {
        let ty = &field.ty;
        if !matches!(unwrap_type(ty), Type::Reference(_) | Type::Slice(_)) {
            ts_dep_tys.push(quote! { #ty });
        }
    }
    let ts_deps_fn = if ts_dep_tys.is_empty() {
        quote! {}
    } else {
        quote! {
            #[doc(hidden)]
            #[allow(dead_code, reason = "queried by rustc_codegen_mires to emit referenced TypeScript definitions")]
            fn __mires_ts_deps(_: (#(#ts_dep_tys,)*)) {}
        }
    };

    Ok(quote! {
        #(#kept_attrs)*
        #repr_attr
        #derive_attr
        #vis struct #ident #generics #where_clause {
            #[allow(dead_code, reason = "opaque host interface handle lowered by backend")]
            handle: #rt::HostHandle,
            #marker_field
        }

        #clone_copy_impls

        #host_impls

        impl #impl_generics ::core::convert::From<#ident #ty_generics> for #rt::JsValue #where_clause {
            fn from(value: #ident #ty_generics) -> Self {
                value.as_value()
            }
        }

        #from_js_object_impl

        #(#extends_impls)*

        impl #impl_generics #ident #ty_generics #where_clause {
            #[doc(hidden)]
            pub const #ts_const_ident: &'static str = #ts_type;

            #ts_deps_fn

            /// Erases this typed JavaScript interface view to an opaque [`JsValue`].
            #[must_use]
            pub fn as_value(self) -> #rt::JsValue {
                self.handle.as_value()
            }

            /// Views this interface handle as a dynamic [`JsObject`].
            #[must_use]
            pub fn as_object(self) -> #rt::JsObject {
                #rt::JsObject::from_value_unchecked(self.as_value())
            }

            /// Wraps a [`JsValue`] as this typed interface view without runtime type checks.
            #[must_use]
            pub fn from_value_unchecked(value: #rt::JsValue) -> Self {
                Self {
                    handle: #rt::HostHandle::from_value(value),
                    #marker_init
                }
            }

            /// Creates a typed, getter-capable builder for constructing this JavaScript object.
            #[must_use]
            #vis fn builder() -> #builder_ident #ty_generics {
                #builder_prefix::new()
            }

            #inline_accessors
        }

        #copy_bounded_accessors

        #builder_tokens
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn expand_str(attr: &str, item: &str) -> Result<String, String> {
        let attr_ts: TokenStream = attr.parse().expect("attr tokens parse");
        let item_ts: TokenStream = item.parse().expect("item tokens parse");
        expand_interface(attr_ts, item_ts)
            .map(|tokens| tokens.to_string())
            .map_err(|err| err.to_string())
    }

    fn extract_ts_const(expanded: &str) -> String {
        let marker = r#"pub const __MIRES_TS_TYPE : & 'static str = "#;
        let start = expanded
            .find(marker)
            .expect("expanded output contains __MIRES_TS_TYPE")
            + marker.len();
        let rest = &expanded[start..];
        let end = rest.find(" ;").expect("const ends with semicolon");
        let lit: LitStr = syn::parse_str(rest[..end].trim()).expect("TS literal parses");
        lit.value()
    }

    #[test]
    fn expands_counter_props_with_getters_setters_builder_and_ts_synthesis() {
        let expanded = expand_str(
            r#"rename_all = "camelCase""#,
            r#"
                pub struct CounterProps {
                    pub initial_count: i32,
                    pub label: Option<JsString>,
                    pub on_change: JsFn<(i32,), ()>,
                    #[js(rename = "data-id")]
                    pub data_id: JsString,
                    #[js(mutable)]
                    pub count: i32,
                    #[js(readonly)]
                    pub id: JsString,
                }
            "#,
        )
        .unwrap();

        syn::parse_file(&expanded).expect("expanded interface parses as valid Rust");
        assert!(expanded.contains("# [repr (transparent)]"), "{expanded}");
        assert!(
            expanded.contains("derive (:: core :: clone :: Clone , :: core :: marker :: Copy)"),
            "{expanded}"
        );
        assert!(
            expanded.contains("handle : :: mires :: __export :: HostHandle"),
            "{expanded}"
        );
        assert!(
            expanded.contains("impl :: mires :: __export :: HostSealed for CounterProps"),
            "{expanded}"
        );
        assert!(
            expanded.contains("impl :: mires :: __export :: HostValue for CounterProps"),
            "{expanded}"
        );
        assert!(expanded.contains("value . is_object ()"), "{expanded}");
        assert!(
            expanded.contains("pub struct CounterPropsBuilder"),
            "{expanded}"
        );

        // Synthesized inline TypeScript interface shape.
        assert_eq!(
            extract_ts_const(&expanded),
            r#"{ readonly initialCount: number; readonly label?: string; readonly onChange: (arg0: number) => void; readonly "data-id": string; count: number; readonly id: string }"#
        );

        // Plain identifier getters use `Shape::Get` (`g-` / `gn`).
        assert!(
            expanded.contains("rcgjs.ext.3.g-.-.0,12.initialCount"),
            "{expanded}"
        );
        assert!(
            expanded.contains("rcgjs.ext.3.gn.-.0,5.label"),
            "{expanded}"
        );
        assert!(
            expanded.contains("rcgjs.ext.3.g-.-.0,8.onChange"),
            "{expanded}"
        );
        // Non-identifier key uses `Shape::Index` (`i-`) with `"data-id"` argument.
        assert!(expanded.contains("rcgjs.ext.3.i-.-.0,0."), "{expanded}");
        assert!(
            expanded.contains(r#"__mires_get (* self , "data-id")"#),
            "{expanded}"
        );
        // Mutable field emits `set_count` with `Shape::Set` (`t-`), readonly fields do not.
        assert!(expanded.contains("pub fn set_count"), "{expanded}");
        assert!(
            expanded.contains("rcgjs.ext.3.t-.-.0,5.count"),
            "{expanded}"
        );
        assert!(!expanded.contains("fn set_initial_count"), "{expanded}");
        assert!(!expanded.contains("fn set_id"), "{expanded}");
        // Builder emits value and lazy getter methods for every field.
        assert!(
            expanded.contains("pub fn initial_count_getter"),
            "{expanded}"
        );
        assert!(expanded.contains("pub fn label_getter"), "{expanded}");
        assert!(expanded.contains("pub fn data_id_getter"), "{expanded}");
        assert!(expanded.contains("define_getter"), "{expanded}");
        // Field `#[js(..)]` attributes must be stripped.
        assert!(!expanded.contains("# [js"), "{expanded}");
    }

    #[test]
    fn explicit_ts_mutable_container_readonly_override_and_crate_override() {
        let expanded = expand_str(
            r#"ts = "MutableProps", rename_all = "camelCase", mutable, crate = mires_js"#,
            r#"
                #[repr(transparent)]
                #[derive(Clone, Copy)]
                pub struct MutableProps {
                    pub item_count: i32,
                    #[js(readonly)]
                    pub fixed_id: JsString,
                    #[js(rename = "aria-label")]
                    pub aria_label: Option<JsString>,
                }
            "#,
        )
        .unwrap();

        syn::parse_file(&expanded).expect("expanded mutable interface parses as valid Rust");
        assert_eq!(extract_ts_const(&expanded), "MutableProps");
        assert_eq!(
            expanded.matches("repr (transparent)").count(),
            1,
            "{expanded}"
        );
        assert_eq!(expanded.matches("derive (").count(), 1, "{expanded}");
        assert!(
            expanded.contains("mires_js :: __export :: HostHandle"),
            "{expanded}"
        );
        assert!(expanded.contains("pub fn set_item_count"), "{expanded}");
        assert!(!expanded.contains("fn set_fixed_id"), "{expanded}");
        assert!(expanded.contains("pub fn set_aria_label"), "{expanded}");
        // Optional non-identifier getter uses `in` and setter uses `j-` with JsValue conversion.
        assert!(expanded.contains("rcgjs.ext.3.in.-.0,0."), "{expanded}");
        assert!(expanded.contains("rcgjs.ext.3.j-.-.0,0."), "{expanded}");
        assert!(
            expanded.contains("mires_js :: __export :: JsValue :: undefined ()"),
            "{expanded}"
        );
    }

    #[test]
    fn synthesizes_ts_for_all_supported_type_mappings_and_empty_struct() {
        let empty = expand_str("", "pub struct EmptyProps {}").unwrap();
        syn::parse_file(&empty).expect("empty interface parses");
        assert_eq!(extract_ts_const(&empty), "{}");

        let rich = expand_str(
            r#"rename_all = "camelCase""#,
            r#"
                pub struct RichProps {
                    pub flag: bool,
                    pub small: u16,
                    pub num: f64,
                    pub big_i: i64,
                    pub big_u: u128,
                    pub s1: JsString,
                    pub s2: String,
                    pub s3: &'static str,
                    pub bytes: JsUint8Array,
                    pub any_val: JsValue,
                    pub raw_handle: HostHandle,
                    pub obj: JsObject,
                    pub arr: JsArray<i32>,
                    pub fn_arr: JsArray<JsFn<(), ()>>,
                    pub prom: Promise,
                    pub typed_prom: TypedPromise<JsString>,
                    pub result_prom: TypedPromise<Result<i32, JsError>>,
                    pub void_prom: TypedPromise<()>,
                    pub cb: JsFn<(i32, JsString), bool>,
                    pub cb_void: JsFn<(), ()>,
                    pub cb_default_ret: JsFn<(bool,)>,
                    pub opt_cb: Option<JsFn<(i32,), ()>>,
                    pub custom: CustomOpaque,
                }
            "#,
        )
        .unwrap();

        syn::parse_file(&rich).expect("rich interface parses");
        assert_eq!(
            extract_ts_const(&rich),
            concat!(
                "{ ",
                "readonly flag: boolean; ",
                "readonly small: number; ",
                "readonly num: number; ",
                "readonly bigI: bigint; ",
                "readonly bigU: bigint; ",
                "readonly s1: string; ",
                "readonly s2: string; ",
                "readonly s3: string; ",
                "readonly bytes: Uint8Array; ",
                "readonly anyVal: unknown; ",
                "readonly rawHandle: unknown; ",
                "readonly obj: Record<string, unknown>; ",
                "readonly arr: number[]; ",
                "readonly fnArr: (() => void)[]; ",
                "readonly prom: Promise<unknown>; ",
                "readonly typedProm: Promise<string>; ",
                "readonly resultProm: Promise<number>; ",
                "readonly voidProm: Promise<void>; ",
                "readonly cb: (arg0: number, arg1: string) => boolean; ",
                "readonly cbVoid: () => void; ",
                "readonly cbDefaultRet: (arg0: boolean) => void; ",
                "readonly optCb?: (arg0: number) => void; ",
                "readonly custom: unknown",
                " }"
            )
        );
    }

    #[test]
    fn supports_all_five_rename_all_rules_and_raw_identifiers() {
        for (rule, expected_key) in [
            ("camelCase", "userName"),
            ("snake_case", "user_name"),
            ("PascalCase", "UserName"),
            ("kebab-case", "\"user-name\""),
            ("SCREAMING_SNAKE_CASE", "USER_NAME"),
        ] {
            let expanded = expand_str(
                &format!(r#"rename_all = "{rule}""#),
                "pub struct P { pub user_name: JsString }",
            )
            .unwrap();
            syn::parse_file(&expanded).expect("rename_all expansion parses");
            assert_eq!(
                extract_ts_const(&expanded),
                format!("{{ readonly {expected_key}: string }}"),
                "rule {rule}"
            );
        }

        let raw = expand_str("mutable", "pub struct InputProps { pub r#type: JsString }").unwrap();
        syn::parse_file(&raw).expect("raw ident expansion parses");
        assert_eq!(extract_ts_const(&raw), "{ type: string }");
        assert!(raw.contains("pub fn r#type"), "{raw}");
        assert!(raw.contains("pub fn set_type"), "{raw}");
        assert!(raw.contains("pub fn type_getter"), "{raw}");
        assert!(raw.contains("rcgjs.ext.3.g-.-.0,4.type"), "{raw}");
        assert!(raw.contains("rcgjs.ext.3.t-.-.0,4.type"), "{raw}");
    }

    #[test]
    fn deduplicates_partial_clone_and_copy_derives() {
        let only_clone =
            expand_str("", "#[derive(Clone)] pub struct OnlyClone { pub x: i32 }").unwrap();
        syn::parse_file(&only_clone).expect("only_clone parses");
        assert!(
            only_clone.contains("derive (:: core :: marker :: Copy)"),
            "{only_clone}"
        );
        assert!(
            !only_clone.contains(":: core :: clone :: Clone"),
            "{only_clone}"
        );

        let only_copy =
            expand_str("", "#[derive(Copy)] pub struct OnlyCopy { pub x: i32 }").unwrap();
        syn::parse_file(&only_copy).expect("only_copy parses");
        assert!(
            only_copy.contains("derive (:: core :: clone :: Clone)"),
            "{only_copy}"
        );
        assert!(
            !only_copy.contains(":: core :: marker :: Copy"),
            "{only_copy}"
        );
    }

    #[test]
    fn generic_list_props_with_phantom_manual_copy_builder_and_ts() {
        let expanded = expand_str(
            r#"rename_all = "camelCase""#,
            r#"
                pub struct ListProps<T> {
                    pub items: JsArray<T>,
                    pub on_select: JsFn<(T,), ()>,
                    pub selected: Option<T>,
                    pub label: JsString,
                }
            "#,
        )
        .unwrap();

        syn::parse_file(&expanded).expect("generic interface parses as valid Rust");
        assert!(expanded.contains("# [repr (transparent)]"), "{expanded}");
        assert!(!expanded.contains("derive ("), "{expanded}");
        assert!(
            expanded.contains("_marker : :: core :: marker :: PhantomData < fn () -> (T ,) >"),
            "{expanded}"
        );
        assert!(
            expanded.contains("impl < T > :: core :: clone :: Clone for ListProps < T >"),
            "{expanded}"
        );
        assert!(
            expanded.contains("impl < T > :: core :: marker :: Copy for ListProps < T >"),
            "{expanded}"
        );
        assert!(
            expanded.contains("impl < T > :: mires :: __export :: HostSealed for ListProps < T >"),
            "{expanded}"
        );
        assert!(
            expanded.contains("impl < T > :: mires :: __export :: HostValue for ListProps < T >"),
            "{expanded}"
        );
        assert!(
            expanded.contains(
                "impl < T > :: core :: convert :: From < ListProps < T > > for :: mires :: __export :: JsObject"
            ),
            "{expanded}"
        );
        assert!(
            expanded.contains("pub struct ListPropsBuilder < T >"),
            "{expanded}"
        );
        assert!(
            expanded.contains(":: mires :: __export :: JsObject :: __erase_array (value)"),
            "{expanded}"
        );
        assert!(
            expanded.contains("where T : :: mires :: __export :: HostValue"),
            "{expanded}"
        );
        assert_eq!(
            extract_ts_const(&expanded),
            "{ readonly items: T[]; readonly onSelect: (arg0: T) => void; readonly selected?: T; readonly label: string }"
        );
        // Never emit unsafe blocks, unsafe fn, or unsafe impl in user crates.
        assert!(!expanded.contains("unsafe {"), "{expanded}");
        assert!(!expanded.contains("unsafe fn"), "{expanded}");
        assert!(!expanded.contains("unsafe impl"), "{expanded}");
    }

    #[test]
    fn multi_param_generics_bounds_and_where_clauses() {
        let map_expanded = expand_str(
            r#"rename_all = "camelCase", mutable"#,
            r#"
                pub struct MapProps<K, V>
                where
                    K: 'static,
                {
                    pub keys: JsArray<K>,
                    pub values: JsArray<V>,
                    pub on_pair: JsFn<(K, V), bool>,
                    pub active: Option<V>,
                }
            "#,
        )
        .unwrap();

        syn::parse_file(&map_expanded).expect("multi-param generic interface parses as valid Rust");
        assert!(
            map_expanded.contains("PhantomData < fn () -> (K , V) >"),
            "{map_expanded}"
        );
        assert!(
            map_expanded.contains("pub struct MapPropsBuilder < K , V > where K : 'static"),
            "{map_expanded}"
        );
        assert!(
            map_expanded.contains(
                "impl < K , V > :: core :: marker :: Copy for MapProps < K , V > where K : 'static"
            ),
            "{map_expanded}"
        );
        assert!(
            map_expanded.contains("fn set_active (& self , value : Option < V >) where V : :: mires :: __export :: HostValue"),
            "{map_expanded}"
        );
        assert_eq!(
            extract_ts_const(&map_expanded),
            "{ keys: K[]; values: V[]; onPair: (arg0: K, arg1: V) => boolean; active?: V }"
        );

        let bounded = expand_str(
            "",
            "pub struct AccessorProps<T: HostValue> { pub current: T }",
        )
        .unwrap();
        syn::parse_file(&bounded).expect("bounded generic interface parses as valid Rust");
        assert!(
            bounded.contains("pub struct AccessorProps < T : HostValue >"),
            "{bounded}"
        );
        assert!(
            bounded.contains("pub struct AccessorPropsBuilder < T : HostValue >"),
            "{bounded}"
        );
        assert_eq!(extract_ts_const(&bounded), "{ readonly current: T }");
    }

    #[test]
    fn extends_single_multiple_empty_generic_and_ts_override() {
        let single = expand_str(
            r#"extends = BaseProps"#,
            "pub struct ButtonProps { pub label: JsString }",
        )
        .unwrap();
        syn::parse_file(&single).expect("single extends interface parses");
        assert_eq!(
            extract_ts_const(&single),
            "BaseProps & { readonly label: string }"
        );
        assert!(
            single.contains(
                "impl :: core :: convert :: From < ButtonProps > for BaseProps { # [inline] fn from (value : ButtonProps) -> Self { BaseProps :: from_value_unchecked (value . as_value ()) } }"
            ),
            "{single}"
        );

        let multi_empty = expand_str(
            "extends(BaseA, crate::props::BaseB,)",
            "pub struct EmptySub {}",
        )
        .unwrap();
        syn::parse_file(&multi_empty).expect("multi extends empty interface parses");
        assert_eq!(extract_ts_const(&multi_empty), "BaseA & BaseB");
        assert!(
            multi_empty.contains("From < EmptySub > for BaseA"),
            "{multi_empty}"
        );
        assert!(
            multi_empty.contains("From < EmptySub > for crate :: props :: BaseB"),
            "{multi_empty}"
        );
        // Empty struct has no property markers at all -> literally zero `unsafe` tokens anywhere.
        assert!(!multi_empty.contains("unsafe"), "{multi_empty}");

        let generic_base = expand_str(
            r#"extends = ListProps<T>, rename_all = "camelCase""#,
            "pub struct FilterListProps<T> { pub search_query: JsString }",
        )
        .unwrap();
        syn::parse_file(&generic_base).expect("generic extends interface parses");
        assert_eq!(
            extract_ts_const(&generic_base),
            "ListProps<T> & { readonly searchQuery: string }"
        );
        assert!(
            generic_base.contains(
                "impl < T > :: core :: convert :: From < FilterListProps < T > > for ListProps < T > { # [inline] fn from (value : FilterListProps < T >) -> Self { < ListProps < T > > :: from_value_unchecked (value . as_value ()) } }"
            ),
            "{generic_base}"
        );

        let custom_ts = expand_str(
            r#"ts = "CustomSub<T>", extends = BaseProps"#,
            "pub struct CustomSub<T> { pub item: T }",
        )
        .unwrap();
        syn::parse_file(&custom_ts).expect("custom ts + extends + generic parses");
        assert_eq!(extract_ts_const(&custom_ts), "CustomSub<T>");
        assert!(
            custom_ts.contains(
                "impl < T > :: core :: convert :: From < CustomSub < T > > for BaseProps"
            ),
            "{custom_ts}"
        );

        let ext_obj = expand_str(
            "extends = JsObject",
            "pub struct DynProps { pub tag: JsString }",
        )
        .unwrap();
        syn::parse_file(&ext_obj).expect("extends = JsObject parses");
        assert_eq!(
            extract_ts_const(&ext_obj),
            "Record<string, unknown> & { readonly tag: string }"
        );
        // Must emit exactly one `From<DynProps> for JsObject` (no duplicate).
        assert_eq!(
            ext_obj.matches("for JsObject").count()
                + ext_obj
                    .matches("for :: mires :: __export :: JsObject")
                    .count(),
            1,
            "{ext_obj}"
        );
    }

    #[test]
    fn richer_framework_field_types_js_object_host_box_and_disposable_callback() {
        let expanded = expand_str(
            r#"rename_all = "camelCase", mutable"#,
            r#"
                pub struct FrameworkProps<T> {
                    pub extra: JsObject,
                    pub boxed: HostBox<T>,
                    pub opt_boxed: Option<HostBox<T>>,
                    pub on_dispose: DisposableCallback<(i32,), ()>,
                    pub opt_dispose: Option<DisposableCallback<(T,), bool>>,
                    pub pending: TypedPromise<T>,
                }
            "#,
        )
        .unwrap();

        syn::parse_file(&expanded).expect("framework field types interface parses");
        assert_eq!(
            extract_ts_const(&expanded),
            concat!(
                "{ ",
                "extra: Record<string, unknown>; ",
                "boxed: HostBox<T>; ",
                "optBoxed?: HostBox<T>; ",
                "onDispose: ((arg0: number) => void) & { dispose(): void }; ",
                "optDispose?: ((arg0: T) => boolean) & { dispose(): void }; ",
                "pending: Promise<T>",
                " }"
            )
        );
        // HostBox and TypedPromise erase via `.as_value()`; DisposableCallback erases via
        // `.forget().as_value()` to transfer ownership cleanly to JS.
        assert!(expanded.contains("value . as_value ()"), "{expanded}");
        assert!(
            expanded.contains("value . forget () . as_value ()"),
            "{expanded}"
        );
        assert!(
            expanded.contains("getter () . forget () . as_value ()"),
            "{expanded}"
        );
        // None of these framework wrapper fields should require `T: HostValue`.
        assert!(
            !expanded.contains("where T : :: mires :: __export :: HostValue"),
            "{expanded}"
        );
    }

    #[test]
    fn rejects_invalid_items_and_attributes() {
        for (attr, item, expected) in [
            ("", "pub fn f() {}", "only be applied to structs"),
            ("", "pub enum E { A }", "only be applied to structs"),
            (
                "",
                "pub struct Unit;",
                "requires a struct with named fields",
            ),
            (
                "",
                "pub struct Tuple(i32);",
                "requires a struct with named fields",
            ),
            (
                "",
                "pub struct Borrowed<'a> { pub s: &'a str }",
                "does not support lifetime parameters",
            ),
            (
                "",
                "pub struct Fixed<const N: usize> { pub x: i32 }",
                "does not support const generic parameters",
            ),
            (
                "",
                "#[repr(C)] pub struct BadRepr { pub x: i32 }",
                "conflicts with existing `#[repr(..)]`",
            ),
            (
                "",
                "#[js(mutable)] pub struct BadContainer { pub x: i32 }",
                "place container options inside `#[js_interface(..)]`",
            ),
            (
                r#"ts = """#,
                "pub struct P { pub x: i32 }",
                "must not be empty",
            ),
            (
                r#"ts = "   ""#,
                "pub struct P { pub x: i32 }",
                "must not be empty",
            ),
            (
                "ts",
                "pub struct P { pub x: i32 }",
                "`ts` in `#[js_interface(..)]` requires",
            ),
            (
                r#"ts = "A", ts = "B""#,
                "pub struct P { pub x: i32 }",
                "duplicate `ts`",
            ),
            (
                r#"rename_all = "weirdCase""#,
                "pub struct P { pub x: i32 }",
                "unknown `rename_all` convention",
            ),
            (
                r#"rename_all = "camelCase", rename_all = "snake_case""#,
                "pub struct P { pub x: i32 }",
                "duplicate `rename_all`",
            ),
            (
                "mutable = \"yes\"",
                "pub struct P { pub x: i32 }",
                "`mutable` in `#[js_interface(..)]` takes no value",
            ),
            (
                "mutable, mutable",
                "pub struct P { pub x: i32 }",
                "duplicate `mutable`",
            ),
            (
                "extends",
                "pub struct P { pub x: i32 }",
                "requires a base type or parenthesized list",
            ),
            (
                "extends =",
                "pub struct P { pub x: i32 }",
                "expected a Rust type path",
            ),
            (
                r#"extends = "BaseProps""#,
                "pub struct P { pub x: i32 }",
                "not a string literal",
            ),
            (
                "extends = (BaseA, BaseB)",
                "pub struct P { pub x: i32 }",
                "without `=` for multiple base types",
            ),
            (
                "extends()",
                "pub struct P { pub x: i32 }",
                "requires at least one base type",
            ),
            (
                "extends(,)",
                "pub struct P { pub x: i32 }",
                "expected a Rust type path",
            ),
            (
                "extends(BaseA, BaseA)",
                "pub struct P { pub x: i32 }",
                "duplicate base type",
            ),
            (
                "extends = BaseA, extends = BaseA",
                "pub struct P { pub x: i32 }",
                "duplicate base type",
            ),
            (
                "extends = SelfProps",
                "pub struct SelfProps { pub x: i32 }",
                "cannot extend itself",
            ),
            (
                "extends = SelfGeneric<T>",
                "pub struct SelfGeneric<T> { pub x: T }",
                "cannot extend itself",
            ),
            (
                "crate = a, crate = b",
                "pub struct P { pub x: i32 }",
                "duplicate `crate`",
            ),
            (
                "unknown_key",
                "pub struct P { pub x: i32 }",
                "unknown `#[js_interface]` argument `unknown_key`",
            ),
            (
                "",
                "pub struct P { #[js(mutable, readonly)] pub x: i32 }",
                "`mutable` and `readonly` cannot be combined",
            ),
            (
                "",
                r#"pub struct P { #[js(rename = "")] pub x: i32 }"#,
                "`rename` in `#[js(rename = \"..\")]` must not be empty",
            ),
            (
                "",
                r#"pub struct P { #[js(rename = "a", rename = "b")] pub x: i32 }"#,
                "duplicate `rename`",
            ),
            (
                "",
                "pub struct P { #[js(bogus)] pub x: i32 }",
                "unknown `#[js_interface]` field attribute `bogus`",
            ),
            (
                r#"rename_all = "camelCase""#,
                r#"pub struct P { pub foo_bar: i32, #[js(rename = "fooBar")] pub other: i32 }"#,
                "duplicate JavaScript property name `fooBar`",
            ),
        ] {
            let err = expand_str(attr, item).unwrap_err();
            assert!(
                err.contains(expected),
                "expected `{expected}` for `#[js_interface({attr})] {item}`, got `{err}`"
            );
        }
    }
}
