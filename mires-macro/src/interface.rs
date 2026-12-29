//! `#[js_interface]` expansion for zero-allocation typed JavaScript object/props views.

use std::collections::{BTreeMap, BTreeSet};

use mires_marker_abi::descriptor::{Descriptor, IndexedRoot, JsOp, MemberRoot, ReturnKind};
use mires_marker_abi::export::{
    is_js_param_reserved_word, is_ts_default_param_reserved_word, RenameRule, OPAQUE_TS_CONST_NAME,
};
use proc_macro2::{Span, TokenStream};
use quote::{format_ident, quote};
use syn::{
    parse::{Parse, ParseStream},
    punctuated::Punctuated,
    spanned::Spanned,
    Attribute, Field, Fields, GenericArgument, GenericParam, Generics, Ident, Item, LitStr, Path,
    PathArguments, Token, Type, TypePath, Visibility,
};

use crate::attr_common::{
    cfg_conjuncts, cfg_sets_contradict, check_existing_clone_copy, check_existing_repr,
    const_join_cfg_str_expr, emit_extends_impls, extract_cfg_attrs, extract_option_inner,
    parse_extends_arg, parse_rename_rule, parse_required_str, parse_ts_attr, push_extends_bases,
    reject_flag_value, resolve_js_name, rt_support_path, set_once, strip_raw_ident,
    try_parse_crate_attr, unwrap_type_parens, validate_and_set_ts, where_clause_with_predicate,
    CfgAtom, ExtendsAttrSyntax, ExtendsFromStyle, TsEmptyPolicy,
};
use crate::is_js_ident;

const INTERFACE_EXTENDS_SYNTAX: ExtendsAttrSyntax = ExtendsAttrSyntax {
    attr_name: "js_interface",
    example_single: "BaseProps",
    example_multi: "BaseA, BaseB",
};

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

impl Parse for InterfaceEntry {
    fn parse(input: ParseStream<'_>) -> syn::Result<Self> {
        if let Some((span, path)) = try_parse_crate_attr(input, "js_interface")? {
            return Ok(Self::Crate(span, path));
        }

        let key: Ident = input.parse()?;
        match key.to_string().as_str() {
            "ts" => {
                let (span, value) =
                    parse_ts_attr(key.span(), input, "js_interface", "CounterProps")?;
                Ok(Self::Ts(span, value))
            }
            "rename_all" => {
                let lit = parse_required_str(
                    key.span(),
                    input,
                    "`rename_all` in `#[js_interface(..)]` requires a convention string, \
                     e.g. `#[js_interface(rename_all = \"camelCase\")]`",
                )?;
                Ok(Self::RenameAll(lit.span(), lit.value()))
            }
            "mutable" => {
                reject_flag_value(key.span(), input, "mutable", Some("js_interface"))?;
                Ok(Self::Mutable(key.span()))
            }
            "extends" => {
                parse_extends_arg(key.span(), input, INTERFACE_EXTENDS_SYNTAX).map(Self::Extends)
            }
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
        let mut mutable = None;
        let mut extends = Vec::new();
        let mut seen_extends = Vec::<String>::new();
        let mut crate_path = None;

        for entry in Punctuated::<InterfaceEntry, Token![,]>::parse_terminated(input)? {
            match entry {
                InterfaceEntry::Ts(span, value) => validate_and_set_ts(
                    &mut ts,
                    span,
                    value,
                    "js_interface",
                    TsEmptyPolicy::RejectEmpty {
                        omit_hint: "omit `ts` to synthesize an inline TypeScript interface",
                    },
                )?,
                InterfaceEntry::RenameAll(span, value) => {
                    if rename_all.is_some() {
                        return Err(syn::Error::new(
                            span,
                            "duplicate `rename_all` in `#[js_interface(..)]`",
                        ));
                    }
                    rename_all = Some(parse_rename_rule(&value, span)?);
                }
                InterfaceEntry::Mutable(span) => {
                    set_once(&mut mutable, span, (), "mutable", "js_interface")?;
                }
                InterfaceEntry::Extends(bases) => {
                    push_extends_bases(&mut extends, &mut seen_extends, bases, "js_interface")?;
                }
                InterfaceEntry::Crate(span, path) => {
                    set_once(&mut crate_path, span, path, "crate", "js_interface")?;
                }
            }
        }

        Ok(Self {
            ts,
            rename_all,
            mutable: mutable.is_some(),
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
    NoGetter(Span),
    Arg(Span, String),
    Args(Span, Vec<(Span, String)>),
}

impl Parse for FieldJsEntry {
    fn parse(input: ParseStream<'_>) -> syn::Result<Self> {
        let key: Ident = input.parse()?;
        match key.to_string().as_str() {
            "rename" => {
                let lit = parse_required_str(
                    key.span(),
                    input,
                    "`rename` in field `#[js(..)]` requires a JavaScript property name \
                     string, e.g. `#[js(rename = \"data-id\")]`",
                )?;
                Ok(Self::Rename(lit.span(), lit.value()))
            }
            "mutable" => {
                reject_flag_value(key.span(), input, "mutable", Some("js"))?;
                Ok(Self::Mutable(key.span()))
            }
            "readonly" => {
                reject_flag_value(key.span(), input, "readonly", Some("js"))?;
                Ok(Self::Readonly(key.span()))
            }
            "no_getter" => {
                reject_flag_value(key.span(), input, "no_getter", Some("js"))?;
                Ok(Self::NoGetter(key.span()))
            }
            "arg" => {
                let lit = parse_required_str(
                    key.span(),
                    input,
                    "`arg` in field `#[js(..)]` requires a JavaScript parameter name \
                     string, e.g. `#[js(arg = \"value\")]`",
                )?;
                Ok(Self::Arg(lit.span(), lit.value()))
            }
            "args" => {
                if !input.peek(syn::token::Paren) {
                    return Err(syn::Error::new(
                        key.span(),
                        "`args` in field `#[js(..)]` requires parenthesized parameter name \
                         strings, e.g. `#[js(args(\"a\", \"b\"))]`",
                    ));
                }
                let content;
                syn::parenthesized!(content in input);
                let lits = Punctuated::<LitStr, Token![,]>::parse_terminated(&content)?;
                let names = lits
                    .into_iter()
                    .map(|lit| (lit.span(), lit.value()))
                    .collect();
                Ok(Self::Args(key.span(), names))
            }
            other => Err(syn::Error::new(
                key.span(),
                format!(
                    "unknown `#[js_interface]` field attribute `{other}`; expected \
                     `rename = \"..\"`, `mutable`, `readonly`, `no_getter`, `arg = \"..\"`, or \
                     `args(\"..\", ..)`"
                ),
            )),
        }
    }
}

/// Mutability declared for one `#[js_interface]` property.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum FieldMutability {
    Mutable,
    Readonly,
}

/// Explicit callback parameter naming supplied via `#[js(arg = "..")]` or `#[js(args(..))]`.
enum CallbackArgNamesAttr {
    Single { span: Span, name: String },
    List { span: Span, names: Vec<String> },
}

impl CallbackArgNamesAttr {
    fn span(&self) -> Span {
        match self {
            Self::Single { span, .. } | Self::List { span, .. } => *span,
        }
    }

    fn into_names(self) -> Vec<String> {
        match self {
            Self::Single { name, .. } => vec![name],
            Self::List { names, .. } => names,
        }
    }
}

/// Parsed field-level `#[js(..)]` options for one `#[js_interface]` field.
#[derive(Default)]
struct FieldJsOpts {
    rename: Option<(Span, String)>,
    mutability: Option<FieldMutability>,
    no_getter: Option<Span>,
    callback_args: Option<CallbackArgNamesAttr>,
}

fn validate_callback_param_name(span: Span, name: &str, attr_name: &str) -> syn::Result<()> {
    if !is_js_ident(name) {
        return Err(syn::Error::new(
            span,
            format!("`{attr_name}` parameter `{name}` is not a valid JavaScript identifier"),
        ));
    }
    if is_js_param_reserved_word(name) {
        return Err(syn::Error::new(
            span,
            format!("`{attr_name}` parameter `{name}` is a reserved JavaScript keyword"),
        ));
    }
    Ok(())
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
                FieldJsEntry::Mutable(span) => match opts.mutability {
                    None => opts.mutability = Some(FieldMutability::Mutable),
                    Some(FieldMutability::Mutable) => {
                        return Err(syn::Error::new(span, "duplicate `mutable` in `#[js(..)]`"));
                    }
                    Some(FieldMutability::Readonly) => {
                        return Err(syn::Error::new(
                            span,
                            "`mutable` and `readonly` cannot be combined on the same \
                             `#[js_interface]` field",
                        ));
                    }
                },
                FieldJsEntry::Readonly(span) => match opts.mutability {
                    None => opts.mutability = Some(FieldMutability::Readonly),
                    Some(FieldMutability::Readonly) => {
                        return Err(syn::Error::new(span, "duplicate `readonly` in `#[js(..)]`"));
                    }
                    Some(FieldMutability::Mutable) => {
                        return Err(syn::Error::new(
                            span,
                            "`mutable` and `readonly` cannot be combined on the same \
                             `#[js_interface]` field",
                        ));
                    }
                },
                FieldJsEntry::NoGetter(span) => {
                    if opts.no_getter.is_some() {
                        return Err(syn::Error::new(
                            span,
                            "duplicate `no_getter` in `#[js(..)]`",
                        ));
                    }
                    opts.no_getter = Some(span);
                }
                FieldJsEntry::Arg(span, value) => {
                    if opts.callback_args.is_some() {
                        return Err(syn::Error::new(
                            span,
                            "duplicate callback parameter naming (`arg`/`args`) in `#[js(..)]`",
                        ));
                    }
                    validate_callback_param_name(span, &value, "arg")?;
                    opts.callback_args = Some(CallbackArgNamesAttr::Single { span, name: value });
                }
                FieldJsEntry::Args(span, pairs) => {
                    if opts.callback_args.is_some() {
                        return Err(syn::Error::new(
                            span,
                            "duplicate callback parameter naming (`arg`/`args`) in `#[js(..)]`",
                        ));
                    }
                    let mut seen = BTreeSet::new();
                    let mut names = Vec::with_capacity(pairs.len());
                    for (name_span, name) in pairs {
                        validate_callback_param_name(name_span, &name, "args")?;
                        if !seen.insert(name.clone()) {
                            return Err(syn::Error::new(
                                name_span,
                                format!("duplicate callback parameter name `{name}` in `#[js(args(..))]`"),
                            ));
                        }
                        names.push(name);
                    }
                    opts.callback_args = Some(CallbackArgNamesAttr::List { span, names });
                }
            }
        }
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

/// Whether a `#[js_interface]` field is required (`T`) or optional (`Option<Inner>`).
enum FieldType {
    Required(Box<Type>),
    Optional { full: Box<Type>, inner: Box<Type> },
}

impl FieldType {
    fn from_type(ty: Type) -> Self {
        match extract_option_inner(&ty).cloned() {
            Some(inner) => Self::Optional {
                full: Box::new(ty),
                inner: Box::new(inner),
            },
            None => Self::Required(Box::new(ty)),
        }
    }

    fn full(&self) -> &Type {
        match self {
            Self::Required(ty) | Self::Optional { full: ty, .. } => ty,
        }
    }

    fn core(&self) -> &Type {
        match self {
            Self::Required(ty) | Self::Optional { inner: ty, .. } => ty,
        }
    }

    fn is_optional(&self) -> bool {
        matches!(self, Self::Optional { .. })
    }
}

/// Normalized field description for code generation and TypeScript synthesis.
struct InterfaceField {
    vis: Visibility,
    ident: Ident,
    raw_name: String,
    field_ty: FieldType,
    lowering: FieldValueLowering,
    js_key: String,
    mutability: FieldMutability,
    no_getter: bool,
    callback_arg_names: Option<Vec<String>>,
    docs: Vec<Attribute>,
    cfg_attrs: Vec<TokenStream>,
}

impl InterfaceField {
    fn core_ty(&self) -> &Type {
        self.field_ty.core()
    }

    fn is_mutable(&self) -> bool {
        self.mutability == FieldMutability::Mutable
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

/// Returns whether `bounds` syntactically mention any type parameter in `type_params` (or
/// contain an opaque `Verbatim` bound, failing closed).
fn bounds_mention_any_param(
    bounds: &Punctuated<syn::TypeParamBound, Token![+]>,
    type_params: &BTreeSet<String>,
) -> bool {
    if type_params.is_empty() {
        return false;
    }
    bounds.iter().any(|bound| match bound {
        syn::TypeParamBound::Trait(tb) => tb.path.segments.iter().any(|seg| match &seg.arguments {
            PathArguments::None => false,
            PathArguments::AngleBracketed(bracketed) => {
                bracketed.args.iter().any(|arg| match arg {
                    GenericArgument::Type(inner) => type_mentions_any_param(inner, type_params),
                    GenericArgument::AssocType(assoc) => {
                        type_mentions_any_param(&assoc.ty, type_params)
                            || assoc.generics.as_ref().is_some_and(|g| {
                                g.args.iter().any(|ga| match ga {
                                    GenericArgument::Type(inner) => {
                                        type_mentions_any_param(inner, type_params)
                                    }
                                    GenericArgument::AssocType(inner) => {
                                        type_mentions_any_param(&inner.ty, type_params)
                                    }
                                    GenericArgument::Constraint(c) => {
                                        bounds_mention_any_param(&c.bounds, type_params)
                                    }
                                    _ => false,
                                })
                            })
                    }
                    GenericArgument::Constraint(c) => {
                        bounds_mention_any_param(&c.bounds, type_params)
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
                        syn::ReturnType::Type(_, ret) if type_mentions_any_param(ret, type_params)
                    )
            }
        }),
        syn::TypeParamBound::Lifetime(_) | syn::TypeParamBound::PreciseCapture(_) => false,
        _ => true,
    })
}

/// Returns whether `ty` syntactically mentions any type parameter in `type_params`.
fn type_mentions_any_param(ty: &Type, type_params: &BTreeSet<String>) -> bool {
    if type_params.is_empty() {
        return false;
    }
    match unwrap_type_parens(ty) {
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
                            GenericArgument::Constraint(c) => {
                                bounds_mention_any_param(&c.bounds, type_params)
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
        Type::TraitObject(obj) => bounds_mention_any_param(&obj.bounds, type_params),
        Type::ImplTrait(imp) => bounds_mention_any_param(&imp.bounds, type_params),
        _ => false,
    }
}

/// Classifies how a field's core (non-`Option`) type converts to `JsValue`.
fn classify_field_lowering(core_ty: &Type, type_params: &BTreeSet<String>) -> FieldValueLowering {
    if let Type::Path(type_path) = unwrap_type_parens(core_ty) {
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
                    "HostBox" | "TypedPromise" | "JsCallback" => FieldValueLowering::AsValue,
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
    let mut seen_keys: BTreeMap<String, Vec<BTreeSet<CfgAtom>>> = BTreeMap::new();

    for field in &named.named {
        let item = parse_one_field(field, args, type_params)?;
        let atoms = cfg_conjuncts(&item.cfg_attrs);
        let prior = seen_keys.entry(item.js_key.clone()).or_default();
        if prior.iter().any(|prev| !cfg_sets_contradict(prev, &atoms)) {
            return Err(syn::Error::new(
                field.span(),
                format!(
                    "duplicate JavaScript property name `{}` in `#[js_interface]` struct",
                    item.js_key
                ),
            ));
        }
        prior.push(atoms);
        parsed.push(item);
    }

    Ok(parsed)
}

/// If `core_ty` names a callback handle (`JsFn`, `JsCallback`, or `DisposableCallback`),
/// returns its parameter arity from the first generic argument tuple.
fn callback_field_arity(core_ty: &Type) -> Option<usize> {
    let Type::Path(type_path) = unwrap_type_parens(core_ty) else {
        return None;
    };
    if type_path.qself.is_some() {
        return None;
    }
    let last = type_path.path.segments.last()?;
    if !matches!(
        last.ident.to_string().as_str(),
        "JsFn" | "JsCallback" | "DisposableCallback"
    ) {
        return None;
    }
    let type_args = angle_type_args(&last.arguments);
    Some(match type_args.first() {
        Some(args_ty) => match unwrap_type_parens(args_ty) {
            Type::Tuple(tuple) => tuple.elems.len(),
            _ => 1,
        },
        None => 0,
    })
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
    let raw_name = strip_raw_ident(&ident);
    let opts = parse_field_js_opts(&field.attrs)?;
    let js_key = resolve_js_name(
        &ident,
        opts.rename.as_ref().map(|(_, s)| s.as_str()),
        args.rename_all,
    );
    let mutability = opts.mutability.unwrap_or(if args.mutable {
        FieldMutability::Mutable
    } else {
        FieldMutability::Readonly
    });
    let field_ty = FieldType::from_type(field.ty.clone());
    let callback_arg_names = if let Some(cb_attr) = opts.callback_args {
        let Some(arity) = callback_field_arity(field_ty.core()) else {
            return Err(syn::Error::new(
                cb_attr.span(),
                "`#[js(arg = \"..\")]` / `#[js(args(..))]` can only be used on callback fields \
                 (`JsFn`, `JsCallback`, or `DisposableCallback`)",
            ));
        };
        let span = cb_attr.span();
        match &cb_attr {
            CallbackArgNamesAttr::Single { .. } if arity != 1 => {
                return Err(syn::Error::new(
                    span,
                    format!(
                        "`#[js(arg = \"..\")]` requires a single-argument callback, but field \
                         `{raw_name}` takes {arity} argument(s)"
                    ),
                ));
            }
            CallbackArgNamesAttr::List { names, .. } if names.len() != arity => {
                return Err(syn::Error::new(
                    span,
                    format!(
                        "`#[js(args(..))]` specified {} parameter name(s), but callback field \
                         `{raw_name}` takes {arity} argument(s)",
                        names.len()
                    ),
                ));
            }
            _ => {}
        }
        Some(cb_attr.into_names())
    } else {
        None
    };
    let lowering = classify_field_lowering(field_ty.core(), type_params);
    let docs = field
        .attrs
        .iter()
        .filter(|attr| attr.path().is_ident("doc"))
        .cloned()
        .collect();
    let cfg_attrs = extract_cfg_attrs(&field.attrs);

    Ok(InterfaceField {
        vis: field.vis.clone(),
        ident,
        raw_name,
        field_ty,
        lowering,
        js_key,
        mutability,
        no_getter: opts.no_getter.is_some(),
        callback_arg_names,
        docs,
        cfg_attrs,
    })
}

/// If `ty` syntactically names `Result<Ok, Err>` (with two type arguments), returns `Some(Ok)`.
fn extract_result_ok(ty: &Type) -> Option<&Type> {
    let Type::Path(type_path) = unwrap_type_parens(ty) else {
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
    matches!(unwrap_type_parens(ty), Type::Tuple(tuple) if tuple.elems.is_empty())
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

/// Converts a PascalCase / acronym Rust type identifier (e.g. `User`, `MouseEvent`,
/// `HTMLElement`, `URL`) into a `lowerCamelCase` JS parameter name.
fn pascal_to_lower_camel(ident: &str) -> String {
    let chars: Vec<char> = ident.chars().collect();
    if chars.is_empty() {
        return String::new();
    }
    let mut out = String::with_capacity(ident.len());
    let mut i = 0usize;
    while i < chars.len() && chars[i].is_ascii_uppercase() {
        let next_is_lower = chars.get(i + 1).is_some_and(char::is_ascii_lowercase);
        if i > 0 && next_is_lower {
            break;
        }
        out.push(chars[i].to_ascii_lowercase());
        i += 1;
    }
    for &ch in &chars[i..] {
        out.push(ch);
    }
    out
}

/// Computes the Option B default parameter name for an unnamed single-argument callback:
/// `"value"` for primitives, built-ins, standard wrappers, and generic type parameters, or
/// `lowerCamelCase` of user-defined named types (falling back to `"value"` if reserved).
fn default_single_callback_param_name(arg_ty: &Type, type_params: &BTreeSet<String>) -> String {
    let Type::Path(type_path) = unwrap_type_parens(arg_ty) else {
        return "value".to_owned();
    };
    if type_path.qself.is_some() {
        return "value".to_owned();
    }
    let Some(last) = type_path.path.segments.last() else {
        return "value".to_owned();
    };
    let ident = last.ident.to_string();
    if type_path.path.segments.len() == 1
        && matches!(last.arguments, PathArguments::None)
        && type_params.contains(&ident)
    {
        return "value".to_owned();
    }
    if matches!(
        ident.as_str(),
        "bool"
            | "i8"
            | "i16"
            | "i32"
            | "i64"
            | "i128"
            | "isize"
            | "u8"
            | "u16"
            | "u32"
            | "u64"
            | "u128"
            | "usize"
            | "f32"
            | "f64"
            | "char"
            | "str"
            | "String"
            | "Vec"
            | "Option"
            | "Result"
            | "Box"
            | "JsString"
            | "JsValue"
            | "JsObject"
            | "JsArray"
            | "JsUint8Array"
            | "JsFn"
            | "JsCallback"
            | "DisposableCallback"
            | "HostHandle"
            | "HostBox"
            | "Promise"
            | "TypedPromise"
    ) {
        return "value".to_owned();
    }
    let candidate = pascal_to_lower_camel(&ident);
    if is_js_ident(&candidate) && !is_ts_default_param_reserved_word(&candidate) {
        candidate
    } else {
        "value".to_owned()
    }
}

/// Formats the `(param: A, ...) => Ret` TypeScript function type shared by `JsFn`, `JsCallback`,
/// and `DisposableCallback`, applying Option B parameter naming.
fn format_ts_fn_type(
    type_args: &[&Type],
    type_params: &BTreeSet<String>,
    explicit_arg_names: Option<&[String]>,
) -> String {
    let elems: Vec<&Type> = match type_args.first() {
        Some(args_ty) => match unwrap_type_parens(args_ty) {
            Type::Tuple(tuple) => tuple.elems.iter().collect(),
            other => vec![other],
        },
        None => Vec::new(),
    };
    let params = elems
        .iter()
        .enumerate()
        .map(|(idx, elem)| {
            let param_name = if let Some(names) = explicit_arg_names {
                names
                    .get(idx)
                    .cloned()
                    .unwrap_or_else(|| format!("arg{idx}"))
            } else if elems.len() == 1 {
                default_single_callback_param_name(elem, type_params)
            } else {
                format!("arg{idx}")
            };
            format!("{param_name}: {}", rust_type_to_ts(elem, type_params))
        })
        .collect::<Vec<_>>()
        .join(", ");
    let ret = match type_args.get(1) {
        Some(ret_ty) if is_unit_type(ret_ty) => "void".to_owned(),
        Some(ret_ty) => rust_type_to_ts(ret_ty, type_params),
        None => "void".to_owned(),
    };
    format!("({params}) => {ret}")
}

/// Synthesizes a TypeScript type spelling for a Rust field type without requiring `TyCtxt`.
fn rust_type_to_ts(ty: &Type, type_params: &BTreeSet<String>) -> String {
    rust_type_to_ts_with_fn_args(ty, type_params, None)
}

fn rust_type_to_ts_with_fn_args(
    ty: &Type,
    type_params: &BTreeSet<String>,
    explicit_fn_args: Option<&[String]>,
) -> String {
    match unwrap_type_parens(ty) {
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
                match unwrap_type_parens(&reference.elem) {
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
                "JsFn" | "JsCallback" => {
                    format_ts_fn_type(&type_args, type_params, explicit_fn_args)
                }
                "DisposableCallback" => {
                    format!(
                        "({}) & {{ dispose(): void }}",
                        format_ts_fn_type(&type_args, type_params, explicit_fn_args)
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

/// Synthesizes a `const` `&'static str` expression for the inline TypeScript interface (or
/// intersection with `extends` bases) from the parsed fields and base types, filtering any
/// `#[cfg]`-gated fields at compile time.
fn synthesize_ts_interface_expr(
    fields: &[InterfaceField],
    extends: &[TypePath],
    type_params: &BTreeSet<String>,
) -> TokenStream {
    let entries: Vec<(Vec<TokenStream>, String)> = fields
        .iter()
        .map(|field| {
            let prefix = match field.mutability {
                FieldMutability::Mutable => "",
                FieldMutability::Readonly => "readonly ",
            };
            let key = format_ts_prop_key(&field.js_key);
            let member = match &field.field_ty {
                FieldType::Optional { inner, .. } => {
                    format!(
                        "{prefix}{key}?: {}",
                        rust_type_to_ts_with_fn_args(
                            inner,
                            type_params,
                            field.callback_arg_names.as_deref()
                        )
                    )
                }
                FieldType::Required(ty) => {
                    format!(
                        "{prefix}{key}: {}",
                        rust_type_to_ts_with_fn_args(
                            ty,
                            type_params,
                            field.callback_arg_names.as_deref()
                        )
                    )
                }
            };
            (field.cfg_attrs.clone(), member)
        })
        .collect();
    let extends_prefix = extends
        .iter()
        .map(|base| format_extends_base_ts(base, type_params))
        .collect::<Vec<_>>()
        .join(" & ");
    let (empty_str, prefix) = if extends_prefix.is_empty() {
        ("{}".to_owned(), "{ ".to_owned())
    } else {
        (extends_prefix.clone(), format!("{extends_prefix} & {{ "))
    };
    const_join_cfg_str_expr(&empty_str, &prefix, "; ", " }", &entries)
}

/// Encodes a `#[js_extern]` / `js_bindings!` descriptor section string for one property op.
fn encode_property_descriptor(op: JsOp, name: String) -> String {
    Descriptor {
        op,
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
    let field_ty = field.field_ty.full();
    let field_docs = &field.docs;
    let field_cfgs = &field.cfg_attrs;
    let js_key = &field.js_key;
    let return_kind = if field.field_ty.is_optional() {
        ReturnKind::Nullable
    } else {
        ReturnKind::Plain
    };
    let unreachable_msg = format!(
        "mires JS interface property '{struct_ident}.{js_key}' is only available on the mires JS \
         target"
    );

    if is_js_ident(js_key) {
        let section = encode_property_descriptor(
            JsOp::Get {
                root: MemberRoot::Argument,
                return_kind,
            },
            js_key.clone(),
        );
        quote! {
            #(#field_cfgs)*
            #(#field_docs)*
            #[must_use]
            #[allow(unexpected_cfgs, reason = "mires target cfg is supplied by cargo-mires")]
            #field_vis fn #field_ident(&self) -> #field_ty {
                #[cfg_attr(mires, unsafe(link_section = #section))]
                #[inline(never)]
                #[allow(
                    unused_variables,
                    reason = "marker body is a placeholder lowered by mires"
                )]
                fn __mires_get #impl_generics (obj: #struct_ident #ty_generics) -> #field_ty #where_clause {
                    ::core::unreachable!(#unreachable_msg)
                }
                __mires_get(*self)
            }
        }
    } else {
        let section = encode_property_descriptor(
            JsOp::Index {
                root: IndexedRoot::Argument,
                return_kind,
            },
            String::new(),
        );
        quote! {
            #(#field_cfgs)*
            #(#field_docs)*
            #[must_use]
            #[allow(unexpected_cfgs, reason = "mires target cfg is supplied by cargo-mires")]
            #field_vis fn #field_ident(&self) -> #field_ty {
                #[cfg_attr(mires, unsafe(link_section = #section))]
                #[inline(never)]
                #[allow(
                    unused_variables,
                    reason = "marker body is a placeholder lowered by mires"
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
    let field_cfgs = &field.cfg_attrs;
    let setter_ident = format_ident!("set_{}", field.raw_name);
    let field_ty = field.field_ty.full();
    let js_key = &field.js_key;
    let unreachable_msg = format!(
        "mires JS interface property setter '{struct_ident}.{js_key}' is only available on the \
         mires JS target"
    );

    let (marker_val_ty, arg_prep, method_where) = if field.field_ty.is_optional() {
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
        let section = encode_property_descriptor(
            JsOp::Set {
                root: MemberRoot::Argument,
            },
            js_key.clone(),
        );
        quote! {
            #(#field_cfgs)*
            #[allow(unexpected_cfgs, reason = "mires target cfg is supplied by cargo-mires")]
            #field_vis fn #setter_ident(&self, value: #field_ty) #method_where {
                #[cfg_attr(mires, unsafe(link_section = #section))]
                #[inline(never)]
                #[allow(
                    unused_variables,
                    reason = "marker body is a placeholder lowered by mires"
                )]
                fn __mires_set #impl_generics (obj: #struct_ident #ty_generics, val: #marker_val_ty) #where_clause {
                    ::core::unreachable!(#unreachable_msg)
                }
                #arg_prep
                __mires_set(*self, __mires_val);
            }
        }
    } else {
        let section = encode_property_descriptor(
            JsOp::IndexSet {
                root: IndexedRoot::Argument,
            },
            String::new(),
        );
        quote! {
            #(#field_cfgs)*
            #[allow(unexpected_cfgs, reason = "mires target cfg is supplied by cargo-mires")]
            #field_vis fn #setter_ident(&self, value: #field_ty) #method_where {
                #[cfg_attr(mires, unsafe(link_section = #section))]
                #[inline(never)]
                #[allow(
                    unused_variables,
                    reason = "marker body is a placeholder lowered by mires"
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

/// If `core_ty` syntactically names `JsFn<Args>` or `JsFn<Args, Ret>` (with optional leading path
/// segments), returns `(args_ty, ret_ty)` where a missing return parameter defaults to `()`.
fn extract_js_fn_args_ret(core_ty: &Type) -> Option<(TokenStream, TokenStream)> {
    let Type::Path(type_path) = unwrap_type_parens(core_ty) else {
        return None;
    };
    if type_path.qself.is_some() {
        return None;
    }
    let last = type_path.path.segments.last()?;
    if last.ident != "JsFn" {
        return None;
    }
    let type_args = angle_type_args(&last.arguments);
    match type_args.as_slice() {
        [args] => Some((quote! { #args }, quote! { () })),
        [args, ret] => Some((quote! { #args }, quote! { #ret })),
        _ => None,
    }
}

/// Emits the value builder method for one `#[js_interface]` field.
fn emit_builder_field_methods(field: &InterfaceField, rt: &TokenStream) -> TokenStream {
    let field_vis = &field.vis;
    let field_cfgs = &field.cfg_attrs;
    let field_ident = &field.ident;
    let field_ty = field.field_ty.full();
    let js_key = &field.js_key;
    let method_where = field.host_value_where(rt);

    if let Some((args_ty, ret_ty)) = extract_js_fn_args_ret(field.core_ty()) {
        if field.field_ty.is_optional() {
            return quote! {
                #(#field_cfgs)*
                #[must_use]
                #field_vis fn #field_ident<__MiresM>(
                    self,
                    value: impl #rt::IntoOptionalJsFn<#args_ty, #ret_ty, __MiresM>,
                ) -> Self {
                    let __mires_val = match #rt::IntoOptionalJsFn::into_optional_js_fn(value) {
                        ::core::option::Option::Some(v) => #rt::JsValue::erase(v),
                        ::core::option::Option::None => #rt::JsValue::undefined(),
                    };
                    let _ = self.obj.set(#js_key, __mires_val);
                    self
                }
            };
        }
        return quote! {
            #(#field_cfgs)*
            #[must_use]
            #field_vis fn #field_ident<__MiresM>(
                self,
                value: impl #rt::IntoJsFn<#args_ty, #ret_ty, __MiresM>,
            ) -> Self {
                let __mires_fn = #rt::IntoJsFn::into_js_fn(value);
                let _ = self.obj.set(#js_key, #rt::JsValue::erase(__mires_fn));
                self
            }
        };
    }

    if field.field_ty.is_optional() {
        let some_expr = field.erase_expr(quote! { v }, rt);
        quote! {
            #(#field_cfgs)*
            #[must_use]
            #field_vis fn #field_ident(self, value: #field_ty) -> Self #method_where {
                let __mires_val = match value {
                    ::core::option::Option::Some(v) => #some_expr,
                    ::core::option::Option::None => #rt::JsValue::undefined(),
                };
                let _ = self.obj.set(#js_key, __mires_val);
                self
            }
        }
    } else if matches!(field.lowering, FieldValueLowering::HostValue { .. }) {
        quote! {
            #(#field_cfgs)*
            #[must_use]
            #field_vis fn #field_ident(self, value: #field_ty) -> Self #method_where {
                let _ = self.obj.set(#js_key, #rt::JsValue::erase(value));
                self
            }
        }
    } else {
        let value_expr = field.erase_expr(quote! { value }, rt);
        quote! {
            #(#field_cfgs)*
            #[must_use]
            #field_vis fn #field_ident(self, value: #field_ty) -> Self {
                let _ = self.obj.set(#js_key, #value_expr);
                self
            }
        }
    }
}

/// Emits the typed `<StructName>Builder` type and impls.
fn emit_builder(
    struct_ident: &Ident,
    builder_ident: &Ident,
    vis: &Visibility,
    parsed_generics: &ParsedGenerics<'_>,
    fields: &[InterfaceField],
    rt: &TokenStream,
    cfg_attrs: &[TokenStream],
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
        #(#cfg_attrs)*
        #vis struct #builder_ident #generics #where_clause {
            obj: #rt::JsObject,
            #builder_marker_field
        }

        #(#cfg_attrs)*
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

        #(#cfg_attrs)*
        impl #impl_generics ::core::default::Default for #builder_ident #ty_generics #where_clause {
            fn default() -> Self {
                Self::new()
            }
        }
    }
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
    cfg_attrs: &[TokenStream],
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
            #(#cfg_attrs)*
            impl #impl_generics #rt::HostSealed for #ident #ty_generics #where_clause {}

            #(#cfg_attrs)*
            impl #impl_generics #rt::HostValue for #ident #ty_generics #where_clause {
                #[inline(always)]
                fn accepts(value: #rt::JsValue) -> bool {
                    value.is_object()
                }
            }

            #(#cfg_attrs)*
            impl #impl_generics #rt::JsInterfaceExt for #ident #ty_generics #where_clause {}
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
            #(#cfg_attrs)*
            impl #impl_generics ::core::clone::Clone for #ident #ty_generics #clone_where {
                fn clone(&self) -> Self {
                    *self
                }
            }
        }
    } else {
        quote! {
            #(#cfg_attrs)*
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
            #(#cfg_attrs)*
            impl #impl_generics ::core::marker::Copy for #ident #ty_generics #copy_where {}
        }
    } else {
        quote! {
            #(#cfg_attrs)*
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
            #(#cfg_attrs)*
            impl #impl_generics #rt::HostSealed for #ident #ty_generics #hv_where {}

            #(#cfg_attrs)*
            impl #impl_generics #rt::HostValue for #ident #ty_generics #hv_where {
                #[inline(always)]
                fn accepts(value: #rt::JsValue) -> bool {
                    value.is_object()
                }
            }

            #(#cfg_attrs)*
            impl #impl_generics #rt::JsInterfaceExt for #ident #ty_generics #hv_where {}
        }
    } else {
        quote! {
            #(#cfg_attrs)*
            impl #impl_generics #rt::HostSealed for #ident #ty_generics #where_clause {}

            #(#cfg_attrs)*
            impl #impl_generics #rt::HostValue for #ident #ty_generics #where_clause {
                #[inline(always)]
                fn accepts(value: #rt::JsValue) -> bool {
                    value.is_object()
                }
            }

            #(#cfg_attrs)*
            impl #impl_generics #rt::JsInterfaceExt for #ident #ty_generics #where_clause {}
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

/// Emits the hidden `__mires_ts_deps` helper whose parameter list references all non-borrowed
/// field and `extends` base types so `rustc_codegen_mires` discovers transitively referenced `.d.ts`
/// definitions.
fn emit_ts_deps_fn(extends: &[TypePath], fields: &[InterfaceField]) -> TokenStream {
    let mut unconditional_ts_dep_tys: Vec<TokenStream> =
        extends.iter().map(|base| quote! { #base }).collect();
    let mut cfg_ts_dep_params: Vec<TokenStream> = Vec::new();
    for field in fields {
        let ty = field.field_ty.full();
        if !matches!(unwrap_type_parens(ty), Type::Reference(_) | Type::Slice(_)) {
            if field.cfg_attrs.is_empty() {
                unconditional_ts_dep_tys.push(quote! { #ty });
            } else {
                let field_cfgs = &field.cfg_attrs;
                cfg_ts_dep_params.push(quote! { #(#field_cfgs)* _: #ty });
            }
        }
    }
    if unconditional_ts_dep_tys.is_empty() && cfg_ts_dep_params.is_empty() {
        return quote! {};
    }
    let mut params = Vec::new();
    if !unconditional_ts_dep_tys.is_empty() {
        params.push(quote! { _: (#(#unconditional_ts_dep_tys,)*) });
    }
    params.extend(cfg_ts_dep_params);
    quote! {
        #[doc(hidden)]
        #[allow(dead_code, reason = "queried by rustc_codegen_mires to emit referenced TypeScript definitions")]
        fn __mires_ts_deps(#(#params),*) {}
    }
}

/// Substitutes type-parameter identifiers inside `bounds` according to `subst`. Returns `None`
/// (fail closed) on opaque verbatim/unknown bounds so defaulted parameters can never leak into a
/// generated `impl`.
fn substitute_type_param_bounds(
    bounds: &Punctuated<syn::TypeParamBound, Token![+]>,
    subst: &BTreeMap<String, Type>,
) -> Option<Punctuated<syn::TypeParamBound, Token![+]>> {
    let mut cloned = bounds.clone();
    for bound in &mut cloned {
        match bound {
            syn::TypeParamBound::Trait(tb) => {
                for seg in &mut tb.path.segments {
                    match &mut seg.arguments {
                        PathArguments::None => {}
                        PathArguments::AngleBracketed(bracketed) => {
                            for arg in &mut bracketed.args {
                                match arg {
                                    GenericArgument::Type(inner) => {
                                        *inner = substitute_syn_type(inner, subst);
                                    }
                                    GenericArgument::AssocType(assoc) => {
                                        assoc.ty = substitute_syn_type(&assoc.ty, subst);
                                        if let Some(g) = &mut assoc.generics {
                                            for ga in &mut g.args {
                                                match ga {
                                                    GenericArgument::Type(inner) => {
                                                        *inner = substitute_syn_type(inner, subst);
                                                    }
                                                    GenericArgument::AssocType(inner) => {
                                                        inner.ty =
                                                            substitute_syn_type(&inner.ty, subst);
                                                    }
                                                    GenericArgument::Constraint(c) => {
                                                        c.bounds = substitute_type_param_bounds(
                                                            &c.bounds, subst,
                                                        )?;
                                                    }
                                                    _ => {}
                                                }
                                            }
                                        }
                                    }
                                    GenericArgument::Constraint(c) => {
                                        c.bounds = substitute_type_param_bounds(&c.bounds, subst)?;
                                    }
                                    _ => {}
                                }
                            }
                        }
                        PathArguments::Parenthesized(paren) => {
                            for input in &mut paren.inputs {
                                *input = substitute_syn_type(input, subst);
                            }
                            if let syn::ReturnType::Type(_, ret) = &mut paren.output {
                                **ret = substitute_syn_type(ret, subst);
                            }
                        }
                    }
                }
            }
            syn::TypeParamBound::Lifetime(_) | syn::TypeParamBound::PreciseCapture(_) => {}
            _ => return None,
        }
    }
    Some(cloned)
}

/// Substitutes type-parameter identifiers inside `ty` according to `subst` so chained
/// generic defaults (e.g. `struct Foo<A = JsValue, B = A>`) resolve cleanly in concrete `impl`s.
fn substitute_syn_type(ty: &Type, subst: &BTreeMap<String, Type>) -> Type {
    if subst.is_empty() {
        return ty.clone();
    }
    let mut cloned = ty.clone();
    match &mut cloned {
        Type::Path(type_path) => {
            if let Some(qself) = &mut type_path.qself {
                *qself.ty = substitute_syn_type(&qself.ty, subst);
            } else if type_path.path.segments.len() == 1 {
                let seg = &type_path.path.segments[0];
                if matches!(seg.arguments, PathArguments::None) {
                    if let Some(replacement) = subst.get(&seg.ident.to_string()) {
                        return replacement.clone();
                    }
                }
            }
            for seg in &mut type_path.path.segments {
                match &mut seg.arguments {
                    PathArguments::None => {}
                    PathArguments::AngleBracketed(bracketed) => {
                        for arg in &mut bracketed.args {
                            match arg {
                                GenericArgument::Type(inner) => {
                                    *inner = substitute_syn_type(inner, subst);
                                }
                                GenericArgument::AssocType(assoc) => {
                                    assoc.ty = substitute_syn_type(&assoc.ty, subst);
                                }
                                GenericArgument::Constraint(c) => {
                                    if let Some(new_bounds) =
                                        substitute_type_param_bounds(&c.bounds, subst)
                                    {
                                        c.bounds = new_bounds;
                                    }
                                }
                                _ => {}
                            }
                        }
                    }
                    PathArguments::Parenthesized(paren) => {
                        for input in &mut paren.inputs {
                            *input = substitute_syn_type(input, subst);
                        }
                        if let syn::ReturnType::Type(_, ret) = &mut paren.output {
                            **ret = substitute_syn_type(ret, subst);
                        }
                    }
                }
            }
        }
        Type::Tuple(tuple) => {
            for elem in &mut tuple.elems {
                *elem = substitute_syn_type(elem, subst);
            }
        }
        Type::Array(array) => {
            *array.elem = substitute_syn_type(&array.elem, subst);
        }
        Type::Slice(slice) => {
            *slice.elem = substitute_syn_type(&slice.elem, subst);
        }
        Type::Reference(reference) => {
            *reference.elem = substitute_syn_type(&reference.elem, subst);
        }
        Type::Ptr(ptr) => {
            *ptr.elem = substitute_syn_type(&ptr.elem, subst);
        }
        Type::BareFn(bare_fn) => {
            for input in &mut bare_fn.inputs {
                input.ty = substitute_syn_type(&input.ty, subst);
            }
            if let syn::ReturnType::Type(_, ret) = &mut bare_fn.output {
                **ret = substitute_syn_type(ret, subst);
            }
        }
        Type::TraitObject(obj) => {
            if let Some(new_bounds) = substitute_type_param_bounds(&obj.bounds, subst) {
                obj.bounds = new_bounds;
            }
        }
        Type::ImplTrait(imp) => {
            if let Some(new_bounds) = substitute_type_param_bounds(&imp.bounds, subst) {
                imp.bounds = new_bounds;
            }
        }
        Type::Paren(paren) => {
            *paren.elem = substitute_syn_type(&paren.elem, subst);
        }
        Type::Group(group) => {
            *group.elem = substitute_syn_type(&group.elem, subst);
        }
        _ => {}
    }
    cloned
}

/// Emits a zero-turbofish `default_builder()` constructor on `impl<UnDefaulted...> Foo<..., Default...>`
/// when a generic `#[js_interface]` struct declares trailing default type arguments.
fn emit_defaulted_builder_impl(
    struct_ident: &Ident,
    builder_ident: &Ident,
    vis: &Visibility,
    parsed_generics: &ParsedGenerics<'_>,
    fields: &[InterfaceField],
    cfg_attrs: &[TokenStream],
) -> TokenStream {
    if !parsed_generics.is_generic()
        || fields
            .iter()
            .any(|f| !f.no_getter && f.raw_name == "default_builder")
    {
        return quote! {};
    }
    let type_params: Vec<&syn::TypeParam> = parsed_generics
        .generics
        .params
        .iter()
        .filter_map(|p| match p {
            GenericParam::Type(tp) => Some(tp),
            _ => None,
        })
        .collect();

    let mut default_start = type_params.len();
    while default_start > 0 && type_params[default_start - 1].default.is_some() {
        default_start -= 1;
    }
    if default_start == type_params.len() {
        return quote! {};
    }

    // Fail safely when any defaulted type parameter carries inline bounds that the concrete
    // default type might not satisfy (`E0277`) or that reference another defaulted parameter.
    if type_params[default_start..]
        .iter()
        .any(|tp| !tp.bounds.is_empty())
    {
        return quote! {};
    }

    let kept_names: BTreeSet<String> = type_params[..default_start]
        .iter()
        .map(|tp| tp.ident.to_string())
        .collect();
    let defaulted_names: BTreeSet<String> = type_params[default_start..]
        .iter()
        .map(|tp| tp.ident.to_string())
        .collect();

    let mut subst: BTreeMap<String, Type> = BTreeMap::new();
    let mut concrete_args: Vec<TokenStream> = Vec::with_capacity(type_params.len());
    for tp in &type_params[..default_start] {
        let id = &tp.ident;
        concrete_args.push(quote! { #id });
    }
    for tp in &type_params[default_start..] {
        let Some(def) = &tp.default else {
            return quote! {};
        };
        let resolved = substitute_syn_type(def, &subst);
        if type_mentions_any_param(&resolved, &defaulted_names) {
            return quote! {};
        }
        subst.insert(tp.ident.to_string(), resolved.clone());
        concrete_args.push(quote! { #resolved });
    }

    // Substitute defaulted parameters inside kept parameters' inline bounds (e.g. `A: From<B>`
    // with `B = JsValue` -> `A: From<JsValue>`), failing closed if any defaulted name survives.
    let mut impl_params: Vec<TokenStream> = Vec::with_capacity(default_start);
    for tp in &type_params[..default_start] {
        let mut stripped = (*tp).clone();
        stripped.eq_token = None;
        stripped.default = None;
        if bounds_mention_any_param(&stripped.bounds, &defaulted_names) {
            let Some(new_bounds) = substitute_type_param_bounds(&stripped.bounds, &subst) else {
                return quote! {};
            };
            if bounds_mention_any_param(&new_bounds, &defaulted_names) {
                return quote! {};
            }
            stripped.bounds = new_bounds;
        }
        impl_params.push(quote! { #stripped });
    }
    let impl_generics_tokens = if impl_params.is_empty() {
        quote! {}
    } else {
        quote! { <#(#impl_params),*> }
    };

    // Inspect and rewrite `where` predicates consistently:
    // - Skip cleanly if `bounded_ty` mentions a defaulted param (could produce `E0277` or
    //   `trivial_bounds`), or if a predicate mentions a defaulted param in `bounds` without
    //   constraining any kept param, or on unknown/verbatim predicates.
    // - Substitute defaulted params in `bounds` when constraining a kept parameter (e.g.
    //   `where A: From<B>` with `B = JsValue` -> `where A: From<JsValue>`).
    let substituted_where: Option<syn::WhereClause> =
        if let Some(where_clause) = &parsed_generics.generics.where_clause {
            let mut rewritten = where_clause.clone();
            for pred in &mut rewritten.predicates {
                match pred {
                    syn::WherePredicate::Type(pt) => {
                        if type_mentions_any_param(&pt.bounded_ty, &defaulted_names) {
                            return quote! {};
                        }
                        if bounds_mention_any_param(&pt.bounds, &defaulted_names) {
                            if !type_mentions_any_param(&pt.bounded_ty, &kept_names) {
                                return quote! {};
                            }
                            let Some(new_bounds) = substitute_type_param_bounds(&pt.bounds, &subst)
                            else {
                                return quote! {};
                            };
                            if bounds_mention_any_param(&new_bounds, &defaulted_names) {
                                return quote! {};
                            }
                            pt.bounds = new_bounds;
                        }
                    }
                    syn::WherePredicate::Lifetime(_) => {}
                    _ => return quote! {},
                }
            }
            Some(rewritten)
        } else {
            None
        };

    quote! {
        #(#cfg_attrs)*
        impl #impl_generics_tokens #struct_ident <#(#concrete_args),*> #substituted_where {
            /// Creates a builder pre-instantiated with this interface's default type arguments.
            #[must_use]
            #vis fn default_builder() -> #builder_ident <#(#concrete_args),*> {
                <#builder_ident <#(#concrete_args),*>>::new()
            }
        }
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

    let has_transparent = check_existing_repr(&item_struct.attrs, "#[js_interface]")?;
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
    let cfg_attrs = extract_cfg_attrs(kept_attrs);
    let generics = &item_struct.generics;
    let (impl_generics, ty_generics, where_clause) = generics.split_for_impl();
    let builder_ident = format_ident!("{ident}Builder");
    let builder_prefix = parsed_generics.type_path_prefix(&builder_ident);
    let ts_const_ident = Ident::new(OPAQUE_TS_CONST_NAME, Span::call_site());
    let ts_type = match args.ts {
        Some(explicit) => quote! { #explicit },
        None => {
            synthesize_ts_interface_expr(&fields, &args.extends, &parsed_generics.type_param_names)
        }
    };

    let extends_impls = emit_extends_impls(
        ident,
        generics,
        &args.extends,
        "#[js_interface]",
        ExtendsFromStyle::Inline,
        &cfg_attrs,
    )?;
    let from_js_object_impl = if extends_contains_js_object(&args.extends) {
        quote! {}
    } else {
        quote! {
            #(#cfg_attrs)*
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
    } = emit_clone_copy_and_host_impls(ident, &parsed_generics, kept_attrs, &rt, &cfg_attrs);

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
        if !field.no_getter {
            accessors.push(emit_field_getter(ident, generics, field));
        }
        if field.is_mutable() {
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
                #(#cfg_attrs)*
                impl #impl_generics #ident #ty_generics #acc_where {
                    #(#accessors)*
                }
            },
        )
    } else {
        (quote! { #(#accessors)* }, quote! {})
    };

    let builder_tokens = emit_builder(
        ident,
        &builder_ident,
        vis,
        &parsed_generics,
        &fields,
        &rt,
        &cfg_attrs,
    );
    let defaulted_builder_impl = emit_defaulted_builder_impl(
        ident,
        &builder_ident,
        vis,
        &parsed_generics,
        &fields,
        &cfg_attrs,
    );
    let ts_deps_fn = emit_ts_deps_fn(&args.extends, &fields);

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

        #(#cfg_attrs)*
        impl #impl_generics ::core::convert::From<#ident #ty_generics> for #rt::JsValue #where_clause {
            fn from(value: #ident #ty_generics) -> Self {
                value.as_value()
            }
        }

        #from_js_object_impl

        #(#extends_impls)*

        #(#cfg_attrs)*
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

        #defaulted_builder_impl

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
        let lit: syn::LitStr = syn::parse_str(rest[..end].trim()).expect("TS literal parses");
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
        assert!(
            expanded.contains("impl :: mires :: __export :: JsInterfaceExt for CounterProps"),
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
            r#"{ readonly initialCount: number; readonly label?: string; readonly onChange: (value: number) => void; readonly "data-id": string; count: number; readonly id: string }"#
        );

        // Plain identifier getters use `Shape::Get` (`g-` / `gn`).
        assert!(
            expanded.contains("mires.ext.3.g-.-.0,12.initialCount"),
            "{expanded}"
        );
        assert!(
            expanded.contains("mires.ext.3.gn.-.0,5.label"),
            "{expanded}"
        );
        assert!(
            expanded.contains("mires.ext.3.g-.-.0,8.onChange"),
            "{expanded}"
        );
        // Non-identifier key uses `Shape::Index` (`i-`) with `"data-id"` argument.
        assert!(expanded.contains("mires.ext.3.i-.-.0,0."), "{expanded}");
        assert!(
            expanded.contains(r#"__mires_get (* self , "data-id")"#),
            "{expanded}"
        );
        // Mutable field emits `set_count` with `Shape::Set` (`t-`), readonly fields do not.
        assert!(expanded.contains("pub fn set_count"), "{expanded}");
        assert!(
            expanded.contains("mires.ext.3.t-.-.0,5.count"),
            "{expanded}"
        );
        assert!(!expanded.contains("fn set_initial_count"), "{expanded}");
        assert!(!expanded.contains("fn set_id"), "{expanded}");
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
        assert!(expanded.contains("mires.ext.3.in.-.0,0."), "{expanded}");
        assert!(expanded.contains("mires.ext.3.j-.-.0,0."), "{expanded}");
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
                "readonly cbDefaultRet: (value: boolean) => void; ",
                "readonly optCb?: (value: number) => void; ",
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
        assert!(raw.contains("mires.ext.3.g-.-.0,4.type"), "{raw}");
        assert!(raw.contains("mires.ext.3.t-.-.0,4.type"), "{raw}");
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
            "{ readonly items: T[]; readonly onSelect: (value: T) => void; readonly selected?: T; readonly label: string }"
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
                "onDispose: ((value: number) => void) & { dispose(): void }; ",
                "optDispose?: ((value: T) => boolean) & { dispose(): void }; ",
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

    #[test]
    fn js_interface_propagates_cfg_to_every_generated_item_and_builder() {
        let expanded = expand_str(
            "extends = BaseProps",
            r#"
            #[cfg(feature = "ui")]
            #[cfg_attr(feature = "dbg", derive(Debug))]
            pub struct PanelProps<T> {
                pub item: T,
            }
            "#,
        )
        .unwrap();
        let file = syn::parse_file(&expanded).expect("parses as valid Rust");
        assert!(file.items.len() >= 10, "{expanded}");
        for item in &file.items[1..] {
            let attrs = match item {
                syn::Item::Struct(s) => &s.attrs,
                syn::Item::Impl(i) => &i.attrs,
                other => panic!("unexpected item: {}", quote!(#other)),
            };
            let rendered: Vec<String> = attrs.iter().map(|a| quote!(#a).to_string()).collect();
            assert_eq!(
                rendered,
                vec![r#"# [cfg (feature = "ui")]"#],
                "every generated item/impl must carry cfg without leaking derive: {}",
                quote!(#item)
            );
        }
    }

    #[test]
    fn js_interface_propagates_field_level_cfg_to_accessors_builder_ts_and_deps() {
        let expanded = expand_str(
            "mutable",
            r#"
            pub struct CfgFieldProps {
                pub x: i32,
                #[cfg(feature = "extra")]
                pub extra: MissingType,
            }
            "#,
        )
        .unwrap();
        let _file = syn::parse_file(&expanded).expect("parses as valid Rust");
        assert!(
            expanded.contains(r#"# [cfg (feature = "extra")] # [must_use] pub fn extra"#),
            "getter must carry field cfg: {expanded}"
        );
        assert!(
            expanded.contains(r#"# [cfg (feature = "extra")] # [allow (unexpected_cfgs"#),
            "setter must carry field cfg: {expanded}"
        );
        assert!(
            expanded.contains(r#"# [cfg (feature = "extra")] _ : MissingType"#),
            "__mires_ts_deps must gate cfg field type: {expanded}"
        );
        assert!(
            expanded.contains("__MIRES_ITEMS"),
            "__MIRES_TS_TYPE must use cfg-filtered const joiner: {expanded}"
        );
    }

    #[test]
    fn omits_inherent_decode_from_rust_helpers_and_emits_defaulted_builder() {
        let expanded = expand_str(
            r#"crate = custom_mires"#,
            r#"
                pub struct QueryOptions<TData = JsValue, TOut = TData> {
                    pub data: Option<TData>,
                    pub select: Option<JsFn<(TData,), TOut>>,
                }
            "#,
        )
        .unwrap();

        syn::parse_file(&expanded).expect("expanded interface with defaulted generics parses");
        // `decode`, `decode_or_default`, and `from_rust` are provided via `mires::JsInterfaceExt`
        // rather than inherent methods so user `impl` blocks and `js_bindings!` never hit E0592.
        assert!(
            !expanded.contains("pub fn decode"),
            "#[js_interface] must not emit inherent decode/decode_or_default:\n{expanded}"
        );
        assert!(
            !expanded.contains("pub fn from_rust"),
            "#[js_interface] must not emit inherent from_rust:\n{expanded}"
        );
        assert!(
            expanded.contains("impl QueryOptions < JsValue , JsValue >")
                && expanded.contains(
                    "pub fn default_builder () -> QueryOptionsBuilder < JsValue , JsValue >"
                ),
            "{expanded}"
        );

        let partial = expand_str(
            "",
            r#"
                pub struct PartialDefaults<A, B = JsString, C = B> {
                    pub a: A,
                    pub b: B,
                    pub c: C,
                }
            "#,
        )
        .unwrap();
        syn::parse_file(&partial).expect("partial defaults interface parses");
        assert!(
            partial.contains("impl < A > PartialDefaults < A , JsString , JsString >"),
            "{partial}"
        );
    }

    #[test]
    fn option_b_callback_param_naming_and_explicit_arg_attrs() {
        let expanded = expand_str(
            r#"rename_all = "camelCase""#,
            r#"
                pub struct Events<T> {
                    pub on_count: JsFn<(i32,), ()>,
                    pub on_generic: JsFn<(T,), ()>,
                    pub on_user: JsCallback<(User,), bool>,
                    pub on_click: Option<JsFn<(MouseEvent,), ()>>,
                    pub on_dom: JsFn<(HTMLElement,), ()>,
                    pub on_reserved: JsFn<(Class,), ()>,
                    pub on_multi: JsFn<(User, i32), ()>,
                    #[js(arg = "nextCount")]
                    pub on_custom_single: JsFn<(i32,), ()>,
                    #[js(args("prev", "next"))]
                    pub on_custom_pair: JsCallback<(i32, i32), bool>,
                    #[js(args())]
                    pub on_zero: JsFn<(), ()>,
                }
            "#,
        )
        .unwrap();

        syn::parse_file(&expanded).expect("Option B callback naming expansion parses");
        assert_eq!(
            extract_ts_const(&expanded),
            concat!(
                "{ ",
                "readonly onCount: (value: number) => void; ",
                "readonly onGeneric: (value: T) => void; ",
                "readonly onUser: (user: unknown) => boolean; ",
                "readonly onClick?: (mouseEvent: unknown) => void; ",
                "readonly onDom: (htmlElement: unknown) => void; ",
                "readonly onReserved: (value: unknown) => void; ",
                "readonly onMulti: (arg0: unknown, arg1: number) => void; ",
                "readonly onCustomSingle: (nextCount: number) => void; ",
                "readonly onCustomPair: (prev: number, next: number) => boolean; ",
                "readonly onZero: () => void",
                " }"
            )
        );
        // JsCallback uses `.as_value()` in builder (no HostValue bound needed).
        assert!(expanded.contains("value . as_value ()"), "{expanded}");

        for (item, expected) in [
            (
                r#"pub struct Bad { #[js(arg = "x")] pub n: i32 }"#,
                "can only be used on callback fields",
            ),
            (
                r#"pub struct Bad { #[js(arg = "x")] pub f: JsFn<(i32, i32), ()> }"#,
                "requires a single-argument callback",
            ),
            (
                r#"pub struct Bad { #[js(args("a"))] pub f: JsFn<(i32, i32), ()> }"#,
                "specified 1 parameter name(s), but callback field `f` takes 2 argument(s)",
            ),
            (
                r#"pub struct Bad { #[js(arg = "class")] pub f: JsFn<(i32,), ()> }"#,
                "reserved JavaScript keyword",
            ),
            (
                r#"pub struct Bad { #[js(args("1bad"))] pub f: JsFn<(i32,), ()> }"#,
                "not a valid JavaScript identifier",
            ),
            (
                r#"pub struct Bad { #[js(args("a", "a"))] pub f: JsFn<(i32, i32), ()> }"#,
                "duplicate callback parameter name `a`",
            ),
            (
                r#"pub struct Bad { #[js(arg = "a", args("a"))] pub f: JsFn<(i32,), ()> }"#,
                "duplicate callback parameter naming",
            ),
            (
                r#"pub struct Bad { #[js(arg = "arguments")] pub f: JsFn<(i32,), ()> }"#,
                "reserved JavaScript keyword",
            ),
            (
                r#"pub struct Bad { #[js(arg = "eval")] pub f: JsFn<(i32,), ()> }"#,
                "reserved JavaScript keyword",
            ),
            (
                r#"pub struct Bad { #[js(args("ok", "arguments"))] pub f: JsFn<(i32, i32), ()> }"#,
                "reserved JavaScript keyword",
            ),
            (
                r#"pub struct Bad { #[js(args("eval"))] pub f: JsFn<(i32,), ()> }"#,
                "reserved JavaScript keyword",
            ),
        ] {
            let err = expand_str("", item).unwrap_err();
            assert!(
                err.contains(expected),
                "expected `{expected}` for `{item}`, got `{err}`"
            );
        }
    }

    #[test]
    fn guards_decode_decode_or_default_and_from_rust_against_colliding_fields() {
        let expanded = expand_str(
            "",
            r#"
                pub struct CodecView {
                    pub decode: JsFn<(JsString,), JsValue>,
                    pub decode_or_default: JsFn<(JsValue,), JsValue>,
                    pub from_rust: JsFn<(JsValue,), JsValue>,
                }
            "#,
        )
        .unwrap();
        let file =
            syn::parse_file(&expanded).expect("interface with colliding helper field names parses");

        let codec_impl_methods: Vec<(&syn::Ident, usize)> = file
            .items
            .iter()
            .filter_map(|item| match item {
                syn::Item::Impl(imp)
                    if imp.trait_.is_none()
                        && matches!(&*imp.self_ty, Type::Path(p) if p.path.is_ident("CodecView")) =>
                {
                    Some(imp)
                }
                _ => None,
            })
            .flat_map(|imp| &imp.items)
            .filter_map(|item| match item {
                syn::ImplItem::Fn(f) => Some((&f.sig.ident, f.sig.generics.params.len())),
                _ => None,
            })
            .collect();

        for name in ["decode", "decode_or_default", "from_rust"] {
            let matches: Vec<usize> = codec_impl_methods
                .iter()
                .filter(|(ident, _)| *ident == name)
                .map(|(_, generics)| *generics)
                .collect();
            assert_eq!(
                matches,
                vec![0],
                "impl CodecView must emit only the non-generic getter `{name}` without colliding helper:\n{expanded}"
            );
        }
    }

    #[test]
    fn defaulted_builder_impl_handles_where_and_inline_bounds_safely() {
        // `where A: From<B>` with `B = JsValue` substitutes `B -> JsValue` cleanly.
        let where_bound = expand_str(
            "",
            r#"
                pub struct WhereBound<A, B = JsValue>
                where
                    A: From<B>,
                {
                    pub a: A,
                    pub b: B,
                }
            "#,
        )
        .unwrap();
        syn::parse_file(&where_bound).expect("where-bounded defaulted builder parses");
        assert!(
            where_bound
                .contains("impl < A > WhereBound < A , JsValue > where A : From < JsValue >"),
            "where predicate bound must substitute defaulted param B -> JsValue:\n{where_bound}"
        );

        // Inline bound `A: From<B>` with `B = JsValue` substitutes `B -> JsValue` cleanly.
        let inline_bound = expand_str(
            "",
            r#"
                pub struct InlineBound<A: From<B>, B = JsValue> {
                    pub a: A,
                    pub b: B,
                }
            "#,
        )
        .unwrap();
        syn::parse_file(&inline_bound).expect("inline-bounded defaulted builder parses");
        assert!(
            inline_bound.contains("impl < A : From < JsValue > > InlineBound < A , JsValue >"),
            "kept param inline bound must substitute defaulted param B -> JsValue:\n{inline_bound}"
        );

        // Defaulted parameter carrying its own inline bound (`B: Clone = JsValue`) skips
        // `default_builder()` so concrete defaults that do not satisfy the bound never E0277.
        let defaulted_inline = expand_str(
            "",
            r#"
                pub struct DefaultedInline<A, B: Clone = JsValue> {
                    pub a: A,
                    pub b: B,
                }
            "#,
        )
        .unwrap();
        syn::parse_file(&defaulted_inline).expect("defaulted inline bound interface parses");
        assert!(
            !defaulted_inline.contains("fn default_builder"),
            "defaulted param with inline bound must skip default_builder:\n{defaulted_inline}"
        );

        // `where B: Clone` skips `default_builder()`.
        let defaulted_where = expand_str(
            "",
            r#"
                pub struct DefaultedWhere<A, B = JsValue>
                where
                    B: Clone,
                {
                    pub a: A,
                    pub b: B,
                }
            "#,
        )
        .unwrap();
        syn::parse_file(&defaulted_where).expect("defaulted where bound interface parses");
        assert!(
            !defaulted_where.contains("fn default_builder"),
            "{defaulted_where}"
        );

        // `where i32: From<B>` mentions defaulted `B` in `bounds` without constraining any kept
        // param -> skips `default_builder()` rather than emitting E0412 or trivial concrete bounds.
        let concrete_where = expand_str(
            "",
            r#"
                pub struct ConcreteWhere<A, B = JsValue>
                where
                    i32: From<B>,
                {
                    pub a: A,
                    pub b: B,
                }
            "#,
        )
        .unwrap();
        syn::parse_file(&concrete_where).expect("concrete where bound interface parses");
        assert!(
            !concrete_where.contains("fn default_builder"),
            "{concrete_where}"
        );
    }

    #[test]
    fn single_arg_callback_defaults_fall_back_on_strict_js_and_ts_reserved_words() {
        let expanded = expand_str(
            r#"rename_all = "camelCase""#,
            r#"
                pub struct ReservedCallbacks {
                    pub on_arguments: JsFn<(Arguments,), ()>,
                    pub on_eval: JsFn<(Eval,), ()>,
                    pub on_type: JsFn<(Type,), ()>,
                    pub on_async: JsFn<(Async,), ()>,
                    pub on_undefined: JsFn<(Undefined,), ()>,
                    pub on_normal: JsFn<(Payload,), ()>,
                }
            "#,
        )
        .unwrap();
        syn::parse_file(&expanded).expect("reserved callbacks expansion parses");
        assert_eq!(
            extract_ts_const(&expanded),
            concat!(
                "{ ",
                "readonly onArguments: (value: unknown) => void; ",
                "readonly onEval: (value: unknown) => void; ",
                "readonly onType: (value: unknown) => void; ",
                "readonly onAsync: (value: unknown) => void; ",
                "readonly onUndefined: (value: unknown) => void; ",
                "readonly onNormal: (payload: unknown) => void",
                " }"
            )
        );
    }

    #[test]
    fn field_no_getter_omits_getter_while_keeping_builder_setter_and_ts() {
        let expanded = expand_str(
            r#"rename_all = "camelCase""#,
            r#"
                pub struct QueryHandle {
                    pub data: JsValue,
                    #[js(no_getter)]
                    pub refetch: JsFn<(), Promise>,
                    #[js(no_getter, mutable)]
                    pub on_change: JsFn<(JsString, JsValue), ()>,
                }
            "#,
        )
        .unwrap();
        syn::parse_file(&expanded).expect("no_getter interface parses");

        assert!(expanded.contains("pub fn data (& self)"), "{expanded}");
        assert!(!expanded.contains("pub fn refetch (& self)"), "{expanded}");
        assert!(
            !expanded.contains("pub fn on_change (& self)"),
            "{expanded}"
        );
        // Mutable no_getter field still emits `set_on_change`.
        assert!(expanded.contains("pub fn set_on_change"), "{expanded}");
        // Builder still exposes typed `IntoJsFn` setters for both no_getter fields.
        assert!(
            expanded.contains("pub fn refetch < __MiresM > (self , value : impl :: mires :: __export :: IntoJsFn < () , Promise , __MiresM > ,)"),
            "{expanded}"
        );
        assert!(
            expanded.contains("pub fn on_change < __MiresM > (self , value : impl :: mires :: __export :: IntoJsFn < (JsString , JsValue) , () , __MiresM > ,)"),
            "{expanded}"
        );
        // Synthesized TypeScript still includes the fields.
        assert_eq!(
            extract_ts_const(&expanded),
            "{ readonly data: unknown; readonly refetch: () => Promise<unknown>; onChange: (arg0: string, arg1: unknown) => void }"
        );

        // Reject invalid `no_getter` usages.
        let val_err = expand_str(
            "",
            "pub struct Bad { #[js(no_getter = true)] pub f: JsFn<(), ()> }",
        )
        .unwrap_err();
        assert!(val_err.contains("takes no value"), "{val_err}");

        let dup_err = expand_str(
            "",
            "pub struct Bad { #[js(no_getter, no_getter)] pub f: JsFn<(), ()> }",
        )
        .unwrap_err();
        assert!(dup_err.contains("duplicate `no_getter`"), "{dup_err}");
    }

    #[test]
    fn js_array_required_builder_setter_takes_concrete_js_array_for_inference() {
        let expanded = expand_str(
            r#"rename_all = "camelCase""#,
            r#"
                pub struct QueryOpts {
                    pub items: JsArray<JsValue>,
                    pub opt_items: Option<JsArray<JsString>>,
                }
            "#,
        )
        .unwrap();

        syn::parse_file(&expanded).expect("JsArray interface parses as valid Rust");
        assert!(
            expanded.contains("pub fn items (self , value : JsArray < JsValue >) -> Self"),
            "required JsArray builder setter must take concrete JsArray<T> for `.read()` / `Default::default()` inference:\n{expanded}"
        );
        assert!(
            !expanded.contains("impl :: core :: convert :: Into < JsArray"),
            "required JsArray builder setter must not be generic over Into:\n{expanded}"
        );
        assert!(
            expanded.contains(":: mires :: __export :: JsObject :: __erase_array (value)"),
            "{expanded}"
        );
    }
}
