//! Free-function `#[js_export]` expansion and shared wrapper parameter/return preparation.

use mires_marker_abi::export::{try_encode_default_export, ExportSection, EXPORT_OUT_SECTION};
use proc_macro2::TokenStream;
use quote::{format_ident, quote};
use syn::{
    spanned::Spanned, FnArg, GenericArgument, Ident, ItemFn, Pat, PathArguments, ReturnType, Type,
};

use crate::attr_common::{
    extract_cfg_attrs, rt_support_path, strip_raw_ident, unwrap_type_group, unwrap_type_parens,
};

use super::attrs::{validate_js_export_ident, FnExportKind, FnExportNaming, FnExportSpec};
use super::class::substitute_self_type;
use super::{doc_attrs, reject_non_lifetime_generics};

/// Map collection kinds recognized syntactically on top-level exported parameters.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum MapKind {
    HashMap,
    BTreeMap,
}

/// Set collection kinds recognized syntactically on top-level exported parameters.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum SetKind {
    HashSet,
    BTreeSet,
}

/// Conversion mode when building wrapper parameter lists.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum ParamMode {
    Raw,
    Sync,
    Async,
}

/// Returns `true` when `path` is either an unqualified collection name (`HashMap`, `BTreeMap`,
/// `HashSet`, `BTreeSet`) or a standard-library `std`/`alloc` path (including std-only
/// submodules like `hash_map`/`btree_map`, and `collections::BTree*`), excluding host-backed
/// `mires::collections::*` / `collections::Hash*` and third-party collections.
fn is_std_collection_path(path: &syn::Path) -> bool {
    if path.segments.len() <= 1 {
        return true;
    }
    let first = path.segments[0].ident.to_string();
    let last = path
        .segments
        .last()
        .map(|s| s.ident.to_string())
        .unwrap_or_default();
    match first.as_str() {
        "std" | "alloc" | "hash_map" | "hash_set" | "btree_map" | "btree_set" => true,
        "collections" => matches!(last.as_str(), "BTreeMap" | "BTreeSet"),
        _ => false,
    }
}

/// Matches top-level `HashMap<K, V>` or `BTreeMap<K, V>` (unqualified or `std`/`alloc` path)
/// with default type arguments (2 type args), leaving `mires::collections::HashMap` untouched.
pub(super) fn classify_map_param(ty: &Type) -> Option<(MapKind, &Type, &Type)> {
    let Type::Path(type_path) = unwrap_type_parens(ty) else {
        return None;
    };
    if type_path.qself.is_some() || !is_std_collection_path(&type_path.path) {
        return None;
    }
    let last = type_path.path.segments.last()?;
    let kind = match last.ident.to_string().as_str() {
        "HashMap" => MapKind::HashMap,
        "BTreeMap" => MapKind::BTreeMap,
        _ => return None,
    };
    let PathArguments::AngleBracketed(args) = &last.arguments else {
        return None;
    };
    if args.args.len() != 2 {
        return None;
    }
    let mut iter = args.args.iter();
    let (Some(GenericArgument::Type(key_ty)), Some(GenericArgument::Type(val_ty))) =
        (iter.next(), iter.next())
    else {
        return None;
    };
    Some((kind, key_ty, val_ty))
}

/// Matches top-level `HashSet<T>` or `BTreeSet<T>` (unqualified or `std`/`alloc` path)
/// with default type arguments (1 type arg), leaving `mires::collections::HashSet` untouched.
pub(super) fn classify_set_param(ty: &Type) -> Option<(SetKind, &Type)> {
    let Type::Path(type_path) = unwrap_type_parens(ty) else {
        return None;
    };
    if type_path.qself.is_some() || !is_std_collection_path(&type_path.path) {
        return None;
    }
    let last = type_path.path.segments.last()?;
    let kind = match last.ident.to_string().as_str() {
        "HashSet" => SetKind::HashSet,
        "BTreeSet" => SetKind::BTreeSet,
        _ => return None,
    };
    let PathArguments::AngleBracketed(args) = &last.arguments else {
        return None;
    };
    if args.args.len() != 1 {
        return None;
    }
    let Some(GenericArgument::Type(elem_ty)) = args.args.first() else {
        return None;
    };
    Some((kind, elem_ty))
}

fn collection_carrier(ty: &Type, rt: &TokenStream) -> Option<TokenStream> {
    if let Some((kind, key, value)) = classify_map_param(ty) {
        return Some(match kind {
            MapKind::HashMap => quote! { #rt::JsMapEntries<#key, #value> },
            MapKind::BTreeMap => quote! { #rt::JsBTreeMapEntries<#key, #value> },
        });
    }
    let (kind, elem) = classify_set_param(ty)?;
    Some(match kind {
        SetKind::HashSet => quote! { #rt::JsSetEntries<#elem> },
        SetKind::BTreeSet => quote! { #rt::JsBTreeSetEntries<#elem> },
    })
}

/// Frameworks decoding fields individually need the same carriers as exported arguments.
/// Keep the declared field type for TypeScript and native callers. Only the decoder sees
/// the entry vector, and Rust builds the collection with its normal hash or ordering rules.
pub(crate) fn decode_export_input(input: syn::parse::ParseStream<'_>) -> syn::Result<TokenStream> {
    let rt: syn::Path = input.parse()?;
    input.parse::<syn::Token![;]>()?;
    let ty: Type = input.parse()?;
    input.parse::<syn::Token![;]>()?;
    let decode: syn::Path = input.parse()?;
    input.parse::<syn::Token![;]>()?;
    let args: TokenStream = input.parse()?;
    let optional = crate::attr_common::extract_option_inner(&ty);
    let inner = optional.unwrap_or(&ty);
    let Some(carrier) = collection_carrier(inner, &quote!(#rt)) else {
        return Ok(quote! { #decode::<#ty>(#args) });
    };
    let collect = quote! { <#inner as ::core::iter::FromIterator<_>>::from_iter };
    Ok(if optional.is_some() {
        quote! {
            #decode::<::core::option::Option<#carrier>>(#args)
                .map(|__mires_entries| #collect(__mires_entries.0))
        }
    } else {
        quote! { #collect(#decode::<#carrier>(#args).0) }
    })
}

/// Outer container around a rewritten `BTreeMap` / `BTreeSet` export return type.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum WrapContainer {
    Direct,
    Option,
    Result,
}

/// Value conversion applied to a `#[js_export]` wrapper's return expression.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum ReturnWrap {
    Identity,
    BTreeMap(WrapContainer),
    BTreeSet(WrapContainer),
}

impl ReturnWrap {
    pub(super) fn apply(self, expr: TokenStream, rt: &TokenStream) -> TokenStream {
        let (carrier, binding, container) = match self {
            Self::Identity => return expr,
            Self::BTreeMap(c) => (quote! { #rt::JsBTreeMapEntries }, quote! { __mires_m }, c),
            Self::BTreeSet(c) => (quote! { #rt::JsBTreeSetEntries }, quote! { __mires_s }, c),
        };
        match container {
            WrapContainer::Direct => {
                quote! { #carrier(::core::iter::FromIterator::from_iter(#expr)) }
            }
            WrapContainer::Option => quote! {
                ::core::option::Option::map(#expr, |#binding| {
                    #carrier(::core::iter::FromIterator::from_iter(#binding))
                })
            },
            WrapContainer::Result => quote! {
                ::core::result::Result::map(#expr, |#binding| {
                    #carrier(::core::iter::FromIterator::from_iter(#binding))
                })
            },
        }
    }
}

/// Prepared return type and value-conversion expression for `#[js_export]` wrappers.
///
/// Rewrites `BTreeMap<K, V>` and `BTreeSet<T>` (direct, `Option<...>`, and `Result<..., E>`)
/// returns into `JsBTreeMapEntries<K, V>` / `JsBTreeSetEntries<T>` so `export_boundary.rs`
/// marshals them to JS `Record`/`Map`/`Set` without coupling to `alloc::collections`'s internal
/// B-tree node layout.
pub(super) struct PreparedReturn {
    pub(super) wrapper_ret_ty: Type,
    pub(super) wrapper_output: ReturnType,
    pub(super) wrap: ReturnWrap,
}

pub(super) fn prepare_wrapper_return(
    output: &ReturnType,
    rt: &TokenStream,
    mode: ParamMode,
    self_ty_sub: Option<&Type>,
) -> syn::Result<PreparedReturn> {
    let raw_ty: Type = match output {
        ReturnType::Default => syn::parse_quote!(()),
        ReturnType::Type(_, ty) => match self_ty_sub {
            Some(self_ty) => substitute_self_type(ty, self_ty),
            None => (**ty).clone(),
        },
    };
    let identity = |ty: Type| {
        let wrapper_output = match output {
            ReturnType::Default => ReturnType::Default,
            ReturnType::Type(arrow, _) => ReturnType::Type(*arrow, Box::new(ty.clone())),
        };
        PreparedReturn {
            wrapper_ret_ty: ty,
            wrapper_output,
            wrap: ReturnWrap::Identity,
        }
    };
    if mode == ParamMode::Raw {
        return Ok(identity(raw_ty));
    }
    if let Type::Reference(reference) = unwrap_type_parens(&raw_ty) {
        if reference.mutability.is_some() {
            return Err(syn::Error::new_spanned(
                reference,
                "`#[js_export]` cannot return a mutable reference (`&mut T`); return an owned \
                 value or expose a `#[js_export]` class method instead",
            ));
        }
    }
    let wrapped = |mapped_ty: Type, wrap: ReturnWrap| PreparedReturn {
        wrapper_output: syn::parse_quote!(-> #mapped_ty),
        wrapper_ret_ty: mapped_ty,
        wrap,
    };
    if let Some((MapKind::BTreeMap, k, v)) = classify_map_param(&raw_ty) {
        return Ok(wrapped(
            syn::parse_quote!(#rt::JsBTreeMapEntries<#k, #v>),
            ReturnWrap::BTreeMap(WrapContainer::Direct),
        ));
    }
    if let Some((SetKind::BTreeSet, elem)) = classify_set_param(&raw_ty) {
        return Ok(wrapped(
            syn::parse_quote!(#rt::JsBTreeSetEntries<#elem>),
            ReturnWrap::BTreeSet(WrapContainer::Direct),
        ));
    }
    if let Type::Path(type_path) = unwrap_type_parens(&raw_ty) {
        if type_path.qself.is_none() {
            if let Some(last) = type_path.path.segments.last() {
                if let PathArguments::AngleBracketed(args) = &last.arguments {
                    let seg = last.ident.to_string();
                    if seg == "Option" && args.args.len() == 1 {
                        if let Some(GenericArgument::Type(inner)) = args.args.first() {
                            if let Some((MapKind::BTreeMap, k, v)) = classify_map_param(inner) {
                                return Ok(wrapped(
                                    syn::parse_quote!(
                                        ::core::option::Option<#rt::JsBTreeMapEntries<#k, #v>>
                                    ),
                                    ReturnWrap::BTreeMap(WrapContainer::Option),
                                ));
                            }
                            if let Some((SetKind::BTreeSet, elem)) = classify_set_param(inner) {
                                return Ok(wrapped(
                                    syn::parse_quote!(
                                        ::core::option::Option<#rt::JsBTreeSetEntries<#elem>>
                                    ),
                                    ReturnWrap::BTreeSet(WrapContainer::Option),
                                ));
                            }
                        }
                    } else if seg == "Result" && args.args.len() == 2 {
                        let mut iter = args.args.iter();
                        if let (
                            Some(GenericArgument::Type(ok_ty)),
                            Some(GenericArgument::Type(err_ty)),
                        ) = (iter.next(), iter.next())
                        {
                            if let Some((MapKind::BTreeMap, k, v)) = classify_map_param(ok_ty) {
                                return Ok(wrapped(
                                    syn::parse_quote!(
                                        ::core::result::Result<#rt::JsBTreeMapEntries<#k, #v>, #err_ty>
                                    ),
                                    ReturnWrap::BTreeMap(WrapContainer::Result),
                                ));
                            }
                            if let Some((SetKind::BTreeSet, elem)) = classify_set_param(ok_ty) {
                                return Ok(wrapped(
                                    syn::parse_quote!(
                                        ::core::result::Result<#rt::JsBTreeSetEntries<#elem>, #err_ty>
                                    ),
                                    ReturnWrap::BTreeSet(WrapContainer::Result),
                                ));
                            }
                        }
                    }
                }
            }
        }
    }
    Ok(identity(raw_ty))
}

/// Classification of a non-`'static` immutable reference parameter on a `#[js_export] async fn`
/// that can be safely promoted to an owned wrapper parameter and re-borrowed inside `async move`.
enum AsyncBorrowedParam<'a> {
    Str,
    Slice(&'a Type),
    Value(&'a Type),
}

fn classify_async_borrowed_param(ty: &Type) -> Option<AsyncBorrowedParam<'_>> {
    let Type::Reference(reference) = unwrap_type_group(ty) else {
        return None;
    };
    if reference.mutability.is_some() {
        return None;
    }
    if reference
        .lifetime
        .as_ref()
        .is_some_and(|lt| lt.ident == "static")
    {
        return None;
    }
    let elem = unwrap_type_group(&reference.elem);
    match elem {
        Type::Path(elem_path) if elem_path.qself.is_none() && elem_path.path.is_ident("str") => {
            Some(AsyncBorrowedParam::Str)
        }
        Type::Slice(slice) => Some(AsyncBorrowedParam::Slice(&slice.elem)),
        Type::Path(_) | Type::Tuple(_) | Type::Array(_) => Some(AsyncBorrowedParam::Value(elem)),
        _ => None,
    }
}

/// Prepared parameter list and forwarded call expressions for a generated `mires` export wrapper.
pub(super) struct PreparedParams {
    pub(super) wrapper_params: Vec<TokenStream>,
    pub(super) call_args: Vec<TokenStream>,
}

/// Builds wrapper parameters and forwarding expressions from typed function parameters.
pub(super) fn prepare_wrapper_params<'a>(
    inputs: impl Iterator<Item = &'a FnArg>,
    rt: &TokenStream,
    mode: ParamMode,
    self_ty_sub: Option<&Type>,
) -> syn::Result<PreparedParams> {
    let mut wrapper_params = Vec::new();
    let mut call_args = Vec::new();

    for (idx, arg) in inputs.enumerate() {
        let FnArg::Typed(pat_type) = arg else {
            return Err(syn::Error::new(
                arg.span(),
                "unexpected `self` receiver in exported function",
            ));
        };
        let param_ident = match pat_type.pat.as_ref() {
            Pat::Ident(pat_ident)
                if pat_ident.subpat.is_none()
                    && pat_ident.ident != "__mires_self"
                    && pat_ident.ident != "__mires_ptr"
                    && pat_ident.ident != "__mires_owned"
                    && pat_ident.ident != "__mires_export_out" =>
            {
                pat_ident.ident.clone()
            }
            _ => format_ident!("__mires_arg_{idx}"),
        };
        let param_ty = match self_ty_sub {
            Some(self_ty) => substitute_self_type(&pat_type.ty, self_ty),
            None => (*pat_type.ty).clone(),
        };

        if mode != ParamMode::Raw {
            if let Type::Reference(reference) = unwrap_type_parens(&param_ty) {
                if reference.mutability.is_some() {
                    return Err(syn::Error::new_spanned(
                        &pat_type.ty,
                        "`#[js_export]` cannot marshal a mutable reference (`&mut T`) parameter; \
                         take an owned value and return the updated value instead",
                    ));
                }
            }
            if let Some(carrier) = collection_carrier(&param_ty, rt) {
                wrapper_params.push(quote! { #param_ident: #carrier });
                call_args.push(quote! { ::core::iter::FromIterator::from_iter(#param_ident.0) });
                continue;
            }
            if let Some(inner) = crate::attr_common::extract_option_inner(&param_ty) {
                if let Some(carrier) = collection_carrier(inner, rt) {
                    wrapper_params.push(quote! { #param_ident: ::core::option::Option<#carrier> });
                    call_args.push(quote! {
                        #param_ident.map(|__mires_entries| ::core::iter::FromIterator::from_iter(__mires_entries.0))
                    });
                    continue;
                }
            }
        }
        if mode == ParamMode::Async {
            if let Some(borrowed) = classify_async_borrowed_param(&param_ty) {
                match borrowed {
                    AsyncBorrowedParam::Str => {
                        wrapper_params.push(quote! { #param_ident: #rt::String });
                        call_args.push(quote! { #param_ident.as_str() });
                    }
                    AsyncBorrowedParam::Slice(elem_ty) => {
                        wrapper_params.push(quote! { #param_ident: #rt::Vec<#elem_ty> });
                        call_args.push(quote! { #param_ident.as_slice() });
                    }
                    AsyncBorrowedParam::Value(inner_ty) => {
                        wrapper_params.push(quote! { #param_ident: #inner_ty });
                        call_args.push(quote! { &#param_ident });
                    }
                }
                continue;
            }
        }
        wrapper_params.push(quote! { #param_ident: #param_ty });
        call_args.push(quote! { #param_ident });
    }

    Ok(PreparedParams {
        wrapper_params,
        call_args,
    })
}

/// Validates function-signature properties that would fail under `cfg(mires)` so host builds
/// (`cargo test`) report identical compile-time diagnostics.
pub(super) fn validate_export_fn_signature(
    sig: &syn::Signature,
    is_method: bool,
) -> syn::Result<()> {
    if let Some(unsafety) = &sig.unsafety {
        let message = if is_method {
            "`#[js_export]` cannot export `unsafe fn` methods; wrap the unsafe call inside a safe \
             method or mark it `#[js_export(skip)]`"
        } else {
            "`#[js_export]` cannot be applied to `unsafe fn`; wrap the unsafe call inside a safe \
             function"
        };
        return Err(syn::Error::new(unsafety.span(), message));
    }
    if let Some(variadic) = &sig.variadic {
        return Err(syn::Error::new(
            variadic.span(),
            "`#[js_export]` does not support variadic functions",
        ));
    }
    Ok(())
}

/// Resolves the JavaScript export name for a free function.
pub(super) fn resolve_fn_export_name(spec: &FnExportSpec, fn_ident: &Ident) -> syn::Result<String> {
    let local_name = match &spec.naming {
        FnExportNaming::Explicit(name) => name.clone(),
        FnExportNaming::RenameAll(rule) => {
            let resolved = rule.apply(&strip_raw_ident(fn_ident));
            validate_js_export_ident(&resolved, fn_ident.span())?;
            resolved
        }
    };
    if spec.is_default {
        try_encode_default_export(&local_name).map_err(|err| syn::Error::new(fn_ident.span(), err))
    } else {
        Ok(local_name)
    }
}

/// Expands `#[js_export]` on a synchronous or `async` free function.
pub(super) fn expand_export_fn(spec: FnExportSpec, function: ItemFn) -> syn::Result<TokenStream> {
    let js_name = resolve_fn_export_name(&spec, &function.sig.ident)?;
    let rt = rt_support_path(spec.crate_path.as_ref());
    let cfg_attrs = extract_cfg_attrs(&function.attrs);

    match spec.kind {
        FnExportKind::Async { section } => {
            emit_async_export_fn(&js_name, &section, &rt, &cfg_attrs, &function)
        }
        FnExportKind::Raw { chunk } => {
            let section = chunk.map(|name| ExportSection::Chunk {
                name,
                marshal: false,
            });
            emit_sync_export_fn(
                &js_name,
                ParamMode::Raw,
                section.as_ref(),
                &rt,
                &cfg_attrs,
                &function,
            )
        }
        FnExportKind::Sync { section } => emit_sync_export_fn(
            &js_name,
            ParamMode::Sync,
            Some(&section),
            &rt,
            &cfg_attrs,
            &function,
        ),
    }
}

fn emit_async_export_fn(
    js_name: &str,
    section: &ExportSection,
    rt: &TokenStream,
    cfg_attrs: &[TokenStream],
    function: &ItemFn,
) -> syn::Result<TokenStream> {
    validate_export_fn_signature(&function.sig, false)?;
    reject_non_lifetime_generics(&function.sig.generics, "`async fn` exports")?;

    let export_section = section.encode();
    let prepared = prepare_wrapper_params(function.sig.inputs.iter(), rt, ParamMode::Async, None)?;
    let prepared_ret = prepare_wrapper_return(&function.sig.output, rt, ParamMode::Async, None)?;
    let fn_ident = &function.sig.ident;
    let ret_ty = &prepared_ret.wrapper_ret_ty;
    let wrapper_params = &prepared.wrapper_params;
    let call_args = &prepared.call_args;
    let awaited = prepared_ret
        .wrap
        .apply(quote! { #fn_ident(#(#call_args),*).await }, rt);
    let docs = doc_attrs(&function.attrs);

    Ok(quote! {
        #[allow(
            clippy::needless_pass_by_value,
            reason = "JavaScript boundary exports take owned arguments by value"
        )]
        #function

        #(#cfg_attrs)*
        #[allow(unexpected_cfgs, reason = "mires target cfg is supplied by cargo-mires")]
        const _: () = {
            #[cfg(mires)]
            const _: () = {
                #[unsafe(link_section = #EXPORT_OUT_SECTION)]
                #[inline(never)]
                fn __mires_export_out(value: #ret_ty) -> #rt::JsValue {
                    let _ = ::core::mem::ManuallyDrop::new(value);
                    #rt::JsValue::undefined()
                }

                #(#docs)*
                #[unsafe(export_name = #js_name)]
                #[unsafe(link_section = #export_section)]
                fn __mires_export(#(#wrapper_params),*) -> #rt::TypedPromise<#ret_ty> {
                    #rt::TypedPromise::from_raw_future(async move {
                        ::core::result::Result::Ok(__mires_export_out(#awaited))
                    })
                }
            };
        };
    })
}

fn emit_sync_export_fn(
    js_name: &str,
    mode: ParamMode,
    section: Option<&ExportSection>,
    rt: &TokenStream,
    cfg_attrs: &[TokenStream],
    function: &ItemFn,
) -> syn::Result<TokenStream> {
    validate_export_fn_signature(&function.sig, false)?;
    reject_non_lifetime_generics(&function.sig.generics, "functions")?;
    let prepared = prepare_wrapper_params(function.sig.inputs.iter(), rt, mode, None)?;
    let prepared_ret = prepare_wrapper_return(&function.sig.output, rt, mode, None)?;
    let fn_ident = &function.sig.ident;
    let generics = &function.sig.generics;
    let where_clause = &function.sig.generics.where_clause;
    let ret_output = &prepared_ret.wrapper_output;
    let wrapper_params = &prepared.wrapper_params;
    let call_args = &prepared.call_args;
    let body_expr = prepared_ret
        .wrap
        .apply(quote! { #fn_ident(#(#call_args),*) }, rt);
    let docs = doc_attrs(&function.attrs);
    let section_attr = match section {
        Some(sec) => {
            let literal = sec.encode();
            quote! { #[unsafe(link_section = #literal)] }
        }
        None => quote! {},
    };

    Ok(quote! {
        #[allow(
            clippy::needless_pass_by_value,
            reason = "JavaScript boundary exports take owned arguments by value"
        )]
        #function

        #(#cfg_attrs)*
        #[allow(unexpected_cfgs, reason = "mires target cfg is supplied by cargo-mires")]
        const _: () = {
            #[cfg(mires)]
            const _: () = {
                #(#docs)*
                #[unsafe(export_name = #js_name)]
                #section_attr
                fn __mires_export #generics (#(#wrapper_params),*) #ret_output #where_clause {
                    #body_expr
                }
            };
        };
    })
}
