//! `#[js_export]` expansion for sync functions (including `HashMap`/`BTreeMap` parameter
//! adapters), `async fn` (`TypedPromise<T>`), structs, enums, and stateful inherent `impl` classes.

use proc_macro2::TokenStream;
use syn::{spanned::Spanned, Attribute, GenericParam, Generics, Item};

#[cfg(test)]
pub(crate) use mires_marker_abi::export::JS_RESERVED_WORDS;

mod attrs;
mod class;
mod func;
mod schema;
#[cfg(test)]
mod tests;

use attrs::{parse_fn_export_spec, EnumExportSpec, ImplExportSpec, StructExportSpec};
use class::expand_export_impl;
pub(crate) use func::decode_export_input;
use func::expand_export_fn;
use schema::{expand_export_enum, expand_export_struct};

/// Entry point for `#[js_export]` supporting `fn`, `async fn`, `struct`, `enum`, and inherent `impl`.
pub(crate) fn expand_export(attr: TokenStream, item: TokenStream) -> syn::Result<TokenStream> {
    let parsed: Item = syn::parse2(item)?;
    match parsed {
        Item::Fn(function) => {
            let spec = parse_fn_export_spec(attr, function.sig.asyncness.is_some())?;
            expand_export_fn(spec, function)
        }
        Item::Struct(item_struct) => {
            let spec: StructExportSpec = syn::parse2(attr)?;
            expand_export_struct(spec, item_struct)
        }
        Item::Enum(item_enum) => {
            let spec: EnumExportSpec = syn::parse2(attr)?;
            expand_export_enum(spec, item_enum)
        }
        Item::Impl(item_impl) => {
            let spec: ImplExportSpec = syn::parse2(attr)?;
            expand_export_impl(spec, item_impl)
        }
        other => Err(syn::Error::new(
            other.span(),
            "`#[js_export]` can only be applied to functions, structs, enums, or inherent `impl` blocks",
        )),
    }
}

/// Rejects type and const generic parameters on wrapped exports (lifetimes are allowed).
pub(super) fn reject_non_lifetime_generics(generics: &Generics, context: &str) -> syn::Result<()> {
    for param in &generics.params {
        if !matches!(param, GenericParam::Lifetime(_)) {
            return Err(syn::Error::new(
                param.span(),
                format!(
                    "`#[js_export]` does not support generic {context}; export a concrete non-generic wrapper instead"
                ),
            ));
        }
    }
    Ok(())
}

/// Extracts `#[doc = ...]` attributes so generated `#[js_export]` wrappers forward Rust doc
/// comments to `backend/src/dts.rs` for `.d.ts` JSDoc synthesis.
pub(super) fn doc_attrs(attrs: &[Attribute]) -> Vec<&Attribute> {
    attrs
        .iter()
        .filter(|attr| attr.path().is_ident("doc"))
        .collect()
}
