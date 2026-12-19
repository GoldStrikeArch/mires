//! Implementation of `#[mires::async_test]`.

use proc_macro2::TokenStream;
use quote::quote;
use syn::{
    parse::{Parse, ParseStream},
    spanned::Spanned,
    Attribute, ItemFn, Path, ReturnType, Token, Type,
};

use crate::attr_common::unwrap_type_parens;

#[derive(Default)]
struct AsyncTestArgs {
    crate_path: Option<Path>,
}

impl Parse for AsyncTestArgs {
    fn parse(input: ParseStream<'_>) -> syn::Result<Self> {
        let mut out = Self::default();
        while !input.is_empty() {
            if input.peek(Token![crate]) {
                let kw: Token![crate] = input.parse()?;
                if out.crate_path.is_some() {
                    return Err(syn::Error::new(
                        kw.span(),
                        "duplicate `crate` argument in `#[async_test]`",
                    ));
                }
                input.parse::<Token![=]>()?;
                out.crate_path = Some(input.parse()?);
            } else {
                return Err(input.error("expected `crate = <path>` in `#[async_test(...)]`"));
            }
            if !input.is_empty() {
                input.parse::<Token![,]>()?;
            }
        }
        Ok(out)
    }
}

fn has_test_attr(attrs: &[Attribute]) -> bool {
    attrs.iter().any(|attr| {
        let path = attr.path();
        path.is_ident("test")
            || path
                .segments
                .last()
                .is_some_and(|seg| seg.ident == "test" && path.segments.len() > 1)
    })
}

fn is_unit_return(output: &ReturnType) -> bool {
    match output {
        ReturnType::Default => true,
        ReturnType::Type(_, ty) => {
            matches!(unwrap_type_parens(ty), Type::Tuple(tuple) if tuple.elems.is_empty())
        }
    }
}

pub(crate) fn expand_async_test(attr: TokenStream, item: TokenStream) -> syn::Result<TokenStream> {
    let args: AsyncTestArgs = syn::parse2(attr)?;
    let item_fn: ItemFn = syn::parse2(item)?;

    if item_fn.sig.asyncness.is_none() {
        return Err(syn::Error::new(
            item_fn.sig.fn_token.span(),
            "`#[async_test]` requires an `async fn`",
        ));
    }
    if let Some(constness) = &item_fn.sig.constness {
        return Err(syn::Error::new(
            constness.span(),
            "`#[async_test]` cannot be used on a `const fn`",
        ));
    }
    if let Some(unsafety) = &item_fn.sig.unsafety {
        return Err(syn::Error::new(
            unsafety.span(),
            "`#[async_test]` cannot be used on an `unsafe fn`",
        ));
    }
    if let Some(abi) = &item_fn.sig.abi {
        return Err(syn::Error::new(
            abi.span(),
            "`#[async_test]` functions cannot specify an `extern` ABI",
        ));
    }
    if !item_fn.sig.generics.params.is_empty() {
        return Err(syn::Error::new(
            item_fn.sig.generics.span(),
            "`#[async_test]` functions cannot be generic",
        ));
    }
    if !item_fn.sig.inputs.is_empty() {
        return Err(syn::Error::new(
            item_fn.sig.inputs.span(),
            "`#[async_test]` functions cannot take parameters",
        ));
    }

    let crate_path = match &args.crate_path {
        Some(path) => quote! { #path },
        None => quote! { ::mires },
    };
    let test_attr = (!has_test_attr(&item_fn.attrs)).then(|| quote! { #[test] });
    let attrs = &item_fn.attrs;
    let vis = &item_fn.vis;
    let ident = &item_fn.sig.ident;
    let output = &item_fn.sig.output;
    let block = &item_fn.block;
    let runner_call = if is_unit_return(output) {
        quote! { #crate_path::run_async_test(__mires_async_test_body()); }
    } else {
        quote! { #crate_path::run_async_test_result(__mires_async_test_body()); }
    };

    Ok(quote! {
        #test_attr
        #(#attrs)*
        #vis fn #ident() {
            async fn __mires_async_test_body() #output #block
            #runner_call
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn expand_ok(attr: TokenStream, item: TokenStream) -> String {
        expand_async_test(attr, item)
            .expect("expected valid #[async_test]")
            .to_string()
    }

    #[test]
    fn expands_unit_async_test_and_forwards_attributes() {
        let out = expand_ok(
            quote! {},
            quote! {
                #[should_panic(expected = "boom")]
                #[ignore = "needs server"]
                async fn fetches_data() {
                    let v = some_promise().await;
                    assert_eq!(v, 42);
                }
            },
        );
        assert!(out.contains("# [test]"), "{out}");
        assert!(
            out.contains(r#"# [should_panic (expected = "boom")]"#),
            "{out}"
        );
        assert!(out.contains(r#"# [ignore = "needs server"]"#), "{out}");
        assert!(out.contains("fn fetches_data ()"), "{out}");
        assert!(out.contains("async fn __mires_async_test_body ()"), "{out}");
        assert!(
            out.contains(":: mires :: run_async_test (__mires_async_test_body ())"),
            "{out}"
        );
    }

    #[test]
    fn expands_result_async_test_and_supports_custom_crate_path() {
        let out = expand_ok(
            quote! { crate = my_mires },
            quote! {
                pub async fn returns_result() -> Result<(), JsError> {
                    Ok(())
                }
            },
        );
        assert!(out.contains("# [test]"), "{out}");
        assert!(out.contains("pub fn returns_result ()"), "{out}");
        assert!(
            out.contains("async fn __mires_async_test_body () -> Result < () , JsError >"),
            "{out}"
        );
        assert!(
            out.contains("my_mires :: run_async_test_result (__mires_async_test_body ())"),
            "{out}"
        );
    }

    #[test]
    fn deduplicates_existing_test_attribute_and_treats_explicit_unit_return_as_unit() {
        let out = expand_ok(
            quote! {},
            quote! {
                #[test]
                async fn explicit_unit() -> () {}
            },
        );
        assert_eq!(out.matches("# [test]").count(), 1, "{out}");
        assert!(
            out.contains(":: mires :: run_async_test (__mires_async_test_body ())"),
            "{out}"
        );
    }

    #[test]
    fn rejects_invalid_async_test_signatures() {
        assert!(expand_async_test(quote! {}, quote! { fn not_async() {} }).is_err());
        assert!(expand_async_test(quote! {}, quote! { async fn with_arg(x: i32) {} }).is_err());
        assert!(expand_async_test(quote! {}, quote! { async fn generic<T>() {} }).is_err());
        assert!(expand_async_test(quote! {}, quote! { unsafe async fn is_unsafe() {} }).is_err());
        assert!(expand_async_test(quote! { unknown = 1 }, quote! { async fn ok() {} }).is_err());
    }
}
