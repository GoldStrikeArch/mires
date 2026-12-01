//! `#[js_opaque]` expansion for framework-extensible opaque host handle wrappers.

use mires_marker_abi::export::OPAQUE_TS_CONST_NAME;
use proc_macro2::{Span, TokenStream};
use quote::quote;
use syn::{
    parse::{Parse, ParseStream},
    punctuated::Punctuated,
    spanned::Spanned,
    Attribute, Fields, Ident, Item, LitStr, Path, PathArguments, Token, Type, TypePath,
};

use crate::export::{rt_support_path, unwrap_type_group};

/// Arguments parsed from `#[js_opaque(..)]`.
struct OpaqueAttr {
    ts: Option<String>,
    extends: Vec<TypePath>,
    crate_path: Option<Path>,
}

/// One entry inside `#[js_opaque(..)]`.
enum OpaqueEntry {
    Ts(Span, String),
    Extends(Vec<TypePath>),
    Crate(Span, Path),
}

/// Parses a single base type path inside `extends = <TypePath>` or `extends(<TypePath>, ..)`.
fn parse_extends_base(input: ParseStream<'_>, fallback_span: Span) -> syn::Result<TypePath> {
    if input.is_empty() || input.peek(Token![,]) {
        return Err(syn::Error::new(
            fallback_span,
            "expected a Rust type path in `extends`, e.g. `#[js_opaque(extends = Element)]`",
        ));
    }
    if input.peek(LitStr) {
        let lit: LitStr = input.parse()?;
        return Err(syn::Error::new(
            lit.span(),
            "`extends` expects a Rust type path, not a string literal, \
             e.g. `#[js_opaque(extends = Element)]`",
        ));
    }
    let base: TypePath = input.parse()?;
    Ok(base)
}

impl Parse for OpaqueEntry {
    fn parse(input: ParseStream<'_>) -> syn::Result<Self> {
        if input.peek(Token![crate]) {
            let kw = input.parse::<Token![crate]>()?;
            if !input.peek(Token![=]) {
                return Err(syn::Error::new(
                    kw.span(),
                    "`crate` in `#[js_opaque(..)]` requires a crate path, \
                     e.g. `#[js_opaque(crate = mires_js)]`",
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
                        "`ts` in `#[js_opaque(..)]` requires a TypeScript type string, \
                         e.g. `#[js_opaque(ts = \"JSX.Element\")]`",
                    ));
                }
                input.parse::<Token![=]>()?;
                let lit: LitStr = input.parse()?;
                Ok(Self::Ts(lit.span(), lit.value()))
            }
            "extends" => {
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
                    Ok(Self::Extends(vec![base]))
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
                            "`extends(..)` in `#[js_opaque(..)]` requires at least one base type, \
                             e.g. `#[js_opaque(extends(Element, Node))]`",
                        ));
                    }
                    Ok(Self::Extends(bases))
                } else {
                    Err(syn::Error::new(
                        key.span(),
                        "`extends` in `#[js_opaque(..)]` requires a base type or parenthesized \
                         list, e.g. `#[js_opaque(extends = Element)]` or \
                         `#[js_opaque(extends(Element, Node))]`",
                    ))
                }
            }
            other => Err(syn::Error::new(
                key.span(),
                format!(
                    "unknown `#[js_opaque]` argument `{other}`; expected `ts = \"..\"`, \
                     `extends = <Type>`, `extends(<Type>, ..)`, or `crate = <path>`"
                ),
            )),
        }
    }
}

impl Parse for OpaqueAttr {
    fn parse(input: ParseStream<'_>) -> syn::Result<Self> {
        let mut ts = None;
        let mut extends = Vec::new();
        let mut seen_extends = Vec::<String>::new();
        let mut crate_path = None;

        for entry in Punctuated::<OpaqueEntry, Token![,]>::parse_terminated(input)? {
            match entry {
                OpaqueEntry::Ts(span, value) => {
                    if ts.is_some() {
                        return Err(syn::Error::new(
                            span,
                            "duplicate `ts` in `#[js_opaque(..)]`",
                        ));
                    }
                    if value.trim().is_empty() {
                        return Err(syn::Error::new(
                            span,
                            "`ts` in `#[js_opaque(ts = \"..\")]` must not be empty; omit `ts` \
                             for a distinct branded opaque type",
                        ));
                    }
                    ts = Some(value);
                }
                OpaqueEntry::Extends(bases) => {
                    for base in bases {
                        let key = quote!(#base).to_string();
                        if seen_extends.contains(&key) {
                            return Err(syn::Error::new(
                                base.span(),
                                "duplicate base type in `extends` of `#[js_opaque(..)]`",
                            ));
                        }
                        seen_extends.push(key);
                        extends.push(base);
                    }
                }
                OpaqueEntry::Crate(span, path) => {
                    if crate_path.is_some() {
                        return Err(syn::Error::new(
                            span,
                            "duplicate `crate` in `#[js_opaque(..)]`",
                        ));
                    }
                    crate_path = Some(path);
                }
            }
        }

        Ok(Self {
            ts,
            extends,
            crate_path,
        })
    }
}

/// Whether `ty` syntactically names `HostHandle` (possibly qualified, with no type arguments).
fn is_host_handle_type(ty: &Type) -> bool {
    let Type::Path(type_path) = unwrap_type_group(ty) else {
        return false;
    };
    if type_path.qself.is_some() {
        return false;
    }
    type_path.path.segments.last().is_some_and(|seg| {
        seg.ident == "HostHandle" && matches!(seg.arguments, PathArguments::None)
    })
}

/// Whether `ty` syntactically names `PhantomData<..>` (possibly qualified).
fn is_phantom_data_type(ty: &Type) -> bool {
    let Type::Path(type_path) = unwrap_type_group(ty) else {
        return false;
    };
    if type_path.qself.is_some() {
        return false;
    }
    type_path
        .path
        .segments
        .last()
        .is_some_and(|seg| seg.ident == "PhantomData")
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
                    "`#[js_opaque]` requires `#[repr(transparent)]` and conflicts with existing \
                     `#[repr(..)]`",
                ))
            }
        })?;
    }
    Ok(has_transparent)
}

/// Emits zero-cost safe `From<Self> for Base` upcast impls for each `extends` base type.
fn emit_extends_impls(
    ident: &Ident,
    generics: &syn::Generics,
    extends: &[TypePath],
) -> syn::Result<Vec<TokenStream>> {
    let (impl_generics, ty_generics, where_clause) = generics.split_for_impl();
    let mut impls = Vec::with_capacity(extends.len());
    for base in extends {
        if base.qself.is_none() && base.path.is_ident(ident) {
            return Err(syn::Error::new(
                base.span(),
                format!("`#[js_opaque]` type `{ident}` cannot extend itself"),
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
                fn from(value: #ident #ty_generics) -> Self {
                    #from_call
                }
            }
        });
    }
    Ok(impls)
}

/// Entry point for `#[js_opaque]`.
pub(crate) fn expand_opaque(attr: TokenStream, item: TokenStream) -> syn::Result<TokenStream> {
    let args: OpaqueAttr = syn::parse2(attr)?;
    let parsed: Item = syn::parse2(item)?;
    let Item::Struct(item_struct) = parsed else {
        return Err(syn::Error::new(
            parsed.span(),
            "`#[js_opaque]` can only be applied to tuple structs wrapping `HostHandle`",
        ));
    };

    let Fields::Unnamed(fields) = &item_struct.fields else {
        return Err(syn::Error::new(
            item_struct.fields.span(),
            "`#[js_opaque]` requires a tuple struct whose first field is `HostHandle`, \
             e.g. `pub struct Node(HostHandle);`",
        ));
    };
    let Some(first_field) = fields.unnamed.first() else {
        return Err(syn::Error::new(
            fields.span(),
            "`#[js_opaque]` requires a tuple struct whose first field is `HostHandle`, \
             e.g. `pub struct Node(HostHandle);`",
        ));
    };
    if !is_host_handle_type(&first_field.ty) {
        return Err(syn::Error::new(
            first_field.ty.span(),
            "`#[js_opaque]` requires the first field to be `HostHandle`",
        ));
    }

    let has_transparent = check_existing_repr(&item_struct.attrs)?;
    let repr_attr = if has_transparent {
        quote! {}
    } else {
        quote! { #[repr(transparent)] }
    };

    let trailing_count = fields.unnamed.len() - 1;
    let all_trailing_phantom = fields
        .unnamed
        .iter()
        .skip(1)
        .all(|field| is_phantom_data_type(&field.ty));

    let rt = rt_support_path(args.crate_path.as_ref());
    let ident = &item_struct.ident;
    let (impl_generics, ty_generics, where_clause) = item_struct.generics.split_for_impl();
    let ts_const_ident = Ident::new(OPAQUE_TS_CONST_NAME, Span::call_site());
    let ts_literal = args.ts.as_deref().unwrap_or("");

    let (from_value_unchecked, host_value_impl) = if all_trailing_phantom {
        let phantom_inits = (0..trailing_count).map(|_| quote! { ::core::marker::PhantomData });
        let mut hv_where = item_struct
            .generics
            .where_clause
            .clone()
            .unwrap_or_else(|| syn::parse_quote!(where));
        hv_where
            .predicates
            .push(syn::parse_quote!(Self: ::core::marker::Copy));
        (
            quote! {
                /// Wraps a [`JsValue`] as this opaque host handle without runtime type checks.
                #[must_use]
                pub fn from_value_unchecked(value: #rt::JsValue) -> Self {
                    Self(#rt::HostHandle::from_value(value) #(, #phantom_inits)*)
                }
            },
            quote! {
                impl #impl_generics #rt::HostSealed for #ident #ty_generics #hv_where {}
                impl #impl_generics #rt::HostValue for #ident #ty_generics #hv_where {
                    fn accepts(_value: #rt::JsValue) -> bool {
                        true
                    }
                }
            },
        )
    } else {
        (quote! {}, quote! {})
    };

    let extends_impls = emit_extends_impls(ident, &item_struct.generics, &args.extends)?;

    Ok(quote! {
        #repr_attr
        #item_struct

        impl #impl_generics #ident #ty_generics #where_clause {
            #[doc(hidden)]
            pub const #ts_const_ident: &'static str = #ts_literal;

            /// Erases this opaque host handle to a [`JsValue`].
            #[must_use]
            pub fn as_value(self) -> #rt::JsValue {
                self.0.as_value()
            }

            #from_value_unchecked
        }

        impl #impl_generics ::core::convert::From<#ident #ty_generics> for #rt::JsValue #where_clause {
            fn from(value: #ident #ty_generics) -> Self {
                value.as_value()
            }
        }

        #(#extends_impls)*

        #host_value_impl
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn expand_str(attr: &str, item: &str) -> Result<String, String> {
        let attr_ts: TokenStream = attr.parse().expect("attr tokens parse");
        let item_ts: TokenStream = item.parse().expect("item tokens parse");
        expand_opaque(attr_ts, item_ts)
            .map(|tokens| tokens.to_string())
            .map_err(|err| err.to_string())
    }

    #[test]
    fn bare_js_opaque_adds_repr_transparent_and_empty_ts_const() {
        let expanded = expand_str("", "pub struct Node(HostHandle);").unwrap();
        assert!(expanded.contains("# [repr (transparent)]"), "{expanded}");
        assert!(
            expanded.contains(r#"pub const __MIRES_TS_TYPE : & 'static str = "" ;"#),
            "{expanded}"
        );
        assert!(
            expanded.contains("pub fn as_value (self) -> :: mires :: __export :: JsValue"),
            "{expanded}"
        );
        assert!(
            expanded.contains(
                "pub fn from_value_unchecked (value : :: mires :: __export :: JsValue) -> Self"
            ),
            "{expanded}"
        );
        assert!(
            expanded.contains("Self (:: mires :: __export :: HostHandle :: from_value (value))"),
            "{expanded}"
        );
        assert!(
            expanded.contains(
                ":: core :: convert :: From < Node > for :: mires :: __export :: JsValue"
            ),
            "{expanded}"
        );
    }

    #[test]
    fn js_opaque_with_ts_generics_phantom_and_crate_override() {
        let expanded = expand_str(
            r#"ts = "Signal<T>", crate = mires_js"#,
            "#[repr(transparent)] #[derive(Clone, Copy)] pub struct Signal<T>(mires_js::HostHandle, PhantomData<T>) where T: 'static;",
        )
        .unwrap();
        // Existing #[repr(transparent)] must not be duplicated.
        assert_eq!(
            expanded.matches("repr (transparent)").count(),
            1,
            "{expanded}"
        );
        assert!(
            expanded.contains(r#"pub const __MIRES_TS_TYPE : & 'static str = "Signal<T>" ;"#),
            "{expanded}"
        );
        assert!(
            expanded.contains("impl < T > Signal < T > where T : 'static"),
            "{expanded}"
        );
        assert!(
            expanded.contains("mires_js :: __export :: HostHandle :: from_value (value) , :: core :: marker :: PhantomData"),
            "{expanded}"
        );
        assert!(
            expanded.contains(
                "impl < T > :: core :: convert :: From < Signal < T > > for mires_js :: __export :: JsValue where T : 'static"
            ),
            "{expanded}"
        );
    }

    #[test]
    fn js_opaque_omits_from_value_unchecked_for_custom_trailing_zst() {
        let expanded = expand_str(
            r#"ts = "Element""#,
            "pub struct Element(HostHandle, CustomMarker);",
        )
        .unwrap();
        assert!(expanded.contains("pub fn as_value"), "{expanded}");
        assert!(!expanded.contains("from_value_unchecked"), "{expanded}");
        assert!(expanded.contains("From < Element >"), "{expanded}");
    }

    #[test]
    fn js_opaque_extends_single_and_multiple_bases() {
        let single = expand_str(
            r#"ts = "HTMLInputElement", extends = Element"#,
            "pub struct HtmlInputElement(HostHandle);",
        )
        .unwrap();
        syn::parse_file(&single).expect("single extends expansion parses as valid Rust");
        assert!(!single.contains("unsafe"), "{single}");
        assert!(
            single.contains(r#"pub const __MIRES_TS_TYPE : & 'static str = "HTMLInputElement" ;"#),
            "{single}"
        );
        assert!(
            single.contains(
                "impl :: core :: convert :: From < HtmlInputElement > for Element { fn from (value : HtmlInputElement) -> Self { Element :: from_value_unchecked (value . as_value ()) } }"
            ),
            "{single}"
        );

        let multi = expand_str(
            r#"ts = "HTMLInputElement", extends(Element, crate::dom::Node,)"#,
            "pub struct HtmlInputElement(HostHandle);",
        )
        .unwrap();
        syn::parse_file(&multi).expect("multi extends expansion parses as valid Rust");
        assert!(!multi.contains("unsafe"), "{multi}");
        assert!(
            multi.contains(
                "impl :: core :: convert :: From < HtmlInputElement > for Element { fn from (value : HtmlInputElement) -> Self { Element :: from_value_unchecked (value . as_value ()) } }"
            ),
            "{multi}"
        );
        assert!(
            multi.contains(
                "impl :: core :: convert :: From < HtmlInputElement > for crate :: dom :: Node { fn from (value : HtmlInputElement) -> Self { crate :: dom :: Node :: from_value_unchecked (value . as_value ()) } }"
            ),
            "{multi}"
        );

        let repeated = expand_str(
            "extends = Element, extends = Node",
            "pub struct HtmlInputElement(HostHandle);",
        )
        .unwrap();
        syn::parse_file(&repeated).expect("repeated extends expansion parses as valid Rust");
        assert!(
            repeated.contains("From < HtmlInputElement > for Element"),
            "{repeated}"
        );
        assert!(
            repeated.contains("From < HtmlInputElement > for Node"),
            "{repeated}"
        );
    }

    #[test]
    fn js_opaque_extends_generic_base_uses_angle_bracket_path() {
        let expanded = expand_str(
            r#"ts = "WritableSignal<T>", extends = ReadSignal<T>, crate = mires_js"#,
            "pub struct WritableSignal<T>(mires_js::HostHandle, PhantomData<T>) where T: 'static;",
        )
        .unwrap();
        syn::parse_file(&expanded).expect("generic extends expansion parses as valid Rust");
        assert!(!expanded.contains("unsafe"), "{expanded}");
        assert!(
            expanded.contains(
                "impl < T > :: core :: convert :: From < WritableSignal < T > > for ReadSignal < T > where T : 'static { fn from (value : WritableSignal < T >) -> Self { < ReadSignal < T > > :: from_value_unchecked (value . as_value ()) } }"
            ),
            "{expanded}"
        );
    }

    #[test]
    fn js_opaque_rejects_invalid_items_and_arguments() {
        for (attr, item, expected) in [
            ("", "pub fn foo() {}", "only be applied to tuple structs"),
            (
                "",
                "pub enum Kind { A }",
                "only be applied to tuple structs",
            ),
            (
                "",
                "pub struct Named { h: HostHandle }",
                "requires a tuple struct",
            ),
            ("", "pub struct Unit;", "requires a tuple struct"),
            ("", "pub struct Empty();", "requires a tuple struct"),
            (
                "",
                "pub struct Raw(u32);",
                "requires the first field to be `HostHandle`",
            ),
            (
                "",
                "#[repr(C)] pub struct BadRepr(HostHandle);",
                "conflicts with existing `#[repr(..)]`",
            ),
            (
                r#"ts = """#,
                "pub struct Node(HostHandle);",
                "must not be empty",
            ),
            (
                r#"ts = "   ""#,
                "pub struct Node(HostHandle);",
                "must not be empty",
            ),
            (
                "ts",
                "pub struct Node(HostHandle);",
                "requires a TypeScript type",
            ),
            (
                r#"ts = "A", ts = "B""#,
                "pub struct Node(HostHandle);",
                "duplicate `ts`",
            ),
            (
                "crate = a, crate = b",
                "pub struct Node(HostHandle);",
                "duplicate `crate`",
            ),
            (
                "extends",
                "pub struct HtmlInputElement(HostHandle);",
                "requires a base type or parenthesized list",
            ),
            (
                "extends =",
                "pub struct HtmlInputElement(HostHandle);",
                "expected a Rust type path",
            ),
            (
                r#"extends = "Element""#,
                "pub struct HtmlInputElement(HostHandle);",
                "not a string literal",
            ),
            (
                "extends = (Element, Node)",
                "pub struct HtmlInputElement(HostHandle);",
                "without `=` for multiple base types",
            ),
            (
                "extends()",
                "pub struct HtmlInputElement(HostHandle);",
                "requires at least one base type",
            ),
            (
                "extends(,)",
                "pub struct HtmlInputElement(HostHandle);",
                "expected a Rust type path",
            ),
            (
                r#"extends(Element, "Node")"#,
                "pub struct HtmlInputElement(HostHandle);",
                "not a string literal",
            ),
            (
                "extends(Element Node)",
                "pub struct HtmlInputElement(HostHandle);",
                "expected `,`",
            ),
            (
                "extends(Element, Element)",
                "pub struct HtmlInputElement(HostHandle);",
                "duplicate base type",
            ),
            (
                "extends = Element, extends = Element",
                "pub struct HtmlInputElement(HostHandle);",
                "duplicate base type",
            ),
            (
                "extends = Node",
                "pub struct Node(HostHandle);",
                "cannot extend itself",
            ),
            (
                "extends[Element]",
                "pub struct HtmlInputElement(HostHandle);",
                "requires a base type or parenthesized list",
            ),
            (
                "extends = &Element",
                "pub struct HtmlInputElement(HostHandle);",
                "expected identifier",
            ),
            (
                "extends = Fn(i32) -> i32",
                "pub struct HtmlInputElement(HostHandle);",
                "expected `,`",
            ),
            (
                "foo = \"bar\"",
                "pub struct Node(HostHandle);",
                "unknown `#[js_opaque]` argument `foo`",
            ),
        ] {
            let err = expand_str(attr, item).unwrap_err();
            assert!(
                err.contains(expected),
                "expected `{expected}` for `#[js_opaque({attr})] {item}`, got `{err}`"
            );
        }
    }
}
