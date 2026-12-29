//! `#[js_opaque]` expansion for framework-extensible opaque host handle wrappers.

use mires_marker_abi::export::{OPAQUE_TS_CONST_NAME, OPAQUE_TS_IMPORT_CONST_NAME};
use proc_macro2::{Span, TokenStream};
use quote::quote;
use syn::{
    parse::{Parse, ParseStream},
    punctuated::Punctuated,
    spanned::Spanned,
    Fields, Ident, Item, Path, PathArguments, Token, Type, TypePath,
};

use crate::attr_common::{
    check_existing_repr, emit_extends_impls, extract_cfg_attrs, parse_extends_arg, parse_ts_attr,
    parse_ts_import_attr, push_extends_bases, rt_support_path, set_once, try_parse_crate_attr,
    unwrap_type_group, validate_and_set_ts, validate_ts_import, ExtendsAttrSyntax,
    ExtendsFromStyle, OpaqueTsSpec, TsEmptyPolicy,
};

const OPAQUE_EXTENDS_SYNTAX: ExtendsAttrSyntax = ExtendsAttrSyntax {
    attr_name: "js_opaque",
    example_single: "Element",
    example_multi: "Element, Node",
};

/// Arguments parsed from `#[js_opaque(..)]`.
struct OpaqueAttr {
    ts: OpaqueTsSpec,
    extends: Vec<TypePath>,
    crate_path: Option<Path>,
}

/// One entry inside `#[js_opaque(..)]`.
enum OpaqueEntry {
    Ts(Span, String),
    TsImport(Span, String),
    Extends(Vec<TypePath>),
    Crate(Span, Path),
}

impl Parse for OpaqueEntry {
    fn parse(input: ParseStream<'_>) -> syn::Result<Self> {
        if let Some((span, path)) = try_parse_crate_attr(input, "js_opaque")? {
            return Ok(Self::Crate(span, path));
        }

        let key: Ident = input.parse()?;
        match key.to_string().as_str() {
            "ts" => {
                let (span, value) = parse_ts_attr(key.span(), input, "js_opaque", "JSX.Element")?;
                Ok(Self::Ts(span, value))
            }
            "ts_import" => {
                let (span, value) = parse_ts_import_attr(key.span(), input, "js_opaque")?;
                Ok(Self::TsImport(span, value))
            }
            "extends" => {
                parse_extends_arg(key.span(), input, OPAQUE_EXTENDS_SYNTAX).map(Self::Extends)
            }
            other => Err(syn::Error::new(
                key.span(),
                format!(
                    "unknown `#[js_opaque]` argument `{other}`; expected `ts = \"..\"`, \
                     `ts_import = \"..\"`, `extends = <Type>`, `extends(<Type>, ..)`, or `crate = <path>`"
                ),
            )),
        }
    }
}

impl Parse for OpaqueAttr {
    fn parse(input: ParseStream<'_>) -> syn::Result<Self> {
        let mut ts = None;
        let mut ts_import = None;
        let mut extends = Vec::new();
        let mut seen_extends = Vec::<String>::new();
        let mut crate_path = None;

        for entry in Punctuated::<OpaqueEntry, Token![,]>::parse_terminated(input)? {
            match entry {
                OpaqueEntry::Ts(span, value) => validate_and_set_ts(
                    &mut ts,
                    span,
                    value,
                    "js_opaque",
                    TsEmptyPolicy::RejectEmpty {
                        omit_hint: "omit `ts` for a distinct branded opaque type",
                    },
                )?,
                OpaqueEntry::TsImport(span, value) => {
                    let validated = validate_ts_import(span, value, "js_opaque")?;
                    set_once(
                        &mut ts_import,
                        span,
                        (span, validated),
                        "ts_import",
                        "js_opaque",
                    )?;
                }
                OpaqueEntry::Extends(bases) => {
                    push_extends_bases(&mut extends, &mut seen_extends, bases, "js_opaque")?;
                }
                OpaqueEntry::Crate(span, path) => {
                    set_once(&mut crate_path, span, path, "crate", "js_opaque")?;
                }
            }
        }

        let ts = OpaqueTsSpec::from_raw(
            ts,
            ts_import,
            "`#[js_opaque(ts_import = \"..\")]` requires `ts = \"..\"`",
        )?;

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

    let has_transparent = check_existing_repr(&item_struct.attrs, "#[js_opaque]")?;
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

    let cfg_attrs = extract_cfg_attrs(&item_struct.attrs);
    let rt = rt_support_path(args.crate_path.as_ref());
    let ident = &item_struct.ident;
    let (impl_generics, ty_generics, where_clause) = item_struct.generics.split_for_impl();
    let ts_const_ident = Ident::new(OPAQUE_TS_CONST_NAME, Span::call_site());
    let (ts_literal, ts_import_const) = match &args.ts {
        OpaqueTsSpec::Branded => ("", None),
        OpaqueTsSpec::Explicit { ts, ts_import } => (
            ts.as_str(),
            ts_import.as_ref().map(|imp| {
                let ts_import_const_ident =
                    Ident::new(OPAQUE_TS_IMPORT_CONST_NAME, Span::call_site());
                quote! {
                    #[doc(hidden)]
                    pub const #ts_import_const_ident: &'static str = #imp;
                }
            }),
        ),
    };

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
                #[inline(always)]
                #[must_use]
                pub fn from_value_unchecked(value: #rt::JsValue) -> Self {
                    Self(#rt::HostHandle::from_value(value) #(, #phantom_inits)*)
                }
            },
            quote! {
                #(#cfg_attrs)*
                impl #impl_generics #rt::HostSealed for #ident #ty_generics #hv_where {}
                #(#cfg_attrs)*
                impl #impl_generics #rt::HostValue for #ident #ty_generics #hv_where {
                    #[inline(always)]
                    fn accepts(_value: #rt::JsValue) -> bool {
                        true
                    }
                }
                #(#cfg_attrs)*
                impl #impl_generics #rt::JsInterfaceExt for #ident #ty_generics #hv_where {}
            },
        )
    } else {
        (quote! {}, quote! {})
    };

    let extends_impls = emit_extends_impls(
        ident,
        &item_struct.generics,
        &args.extends,
        "#[js_opaque]",
        ExtendsFromStyle::Plain,
        &cfg_attrs,
    )?;

    Ok(quote! {
        #repr_attr
        #item_struct

        #(#cfg_attrs)*
        impl #impl_generics #ident #ty_generics #where_clause {
            #[doc(hidden)]
            pub const #ts_const_ident: &'static str = #ts_literal;
            #ts_import_const

            /// Erases this opaque host handle to a [`JsValue`].
            #[inline(always)]
            #[must_use]
            pub fn as_value(self) -> #rt::JsValue {
                self.0.as_value()
            }

            #from_value_unchecked
        }

        #(#cfg_attrs)*
        impl #impl_generics ::core::convert::From<#ident #ty_generics> for #rt::JsValue #where_clause {
            #[inline(always)]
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
        assert!(
            expanded.contains("impl :: mires :: __export :: JsInterfaceExt for Node"),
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
    fn js_opaque_emits_ts_import_const() {
        let expanded = expand_str(
            r#"ts = "React.ReactElement", ts_import = "* as React from \"react\"""#,
            "pub struct Element(HostHandle);",
        )
        .unwrap();
        syn::parse_file(&expanded).expect("ts_import expansion parses as valid Rust");
        assert!(
            expanded
                .contains(r#"pub const __MIRES_TS_TYPE : & 'static str = "React.ReactElement" ;"#),
            "{expanded}"
        );
        assert!(
            expanded.contains(
                r#"pub const __MIRES_TS_IMPORT : & 'static str = "* as React from \"react\"" ;"#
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
            (
                r#"ts_import = "* as React from \"react\"""#,
                "pub struct Node(HostHandle);",
                "requires `ts = \"..\"`",
            ),
            (
                r#"ts = "React.ReactElement", ts_import = """#,
                "pub struct Node(HostHandle);",
                "must not be empty",
            ),
            (
                r#"ts = "React.ReactElement", ts_import = "import type * as React from \"react\"""#,
                "pub struct Node(HostHandle);",
                "clause after `import type`",
            ),
            (
                r#"ts = "React.ReactElement", ts_import = "* as React from \"react\";""#,
                "pub struct Node(HostHandle);",
                "without newlines or `;`",
            ),
            (
                r#"ts = "React.ReactElement", ts_import = "* as React""#,
                "pub struct Node(HostHandle);",
                "must contain ` from `",
            ),
            (
                r#"ts = "React.ReactElement", ts_import = "* as React from \"react\"", ts_import = "* as R from \"react\"""#,
                "pub struct Node(HostHandle);",
                "duplicate `ts_import`",
            ),
        ] {
            let err = expand_str(attr, item).unwrap_err();
            assert!(
                err.contains(expected),
                "expected `{expected}` for `#[js_opaque({attr})] {item}`, got `{err}`"
            );
        }
    }

    #[test]
    fn js_opaque_propagates_cfg_and_cfg_attr_to_every_generated_impl() {
        let expanded = expand_str(
            "extends = Base",
            r#"
            #[cfg(feature = "dom")]
            #[cfg_attr(feature = "extra", cfg(feature = "sub"), derive(Debug))]
            #[cfg_attr(feature = "only_derive", derive(Clone))]
            pub struct Widget(HostHandle);
            "#,
        )
        .unwrap();
        let file = syn::parse_file(&expanded).expect("parses as valid Rust");
        // Struct + inherent impl + From<JsValue> + From<Base> + HostSealed + HostValue
        // + JsInterfaceExt = 7 items.
        assert_eq!(file.items.len(), 7, "{expanded}");
        for item in &file.items[1..] {
            let syn::Item::Impl(item_impl) = item else {
                panic!("expected impl item: {expanded}");
            };
            let rendered: Vec<String> = item_impl
                .attrs
                .iter()
                .map(|a| quote!(#a).to_string())
                .collect();
            assert_eq!(
                rendered,
                vec![
                    r#"# [cfg (feature = "dom")]"#,
                    r#"# [cfg_attr (feature = "extra" , cfg (feature = "sub"))]"#,
                ],
                "every generated impl must mirror cfg gates without leaking derive: {expanded}"
            );
        }
    }
}
