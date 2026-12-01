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
    Attribute, Field, Fields, GenericArgument, Ident, Item, LitStr, Path, PathArguments, Token,
    Type, Visibility,
};

use crate::export::{rt_support_path, unwrap_type_group};
use crate::is_js_ident;

/// Arguments parsed from `#[js_interface(..)]`.
struct InterfaceAttr {
    ts: Option<String>,
    rename_all: Option<RenameRule>,
    mutable: bool,
    crate_path: Option<Path>,
}

/// One entry inside `#[js_interface(..)]`.
enum InterfaceEntry {
    Ts(Span, String),
    RenameAll(Span, String),
    Mutable(Span),
    Crate(Span, Path),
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
            other => Err(syn::Error::new(
                key.span(),
                format!(
                    "unknown `#[js_interface]` argument `{other}`; expected `ts = \"..\"`, \
                     `rename_all = \"..\"`, `mutable`, or `crate = <path>`"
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

/// Normalized field description for code generation and TypeScript synthesis.
struct InterfaceField {
    vis: Visibility,
    ident: Ident,
    raw_name: String,
    ty: Type,
    option_inner: Option<Type>,
    js_key: String,
    mutable: bool,
    docs: Vec<Attribute>,
}

fn parse_fields(
    named: &syn::FieldsNamed,
    args: &InterfaceAttr,
) -> syn::Result<Vec<InterfaceField>> {
    let mut parsed = Vec::with_capacity(named.named.len());
    let mut seen_keys = BTreeSet::new();

    for field in &named.named {
        let item = parse_one_field(field, args)?;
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

fn parse_one_field(field: &Field, args: &InterfaceAttr) -> syn::Result<InterfaceField> {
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

/// Formats a TypeScript array type, parenthesizing unions and function types.
fn ts_array_type(inner: String) -> String {
    if inner.contains(" | ") || inner.contains(" => ") {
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

/// Synthesizes a TypeScript type spelling for a Rust field type without requiring `TyCtxt`.
fn rust_type_to_ts(ty: &Type) -> String {
    match unwrap_type(ty) {
        Type::Never(_) => "never".to_owned(),
        Type::Tuple(tuple) if tuple.elems.is_empty() => "undefined".to_owned(),
        Type::Tuple(tuple) => {
            let elems: Vec<String> = tuple.elems.iter().map(rust_type_to_ts).collect();
            format!("[{}]", elems.join(", "))
        }
        Type::Reference(reference) => {
            if reference.mutability.is_none() {
                match unwrap_type(&reference.elem) {
                    Type::Path(p) if p.qself.is_none() && p.path.is_ident("str") => {
                        return "string".to_owned();
                    }
                    Type::Slice(slice) => return ts_array_type(rust_type_to_ts(&slice.elem)),
                    _ => {}
                }
            }
            "unknown".to_owned()
        }
        Type::Slice(slice) => ts_array_type(rust_type_to_ts(&slice.elem)),
        Type::Array(array) => ts_array_type(rust_type_to_ts(&array.elem)),
        Type::Path(type_path) if type_path.qself.is_none() => {
            let Some(last) = type_path.path.segments.last() else {
                return "unknown".to_owned();
            };
            let type_args = angle_type_args(&last.arguments);
            match last.ident.to_string().as_str() {
                "bool" => "boolean".to_owned(),
                "i8" | "i16" | "i32" | "isize" | "u8" | "u16" | "u32" | "usize" | "f32" | "f64"
                | "char" => "number".to_owned(),
                "i64" | "i128" | "u64" | "u128" => "bigint".to_owned(),
                "JsString" | "String" | "str" => "string".to_owned(),
                "JsUint8Array" => "Uint8Array".to_owned(),
                "JsValue" | "HostHandle" => "unknown".to_owned(),
                "JsObject" => "Record<string, unknown>".to_owned(),
                "JsArray" | "Vec" => {
                    let elem = type_args
                        .first()
                        .map(|t| rust_type_to_ts(t))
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
                            format!("Promise<{}>", rust_type_to_ts(resolved))
                        }
                    }
                    None => "Promise<unknown>".to_owned(),
                },
                "Option" => {
                    let inner = type_args
                        .first()
                        .map(|t| rust_type_to_ts(t))
                        .unwrap_or_else(|| "unknown".to_owned());
                    if inner.contains(" => ") {
                        format!("({inner}) | undefined")
                    } else {
                        format!("{inner} | undefined")
                    }
                }
                "JsFn" => {
                    let params = match type_args.first() {
                        Some(args_ty) => match unwrap_type(args_ty) {
                            Type::Tuple(tuple) => tuple
                                .elems
                                .iter()
                                .enumerate()
                                .map(|(idx, elem)| format!("arg{idx}: {}", rust_type_to_ts(elem)))
                                .collect::<Vec<_>>()
                                .join(", "),
                            other => format!("arg0: {}", rust_type_to_ts(other)),
                        },
                        None => String::new(),
                    };
                    let ret = match type_args.get(1) {
                        Some(ret_ty) if is_unit_type(ret_ty) => "void".to_owned(),
                        Some(ret_ty) => rust_type_to_ts(ret_ty),
                        None => "void".to_owned(),
                    };
                    format!("({params}) => {ret}")
                }
                _ => "unknown".to_owned(),
            }
        }
        _ => "unknown".to_owned(),
    }
}

/// Synthesizes an inline TypeScript object interface type string from the parsed fields.
fn synthesize_ts_interface(fields: &[InterfaceField]) -> String {
    if fields.is_empty() {
        return "{}".to_owned();
    }
    let members: Vec<String> = fields
        .iter()
        .map(|field| {
            let prefix = if field.mutable { "" } else { "readonly " };
            let key = format_ts_prop_key(&field.js_key);
            if let Some(inner) = &field.option_inner {
                format!("{prefix}{key}?: {}", rust_type_to_ts(inner))
            } else {
                format!("{prefix}{key}: {}", rust_type_to_ts(&field.ty))
            }
        })
        .collect();
    format!("{{ {} }}", members.join("; "))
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
fn emit_field_getter(struct_ident: &Ident, field: &InterfaceField) -> TokenStream {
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
                fn __mires_get(obj: #struct_ident) -> #field_ty {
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
                fn __mires_get(obj: #struct_ident, key: &str) -> #field_ty {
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
    field: &InterfaceField,
    rt: &TokenStream,
) -> TokenStream {
    let field_vis = &field.vis;
    let setter_ident = format_ident!("set_{}", field.raw_name);
    let field_ty = &field.ty;
    let js_key = &field.js_key;
    let is_option = field.option_inner.is_some();
    let unreachable_msg = format!(
        "mires JS interface property setter '{struct_ident}.{js_key}' is only available on the \
         mires JS target"
    );

    let (marker_val_ty, arg_prep) = if is_option {
        (
            quote! { #rt::JsValue },
            quote! {
                let __mires_val = match value {
                    ::core::option::Option::Some(v) => #rt::JsValue::erase(v),
                    ::core::option::Option::None => #rt::JsValue::undefined(),
                };
            },
        )
    } else {
        (quote! { #field_ty }, quote! { let __mires_val = value; })
    };

    if is_js_ident(js_key) {
        let section = encode_property_descriptor(Shape::Set, ReturnKind::Plain, js_key.clone());
        quote! {
            #[allow(unexpected_cfgs, reason = "mires target cfg is supplied by cargo-mires")]
            #field_vis fn #setter_ident(&self, value: #field_ty) {
                #[cfg_attr(mires, unsafe(link_section = #section))]
                #[inline(never)]
                #[allow(
                    unused_variables,
                    reason = "marker body is a placeholder lowered by rustc_codegen_js"
                )]
                fn __mires_set(obj: #struct_ident, val: #marker_val_ty) {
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
            #field_vis fn #setter_ident(&self, value: #field_ty) {
                #[cfg_attr(mires, unsafe(link_section = #section))]
                #[inline(never)]
                #[allow(
                    unused_variables,
                    reason = "marker body is a placeholder lowered by rustc_codegen_js"
                )]
                fn __mires_set(obj: #struct_ident, key: &str, val: #marker_val_ty) {
                    ::core::unreachable!(#unreachable_msg)
                }
                #arg_prep
                __mires_set(*self, #js_key, __mires_val);
            }
        }
    }
}

/// Emits the typed, getter-capable `<StructName>Builder` type and impls.
fn emit_builder(
    struct_ident: &Ident,
    builder_ident: &Ident,
    vis: &Visibility,
    fields: &[InterfaceField],
    rt: &TokenStream,
) -> TokenStream {
    let mut methods = Vec::with_capacity(fields.len() * 2);
    for field in fields {
        let field_vis = &field.vis;
        let field_ident = &field.ident;
        let getter_ident = format_ident!("{}_getter", field.raw_name);
        let field_ty = &field.ty;
        let js_key = &field.js_key;

        if field.option_inner.is_some() {
            methods.push(quote! {
                #[must_use]
                #field_vis fn #field_ident(self, value: #field_ty) -> Self {
                    let __mires_val = match value {
                        ::core::option::Option::Some(v) => #rt::JsValue::erase(v),
                        ::core::option::Option::None => #rt::JsValue::undefined(),
                    };
                    let _ = self.obj.set(#js_key, __mires_val);
                    self
                }

                #[must_use]
                #field_vis fn #getter_ident<__MiresF: ::core::ops::Fn() -> #field_ty + 'static>(
                    self,
                    getter: __MiresF,
                ) -> Self {
                    self.obj.define_getter(#js_key, move || match getter() {
                        ::core::option::Option::Some(v) => #rt::JsValue::erase(v),
                        ::core::option::Option::None => #rt::JsValue::undefined(),
                    });
                    self
                }
            });
        } else {
            methods.push(quote! {
                #[must_use]
                #field_vis fn #field_ident(self, value: #field_ty) -> Self {
                    let _ = self.obj.set(#js_key, #rt::JsValue::erase(value));
                    self
                }

                #[must_use]
                #field_vis fn #getter_ident<__MiresF: #rt::IntoJsCallback<(), #field_ty>>(
                    self,
                    getter: __MiresF,
                ) -> Self {
                    self.obj.define_getter(#js_key, getter);
                    self
                }
            });
        }
    }

    quote! {
        #vis struct #builder_ident {
            obj: #rt::JsObject,
        }

        impl #builder_ident {
            /// Creates a new empty builder backed by a fresh JavaScript object.
            #[must_use]
            #vis fn new() -> Self {
                Self {
                    obj: #rt::JsObject::new(),
                }
            }

            #(#methods)*

            /// Finalizes the builder and returns the typed JavaScript interface view.
            #[must_use]
            #vis fn build(self) -> #struct_ident {
                #struct_ident::from_value_unchecked(self.obj.as_value())
            }
        }

        impl ::core::default::Default for #builder_ident {
            fn default() -> Self {
                Self::new()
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

    if let Some(param) = item_struct.generics.params.first() {
        return Err(syn::Error::new(
            param.span(),
            "`#[js_interface]` does not support generic parameters",
        ));
    }
    if let Some(where_clause) = &item_struct.generics.where_clause {
        return Err(syn::Error::new(
            where_clause.span(),
            "`#[js_interface]` does not support `where` clauses",
        ));
    }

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

    let derive_attr = match check_existing_clone_copy(&item_struct.attrs) {
        (true, true) => quote! {},
        (true, false) => quote! { #[derive(::core::marker::Copy)] },
        (false, true) => quote! { #[derive(::core::clone::Clone)] },
        (false, false) => quote! { #[derive(::core::clone::Clone, ::core::marker::Copy)] },
    };

    let fields = parse_fields(named_fields, &args)?;
    let rt = rt_support_path(args.crate_path.as_ref());
    let ident = &item_struct.ident;
    let vis = &item_struct.vis;
    let kept_attrs = &item_struct.attrs;
    let builder_ident = format_ident!("{ident}Builder");
    let ts_const_ident = Ident::new(OPAQUE_TS_CONST_NAME, Span::call_site());
    let ts_type = args.ts.unwrap_or_else(|| synthesize_ts_interface(&fields));

    let mut accessors = Vec::with_capacity(fields.len() * 2);
    for field in &fields {
        accessors.push(emit_field_getter(ident, field));
        if field.mutable {
            accessors.push(emit_field_setter(ident, field, &rt));
        }
    }

    let builder_tokens = emit_builder(ident, &builder_ident, vis, &fields, &rt);

    Ok(quote! {
        #(#kept_attrs)*
        #repr_attr
        #derive_attr
        #vis struct #ident {
            #[allow(dead_code, reason = "opaque host interface handle lowered by backend")]
            handle: #rt::HostHandle,
        }

        impl #rt::HostSealed for #ident {}

        impl #rt::HostValue for #ident {
            fn accepts(value: #rt::JsValue) -> bool {
                value.is_object()
            }
        }

        impl ::core::convert::From<#ident> for #rt::JsValue {
            fn from(value: #ident) -> Self {
                value.as_value()
            }
        }

        impl #ident {
            #[doc(hidden)]
            pub const #ts_const_ident: &'static str = #ts_type;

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
                }
            }

            /// Creates a typed, getter-capable builder for constructing this JavaScript object.
            #[must_use]
            #vis fn builder() -> #builder_ident {
                #builder_ident::new()
            }

            #(#accessors)*
        }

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
                "pub struct Generic<T> { pub x: T }",
                "does not support generic parameters",
            ),
            (
                "",
                "pub struct WithWhere where (): Copy { pub x: i32 }",
                "does not support `where` clauses",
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
