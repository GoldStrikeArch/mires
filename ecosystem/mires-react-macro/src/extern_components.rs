//! Implementation of `mires_react::extern_components!` for strongly typed external JS/npm React
//! components usable directly inside `rsx!`.

use std::collections::BTreeSet;

use proc_macro2::{Span, TokenStream};
use quote::{format_ident, quote};
use syn::parse::{Parse, ParseStream};
use syn::punctuated::Punctuated;
use syn::spanned::Spanned;
use syn::{
    Attribute, FnArg, GenericArgument, Ident, Lifetime, LitStr, Pat, PathArguments, ReturnType,
    Signature, Token, Type, Visibility,
};

/// Expands `mires_react::extern_components! { ... }`.
pub(crate) fn expand_extern_components(input: TokenStream) -> syn::Result<TokenStream> {
    let block: ExternComponentsBlock = syn::parse2(input)?;
    let mut out = TokenStream::new();
    for item in &block.items {
        out.extend(emit_extern_component(&block, item)?);
    }
    Ok(out)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RenameProps {
    CamelCase,
    None,
}

struct ExternComponentsBlock {
    module: Option<LitStr>,
    rename_props: RenameProps,
    items: Vec<ExternComponentItem>,
}

struct ExternComponentItem {
    cfg_attrs: Vec<Attribute>,
    doc_attrs: Vec<Attribute>,
    vis: Visibility,
    sig: Signature,
    generics: ExternGenerics,
    js_attr: ComponentJsAttr,
    mixins: Vec<PropsMixin>,
    params: Vec<ExternPropParam>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum PropsMixin {
    Html(Option<String>),
    Svg,
}

struct ExternGenerics {
    type_params: Vec<syn::TypeParam>,
    const_params: Vec<syn::ConstParam>,
    where_preds: Vec<syn::WherePredicate>,
}

impl ExternGenerics {
    fn from_syn(generics: &syn::Generics) -> syn::Result<Self> {
        let mut type_params = Vec::new();
        let mut const_params = Vec::new();
        let mut where_preds: Vec<syn::WherePredicate> = Vec::new();
        for param in &generics.params {
            match param {
                syn::GenericParam::Lifetime(lt) => {
                    return Err(syn::Error::new(
                        lt.span(),
                        "`extern_components!` does not support lifetime parameters on component \
                         declarations; use elided lifetimes on individual prop types like `Option<&str>`",
                    ));
                }
                syn::GenericParam::Type(tp) => {
                    let mut cleaned = tp.clone();
                    cleaned.eq_token = None;
                    cleaned.default = None;
                    if !cleaned.bounds.is_empty() {
                        let ident = &cleaned.ident;
                        let bounds = &cleaned.bounds;
                        where_preds.push(syn::parse_quote!(#ident: #bounds));
                        cleaned.colon_token = None;
                        cleaned.bounds.clear();
                    }
                    type_params.push(cleaned);
                }
                syn::GenericParam::Const(cp) => {
                    let mut cleaned = cp.clone();
                    cleaned.eq_token = None;
                    cleaned.default = None;
                    const_params.push(cleaned);
                }
            }
        }
        if let Some(w) = &generics.where_clause {
            where_preds.extend(w.predicates.iter().cloned());
        }
        Ok(Self {
            type_params,
            const_params,
            where_preds,
        })
    }

    fn is_empty(&self) -> bool {
        self.type_params.is_empty() && self.const_params.is_empty()
    }

    fn decl_tokens(&self) -> TokenStream {
        if self.is_empty() {
            return quote! {};
        }
        let tps = &self.type_params;
        let cps = &self.const_params;
        quote! { <#(#tps,)* #(#cps),*> }
    }

    fn where_clause_tokens(&self) -> TokenStream {
        if self.where_preds.is_empty() {
            return quote! {};
        }
        let preds = &self.where_preds;
        quote! { where #(#preds,)* }
    }

    fn phantom_ty(&self) -> TokenStream {
        let t_ids = self.type_params.iter().map(|t| &t.ident);
        quote! { ::core::marker::PhantomData<fn() -> (#(#t_ids,)*)> }
    }

    fn builder_decl_tokens(&self, req_type_params: &[&Ident]) -> TokenStream {
        if self.is_empty() && req_type_params.is_empty() {
            return quote! {};
        }
        let tps = &self.type_params;
        let cps = &self.const_params;
        quote! { <#(#tps,)* #(#req_type_params,)* #(#cps),*> }
    }

    fn builder_args_tokens(&self, req_args: &[TokenStream]) -> TokenStream {
        if self.is_empty() && req_args.is_empty() {
            return quote! {};
        }
        let t_ids = self.type_params.iter().map(|t| &t.ident);
        let c_ids = self.const_params.iter().map(|c| &c.ident);
        quote! { <#(#t_ids,)* #(#req_args,)* #(#c_ids),*> }
    }
}

#[derive(Default)]
struct ComponentJsAttr {
    name: Option<(Span, LitStr)>,
    default: Option<Span>,
    module: Option<(Span, LitStr)>,
    global: Option<Span>,
    rename_props: Option<(Span, RenameProps)>,
}

struct ExternPropParam {
    ident: Ident,
    ty: Type,
    option_inner: Option<Type>,
    js_rename: Option<String>,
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
                        rename_props = Some(parse_rename_props_lit(&lit)?);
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

fn parse_rename_props_lit(lit: &LitStr) -> syn::Result<RenameProps> {
    match lit.value().as_str() {
        "camelCase" => Ok(RenameProps::CamelCase),
        "snake_case" | "none" => Ok(RenameProps::None),
        other => Err(syn::Error::new(
            lit.span(),
            format!(
                "unknown `rename_props` value `{other}`; expected `\"camelCase\"`, \
                 `\"snake_case\"`, or `\"none\"`"
            ),
        )),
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
        let generics = ExternGenerics::from_syn(&sig.generics)?;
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
                    let ty = (*pat_ty.ty).clone();
                    let option_inner = option_inner_type(&ty).cloned();
                    params.push(ExternPropParam {
                        ident,
                        ty,
                        option_inner,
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
                Ok(Self::RenameProps(key.span(), parse_rename_props_lit(&lit)?))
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
        let mut out = Self::default();
        for entry in Punctuated::<JsAttrEntry, Token![,]>::parse_terminated(input)? {
            match entry {
                JsAttrEntry::Name(span, lit) => {
                    if out.name.is_some() {
                        return Err(syn::Error::new(span, "duplicate `name` in `#[js(...)]`"));
                    }
                    out.name = Some((span, lit));
                }
                JsAttrEntry::Default(span) => {
                    if out.default.is_some() {
                        return Err(syn::Error::new(span, "duplicate `default` in `#[js(...)]`"));
                    }
                    out.default = Some(span);
                }
                JsAttrEntry::Module(span, lit) => {
                    if out.module.is_some() {
                        return Err(syn::Error::new(span, "duplicate `module` in `#[js(...)]`"));
                    }
                    out.module = Some((span, lit));
                }
                JsAttrEntry::Global(span) => {
                    if out.global.is_some() {
                        return Err(syn::Error::new(span, "duplicate `global` in `#[js(...)]`"));
                    }
                    out.global = Some(span);
                }
                JsAttrEntry::RenameProps(span, mode) => {
                    if out.rename_props.is_some() {
                        return Err(syn::Error::new(
                            span,
                            "duplicate `rename_props` in `#[js(...)]`",
                        ));
                    }
                    out.rename_props = Some((span, mode));
                }
            }
        }
        if let (Some((name_span, _)), Some(_)) = (&out.name, &out.default) {
            return Err(syn::Error::new(
                *name_span,
                "cannot combine `name = \"..\"` and `default` in `#[js(...)]`",
            ));
        }
        if let (Some(g_span), Some((_, mod_lit))) = (&out.global, &out.module) {
            if !mod_lit.value().is_empty() {
                return Err(syn::Error::new(
                    *g_span,
                    "cannot combine `global` with a non-empty `module = \"..\"`",
                ));
            }
        }
        if let (Some(def_span), Some(_)) = (&out.default, &out.global) {
            return Err(syn::Error::new(
                *def_span,
                "`#[js(default)]` requires an ES module import and cannot be combined with `global`",
            ));
        }
        Ok(out)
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

enum ResolvedSource {
    Module(String),
    Global,
}

fn resolve_component_binding(
    block: &ExternComponentsBlock,
    item: &ExternComponentItem,
    raw_name: &str,
    getter_ident: &Ident,
) -> syn::Result<TokenStream> {
    let source = if item.js_attr.global.is_some() {
        ResolvedSource::Global
    } else if let Some((_, mod_lit)) = &item.js_attr.module {
        if mod_lit.value().is_empty() {
            ResolvedSource::Global
        } else {
            ResolvedSource::Module(mod_lit.value())
        }
    } else if let Some(block_mod) = &block.module {
        ResolvedSource::Module(block_mod.value())
    } else {
        ResolvedSource::Global
    };

    let js_export_name = if let Some(def_span) = item.js_attr.default {
        if !matches!(source, ResolvedSource::Module(_)) {
            return Err(syn::Error::new(
                def_span,
                "`#[js(default)]` requires a `module = \"..\"` specifier on the block or item",
            ));
        }
        String::from("default")
    } else if let Some((_, name_lit)) = &item.js_attr.name {
        name_lit.value()
    } else {
        raw_name.to_owned()
    };

    Ok(match &source {
        ResolvedSource::Module(spec) => quote! {
            ::mires_react::__private::mires::js_bindings! {
                module = #spec;
                #[js(get = #js_export_name)]
                fn #getter_ident() -> ::mires_react::__private::mires::JsValue;
            }
        },
        ResolvedSource::Global => quote! {
            ::mires_react::__private::mires::js_bindings! {
                #[js(get = #js_export_name, global)]
                fn #getter_ident() -> ::mires_react::__private::mires::JsValue;
            }
        },
    })
}

const MAX_INLINE_OBJ_ENTRIES: usize = 12;

struct ExternBuilderLayout<'a> {
    builder: &'a Ident,
    missing: &'a Ident,
    set: &'a Ident,
    generics: &'a ExternGenerics,
    req_slots: &'a [Option<usize>],
    opt_slots: &'a [Option<usize>],
    req_fields: &'a [(Ident, String)],
    opt_fields: &'a [(Ident, String)],
    req_type_params: &'a [Ident],
    phantom_inits: &'a [TokenStream],
}

fn emit_extern_builder_setters(
    item: &ExternComponentItem,
    rename_mode: RenameProps,
    layout: &ExternBuilderLayout<'_>,
) -> (Vec<TokenStream>, Vec<TokenStream>) {
    let builder_ident = layout.builder;
    let missing_ident = layout.missing;
    let set_ident = layout.set;
    let cfg_attrs = &item.cfg_attrs;
    let where_clause = layout.generics.where_clause_tokens();
    let has_explicit_class = item
        .params
        .iter()
        .any(|p| strip_raw_ident(&p.ident) == "class");
    let mut required_impls = Vec::new();
    let mut optional_methods = Vec::new();

    for (idx, param) in item.params.iter().enumerate() {
        let field_ident = &param.ident;
        let raw_prop = strip_raw_ident(field_ident);
        let js_key = param
            .js_rename
            .clone()
            .unwrap_or_else(|| map_prop_key(&raw_prop, rename_mode));
        let lit_setter = format_ident!("__mires_lit_{raw_prop}");
        let emit_class_alias = raw_prop == "class_name" && !has_explicit_class;

        if let Some(target_slot) = layout.req_slots[idx] {
            let other_type_params: Vec<&Ident> = layout
                .req_type_params
                .iter()
                .enumerate()
                .filter(|(slot, _)| *slot != target_slot)
                .map(|(_, tp)| tp)
                .collect();
            let impl_generics = layout.generics.builder_decl_tokens(&other_type_params);
            let self_req_args: Vec<TokenStream> = layout
                .req_type_params
                .iter()
                .enumerate()
                .map(|(slot, tp)| {
                    if slot == target_slot {
                        quote! { #missing_ident }
                    } else {
                        quote! { #tp }
                    }
                })
                .collect();
            let self_ty_args = layout.generics.builder_args_tokens(&self_req_args);
            let next_req_args: Vec<TokenStream> = layout
                .req_type_params
                .iter()
                .enumerate()
                .map(|(slot, tp)| {
                    if slot == target_slot {
                        quote! { #set_ident }
                    } else {
                        quote! { #tp }
                    }
                })
                .collect();
            let next_ty_args = layout.generics.builder_args_tokens(&next_req_args);

            let setter_methods = emit_required_prop_methods(
                field_ident,
                &lit_setter,
                &js_key,
                &param.ty,
                target_slot,
                layout,
                &next_ty_args,
            );
            let class_alias_methods = if emit_class_alias {
                let class_ident = Ident::new("class", field_ident.span());
                let class_lit = format_ident!("__mires_lit_class", span = field_ident.span());
                emit_required_prop_methods(
                    &class_ident,
                    &class_lit,
                    &js_key,
                    &param.ty,
                    target_slot,
                    layout,
                    &next_ty_args,
                )
            } else {
                quote! {}
            };
            required_impls.push(quote! {
                #(#cfg_attrs)*
                impl #impl_generics #builder_ident #self_ty_args #where_clause {
                    #setter_methods
                    #class_alias_methods
                }
            });
        } else if let (Some(opt_slot), Some(inner_ty)) =
            (layout.opt_slots[idx], &param.option_inner)
        {
            let opt_field = &layout.opt_fields[opt_slot].0;
            let has_generics = !layout.generics.is_empty();
            optional_methods.push(emit_optional_prop_methods(
                field_ident,
                &lit_setter,
                &js_key,
                opt_field,
                inner_ty,
                has_generics,
            ));
            if emit_class_alias {
                let class_ident = Ident::new("class", field_ident.span());
                let class_lit = format_ident!("__mires_lit_class", span = field_ident.span());
                optional_methods.push(emit_optional_prop_methods(
                    &class_ident,
                    &class_lit,
                    &js_key,
                    opt_field,
                    inner_ty,
                    has_generics,
                ));
            }
        }
    }

    (required_impls, optional_methods)
}

fn emit_extern_spread_method(
    req_type_params: &[Ident],
    req_fields: &[(Ident, String)],
    opt_fields: &[(Ident, String)],
    slot_trait_ident: &Ident,
) -> TokenStream {
    let req_spread_flushes: Vec<TokenStream> = req_type_params
        .iter()
        .zip(req_fields)
        .map(|(tp, (fid, js_key))| {
            quote! {
                if <#tp as #slot_trait_ident>::SET {
                    ::mires_react::__private::prop_set(&__mires_obj, #js_key, self.#fid);
                }
            }
        })
        .collect();
    let opt_spread_flushes: Vec<TokenStream> = opt_fields
        .iter()
        .map(|(fid, js_key)| {
            quote! {
                if let ::core::option::Option::Some(__mires_ov) = self.#fid {
                    ::mires_react::__private::prop_set(&__mires_obj, #js_key, __mires_ov);
                }
            }
        })
        .collect();
    let spread_where = if req_type_params.is_empty() {
        quote! {}
    } else {
        quote! { where #(#req_type_params: #slot_trait_ident,)* }
    };
    quote! {
        #[doc(hidden)]
        #[inline]
        #[allow(
            dead_code,
            reason = "called by rsx! {...spread} expansion on external components"
        )]
        pub fn __mires_spread(
            mut self,
            __mires_extra: impl ::core::convert::Into<::mires_react::__private::mires::JsValue>,
        ) -> Self
        #spread_where
        {
            let __mires_sp = match self.__mires_spread_obj {
                ::core::option::Option::Some(__mires_obj) => __mires_obj,
                ::core::option::Option::None => {
                    let __mires_obj = ::mires_react::__private::props_new();
                    #(#req_spread_flushes)*
                    #(#opt_spread_flushes)*
                    if let ::core::option::Option::Some(__mires_ex) = self.__mires_extra_obj.take() {
                        ::mires_react::__private::props_assign(&__mires_obj, __mires_ex);
                    }
                    __mires_obj
                }
            };
            ::mires_react::__private::props_assign(&__mires_sp, __mires_extra);
            self.__mires_spread_obj = ::core::option::Option::Some(__mires_sp);
            self
        }

        #[doc(hidden)]
        #[inline(always)]
        #[allow(
            dead_code,
            reason = "called by rsx! for data-*/aria-* and mixin props on external components"
        )]
        pub fn __mires_attr(
            mut self,
            __mires_key: &str,
            __mires_val: ::mires_react::__private::mires::JsValue,
        ) -> Self {
            if let ::core::option::Option::Some(ref __mires_sp) = self.__mires_spread_obj {
                ::mires_react::__private::prop_set(__mires_sp, __mires_key, __mires_val);
            } else {
                let __mires_ex = self
                    .__mires_extra_obj
                    .get_or_insert_with(::mires_react::__private::props_new);
                ::mires_react::__private::prop_set(__mires_ex, __mires_key, __mires_val);
            }
            self
        }
    }
}

fn emit_extern_component(
    block: &ExternComponentsBlock,
    item: &ExternComponentItem,
) -> syn::Result<TokenStream> {
    let comp_ident = &item.sig.ident;
    let raw_name = strip_raw_ident(comp_ident);
    let vis = &item.vis;
    let cfg_attrs = &item.cfg_attrs;
    let doc_attrs = &item.doc_attrs;
    let generics = &item.generics;
    let is_generic = !generics.is_empty();
    let user_decl_gen = generics.decl_tokens();
    let where_clause = generics.where_clause_tokens();

    let rename_mode = item
        .js_attr
        .rename_props
        .map_or(block.rename_props, |(_, mode)| mode);

    let getter_ident = format_ident!("__mires_ext_get_{raw_name}");
    let builder_ident = format_ident!("__MiresExtBuilder_{raw_name}");
    let missing_ident = format_ident!("__MiresExtMissing_{raw_name}");
    let set_ident = format_ident!("__MiresExtSet_{raw_name}");
    let slot_trait_ident = format_ident!("__MiresExtSlot_{raw_name}");
    let bindings_block = resolve_component_binding(block, item, &raw_name, &getter_ident)?;

    // Assign typestate generic parameters and builder storage fields to required/optional props.
    let mut req_slots: Vec<Option<usize>> = Vec::with_capacity(item.params.len());
    let mut opt_slots: Vec<Option<usize>> = Vec::with_capacity(item.params.len());
    let mut req_type_params: Vec<Ident> = Vec::new();
    let mut req_fields: Vec<(Ident, String)> = Vec::new();
    let mut opt_fields: Vec<(Ident, String)> = Vec::new();
    let mut explicit_rust_names: BTreeSet<String> = BTreeSet::new();
    let mut explicit_js_keys: BTreeSet<String> = BTreeSet::new();
    for p in &item.params {
        let raw_prop = strip_raw_ident(&p.ident);
        let js_key = p
            .js_rename
            .clone()
            .unwrap_or_else(|| map_prop_key(&raw_prop, rename_mode));
        explicit_rust_names.insert(raw_prop);
        explicit_js_keys.insert(js_key.clone());
        if p.option_inner.is_some() {
            let slot = opt_fields.len();
            opt_fields.push((format_ident!("__mires_o{slot}"), js_key));
            req_slots.push(None);
            opt_slots.push(Some(slot));
        } else {
            let slot = req_type_params.len();
            req_type_params.push(format_ident!("__MiresReq{slot}"));
            req_fields.push((format_ident!("__mires_r{slot}"), js_key));
            req_slots.push(Some(slot));
            opt_slots.push(None);
        }
    }
    if explicit_rust_names.contains("class_name") {
        explicit_rust_names.insert(String::from("class"));
    }

    let marker_structs = emit_extern_marker_structs(
        item,
        &raw_name,
        vis,
        cfg_attrs,
        &missing_ident,
        &set_ident,
        &slot_trait_ident,
        &req_slots,
    );

    let req_tp_refs: Vec<&Ident> = req_type_params.iter().collect();
    let builder_decl_generics = generics.builder_decl_tokens(&req_tp_refs);
    let req_arg_tokens: Vec<TokenStream> =
        req_type_params.iter().map(|tp| quote! { #tp }).collect();
    let builder_self_args = generics.builder_args_tokens(&req_arg_tokens);

    let builder_req_field_decls: Vec<TokenStream> = req_fields
        .iter()
        .map(|(fid, _)| quote! { #fid: ::mires_react::__private::mires::JsValue })
        .collect();
    let builder_opt_field_decls: Vec<TokenStream> = opt_fields
        .iter()
        .map(|(fid, _)| quote! { #fid: ::core::option::Option<::mires_react::__private::mires::JsValue> })
        .collect();
    let builder_req_inits: Vec<TokenStream> = req_fields
        .iter()
        .map(|(fid, _)| quote! { #fid: ::mires_react::__private::mires::JsValue::undefined() })
        .collect();
    let builder_opt_inits: Vec<TokenStream> = opt_fields
        .iter()
        .map(|(fid, _)| quote! { #fid: ::core::option::Option::None })
        .collect();
    let mut builder_phantom_fields: Vec<TokenStream> = req_type_params
        .iter()
        .enumerate()
        .map(|(slot, tp)| {
            let fid = format_ident!("__mires_req_{slot}");
            quote! { #fid: ::core::marker::PhantomData<#tp> }
        })
        .collect();
    let mut builder_phantom_inits: Vec<TokenStream> = (0..req_type_params.len())
        .map(|slot| {
            let fid = format_ident!("__mires_req_{slot}");
            quote! { #fid: ::core::marker::PhantomData }
        })
        .collect();
    if is_generic {
        let phantom_ty = generics.phantom_ty();
        builder_phantom_fields.push(quote! { __mires_type_marker: #phantom_ty });
        builder_phantom_inits.push(quote! { __mires_type_marker: ::core::marker::PhantomData });
    }

    let missing_args: Vec<TokenStream> = req_type_params
        .iter()
        .map(|_| quote! { #missing_ident })
        .collect();
    let init_builder_args = generics.builder_args_tokens(&missing_args);
    let init_builder_ty = quote! { #builder_ident #init_builder_args };

    let layout = ExternBuilderLayout {
        builder: &builder_ident,
        missing: &missing_ident,
        set: &set_ident,
        generics,
        req_slots: &req_slots,
        opt_slots: &opt_slots,
        req_fields: &req_fields,
        opt_fields: &opt_fields,
        req_type_params: &req_type_params,
        phantom_inits: &builder_phantom_inits,
    };
    let (required_impls, optional_methods) =
        emit_extern_builder_setters(item, rename_mode, &layout);
    let mixin_methods = emit_mixin_prop_methods(
        &item.mixins,
        &mut explicit_rust_names,
        &mut explicit_js_keys,
    );

    let spread_method = emit_extern_spread_method(
        &req_type_params,
        &req_fields,
        &opt_fields,
        &slot_trait_ident,
    );

    let shared_impl = quote! {
        #(#cfg_attrs)*
        impl #builder_decl_generics #builder_ident #builder_self_args #where_clause {
            #spread_method
            #(#optional_methods)*
            #(#mixin_methods)*
        }
    };

    let build_impl = emit_extern_build_impl(
        item,
        &raw_name,
        cfg_attrs,
        &builder_decl_generics,
        &builder_self_args,
        &where_clause,
        &layout,
    );

    let render_methods = emit_extern_render_methods(&getter_ident);

    Ok(quote! {
        #(#cfg_attrs)*
        #bindings_block

        #marker_structs

        #(#cfg_attrs)*
        #[doc(hidden)]
        #[allow(
            non_camel_case_types,
            dead_code,
            reason = "generated external React component props builder"
        )]
        #vis struct #builder_ident #builder_decl_generics #where_clause {
            __mires_spread_obj: ::core::option::Option<::mires_react::__private::mires::JsObject>,
            __mires_extra_obj: ::core::option::Option<::mires_react::__private::mires::JsObject>,
            #(#builder_req_field_decls,)*
            #(#builder_opt_field_decls,)*
            #(#builder_phantom_fields,)*
        }

        #(#required_impls)*
        #shared_impl

        #build_impl

        #(#cfg_attrs)*
        #(#doc_attrs)*
        #[allow(
            non_camel_case_types,
            dead_code,
            reason = "external React component marker matches JS component name"
        )]
        #vis struct #comp_ident {}

        #(#cfg_attrs)*
        impl #comp_ident {
            /// Returns the underlying external React component handle.
            #[inline]
            #[must_use]
            #[allow(dead_code, reason = "public escape hatch for passing external component as a value")]
            pub fn as_component() -> ::mires_react::Component {
                ::mires_react::Component::from_value(#getter_ident())
            }

            #[doc(hidden)]
            #[inline(always)]
            #[allow(dead_code, reason = "called by rsx! macro expansion")]
            pub fn __mires_props_builder #user_decl_gen() -> #init_builder_ty #where_clause {
                #builder_ident {
                    __mires_spread_obj: ::core::option::Option::None,
                    __mires_extra_obj: ::core::option::Option::None,
                    #(#builder_req_inits,)*
                    #(#builder_opt_inits,)*
                    #(#builder_phantom_inits,)*
                }
            }

            #render_methods

            #[doc(hidden)]
            #[inline]
            #[allow(dead_code, reason = "called by rsx! macro expansion")]
            pub fn __mires_render(
                props: (::mires_react::__private::mires::JsObject, bool),
                key: ::core::option::Option<::mires_react::__private::mires::JsValue>,
            ) -> ::mires_react::__private::Element {
                match key {
                    ::core::option::Option::Some(k) => Self::__mires_render_keyed(props, k),
                    ::core::option::Option::None => Self::__mires_render_unkeyed(props),
                }
            }

            #[doc(hidden)]
            #[inline]
            #[allow(dead_code, reason = "external npm components fall back to react-dom/server during SSR")]
            pub fn __mires_ssr_render(
                _props: (::mires_react::__private::mires::JsObject, bool),
            ) -> ::mires_react::__private::SsrHtml {
                ::mires_react::__private::ssr_bailout()
            }
        }
    })
}

#[expect(
    clippy::too_many_arguments,
    reason = "marker struct emission receives item, visibility, cfg attrs, and marker identifiers"
)]
fn emit_extern_marker_structs(
    item: &ExternComponentItem,
    raw_name: &str,
    vis: &syn::Visibility,
    cfg_attrs: &[Attribute],
    missing_ident: &Ident,
    set_ident: &Ident,
    slot_trait_ident: &Ident,
    req_slots: &[Option<usize>],
) -> TokenStream {
    if !req_slots.iter().any(Option::is_some) {
        return quote! {};
    }
    let mut req_traits = Vec::new();
    for (idx, param) in item.params.iter().enumerate() {
        if req_slots[idx].is_some() {
            let prop_raw = strip_raw_ident(&param.ident);
            let trait_ident = format_ident!("__MiresExtProp_{raw_name}_{prop_raw}");
            let diag_msg =
                format!("missing required prop `{prop_raw}` on component `<{raw_name} />`");
            let diag_label = format!("pass `{prop_raw}={{...}}` to `<{raw_name} />`");
            req_traits.push(quote! {
                #(#cfg_attrs)*
                #[doc(hidden)]
                #[diagnostic::on_unimplemented(
                    message = #diag_msg,
                    label = #diag_label
                )]
                #[allow(
                    non_camel_case_types,
                    dead_code,
                    reason = "diagnostic marker trait for missing required external component prop"
                )]
                #vis trait #trait_ident {}

                #(#cfg_attrs)*
                impl #trait_ident for #set_ident {}
            });
        }
    }
    quote! {
        #(#cfg_attrs)*
        #[doc(hidden)]
        #[allow(
            non_camel_case_types,
            dead_code,
            reason = "typestate marker for missing required external component prop"
        )]
        #vis struct #missing_ident {}

        #(#cfg_attrs)*
        #[doc(hidden)]
        #[allow(
            non_camel_case_types,
            dead_code,
            reason = "typestate marker for satisfied required external component prop"
        )]
        #vis struct #set_ident {}

        #(#cfg_attrs)*
        #[doc(hidden)]
        #[allow(
            non_camel_case_types,
            dead_code,
            reason = "compile-time slot state for external component spread flushing"
        )]
        #vis trait #slot_trait_ident {
            const SET: bool;
        }

        #(#cfg_attrs)*
        impl #slot_trait_ident for #missing_ident {
            const SET: bool = false;
        }

        #(#cfg_attrs)*
        impl #slot_trait_ident for #set_ident {
            const SET: bool = true;
        }

        #(#req_traits)*
    }
}

fn emit_extern_build_impl(
    item: &ExternComponentItem,
    raw_name: &str,
    cfg_attrs: &[Attribute],
    builder_decl_generics: &TokenStream,
    builder_self_args: &TokenStream,
    where_clause: &TokenStream,
    layout: &ExternBuilderLayout<'_>,
) -> TokenStream {
    let builder_ident = layout.builder;
    let inline_count = layout.req_fields.len().min(MAX_INLINE_OBJ_ENTRIES);
    let obj_fn = format_ident!("obj{inline_count}");
    let inline_obj_args = layout.req_fields[..inline_count]
        .iter()
        .flat_map(|(fid, js_key)| [quote! { #js_key }, quote! { self.#fid }]);
    let overflow_req_sets = layout.req_fields[inline_count..]
        .iter()
        .map(|(fid, js_key)| {
            quote! {
                ::mires_react::__private::prop_set(&__mires_props, #js_key, self.#fid);
            }
        });
    let opt_sets = layout.opt_fields.iter().map(|(fid, js_key)| {
        quote! {
            if let ::core::option::Option::Some(__mires_ov) = self.#fid {
                ::mires_react::__private::prop_set(&__mires_props, #js_key, __mires_ov);
            }
        }
    });
    let build_none_branch = if layout.req_fields.is_empty() && layout.opt_fields.is_empty() {
        quote! {
            let __mires_props = match self.__mires_extra_obj {
                ::core::option::Option::Some(__mires_ex) => __mires_ex,
                ::core::option::Option::None => ::mires_react::__private::obj0(),
            };
            (__mires_props, false)
        }
    } else {
        quote! {
            let __mires_props = ::mires_react::__private::#obj_fn(#(#inline_obj_args),*);
            #(#overflow_req_sets)*
            #(#opt_sets)*
            if let ::core::option::Option::Some(__mires_ex) = self.__mires_extra_obj {
                ::mires_react::__private::props_assign(&__mires_props, __mires_ex);
            }
            (__mires_props, false)
        }
    };
    let build_body = quote! {
        match self.__mires_spread_obj {
            ::core::option::Option::Some(__mires_sp) => (__mires_sp, true),
            ::core::option::Option::None => {
                #build_none_branch
            }
        }
    };

    if !layout.req_type_params.is_empty() {
        let mut where_preds = Vec::new();
        for (idx, param) in item.params.iter().enumerate() {
            if let Some(slot) = layout.req_slots[idx] {
                let tp = &layout.req_type_params[slot];
                let prop_raw = strip_raw_ident(&param.ident);
                let trait_ident = format_ident!("__MiresExtProp_{raw_name}_{prop_raw}");
                where_preds.push(quote! { #tp: #trait_ident });
            }
        }
        quote! {
            #(#cfg_attrs)*
            impl #builder_decl_generics #builder_ident #builder_self_args #where_clause {
                #[doc(hidden)]
                #[inline(always)]
                #[allow(dead_code, reason = "called by rsx! macro expansion")]
                pub fn build(self) -> (::mires_react::__private::mires::JsObject, bool)
                where
                    #(#where_preds,)*
                {
                    #build_body
                }
            }
        }
    } else {
        quote! {
            #(#cfg_attrs)*
            impl #builder_decl_generics #builder_ident #builder_self_args #where_clause {
                #[doc(hidden)]
                #[inline(always)]
                #[allow(dead_code, reason = "called by rsx! macro expansion")]
                pub fn build(self) -> (::mires_react::__private::mires::JsObject, bool) {
                    #build_body
                }
            }
        }
    }
}

fn emit_extern_render_methods(getter_ident: &Ident) -> TokenStream {
    quote! {
        #[doc(hidden)]
        #[inline]
        #[allow(dead_code, reason = "called by rsx! macro expansion")]
        pub fn __mires_render_unkeyed(
            props: (::mires_react::__private::mires::JsObject, bool),
        ) -> ::mires_react::__private::Element {
            ::mires_react::__private::jsx_type_unkeyed(#getter_ident(), props.0)
        }

        #[doc(hidden)]
        #[inline]
        #[allow(dead_code, reason = "called by rsx! macro expansion")]
        pub fn __mires_render_keyed(
            props: (::mires_react::__private::mires::JsObject, bool),
            key: ::mires_react::__private::mires::JsValue,
        ) -> ::mires_react::__private::Element {
            ::mires_react::__private::jsx_type_keyed(#getter_ident(), props.0, key)
        }

        #[doc(hidden)]
        #[inline]
        #[allow(dead_code, reason = "called by rsx! macro expansion inside ErrorBoundary/Suspense")]
        pub fn __mires_render_boundary_unkeyed(
            props: (::mires_react::__private::mires::JsObject, bool),
        ) -> ::mires_react::__private::Element {
            Self::__mires_render_unkeyed(props)
        }

        #[doc(hidden)]
        #[inline]
        #[allow(dead_code, reason = "called by rsx! macro expansion inside ErrorBoundary/Suspense")]
        pub fn __mires_render_boundary_keyed(
            props: (::mires_react::__private::mires::JsObject, bool),
            key: ::mires_react::__private::mires::JsValue,
        ) -> ::mires_react::__private::Element {
            Self::__mires_render_keyed(props, key)
        }

        #[doc(hidden)]
        #[inline]
        #[allow(dead_code, reason = "called by rsx! multi-child expansion (jsxs)")]
        pub fn __mires_render_many_unkeyed(
            props: (::mires_react::__private::mires::JsObject, bool),
        ) -> ::mires_react::__private::Element {
            ::mires_react::__private::jsxs_type_unkeyed(#getter_ident(), props.0)
        }

        #[doc(hidden)]
        #[inline]
        #[allow(dead_code, reason = "called by rsx! multi-child expansion (jsxs)")]
        pub fn __mires_render_many_keyed(
            props: (::mires_react::__private::mires::JsObject, bool),
            key: ::mires_react::__private::mires::JsValue,
        ) -> ::mires_react::__private::Element {
            ::mires_react::__private::jsxs_type_keyed(#getter_ident(), props.0, key)
        }

        #[doc(hidden)]
        #[inline]
        #[allow(dead_code, reason = "called by rsx! multi-child expansion inside ErrorBoundary/Suspense")]
        pub fn __mires_render_boundary_many_unkeyed(
            props: (::mires_react::__private::mires::JsObject, bool),
        ) -> ::mires_react::__private::Element {
            Self::__mires_render_many_unkeyed(props)
        }

        #[doc(hidden)]
        #[inline]
        #[allow(dead_code, reason = "called by rsx! multi-child expansion inside ErrorBoundary/Suspense")]
        pub fn __mires_render_boundary_many_keyed(
            props: (::mires_react::__private::mires::JsObject, bool),
            key: ::mires_react::__private::mires::JsValue,
        ) -> ::mires_react::__private::Element {
            Self::__mires_render_many_keyed(props, key)
        }
    }
}

fn emit_required_prop_methods(
    field_ident: &Ident,
    lit_setter: &Ident,
    js_key: &str,
    ty: &Type,
    target_slot: usize,
    layout: &ExternBuilderLayout<'_>,
    next_ty_args: &TokenStream,
) -> TokenStream {
    let builder_ident = layout.builder;
    let phantom_inits = layout.phantom_inits;
    let ret_ty = quote! { #builder_ident #next_ty_args };
    let req_forwards: Vec<TokenStream> = layout
        .req_fields
        .iter()
        .enumerate()
        .map(|(slot, (fid, _))| {
            if slot == target_slot {
                quote! { #fid: __mires_val }
            } else {
                quote! { #fid: self.#fid }
            }
        })
        .collect();
    let opt_forwards: Vec<TokenStream> = layout
        .opt_fields
        .iter()
        .map(|(fid, _)| quote! { #fid: self.#fid })
        .collect();
    let store_and_ret = quote! {
        if let ::core::option::Option::Some(ref __mires_sp) = self.__mires_spread_obj {
            ::mires_react::__private::prop_set(__mires_sp, #js_key, __mires_val);
        }
        #builder_ident {
            __mires_spread_obj: self.__mires_spread_obj,
            __mires_extra_obj: self.__mires_extra_obj,
            #(#req_forwards,)*
            #(#opt_forwards,)*
            #(#phantom_inits,)*
        }
    };

    if is_react_node_type(ty) {
        return quote! {
            #[doc(hidden)]
            #[inline(always)]
            #[allow(dead_code, non_snake_case, reason = "generated external component required ReactNode prop setter")]
            pub fn #field_ident(
                self,
                __mires_value: impl ::mires_react::__private::IntoReactNode,
            ) -> #ret_ty {
                let __mires_val = __mires_value.into_react_node().as_value();
                #store_and_ret
            }

            #[doc(hidden)]
            #[inline(always)]
            #[allow(dead_code, non_snake_case, reason = "generated external component required string-literal prop setter")]
            pub fn #lit_setter(self, __mires_value: &str) -> #ret_ty {
                self.#field_ident(__mires_value)
            }
        };
    }

    if is_style_type(ty) {
        return quote! {
            #[doc(hidden)]
            #[inline(always)]
            #[allow(dead_code, non_snake_case, reason = "generated external component required Style prop setter")]
            pub fn #field_ident(
                self,
                __mires_value: impl ::mires_react::__private::IntoStyle,
            ) -> #ret_ty {
                let __mires_val = __mires_value.into_style();
                #store_and_ret
            }

            #[doc(hidden)]
            #[inline(always)]
            #[allow(dead_code, non_snake_case, reason = "generated external component required Style literal prop setter")]
            pub fn #lit_setter<__MiresS: ::mires_react::__private::IntoStyle>(
                self,
                __mires_value: __MiresS,
            ) -> #ret_ty {
                self.#field_ident(__mires_value)
            }
        };
    }

    if is_callback_type(ty) {
        let cb_where = if !layout.generics.is_empty() {
            callback_static_where_clause(ty)
        } else {
            quote! {}
        };
        return quote! {
            #[doc(hidden)]
            #[inline(always)]
            #[allow(dead_code, non_snake_case, reason = "generated external component required Callback prop setter")]
            pub fn #field_ident(
                self,
                __mires_value: impl ::core::convert::Into<#ty>,
            ) -> #ret_ty
            #cb_where
            {
                let __mires_cb: #ty = ::core::convert::Into::into(__mires_value);
                let __mires_val = ::mires_react::__private::callback_to_js(__mires_cb);
                #store_and_ret
            }

            #[doc(hidden)]
            #[inline(always)]
            #[allow(dead_code, non_snake_case, reason = "generated external component required literal prop setter")]
            pub fn #lit_setter<__MiresS: ::core::convert::Into<#ty>>(
                self,
                __mires_value: __MiresS,
            ) -> #ret_ty
            #cb_where
            {
                self.#field_ident(__mires_value)
            }
        };
    }

    if is_f64_type(ty) {
        return quote! {
            #[doc(hidden)]
            #[inline(always)]
            #[allow(dead_code, non_snake_case, reason = "generated external component required numeric prop setter")]
            pub fn #field_ident(
                self,
                __mires_value: impl ::mires_react::__private::IntoJsNum,
            ) -> #ret_ty {
                let __mires_num: f64 = ::mires_react::__private::IntoJsNum::into_js_num(__mires_value);
                let __mires_val = ::mires_react::__private::mires::JsValue::erase(__mires_num);
                #store_and_ret
            }

            #[doc(hidden)]
            #[inline(always)]
            #[allow(dead_code, non_snake_case, reason = "generated external component required literal prop setter")]
            pub fn #lit_setter<__MiresS: ::mires_react::__private::IntoJsNum>(
                self,
                __mires_value: __MiresS,
            ) -> #ret_ty {
                self.#field_ident(__mires_value)
            }
        };
    }

    if is_num_or_str_type(ty) {
        return quote! {
            #[doc(hidden)]
            #[inline(always)]
            #[allow(dead_code, non_snake_case, reason = "generated external component required NumOrStr prop setter")]
            pub fn #field_ident(
                self,
                __mires_value: impl ::core::convert::Into<::mires_react::__private::NumOrStr>,
            ) -> #ret_ty {
                let __mires_ns: ::mires_react::__private::NumOrStr =
                    ::core::convert::Into::into(__mires_value);
                let __mires_val = __mires_ns.as_value();
                #store_and_ret
            }

            #[doc(hidden)]
            #[inline(always)]
            #[allow(dead_code, non_snake_case, reason = "generated external component required NumOrStr literal prop setter")]
            pub fn #lit_setter(self, __mires_value: &str) -> #ret_ty {
                self.#field_ident(__mires_value)
            }
        };
    }

    let (lts, named_ty) = inject_elided_lifetimes(ty);
    let lt_params = if lts.is_empty() {
        quote! {}
    } else {
        quote! { <#(#lts),*> }
    };
    let lit_generics = if lts.is_empty() {
        quote! { <__MiresS: ::core::convert::Into<#named_ty>> }
    } else {
        quote! { <#(#lts,)* __MiresS: ::core::convert::Into<#named_ty>> }
    };

    quote! {
        #[doc(hidden)]
        #[inline(always)]
        #[allow(dead_code, non_snake_case, reason = "generated external component required prop setter")]
        pub fn #field_ident #lt_params(self, __mires_value: #named_ty) -> #ret_ty {
            let __mires_val = {
                let __mires_ep = __mires_value;
                ::mires_react::__private::extern_prop_probe(&__mires_ep).into_extern_prop(__mires_ep)
            };
            #store_and_ret
        }

        #[doc(hidden)]
        #[inline(always)]
        #[allow(dead_code, non_snake_case, reason = "generated external component required string-literal prop setter")]
        pub fn #lit_setter #lit_generics(self, __mires_value: __MiresS) -> #ret_ty {
            self.#field_ident(::core::convert::Into::into(__mires_value))
        }
    }
}

fn emit_opt_prop_store(opt_field: &Ident, js_key: &str, val_expr: TokenStream) -> TokenStream {
    quote! {
        let __mires_val = #val_expr;
        if let ::core::option::Option::Some(ref __mires_sp) = self.__mires_spread_obj {
            ::mires_react::__private::prop_set(__mires_sp, #js_key, __mires_val);
        } else {
            self.#opt_field = ::core::option::Option::Some(__mires_val);
        }
    }
}

fn emit_optional_prop_methods(
    field_ident: &Ident,
    lit_setter: &Ident,
    js_key: &str,
    opt_field: &Ident,
    inner_ty: &Type,
    has_generics: bool,
) -> TokenStream {
    if is_react_node_type(inner_ty) {
        let store = emit_opt_prop_store(
            opt_field,
            js_key,
            quote! { __mires_value.into_react_node().as_value() },
        );
        return quote! {
            #[doc(hidden)]
            #[inline(always)]
            #[allow(dead_code, non_snake_case, reason = "generated external component optional ReactNode prop setter")]
            pub fn #field_ident(
                mut self,
                __mires_value: impl ::mires_react::__private::IntoReactNode,
            ) -> Self {
                #store
                self
            }

            #[doc(hidden)]
            #[inline(always)]
            #[allow(dead_code, non_snake_case, reason = "generated external component optional string-literal prop setter")]
            pub fn #lit_setter(self, __mires_value: &str) -> Self {
                self.#field_ident(__mires_value)
            }
        };
    }

    if is_style_type(inner_ty) {
        let store = emit_opt_prop_store(opt_field, js_key, quote! { __mires_style });
        return quote! {
            #[doc(hidden)]
            #[inline(always)]
            #[allow(dead_code, non_snake_case, reason = "generated external component optional Style prop setter")]
            pub fn #field_ident(
                mut self,
                __mires_value: impl ::mires_react::__private::IntoStyle,
            ) -> Self {
                let __mires_style = __mires_value.into_style();
                if !__mires_style.is_undefined() {
                    #store
                }
                self
            }

            #[doc(hidden)]
            #[inline(always)]
            #[allow(dead_code, non_snake_case, reason = "generated external component optional Style literal prop setter")]
            pub fn #lit_setter<__MiresS: ::mires_react::__private::IntoStyle>(
                self,
                __mires_value: __MiresS,
            ) -> Self {
                self.#field_ident(__mires_value)
            }
        };
    }

    if is_callback_type(inner_ty) {
        let cb_where = if has_generics {
            callback_static_where_clause(inner_ty)
        } else {
            quote! {}
        };
        let store = emit_opt_prop_store(
            opt_field,
            js_key,
            quote! { ::mires_react::__private::callback_to_js(__mires_cb) },
        );
        return quote! {
            #[doc(hidden)]
            #[inline(always)]
            #[allow(dead_code, non_snake_case, reason = "generated external component optional Callback prop setter")]
            pub fn #field_ident<
                __MiresM,
                __MiresV: ::mires_react::__private::IntoOptionalCallback<#inner_ty, __MiresM>,
            >(
                mut self,
                __mires_value: __MiresV,
            ) -> Self
            #cb_where
            {
                if let ::core::option::Option::Some(__mires_cb) =
                    ::mires_react::__private::IntoOptionalCallback::into_optional_callback(
                        __mires_value,
                    )
                {
                    #store
                }
                self
            }

            #[doc(hidden)]
            #[inline(always)]
            #[allow(dead_code, non_snake_case, reason = "generated external component optional literal prop setter")]
            pub fn #lit_setter<__MiresS: ::core::convert::Into<#inner_ty>>(
                self,
                __mires_value: __MiresS,
            ) -> Self
            #cb_where
            {
                let __mires_cb: #inner_ty = ::core::convert::Into::into(__mires_value);
                self.#field_ident(::core::option::Option::Some(__mires_cb))
            }
        };
    }

    if is_owned_string_type(inner_ty) {
        let store = emit_opt_prop_store(opt_field, js_key, quote! { __mires_s });
        return quote! {
            #[doc(hidden)]
            #[inline(always)]
            #[allow(dead_code, non_snake_case, reason = "generated external component optional String prop setter")]
            pub fn #field_ident<
                __MiresM,
                __MiresV: ::mires_react::__private::IntoOptionalString<__MiresM>,
            >(
                mut self,
                __mires_value: __MiresV,
            ) -> Self {
                if let ::core::option::Option::Some(__mires_s) =
                    ::mires_react::__private::IntoOptionalString::into_optional_string(
                        __mires_value,
                    )
                {
                    #store
                }
                self
            }

            #[doc(hidden)]
            #[inline(always)]
            #[allow(dead_code, non_snake_case, reason = "generated external component optional String literal prop setter")]
            pub fn #lit_setter(self, __mires_value: &str) -> Self {
                self.#field_ident(__mires_value)
            }
        };
    }

    if is_f64_type(inner_ty) {
        let store = emit_opt_prop_store(
            opt_field,
            js_key,
            quote! { ::mires_react::__private::mires::JsValue::erase(__mires_num) },
        );
        return quote! {
            #[doc(hidden)]
            #[inline(always)]
            #[allow(dead_code, non_snake_case, reason = "generated external component optional numeric prop setter")]
            pub fn #field_ident<
                __MiresM,
                __MiresV: ::mires_react::__private::IntoOptionalJsNum<__MiresM>,
            >(
                mut self,
                __mires_value: __MiresV,
            ) -> Self {
                if let ::core::option::Option::Some(__mires_num) =
                    ::mires_react::__private::IntoOptionalJsNum::into_optional_js_num(__mires_value)
                {
                    #store
                }
                self
            }

            #[doc(hidden)]
            #[inline(always)]
            #[allow(dead_code, non_snake_case, reason = "generated external component optional numeric literal prop setter")]
            pub fn #lit_setter<__MiresS: ::mires_react::__private::IntoJsNum>(
                self,
                __mires_value: __MiresS,
            ) -> Self {
                self.#field_ident(__mires_value)
            }
        };
    }

    if is_num_or_str_type(inner_ty) {
        let store = emit_opt_prop_store(opt_field, js_key, quote! { __mires_ns });
        return quote! {
            #[doc(hidden)]
            #[inline(always)]
            #[allow(dead_code, non_snake_case, reason = "generated external component optional NumOrStr prop setter")]
            pub fn #field_ident<
                __MiresM,
                __MiresV: ::mires_react::__private::IntoOptionalNumOrStr<__MiresM>,
            >(
                mut self,
                __mires_value: __MiresV,
            ) -> Self {
                if let ::core::option::Option::Some(__mires_ns) =
                    ::mires_react::__private::IntoOptionalNumOrStr::into_optional_num_or_str(
                        __mires_value,
                    )
                {
                    #store
                }
                self
            }

            #[doc(hidden)]
            #[inline(always)]
            #[allow(dead_code, non_snake_case, reason = "generated external component optional NumOrStr literal prop setter")]
            pub fn #lit_setter(self, __mires_value: &str) -> Self {
                self.#field_ident(__mires_value)
            }
        };
    }

    let (lts, named_inner) = inject_elided_lifetimes(inner_ty);
    let val_generics = if lts.is_empty() {
        quote! { <__MiresV: ::core::convert::Into<::core::option::Option<#named_inner>>> }
    } else {
        quote! { <#(#lts,)* __MiresV: ::core::convert::Into<::core::option::Option<#named_inner>>> }
    };
    let lit_generics = if lts.is_empty() {
        quote! { <__MiresS: ::core::convert::Into<#named_inner>> }
    } else {
        quote! { <#(#lts,)* __MiresS: ::core::convert::Into<#named_inner>> }
    };
    let store = emit_opt_prop_store(
        opt_field,
        js_key,
        quote! {{
            let __mires_ep = __mires_v;
            ::mires_react::__private::extern_prop_probe(&__mires_ep).into_extern_prop(__mires_ep)
        }},
    );

    quote! {
        #[doc(hidden)]
        #[inline(always)]
        #[allow(dead_code, non_snake_case, reason = "generated external component optional prop setter")]
        pub fn #field_ident #val_generics(mut self, __mires_value: __MiresV) -> Self {
            if let ::core::option::Option::Some(__mires_v) =
                ::core::convert::Into::into(__mires_value)
            {
                #store
            }
            self
        }

        #[doc(hidden)]
        #[inline(always)]
        #[allow(dead_code, non_snake_case, reason = "generated external component optional string-literal prop setter")]
        pub fn #lit_setter #lit_generics(self, __mires_value: __MiresS) -> Self {
            let __mires_v: #named_inner = ::core::convert::Into::into(__mires_value);
            self.#field_ident(::core::option::Option::Some(__mires_v))
        }
    }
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

fn strip_raw_ident(ident: &Ident) -> String {
    let raw = ident.to_string();
    raw.strip_prefix("r#").unwrap_or(&raw).to_owned()
}

fn unwrap_type_group(mut ty: &Type) -> &Type {
    while let Type::Group(g) = ty {
        ty = &g.elem;
    }
    ty
}

fn option_inner_type(ty: &Type) -> Option<&Type> {
    let Type::Path(tp) = unwrap_type_group(ty) else {
        return None;
    };
    if tp.qself.is_some() {
        return None;
    }
    let segs: Vec<&syn::PathSegment> = tp.path.segments.iter().collect();
    let ok = match segs.as_slice() {
        [s] => s.ident == "Option",
        [a, b] => a.ident == "option" && b.ident == "Option",
        [a, b, c] => {
            (a.ident == "core" || a.ident == "std") && b.ident == "option" && c.ident == "Option"
        }
        _ => false,
    };
    if !ok {
        return None;
    }
    let PathArguments::AngleBracketed(args) = &segs.last()?.arguments else {
        return None;
    };
    if args.args.len() != 1 {
        return None;
    }
    match args.args.first() {
        Some(GenericArgument::Type(inner)) => Some(inner),
        _ => None,
    }
}

fn type_last_ident_matches(ty: &Type, target: &str) -> bool {
    let Type::Path(tp) = unwrap_type_group(ty) else {
        return false;
    };
    tp.qself.is_none()
        && tp
            .path
            .segments
            .last()
            .is_some_and(|seg| seg.ident == target)
}

fn is_element_type(ty: &Type) -> bool {
    type_last_ident_matches(ty, "Element")
}

fn is_react_node_type(ty: &Type) -> bool {
    type_last_ident_matches(ty, "ReactNode")
}

fn is_style_type(ty: &Type) -> bool {
    type_last_ident_matches(ty, "Style")
}

fn is_callback_type(ty: &Type) -> bool {
    type_last_ident_matches(ty, "Callback")
}

fn callback_static_where_clause(ty: &Type) -> TokenStream {
    let Type::Path(tp) = unwrap_type_group(ty) else {
        return quote! {};
    };
    let Some(last) = tp.path.segments.last() else {
        return quote! {};
    };
    let PathArguments::AngleBracketed(ab) = &last.arguments else {
        return quote! {};
    };
    if let Some(GenericArgument::Type(arg_ty)) = ab.args.first() {
        quote! { where #arg_ty: 'static }
    } else {
        quote! {}
    }
}

#[derive(Clone, Copy)]
enum MixinPropKind {
    Str,
    Bool,
    Num,
    NumOrStr,
    Style,
    ReactNode,
    Ref,
    MouseEvent,
    FocusEvent,
    KeyboardEvent,
    ChangeEvent,
    FormEvent,
}

struct MixinPropSpec {
    rust_name: &'static str,
    js_key: &'static str,
    kind: MixinPropKind,
}

const COMMON_MIXIN_PROPS: &[MixinPropSpec] = &[
    MixinPropSpec {
        rust_name: "id",
        js_key: "id",
        kind: MixinPropKind::Str,
    },
    MixinPropSpec {
        rust_name: "class_name",
        js_key: "className",
        kind: MixinPropKind::Str,
    },
    MixinPropSpec {
        rust_name: "class",
        js_key: "className",
        kind: MixinPropKind::Str,
    },
    MixinPropSpec {
        rust_name: "style",
        js_key: "style",
        kind: MixinPropKind::Style,
    },
    MixinPropSpec {
        rust_name: "title",
        js_key: "title",
        kind: MixinPropKind::Str,
    },
    MixinPropSpec {
        rust_name: "role",
        js_key: "role",
        kind: MixinPropKind::Str,
    },
    MixinPropSpec {
        rust_name: "hidden",
        js_key: "hidden",
        kind: MixinPropKind::Bool,
    },
    MixinPropSpec {
        rust_name: "tab_index",
        js_key: "tabIndex",
        kind: MixinPropKind::Num,
    },
    MixinPropSpec {
        rust_name: "dir",
        js_key: "dir",
        kind: MixinPropKind::Str,
    },
    MixinPropSpec {
        rust_name: "lang",
        js_key: "lang",
        kind: MixinPropKind::Str,
    },
    MixinPropSpec {
        rust_name: "draggable",
        js_key: "draggable",
        kind: MixinPropKind::Bool,
    },
    MixinPropSpec {
        rust_name: "aria_label",
        js_key: "aria-label",
        kind: MixinPropKind::Str,
    },
    MixinPropSpec {
        rust_name: "aria_labelledby",
        js_key: "aria-labelledby",
        kind: MixinPropKind::Str,
    },
    MixinPropSpec {
        rust_name: "aria_describedby",
        js_key: "aria-describedby",
        kind: MixinPropKind::Str,
    },
    MixinPropSpec {
        rust_name: "aria_expanded",
        js_key: "aria-expanded",
        kind: MixinPropKind::Bool,
    },
    MixinPropSpec {
        rust_name: "aria_controls",
        js_key: "aria-controls",
        kind: MixinPropKind::Str,
    },
    MixinPropSpec {
        rust_name: "aria_hidden",
        js_key: "aria-hidden",
        kind: MixinPropKind::Bool,
    },
    MixinPropSpec {
        rust_name: "aria_disabled",
        js_key: "aria-disabled",
        kind: MixinPropKind::Bool,
    },
    MixinPropSpec {
        rust_name: "aria_selected",
        js_key: "aria-selected",
        kind: MixinPropKind::Bool,
    },
    MixinPropSpec {
        rust_name: "aria_checked",
        js_key: "aria-checked",
        kind: MixinPropKind::Bool,
    },
    MixinPropSpec {
        rust_name: "aria_current",
        js_key: "aria-current",
        kind: MixinPropKind::Str,
    },
    MixinPropSpec {
        rust_name: "aria_live",
        js_key: "aria-live",
        kind: MixinPropKind::Str,
    },
    MixinPropSpec {
        rust_name: "aria_haspopup",
        js_key: "aria-haspopup",
        kind: MixinPropKind::Str,
    },
    MixinPropSpec {
        rust_name: "as_child",
        js_key: "asChild",
        kind: MixinPropKind::Bool,
    },
    MixinPropSpec {
        rust_name: "ref",
        js_key: "ref",
        kind: MixinPropKind::Ref,
    },
    MixinPropSpec {
        rust_name: "node_ref",
        js_key: "ref",
        kind: MixinPropKind::Ref,
    },
    MixinPropSpec {
        rust_name: "on_click",
        js_key: "onClick",
        kind: MixinPropKind::MouseEvent,
    },
    MixinPropSpec {
        rust_name: "on_double_click",
        js_key: "onDoubleClick",
        kind: MixinPropKind::MouseEvent,
    },
    MixinPropSpec {
        rust_name: "on_mouse_down",
        js_key: "onMouseDown",
        kind: MixinPropKind::MouseEvent,
    },
    MixinPropSpec {
        rust_name: "on_mouse_up",
        js_key: "onMouseUp",
        kind: MixinPropKind::MouseEvent,
    },
    MixinPropSpec {
        rust_name: "on_mouse_enter",
        js_key: "onMouseEnter",
        kind: MixinPropKind::MouseEvent,
    },
    MixinPropSpec {
        rust_name: "on_mouse_leave",
        js_key: "onMouseLeave",
        kind: MixinPropKind::MouseEvent,
    },
    MixinPropSpec {
        rust_name: "on_pointer_down",
        js_key: "onPointerDown",
        kind: MixinPropKind::MouseEvent,
    },
    MixinPropSpec {
        rust_name: "on_pointer_up",
        js_key: "onPointerUp",
        kind: MixinPropKind::MouseEvent,
    },
    MixinPropSpec {
        rust_name: "on_focus",
        js_key: "onFocus",
        kind: MixinPropKind::FocusEvent,
    },
    MixinPropSpec {
        rust_name: "on_blur",
        js_key: "onBlur",
        kind: MixinPropKind::FocusEvent,
    },
    MixinPropSpec {
        rust_name: "on_key_down",
        js_key: "onKeyDown",
        kind: MixinPropKind::KeyboardEvent,
    },
    MixinPropSpec {
        rust_name: "on_key_up",
        js_key: "onKeyUp",
        kind: MixinPropKind::KeyboardEvent,
    },
];

const BUTTON_MIXIN_PROPS: &[MixinPropSpec] = &[
    MixinPropSpec {
        rust_name: "disabled",
        js_key: "disabled",
        kind: MixinPropKind::Bool,
    },
    MixinPropSpec {
        rust_name: "type",
        js_key: "type",
        kind: MixinPropKind::Str,
    },
    MixinPropSpec {
        rust_name: "name",
        js_key: "name",
        kind: MixinPropKind::Str,
    },
    MixinPropSpec {
        rust_name: "value",
        js_key: "value",
        kind: MixinPropKind::Str,
    },
    MixinPropSpec {
        rust_name: "auto_focus",
        js_key: "autoFocus",
        kind: MixinPropKind::Bool,
    },
    MixinPropSpec {
        rust_name: "form",
        js_key: "form",
        kind: MixinPropKind::Str,
    },
];

const INPUT_MIXIN_PROPS: &[MixinPropSpec] = &[
    MixinPropSpec {
        rust_name: "type",
        js_key: "type",
        kind: MixinPropKind::Str,
    },
    MixinPropSpec {
        rust_name: "name",
        js_key: "name",
        kind: MixinPropKind::Str,
    },
    MixinPropSpec {
        rust_name: "value",
        js_key: "value",
        kind: MixinPropKind::Str,
    },
    MixinPropSpec {
        rust_name: "default_value",
        js_key: "defaultValue",
        kind: MixinPropKind::Str,
    },
    MixinPropSpec {
        rust_name: "placeholder",
        js_key: "placeholder",
        kind: MixinPropKind::Str,
    },
    MixinPropSpec {
        rust_name: "checked",
        js_key: "checked",
        kind: MixinPropKind::Bool,
    },
    MixinPropSpec {
        rust_name: "default_checked",
        js_key: "defaultChecked",
        kind: MixinPropKind::Bool,
    },
    MixinPropSpec {
        rust_name: "disabled",
        js_key: "disabled",
        kind: MixinPropKind::Bool,
    },
    MixinPropSpec {
        rust_name: "read_only",
        js_key: "readOnly",
        kind: MixinPropKind::Bool,
    },
    MixinPropSpec {
        rust_name: "required",
        js_key: "required",
        kind: MixinPropKind::Bool,
    },
    MixinPropSpec {
        rust_name: "auto_focus",
        js_key: "autoFocus",
        kind: MixinPropKind::Bool,
    },
    MixinPropSpec {
        rust_name: "auto_complete",
        js_key: "autoComplete",
        kind: MixinPropKind::Str,
    },
    MixinPropSpec {
        rust_name: "min",
        js_key: "min",
        kind: MixinPropKind::NumOrStr,
    },
    MixinPropSpec {
        rust_name: "max",
        js_key: "max",
        kind: MixinPropKind::NumOrStr,
    },
    MixinPropSpec {
        rust_name: "step",
        js_key: "step",
        kind: MixinPropKind::NumOrStr,
    },
    MixinPropSpec {
        rust_name: "on_change",
        js_key: "onChange",
        kind: MixinPropKind::ChangeEvent,
    },
    MixinPropSpec {
        rust_name: "on_input",
        js_key: "onInput",
        kind: MixinPropKind::ChangeEvent,
    },
];

const TEXTAREA_MIXIN_PROPS: &[MixinPropSpec] = &[
    MixinPropSpec {
        rust_name: "name",
        js_key: "name",
        kind: MixinPropKind::Str,
    },
    MixinPropSpec {
        rust_name: "value",
        js_key: "value",
        kind: MixinPropKind::Str,
    },
    MixinPropSpec {
        rust_name: "default_value",
        js_key: "defaultValue",
        kind: MixinPropKind::Str,
    },
    MixinPropSpec {
        rust_name: "placeholder",
        js_key: "placeholder",
        kind: MixinPropKind::Str,
    },
    MixinPropSpec {
        rust_name: "disabled",
        js_key: "disabled",
        kind: MixinPropKind::Bool,
    },
    MixinPropSpec {
        rust_name: "read_only",
        js_key: "readOnly",
        kind: MixinPropKind::Bool,
    },
    MixinPropSpec {
        rust_name: "required",
        js_key: "required",
        kind: MixinPropKind::Bool,
    },
    MixinPropSpec {
        rust_name: "rows",
        js_key: "rows",
        kind: MixinPropKind::Num,
    },
    MixinPropSpec {
        rust_name: "cols",
        js_key: "cols",
        kind: MixinPropKind::Num,
    },
    MixinPropSpec {
        rust_name: "on_change",
        js_key: "onChange",
        kind: MixinPropKind::ChangeEvent,
    },
];

const SELECT_MIXIN_PROPS: &[MixinPropSpec] = &[
    MixinPropSpec {
        rust_name: "name",
        js_key: "name",
        kind: MixinPropKind::Str,
    },
    MixinPropSpec {
        rust_name: "value",
        js_key: "value",
        kind: MixinPropKind::Str,
    },
    MixinPropSpec {
        rust_name: "default_value",
        js_key: "defaultValue",
        kind: MixinPropKind::Str,
    },
    MixinPropSpec {
        rust_name: "disabled",
        js_key: "disabled",
        kind: MixinPropKind::Bool,
    },
    MixinPropSpec {
        rust_name: "required",
        js_key: "required",
        kind: MixinPropKind::Bool,
    },
    MixinPropSpec {
        rust_name: "multiple",
        js_key: "multiple",
        kind: MixinPropKind::Bool,
    },
    MixinPropSpec {
        rust_name: "on_change",
        js_key: "onChange",
        kind: MixinPropKind::ChangeEvent,
    },
];

const ANCHOR_MIXIN_PROPS: &[MixinPropSpec] = &[
    MixinPropSpec {
        rust_name: "href",
        js_key: "href",
        kind: MixinPropKind::Str,
    },
    MixinPropSpec {
        rust_name: "target",
        js_key: "target",
        kind: MixinPropKind::Str,
    },
    MixinPropSpec {
        rust_name: "rel",
        js_key: "rel",
        kind: MixinPropKind::Str,
    },
    MixinPropSpec {
        rust_name: "download",
        js_key: "download",
        kind: MixinPropKind::Str,
    },
];

const FORM_MIXIN_PROPS: &[MixinPropSpec] = &[
    MixinPropSpec {
        rust_name: "action",
        js_key: "action",
        kind: MixinPropKind::Str,
    },
    MixinPropSpec {
        rust_name: "method",
        js_key: "method",
        kind: MixinPropKind::Str,
    },
    MixinPropSpec {
        rust_name: "no_validate",
        js_key: "noValidate",
        kind: MixinPropKind::Bool,
    },
    MixinPropSpec {
        rust_name: "on_submit",
        js_key: "onSubmit",
        kind: MixinPropKind::FormEvent,
    },
];

const LABEL_MIXIN_PROPS: &[MixinPropSpec] = &[MixinPropSpec {
    rust_name: "html_for",
    js_key: "htmlFor",
    kind: MixinPropKind::Str,
}];

const IMG_MIXIN_PROPS: &[MixinPropSpec] = &[
    MixinPropSpec {
        rust_name: "src",
        js_key: "src",
        kind: MixinPropKind::Str,
    },
    MixinPropSpec {
        rust_name: "alt",
        js_key: "alt",
        kind: MixinPropKind::Str,
    },
    MixinPropSpec {
        rust_name: "width",
        js_key: "width",
        kind: MixinPropKind::NumOrStr,
    },
    MixinPropSpec {
        rust_name: "height",
        js_key: "height",
        kind: MixinPropKind::NumOrStr,
    },
    MixinPropSpec {
        rust_name: "loading",
        js_key: "loading",
        kind: MixinPropKind::Str,
    },
];

const SVG_MIXIN_PROPS: &[MixinPropSpec] = &[
    MixinPropSpec {
        rust_name: "width",
        js_key: "width",
        kind: MixinPropKind::NumOrStr,
    },
    MixinPropSpec {
        rust_name: "height",
        js_key: "height",
        kind: MixinPropKind::NumOrStr,
    },
    MixinPropSpec {
        rust_name: "view_box",
        js_key: "viewBox",
        kind: MixinPropKind::Str,
    },
    MixinPropSpec {
        rust_name: "color",
        js_key: "color",
        kind: MixinPropKind::Str,
    },
    MixinPropSpec {
        rust_name: "fill",
        js_key: "fill",
        kind: MixinPropKind::Str,
    },
    MixinPropSpec {
        rust_name: "stroke",
        js_key: "stroke",
        kind: MixinPropKind::Str,
    },
    MixinPropSpec {
        rust_name: "stroke_width",
        js_key: "strokeWidth",
        kind: MixinPropKind::NumOrStr,
    },
    MixinPropSpec {
        rust_name: "stroke_linecap",
        js_key: "strokeLinecap",
        kind: MixinPropKind::Str,
    },
    MixinPropSpec {
        rust_name: "stroke_linejoin",
        js_key: "strokeLinejoin",
        kind: MixinPropKind::Str,
    },
    MixinPropSpec {
        rust_name: "xmlns",
        js_key: "xmlns",
        kind: MixinPropKind::Str,
    },
];

const CHILDREN_MIXIN_PROP: MixinPropSpec = MixinPropSpec {
    rust_name: "children",
    js_key: "children",
    kind: MixinPropKind::ReactNode,
};

fn emit_mixin_prop_methods(
    mixins: &[PropsMixin],
    seen_rust_names: &mut BTreeSet<String>,
    seen_js_keys: &mut BTreeSet<String>,
) -> Vec<TokenStream> {
    if mixins.is_empty() {
        return Vec::new();
    }
    let mut specs: Vec<&MixinPropSpec> = Vec::new();
    let mut include_children = false;
    for mixin in mixins {
        specs.extend(COMMON_MIXIN_PROPS.iter());
        match mixin {
            PropsMixin::Html(None) => {
                include_children = true;
            }
            PropsMixin::Html(Some(tag)) => match tag.as_str() {
                "button" => {
                    specs.extend(BUTTON_MIXIN_PROPS.iter());
                    include_children = true;
                }
                "input" => {
                    specs.extend(INPUT_MIXIN_PROPS.iter());
                }
                "textarea" => {
                    specs.extend(TEXTAREA_MIXIN_PROPS.iter());
                    include_children = true;
                }
                "select" => {
                    specs.extend(SELECT_MIXIN_PROPS.iter());
                    include_children = true;
                }
                "a" => {
                    specs.extend(ANCHOR_MIXIN_PROPS.iter());
                    include_children = true;
                }
                "form" => {
                    specs.extend(FORM_MIXIN_PROPS.iter());
                    include_children = true;
                }
                "label" => {
                    specs.extend(LABEL_MIXIN_PROPS.iter());
                    include_children = true;
                }
                "img" => {
                    specs.extend(IMG_MIXIN_PROPS.iter());
                }
                _ => {
                    include_children = true;
                }
            },
            PropsMixin::Svg => {
                specs.extend(SVG_MIXIN_PROPS.iter());
                include_children = true;
            }
        }
    }
    if include_children {
        specs.push(&CHILDREN_MIXIN_PROP);
    }

    let mut out = Vec::new();
    for spec in specs {
        let is_alias = matches!(spec.rust_name, "class" | "node_ref");
        if seen_rust_names.contains(spec.rust_name) {
            continue;
        }
        if !is_alias && seen_js_keys.contains(spec.js_key) {
            continue;
        }
        seen_rust_names.insert(spec.rust_name.to_owned());
        if !is_alias {
            seen_js_keys.insert(spec.js_key.to_owned());
        }
        out.push(emit_single_mixin_setter(spec));
    }
    out
}

fn mixin_rust_ident(name: &str) -> Ident {
    match name {
        "type" | "ref" => Ident::new_raw(name, Span::call_site()),
        other => Ident::new(other, Span::call_site()),
    }
}

fn emit_single_mixin_setter(spec: &MixinPropSpec) -> TokenStream {
    let field_ident = mixin_rust_ident(spec.rust_name);
    let lit_setter = format_ident!("__mires_lit_{}", spec.rust_name);
    let js_key = spec.js_key;

    match spec.kind {
        MixinPropKind::Str => quote! {
            #[doc(hidden)]
            #[inline(always)]
            #[allow(dead_code, non_snake_case, reason = "generated external component HTML/SVG mixin string prop setter")]
            pub fn #field_ident<
                __MiresM,
                __MiresV: ::mires_react::__private::IntoOptionalString<__MiresM>,
            >(
                self,
                __mires_value: __MiresV,
            ) -> Self {
                if let ::core::option::Option::Some(__mires_s) =
                    ::mires_react::__private::IntoOptionalString::into_optional_string(__mires_value)
                {
                    self.__mires_attr(#js_key, __mires_s)
                } else {
                    self
                }
            }

            #[doc(hidden)]
            #[inline(always)]
            #[allow(dead_code, non_snake_case, reason = "generated external component HTML/SVG mixin string-literal prop setter")]
            pub fn #lit_setter(self, __mires_value: &str) -> Self {
                self.#field_ident(__mires_value)
            }
        },
        MixinPropKind::Bool => quote! {
            #[doc(hidden)]
            #[inline(always)]
            #[allow(dead_code, non_snake_case, reason = "generated external component HTML/SVG mixin bool prop setter")]
            pub fn #field_ident<__MiresV: ::core::convert::Into<::core::option::Option<bool>>>(
                self,
                __mires_value: __MiresV,
            ) -> Self {
                if let ::core::option::Option::Some(__mires_b) = ::core::convert::Into::into(__mires_value) {
                    self.__mires_attr(#js_key, ::mires_react::__private::mires::JsValue::erase(__mires_b))
                } else {
                    self
                }
            }
        },
        MixinPropKind::Num => quote! {
            #[doc(hidden)]
            #[inline(always)]
            #[allow(dead_code, non_snake_case, reason = "generated external component HTML/SVG mixin numeric prop setter")]
            pub fn #field_ident<
                __MiresM,
                __MiresV: ::mires_react::__private::IntoOptionalJsNum<__MiresM>,
            >(
                self,
                __mires_value: __MiresV,
            ) -> Self {
                if let ::core::option::Option::Some(__mires_num) =
                    ::mires_react::__private::IntoOptionalJsNum::into_optional_js_num(__mires_value)
                {
                    self.__mires_attr(#js_key, ::mires_react::__private::mires::JsValue::erase(__mires_num))
                } else {
                    self
                }
            }

            #[doc(hidden)]
            #[inline(always)]
            #[allow(dead_code, non_snake_case, reason = "generated external component HTML/SVG mixin numeric literal prop setter")]
            pub fn #lit_setter<__MiresS: ::mires_react::__private::IntoJsNum>(
                self,
                __mires_value: __MiresS,
            ) -> Self {
                self.#field_ident(__mires_value)
            }
        },
        MixinPropKind::NumOrStr => quote! {
            #[doc(hidden)]
            #[inline(always)]
            #[allow(dead_code, non_snake_case, reason = "generated external component HTML/SVG mixin NumOrStr prop setter")]
            pub fn #field_ident<
                __MiresM,
                __MiresV: ::mires_react::__private::IntoOptionalNumOrStr<__MiresM>,
            >(
                self,
                __mires_value: __MiresV,
            ) -> Self {
                if let ::core::option::Option::Some(__mires_ns) =
                    ::mires_react::__private::IntoOptionalNumOrStr::into_optional_num_or_str(__mires_value)
                {
                    self.__mires_attr(#js_key, __mires_ns)
                } else {
                    self
                }
            }

            #[doc(hidden)]
            #[inline(always)]
            #[allow(dead_code, non_snake_case, reason = "generated external component HTML/SVG mixin NumOrStr literal prop setter")]
            pub fn #lit_setter(self, __mires_value: &str) -> Self {
                self.#field_ident(__mires_value)
            }
        },
        MixinPropKind::Style => quote! {
            #[doc(hidden)]
            #[inline(always)]
            #[allow(dead_code, non_snake_case, reason = "generated external component HTML/SVG mixin Style prop setter")]
            pub fn #field_ident(
                self,
                __mires_value: impl ::mires_react::__private::IntoStyle,
            ) -> Self {
                let __mires_style = __mires_value.into_style();
                if !__mires_style.is_undefined() {
                    self.__mires_attr(#js_key, __mires_style)
                } else {
                    self
                }
            }

            #[doc(hidden)]
            #[inline(always)]
            #[allow(dead_code, non_snake_case, reason = "generated external component HTML/SVG mixin Style literal prop setter")]
            pub fn #lit_setter<__MiresS: ::mires_react::__private::IntoStyle>(
                self,
                __mires_value: __MiresS,
            ) -> Self {
                self.#field_ident(__mires_value)
            }
        },
        MixinPropKind::ReactNode => quote! {
            #[doc(hidden)]
            #[inline(always)]
            #[allow(dead_code, non_snake_case, reason = "generated external component HTML/SVG mixin ReactNode prop setter")]
            pub fn #field_ident(
                self,
                __mires_value: impl ::mires_react::__private::IntoReactNode,
            ) -> Self {
                self.__mires_attr(#js_key, __mires_value.into_react_node().as_value())
            }

            #[doc(hidden)]
            #[inline(always)]
            #[allow(dead_code, non_snake_case, reason = "generated external component HTML/SVG mixin ReactNode literal prop setter")]
            pub fn #lit_setter(self, __mires_value: &str) -> Self {
                self.#field_ident(__mires_value)
            }
        },
        MixinPropKind::Ref => quote! {
            #[doc(hidden)]
            #[inline(always)]
            #[allow(dead_code, non_snake_case, reason = "generated external component HTML/SVG mixin ref prop setter")]
            pub fn #field_ident(
                self,
                __mires_value: impl ::mires_react::__private::IntoPropValue,
            ) -> Self {
                let __mires_val = __mires_value.into_prop_value();
                if !__mires_val.is_undefined() {
                    self.__mires_attr(#js_key, __mires_val)
                } else {
                    self
                }
            }
        },
        MixinPropKind::MouseEvent
        | MixinPropKind::FocusEvent
        | MixinPropKind::KeyboardEvent
        | MixinPropKind::ChangeEvent
        | MixinPropKind::FormEvent => {
            let ev_ty = match spec.kind {
                MixinPropKind::MouseEvent => quote! { ::mires_react::__private::MouseEvent },
                MixinPropKind::FocusEvent => quote! { ::mires_react::__private::FocusEvent },
                MixinPropKind::KeyboardEvent => quote! { ::mires_react::__private::KeyboardEvent },
                MixinPropKind::ChangeEvent => quote! { ::mires_react::__private::ChangeEvent },
                MixinPropKind::FormEvent => quote! { ::mires_react::__private::FormEvent },
                _ => unreachable!(),
            };
            quote! {
                #[doc(hidden)]
                #[inline(always)]
                #[allow(dead_code, non_snake_case, reason = "generated external component HTML/SVG mixin event prop setter")]
                pub fn #field_ident<
                    __MiresM,
                    __MiresV: ::mires_react::__private::IntoOptionalCallback<
                        ::mires_react::__private::Callback<#ev_ty>,
                        __MiresM,
                    >,
                >(
                    self,
                    __mires_value: __MiresV,
                ) -> Self {
                    if let ::core::option::Option::Some(__mires_cb) =
                        ::mires_react::__private::IntoOptionalCallback::into_optional_callback(
                            __mires_value,
                        )
                    {
                        self.__mires_attr(#js_key, ::mires_react::__private::callback_to_js(__mires_cb))
                    } else {
                        self
                    }
                }
            }
        }
    }
}

fn is_f64_type(ty: &Type) -> bool {
    let Type::Path(tp) = unwrap_type_group(ty) else {
        return false;
    };
    tp.qself.is_none()
        && tp.path.segments.len() == 1
        && tp.path.segments[0].ident == "f64"
        && tp.path.segments[0].arguments.is_empty()
}

fn is_num_or_str_type(ty: &Type) -> bool {
    type_last_ident_matches(ty, "NumOrStr")
}

fn is_owned_string_type(ty: &Type) -> bool {
    let Type::Path(tp) = unwrap_type_group(ty) else {
        return false;
    };
    if tp.qself.is_some() {
        return false;
    }
    let segs: Vec<&syn::PathSegment> = tp.path.segments.iter().collect();
    match segs.as_slice() {
        [s] => s.ident == "String" && s.arguments.is_empty(),
        [a, b] => a.ident == "string" && b.ident == "String" && b.arguments.is_empty(),
        [a, b, c] => {
            (a.ident == "std" || a.ident == "alloc")
                && b.ident == "string"
                && c.ident == "String"
                && c.arguments.is_empty()
        }
        _ => false,
    }
}

/// Replaces elided reference lifetimes (`&str`, `&[T]`) with explicit named lifetimes so they are
/// valid inside generic bounds like `Into<Option<&'__mires_lt0 str>>`.
fn inject_elided_lifetimes(ty: &Type) -> (Vec<Lifetime>, Type) {
    let mut lifetimes = Vec::new();
    let rewritten = rewrite_elided_lt(ty, &mut lifetimes);
    (lifetimes, rewritten)
}

fn rewrite_elided_lt(ty: &Type, out: &mut Vec<Lifetime>) -> Type {
    match ty {
        Type::Reference(r) => {
            let mut r = r.clone();
            if r.lifetime.is_none() {
                let lt = Lifetime::new(&format!("'__mires_lt{}", out.len()), r.and_token.span());
                out.push(lt.clone());
                r.lifetime = Some(lt);
            }
            *r.elem = rewrite_elided_lt(&r.elem, out);
            Type::Reference(r)
        }
        Type::Path(tp) => {
            let mut tp = tp.clone();
            for seg in &mut tp.path.segments {
                if let PathArguments::AngleBracketed(ab) = &mut seg.arguments {
                    for arg in &mut ab.args {
                        if let GenericArgument::Type(inner) = arg {
                            *inner = rewrite_elided_lt(inner, out);
                        }
                    }
                }
            }
            Type::Path(tp)
        }
        Type::Tuple(t) => {
            let mut t = t.clone();
            for elem in &mut t.elems {
                *elem = rewrite_elided_lt(elem, out);
            }
            Type::Tuple(t)
        }
        Type::Slice(s) => {
            let mut s = s.clone();
            *s.elem = rewrite_elided_lt(&s.elem, out);
            Type::Slice(s)
        }
        Type::Array(a) => {
            let mut a = a.clone();
            *a.elem = rewrite_elided_lt(&a.elem, out);
            Type::Array(a)
        }
        Type::Paren(p) => {
            let mut p = p.clone();
            *p.elem = rewrite_elided_lt(&p.elem, out);
            Type::Paren(p)
        }
        Type::Group(g) => {
            let mut g = g.clone();
            *g.elem = rewrite_elided_lt(&g.elem, out);
            Type::Group(g)
        }
        other => other.clone(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn expand_ok(src: &str) -> String {
        let ts: TokenStream = src.parse().expect("input lexes");
        let expanded = expand_extern_components(ts).expect("extern_components! expands");
        syn::parse2::<syn::File>(expanded.clone()).expect("expansion parses as valid Rust");
        let text = expanded.to_string();
        assert!(
            !text.contains("unsafe"),
            "extern_components! must never emit `unsafe`:\n{text}"
        );
        text
    }

    fn expand_err(src: &str) -> String {
        let ts: TokenStream = src.parse().expect("input lexes");
        expand_extern_components(ts)
            .expect_err("expected extern_components! to fail")
            .to_string()
    }

    #[test]
    fn expands_named_default_compound_and_global_components() {
        let out = expand_ok(
            r#"
            module = "@mui/material";

            #[js(name = "Button")]
            pub fn MuiButton(
                variant: Option<&str>,
                disabled: Option<bool>,
                #[js(rename = "aria-label")]
                aria_label: Option<&str>,
                on_click: Option<Callback<MouseEvent>>,
                children: ReactNode,
            );

            #[js(default, module = "@mui/material/TextField")]
            pub fn TextField(label: &str, value: String) -> Element;

            #[js(name = "Dialog.Trigger", module = "@radix-ui/react-dialog")]
            pub fn DialogTrigger(as_child: Option<bool>, children: ReactNode);

            #[js(global, name = "LegacyWidget")]
            pub fn LegacyWidget(title: String);
            "#,
        );

        assert!(out.contains(r#"module = "@mui/material""#), "{out}");
        assert!(out.contains(r#"get = "Button""#), "{out}");
        assert!(out.contains(r#""variant""#), "{out}");
        assert!(out.contains(r#""disabled""#), "{out}");
        assert!(out.contains(r#""aria-label""#), "{out}");
        assert!(out.contains(r#""onClick""#), "{out}");
        assert!(out.contains("callback_to_js"), "{out}");
        assert!(
            out.contains(r#"module = "@mui/material/TextField""#),
            "{out}"
        );
        assert!(out.contains(r#"get = "default""#), "{out}");
        assert!(out.contains(r#"get = "Dialog.Trigger""#), "{out}");
        assert!(out.contains(r#""asChild""#), "{out}");
        assert!(out.contains(r#"get = "LegacyWidget" , global"#), "{out}");
        assert!(out.contains("pub fn as_component ()"), "{out}");
        assert!(out.contains("pub fn __mires_spread"), "{out}");
        assert!(out.contains("ssr_bailout ()"), "{out}");
        assert!(!out.contains("marshal_prop_val"), "{out}");
        assert!(out.contains("extern_prop_probe (& __mires_ep)"), "{out}");
        assert!(out.contains(". into_extern_prop (__mires_ep)"), "{out}");
        assert!(out.contains("__mires_spread_obj"), "{out}");
        assert!(out.contains("__MiresExtSlot_MuiButton"), "{out}");
        assert!(
            out.contains(":: mires_react :: __private :: obj1 (\"children\""),
            "{out}"
        );
        assert!(
            out.contains(":: mires_react :: __private :: obj2 (\"label\""),
            "{out}"
        );
        assert!(!out.contains("__mires_render_keyed_cached"), "{out}");
    }

    #[test]
    fn extern_components_pack_required_props_via_obj_helpers_and_zero_cell_probe() {
        let out = expand_ok(
            r#"
            module = "./widgets.js";

            pub fn Empty();
            pub fn Switcher(selected: String, pick: Callback<String>);
            pub fn Grid(data: JsValue, selected: String, pick: Callback<String>, dense: Option<bool>);
            pub fn Thirteen(
                p1: String, p2: String, p3: String, p4: String,
                p5: String, p6: String, p7: String, p8: String,
                p9: String, p10: String, p11: String, p12: String,
                p13: String,
            );
            "#,
        );

        assert!(
            out.contains(":: mires_react :: __private :: obj0 ()"),
            "{out}"
        );
        assert!(
            out.contains(":: mires_react :: __private :: obj2 (\"selected\" , self . __mires_r0 , \"pick\" , self . __mires_r1)"),
            "{out}"
        );
        assert!(
            out.contains(":: mires_react :: __private :: obj3 (\"data\" , self . __mires_r0 , \"selected\" , self . __mires_r1 , \"pick\" , self . __mires_r2)"),
            "{out}"
        );
        assert!(
            out.contains(
                "if let :: core :: option :: Option :: Some (__mires_ov) = self . __mires_o0"
            ),
            "{out}"
        );
        assert!(
            out.contains(":: mires_react :: __private :: obj12 (\"p1\""),
            "{out}"
        );
        assert!(
            out.contains("prop_set (& __mires_obj , \"p13\" , self . __mires_r12)"),
            "{out}"
        );
        assert!(
            out.contains("extern_prop_probe (& __mires_ep) . into_extern_prop (__mires_ep)"),
            "{out}"
        );
        assert!(!out.contains(". into_extern_prop ()"), "{out}");
    }

    #[test]
    fn extern_components_use_zero_boxing_numeric_props_and_wide_keyed_cache() {
        let out = expand_ok(
            r#"
            module = "charts";

            pub fn WideChart(
                width: f64,
                height: Option<f64>,
                a: String,
                b: String,
                c: String,
                d: String,
                e: String,
                f: String,
                g: String,
                h: String,
                i: String,
                j: String,
                k: String,
                l: String,
                m: String,
                n: String,
                o: String,
            );
            "#,
        );
        assert!(!out.contains("marshal_prop_val"), "{out}");
        assert!(out.contains("JsValue :: erase (__mires_num)"), "{out}");
        assert!(out.contains("extern_prop_probe"), "{out}");
        assert!(!out.contains("__mires_render_keyed_cached"), "{out}");
    }

    #[test]
    fn rejects_invalid_extern_components_syntax() {
        assert!(expand_err(r#"#[js(default)] pub fn Orphan();"#)
            .contains("requires a `module = \"..\"` specifier"));
        assert!(
            expand_err(r#"module = "lib"; #[js(default, name = "X")] pub fn Both();"#)
                .contains("cannot combine `name = \"..\"` and `default`")
        );
        assert!(
            expand_err(r#"module = "lib"; #[js(global, module = "x")] pub fn Both();"#)
                .contains("cannot combine `global`")
        );
        assert!(
            expand_err(r#"module = "lib"; pub fn Bad(key: String);"#).contains("`key` is reserved")
        );
        assert!(expand_err(r#"module = "lib"; pub fn Bad() -> u32;"#).contains("return `Element`"));
        assert!(
            expand_err(r#"module = "lib"; #[props(bogus)] pub fn Bad();"#)
                .contains("unknown `#[props(...)]` mixin")
        );
        assert!(expand_err(r#"module = "lib"; pub fn Bad<'a>(x: &'a str);"#)
            .contains("does not support lifetime parameters"));
    }

    #[test]
    fn extern_components_support_generics_mixins_class_alias_and_extra_attrs() {
        let out = expand_ok(
            r#"
            module = "@radix-ui/react-dialog";

            #[props(html = "button")]
            pub fn Trigger(as_child: Option<bool>, children: Option<ReactNode>);

            #[props(svg)]
            pub fn Icon(size: Option<NumOrStr>);

            pub fn Table<T: Clone>(
                data: Vec<T>,
                class_name: Option<String>,
                on_select: Option<Callback<T>>,
            );
            "#,
        );
        // Trigger gains HTML button mixin props + class alias + __mires_attr.
        assert!(out.contains("pub fn disabled"), "{out}");
        assert!(out.contains("pub fn on_pointer_down"), "{out}");
        assert!(out.contains("pub fn aria_expanded"), "{out}");
        assert!(out.contains("pub fn __mires_attr"), "{out}");
        // Icon gains SVG mixin props.
        assert!(out.contains("pub fn view_box"), "{out}");
        assert!(out.contains("pub fn stroke_width"), "{out}");
        // Table preserves `<T: Clone>`, `class` alias for `class_name`, and `where T: 'static` on Callback<T>.
        assert!(
            out.contains("pub struct __MiresExtBuilder_Table < T"),
            "{out}"
        );
        assert!(out.contains("where T : Clone"), "{out}");
        assert!(out.contains("pub fn class"), "{out}");
        assert!(out.contains("pub fn __mires_lit_class"), "{out}");
        assert!(out.contains("where T : 'static"), "{out}");
    }
}
