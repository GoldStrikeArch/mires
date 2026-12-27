//! Shared prop-shape, generic-parameter, slot-layout, and identifier helpers for
//! `#[component]`, `extern_components!`, `rsx!`, and SSR codegen.

use proc_macro2::TokenStream;
use quote::{format_ident, quote};
use syn::parse::{Parse, ParseStream};
use syn::punctuated::Punctuated;
use syn::spanned::Spanned;
use syn::{GenericArgument, Ident, Lifetime, LitStr, PathArguments, Token, Type};

/// Maximum number of inline key/value pairs packed via `obj0..=obj12` before spilling to `prop_set`.
pub(crate) const MAX_INLINE_OBJ_ENTRIES: usize = 12;

/// Strips any leading `r#` raw-identifier prefix from `ident`.
pub(crate) fn strip_raw_ident(ident: &Ident) -> String {
    let raw = ident.to_string();
    raw.strip_prefix("r#").unwrap_or(&raw).to_owned()
}

/// Unwraps any invisible `Type::Group` delimiters around `ty`.
pub(crate) fn unwrap_type_group(mut ty: &Type) -> &Type {
    while let Type::Group(group) = ty {
        ty = &group.elem;
    }
    ty
}

/// Returns `true` when `ty` names `String` (`String`, `string::String`, `std::string::String`,
/// or `alloc::string::String`).
pub(crate) fn is_owned_string_type(ty: &Type) -> bool {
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

/// Returns `true` when `ty` names `ReactNode` (bare or qualified through `mires_react`/`crate`).
pub(crate) fn is_react_node_type(ty: &Type) -> bool {
    let Type::Path(tp) = unwrap_type_group(ty) else {
        return false;
    };
    if tp.qself.is_some() {
        return false;
    }
    let segs: Vec<&syn::PathSegment> = tp.path.segments.iter().collect();
    match segs.as_slice() {
        [s] => s.ident == "ReactNode" && s.arguments.is_empty(),
        [a, b] => {
            matches!(
                a.ident.to_string().as_str(),
                "mires_react" | "crate" | "element" | "prelude"
            ) && b.ident == "ReactNode"
                && b.arguments.is_empty()
        }
        [a, b, c] => {
            matches!(a.ident.to_string().as_str(), "mires_react" | "crate")
                && matches!(
                    b.ident.to_string().as_str(),
                    "element" | "prelude" | "__private"
                )
                && c.ident == "ReactNode"
                && c.arguments.is_empty()
        }
        _ => false,
    }
}

/// Returns `true` when `ty` is a non-primitive path type that is not a bare generic type
/// parameter of `generics`.
///
/// Used ONLY by `__MiresClosureBuilder_*` and `__MiresClosure0Builder_*` (never on main prop
/// setters, which stay concretely typed to preserve Rust expected-type inference and coercions).
/// Only such path types can resolve to `mires_react::Callback<T>` (including bare `Callback`,
/// `Callback<T>`, qualified paths, and type aliases), `JsCallback`, or `JsFn`. Non-path types
/// (`fn(...)`, `&T`, tuples, arrays, slices), built-in scalar primitives (`bool`, `i32`, ...), and
/// bare generic parameters `T` forward directly so fn-pointer closure coercions (`|x| x + 1` ->
/// `fn(i32) -> i32`) keep working.
pub(crate) fn supports_component_callback_trait(ty: &Type, generics: &ParsedGenerics) -> bool {
    let unwrapped = unwrap_type_group(ty);
    let Type::Path(tp) = unwrapped else {
        return false;
    };
    if tp.qself.is_some() {
        return false;
    }
    !is_non_string_primitive(unwrapped) && !generics.is_bare_type_param(unwrapped)
}

/// Returns `true` for scalar Rust primitives (`bool`, `char`, integers, floats) that never
/// implement `From<&str>`, allowing string-literal setter views to emit direct parameter types so
/// passing a string literal reports `expected <ty>, found &str` instead of a `From<&str>` bound.
pub(crate) fn is_non_string_primitive(ty: &Type) -> bool {
    let Type::Path(tp) = unwrap_type_group(ty) else {
        return false;
    };
    if tp.qself.is_some() || tp.path.leading_colon.is_some() || tp.path.segments.len() != 1 {
        return false;
    }
    let seg = &tp.path.segments[0];
    seg.arguments.is_empty()
        && matches!(
            seg.ident.to_string().as_str(),
            "bool"
                | "char"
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
        )
}

/// Returns `true` when `expr` (unwrapping parentheses and invisible groups) is a synchronous
/// 1-argument closure (`|x| ...` or `move |x| ...`).
pub(crate) fn is_single_arg_closure_expr(mut expr: &syn::Expr) -> bool {
    loop {
        match expr {
            syn::Expr::Closure(closure) => {
                return closure.inputs.len() == 1 && closure.asyncness.is_none();
            }
            syn::Expr::Group(group) => expr = &group.expr,
            syn::Expr::Paren(paren) => expr = &paren.expr,
            _ => return false,
        }
    }
}

/// Returns `true` when `expr` (unwrapping parentheses and invisible groups) is a synchronous
/// 0-argument closure (`|| ...` or `move || ...`).
pub(crate) fn is_zero_arg_closure_expr(mut expr: &syn::Expr) -> bool {
    loop {
        match expr {
            syn::Expr::Closure(closure) => {
                return closure.inputs.is_empty() && closure.asyncness.is_none();
            }
            syn::Expr::Group(group) => expr = &group.expr,
            syn::Expr::Paren(paren) => expr = &paren.expr,
            _ => return false,
        }
    }
}

/// If `ty` is `Option<T>` (bare or `option::Option` / `core::option::Option` / `std::option::Option`),
/// returns `Some(&T)`.
pub(crate) fn option_inner_type(ty: &Type) -> Option<&Type> {
    let Type::Path(type_path) = unwrap_type_group(ty) else {
        return None;
    };
    if type_path.qself.is_some() {
        return None;
    }
    let segments: Vec<&syn::PathSegment> = type_path.path.segments.iter().collect();
    let matches_path = match segments.as_slice() {
        [seg] => seg.ident == "Option",
        [a, b] => a.ident == "option" && b.ident == "Option",
        [a, b, c] => {
            (a.ident == "core" || a.ident == "std") && b.ident == "option" && c.ident == "Option"
        }
        _ => false,
    };
    if !matches_path {
        return None;
    }
    let last = segments.last()?;
    let PathArguments::AngleBracketed(args) = &last.arguments else {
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

/// HTML/SVG prop mixin category shared by `extern_components!` and `#[component]` rest props.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum PropsMixin {
    Html(Option<String>),
    Svg,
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

pub(crate) fn parse_props_mixin_list(input: ParseStream<'_>) -> syn::Result<Vec<PropsMixin>> {
    let mut out = Vec::new();
    for entry in Punctuated::<PropsMixin, Token![,]>::parse_terminated(input)? {
        out.push(entry);
    }
    Ok(out)
}

/// JavaScript prop-key renaming strategy shared by `#[component(export)]` and `extern_components!`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RenameProps {
    CamelCase,
    None,
}

impl RenameProps {
    pub(crate) fn parse_lit(lit: &LitStr) -> syn::Result<Self> {
        match lit.value().as_str() {
            "camelCase" => Ok(Self::CamelCase),
            "snake_case" | "none" => Ok(Self::None),
            other => Err(syn::Error::new(
                lit.span(),
                format!(
                    "unknown `rename_props` value `{other}`; expected `\"camelCase\"`, \
                     `\"snake_case\"`, or `\"none\"`"
                ),
            )),
        }
    }
}

/// Parsed generic type/const parameters and normalized `where` predicates shared by `#[component]`
/// and `extern_components!`.
pub(crate) struct ParsedGenerics {
    type_params: Vec<syn::TypeParam>,
    const_params: Vec<syn::ConstParam>,
    where_preds: Vec<syn::WherePredicate>,
}

impl ParsedGenerics {
    pub(crate) fn from_syn(generics: &syn::Generics, lifetime_error: &str) -> syn::Result<Self> {
        let mut type_params = Vec::new();
        let mut const_params = Vec::new();
        let mut where_preds: Vec<syn::WherePredicate> = Vec::new();
        for param in &generics.params {
            match param {
                syn::GenericParam::Lifetime(lt) => {
                    return Err(syn::Error::new(lt.span(), lifetime_error));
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

    pub(crate) fn is_empty(&self) -> bool {
        self.type_params.is_empty() && self.const_params.is_empty()
    }

    pub(crate) fn decl_tokens(&self) -> TokenStream {
        self.builder_decl_tokens(core::iter::empty())
    }

    pub(crate) fn arg_tokens(&self) -> TokenStream {
        self.builder_args_tokens(core::iter::empty())
    }

    pub(crate) fn turbofish_tokens(&self) -> TokenStream {
        if self.is_empty() {
            return quote! {};
        }
        let args = self.arg_tokens();
        quote! { ::#args }
    }

    pub(crate) fn where_clause_tokens(&self) -> TokenStream {
        if self.where_preds.is_empty() {
            return quote! {};
        }
        let preds = &self.where_preds;
        quote! { where #(#preds,)* }
    }

    pub(crate) fn where_clause_with(&self, extra: &[TokenStream]) -> TokenStream {
        if self.where_preds.is_empty() && extra.is_empty() {
            return quote! {};
        }
        let preds = &self.where_preds;
        quote! { where #(#preds,)* #(#extra,)* }
    }

    pub(crate) fn static_bounds(&self) -> Vec<TokenStream> {
        self.type_params
            .iter()
            .map(|tp| {
                let id = &tp.ident;
                quote! { #id: 'static }
            })
            .collect()
    }

    pub(crate) fn is_bare_type_param(&self, ty: &Type) -> bool {
        if self.type_params.is_empty() {
            return false;
        }
        let Type::Path(tp) = unwrap_type_group(ty) else {
            return false;
        };
        tp.qself.is_none()
            && tp.path.leading_colon.is_none()
            && tp.path.segments.len() == 1
            && tp.path.segments[0].arguments.is_empty()
            && self
                .type_params
                .iter()
                .any(|param| param.ident == tp.path.segments[0].ident)
    }

    pub(crate) fn mentions_type_param(&self, ty: &Type) -> bool {
        if self.type_params.is_empty() {
            return false;
        }
        let mut stack: Vec<&Type> = vec![ty];
        while let Some(cur) = stack.pop() {
            match cur {
                Type::Path(tp) => {
                    if let Some(qself) = &tp.qself {
                        stack.push(&qself.ty);
                    }
                    if tp.qself.is_none()
                        && tp.path.leading_colon.is_none()
                        && tp.path.segments.len() == 1
                        && tp.path.segments[0].arguments.is_empty()
                        && self
                            .type_params
                            .iter()
                            .any(|param| param.ident == tp.path.segments[0].ident)
                    {
                        return true;
                    }
                    for seg in &tp.path.segments {
                        match &seg.arguments {
                            PathArguments::None => {}
                            PathArguments::AngleBracketed(ab) => {
                                for arg in &ab.args {
                                    match arg {
                                        GenericArgument::Type(inner) => stack.push(inner),
                                        GenericArgument::AssocType(assoc) => stack.push(&assoc.ty),
                                        _ => {}
                                    }
                                }
                            }
                            PathArguments::Parenthesized(p) => {
                                for input in &p.inputs {
                                    stack.push(input);
                                }
                                if let syn::ReturnType::Type(_, ret) = &p.output {
                                    stack.push(ret);
                                }
                            }
                        }
                    }
                }
                Type::Reference(r) => stack.push(&r.elem),
                Type::Tuple(t) => stack.extend(t.elems.iter()),
                Type::Slice(s) => stack.push(&s.elem),
                Type::Array(a) => stack.push(&a.elem),
                Type::Paren(p) => stack.push(&p.elem),
                Type::Group(g) => stack.push(&g.elem),
                Type::Ptr(p) => stack.push(&p.elem),
                Type::BareFn(f) => {
                    for arg in &f.inputs {
                        stack.push(&arg.ty);
                    }
                    if let syn::ReturnType::Type(_, ret) = &f.output {
                        stack.push(ret);
                    }
                }
                _ => {}
            }
        }
        false
    }

    pub(crate) fn callback_static_where_clause(&self, payload_ty: &Type) -> TokenStream {
        if self.mentions_type_param(payload_ty) {
            quote! { where #payload_ty: 'static }
        } else {
            quote! {}
        }
    }

    pub(crate) fn phantom_ty(&self) -> TokenStream {
        let t_ids = self.type_params.iter().map(|t| &t.ident);
        quote! { ::core::marker::PhantomData<fn() -> (#(#t_ids,)*)> }
    }

    pub(crate) fn builder_decl_tokens<'a>(
        &self,
        req_type_params: impl IntoIterator<Item = &'a Ident>,
    ) -> TokenStream {
        self.builder_decl_tokens_inner(None, req_type_params)
    }

    pub(crate) fn builder_decl_tokens_with_lt<'a>(
        &self,
        lt: &Lifetime,
        req_type_params: impl IntoIterator<Item = &'a Ident>,
    ) -> TokenStream {
        self.builder_decl_tokens_inner(Some(lt), req_type_params)
    }

    fn builder_decl_tokens_inner<'a>(
        &self,
        lt: Option<&Lifetime>,
        req_type_params: impl IntoIterator<Item = &'a Ident>,
    ) -> TokenStream {
        let mut items: Vec<TokenStream> = Vec::with_capacity(
            self.type_params.len() + self.const_params.len() + usize::from(lt.is_some()),
        );
        if let Some(lt) = lt {
            items.push(quote! { #lt });
        }
        for tp in &self.type_params {
            items.push(quote! { #tp });
        }
        for rp in req_type_params {
            items.push(quote! { #rp });
        }
        for cp in &self.const_params {
            items.push(quote! { #cp });
        }
        if items.is_empty() {
            return quote! {};
        }
        quote! { <#(#items),*> }
    }

    pub(crate) fn builder_args_tokens(
        &self,
        req_args: impl IntoIterator<Item = TokenStream>,
    ) -> TokenStream {
        let mut items: Vec<TokenStream> =
            Vec::with_capacity(self.type_params.len() + self.const_params.len());
        for tp in &self.type_params {
            let id = &tp.ident;
            items.push(quote! { #id });
        }
        items.extend(req_args);
        for cp in &self.const_params {
            let id = &cp.ident;
            items.push(quote! { #id });
        }
        if items.is_empty() {
            return quote! {};
        }
        quote! { <#(#items),*> }
    }
}

/// Default-value specification from `#[prop(default)]` or `#[prop(default = <expr>)]`.
pub(crate) enum PropDefault {
    DefaultTrait,
    Expr(syn::Expr),
}

impl PropDefault {
    pub(crate) fn value_tokens(&self) -> TokenStream {
        match self {
            Self::DefaultTrait => quote! { ::core::default::Default::default() },
            Self::Expr(expr) => quote! { (#expr) },
        }
    }

    pub(crate) fn unwrap_or_tokens(&self, option_expr: TokenStream) -> TokenStream {
        match self {
            Self::DefaultTrait => quote! { #option_expr.unwrap_or_default() },
            Self::Expr(expr) => quote! { #option_expr.unwrap_or_else(|| #expr) },
        }
    }
}

/// Algebraic classification of a component prop's type and optionality.
pub(crate) enum PropShape {
    Required(Type),
    Optional {
        inner: Type,
        default: Option<PropDefault>,
    },
    Defaulted {
        ty: Type,
        default: PropDefault,
    },
}

impl PropShape {
    pub(crate) fn from_type(ty: Type, default: Option<PropDefault>) -> Self {
        if let Some(inner) = option_inner_type(&ty).cloned() {
            Self::Optional { inner, default }
        } else if let Some(default) = default {
            Self::Defaulted { ty, default }
        } else {
            Self::Required(ty)
        }
    }

    pub(crate) fn is_optional(&self) -> bool {
        !matches!(self, Self::Required(_))
    }

    /// Returns the underlying value type (`T` for `T`, `Option<T>`, or defaulted `T`).
    #[cfg(feature = "ssr")]
    pub(crate) fn value_type(&self) -> &Type {
        match self {
            Self::Required(ty) | Self::Defaulted { ty, .. } => ty,
            Self::Optional { inner, .. } => inner,
        }
    }

    /// Emits the Rust parameter type (`T` for required/defaulted, `::core::option::Option<T>` for optional).
    pub(crate) fn rust_ty_tokens(&self) -> TokenStream {
        match self {
            Self::Required(ty) | Self::Defaulted { ty, .. } => quote! { #ty },
            Self::Optional { inner, .. } => quote! { ::core::option::Option<#inner> },
        }
    }
}

/// Builder slot assignment indexed 1:1 with component parameters.
pub(crate) enum ParamSlot {
    Required {
        slot_idx: usize,
        field: Ident,
        type_param: Ident,
    },
    Optional {
        slot_idx: usize,
        field: Ident,
    },
}

impl ParamSlot {
    pub(crate) fn build_slots<'a>(
        params: impl IntoIterator<Item = (&'a Ident, &'a PropShape)>,
    ) -> Vec<Self> {
        Self::build_slots_by_optionality(
            params
                .into_iter()
                .map(|(ident, shape)| (ident, shape.is_optional())),
        )
    }

    pub(crate) fn build_slots_by_optionality<'a>(
        params: impl IntoIterator<Item = (&'a Ident, bool)>,
    ) -> Vec<Self> {
        let mut req_idx = 0_usize;
        let mut opt_idx = 0_usize;
        params
            .into_iter()
            .map(|(ident, is_optional)| {
                if is_optional {
                    let slot_idx = opt_idx;
                    opt_idx += 1;
                    Self::Optional {
                        slot_idx,
                        field: ident.clone(),
                    }
                } else {
                    let slot_idx = req_idx;
                    req_idx += 1;
                    Self::Required {
                        slot_idx,
                        field: ident.clone(),
                        type_param: format_ident!("__MiresReq{slot_idx}"),
                    }
                }
            })
            .collect()
    }

    pub(crate) fn is_required(&self) -> bool {
        matches!(self, Self::Required { .. })
    }

    pub(crate) fn required_type_param(&self) -> Option<&Ident> {
        match self {
            Self::Required { type_param, .. } => Some(type_param),
            Self::Optional { .. } => None,
        }
    }

    /// Returns the internal builder storage field identifier used by `extern_components!`
    /// (`__mires_r{slot_idx}` for required props, `__mires_o{slot_idx}` for optional props).
    pub(crate) fn extern_storage_field(&self) -> Ident {
        match self {
            Self::Required { slot_idx, .. } => format_ident!("__mires_r{slot_idx}"),
            Self::Optional { slot_idx, .. } => format_ident!("__mires_o{slot_idx}"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strip_raw_ident_and_rename_props_parse() {
        let raw = Ident::new_raw("type", proc_macro2::Span::call_site());
        assert_eq!(strip_raw_ident(&raw), "type");
        let plain = Ident::new("title", proc_macro2::Span::call_site());
        assert_eq!(strip_raw_ident(&plain), "title");

        assert_eq!(
            RenameProps::parse_lit(&LitStr::new("camelCase", proc_macro2::Span::call_site()))
                .expect("camelCase"),
            RenameProps::CamelCase
        );
        assert_eq!(
            RenameProps::parse_lit(&LitStr::new("snake_case", proc_macro2::Span::call_site()))
                .expect("snake_case"),
            RenameProps::None
        );
        assert_eq!(
            RenameProps::parse_lit(&LitStr::new("none", proc_macro2::Span::call_site()))
                .expect("none"),
            RenameProps::None
        );
        assert!(
            RenameProps::parse_lit(&LitStr::new("PascalCase", proc_macro2::Span::call_site()))
                .is_err()
        );
    }

    #[test]
    fn prop_shape_and_param_slot_layout_match_1_to_1() {
        let req_ty: Type = syn::parse_quote!(String);
        let opt_ty: Type = syn::parse_quote!(core::option::Option<i32>);
        let def_ty: Type = syn::parse_quote!(bool);

        let shapes = [
            PropShape::from_type(req_ty, None),
            PropShape::from_type(opt_ty, None),
            PropShape::from_type(def_ty, Some(PropDefault::DefaultTrait)),
        ];
        assert!(matches!(shapes[0], PropShape::Required(_)));
        assert!(matches!(
            shapes[1],
            PropShape::Optional { default: None, .. }
        ));
        assert!(matches!(shapes[2], PropShape::Defaulted { .. }));

        let idents = [
            format_ident!("title"),
            format_ident!("count"),
            format_ident!("active"),
        ];
        let slots = ParamSlot::build_slots(idents.iter().zip(shapes.iter()));
        assert_eq!(slots.len(), 3);
        assert!(matches!(
            &slots[0],
            ParamSlot::Required {
                slot_idx: 0,
                field,
                type_param,
            } if field == "title" && type_param == "__MiresReq0"
        ));
        assert!(matches!(
            &slots[1],
            ParamSlot::Optional {
                slot_idx: 0,
                field,
            } if field == "count"
        ));
        assert!(matches!(
            &slots[2],
            ParamSlot::Optional {
                slot_idx: 1,
                field,
            } if field == "active"
        ));
        assert_eq!(slots[0].extern_storage_field().to_string(), "__mires_r0");
        assert_eq!(slots[1].extern_storage_field().to_string(), "__mires_o0");
        assert_eq!(slots[2].extern_storage_field().to_string(), "__mires_o1");
    }

    #[test]
    fn supports_component_callback_trait_classifies_by_type_category_not_name() {
        let generics = ParsedGenerics::from_syn(&syn::parse_quote!(<T, U>), "no lifetimes")
            .expect("parse generics");

        // Any non-primitive path type (including bare `Callback`, qualified `Callback`, type
        // aliases, `String`, user structs, and `Callback<T>`) uses type-based trait dispatch.
        for ty in [
            syn::parse_quote!(Callback),
            syn::parse_quote!(Callback<()>),
            syn::parse_quote!(Callback<i32>),
            syn::parse_quote!(Callback<T>),
            syn::parse_quote!(mires_react::Callback),
            syn::parse_quote!(MyCallbackAlias),
            syn::parse_quote!(user::Callback<i32>),
            syn::parse_quote!(String),
        ] {
            assert!(
                supports_component_callback_trait(&ty, &generics),
                "expected trait dispatch for {}",
                quote!(#ty)
            );
        }

        // Built-in primitives, non-path types (fn pointers, refs, tuples, arrays), and bare
        // generic type parameters keep direct parameter types for coercion and inference.
        for ty in [
            syn::parse_quote!(i32),
            syn::parse_quote!(bool),
            syn::parse_quote!(f64),
            syn::parse_quote!(fn(i32) -> i32),
            syn::parse_quote!(&'static str),
            syn::parse_quote!((i32, i32)),
            syn::parse_quote!([u8; 4]),
            syn::parse_quote!(T),
            syn::parse_quote!(U),
        ] {
            assert!(
                !supports_component_callback_trait(&ty, &generics),
                "expected direct parameter for {}",
                quote!(#ty)
            );
        }
    }
}
