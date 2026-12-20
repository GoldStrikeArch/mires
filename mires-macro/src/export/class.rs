//! Inherent `impl` JS class expansion: constructors, methods, getters/setters, and static ops.

use std::collections::BTreeSet;

use mires_marker_abi::export::{
    try_encode_class_drop_with_suffix, try_encode_class_export, try_encode_default_export,
    ClassExportOp, ExportSection, RenameRule, EXPORT_OUT_SECTION,
};
use proc_macro2::{Span, TokenStream};
use quote::{format_ident, quote};
use syn::{
    spanned::Spanned, Attribute, FnArg, GenericArgument, Ident, ImplItem, ImplItemFn, ItemImpl,
    PathArguments, ReturnType, Type, Visibility,
};

use crate::attr_common::{rt_support_path, strip_raw_ident, unwrap_type_group};

use super::attrs::{
    validate_js_export_ident, validate_js_method_ident, ImplExportSpec, MethodAccessor,
    MethodExportMode,
};
use super::func::{
    prepare_wrapper_params, prepare_wrapper_return, validate_export_fn_signature, ParamMode,
};
use super::{doc_attrs, reject_non_lifetime_generics};

/// How an exported `impl` method returns a newly boxed class handle, if at all.
pub(super) enum CtorReturn {
    Direct,
    Optional(Box<Type>),
    Fallible(Box<Type>),
}

/// Classification of an exported `pub fn` inside a `#[js_export] impl` block.
pub(super) enum ClassMethodKind {
    Ctor(CtorReturn),
    Ref,
    Mut,
    Getter,
    Setter,
    Owned,
    AsyncOwned,
    StaticCtor(CtorReturn),
    StaticOptCtor(Box<Type>),
    Static,
    AsyncStatic,
    AsyncStaticCtor(CtorReturn),
}

/// Deduplication key for synthesized JS class members so borrowed/consuming instance methods,
/// getters/setters, or static constructors/methods cannot silently collide on the same JS class
/// property.
#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(super) enum ClassMemberKey {
    Ctor,
    Instance(String),
    Getter(String),
    Setter(String),
    Static(String),
}

/// Inserts `key` into `seen`, allowing `Getter(name)` and `Setter(name)` to coexist while
/// rejecting duplicates or collisions with an `Instance(name)` method.
pub(super) fn insert_class_member(
    seen: &mut BTreeSet<ClassMemberKey>,
    key: ClassMemberKey,
) -> bool {
    let conflict = match &key {
        ClassMemberKey::Instance(name) => {
            seen.contains(&ClassMemberKey::Getter(name.clone()))
                || seen.contains(&ClassMemberKey::Setter(name.clone()))
        }
        ClassMemberKey::Getter(name) | ClassMemberKey::Setter(name) => {
            seen.contains(&ClassMemberKey::Instance(name.clone()))
        }
        ClassMemberKey::Ctor | ClassMemberKey::Static(_) => false,
    };
    if conflict {
        return false;
    }
    seen.insert(key)
}

/// Shared class-level context threaded through method wrapper generation.
pub(super) struct ClassContext<'a> {
    pub(super) class_name: &'a str,
    pub(super) wire_class_name: &'a str,
    pub(super) self_ident: &'a Ident,
    pub(super) self_ty: &'a Type,
    pub(super) rt: &'a TokenStream,
    pub(super) rename_all: Option<RenameRule>,
    pub(super) section: &'a ExportSection,
    pub(super) export_section: &'a str,
}

fn impl_drop_disambiguator(seen_members: &BTreeSet<ClassMemberKey>) -> String {
    // Deterministic 64-bit FNV-1a over the sorted exported member keys of this `impl` block.
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    let mut mix = |bytes: &[u8]| {
        for &b in bytes {
            hash ^= u64::from(b);
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
        hash ^= 0xff;
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    };
    for key in seen_members {
        match key {
            ClassMemberKey::Ctor => mix(b"ctor"),
            ClassMemberKey::Instance(n) => {
                mix(b"m");
                mix(n.as_bytes());
            }
            ClassMemberKey::Getter(n) => {
                mix(b"g");
                mix(n.as_bytes());
            }
            ClassMemberKey::Setter(n) => {
                mix(b"s");
                mix(n.as_bytes());
            }
            ClassMemberKey::Static(n) => {
                mix(b"st");
                mix(n.as_bytes());
            }
        }
    }
    format!("{hash:016x}")
}

/// Expands `#[js_export]` on an inherent `impl` block into a JS class wrapper table on `cfg(mires)`.
pub(super) fn expand_export_impl(
    spec: ImplExportSpec,
    mut item_impl: ItemImpl,
) -> syn::Result<TokenStream> {
    if item_impl.trait_.is_some() {
        return Err(syn::Error::new(
            item_impl.span(),
            "`#[js_export]` only supports inherent `impl` blocks, not trait implementations",
        ));
    }
    if !item_impl.generics.params.is_empty() || item_impl.generics.where_clause.is_some() {
        return Err(syn::Error::new(
            item_impl.generics.span(),
            "`#[js_export]` does not support generic `impl` blocks",
        ));
    }

    let self_ty = item_impl.self_ty.as_ref().clone();
    let self_ident = extract_impl_self_ident(&self_ty)?;
    let class_name = match spec.name {
        Some(name) => name,
        None => {
            let name = self_ident.to_string();
            validate_js_export_ident(&name, self_ident.span())?;
            name
        }
    };
    let wire_class_name = if spec.is_default {
        try_encode_default_export(&class_name)
            .map_err(|err| syn::Error::new(self_ident.span(), err))?
    } else {
        class_name.clone()
    };

    let rt = rt_support_path(spec.crate_path.as_ref());
    let export_section = spec.section.encode();
    let ctx = ClassContext {
        class_name: &class_name,
        wire_class_name: &wire_class_name,
        self_ident: &self_ident,
        self_ty: &self_ty,
        rt: &rt,
        rename_all: spec.rename_all,
        section: &spec.section,
        export_section: &export_section,
    };
    let mut seen_members = BTreeSet::new();

    let mut method_wrappers = Vec::new();
    for (idx, item) in item_impl.items.iter_mut().enumerate() {
        let ImplItem::Fn(method) = item else {
            continue;
        };
        let method_mode = take_method_export_attr(&mut method.attrs)?;
        if !matches!(method.vis, Visibility::Public(_)) {
            if let Some((span, _)) = method_mode {
                return Err(syn::Error::new(
                    span,
                    "cannot apply `#[js_export]` to a non-`pub` method; mark the method `pub` or \
                     remove `#[js_export]`",
                ));
            }
            continue;
        }
        let (js_name_override, accessor, method_unchecked) = match method_mode {
            Some((_, MethodExportMode::Skip)) => continue,
            Some((
                _,
                MethodExportMode::Export {
                    name,
                    accessor,
                    unchecked,
                },
            )) => (name, accessor, unchecked),
            None => (None, None, false),
        };
        method.attrs.push(syn::parse_quote! {
            #[allow(
                clippy::needless_pass_by_value,
                reason = "JavaScript boundary exports take owned arguments by value"
            )]
        });
        let wrapper = build_class_method_wrapper(
            idx,
            method,
            js_name_override,
            accessor,
            method_unchecked,
            &ctx,
            &mut seen_members,
        )?;
        method_wrappers.push(wrapper);
    }

    // Emit the canonical `__mires_cls$<Class>$__drop` symbol on an `impl` block that defines the
    // constructor (or has no exported methods); otherwise suffix the drop symbol deterministically
    // from this `impl`'s exported member set so multiple `#[js_export] impl Foo` blocks in the
    // same crate never collide on `export_name`.
    let drop_export_name =
        if seen_members.contains(&ClassMemberKey::Ctor) || seen_members.is_empty() {
            try_encode_class_export(&wire_class_name, ClassExportOp::Drop)
        } else {
            let suffix = impl_drop_disambiguator(&seen_members);
            try_encode_class_drop_with_suffix(&wire_class_name, &suffix)
        }
        .map_err(|err| syn::Error::new(self_ident.span(), err))?;

    let impl_docs = doc_attrs(&item_impl.attrs);

    Ok(quote! {
        #item_impl

        #[allow(unexpected_cfgs, reason = "mires target cfg is supplied by cargo-mires")]
        const _: () = {
            #[cfg(mires)]
            const _: () = {
                #(#impl_docs)*
                #[unsafe(export_name = #drop_export_name)]
                #[unsafe(link_section = #export_section)]
                fn __mires_cls_drop(__mires_ptr: #rt::HostBox<#self_ty>) {
                    __mires_ptr.drop_now();
                }

                #(#method_wrappers)*
            };
        };
    })
}

/// Extracts the concrete struct identifier from `impl MyType`.
pub(super) fn extract_impl_self_ident(self_ty: &Type) -> syn::Result<Ident> {
    let Type::Path(type_path) = unwrap_type_group(self_ty) else {
        return Err(syn::Error::new(
            self_ty.span(),
            "`#[js_export]` requires an inherent `impl` on a concrete named struct type",
        ));
    };
    if type_path.qself.is_some() {
        return Err(syn::Error::new(
            self_ty.span(),
            "`#[js_export]` requires an inherent `impl` on a concrete named struct type",
        ));
    }
    let Some(last) = type_path.path.segments.last() else {
        return Err(syn::Error::new(
            self_ty.span(),
            "`#[js_export]` requires an inherent `impl` on a concrete named struct type",
        ));
    };
    if !matches!(last.arguments, PathArguments::None) {
        return Err(syn::Error::new(
            last.arguments.span(),
            "`#[js_export]` does not support generic struct types on `impl` blocks",
        ));
    }
    Ok(last.ident.clone())
}

/// Removes and parses an optional method-level `#[js_export(..)]` attribute from `attrs`.
pub(super) fn take_method_export_attr(
    attrs: &mut Vec<Attribute>,
) -> syn::Result<Option<(Span, MethodExportMode)>> {
    let mut found: Option<(Span, MethodExportMode)> = None;
    let mut kept = Vec::with_capacity(attrs.len());
    for attr in attrs.drain(..) {
        let is_js_export = attr
            .path()
            .segments
            .last()
            .is_some_and(|seg| seg.ident == "js_export");
        if !is_js_export {
            kept.push(attr);
            continue;
        }
        if found.is_some() {
            return Err(syn::Error::new(
                attr.span(),
                "duplicate `#[js_export]` attribute on method",
            ));
        }
        let parsed = match &attr.meta {
            syn::Meta::Path(_) => MethodExportMode::Export {
                name: None,
                accessor: None,
                unchecked: false,
            },
            _ => attr.parse_args::<MethodExportMode>()?,
        };
        found = Some((attr.span(), parsed));
    }
    *attrs = kept;
    Ok(found)
}

/// Whether `output` is the Rust unit return type (`()` or omitted).
pub(super) fn is_unit_return(output: &ReturnType) -> bool {
    match output {
        ReturnType::Default => true,
        ReturnType::Type(_, ty) => {
            matches!(unwrap_type_group(ty), Type::Tuple(tuple) if tuple.elems.is_empty())
        }
    }
}

/// Resolves the exported JavaScript method or accessor property name inside `#[js_export] impl`.
pub(super) fn resolve_class_method_name(
    method_ident: &Ident,
    js_name_override: Option<String>,
    accessor: Option<MethodAccessor>,
    rename_all: Option<RenameRule>,
) -> syn::Result<String> {
    if let Some(name) = js_name_override {
        return Ok(name);
    }
    let raw_name = strip_raw_ident(method_ident);
    let base_name = match accessor {
        Some(MethodAccessor::Setter) => raw_name
            .strip_prefix("set_")
            .filter(|rest| !rest.is_empty())
            .unwrap_or(&raw_name),
        _ => raw_name.as_str(),
    };
    let name = match rename_all {
        Some(rule) if accessor.is_some() || base_name != "new" => rule.apply(base_name),
        _ => base_name.to_owned(),
    };
    validate_js_method_ident(&name, method_ident.span())?;
    Ok(name)
}

/// Validates and classifies a `#[js_export(getter)]` or `#[js_export(setter)]` method signature.
pub(super) fn classify_accessor_method(
    method: &ImplItemFn,
    accessor: MethodAccessor,
) -> syn::Result<(ClassMethodKind, usize)> {
    match accessor {
        MethodAccessor::Getter => {
            if let Some(async_kw) = method.sig.asyncness {
                return Err(syn::Error::new(
                    async_kw.span(),
                    "`#[js_export(getter)]` cannot be `async`",
                ));
            }
            match method.sig.inputs.first() {
                Some(FnArg::Receiver(recv))
                    if recv.colon_token.is_none()
                        && recv.reference.is_some()
                        && recv.mutability.is_none() => {}
                _ => {
                    return Err(syn::Error::new(
                        method.sig.inputs.span(),
                        "`#[js_export(getter)]` method must take `&self`",
                    ));
                }
            }
            if method.sig.inputs.len() != 1 {
                return Err(syn::Error::new(
                    method.sig.inputs.span(),
                    "`#[js_export(getter)]` method cannot take parameters other than `&self`",
                ));
            }
            if is_unit_return(&method.sig.output) {
                return Err(syn::Error::new(
                    method.sig.output.span(),
                    "`#[js_export(getter)]` method must return a non-unit value",
                ));
            }
            Ok((ClassMethodKind::Getter, 1usize))
        }
        MethodAccessor::Setter => {
            if let Some(async_kw) = method.sig.asyncness {
                return Err(syn::Error::new(
                    async_kw.span(),
                    "`#[js_export(setter)]` cannot be `async`",
                ));
            }
            match method.sig.inputs.first() {
                Some(FnArg::Receiver(recv))
                    if recv.colon_token.is_none()
                        && recv.reference.is_some()
                        && recv.mutability.is_some() => {}
                _ => {
                    return Err(syn::Error::new(
                        method.sig.inputs.span(),
                        "`#[js_export(setter)]` method must take `&mut self`",
                    ));
                }
            }
            if method.sig.inputs.len() != 2 {
                return Err(syn::Error::new(
                    method.sig.inputs.span(),
                    "`#[js_export(setter)]` method must take `&mut self` and exactly one value \
                     parameter",
                ));
            }
            if !is_unit_return(&method.sig.output) {
                return Err(syn::Error::new(
                    method.sig.output.span(),
                    "`#[js_export(setter)]` method must return `()`",
                ));
            }
            Ok((ClassMethodKind::Setter, 1usize))
        }
    }
}

/// Classifies a class method by its accessor flag, receiver, `async` modifier, and return type.
pub(super) fn classify_class_method(
    method: &ImplItemFn,
    js_method: &str,
    accessor: Option<MethodAccessor>,
    ctx: &ClassContext<'_>,
) -> syn::Result<(ClassMethodKind, usize)> {
    if let Some(kind) = accessor {
        return classify_accessor_method(method, kind);
    }
    match method.sig.inputs.first() {
        Some(FnArg::Receiver(recv)) => {
            if recv.colon_token.is_some() {
                return Err(syn::Error::new(
                    recv.span(),
                    "`#[js_export]` class methods only support `&self`, `&mut self`, or `self` \
                     receivers",
                ));
            }
            let kind = match (&recv.reference, &recv.mutability, method.sig.asyncness) {
                (Some(_), _, Some(async_kw)) => {
                    return Err(syn::Error::new(
                        async_kw.span(),
                        "`async` methods taking `&self` or `&mut self` inside `#[js_export] impl` \
                         are not supported because a borrowed receiver cannot safely cross an \
                         `.await` while JavaScript may call `.free()`; take `self` by value or \
                         use a static `async fn` instead",
                    ));
                }
                (Some(_), None, None) => ClassMethodKind::Ref,
                (Some(_), Some(_), None) => ClassMethodKind::Mut,
                (None, _, None) => ClassMethodKind::Owned,
                (None, _, Some(_)) => ClassMethodKind::AsyncOwned,
            };
            Ok((kind, 1usize))
        }
        _ => {
            let ctor_ret =
                classify_ctor_return(&method.sig.output, ctx.self_ident, ctx.self_ty, ctx.rt);
            if method.sig.asyncness.is_some() {
                let kind = match ctor_ret {
                    Some(ctor) => ClassMethodKind::AsyncStaticCtor(ctor),
                    None => ClassMethodKind::AsyncStatic,
                };
                return Ok((kind, 0usize));
            }
            let kind = match (ctor_ret, js_method) {
                (Some(CtorReturn::Optional(opt_ty)), _) => ClassMethodKind::StaticOptCtor(opt_ty),
                (Some(ctor), "new") => ClassMethodKind::Ctor(ctor),
                (Some(ctor), _) => ClassMethodKind::StaticCtor(ctor),
                (None, _) => ClassMethodKind::Static,
            };
            Ok((kind, 0usize))
        }
    }
}

/// Builds one `cfg(mires)` exported wrapper function for a `pub fn` in a `#[js_export] impl` block.
pub(super) fn build_class_method_wrapper(
    idx: usize,
    method: &ImplItemFn,
    js_name_override: Option<String>,
    accessor: Option<MethodAccessor>,
    method_unchecked: bool,
    ctx: &ClassContext<'_>,
    seen_members: &mut BTreeSet<ClassMemberKey>,
) -> syn::Result<TokenStream> {
    validate_export_fn_signature(&method.sig, true)?;
    reject_non_lifetime_generics(&method.sig.generics, "methods inside `#[js_export] impl`")?;

    let method_ident = &method.sig.ident;
    let js_method =
        resolve_class_method_name(method_ident, js_name_override, accessor, ctx.rename_all)?;

    let (kind, params_iter_skip) = classify_class_method(method, &js_method, accessor, ctx)?;
    let (export_op, member_key) = match &kind {
        ClassMethodKind::Ctor(_) => (ClassExportOp::Ctor, ClassMemberKey::Ctor),
        ClassMethodKind::Ref | ClassMethodKind::Mut => (
            ClassExportOp::Method(&js_method),
            ClassMemberKey::Instance(js_method.clone()),
        ),
        ClassMethodKind::Getter => (
            ClassExportOp::Getter(&js_method),
            ClassMemberKey::Getter(js_method.clone()),
        ),
        ClassMethodKind::Setter => (
            ClassExportOp::Setter(&js_method),
            ClassMemberKey::Setter(js_method.clone()),
        ),
        ClassMethodKind::Owned | ClassMethodKind::AsyncOwned => (
            ClassExportOp::ConsumingMethod(&js_method),
            ClassMemberKey::Instance(js_method.clone()),
        ),
        ClassMethodKind::StaticCtor(_) => (
            ClassExportOp::StaticCtor(&js_method),
            ClassMemberKey::Static(js_method.clone()),
        ),
        ClassMethodKind::StaticOptCtor(_) => (
            ClassExportOp::StaticOptCtor(&js_method),
            ClassMemberKey::Static(js_method.clone()),
        ),
        ClassMethodKind::AsyncStaticCtor(CtorReturn::Optional(_)) => (
            ClassExportOp::AsyncStaticOptCtor(&js_method),
            ClassMemberKey::Static(js_method.clone()),
        ),
        ClassMethodKind::AsyncStaticCtor(CtorReturn::Direct | CtorReturn::Fallible(_)) => (
            ClassExportOp::AsyncStaticCtor(&js_method),
            ClassMemberKey::Static(js_method.clone()),
        ),
        ClassMethodKind::Static | ClassMethodKind::AsyncStatic => (
            ClassExportOp::StaticMethod(&js_method),
            ClassMemberKey::Static(js_method.clone()),
        ),
    };
    let export_name = try_encode_class_export(ctx.wire_class_name, export_op)
        .map_err(|err| syn::Error::new(method_ident.span(), err))?;
    if !insert_class_member(seen_members, member_key) {
        return Err(syn::Error::new(
            method_ident.span(),
            format!(
                "duplicate exported JS method `{js_method}` on class `{}`",
                ctx.class_name
            ),
        ));
    }

    let param_mode = if matches!(
        kind,
        ClassMethodKind::AsyncOwned
            | ClassMethodKind::AsyncStatic
            | ClassMethodKind::AsyncStaticCtor(_)
    ) {
        ParamMode::Async
    } else {
        ParamMode::Sync
    };
    let prepared = prepare_wrapper_params(
        method.sig.inputs.iter().skip(params_iter_skip),
        ctx.rt,
        param_mode,
        Some(ctx.self_ty),
    )?;
    let wrapper_ident = format_ident!("__mires_cls_m_{idx}");
    let self_ty = ctx.self_ty;
    let rt = ctx.rt;
    let method_section_owned = if method_unchecked && !ctx.section.is_unchecked() {
        Some(
            ExportSection::from_parts_checked(true, true, ctx.section.chunk().cloned())
                .expect("marshaled method section")
                .encode(),
        )
    } else {
        None
    };
    let export_section = method_section_owned
        .as_deref()
        .unwrap_or(ctx.export_section);
    let generics = &method.sig.generics;
    let where_clause = &method.sig.generics.where_clause;
    let wrapper_params = &prepared.wrapper_params;
    let call_args = &prepared.call_args;
    let prepared_ret =
        prepare_wrapper_return(&method.sig.output, ctx.rt, param_mode, Some(ctx.self_ty))?;
    let sub_output = &prepared_ret.wrapper_output;
    let docs = doc_attrs(&method.attrs);

    let tokens = match kind {
        ClassMethodKind::Ctor(ctor_ret) | ClassMethodKind::StaticCtor(ctor_ret) => {
            emit_sync_ctor_wrapper(
                &docs,
                &export_name,
                export_section,
                &wrapper_ident,
                generics,
                wrapper_params,
                where_clause,
                self_ty,
                method_ident,
                call_args,
                rt,
                ctor_ret,
            )
        }
        ClassMethodKind::StaticOptCtor(ret_ty) => emit_sync_ctor_wrapper(
            &docs,
            &export_name,
            export_section,
            &wrapper_ident,
            generics,
            wrapper_params,
            where_clause,
            self_ty,
            method_ident,
            call_args,
            rt,
            CtorReturn::Optional(ret_ty),
        ),
        ClassMethodKind::Ref | ClassMethodKind::Getter => {
            let call = prepared_ret.wrap.apply(
                quote! { <#self_ty>::#method_ident(__mires_self #(, #call_args)*) },
                rt,
            );
            quote! {
                #(#docs)*
                #[unsafe(export_name = #export_name)]
                #[unsafe(link_section = #export_section)]
                fn #wrapper_ident #generics (
                    __mires_ptr: #rt::HostBox<#self_ty> #(, #wrapper_params)*
                ) #sub_output #where_clause {
                    __mires_ptr.with_ref(|__mires_self| {
                        #call
                    })
                }
            }
        }
        ClassMethodKind::Mut | ClassMethodKind::Setter => {
            let call = prepared_ret.wrap.apply(
                quote! { <#self_ty>::#method_ident(__mires_self #(, #call_args)*) },
                rt,
            );
            quote! {
                #(#docs)*
                #[unsafe(export_name = #export_name)]
                #[unsafe(link_section = #export_section)]
                fn #wrapper_ident #generics (
                    __mires_ptr: #rt::HostBox<#self_ty> #(, #wrapper_params)*
                ) #sub_output #where_clause {
                    __mires_ptr.with_mut(|__mires_self| {
                        #call
                    })
                }
            }
        }
        ClassMethodKind::Owned => {
            let call = prepared_ret.wrap.apply(
                quote! { <#self_ty>::#method_ident(__mires_self #(, #call_args)*) },
                rt,
            );
            quote! {
                #(#docs)*
                #[unsafe(export_name = #export_name)]
                #[unsafe(link_section = #export_section)]
                fn #wrapper_ident #generics (
                    __mires_ptr: #rt::HostBox<#self_ty> #(, #wrapper_params)*
                ) #sub_output #where_clause {
                    let __mires_self = __mires_ptr.into_inner();
                    #call
                }
            }
        }
        ClassMethodKind::Static => {
            let call = prepared_ret
                .wrap
                .apply(quote! { <#self_ty>::#method_ident(#(#call_args),*) }, rt);
            quote! {
                #(#docs)*
                #[unsafe(export_name = #export_name)]
                #[unsafe(link_section = #export_section)]
                fn #wrapper_ident #generics (#(#wrapper_params),*) #sub_output #where_clause {
                    #call
                }
            }
        }
        ClassMethodKind::AsyncStaticCtor(ctor_ret) => {
            let (boxed_ty, awaited_expr) =
                async_ctor_return_parts(ctor_ret, self_ty, method_ident, call_args, rt);
            emit_async_class_wrapper(AsyncClassWrapper {
                idx,
                docs: &docs,
                export_name: &export_name,
                export_section,
                wrapper_ident: &wrapper_ident,
                wrapper_params,
                rt,
                ret_ty: boxed_ty,
                awaited: awaited_expr,
                owned_self_ty: None,
            })
        }
        ClassMethodKind::AsyncOwned => {
            let awaited = prepared_ret.wrap.apply(
                quote! { <#self_ty>::#method_ident(__mires_owned #(, #call_args)*).await },
                rt,
            );
            let ret_ty = &prepared_ret.wrapper_ret_ty;
            emit_async_class_wrapper(AsyncClassWrapper {
                idx,
                docs: &docs,
                export_name: &export_name,
                export_section,
                wrapper_ident: &wrapper_ident,
                wrapper_params,
                rt,
                ret_ty: quote! { #ret_ty },
                awaited,
                owned_self_ty: Some(self_ty),
            })
        }
        ClassMethodKind::AsyncStatic => {
            let awaited = prepared_ret.wrap.apply(
                quote! { <#self_ty>::#method_ident(#(#call_args),*).await },
                rt,
            );
            let ret_ty = &prepared_ret.wrapper_ret_ty;
            emit_async_class_wrapper(AsyncClassWrapper {
                idx,
                docs: &docs,
                export_name: &export_name,
                export_section,
                wrapper_ident: &wrapper_ident,
                wrapper_params,
                rt,
                ret_ty: quote! { #ret_ty },
                awaited,
                owned_self_ty: None,
            })
        }
    };
    Ok(tokens)
}

#[expect(
    clippy::too_many_arguments,
    reason = "renders sync constructor/static-factory wrapper tokens shared across CtorReturn shapes"
)]
fn emit_sync_ctor_wrapper(
    docs: &[&Attribute],
    export_name: &str,
    export_section: &str,
    wrapper_ident: &Ident,
    generics: &syn::Generics,
    wrapper_params: &[TokenStream],
    where_clause: &Option<syn::WhereClause>,
    self_ty: &Type,
    method_ident: &Ident,
    call_args: &[TokenStream],
    rt: &TokenStream,
    ctor_ret: CtorReturn,
) -> TokenStream {
    let (ret_ty, body) = match ctor_ret {
        CtorReturn::Direct => (
            quote! { #rt::HostBox<#self_ty> },
            quote! { #rt::HostBox::new(<#self_ty>::#method_ident(#(#call_args),*)) },
        ),
        CtorReturn::Fallible(ret_ty) => (
            quote! { #ret_ty },
            quote! {
                ::core::result::Result::map(
                    <#self_ty>::#method_ident(#(#call_args),*),
                    #rt::HostBox::new
                )
            },
        ),
        CtorReturn::Optional(ret_ty) => (
            quote! { #ret_ty },
            quote! {
                ::core::option::Option::map(
                    <#self_ty>::#method_ident(#(#call_args),*),
                    #rt::HostBox::new
                )
            },
        ),
    };
    quote! {
        #(#docs)*
        #[unsafe(export_name = #export_name)]
        #[unsafe(link_section = #export_section)]
        fn #wrapper_ident #generics (#(#wrapper_params),*) -> #ret_ty #where_clause {
            #body
        }
    }
}

fn async_ctor_return_parts(
    ctor_ret: CtorReturn,
    self_ty: &Type,
    method_ident: &Ident,
    call_args: &[TokenStream],
    rt: &TokenStream,
) -> (TokenStream, TokenStream) {
    match ctor_ret {
        CtorReturn::Direct => (
            quote! { #rt::HostBox<#self_ty> },
            quote! { #rt::HostBox::new(<#self_ty>::#method_ident(#(#call_args),*).await) },
        ),
        CtorReturn::Optional(opt_ty) => (
            quote! { #opt_ty },
            quote! {
                ::core::option::Option::map(
                    <#self_ty>::#method_ident(#(#call_args),*).await,
                    #rt::HostBox::new
                )
            },
        ),
        CtorReturn::Fallible(res_ty) => (
            quote! { #res_ty },
            quote! {
                ::core::result::Result::map(
                    <#self_ty>::#method_ident(#(#call_args),*).await,
                    #rt::HostBox::new
                )
            },
        ),
    }
}

struct AsyncClassWrapper<'a> {
    idx: usize,
    docs: &'a [&'a Attribute],
    export_name: &'a str,
    export_section: &'a str,
    wrapper_ident: &'a Ident,
    wrapper_params: &'a [TokenStream],
    rt: &'a TokenStream,
    ret_ty: TokenStream,
    awaited: TokenStream,
    owned_self_ty: Option<&'a Type>,
}

fn emit_async_class_wrapper(spec: AsyncClassWrapper<'_>) -> TokenStream {
    let AsyncClassWrapper {
        idx,
        docs,
        export_name,
        export_section,
        wrapper_ident,
        wrapper_params,
        rt,
        ret_ty,
        awaited,
        owned_self_ty,
    } = spec;
    let out_ident = format_ident!("__mires_cls_m_{idx}_out");
    let (params_tokens, take_owned) = match owned_self_ty {
        Some(self_ty) => (
            quote! { __mires_ptr: #rt::HostBox<#self_ty> #(, #wrapper_params)* },
            quote! { let __mires_owned = __mires_ptr.into_inner(); },
        ),
        None => (quote! { #(#wrapper_params),* }, quote! {}),
    };
    quote! {
        #[unsafe(link_section = #EXPORT_OUT_SECTION)]
        #[inline(never)]
        fn #out_ident(value: #ret_ty) -> #rt::JsValue {
            let _ = ::core::mem::ManuallyDrop::new(value);
            #rt::JsValue::undefined()
        }

        #(#docs)*
        #[unsafe(export_name = #export_name)]
        #[unsafe(link_section = #export_section)]
        fn #wrapper_ident(#params_tokens) -> #rt::TypedPromise<#ret_ty> {
            #take_owned
            #rt::TypedPromise::from_raw_future(async move {
                ::core::result::Result::Ok(#out_ident(#awaited))
            })
        }
    }
}

/// Whether `ty` names `Self` or the concrete `impl` target struct `self_ident`.
pub(super) fn is_self_type(ty: &Type, self_ident: &Ident) -> bool {
    let Type::Path(type_path) = unwrap_type_group(ty) else {
        return false;
    };
    if type_path.qself.is_some() {
        return false;
    }
    let Some(last) = type_path.path.segments.last() else {
        return false;
    };
    if !matches!(last.arguments, PathArguments::None) {
        return false;
    }
    (type_path.path.segments.len() == 1 && last.ident == "Self") || last.ident == *self_ident
}

/// Recognizes `Self` / `#self_ty`, `Option<Self / #self_ty>`, or `Result<Self / #self_ty, E>`
/// return types for constructors and static factories.
pub(super) fn classify_ctor_return(
    output: &ReturnType,
    self_ident: &Ident,
    self_ty: &Type,
    rt: &TokenStream,
) -> Option<CtorReturn> {
    let ReturnType::Type(_, ty) = output else {
        return None;
    };
    if is_self_type(ty, self_ident) {
        return Some(CtorReturn::Direct);
    }
    let Type::Path(type_path) = unwrap_type_group(ty) else {
        return None;
    };
    if type_path.qself.is_some() {
        return None;
    }
    let last = type_path.path.segments.last()?;
    let is_option = last.ident == "Option";
    let is_result = last.ident == "Result";
    if !is_option && !is_result {
        return None;
    }
    let PathArguments::AngleBracketed(args) = &last.arguments else {
        return None;
    };
    let mut type_args = args.args.iter().filter_map(|arg| match arg {
        GenericArgument::Type(inner) => Some(inner),
        _ => None,
    });
    if is_option {
        let (Some(inner_ty), None) = (type_args.next(), type_args.next()) else {
            return None;
        };
        if !is_self_type(inner_ty, self_ident) {
            return None;
        }
        let Type::Path(mut boxed_opt) = substitute_self_type(ty, self_ty) else {
            return None;
        };
        let last_mut = boxed_opt.path.segments.last_mut()?;
        let PathArguments::AngleBracketed(args_mut) = &mut last_mut.arguments else {
            return None;
        };
        for arg in &mut args_mut.args {
            if let GenericArgument::Type(inner_slot) = arg {
                *inner_slot = syn::parse_quote!(#rt::HostBox<#self_ty>);
                break;
            }
        }
        return Some(CtorReturn::Optional(Box::new(Type::Path(boxed_opt))));
    }
    let (Some(ok_ty), Some(_err_ty), None) = (type_args.next(), type_args.next(), type_args.next())
    else {
        return None;
    };
    if !is_self_type(ok_ty, self_ident) {
        return None;
    }
    let Type::Path(mut boxed_result) = substitute_self_type(ty, self_ty) else {
        return None;
    };
    let last_mut = boxed_result.path.segments.last_mut()?;
    let PathArguments::AngleBracketed(args_mut) = &mut last_mut.arguments else {
        return None;
    };
    for arg in &mut args_mut.args {
        if let GenericArgument::Type(ok_slot) = arg {
            *ok_slot = syn::parse_quote!(#rt::HostBox<#self_ty>);
            break;
        }
    }
    Some(CtorReturn::Fallible(Box::new(Type::Path(boxed_result))))
}

/// Replaces occurrences of `Self` in a return type with `self_ty`.
pub(super) fn substitute_self_return(output: &ReturnType, self_ty: &Type) -> ReturnType {
    match output {
        ReturnType::Default => ReturnType::Default,
        ReturnType::Type(arrow, ty) => {
            ReturnType::Type(*arrow, Box::new(substitute_self_type(ty, self_ty)))
        }
    }
}

/// Recursively substitutes standalone `Self` type paths with `self_ty` for out-of-`impl` wrappers.
pub(super) fn substitute_self_type(ty: &Type, self_ty: &Type) -> Type {
    match ty {
        Type::Path(type_path) => {
            if type_path.qself.is_none() && type_path.path.is_ident("Self") {
                return self_ty.clone();
            }
            let mut cloned = type_path.clone();
            if let Some(qself) = &mut cloned.qself {
                *qself.ty = substitute_self_type(&qself.ty, self_ty);
            }
            for segment in &mut cloned.path.segments {
                match &mut segment.arguments {
                    PathArguments::None => {}
                    PathArguments::AngleBracketed(ab) => {
                        for arg in &mut ab.args {
                            match arg {
                                GenericArgument::Type(inner) => {
                                    *inner = substitute_self_type(inner, self_ty);
                                }
                                GenericArgument::AssocType(assoc) => {
                                    assoc.ty = substitute_self_type(&assoc.ty, self_ty);
                                }
                                _ => {}
                            }
                        }
                    }
                    PathArguments::Parenthesized(paren) => {
                        for input in &mut paren.inputs {
                            *input = substitute_self_type(input, self_ty);
                        }
                        paren.output = substitute_self_return(&paren.output, self_ty);
                    }
                }
            }
            Type::Path(cloned)
        }
        Type::Reference(reference) => {
            let mut cloned = reference.clone();
            *cloned.elem = substitute_self_type(&cloned.elem, self_ty);
            Type::Reference(cloned)
        }
        Type::Ptr(ptr) => {
            let mut cloned = ptr.clone();
            *cloned.elem = substitute_self_type(&cloned.elem, self_ty);
            Type::Ptr(cloned)
        }
        Type::Slice(slice) => {
            let mut cloned = slice.clone();
            *cloned.elem = substitute_self_type(&cloned.elem, self_ty);
            Type::Slice(cloned)
        }
        Type::Array(array) => {
            let mut cloned = array.clone();
            *cloned.elem = substitute_self_type(&cloned.elem, self_ty);
            Type::Array(cloned)
        }
        Type::Tuple(tuple) => {
            let mut cloned = tuple.clone();
            for elem in &mut cloned.elems {
                *elem = substitute_self_type(elem, self_ty);
            }
            Type::Tuple(cloned)
        }
        Type::Paren(paren) => {
            let mut cloned = paren.clone();
            *cloned.elem = substitute_self_type(&cloned.elem, self_ty);
            Type::Paren(cloned)
        }
        Type::Group(group) => {
            let mut cloned = group.clone();
            *cloned.elem = substitute_self_type(&cloned.elem, self_ty);
            Type::Group(cloned)
        }
        other => other.clone(),
    }
}
