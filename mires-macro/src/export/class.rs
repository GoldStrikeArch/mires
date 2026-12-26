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

use crate::attr_common::{
    cfg_conjuncts, extract_cfg_attrs, rt_support_path, strip_raw_ident, unwrap_type_group, CfgAtom,
};

use super::attrs::{
    validate_js_export_ident, validate_js_method_ident, ImplExportSpec, MethodAccessor,
    MethodExportAttr, MethodExportSpec,
};
use super::func::{
    prepare_wrapper_params, prepare_wrapper_return, validate_export_fn_signature, ParamMode,
    PreparedParams, PreparedReturn,
};
use super::{doc_attrs, reject_non_lifetime_generics};

/// How a primary JS class `constructor` (`new`) returns the newly boxed handle.
///
/// `Option<Self>` is unrepresentable here because JS constructors cannot return `null`;
/// `pub fn new() -> Option<Self>` classifies as [`StaticMethodKind::Factory`] instead.
pub(super) enum PrimaryCtorReturn {
    Direct,
    Fallible(Box<Type>),
}

impl PrimaryCtorReturn {
    fn into_ctor_return(self) -> CtorReturn {
        match self {
            Self::Direct => CtorReturn::Direct,
            Self::Fallible(ty) => CtorReturn::Fallible(ty),
        }
    }
}

/// How a static factory method returns a newly boxed class handle.
pub(super) enum CtorReturn {
    Direct,
    Optional(Box<Type>),
    Fallible(Box<Type>),
}

/// Receiver mode for an instance method on a `#[js_export]` class.
///
/// `async` is only representable with owned `self`, because borrowed receivers cannot safely
/// cross an `.await` while JavaScript may call `.free()`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum InstanceReceiver {
    Ref,
    Mut,
    Owned { is_async: bool },
}

/// Classification of a static member (plain static method vs. static instance factory).
pub(super) enum StaticMethodKind {
    Plain { is_async: bool },
    Factory { ret: CtorReturn, is_async: bool },
}

/// Semantic classification of an exported `pub fn` inside a `#[js_export] impl` block.
pub(super) enum ClassMethodKind {
    /// Primary class constructor (`pub fn new(..) -> Self | Result<Self, E>`).
    Constructor(PrimaryCtorReturn),
    /// Instance method taking `&self`, `&mut self`, or `self` (sync or async owned).
    InstanceMethod(InstanceReceiver),
    /// Instance property getter (`#[js_export(getter)]`, `&self`, sync, non-unit return).
    Getter,
    /// Instance property setter (`#[js_export(setter)]`, `&mut self`, sync, 1 arg, unit return).
    Setter,
    /// Static method or static instance factory (sync or async).
    StaticMethod(StaticMethodKind),
}

impl ClassMethodKind {
    /// Whether this method takes a `self` receiver as its first Rust signature parameter.
    const fn has_receiver(&self) -> bool {
        matches!(self, Self::InstanceMethod(_) | Self::Getter | Self::Setter)
    }

    /// Parameter/return marshaling mode for this method's generated wrapper.
    const fn param_mode(&self) -> ParamMode {
        match self {
            Self::InstanceMethod(InstanceReceiver::Owned { is_async: true })
            | Self::StaticMethod(
                StaticMethodKind::Plain { is_async: true }
                | StaticMethodKind::Factory { is_async: true, .. },
            ) => ParamMode::Async,
            Self::Constructor(_)
            | Self::InstanceMethod(
                InstanceReceiver::Ref
                | InstanceReceiver::Mut
                | InstanceReceiver::Owned { is_async: false },
            )
            | Self::Getter
            | Self::Setter
            | Self::StaticMethod(
                StaticMethodKind::Plain { is_async: false }
                | StaticMethodKind::Factory {
                    is_async: false, ..
                },
            ) => ParamMode::Sync,
        }
    }

    /// Maps this classified method and its JS name to the wire export op and dedup key.
    fn wire_op<'a>(&self, js_method: &'a str) -> (ClassExportOp<'a>, ClassMemberKey) {
        match self {
            Self::Constructor(_) => (ClassExportOp::Ctor, ClassMemberKey::Ctor),
            Self::InstanceMethod(InstanceReceiver::Ref | InstanceReceiver::Mut) => (
                ClassExportOp::Method(js_method),
                ClassMemberKey::Instance(js_method.to_owned()),
            ),
            Self::InstanceMethod(InstanceReceiver::Owned { .. }) => (
                ClassExportOp::ConsumingMethod(js_method),
                ClassMemberKey::Instance(js_method.to_owned()),
            ),
            Self::Getter => (
                ClassExportOp::Getter(js_method),
                ClassMemberKey::Getter(js_method.to_owned()),
            ),
            Self::Setter => (
                ClassExportOp::Setter(js_method),
                ClassMemberKey::Setter(js_method.to_owned()),
            ),
            Self::StaticMethod(StaticMethodKind::Plain { .. }) => (
                ClassExportOp::StaticMethod(js_method),
                ClassMemberKey::Static(js_method.to_owned()),
            ),
            Self::StaticMethod(StaticMethodKind::Factory {
                ret,
                is_async: false,
            }) => {
                let op = match ret {
                    CtorReturn::Optional(_) => ClassExportOp::StaticOptCtor(js_method),
                    CtorReturn::Direct | CtorReturn::Fallible(_) => {
                        ClassExportOp::StaticCtor(js_method)
                    }
                };
                (op, ClassMemberKey::Static(js_method.to_owned()))
            }
            Self::StaticMethod(StaticMethodKind::Factory {
                ret,
                is_async: true,
            }) => {
                let op = match ret {
                    CtorReturn::Optional(_) => ClassExportOp::AsyncStaticOptCtor(js_method),
                    CtorReturn::Direct | CtorReturn::Fallible(_) => {
                        ClassExportOp::AsyncStaticCtor(js_method)
                    }
                };
                (op, ClassMemberKey::Static(js_method.to_owned()))
            }
        }
    }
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

/// Deduplication entry pairing a JS class member key with the method's canonical `#[cfg]` atoms
/// so mutually-exclusive `#[cfg]` methods with the same JS name can coexist while true duplicates
/// under the same (or unconditional) `#[cfg]` are rejected.
#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(super) struct SeenClassMember {
    pub(super) key: ClassMemberKey,
    pub(super) cfg_atoms: BTreeSet<CfgAtom>,
}

fn class_member_keys_collide(a: &ClassMemberKey, b: &ClassMemberKey) -> bool {
    if a == b {
        return true;
    }
    match (a, b) {
        (ClassMemberKey::Instance(n1), ClassMemberKey::Getter(n2) | ClassMemberKey::Setter(n2))
        | (ClassMemberKey::Getter(n1) | ClassMemberKey::Setter(n1), ClassMemberKey::Instance(n2)) => {
            n1 == n2
        }
        _ => false,
    }
}

/// Inserts `(key, cfg_atoms)` into `seen`, allowing `Getter(name)` and `Setter(name)` to coexist
/// and allowing methods with distinct non-empty `#[cfg]` gates to share a JS member name, while
/// rejecting duplicates or `Instance`/`Getter`/`Setter` collisions under the same or unconditional
/// `#[cfg]`.
pub(super) fn insert_class_member(
    seen: &mut BTreeSet<SeenClassMember>,
    key: ClassMemberKey,
    cfg_atoms: BTreeSet<CfgAtom>,
) -> bool {
    let conflict = seen.iter().any(|existing| {
        class_member_keys_collide(&existing.key, &key)
            && (existing.cfg_atoms == cfg_atoms
                || existing.cfg_atoms.is_empty()
                || cfg_atoms.is_empty())
    });
    if conflict {
        return false;
    }
    seen.insert(SeenClassMember { key, cfg_atoms })
}

/// Shared class-level context threaded through method wrapper generation.
pub(super) struct ClassContext<'a> {
    pub(super) class_name: &'a str,
    pub(super) wire_class_name: &'a str,
    pub(super) self_ident: &'a Ident,
    pub(super) self_ty: &'a Type,
    pub(super) rt: &'a TokenStream,
    pub(super) rename_all: RenameRule,
    pub(super) section: &'a ExportSection,
    pub(super) export_section: &'a str,
}

fn impl_drop_disambiguator(seen_members: &BTreeSet<SeenClassMember>) -> String {
    // Deterministic 64-bit FNV-1a over the sorted exported member keys and their `#[cfg]` gates.
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    let mut mix = |bytes: &[u8]| {
        for &b in bytes {
            hash ^= u64::from(b);
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
        hash ^= 0xff;
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    };
    for member in seen_members {
        match &member.key {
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
        for atom in &member.cfg_atoms {
            match atom {
                CfgAtom::Pos(p) => {
                    mix(b"cp");
                    mix(p.as_bytes());
                }
                CfgAtom::Neg(p) => {
                    mix(b"cn");
                    mix(p.as_bytes());
                }
                CfgAtom::Opaque(p) => {
                    mix(b"co");
                    mix(p.as_bytes());
                }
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
        let method_spec = match method_mode {
            Some((_, MethodExportAttr::Skip)) => continue,
            Some((_, MethodExportAttr::Export(spec))) => spec,
            None => MethodExportSpec::default(),
        };
        method.attrs.push(syn::parse_quote! {
            #[allow(
                clippy::needless_pass_by_value,
                reason = "JavaScript boundary exports take owned arguments by value"
            )]
        });
        let wrapper =
            build_class_method_wrapper(idx, method, method_spec, &ctx, &mut seen_members)?;
        method_wrappers.push(wrapper);
    }

    // Emit the canonical `__mires_cls$<Class>$__drop` symbol on an `impl` block that defines an
    // unconditional constructor (or has no exported methods); otherwise suffix the drop symbol
    // deterministically from this `impl`'s exported member set (including `#[cfg]` gates) so
    // multiple `#[js_export] impl Foo` blocks — including ones with mutually-exclusive `#[cfg]`
    // constructors — never collide on `export_name`.
    let has_unconditional_ctor = seen_members
        .iter()
        .any(|m| m.key == ClassMemberKey::Ctor && m.cfg_atoms.is_empty());
    let drop_export_name = if has_unconditional_ctor || seen_members.is_empty() {
        try_encode_class_export(&wire_class_name, ClassExportOp::Drop)
    } else {
        let suffix = impl_drop_disambiguator(&seen_members);
        try_encode_class_drop_with_suffix(&wire_class_name, &suffix)
    }
    .map_err(|err| syn::Error::new(self_ident.span(), err))?;

    let impl_docs = doc_attrs(&item_impl.attrs);
    let impl_cfg_attrs = extract_cfg_attrs(&item_impl.attrs);

    Ok(quote! {
        #item_impl

        #(#impl_cfg_attrs)*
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
) -> syn::Result<Option<(Span, MethodExportAttr)>> {
    let mut found: Option<(Span, MethodExportAttr)> = None;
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
            syn::Meta::Path(_) => MethodExportAttr::Export(MethodExportSpec::default()),
            _ => attr.parse_args::<MethodExportAttr>()?,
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
    rename_all: RenameRule,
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
    let name = if accessor.is_some() || base_name != "new" {
        rename_all.apply(base_name)
    } else {
        base_name.to_owned()
    };
    validate_js_method_ident(&name, method_ident.span())?;
    Ok(name)
}

/// Validates and classifies a `#[js_export(getter)]` or `#[js_export(setter)]` method signature.
pub(super) fn classify_accessor_method(
    method: &ImplItemFn,
    accessor: MethodAccessor,
) -> syn::Result<ClassMethodKind> {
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
            Ok(ClassMethodKind::Getter)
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
            Ok(ClassMethodKind::Setter)
        }
    }
}

/// Classifies a class method by its accessor flag, receiver, `async` modifier, and return type.
pub(super) fn classify_class_method(
    method: &ImplItemFn,
    js_method: &str,
    accessor: Option<MethodAccessor>,
    ctx: &ClassContext<'_>,
) -> syn::Result<ClassMethodKind> {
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
            let receiver = match (&recv.reference, &recv.mutability, method.sig.asyncness) {
                (Some(_), _, Some(async_kw)) => {
                    return Err(syn::Error::new(
                        async_kw.span(),
                        "`async` methods taking `&self` or `&mut self` inside `#[js_export] impl` \
                         are not supported because a borrowed receiver cannot safely cross an \
                         `.await` while JavaScript may call `.free()`; take `self` by value or \
                         use a static `async fn` instead",
                    ));
                }
                (Some(_), None, None) => InstanceReceiver::Ref,
                (Some(_), Some(_), None) => InstanceReceiver::Mut,
                (None, _, asyncness) => InstanceReceiver::Owned {
                    is_async: asyncness.is_some(),
                },
            };
            Ok(ClassMethodKind::InstanceMethod(receiver))
        }
        _ => {
            let ctor_ret =
                classify_ctor_return(&method.sig.output, ctx.self_ident, ctx.self_ty, ctx.rt);
            if method.sig.asyncness.is_some() {
                let static_kind = match ctor_ret {
                    Some(ret) => StaticMethodKind::Factory {
                        ret,
                        is_async: true,
                    },
                    None => StaticMethodKind::Plain { is_async: true },
                };
                return Ok(ClassMethodKind::StaticMethod(static_kind));
            }
            let kind = match (ctor_ret, js_method) {
                (Some(CtorReturn::Direct), "new") => {
                    ClassMethodKind::Constructor(PrimaryCtorReturn::Direct)
                }
                (Some(CtorReturn::Fallible(ty)), "new") => {
                    ClassMethodKind::Constructor(PrimaryCtorReturn::Fallible(ty))
                }
                (Some(ret), _) => ClassMethodKind::StaticMethod(StaticMethodKind::Factory {
                    ret,
                    is_async: false,
                }),
                (None, _) => {
                    ClassMethodKind::StaticMethod(StaticMethodKind::Plain { is_async: false })
                }
            };
            Ok(kind)
        }
    }
}

/// Sync instance receiver borrowing/consumption form for wrapper body emission.
#[derive(Clone, Copy)]
enum SyncInstanceReceiver {
    Ref,
    Mut,
    Owned,
}

/// Prepared metadata shared by all sync and async class method wrapper emitters.
struct MethodWrapperEmitter<'a> {
    idx: usize,
    docs: Vec<&'a Attribute>,
    export_name: String,
    export_section: &'a str,
    wrapper_ident: Ident,
    method: &'a ImplItemFn,
    prepared: PreparedParams,
    ctx: &'a ClassContext<'a>,
}

impl MethodWrapperEmitter<'_> {
    fn emit_sync_ctor(&self, ctor_ret: CtorReturn) -> TokenStream {
        let docs = &self.docs;
        let export_name = &self.export_name;
        let export_section = self.export_section;
        let wrapper_ident = &self.wrapper_ident;
        let generics = &self.method.sig.generics;
        let where_clause = &self.method.sig.generics.where_clause;
        let wrapper_params = &self.prepared.wrapper_params;
        let call_args = &self.prepared.call_args;
        let self_ty = self.ctx.self_ty;
        let method_ident = &self.method.sig.ident;
        let rt = self.ctx.rt;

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

    fn emit_sync_instance(
        &self,
        receiver: SyncInstanceReceiver,
        prepared_ret: &PreparedReturn,
    ) -> TokenStream {
        let docs = &self.docs;
        let export_name = &self.export_name;
        let export_section = self.export_section;
        let wrapper_ident = &self.wrapper_ident;
        let generics = &self.method.sig.generics;
        let where_clause = &self.method.sig.generics.where_clause;
        let wrapper_params = &self.prepared.wrapper_params;
        let call_args = &self.prepared.call_args;
        let self_ty = self.ctx.self_ty;
        let method_ident = &self.method.sig.ident;
        let rt = self.ctx.rt;
        let sub_output = &prepared_ret.wrapper_output;

        let call = prepared_ret.wrap.apply(
            quote! { <#self_ty>::#method_ident(__mires_self #(, #call_args)*) },
            rt,
        );
        let body = match receiver {
            SyncInstanceReceiver::Ref => quote! {
                __mires_ptr.with_ref(|__mires_self| {
                    #call
                })
            },
            SyncInstanceReceiver::Mut => quote! {
                __mires_ptr.with_mut(|__mires_self| {
                    #call
                })
            },
            SyncInstanceReceiver::Owned => quote! {
                let __mires_self = __mires_ptr.into_inner();
                #call
            },
        };

        quote! {
            #(#docs)*
            #[unsafe(export_name = #export_name)]
            #[unsafe(link_section = #export_section)]
            fn #wrapper_ident #generics (
                __mires_ptr: #rt::HostBox<#self_ty> #(, #wrapper_params)*
            ) #sub_output #where_clause {
                #body
            }
        }
    }

    fn emit_sync_static(&self, prepared_ret: &PreparedReturn) -> TokenStream {
        let docs = &self.docs;
        let export_name = &self.export_name;
        let export_section = self.export_section;
        let wrapper_ident = &self.wrapper_ident;
        let generics = &self.method.sig.generics;
        let where_clause = &self.method.sig.generics.where_clause;
        let wrapper_params = &self.prepared.wrapper_params;
        let call_args = &self.prepared.call_args;
        let self_ty = self.ctx.self_ty;
        let method_ident = &self.method.sig.ident;
        let rt = self.ctx.rt;
        let sub_output = &prepared_ret.wrapper_output;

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

    fn emit_async_ctor(&self, ctor_ret: CtorReturn) -> TokenStream {
        let self_ty = self.ctx.self_ty;
        let method_ident = &self.method.sig.ident;
        let call_args = &self.prepared.call_args;
        let rt = self.ctx.rt;

        let (ret_ty, awaited) = match ctor_ret {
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
        };
        self.emit_async(ret_ty, awaited, false)
    }

    fn emit_async(
        &self,
        ret_ty: TokenStream,
        awaited: TokenStream,
        owned_self: bool,
    ) -> TokenStream {
        let docs = &self.docs;
        let export_name = &self.export_name;
        let export_section = self.export_section;
        let wrapper_ident = &self.wrapper_ident;
        let wrapper_params = &self.prepared.wrapper_params;
        let self_ty = self.ctx.self_ty;
        let rt = self.ctx.rt;
        let out_ident = format_ident!("__mires_cls_m_{}_out", self.idx);

        let (params_tokens, take_owned) = if owned_self {
            (
                quote! { __mires_ptr: #rt::HostBox<#self_ty> #(, #wrapper_params)* },
                quote! { let __mires_owned = __mires_ptr.into_inner(); },
            )
        } else {
            (quote! { #(#wrapper_params),* }, quote! {})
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
}

/// Builds one `cfg(mires)` exported wrapper function for a `pub fn` in a `#[js_export] impl` block.
pub(super) fn build_class_method_wrapper(
    idx: usize,
    method: &ImplItemFn,
    spec: MethodExportSpec,
    ctx: &ClassContext<'_>,
    seen_members: &mut BTreeSet<SeenClassMember>,
) -> syn::Result<TokenStream> {
    validate_export_fn_signature(&method.sig, true)?;
    reject_non_lifetime_generics(&method.sig.generics, "methods inside `#[js_export] impl`")?;

    let method_ident = &method.sig.ident;
    let method_cfg_attrs = extract_cfg_attrs(&method.attrs);
    let js_method =
        resolve_class_method_name(method_ident, spec.name, spec.accessor, ctx.rename_all)?;

    let kind = classify_class_method(method, &js_method, spec.accessor, ctx)?;
    let (export_op, member_key) = kind.wire_op(&js_method);
    let export_name = try_encode_class_export(ctx.wire_class_name, export_op)
        .map_err(|err| syn::Error::new(method_ident.span(), err))?;
    if !insert_class_member(seen_members, member_key, cfg_conjuncts(&method_cfg_attrs)) {
        return Err(syn::Error::new(
            method_ident.span(),
            format!(
                "duplicate exported JS method `{js_method}` on class `{}`",
                ctx.class_name
            ),
        ));
    }

    let param_mode = kind.param_mode();
    let params_skip = usize::from(kind.has_receiver());
    let prepared = prepare_wrapper_params(
        method.sig.inputs.iter().skip(params_skip),
        ctx.rt,
        param_mode,
        Some(ctx.self_ty),
    )?;
    let method_section_owned = if spec.unchecked && !ctx.section.is_unchecked() {
        Some(
            ExportSection::from_parts_with_client(
                true,
                true,
                ctx.section.is_client(),
                ctx.section.chunk().cloned(),
            )
            .expect("marshaled method section")
            .encode(),
        )
    } else {
        None
    };
    let export_section = method_section_owned
        .as_deref()
        .unwrap_or(ctx.export_section);

    let emitter = MethodWrapperEmitter {
        idx,
        docs: doc_attrs(&method.attrs),
        export_name,
        export_section,
        wrapper_ident: format_ident!("__mires_cls_m_{idx}"),
        method,
        prepared,
        ctx,
    };

    let tokens = match kind {
        ClassMethodKind::Constructor(ctor_ret) => {
            emitter.emit_sync_ctor(ctor_ret.into_ctor_return())
        }
        ClassMethodKind::StaticMethod(StaticMethodKind::Factory {
            ret,
            is_async: false,
        }) => emitter.emit_sync_ctor(ret),
        ClassMethodKind::StaticMethod(StaticMethodKind::Factory {
            ret,
            is_async: true,
        }) => emitter.emit_async_ctor(ret),
        ClassMethodKind::Getter | ClassMethodKind::InstanceMethod(InstanceReceiver::Ref) => {
            let prepared_ret =
                prepare_wrapper_return(&method.sig.output, ctx.rt, param_mode, Some(ctx.self_ty))?;
            emitter.emit_sync_instance(SyncInstanceReceiver::Ref, &prepared_ret)
        }
        ClassMethodKind::Setter | ClassMethodKind::InstanceMethod(InstanceReceiver::Mut) => {
            let prepared_ret =
                prepare_wrapper_return(&method.sig.output, ctx.rt, param_mode, Some(ctx.self_ty))?;
            emitter.emit_sync_instance(SyncInstanceReceiver::Mut, &prepared_ret)
        }
        ClassMethodKind::InstanceMethod(InstanceReceiver::Owned { is_async: false }) => {
            let prepared_ret =
                prepare_wrapper_return(&method.sig.output, ctx.rt, param_mode, Some(ctx.self_ty))?;
            emitter.emit_sync_instance(SyncInstanceReceiver::Owned, &prepared_ret)
        }
        ClassMethodKind::InstanceMethod(InstanceReceiver::Owned { is_async: true }) => {
            let prepared_ret =
                prepare_wrapper_return(&method.sig.output, ctx.rt, param_mode, Some(ctx.self_ty))?;
            let self_ty = ctx.self_ty;
            let call_args = &emitter.prepared.call_args;
            let awaited = prepared_ret.wrap.apply(
                quote! { <#self_ty>::#method_ident(__mires_owned #(, #call_args)*).await },
                ctx.rt,
            );
            let ret_ty = &prepared_ret.wrapper_ret_ty;
            emitter.emit_async(quote! { #ret_ty }, awaited, true)
        }
        ClassMethodKind::StaticMethod(StaticMethodKind::Plain { is_async: false }) => {
            let prepared_ret =
                prepare_wrapper_return(&method.sig.output, ctx.rt, param_mode, Some(ctx.self_ty))?;
            emitter.emit_sync_static(&prepared_ret)
        }
        ClassMethodKind::StaticMethod(StaticMethodKind::Plain { is_async: true }) => {
            let prepared_ret =
                prepare_wrapper_return(&method.sig.output, ctx.rt, param_mode, Some(ctx.self_ty))?;
            let self_ty = ctx.self_ty;
            let call_args = &emitter.prepared.call_args;
            let awaited = prepared_ret.wrap.apply(
                quote! { <#self_ty>::#method_ident(#(#call_args),*).await },
                ctx.rt,
            );
            let ret_ty = &prepared_ret.wrapper_ret_ty;
            emitter.emit_async(quote! { #ret_ty }, awaited, false)
        }
    };

    if method_cfg_attrs.is_empty() {
        Ok(tokens)
    } else {
        Ok(quote! {
            #(#method_cfg_attrs)*
            const _: () = {
                #tokens
            };
        })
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

/// Replaces the first generic type argument of `ty` (after `Self` substitution) with
/// `#rt::HostBox<#self_ty>`.
fn box_first_type_arg(ty: &Type, self_ty: &Type, rt: &TokenStream) -> Option<Box<Type>> {
    let Type::Path(mut boxed) = substitute_self_type(ty, self_ty) else {
        return None;
    };
    let last_mut = boxed.path.segments.last_mut()?;
    let PathArguments::AngleBracketed(args_mut) = &mut last_mut.arguments else {
        return None;
    };
    for arg in &mut args_mut.args {
        if let GenericArgument::Type(slot) = arg {
            *slot = syn::parse_quote!(#rt::HostBox<#self_ty>);
            return Some(Box::new(Type::Path(boxed)));
        }
    }
    None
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
        return box_first_type_arg(ty, self_ty, rt).map(CtorReturn::Optional);
    }
    let (Some(ok_ty), Some(_err_ty), None) = (type_args.next(), type_args.next(), type_args.next())
    else {
        return None;
    };
    if !is_self_type(ok_ty, self_ident) {
        return None;
    }
    box_first_type_arg(ty, self_ty, rt).map(CtorReturn::Fallible)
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
