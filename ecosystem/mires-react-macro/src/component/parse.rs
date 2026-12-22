//! Attribute parsing, signature validation, and parameter extraction for `#[component]`.

use proc_macro2::Span;
use syn::parse::{Parse, ParseStream};
use syn::punctuated::Punctuated;
use syn::spanned::Spanned;
use syn::{Attribute, FnArg, Ident, ItemFn, LitStr, Pat, Token};

use crate::props_common::{PropDefault, PropShape, RenameProps};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum RenderMode {
    Auto,
    React,
}

impl Default for RenderMode {
    fn default() -> Self {
        if cfg!(feature = "direct-dom") {
            Self::Auto
        } else {
            Self::React
        }
    }
}

impl RenderMode {
    pub(super) const fn dispatch_mode_u32(self) -> u32 {
        match self {
            Self::Auto => 0,
            Self::React => 5,
        }
    }
}

/// Export and optimization configuration parsed from `#[component(...)]`.
#[derive(Default)]
pub(super) struct ComponentAttr {
    pub(super) export: Option<ComponentExport>,
    pub(super) no_memo: bool,
    render: Option<RenderMode>,
}

pub(super) struct ComponentExport {
    pub(super) spec: ExportSpec,
    pub(super) chunk: Option<LitStr>,
    pub(super) rename_props: RenameProps,
}

pub(super) enum ExportSpec {
    Named(Option<LitStr>),
    Default,
}

impl ComponentAttr {
    pub(super) fn is_exported(&self) -> bool {
        self.export.is_some()
    }

    pub(super) fn effective_render_mode(&self) -> RenderMode {
        self.render.unwrap_or_default()
    }

    pub(super) fn explicit_react(&self) -> bool {
        self.render == Some(RenderMode::React)
    }

    /// Returns `true` when an exported component should route through `dom_island_dispatch`.
    ///
    /// Default `RenderMode::React` exports without the `direct-dom` feature emit a direct
    /// SSA-memoized React body so `dom_island_rt` is never pulled into lean bundles.
    pub(super) fn uses_island_dispatch(&self) -> bool {
        match self.effective_render_mode() {
            RenderMode::Auto => true,
            RenderMode::React => cfg!(feature = "direct-dom"),
        }
    }

    pub(super) fn display_name(&self, fn_name: &str) -> String {
        match self.export.as_ref().map(|e| &e.spec) {
            Some(ExportSpec::Named(Some(lit))) => lit.value(),
            _ => fn_name.to_owned(),
        }
    }
}

enum AttrEntry {
    Export(Span, Option<LitStr>),
    ExportDefault(Span),
    Chunk(Span, LitStr),
    RenameProps(Span, RenameProps),
    NoMemo(Span),
    Island(Span),
    Render(Span, RenderMode),
}

impl Parse for AttrEntry {
    fn parse(input: ParseStream<'_>) -> syn::Result<Self> {
        let key: Ident = input.parse()?;
        match key.to_string().as_str() {
            "export" => {
                if input.peek(Token![=]) {
                    input.parse::<Token![=]>()?;
                    let lit: LitStr = input.parse()?;
                    if lit.value().is_empty() {
                        return Err(syn::Error::new(
                            lit.span(),
                            "`export` name in `#[component(...)]` must not be empty",
                        ));
                    }
                    Ok(Self::Export(key.span(), Some(lit)))
                } else {
                    Ok(Self::Export(key.span(), None))
                }
            }
            "export_default" => {
                if input.peek(Token![=]) {
                    return Err(syn::Error::new(
                        key.span(),
                        "`export_default` in `#[component(...)]` takes no value",
                    ));
                }
                Ok(Self::ExportDefault(key.span()))
            }
            "chunk" => {
                if !input.peek(Token![=]) {
                    return Err(syn::Error::new(
                        key.span(),
                        "`chunk` in `#[component(...)]` requires a chunk name string, \
                         e.g. `#[component(export, chunk = \"counter\")]`",
                    ));
                }
                input.parse::<Token![=]>()?;
                let lit: LitStr = input.parse()?;
                if lit.value().is_empty() {
                    return Err(syn::Error::new(
                        lit.span(),
                        "`chunk` in `#[component(...)]` must not be empty",
                    ));
                }
                Ok(Self::Chunk(key.span(), lit))
            }
            "rename_props" => {
                if !input.peek(Token![=]) {
                    return Err(syn::Error::new(
                        key.span(),
                        "`rename_props` in `#[component(...)]` requires a string value \
                         (`\"camelCase\"`, `\"snake_case\"`, or `\"none\"`)",
                    ));
                }
                input.parse::<Token![=]>()?;
                let lit: LitStr = input.parse()?;
                let mode = RenameProps::parse_lit(&lit)?;
                Ok(Self::RenameProps(key.span(), mode))
            }
            "no_memo" => {
                if input.peek(Token![=]) {
                    return Err(syn::Error::new(
                        key.span(),
                        "`no_memo` in `#[component(...)]` takes no value",
                    ));
                }
                Ok(Self::NoMemo(key.span()))
            }
            "island" => {
                if input.peek(Token![=]) {
                    return Err(syn::Error::new(
                        key.span(),
                        "`island` in `#[component(...)]` takes no value",
                    ));
                }
                Ok(Self::Island(key.span()))
            }
            "render" => {
                if !input.peek(Token![=]) {
                    return Err(syn::Error::new(
                        key.span(),
                        "`render` in `#[component(...)]` requires a string value \
                         (`\"react\"`, `\"island\"`, or `\"auto\"`)",
                    ));
                }
                input.parse::<Token![=]>()?;
                let lit: LitStr = input.parse()?;
                let mode = match lit.value().as_str() {
                    "auto" | "island" => RenderMode::Auto,
                    "react" => RenderMode::React,
                    other => {
                        return Err(syn::Error::new(
                            lit.span(),
                            format!(
                                "unknown `render` value `{other}`; expected `\"react\"`, `\"island\"`, or `\"auto\"`"
                            ),
                        ));
                    }
                };
                Ok(Self::Render(key.span(), mode))
            }
            other => Err(syn::Error::new(
                key.span(),
                format!(
                    "unknown `#[component]` argument `{other}`; expected `export`, \
                     `export = \"Name\"`, `export_default`, `chunk = \"..\"`, \
                     `rename_props = \"..\"`, `island`, `render = \"react\" | \"island\" | \"auto\"`, or `no_memo`"
                ),
            )),
        }
    }
}

impl Parse for ComponentAttr {
    fn parse(input: ParseStream<'_>) -> syn::Result<Self> {
        if input.is_empty() {
            return Ok(Self::default());
        }

        let mut export_spec: Option<ExportSpec> = None;
        let mut chunk: Option<(Span, LitStr)> = None;
        let mut rename_props: Option<(Span, RenameProps)> = None;
        let mut no_memo = false;
        let mut render: Option<RenderMode> = None;

        for entry in Punctuated::<AttrEntry, Token![,]>::parse_terminated(input)? {
            match entry {
                AttrEntry::Export(span, custom_name) => {
                    if let Some(existing) = &export_spec {
                        let msg = match existing {
                            ExportSpec::Named(_) => "duplicate `export` in `#[component(...)]`",
                            ExportSpec::Default => {
                                "cannot combine `export` and `export_default` in `#[component(...)]`"
                            }
                        };
                        return Err(syn::Error::new(span, msg));
                    }
                    export_spec = Some(ExportSpec::Named(custom_name));
                }
                AttrEntry::ExportDefault(span) => {
                    if let Some(existing) = &export_spec {
                        let msg = match existing {
                            ExportSpec::Default => {
                                "duplicate `export_default` in `#[component(...)]`"
                            }
                            ExportSpec::Named(_) => {
                                "cannot combine `export` and `export_default` in `#[component(...)]`"
                            }
                        };
                        return Err(syn::Error::new(span, msg));
                    }
                    export_spec = Some(ExportSpec::Default);
                }
                AttrEntry::Chunk(span, lit) => {
                    if chunk.is_some() {
                        return Err(syn::Error::new(
                            span,
                            "duplicate `chunk` in `#[component(...)]`",
                        ));
                    }
                    chunk = Some((span, lit));
                }
                AttrEntry::RenameProps(span, mode) => {
                    if rename_props.is_some() {
                        return Err(syn::Error::new(
                            span,
                            "duplicate `rename_props` in `#[component(...)]`",
                        ));
                    }
                    rename_props = Some((span, mode));
                }
                AttrEntry::NoMemo(span) => {
                    if no_memo {
                        return Err(syn::Error::new(
                            span,
                            "duplicate `no_memo` in `#[component(...)]`",
                        ));
                    }
                    no_memo = true;
                }
                AttrEntry::Island(span) => {
                    if render.is_some() {
                        return Err(syn::Error::new(
                            span,
                            "duplicate or conflicting `island` / `render` option in `#[component(...)]`",
                        ));
                    }
                    render = Some(RenderMode::Auto);
                }
                AttrEntry::Render(span, mode) => {
                    if render.is_some() {
                        return Err(syn::Error::new(
                            span,
                            "duplicate or conflicting `island` / `render` option in `#[component(...)]`",
                        ));
                    }
                    render = Some(mode);
                }
            }
        }

        let export = match export_spec {
            None => {
                if let Some((chunk_span, _)) = chunk {
                    return Err(syn::Error::new(
                        chunk_span,
                        "`chunk` in `#[component(...)]` requires `export` or `export_default`",
                    ));
                }
                if let Some((rename_span, _)) = rename_props {
                    return Err(syn::Error::new(
                        rename_span,
                        "`rename_props` in `#[component(...)]` requires `export` or `export_default`",
                    ));
                }
                None
            }
            Some(spec) => Some(ComponentExport {
                spec,
                chunk: chunk.map(|(_, name)| name),
                rename_props: rename_props.map_or(RenameProps::CamelCase, |(_, mode)| mode),
            }),
        };

        Ok(Self {
            export,
            no_memo,
            render,
        })
    }
}

pub(super) struct ComponentParam {
    pub(super) ident: Ident,
    pub(super) shape: PropShape,
    pub(super) doc_attrs: Vec<Attribute>,
    pub(super) into: bool,
    pub(super) is_mut: bool,
}

impl ComponentParam {
    pub(super) fn is_optional(&self) -> bool {
        self.shape.is_optional()
    }
}

enum PropAttrEntry {
    Into(Span),
    Default(Span, Option<syn::Expr>),
}

impl Parse for PropAttrEntry {
    fn parse(input: ParseStream<'_>) -> syn::Result<Self> {
        let key: Ident = input.parse()?;
        match key.to_string().as_str() {
            "into" => {
                if input.peek(Token![=]) {
                    return Err(syn::Error::new(
                        key.span(),
                        "`into` in `#[prop(...)]` takes no value",
                    ));
                }
                Ok(Self::Into(key.span()))
            }
            "default" => {
                if input.peek(Token![=]) {
                    input.parse::<Token![=]>()?;
                    let expr: syn::Expr = input.parse()?;
                    Ok(Self::Default(key.span(), Some(expr)))
                } else {
                    Ok(Self::Default(key.span(), None))
                }
            }
            other => Err(syn::Error::new(
                key.span(),
                format!(
                    "unknown `#[prop(...)]` argument `{other}`; expected `into`, `default`, or `default = <expr>`"
                ),
            )),
        }
    }
}

fn parse_prop_attrs(
    attrs: &mut Vec<Attribute>,
) -> syn::Result<(Vec<Attribute>, bool, Option<PropDefault>)> {
    let mut doc_attrs = Vec::new();
    let mut into = false;
    let mut default: Option<PropDefault> = None;
    let mut kept = Vec::with_capacity(attrs.len());

    for attr in attrs.drain(..) {
        if attr.path().is_ident("doc") {
            doc_attrs.push(attr);
            continue;
        }
        if attr.path().is_ident("prop") {
            let entries =
                attr.parse_args_with(Punctuated::<PropAttrEntry, Token![,]>::parse_terminated)?;
            if entries.is_empty() {
                return Err(syn::Error::new(
                    attr.span(),
                    "`#[prop(...)]` requires at least one argument (`into`, `default`, or `default = <expr>`)",
                ));
            }
            for entry in entries {
                match entry {
                    PropAttrEntry::Into(span) => {
                        if into {
                            return Err(syn::Error::new(
                                span,
                                "duplicate `into` in `#[prop(...)]`",
                            ));
                        }
                        into = true;
                    }
                    PropAttrEntry::Default(span, expr) => {
                        if default.is_some() {
                            return Err(syn::Error::new(
                                span,
                                "duplicate `default` in `#[prop(...)]`",
                            ));
                        }
                        default = Some(match expr {
                            Some(e) => PropDefault::Expr(e),
                            None => PropDefault::DefaultTrait,
                        });
                    }
                }
            }
            continue;
        }
        kept.push(attr);
    }

    *attrs = kept;
    Ok((doc_attrs, into, default))
}

pub(super) fn validate_signature(item_fn: &ItemFn, attr: &ComponentAttr) -> syn::Result<()> {
    let sig = &item_fn.sig;
    if let Some(kw) = &sig.asyncness {
        return Err(syn::Error::new(
            kw.span(),
            "`#[component]` does not support `async fn`; React components must be synchronous functions (use `use_promise` / `Suspense` or `use_effect` for async data)",
        ));
    }
    if let Some(kw) = &sig.constness {
        return Err(syn::Error::new(
            kw.span(),
            "`#[component]` does not support `const fn`",
        ));
    }
    if let Some(kw) = &sig.unsafety {
        return Err(syn::Error::new(
            kw.span(),
            "`#[component]` does not support `unsafe fn`",
        ));
    }
    if let Some(abi) = &sig.abi {
        return Err(syn::Error::new(
            abi.span(),
            "`#[component]` does not support `extern` functions",
        ));
    }
    if let Some(variadic) = &sig.variadic {
        return Err(syn::Error::new(
            variadic.span(),
            "`#[component]` does not support variadic functions",
        ));
    }
    if !sig.generics.params.is_empty() && attr.is_exported() {
        return Err(syn::Error::new(
            sig.generics.span(),
            "`#[component(export)]` does not support generic parameters because JavaScript exports must be monomorphic",
        ));
    }
    Ok(())
}

pub(super) fn extract_params(item_fn: &mut ItemFn) -> syn::Result<Vec<ComponentParam>> {
    let mut params = Vec::with_capacity(item_fn.sig.inputs.len());
    for arg in &mut item_fn.sig.inputs {
        match arg {
            FnArg::Receiver(recv) => {
                return Err(syn::Error::new(
                    recv.span(),
                    "`#[component]` functions cannot take a `self` receiver",
                ));
            }
            FnArg::Typed(pat_type) => {
                let (ident, is_mut) = match pat_type.pat.as_ref() {
                    Pat::Ident(pat_ident)
                        if pat_ident.by_ref.is_none() && pat_ident.subpat.is_none() =>
                    {
                        (pat_ident.ident.clone(), pat_ident.mutability.is_some())
                    }
                    other => {
                        return Err(syn::Error::new(
                            other.span(),
                            "`#[component]` parameters must be simple identifiers (`name: Type` or `mut name: Type`)",
                        ));
                    }
                };
                if ident == "key" {
                    return Err(syn::Error::new(
                        ident.span(),
                        "`key` is reserved by React for list reconciliation and cannot be used as a component prop",
                    ));
                }
                if ident == "build" {
                    return Err(syn::Error::new(
                        ident.span(),
                        "`build` is reserved by the generated component props builder and cannot be used as a prop name",
                    ));
                }
                let (doc_attrs, into, default) = parse_prop_attrs(&mut pat_type.attrs)?;
                let shape = PropShape::from_type((*pat_type.ty).clone(), default);
                params.push(ComponentParam {
                    ident,
                    shape,
                    doc_attrs,
                    into,
                    is_mut,
                });
            }
        }
    }
    Ok(params)
}
