//! Implementation of the `#[component]` procedural attribute macro for `mires-react`.

use proc_macro2::{Span, TokenStream};
use quote::{format_ident, quote};
use syn::parse::{Parse, ParseStream};
use syn::punctuated::Punctuated;
use syn::spanned::Spanned;
use syn::{
    Attribute, FnArg, GenericArgument, Ident, ItemFn, LitStr, Pat, PathArguments, Token, Type,
};

/// Expands `#[component(...)]` on a React component function.
pub(crate) fn expand_component(attr: TokenStream, item: TokenStream) -> syn::Result<TokenStream> {
    let parsed_attr: ComponentAttr = syn::parse2(attr)?;
    let mut item_fn: ItemFn = syn::parse2(item)?;

    validate_signature(&item_fn, &parsed_attr)?;
    let generics = ComponentGenerics::from_syn(&item_fn.sig.generics)?;
    let params = extract_params(&mut item_fn)?;
    let orig_fn = item_fn.clone();
    let hook_sig = collect_hook_signature_hash(&orig_fn.block);
    let support_tokens;
    let js_export_attr;
    let is_flattened;
    let direct_export_sig_marker: Option<String>;
    {
        let fn_ident = &item_fn.sig.ident;
        let fn_raw_name = strip_raw_ident(fn_ident);
        let display_name = parsed_attr.display_name(&fn_raw_name);
        let refresh_suffix = format!("::{display_name}");
        let vis = &item_fn.vis;
        let cfg_attrs: Vec<&Attribute> = item_fn
            .attrs
            .iter()
            .filter(|a| a.path().is_ident("cfg"))
            .collect();
        let doc_attrs: Vec<&Attribute> = item_fn
            .attrs
            .iter()
            .filter(|a| a.path().is_ident("doc"))
            .collect();

        let param_tys: Vec<&Type> = params.iter().map(|p| &p.ty).collect();
        let (ssr_plan, ssr_companion) = if crate::ssr::is_ssr_eligible(&orig_fn) {
            let ssr_fn_ident = format_ident!("__mires_ssr_{fn_raw_name}");
            let register_root_ssr = crate::ssr::can_register_root_ssr(&orig_fn, &param_tys);
            let companion = crate::ssr::generate_ssr_companion(&orig_fn, &ssr_fn_ident, &cfg_attrs);
            (
                Some(SsrPlan {
                    register_root_ssr,
                    ssr_fn_ident,
                }),
                companion,
            )
        } else {
            (None, quote! {})
        };

        let can_flatten = !parsed_attr.is_exported()
            && !parsed_attr.no_memo
            && !parsed_attr.explicit_react()
            && !orig_fn.block.stmts.is_empty()
            && !block_has_hook(&orig_fn.block)
            && !crate::ssr::contains_early_return(&orig_fn.block)
            && !crate::ssr::is_diverging_tail(&orig_fn.block.stmts);

        let flatten_plan = can_flatten.then(|| build_flatten_plan(&orig_fn));
        is_flattened = flatten_plan.is_some();

        let export_sig_marker = if parsed_attr.is_exported() {
            hook_sig
                .as_ref()
                .map(|sig| format!("__mires_hook_sig:{display_name}:{sig}"))
        } else {
            None
        };

        let (direct_export_attr, export_wrapper) = if parsed_attr.is_exported() {
            if params.is_empty() {
                direct_export_sig_marker = export_sig_marker;
                (
                    build_js_export_attr(&parsed_attr, &fn_raw_name, false),
                    quote! {},
                )
            } else {
                direct_export_sig_marker = None;
                let export_ctx = ExportWrapperCtx {
                    vis,
                    fn_ident,
                    fn_raw_name: &fn_raw_name,
                    display_name: &display_name,
                    attr: &parsed_attr,
                    params: &params,
                    orig_fn: &orig_fn,
                    cfg_attrs: &cfg_attrs,
                    doc_attrs: &doc_attrs,
                    sig_marker: export_sig_marker.as_deref(),
                };
                (quote! {}, emit_export_props_wrapper(&export_ctx))
            }
        } else {
            direct_export_sig_marker = None;
            (quote! {}, quote! {})
        };
        js_export_attr = direct_export_attr;
        let force_react = parsed_attr.explicit_react();
        let standalone_fiber_anchor = !parsed_attr.no_memo && is_flattened;
        let main_support = if params.is_empty() {
            emit_zero_param_support(
                vis,
                fn_ident,
                &fn_raw_name,
                &display_name,
                &refresh_suffix,
                hook_sig.as_deref(),
                &generics,
                &cfg_attrs,
                flatten_plan.as_ref(),
                ssr_plan.as_ref(),
                standalone_fiber_anchor,
                force_react,
            )
        } else {
            emit_props_support(
                vis,
                fn_ident,
                &fn_raw_name,
                &display_name,
                &refresh_suffix,
                hook_sig.as_deref(),
                &generics,
                &params,
                &cfg_attrs,
                flatten_plan.as_ref(),
                ssr_plan.as_ref(),
                standalone_fiber_anchor,
                force_react,
            )
        };
        support_tokens = quote! {
            #ssr_companion
            #main_support
            #export_wrapper
        };
    }

    if parsed_attr.is_exported() && params.is_empty() && !parsed_attr.no_memo {
        if parsed_attr.uses_island_dispatch() {
            let export_stmt = emit_zero_param_export_body(
                &item_fn.sig.ident,
                &orig_fn.block,
                parsed_attr.effective_render_mode(),
            );
            item_fn.block.stmts.clear();
            item_fn.block.stmts.push(export_stmt);
        } else {
            let anchor_tokens = emit_ssa_memo_anchor_tokens();
            let anchor_stmt: syn::Stmt = syn::parse_quote! { #anchor_tokens };
            item_fn.block.stmts.insert(0, anchor_stmt);
        }
    } else if !parsed_attr.no_memo && !is_flattened {
        let anchor_tokens = emit_ssa_memo_anchor_tokens();
        let anchor_stmt: syn::Stmt = syn::parse_quote! { #anchor_tokens };
        item_fn.block.stmts.insert(0, anchor_stmt);
    }

    if let Some(marker) = direct_export_sig_marker {
        let stmt: syn::Stmt = syn::parse_quote! {
            #[cfg(debug_assertions)]
            ::mires_react::__private::mark_hook_sig(#marker);
        };
        item_fn.block.stmts.insert(0, stmt);
    }

    Ok(quote! {
        #js_export_attr
        #[allow(
            non_snake_case,
            reason = "React component functions use PascalCase"
        )]
        #item_fn

        #support_tokens
    })
}

fn emit_ssa_memo_anchor_tokens() -> TokenStream {
    quote! {
        #[allow(unexpected_cfgs, reason = "mires target cfg")]
        {
            #[cfg(mires)]
            let _ = ::mires_react::__private::MemoCache::new(0_u32);
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RenderMode {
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
    const fn dispatch_mode_u32(self) -> u32 {
        match self {
            Self::Auto => 0,
            Self::React => 5,
        }
    }
}

/// Export and optimization configuration parsed from `#[component(...)]`.
#[derive(Default)]
struct ComponentAttr {
    export: Option<ComponentExport>,
    no_memo: bool,
    render: Option<RenderMode>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RenameProps {
    CamelCase,
    None,
}

struct ComponentExport {
    spec: ExportSpec,
    chunk: Option<LitStr>,
    rename_props: RenameProps,
}

enum ExportSpec {
    Named(Option<LitStr>),
    Default,
}

impl ComponentAttr {
    fn is_exported(&self) -> bool {
        self.export.is_some()
    }

    fn effective_render_mode(&self) -> RenderMode {
        self.render.unwrap_or_default()
    }

    fn explicit_react(&self) -> bool {
        self.render == Some(RenderMode::React)
    }

    /// Returns `true` when an exported component should route through `dom_island_dispatch`.
    ///
    /// Default `RenderMode::React` exports without the `direct-dom` feature emit a direct
    /// SSA-memoized React body so `dom_island_rt` is never pulled into lean bundles.
    fn uses_island_dispatch(&self) -> bool {
        match self.effective_render_mode() {
            RenderMode::Auto => true,
            RenderMode::React => cfg!(feature = "direct-dom"),
        }
    }

    fn display_name(&self, fn_name: &str) -> String {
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
                let mode = match lit.value().as_str() {
                    "camelCase" => RenameProps::CamelCase,
                    "snake_case" | "none" => RenameProps::None,
                    other => {
                        return Err(syn::Error::new(
                            lit.span(),
                            format!(
                                "unknown `rename_props` value `{other}`; expected `\"camelCase\"`, \
                                 `\"snake_case\"`, or `\"none\"`"
                            ),
                        ));
                    }
                };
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

enum PropDefault {
    DefaultTrait,
    Expr(syn::Expr),
}

struct ComponentParam {
    ident: Ident,
    ty: Type,
    option_inner: Option<Type>,
    doc_attrs: Vec<Attribute>,
    into: bool,
    is_mut: bool,
    default: Option<PropDefault>,
}

impl ComponentParam {
    fn is_optional(&self) -> bool {
        self.option_inner.is_some() || self.default.is_some()
    }
}

fn collect_hook_signature_hash(block: &syn::Block) -> Option<String> {
    let mut hooks = Vec::new();
    collect_hooks_in_block(block, &mut hooks);
    if hooks.is_empty() {
        return None;
    }
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for (idx, name) in hooks.iter().enumerate() {
        if idx > 0 {
            hash ^= u64::from(b'|');
            hash = hash.wrapping_mul(0x0100_0000_01b3);
        }
        for &b in name.as_bytes() {
            hash ^= u64::from(b);
            hash = hash.wrapping_mul(0x0100_0000_01b3);
        }
    }
    Some(format!("h:{hash:016x}"))
}

fn collect_hooks_in_block(block: &syn::Block, out: &mut Vec<String>) {
    for stmt in &block.stmts {
        match stmt {
            syn::Stmt::Local(local) => {
                if let Some(init) = &local.init {
                    collect_hooks_in_expr(&init.expr, out);
                    if let Some((_, div)) = &init.diverge {
                        collect_hooks_in_expr(div, out);
                    }
                }
            }
            syn::Stmt::Expr(expr, _) => collect_hooks_in_expr(expr, out),
            syn::Stmt::Item(_) | syn::Stmt::Macro(_) => {}
        }
    }
}

fn collect_hooks_in_expr(expr: &syn::Expr, out: &mut Vec<String>) {
    match expr {
        syn::Expr::Call(ec) => {
            if let syn::Expr::Path(p) = &*ec.func {
                if let Some(seg) = p.path.segments.last() {
                    let name = seg.ident.to_string();
                    if name.starts_with("use_") {
                        out.push(name);
                    }
                }
            }
            collect_hooks_in_expr(&ec.func, out);
            for arg in &ec.args {
                collect_hooks_in_expr(arg, out);
            }
        }
        syn::Expr::MethodCall(mc) => {
            collect_hooks_in_expr(&mc.receiver, out);
            for arg in &mc.args {
                collect_hooks_in_expr(arg, out);
            }
        }
        syn::Expr::Block(eb) => collect_hooks_in_block(&eb.block, out),
        syn::Expr::If(ei) => {
            collect_hooks_in_expr(&ei.cond, out);
            collect_hooks_in_block(&ei.then_branch, out);
            if let Some((_, e)) = &ei.else_branch {
                collect_hooks_in_expr(e, out);
            }
        }
        syn::Expr::Match(em) => {
            collect_hooks_in_expr(&em.expr, out);
            for arm in &em.arms {
                if let Some((_, g)) = &arm.guard {
                    collect_hooks_in_expr(g, out);
                }
                collect_hooks_in_expr(&arm.body, out);
            }
        }
        syn::Expr::Paren(ep) => collect_hooks_in_expr(&ep.expr, out),
        syn::Expr::Group(eg) => collect_hooks_in_expr(&eg.expr, out),
        syn::Expr::Tuple(et) => {
            for e in &et.elems {
                collect_hooks_in_expr(e, out);
            }
        }
        syn::Expr::Array(ea) => {
            for e in &ea.elems {
                collect_hooks_in_expr(e, out);
            }
        }
        syn::Expr::Binary(eb) => {
            collect_hooks_in_expr(&eb.left, out);
            collect_hooks_in_expr(&eb.right, out);
        }
        syn::Expr::Unary(eu) => collect_hooks_in_expr(&eu.expr, out),
        syn::Expr::Reference(er) => collect_hooks_in_expr(&er.expr, out),
        syn::Expr::Field(ef) => collect_hooks_in_expr(&ef.base, out),
        syn::Expr::Index(ei) => {
            collect_hooks_in_expr(&ei.expr, out);
            collect_hooks_in_expr(&ei.index, out);
        }
        syn::Expr::Cast(ec) => collect_hooks_in_expr(&ec.expr, out),
        syn::Expr::Let(el) => collect_hooks_in_expr(&el.expr, out),
        syn::Expr::Assign(ea) => {
            collect_hooks_in_expr(&ea.left, out);
            collect_hooks_in_expr(&ea.right, out);
        }
        syn::Expr::Return(er) => {
            if let Some(v) = &er.expr {
                collect_hooks_in_expr(v, out);
            }
        }
        syn::Expr::ForLoop(ef) => {
            collect_hooks_in_expr(&ef.expr, out);
            collect_hooks_in_block(&ef.body, out);
        }
        syn::Expr::While(ew) => {
            collect_hooks_in_expr(&ew.cond, out);
            collect_hooks_in_block(&ew.body, out);
        }
        syn::Expr::Loop(el) => collect_hooks_in_block(&el.body, out),
        syn::Expr::Struct(es) => {
            for f in &es.fields {
                collect_hooks_in_expr(&f.expr, out);
            }
            if let Some(r) = &es.rest {
                collect_hooks_in_expr(r, out);
            }
        }
        // Do not descend into closures (event handlers / effect bodies do not call component hooks).
        _ => {}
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

fn strip_raw_ident(ident: &Ident) -> String {
    let raw = ident.to_string();
    raw.strip_prefix("r#").unwrap_or(&raw).to_owned()
}

fn validate_signature(item_fn: &ItemFn, attr: &ComponentAttr) -> syn::Result<()> {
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

struct ComponentGenerics {
    type_params: Vec<syn::TypeParam>,
    const_params: Vec<syn::ConstParam>,
    where_preds: Vec<syn::WherePredicate>,
}

impl ComponentGenerics {
    fn from_syn(generics: &syn::Generics) -> syn::Result<Self> {
        let mut type_params = Vec::new();
        let mut const_params = Vec::new();
        let mut where_preds: Vec<syn::WherePredicate> = Vec::new();
        for param in &generics.params {
            match param {
                syn::GenericParam::Lifetime(lt) => {
                    return Err(syn::Error::new(
                        lt.span(),
                        "`#[component]` does not support lifetime parameters; use owned types or `'static` references",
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

    fn arg_tokens(&self) -> TokenStream {
        if self.is_empty() {
            return quote! {};
        }
        let t_ids = self.type_params.iter().map(|t| &t.ident);
        let c_ids = self.const_params.iter().map(|c| &c.ident);
        quote! { <#(#t_ids,)* #(#c_ids),*> }
    }

    fn turbofish_tokens(&self) -> TokenStream {
        if self.is_empty() {
            return quote! {};
        }
        let args = self.arg_tokens();
        quote! { ::#args }
    }

    fn where_clause_tokens(&self) -> TokenStream {
        if self.where_preds.is_empty() {
            return quote! {};
        }
        let preds = &self.where_preds;
        quote! { where #(#preds,)* }
    }

    fn where_clause_with(&self, extra: &[TokenStream]) -> TokenStream {
        if self.where_preds.is_empty() && extra.is_empty() {
            return quote! {};
        }
        let preds = &self.where_preds;
        quote! { where #(#preds,)* #(#extra,)* }
    }

    fn static_bounds(&self) -> Vec<TokenStream> {
        self.type_params
            .iter()
            .map(|tp| {
                let id = &tp.ident;
                quote! { #id: 'static }
            })
            .collect()
    }

    fn phantom_ty(&self) -> TokenStream {
        let t_ids = self.type_params.iter().map(|t| &t.ident);
        quote! { ::core::marker::PhantomData<fn() -> (#(#t_ids,)*)> }
    }

    fn builder_decl_tokens(&self, req_type_params: &[Ident]) -> TokenStream {
        if self.is_empty() && req_type_params.is_empty() {
            return quote! {};
        }
        let mut items: Vec<TokenStream> = Vec::with_capacity(
            self.type_params.len() + req_type_params.len() + self.const_params.len(),
        );
        for tp in &self.type_params {
            items.push(quote! { #tp });
        }
        for rp in req_type_params {
            items.push(quote! { #rp });
        }
        for cp in &self.const_params {
            items.push(quote! { #cp });
        }
        quote! { <#(#items),*> }
    }

    fn builder_args_tokens(&self, req_args: &[TokenStream]) -> TokenStream {
        if self.is_empty() && req_args.is_empty() {
            return quote! {};
        }
        let mut items: Vec<TokenStream> =
            Vec::with_capacity(self.type_params.len() + req_args.len() + self.const_params.len());
        for tp in &self.type_params {
            let id = &tp.ident;
            items.push(quote! { #id });
        }
        for ra in req_args {
            items.push(ra.clone());
        }
        for cp in &self.const_params {
            let id = &cp.ident;
            items.push(quote! { #id });
        }
        quote! { <#(#items),*> }
    }
}

fn extract_params(item_fn: &mut ItemFn) -> syn::Result<Vec<ComponentParam>> {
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
                let ty = (*pat_type.ty).clone();
                let option_inner = option_inner_type(&ty).cloned();
                params.push(ComponentParam {
                    ident,
                    ty,
                    option_inner,
                    doc_attrs,
                    into,
                    is_mut,
                    default,
                });
            }
        }
    }
    Ok(params)
}

fn unwrap_type_group(mut ty: &Type) -> &Type {
    while let Type::Group(group) = ty {
        ty = &group.elem;
    }
    ty
}

fn option_inner_type(ty: &Type) -> Option<&Type> {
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

/// Recognizes `Callback` / `Callback<()>` / `Callback<T>` (bare or qualified with `mires_react`).
enum CallbackArg<'a> {
    Unit,
    Typed(&'a Type),
}

fn callback_arg_type(ty: &Type) -> Option<CallbackArg<'_>> {
    let Type::Path(type_path) = unwrap_type_group(ty) else {
        return None;
    };
    if type_path.qself.is_some() {
        return None;
    }
    let segments: Vec<&syn::PathSegment> = type_path.path.segments.iter().collect();
    let matches_path = match segments.as_slice() {
        [seg] => seg.ident == "Callback",
        [a, b] => {
            matches!(
                a.ident.to_string().as_str(),
                "mires_react" | "events" | "prelude"
            ) && b.ident == "Callback"
        }
        [a, b, c] => {
            a.ident == "mires_react"
                && matches!(b.ident.to_string().as_str(), "events" | "prelude")
                && c.ident == "Callback"
        }
        _ => false,
    };
    if !matches_path {
        return None;
    }
    let last = segments.last()?;
    match &last.arguments {
        PathArguments::None => Some(CallbackArg::Unit),
        PathArguments::AngleBracketed(args) if args.args.len() == 1 => match args.args.first() {
            Some(GenericArgument::Type(inner)) => {
                if matches!(unwrap_type_group(inner), Type::Tuple(t) if t.elems.is_empty()) {
                    Some(CallbackArg::Unit)
                } else {
                    Some(CallbackArg::Typed(inner))
                }
            }
            _ => None,
        },
        _ => None,
    }
}

fn build_js_export_attr(
    attr: &ComponentAttr,
    fn_raw_name: &str,
    explicit_default_name: bool,
) -> TokenStream {
    let Some(export) = &attr.export else {
        return quote! {};
    };
    let mut parts: Vec<TokenStream> = Vec::new();
    match &export.spec {
        ExportSpec::Named(Some(lit)) => {
            parts.push(quote! { name = #lit });
        }
        ExportSpec::Named(None) => {
            parts.push(quote! { name = #fn_raw_name });
        }
        ExportSpec::Default => {
            parts.push(quote! { default });
            if explicit_default_name {
                parts.push(quote! { name = #fn_raw_name });
            }
        }
    }
    if let Some(chunk_lit) = &export.chunk {
        parts.push(quote! { chunk = #chunk_lit });
    }
    parts.push(quote! { crate = ::mires_react::__private::mires });

    quote! {
        #[::mires_react::__private::mires::js_export(#(#parts),*)]
    }
}

struct ExportWrapperCtx<'a> {
    vis: &'a syn::Visibility,
    fn_ident: &'a Ident,
    fn_raw_name: &'a str,
    display_name: &'a str,
    attr: &'a ComponentAttr,
    params: &'a [ComponentParam],
    orig_fn: &'a ItemFn,
    cfg_attrs: &'a [&'a Attribute],
    doc_attrs: &'a [&'a Attribute],
    sig_marker: Option<&'a str>,
}

struct ExportPropPlan<'a> {
    param: &'a ComponentParam,
    raw_ident: Ident,
    struct_field: TokenStream,
    fwd_expr: TokenStream,
    none_expr: Option<TokenStream>,
    decode_expr: TokenStream,
}

fn build_export_prop_plan<'a>(
    p: &'a ComponentParam,
    display_name: &str,
    rename_props: RenameProps,
) -> ExportPropPlan<'a> {
    let id = &p.ident;
    let raw_prop_name = strip_raw_ident(id);
    let js_key = rename_export_prop_key(id, rename_props);
    let raw_ident = format_ident!("__mires_raw_{raw_prop_name}", span = Span::mixed_site());
    let p_docs = &p.doc_attrs;
    let default_expr_tokens = p.default.as_ref().map(|d| match d {
        PropDefault::DefaultTrait => quote! { ::core::default::Default::default() },
        PropDefault::Expr(expr) => quote! { (#expr) },
    });

    let wrap_opt = |base: TokenStream, def: &Option<TokenStream>| match def {
        Some(def) => quote! {
            match #base {
                ::core::option::Option::Some(__mires_v) => ::core::option::Option::Some(__mires_v),
                ::core::option::Option::None => #def,
            }
        },
        None => base,
    };

    if let Some(opt_inner) = &p.option_inner {
        let (field_ty, map_fn): (TokenStream, Option<TokenStream>) =
            match callback_arg_type(opt_inner) {
                Some(CallbackArg::Unit) => (
                    quote! {
                        ::core::option::Option<
                            ::mires_react::__private::mires::JsCallback<(), ()>
                        >
                    },
                    Some(quote! { ::mires_react::__private::js_callback0_to_callback }),
                ),
                Some(CallbackArg::Typed(arg_ty)) => (
                    quote! {
                        ::core::option::Option<
                            ::mires_react::__private::mires::JsCallback<(#arg_ty,), ()>
                        >
                    },
                    Some(quote! { ::mires_react::__private::js_callback_to_callback }),
                ),
                None => {
                    let ty = &p.ty;
                    (quote! { #ty }, None)
                }
            };
        let raw_decode = quote! {
            ::mires_react::__private::export_decode_prop_named::<#field_ty>(
                #raw_ident,
                #display_name,
                #js_key,
            )
        };
        let (base_fwd, base_decode) = match map_fn {
            Some(cb) => (
                quote! { __mires_props.#id.map(#cb) },
                quote! { (#raw_decode).map(#cb) },
            ),
            None => (quote! { __mires_props.#id }, raw_decode),
        };
        let fwd_expr = wrap_opt(base_fwd, &default_expr_tokens);
        let decode_expr = wrap_opt(base_decode, &default_expr_tokens);
        let none_val =
            default_expr_tokens.unwrap_or_else(|| quote! { ::core::option::Option::None });
        return ExportPropPlan {
            param: p,
            raw_ident,
            struct_field: quote! {
                #(#p_docs)*
                pub #id: #field_ty
            },
            fwd_expr,
            none_expr: Some(none_val),
            decode_expr,
        };
    }

    if let Some(def) = &default_expr_tokens {
        let (field_ty, map_fn): (TokenStream, Option<TokenStream>) = match callback_arg_type(&p.ty)
        {
            Some(CallbackArg::Unit) => (
                quote! {
                    ::core::option::Option<
                        ::mires_react::__private::mires::JsCallback<(), ()>
                    >
                },
                Some(quote! { ::mires_react::__private::js_callback0_to_callback }),
            ),
            Some(CallbackArg::Typed(arg_ty)) => (
                quote! {
                    ::core::option::Option<
                        ::mires_react::__private::mires::JsCallback<(#arg_ty,), ()>
                    >
                },
                Some(quote! { ::mires_react::__private::js_callback_to_callback }),
            ),
            None => {
                let ty = &p.ty;
                (quote! { ::core::option::Option<#ty> }, None)
            }
        };
        let raw_decode = quote! {
            ::mires_react::__private::export_decode_prop_named::<#field_ty>(
                #raw_ident,
                #display_name,
                #js_key,
            )
        };
        let (base_fwd, base_decode) = match map_fn {
            Some(cb) => (
                quote! { __mires_props.#id.map(#cb) },
                quote! { (#raw_decode).map(#cb) },
            ),
            None => (quote! { __mires_props.#id }, quote! { (#raw_decode) }),
        };
        return ExportPropPlan {
            param: p,
            raw_ident,
            struct_field: quote! {
                #(#p_docs)*
                pub #id: #field_ty
            },
            fwd_expr: quote! { #base_fwd.unwrap_or_else(|| #def) },
            none_expr: Some(def.clone()),
            decode_expr: quote! { #base_decode.unwrap_or_else(|| #def) },
        };
    }

    let (field_ty, wrap_fn): (TokenStream, Option<TokenStream>) = match callback_arg_type(&p.ty) {
        Some(CallbackArg::Unit) => (
            quote! { ::mires_react::__private::mires::JsCallback<(), ()> },
            Some(quote! { ::mires_react::__private::js_callback0_to_callback }),
        ),
        Some(CallbackArg::Typed(arg_ty)) => (
            quote! { ::mires_react::__private::mires::JsCallback<(#arg_ty,), ()> },
            Some(quote! { ::mires_react::__private::js_callback_to_callback }),
        ),
        None => {
            let ty = &p.ty;
            (quote! { #ty }, None)
        }
    };
    let raw_decode = quote! {
        ::mires_react::__private::export_decode_prop_named::<#field_ty>(
            #raw_ident,
            #display_name,
            #js_key,
        )
    };
    let (fwd_expr, decode_expr) = match wrap_fn {
        Some(cb) => (
            quote! { #cb(__mires_props.#id) },
            quote! { #cb(#raw_decode) },
        ),
        None => (quote! { __mires_props.#id }, raw_decode),
    };
    ExportPropPlan {
        param: p,
        raw_ident,
        struct_field: quote! {
            #(#p_docs)*
            pub #id: #field_ty
        },
        fwd_expr,
        none_expr: None,
        decode_expr,
    }
}

fn emit_export_props_wrapper(ctx: &ExportWrapperCtx<'_>) -> TokenStream {
    let vis = ctx.vis;
    let fn_ident = ctx.fn_ident;
    let fn_raw_name = ctx.fn_raw_name;
    let display_name = ctx.display_name;
    let attr = ctx.attr;
    let params = ctx.params;
    let cfg_attrs = ctx.cfg_attrs;
    let doc_attrs = ctx.doc_attrs;

    let props_struct_ident = format_ident!("{display_name}Props");
    let internal_props_ident = format_ident!("__MiresProps_{fn_raw_name}");
    let wrapper_ident = format_ident!("__mires_export_{fn_raw_name}");
    let js_export_fn_attr = build_js_export_attr(attr, fn_raw_name, true);
    let rename_props = attr
        .export
        .as_ref()
        .map_or(RenameProps::CamelCase, |e| e.rename_props);
    let props_export_attr = match rename_props {
        RenameProps::CamelCase => quote! {
            #[::mires_react::__private::mires::js_export(
                rename_all = "camelCase",
                crate = ::mires_react::__private::mires
            )]
        },
        RenameProps::None => quote! {
            #[::mires_react::__private::mires::js_export(
                crate = ::mires_react::__private::mires
            )]
        },
    };

    let plans: Vec<ExportPropPlan<'_>> = params
        .iter()
        .map(|p| build_export_prop_plan(p, display_name, rename_props))
        .collect();
    let mut struct_fields = Vec::with_capacity(plans.len());
    let mut forwarded_args = Vec::with_capacity(plans.len());
    let mut from_fields = Vec::with_capacity(plans.len());
    let mut none_args = Vec::with_capacity(plans.len());
    let all_optional = params.iter().all(ComponentParam::is_optional);

    for plan in &plans {
        let id = &plan.param.ident;
        let fwd_expr = &plan.fwd_expr;
        struct_fields.push(plan.struct_field.clone());
        from_fields.push(quote! { #id: #fwd_expr });
        forwarded_args.push(fwd_expr.clone());
        if let Some(n) = &plan.none_expr {
            none_args.push(n.clone());
        }
    }

    let sig_stmt = ctx.sig_marker.map(|marker| {
        quote! {
            #[cfg(debug_assertions)]
            ::mires_react::__private::mark_hook_sig(#marker);
        }
    });

    let wrapper_fn_host = if all_optional {
        quote! {
            #(#cfg_attrs)*
            #[allow(
                non_snake_case,
                dead_code,
                reason = "host-side typed props-object wrapper for JS-exported React component"
            )]
            #(#doc_attrs)*
            #[doc(hidden)]
            #vis fn #wrapper_ident(
                props: ::core::option::Option<#props_struct_ident>,
            ) -> ::mires_react::__private::Element {
                #sig_stmt
                match props {
                    ::core::option::Option::Some(__mires_props) => #fn_ident(#(#forwarded_args),*),
                    ::core::option::Option::None => #fn_ident(#(#none_args),*),
                }
            }
        }
    } else {
        quote! {
            #(#cfg_attrs)*
            #[allow(
                non_snake_case,
                dead_code,
                reason = "host-side typed props-object wrapper for JS-exported React component"
            )]
            #(#doc_attrs)*
            #[doc(hidden)]
            #vis fn #wrapper_ident(
                props: #props_struct_ident,
            ) -> ::mires_react::__private::Element {
                #sig_stmt
                let __mires_props = props;
                #fn_ident(#(#forwarded_args),*)
            }
        }
    };

    let wrapper_fn_mires = emit_export_mires_wrapper(
        ctx,
        &props_struct_ident,
        &wrapper_ident,
        &js_export_fn_attr,
        rename_props,
        all_optional,
        &plans,
    );

    quote! {
        #(#cfg_attrs)*
        #props_export_attr
        #[allow(
            non_camel_case_types,
            non_snake_case,
            dead_code,
            reason = "generated JS-exported React component props struct"
        )]
        #vis struct #props_struct_ident {
            #(#struct_fields,)*
        }

        #(#cfg_attrs)*
        impl ::core::convert::From<#props_struct_ident> for #internal_props_ident {
            #[inline]
            fn from(__mires_props: #props_struct_ident) -> Self {
                Self {
                    #(#from_fields,)*
                }
            }
        }

        #wrapper_fn_host
        #wrapper_fn_mires
    }
}

fn emit_export_mires_wrapper(
    ctx: &ExportWrapperCtx<'_>,
    props_struct_ident: &Ident,
    wrapper_ident: &Ident,
    js_export_fn_attr: &TokenStream,
    rename_props: RenameProps,
    all_optional: bool,
    plans: &[ExportPropPlan<'_>],
) -> TokenStream {
    let fn_ident = ctx.fn_ident;
    let display_name = ctx.display_name;
    let cfg_attrs = ctx.cfg_attrs;
    let doc_attrs = ctx.doc_attrs;
    let sig_stmt = ctx.sig_marker.map(|marker| {
        quote! {
            #[cfg(debug_assertions)]
            ::mires_react::__private::mark_hook_sig(#marker);
        }
    });

    let (param_sig, raw_obj_init, raw_extracts) = if all_optional {
        let extracts: Vec<TokenStream> = plans
            .iter()
            .map(|plan| {
                let raw_ident = &plan.raw_ident;
                let js_key = rename_export_prop_key(&plan.param.ident, rename_props);
                quote! {
                    let #raw_ident = if __mires_has_props {
                        ::mires_react::__private::mires::js_prop_get(__mires_raw_props, #js_key)
                    } else {
                        ::mires_react::__private::mires::JsValue::undefined()
                    };
                }
            })
            .collect();
        (
            quote! {
                props: ::core::option::Option<
                    ::mires_react::__private::RawExportProps<#props_struct_ident>
                >
            },
            quote! {
                let (__mires_has_props, __mires_raw_props) = match props {
                    ::core::option::Option::Some(__mires_p) => {
                        let __mires_v = __mires_p.as_value();
                        ::mires_react::__private::assert_props_object_named(
                            __mires_v,
                            #display_name,
                        );
                        (true, __mires_v)
                    }
                    ::core::option::Option::None => {
                        (false, ::mires_react::__private::mires::JsValue::undefined())
                    }
                };
            },
            extracts,
        )
    } else {
        let extracts: Vec<TokenStream> = plans
            .iter()
            .map(|plan| {
                let raw_ident = &plan.raw_ident;
                let js_key = rename_export_prop_key(&plan.param.ident, rename_props);
                quote! {
                    let #raw_ident =
                        ::mires_react::__private::mires::js_prop_get(__mires_raw_props, #js_key);
                }
            })
            .collect();
        (
            quote! { props: ::mires_react::__private::RawExportProps<#props_struct_ident> },
            quote! {
                let __mires_raw_props = props.as_value();
                ::mires_react::__private::assert_props_object_named(
                    __mires_raw_props,
                    #display_name,
                );
            },
            extracts,
        )
    };

    let mut island_body_fn = quote! {};
    let body_tokens = if !ctx.attr.no_memo {
        let plain_body = emit_plain_export_body(ctx.orig_fn, plans);
        let ssa_vdom_tokens = quote! {
            let _ = ::mires_react::__private::MemoCache::new(0_u32);
            #plain_body
        };
        if ctx.attr.uses_island_dispatch() {
            let fn_raw_name = ctx.fn_raw_name;
            let island_body_ident = format_ident!("__mires_island_body_{fn_raw_name}");
            let island_has_props_init = if all_optional {
                quote! {
                    let __mires_has_props = !__mires_raw_props.is_undefined();
                }
            } else {
                quote! {}
            };
            island_body_fn = quote! {
                #[cfg(all(mires, not(debug_assertions)))]
                #[inline(never)]
                #[allow(
                    non_snake_case,
                    dead_code,
                    unused_variables,
                    unused_mut,
                    clippy::all,
                    reason = "linker-driven Direct-DOM island render body for exported component"
                )]
                #[doc(hidden)]
                fn #island_body_ident(
                    __mires_raw_props: ::mires_react::__private::mires::JsValue,
                ) -> ::mires_react::__private::Element {
                    #island_has_props_init
                    #(#raw_extracts)*
                    #ssa_vdom_tokens
                }
            };
            let dispatch_mode = ctx.attr.effective_render_mode().dispatch_mode_u32();
            let dispatch_tokens = quote! {
                let __mires_body_fn = ::mires_react::__private::mires::js_once(|| {
                    ::mires_react::__private::mires::JsFn::<
                        (::mires_react::__private::mires::JsValue,),
                        ::mires_react::__private::Element,
                    >::new(|__mires_p: ::mires_react::__private::mires::JsValue| {
                        #island_body_ident(__mires_p)
                    })
                });
                ::mires_react::__private::dom_island_dispatch(
                    __mires_raw_props,
                    __mires_body_fn,
                    #dispatch_mode,
                )
            };
            quote! {
                #[cfg(debug_assertions)]
                {
                    #(#raw_extracts)*
                    #ssa_vdom_tokens
                }
                #[cfg(not(debug_assertions))]
                {
                    #dispatch_tokens
                }
            }
        } else {
            quote! {
                #(#raw_extracts)*
                #ssa_vdom_tokens
            }
        }
    } else {
        let forward = emit_uncached_export_forward(fn_ident, plans);
        quote! {
            #(#raw_extracts)*
            #forward
        }
    };

    quote! {
        #(#cfg_attrs)*
        #[allow(
            unexpected_cfgs,
            reason = "mires target cfg"
        )]
        const _: () = {
            #[cfg(mires)]
            #[allow(
                non_snake_case,
                dead_code,
                unused_variables,
                unused_mut,
                reason = "JS-exported React component raw-prop wrapper"
            )]
            #(#doc_attrs)*
            #js_export_fn_attr
            #[doc(hidden)]
            fn #wrapper_ident(
                #param_sig,
            ) -> ::mires_react::__private::Element {
                #sig_stmt
                #raw_obj_init
                #body_tokens
            }

            #island_body_fn
        };
    }
}

fn emit_zero_param_linker_island_dispatch(
    fn_raw_name: &str,
    plain_stmts: &[syn::Stmt],
    render: RenderMode,
) -> TokenStream {
    let island_body_ident = format_ident!("__mires_island_body_{fn_raw_name}");
    let dispatch_mode = render.dispatch_mode_u32();
    quote! {
        #[inline(never)]
        #[allow(
            non_snake_case,
            unused_variables,
            unused_mut,
            clippy::all,
            reason = "linker-driven Direct-DOM island render body for exported component"
        )]
        fn #island_body_ident(
            _raw: ::mires_react::__private::mires::JsValue,
        ) -> ::mires_react::__private::Element {
            let _ = ::mires_react::__private::MemoCache::new(0_u32);
            #(#plain_stmts)*
        }
        let __mires_body_fn = ::mires_react::__private::mires::js_once(|| {
            ::mires_react::__private::mires::JsFn::<
                (::mires_react::__private::mires::JsValue,),
                ::mires_react::__private::Element,
            >::new(|__mires_p: ::mires_react::__private::mires::JsValue| {
                #island_body_ident(__mires_p)
            })
        });
        ::mires_react::__private::dom_island_dispatch(
            ::mires_react::__private::mires::JsValue::undefined(),
            __mires_body_fn,
            #dispatch_mode,
        )
    }
}

fn emit_zero_param_export_body(
    fn_ident: &Ident,
    orig_block: &syn::Block,
    render: RenderMode,
) -> syn::Stmt {
    let fn_raw_name = strip_raw_ident(fn_ident);
    let plain_stmts = &orig_block.stmts;
    let linker_dispatch = emit_zero_param_linker_island_dispatch(&fn_raw_name, plain_stmts, render);

    syn::parse_quote! {
        #[allow(
            unexpected_cfgs,
            unused_variables,
            unused_mut,
            reason = "mires target release Direct-DOM island dispatch"
        )]
        {
            #[cfg(all(mires, not(debug_assertions)))]
            {
                #linker_dispatch
            }
            #[cfg(not(all(mires, not(debug_assertions))))]
            {
                #[cfg(mires)]
                let _ = ::mires_react::__private::MemoCache::new(0_u32);
                #(#plain_stmts)*
            }
        }
    }
}

fn emit_plain_export_body(orig_fn: &ItemFn, plans: &[ExportPropPlan<'_>]) -> TokenStream {
    let param_binds = plans.iter().map(|plan| {
        let p = plan.param;
        let id = &p.ident;
        let ty = &p.ty;
        let decoded = &plan.decode_expr;
        let mut_kw = if p.is_mut {
            quote! { mut }
        } else {
            quote! {}
        };
        quote! { let #mut_kw #id: #ty = #decoded; }
    });
    let stmts = &orig_fn.block.stmts;
    quote! {
        #[allow(
            unused_variables,
            unused_mut,
            reason = "linker-driven SSA memo and Direct-DOM island body"
        )]
        {
            #(#param_binds)*
            #(#stmts)*
        }
    }
}

fn emit_uncached_export_forward(fn_ident: &Ident, plans: &[ExportPropPlan<'_>]) -> TokenStream {
    let decoded_args = plans.iter().map(|plan| &plan.decode_expr);
    quote! { #fn_ident(#(#decoded_args),*) }
}

fn rename_export_prop_key(ident: &Ident, mode: RenameProps) -> String {
    let clean = strip_raw_ident(ident);
    if mode == RenameProps::None {
        return clean;
    }
    if clean.contains('_') {
        let leading = clean.bytes().take_while(|&b| b == b'_').count();
        let rest = &clean[leading..];
        if rest.is_empty() {
            return clean;
        }
        let trailing = rest.bytes().rev().take_while(|&b| b == b'_').count();
        let core = &rest[..rest.len() - trailing];
        let mut out = String::with_capacity(clean.len());
        out.push_str(&clean[..leading]);
        let mut first_segment = true;
        for part in core.split('_') {
            if part.is_empty() {
                continue;
            }
            if first_segment {
                out.push_str(part);
                first_segment = false;
            } else {
                let mut chars = part.chars();
                if let Some(first) = chars.next() {
                    out.push(first.to_ascii_uppercase());
                    out.push_str(chars.as_str());
                }
            }
        }
        out.push_str(&rest[rest.len() - trailing..]);
        return out;
    }
    let bytes = clean.as_bytes();
    let mut words = Vec::new();
    let mut start = 0usize;
    for i in 1..bytes.len() {
        let prev = bytes[i - 1];
        let curr = bytes[i];
        let next_lower = bytes.get(i + 1).is_some_and(u8::is_ascii_lowercase);
        let split = (prev.is_ascii_lowercase() && curr.is_ascii_uppercase())
            || (prev.is_ascii_digit() && curr.is_ascii_uppercase())
            || (prev.is_ascii_uppercase() && curr.is_ascii_uppercase() && next_lower);
        if split {
            words.push(&clean[start..i]);
            start = i;
        }
    }
    if start < bytes.len() {
        words.push(&clean[start..]);
    }
    if words.is_empty() {
        return clean;
    }
    let mut out = String::with_capacity(clean.len());
    for (idx, word) in words.iter().enumerate() {
        if idx == 0 {
            out.push_str(&word.to_ascii_lowercase());
        } else {
            let mut chars = word.chars();
            if let Some(first) = chars.next() {
                out.push(first.to_ascii_uppercase());
                out.push_str(&chars.as_str().to_ascii_lowercase());
            }
        }
    }
    out
}

fn unwrap_expr(mut expr: &syn::Expr) -> &syn::Expr {
    loop {
        match expr {
            syn::Expr::Group(g) => expr = &g.expr,
            syn::Expr::Paren(p) => expr = &p.expr,
            _ => return expr,
        }
    }
}

fn block_has_hook(block: &syn::Block) -> bool {
    block.stmts.iter().any(stmt_has_hook)
}

fn stmt_has_hook(stmt: &syn::Stmt) -> bool {
    match stmt {
        syn::Stmt::Local(l) => l.init.as_ref().is_some_and(|init| {
            expr_has_hook(&init.expr)
                || init.diverge.as_ref().is_some_and(|(_, e)| expr_has_hook(e))
        }),
        syn::Stmt::Expr(e, _) => expr_has_hook(e),
        syn::Stmt::Item(_) | syn::Stmt::Macro(_) => false,
    }
}

fn direct_hook_callee_name(expr: &syn::Expr) -> Option<String> {
    let syn::Expr::Call(call) = unwrap_expr(expr) else {
        return None;
    };
    let syn::Expr::Path(p) = unwrap_expr(&call.func) else {
        return None;
    };
    let last = p.path.segments.last()?.ident.to_string();
    last.starts_with("use_").then_some(last)
}

fn expr_has_hook(expr: &syn::Expr) -> bool {
    if direct_hook_callee_name(expr).is_some() {
        return true;
    }
    match expr {
        syn::Expr::Call(ec) => expr_has_hook(&ec.func) || ec.args.iter().any(expr_has_hook),
        syn::Expr::MethodCall(mc) => {
            expr_has_hook(&mc.receiver) || mc.args.iter().any(expr_has_hook)
        }
        syn::Expr::Block(eb) => block_has_hook(&eb.block),
        syn::Expr::If(ei) => {
            expr_has_hook(&ei.cond)
                || block_has_hook(&ei.then_branch)
                || ei
                    .else_branch
                    .as_ref()
                    .is_some_and(|(_, e)| expr_has_hook(e))
        }
        syn::Expr::Match(em) => {
            expr_has_hook(&em.expr)
                || em.arms.iter().any(|arm| {
                    arm.guard.as_ref().is_some_and(|(_, g)| expr_has_hook(g))
                        || expr_has_hook(&arm.body)
                })
        }
        syn::Expr::Closure(cl) => expr_has_hook(&cl.body),
        syn::Expr::Tuple(et) => et.elems.iter().any(expr_has_hook),
        syn::Expr::Array(ea) => ea.elems.iter().any(expr_has_hook),
        syn::Expr::Binary(eb) => expr_has_hook(&eb.left) || expr_has_hook(&eb.right),
        syn::Expr::Unary(eu) => expr_has_hook(&eu.expr),
        syn::Expr::Paren(ep) => expr_has_hook(&ep.expr),
        syn::Expr::Group(eg) => expr_has_hook(&eg.expr),
        syn::Expr::Reference(er) => expr_has_hook(&er.expr),
        syn::Expr::Field(ef) => expr_has_hook(&ef.base),
        syn::Expr::Index(ei) => expr_has_hook(&ei.expr) || expr_has_hook(&ei.index),
        syn::Expr::Cast(ec) => expr_has_hook(&ec.expr),
        syn::Expr::Let(el) => expr_has_hook(&el.expr),
        syn::Expr::Assign(ea) => expr_has_hook(&ea.left) || expr_has_hook(&ea.right),
        syn::Expr::ForLoop(ef) => expr_has_hook(&ef.expr) || block_has_hook(&ef.body),
        syn::Expr::While(ew) => expr_has_hook(&ew.cond) || block_has_hook(&ew.body),
        syn::Expr::Loop(el) => block_has_hook(&el.body),
        syn::Expr::Struct(es) => {
            es.fields.iter().any(|f| expr_has_hook(&f.expr))
                || es.rest.as_ref().is_some_and(|r| expr_has_hook(r))
        }
        _ => false,
    }
}

fn block_tail_is_fresh_unkeyed_html_rsx(block: &syn::Block) -> bool {
    let Some(last) = block.stmts.last() else {
        return false;
    };
    let tokens = match last {
        syn::Stmt::Expr(expr, None) => match unwrap_expr(expr) {
            syn::Expr::Macro(mac) if crate::ssr::path_ends_with(&mac.mac.path, "rsx") => {
                Some(mac.mac.tokens.clone())
            }
            _ => None,
        },
        syn::Stmt::Macro(sm)
            if sm.semi_token.is_none() && crate::ssr::path_ends_with(&sm.mac.path, "rsx") =>
        {
            Some(sm.mac.tokens.clone())
        }
        _ => None,
    };
    let Some(tokens) = tokens else {
        return false;
    };
    matches!(
        crate::rsx::parse_rsx_tokens(tokens),
        Ok(crate::rsx::RsxNode::Html(crate::rsx::HtmlElement {
            key: None,
            ..
        }))
    )
}

struct FlattenPlan {
    fresh_html_tail: bool,
}

struct SsrPlan {
    register_root_ssr: bool,
    ssr_fn_ident: Ident,
}

fn build_flatten_plan(orig_fn: &ItemFn) -> FlattenPlan {
    let fresh_html_tail = block_tail_is_fresh_unkeyed_html_rsx(&orig_fn.block);
    FlattenPlan { fresh_html_tail }
}

fn emit_zero_param_render_bodies(
    fn_ident: &Ident,
    generics: &ComponentGenerics,
    flatten: Option<&FlattenPlan>,
) -> (TokenStream, TokenStream) {
    let turbofish = generics.turbofish_tokens();
    if let Some(flatten) = flatten {
        let key_helper = if flatten.fresh_html_tail {
            quote! { ::mires_react::__private::set_fresh_element_key }
        } else {
            quote! { ::mires_react::__private::clone_element_with_key }
        };
        (
            quote! {
                #[cfg(debug_assertions)]
                {
                    ::mires_react::__private::jsx_component_unkeyed(
                        Self::__mires_component #turbofish(),
                        ::mires_react::__private::obj0(),
                    )
                }
                #[cfg(not(debug_assertions))]
                {
                    #fn_ident #turbofish()
                }
            },
            quote! {
                #[cfg(debug_assertions)]
                {
                    ::mires_react::__private::jsx_component_keyed(
                        Self::__mires_component #turbofish(),
                        ::mires_react::__private::obj0(),
                        key,
                    )
                }
                #[cfg(not(debug_assertions))]
                {
                    #key_helper(#fn_ident #turbofish(), key)
                }
            },
        )
    } else {
        (
            quote! {
                ::mires_react::__private::jsx_component_unkeyed(
                    Self::__mires_component #turbofish(),
                    ::mires_react::__private::obj0(),
                )
            },
            quote! {
                ::mires_react::__private::jsx_component_keyed(
                    Self::__mires_component #turbofish(),
                    ::mires_react::__private::obj0(),
                    key,
                )
            },
        )
    }
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "zero-param component support codegen emits a cohesive set of companion items"
)]
fn emit_zero_param_support(
    vis: &syn::Visibility,
    fn_ident: &Ident,
    fn_raw_name: &str,
    display_name: &str,
    refresh_suffix: &str,
    hook_sig: Option<&str>,
    generics: &ComponentGenerics,
    cfg_attrs: &[&Attribute],
    flatten: Option<&FlattenPlan>,
    ssr: Option<&SsrPlan>,
    standalone_fiber_anchor: bool,
    force_react: bool,
) -> TokenStream {
    let builder_ident = format_ident!("__MiresBuilder_{fn_raw_name}");
    let props_ident = format_ident!("__MiresProps_{fn_raw_name}");
    let is_generic = !generics.is_empty();
    let decl_gen = generics.decl_tokens();
    let arg_gen = generics.arg_tokens();
    let turbofish = generics.turbofish_tokens();
    let where_clause = generics.where_clause_tokens();
    let static_bounds = generics.static_bounds();
    let static_where = generics.where_clause_with(&static_bounds);
    let phantom_ty = generics.phantom_ty();

    let props_ty = if is_generic {
        quote! { #props_ident #arg_gen }
    } else {
        quote! { () }
    };
    let builder_ty = if is_generic {
        quote! { #builder_ident #arg_gen }
    } else {
        quote! { #builder_ident }
    };

    let raw_register = if let Some(ssr_plan) = ssr.filter(|s| s.register_root_ssr) {
        let ssr_fn_ident = &ssr_plan.ssr_fn_ident;
        let reg_fn = if force_react {
            quote! { ::mires_react::__private::register_component_react_with_ssr }
        } else {
            quote! { ::mires_react::__private::register_component_with_ssr }
        };
        quote! {{
            let __mires_ssr_func = ::mires_react::__private::mires::JsFn::<
                (::mires_react::__private::mires::JsValue,),
                ::mires_react::__private::mires::JsValue,
            >::new(|_raw: ::mires_react::__private::mires::JsValue| #ssr_fn_ident #turbofish().as_value());
            #reg_fn::<#props_ty>(
                __mires_func,
                __mires_ssr_func,
                #display_name,
                ::core::concat!(::core::module_path!(), #refresh_suffix),
            )
        }}
    } else {
        let reg_fn = if force_react {
            quote! { ::mires_react::__private::register_component_react }
        } else {
            quote! { ::mires_react::__private::register_component }
        };
        quote! {
            #reg_fn::<#props_ty>(
                __mires_func,
                #display_name,
                ::core::concat!(::core::module_path!(), #refresh_suffix),
            )
        }
    };
    let register_call = if let Some(sig) = hook_sig {
        quote! {
            ::mires_react::__private::register_component_sig(#raw_register, #sig)
        }
    } else {
        raw_register
    };

    let ssr_render_body = if let Some(ssr_plan) = ssr {
        let ssr_fn_ident = &ssr_plan.ssr_fn_ident;
        quote! { #ssr_fn_ident #turbofish() }
    } else {
        quote! { ::mires_react::__private::ssr_bailout() }
    };

    let (render_unkeyed_body, render_keyed_body) =
        emit_zero_param_render_bodies(fn_ident, generics, flatten);

    let fiber_anchor = standalone_fiber_anchor.then(emit_ssa_memo_anchor_tokens);
    let many_methods = emit_component_many_render_methods(
        is_generic.then_some(&props_ident),
        generics,
        is_generic,
        true,
    );

    let generic_props_def = if is_generic {
        quote! {
            #(#cfg_attrs)*
            #[doc(hidden)]
            #[allow(
                non_camel_case_types,
                dead_code,
                reason = "generated generic zero-param React component props carrier"
            )]
            #vis struct #props_ident #decl_gen #where_clause {
                __mires_marker: #phantom_ty,
            }

            #(#cfg_attrs)*
            impl #decl_gen ::core::clone::Clone for #props_ident #arg_gen #where_clause {
                #[inline]
                fn clone(&self) -> Self {
                    Self {
                        __mires_marker: ::core::marker::PhantomData,
                    }
                }
            }
        }
    } else {
        quote! {}
    };

    let (builder_struct, builder_init, build_ret) = if is_generic {
        (
            quote! {
                #vis struct #builder_ident #decl_gen #where_clause {
                    __mires_marker: #phantom_ty,
                }
            },
            quote! {
                #builder_ident {
                    __mires_marker: ::core::marker::PhantomData,
                }
            },
            quote! {
                #props_ident {
                    __mires_marker: ::core::marker::PhantomData,
                }
            },
        )
    } else {
        (
            quote! { #vis struct #builder_ident {} },
            quote! { #builder_ident {} },
            quote! {},
        )
    };

    quote! {
        #generic_props_def

        #(#cfg_attrs)*
        #[doc(hidden)]
        #[allow(
            non_camel_case_types,
            dead_code,
            reason = "generated React component props builder"
        )]
        #builder_struct

        #(#cfg_attrs)*
        impl #decl_gen #builder_ty #where_clause {
            #[doc(hidden)]
            #[inline]
            #[allow(dead_code, reason = "called by rsx! {...spread} macro expansion")]
            pub fn __mires_spread(self, _src: #props_ty) -> Self {
                self
            }

            #[doc(hidden)]
            #[inline]
            #[allow(dead_code, reason = "called by rsx! macro expansion")]
            pub fn build(self) -> #props_ty {
                #build_ret
            }
        }

        #(#cfg_attrs)*
        #[doc(hidden)]
        #[allow(
            non_camel_case_types,
            dead_code,
            reason = "React component marker matches function name"
        )]
        #vis struct #fn_ident {}

        #(#cfg_attrs)*
        impl #fn_ident {
            #[doc(hidden)]
            #[inline]
            #[allow(dead_code, reason = "called by rsx! macro expansion")]
            pub fn __mires_props_builder #decl_gen() -> #builder_ty #where_clause {
                #builder_init
            }

            #[doc(hidden)]
            #[cfg_attr(debug_assertions, inline(never))]
            #[cfg_attr(not(debug_assertions), inline)]
            #[allow(dead_code, reason = "called by rsx! macro expansion")]
            pub fn __mires_component #decl_gen() -> ::mires_react::__private::Component<#props_ty>
            #static_where
            {
                ::mires_react::__private::mires::js_once(|| {
                    let __mires_func = ::mires_react::__private::mires::JsFn::<
                        (::mires_react::__private::mires::JsValue,),
                        ::mires_react::__private::Element,
                    >::new(|_raw: ::mires_react::__private::mires::JsValue| {
                        #fiber_anchor
                        #fn_ident #turbofish()
                    });
                    #register_call
                })
            }

            #[doc(hidden)]
            #[inline]
            #[allow(dead_code, reason = "called by rsx! macro expansion")]
            pub fn __mires_render_unkeyed #decl_gen(_props: #props_ty) -> ::mires_react::__private::Element
            #static_where
            {
                #render_unkeyed_body
            }

            #[doc(hidden)]
            #[inline]
            #[allow(dead_code, reason = "called by rsx! macro expansion")]
            pub fn __mires_render_keyed #decl_gen(
                _props: #props_ty,
                key: ::mires_react::__private::mires::JsValue,
            ) -> ::mires_react::__private::Element
            #static_where
            {
                #render_keyed_body
            }

            #[doc(hidden)]
            #[inline]
            #[allow(dead_code, reason = "called by rsx! macro expansion inside ErrorBoundary/Suspense")]
            pub fn __mires_render_boundary_unkeyed #decl_gen(_props: #props_ty) -> ::mires_react::__private::Element
            #static_where
            {
                ::mires_react::__private::jsx_component_unkeyed(
                    Self::__mires_component #turbofish(),
                    ::mires_react::__private::obj0(),
                )
            }

            #[doc(hidden)]
            #[inline]
            #[allow(dead_code, reason = "called by rsx! macro expansion inside ErrorBoundary/Suspense")]
            pub fn __mires_render_boundary_keyed #decl_gen(
                _props: #props_ty,
                key: ::mires_react::__private::mires::JsValue,
            ) -> ::mires_react::__private::Element
            #static_where
            {
                ::mires_react::__private::jsx_component_keyed(
                    Self::__mires_component #turbofish(),
                    ::mires_react::__private::obj0(),
                    key,
                )
            }

            #many_methods

            #[doc(hidden)]
            #[inline]
            #[allow(dead_code, reason = "called by rsx! macro expansion")]
            pub fn __mires_render #decl_gen(
                _props: #props_ty,
                key: ::core::option::Option<::mires_react::__private::mires::JsValue>,
            ) -> ::mires_react::__private::Element
            #static_where
            {
                match key {
                    ::core::option::Option::Some(k) => Self::__mires_render_keyed(_props, k),
                    ::core::option::Option::None => Self::__mires_render_unkeyed(_props),
                }
            }

            #[doc(hidden)]
            #[inline]
            #[allow(
                dead_code,
                unreachable_code,
                reason = "called by compiled SSR expansion; ssr_bailout() may diverge"
            )]
            pub fn __mires_ssr_render #decl_gen(_props: #props_ty) -> ::mires_react::__private::SsrHtml
            #where_clause
            {
                #ssr_render_body
            }
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "props component support codegen emits a cohesive set of marker, props, and builder items"
)]
fn emit_props_support(
    vis: &syn::Visibility,
    fn_ident: &Ident,
    fn_raw_name: &str,
    display_name: &str,
    refresh_suffix: &str,
    hook_sig: Option<&str>,
    generics: &ComponentGenerics,
    params: &[ComponentParam],
    cfg_attrs: &[&Attribute],
    flatten: Option<&FlattenPlan>,
    ssr: Option<&SsrPlan>,
    standalone_fiber_anchor: bool,
    force_react: bool,
) -> TokenStream {
    let props_ident = format_ident!("__MiresProps_{fn_raw_name}");
    let builder_ident = format_ident!("__MiresBuilder_{fn_raw_name}");
    let missing_ident = format_ident!("__MiresMissing_{fn_raw_name}");
    let set_ident = format_ident!("__MiresSet_{fn_raw_name}");
    let is_generic = !generics.is_empty();
    let decl_gen = generics.decl_tokens();
    let arg_gen = generics.arg_tokens();
    let where_clause = generics.where_clause_tokens();
    let phantom_ty = generics.phantom_ty();

    // Map each required parameter to its typestate generic parameter index.
    let mut req_slots: Vec<Option<usize>> = Vec::with_capacity(params.len());
    let mut req_type_params: Vec<Ident> = Vec::new();
    for param in params {
        if param.is_optional() {
            req_slots.push(None);
        } else {
            let slot = req_type_params.len();
            req_type_params.push(format_ident!("__MiresReq{slot}"));
            req_slots.push(Some(slot));
        }
    }
    let has_required = !req_type_params.is_empty();

    let marker_structs = if has_required {
        let mut req_traits = Vec::new();
        for (idx, param) in params.iter().enumerate() {
            if req_slots[idx].is_some() {
                let prop_raw = strip_raw_ident(&param.ident);
                let trait_ident = format_ident!("__MiresProp_{fn_raw_name}_{prop_raw}");
                let field_ty = &param.ty;
                let diag_msg =
                    format!("missing required prop `{prop_raw}` on component `<{display_name} />`");
                let diag_label = format!("pass `{prop_raw}={{...}}` to `<{display_name} />`");
                let diag_note = format!(
                    "if `{prop_raw}` should be optional, change its type to `Option<...>` or add `#[prop(default)]`"
                );
                req_traits.push(quote! {
                    #(#cfg_attrs)*
                    #[doc(hidden)]
                    #[diagnostic::on_unimplemented(
                        message = #diag_msg,
                        label = #diag_label,
                        note = #diag_note
                    )]
                    #[allow(
                        non_camel_case_types,
                        dead_code,
                        reason = "diagnostic marker trait for missing required component prop"
                    )]
                    #vis trait #trait_ident #decl_gen #where_clause {
                        fn __mires_unwrap(self) -> #field_ty;
                    }

                    #(#cfg_attrs)*
                    impl #decl_gen #trait_ident #arg_gen for #set_ident<#field_ty> #where_clause {
                        #[inline]
                        fn __mires_unwrap(self) -> #field_ty {
                            self.0
                        }
                    }
                });
            }
        }
        quote! {
            #(#cfg_attrs)*
            #[doc(hidden)]
            #[allow(
                non_camel_case_types,
                dead_code,
                reason = "typestate marker for missing required component prop"
            )]
            #vis struct #missing_ident {}

            #(#cfg_attrs)*
            #[doc(hidden)]
            #[allow(
                non_camel_case_types,
                dead_code,
                reason = "typestate wrapper for set required component prop"
            )]
            #vis struct #set_ident<__MiresT>(__MiresT);

            #(#req_traits)*
        }
    } else {
        quote! {}
    };

    let props_struct_tokens = if is_generic {
        let generic_props_fields = params.iter().map(|p| {
            let id = &p.ident;
            let ty = &p.ty;
            quote! { pub #id: #ty }
        });
        let clone_bounds: Vec<TokenStream> = params
            .iter()
            .map(|p| {
                let ty = &p.ty;
                quote! { #ty: ::core::clone::Clone }
            })
            .collect();
        let clone_where = generics.where_clause_with(&clone_bounds);
        let clone_fields = params.iter().map(|p| {
            let id = &p.ident;
            quote! { #id: ::core::clone::Clone::clone(&self.#id) }
        });
        quote! {
            #(#cfg_attrs)*
            #[doc(hidden)]
            #[allow(
                non_camel_case_types,
                non_snake_case,
                dead_code,
                reason = "generated generic React component props struct"
            )]
            #vis struct #props_ident #decl_gen #where_clause {
                #(#generic_props_fields,)*
                __mires_marker: #phantom_ty,
            }

            #(#cfg_attrs)*
            impl #decl_gen ::core::clone::Clone for #props_ident #arg_gen #clone_where {
                #[inline]
                fn clone(&self) -> Self {
                    Self {
                        #(#clone_fields,)*
                        __mires_marker: ::core::marker::PhantomData,
                    }
                }
            }
        }
    } else {
        let props_type_params: Vec<Ident> = (0..params.len())
            .map(|i| format_ident!("__MiresPT{i}"))
            .collect();
        let props_generics_decl = params.iter().zip(&props_type_params).map(|(p, tp)| {
            let ty = &p.ty;
            quote! { #tp = #ty }
        });
        let props_fields = params.iter().zip(&props_type_params).map(|(p, tp)| {
            let id = &p.ident;
            quote! { pub #id: #tp }
        });
        quote! {
            #(#cfg_attrs)*
            #[doc(hidden)]
            #[derive(::core::clone::Clone)]
            #[allow(
                non_camel_case_types,
                non_snake_case,
                dead_code,
                reason = "generated React component props struct with deferred Clone bound"
            )]
            #vis struct #props_ident<#(#props_generics_decl),*> {
                #(#props_fields,)*
            }
        }
    };

    let builder_generics = generics.builder_decl_tokens(&req_type_params);

    let mut builder_fields: Vec<TokenStream> = params
        .iter()
        .enumerate()
        .map(|(idx, p)| {
            let id = &p.ident;
            match req_slots[idx] {
                Some(slot) => {
                    let tp = &req_type_params[slot];
                    quote! { #id: #tp }
                }
                None => {
                    if p.default.is_some() {
                        let ty = &p.ty;
                        quote! { #id: ::core::option::Option<#ty> }
                    } else {
                        let ty = &p.ty;
                        quote! { #id: #ty }
                    }
                }
            }
        })
        .collect();
    if is_generic {
        builder_fields.push(quote! { __mires_marker: #phantom_ty });
    }

    let missing_args: Vec<TokenStream> = req_type_params
        .iter()
        .map(|_| quote! { #missing_ident })
        .collect();
    let init_builder_args = generics.builder_args_tokens(&missing_args);
    let init_builder_ty = quote! { #builder_ident #init_builder_args };

    let mut init_builder_fields: Vec<TokenStream> = params
        .iter()
        .enumerate()
        .map(|(idx, p)| {
            let id = &p.ident;
            if req_slots[idx].is_some() {
                quote! { #id: #missing_ident {} }
            } else {
                quote! { #id: ::core::option::Option::None }
            }
        })
        .collect();
    if is_generic {
        init_builder_fields.push(quote! { __mires_marker: ::core::marker::PhantomData });
    }

    let required_setter_impls = emit_required_setters(
        &builder_ident,
        &set_ident,
        generics,
        params,
        &req_slots,
        &req_type_params,
        cfg_attrs,
    );

    let optional_setter_impl = emit_optional_setters(
        &builder_ident,
        &props_ident,
        &set_ident,
        generics,
        params,
        &req_slots,
        &req_type_params,
        cfg_attrs,
    );

    let build_impl = emit_build_impl(
        fn_raw_name,
        &builder_ident,
        &props_ident,
        generics,
        params,
        &req_slots,
        &req_type_params,
        cfg_attrs,
    );

    let param_idents: Vec<&Ident> = params.iter().map(|p| &p.ident).collect();
    let marker_impl = emit_props_marker_impl(
        fn_ident,
        &props_ident,
        &builder_ident,
        generics,
        &init_builder_ty,
        &init_builder_fields,
        &param_idents,
        display_name,
        refresh_suffix,
        hook_sig,
        cfg_attrs,
        flatten,
        ssr,
        standalone_fiber_anchor,
        force_react,
    );

    quote! {
        #marker_structs

        #props_struct_tokens

        #(#cfg_attrs)*
        #[doc(hidden)]
        #[allow(
            non_camel_case_types,
            non_snake_case,
            dead_code,
            reason = "generated React component props builder"
        )]
        #vis struct #builder_ident #builder_generics #where_clause {
            #(#builder_fields,)*
        }

        #required_setter_impls
        #optional_setter_impl
        #build_impl

        #(#cfg_attrs)*
        #[doc(hidden)]
        #[allow(
            non_camel_case_types,
            dead_code,
            reason = "React component marker matches function name"
        )]
        #vis struct #fn_ident {}

        #marker_impl
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "props component registration helper takes generics, metadata, and SSR plan"
)]
fn emit_props_register_call(
    props_ident: &Ident,
    generics: &ComponentGenerics,
    param_idents: &[&Ident],
    display_name: &str,
    refresh_suffix: &str,
    hook_sig: Option<&str>,
    ssr: Option<&SsrPlan>,
    force_react: bool,
) -> TokenStream {
    let is_generic = !generics.is_empty();
    let arg_gen = generics.arg_tokens();
    let turbofish = generics.turbofish_tokens();
    let props_ty = quote! { #props_ident #arg_gen };
    let unpacked_ty = if is_generic {
        props_ty.clone()
    } else {
        quote! { __MiresP }
    };
    let convert_owned = if is_generic {
        quote! {
            let __mires_owned: #props_ty = ::core::clone::Clone::clone(__mires_p);
        }
    } else {
        quote! {
            let __mires_owned: #props_ident =
                ::core::convert::Into::into(::core::clone::Clone::clone(__mires_p));
        }
    };
    let raw_register = if let Some(ssr_plan) = ssr.filter(|s| s.register_root_ssr) {
        let ssr_fn_ident = &ssr_plan.ssr_fn_ident;
        let reg_fn = if force_react {
            quote! { ::mires_react::__private::register_component_react_with_ssr }
        } else {
            quote! { ::mires_react::__private::register_component_with_ssr }
        };
        quote! {{
            let __mires_ssr_func = ::mires_react::__private::mires::JsFn::<
                (::mires_react::__private::mires::JsValue,),
                ::mires_react::__private::mires::JsValue,
            >::new(|__mires_raw: ::mires_react::__private::mires::JsValue| {
                ::mires_react::__private::unpack_rust_props::<
                    #unpacked_ty,
                    ::mires_react::__private::SsrHtml,
                >(__mires_raw, |__mires_p: &#unpacked_ty| {
                    #convert_owned
                    #ssr_fn_ident #turbofish(#(__mires_owned.#param_idents),*)
                })
                .as_value()
            });
            #reg_fn::<#unpacked_ty>(
                __mires_func,
                __mires_ssr_func,
                #display_name,
                ::core::concat!(::core::module_path!(), #refresh_suffix),
            )
        }}
    } else {
        let reg_fn = if force_react {
            quote! { ::mires_react::__private::register_component_react }
        } else {
            quote! { ::mires_react::__private::register_component }
        };
        quote! {
            #reg_fn::<#unpacked_ty>(
                __mires_func,
                #display_name,
                ::core::concat!(::core::module_path!(), #refresh_suffix),
            )
        }
    };
    if let Some(sig) = hook_sig {
        quote! {
            ::mires_react::__private::register_component_sig(#raw_register, #sig)
        }
    } else {
        raw_register
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "component marker impl codegen takes builder, props, flatten, and SSR metadata"
)]
fn emit_props_marker_impl(
    fn_ident: &Ident,
    props_ident: &Ident,
    builder_ident: &Ident,
    generics: &ComponentGenerics,
    init_builder_ty: &TokenStream,
    init_builder_fields: &[TokenStream],
    param_idents: &[&Ident],
    display_name: &str,
    refresh_suffix: &str,
    hook_sig: Option<&str>,
    cfg_attrs: &[&Attribute],
    flatten: Option<&FlattenPlan>,
    ssr: Option<&SsrPlan>,
    standalone_fiber_anchor: bool,
    force_react: bool,
) -> TokenStream {
    let is_generic = !generics.is_empty();
    let decl_gen = generics.decl_tokens();
    let arg_gen = generics.arg_tokens();
    let turbofish = generics.turbofish_tokens();
    let where_clause = generics.where_clause_tokens();
    let props_ty = quote! { #props_ident #arg_gen };

    let register_call = emit_props_register_call(
        props_ident,
        generics,
        param_idents,
        display_name,
        refresh_suffix,
        hook_sig,
        ssr,
        force_react,
    );

    let ssr_render_body = if let Some(ssr_plan) = ssr {
        let ssr_fn_ident = &ssr_plan.ssr_fn_ident;
        quote! { #ssr_fn_ident #turbofish(#(props.#param_idents),*) }
    } else {
        quote! {
            let _ = props;
            ::mires_react::__private::ssr_bailout()
        }
    };

    let (render_unkeyed_body, render_keyed_body) =
        emit_props_render_bodies(fn_ident, props_ident, generics, param_idents, flatten);

    let fiber_anchor = standalone_fiber_anchor.then(emit_ssa_memo_anchor_tokens);
    let many_methods =
        emit_component_many_render_methods(Some(props_ident), generics, is_generic, false);

    let (
        comp_fn_gen,
        comp_ret_ty,
        comp_where,
        comp_unpack_ty,
        comp_owned_bind,
        render_fn_gen,
        render_prop_ty,
        render_where,
        comp_call_turbofish,
    ) = if is_generic {
        let mut extra = generics.static_bounds();
        extra.push(quote! { #props_ty: ::core::clone::Clone + 'static });
        let gen_where = generics.where_clause_with(&extra);
        (
            decl_gen.clone(),
            props_ty.clone(),
            gen_where.clone(),
            props_ty.clone(),
            quote! {
                let __mires_owned: #props_ty = ::core::clone::Clone::clone(__mires_p);
            },
            decl_gen.clone(),
            props_ty.clone(),
            gen_where,
            turbofish.clone(),
        )
    } else {
        let p_gen = quote! {
            <__MiresP: ::core::clone::Clone + ::core::convert::Into<#props_ident> + 'static>
        };
        (
            p_gen.clone(),
            quote! { __MiresP },
            quote! {},
            quote! { __MiresP },
            quote! {
                let __mires_owned: #props_ident =
                    ::core::convert::Into::into(::core::clone::Clone::clone(__mires_p));
            },
            p_gen,
            quote! { __MiresP },
            quote! {},
            quote! { ::<__MiresP> },
        )
    };

    quote! {
        #(#cfg_attrs)*
        impl #fn_ident {
            #[doc(hidden)]
            #[inline]
            #[allow(dead_code, reason = "called by rsx! macro expansion")]
            pub fn __mires_props_builder #decl_gen() -> #init_builder_ty #where_clause {
                #builder_ident {
                    #(#init_builder_fields,)*
                }
            }

            #[doc(hidden)]
            #[cfg_attr(debug_assertions, inline(never))]
            #[cfg_attr(not(debug_assertions), inline)]
            #[allow(
                dead_code,
                reason = "called by rsx! macro expansion; Clone bound deferred so exported components with non-Clone props compile cleanly"
            )]
            pub fn __mires_component #comp_fn_gen() -> ::mires_react::__private::Component<#comp_ret_ty>
            #comp_where
            {
                ::mires_react::__private::mires::js_once(|| {
                    let __mires_func = ::mires_react::__private::mires::JsFn::<
                        (::mires_react::__private::mires::JsValue,),
                        ::mires_react::__private::Element,
                    >::new(|__mires_raw: ::mires_react::__private::mires::JsValue| {
                        #fiber_anchor
                        ::mires_react::__private::unpack_rust_props::<
                            #comp_unpack_ty,
                            ::mires_react::__private::Element,
                        >(__mires_raw, |__mires_p: &#comp_unpack_ty| {
                            #comp_owned_bind
                            #fn_ident #turbofish(#(__mires_owned.#param_idents),*)
                        })
                    });
                    #register_call
                })
            }

            #[doc(hidden)]
            #[inline]
            #[allow(dead_code, reason = "called by rsx! macro expansion")]
            pub fn __mires_render_unkeyed #render_fn_gen(
                props: #render_prop_ty,
            ) -> ::mires_react::__private::Element
            #render_where
            {
                #render_unkeyed_body
            }

            #[doc(hidden)]
            #[inline]
            #[allow(dead_code, reason = "called by rsx! macro expansion")]
            pub fn __mires_render_keyed #render_fn_gen(
                props: #render_prop_ty,
                key: ::mires_react::__private::mires::JsValue,
            ) -> ::mires_react::__private::Element
            #render_where
            {
                #render_keyed_body
            }

            #[doc(hidden)]
            #[inline]
            #[allow(dead_code, reason = "called by rsx! macro expansion inside ErrorBoundary/Suspense")]
            pub fn __mires_render_boundary_unkeyed #render_fn_gen(
                props: #render_prop_ty,
            ) -> ::mires_react::__private::Element
            #render_where
            {
                ::mires_react::__private::jsx_component_unkeyed(
                    Self::__mires_component #comp_call_turbofish(),
                    ::mires_react::__private::pack_rust_props(props),
                )
            }

            #[doc(hidden)]
            #[inline]
            #[allow(dead_code, reason = "called by rsx! macro expansion inside ErrorBoundary/Suspense")]
            pub fn __mires_render_boundary_keyed #render_fn_gen(
                props: #render_prop_ty,
                key: ::mires_react::__private::mires::JsValue,
            ) -> ::mires_react::__private::Element
            #render_where
            {
                ::mires_react::__private::jsx_component_keyed(
                    Self::__mires_component #comp_call_turbofish(),
                    ::mires_react::__private::pack_rust_props(props),
                    key,
                )
            }

            #many_methods

            #[doc(hidden)]
            #[inline]
            #[allow(dead_code, reason = "called by rsx! macro expansion")]
            pub fn __mires_render #render_fn_gen(
                props: #render_prop_ty,
                key: ::core::option::Option<::mires_react::__private::mires::JsValue>,
            ) -> ::mires_react::__private::Element
            #render_where
            {
                match key {
                    ::core::option::Option::Some(k) => Self::__mires_render_keyed(props, k),
                    ::core::option::Option::None => Self::__mires_render_unkeyed(props),
                }
            }

            #[doc(hidden)]
            #[inline]
            #[allow(
                dead_code,
                unreachable_code,
                reason = "called by compiled SSR expansion; ssr_bailout() may diverge"
            )]
            pub fn __mires_ssr_render #decl_gen(props: #props_ty) -> ::mires_react::__private::SsrHtml
            #where_clause
            {
                #ssr_render_body
            }
        }
    }
}

fn emit_props_render_bodies(
    fn_ident: &Ident,
    props_ident: &Ident,
    generics: &ComponentGenerics,
    param_idents: &[&Ident],
    flatten: Option<&FlattenPlan>,
) -> (TokenStream, TokenStream) {
    let is_generic = !generics.is_empty();
    let turbofish = generics.turbofish_tokens();
    let comp_call_turbofish = if is_generic {
        turbofish.clone()
    } else {
        quote! { ::<__MiresP> }
    };
    let flat_props_bind = if is_generic {
        quote! {}
    } else {
        quote! { let props: #props_ident = ::core::convert::Into::into(props); }
    };
    if let Some(flatten) = flatten {
        let key_helper = if flatten.fresh_html_tail {
            quote! { ::mires_react::__private::set_fresh_element_key }
        } else {
            quote! { ::mires_react::__private::clone_element_with_key }
        };
        (
            quote! {
                #[cfg(debug_assertions)]
                {
                    ::mires_react::__private::jsx_component_unkeyed(
                        Self::__mires_component #comp_call_turbofish(),
                        ::mires_react::__private::pack_rust_props(props),
                    )
                }
                #[cfg(not(debug_assertions))]
                {
                    #flat_props_bind
                    #fn_ident #turbofish(#(props.#param_idents),*)
                }
            },
            quote! {
                #[cfg(debug_assertions)]
                {
                    ::mires_react::__private::jsx_component_keyed(
                        Self::__mires_component #comp_call_turbofish(),
                        ::mires_react::__private::pack_rust_props(props),
                        key,
                    )
                }
                #[cfg(not(debug_assertions))]
                {
                    #flat_props_bind
                    #key_helper(#fn_ident #turbofish(#(props.#param_idents),*), key)
                }
            },
        )
    } else {
        (
            quote! {
                ::mires_react::__private::jsx_component_unkeyed(
                    Self::__mires_component #comp_call_turbofish(),
                    ::mires_react::__private::pack_rust_props(props),
                )
            },
            quote! {
                ::mires_react::__private::jsx_component_keyed(
                    Self::__mires_component #comp_call_turbofish(),
                    ::mires_react::__private::pack_rust_props(props),
                    key,
                )
            },
        )
    }
}

fn emit_component_many_render_methods(
    props_ident: Option<&Ident>,
    generics: &ComponentGenerics,
    is_generic: bool,
    is_zero_param: bool,
) -> TokenStream {
    if is_generic {
        let decl_gen = generics.decl_tokens();
        let arg_gen = generics.arg_tokens();
        let props_ident = props_ident.expect("generic components always have a props struct");
        let props_ty = quote! { #props_ident #arg_gen };
        let mut extra = generics.static_bounds();
        if !is_zero_param {
            extra.push(quote! { #props_ty: ::core::clone::Clone + 'static });
        }
        let gen_where = generics.where_clause_with(&extra);
        return quote! {
            #[doc(hidden)]
            #[inline]
            #[allow(dead_code, reason = "called by rsx! multi-child expansion")]
            pub fn __mires_render_many_unkeyed #decl_gen(
                props: #props_ty,
            ) -> ::mires_react::__private::Element
            #gen_where
            {
                Self::__mires_render_unkeyed(props)
            }

            #[doc(hidden)]
            #[inline]
            #[allow(dead_code, reason = "called by rsx! multi-child expansion")]
            pub fn __mires_render_many_keyed #decl_gen(
                props: #props_ty,
                key: ::mires_react::__private::mires::JsValue,
            ) -> ::mires_react::__private::Element
            #gen_where
            {
                Self::__mires_render_keyed(props, key)
            }

            #[doc(hidden)]
            #[inline]
            #[allow(dead_code, reason = "called by rsx! multi-child expansion inside ErrorBoundary/Suspense")]
            pub fn __mires_render_boundary_many_unkeyed #decl_gen(
                props: #props_ty,
            ) -> ::mires_react::__private::Element
            #gen_where
            {
                Self::__mires_render_boundary_unkeyed(props)
            }

            #[doc(hidden)]
            #[inline]
            #[allow(dead_code, reason = "called by rsx! multi-child expansion inside ErrorBoundary/Suspense")]
            pub fn __mires_render_boundary_many_keyed #decl_gen(
                props: #props_ty,
                key: ::mires_react::__private::mires::JsValue,
            ) -> ::mires_react::__private::Element
            #gen_where
            {
                Self::__mires_render_boundary_keyed(props, key)
            }
        };
    }

    if let Some(props_ident) = props_ident {
        quote! {
            #[doc(hidden)]
            #[inline]
            #[allow(dead_code, reason = "called by rsx! multi-child expansion")]
            pub fn __mires_render_many_unkeyed<
                __MiresP: ::core::clone::Clone + ::core::convert::Into<#props_ident> + 'static,
            >(
                props: __MiresP,
            ) -> ::mires_react::__private::Element
            {
                Self::__mires_render_unkeyed(props)
            }

            #[doc(hidden)]
            #[inline]
            #[allow(dead_code, reason = "called by rsx! multi-child expansion")]
            pub fn __mires_render_many_keyed<
                __MiresP: ::core::clone::Clone + ::core::convert::Into<#props_ident> + 'static,
            >(
                props: __MiresP,
                key: ::mires_react::__private::mires::JsValue,
            ) -> ::mires_react::__private::Element
            {
                Self::__mires_render_keyed(props, key)
            }

            #[doc(hidden)]
            #[inline]
            #[allow(dead_code, reason = "called by rsx! multi-child expansion inside ErrorBoundary/Suspense")]
            pub fn __mires_render_boundary_many_unkeyed<
                __MiresP: ::core::clone::Clone + ::core::convert::Into<#props_ident> + 'static,
            >(
                props: __MiresP,
            ) -> ::mires_react::__private::Element
            {
                Self::__mires_render_boundary_unkeyed(props)
            }

            #[doc(hidden)]
            #[inline]
            #[allow(dead_code, reason = "called by rsx! multi-child expansion inside ErrorBoundary/Suspense")]
            pub fn __mires_render_boundary_many_keyed<
                __MiresP: ::core::clone::Clone + ::core::convert::Into<#props_ident> + 'static,
            >(
                props: __MiresP,
                key: ::mires_react::__private::mires::JsValue,
            ) -> ::mires_react::__private::Element
            {
                Self::__mires_render_boundary_keyed(props, key)
            }
        }
    } else {
        quote! {
            #[doc(hidden)]
            #[inline]
            #[allow(dead_code, reason = "called by rsx! multi-child expansion")]
            pub fn __mires_render_many_unkeyed(_props: ()) -> ::mires_react::__private::Element {
                Self::__mires_render_unkeyed(_props)
            }

            #[doc(hidden)]
            #[inline]
            #[allow(dead_code, reason = "called by rsx! multi-child expansion")]
            pub fn __mires_render_many_keyed(
                _props: (),
                key: ::mires_react::__private::mires::JsValue,
            ) -> ::mires_react::__private::Element {
                Self::__mires_render_keyed(_props, key)
            }

            #[doc(hidden)]
            #[inline]
            #[allow(dead_code, reason = "called by rsx! multi-child expansion inside ErrorBoundary/Suspense")]
            pub fn __mires_render_boundary_many_unkeyed(
                _props: (),
            ) -> ::mires_react::__private::Element {
                Self::__mires_render_boundary_unkeyed(_props)
            }

            #[doc(hidden)]
            #[inline]
            #[allow(dead_code, reason = "called by rsx! multi-child expansion inside ErrorBoundary/Suspense")]
            pub fn __mires_render_boundary_many_keyed(
                _props: (),
                key: ::mires_react::__private::mires::JsValue,
            ) -> ::mires_react::__private::Element {
                Self::__mires_render_boundary_keyed(_props, key)
            }
        }
    }
}

fn emit_required_setters(
    builder_ident: &Ident,
    set_ident: &Ident,
    generics: &ComponentGenerics,
    params: &[ComponentParam],
    req_slots: &[Option<usize>],
    req_type_params: &[Ident],
    cfg_attrs: &[&Attribute],
) -> TokenStream {
    if req_type_params.is_empty() {
        return quote! {};
    }
    let is_generic = !generics.is_empty();
    let where_clause = generics.where_clause_tokens();
    let impl_gen = generics.builder_decl_tokens(req_type_params);
    let req_args: Vec<TokenStream> = req_type_params.iter().map(|tp| quote! { #tp }).collect();
    let self_args = generics.builder_args_tokens(&req_args);
    let marker_forward = is_generic.then(|| quote! { __mires_marker: self.__mires_marker, });

    let mut methods = Vec::new();
    for (idx, param) in params.iter().enumerate() {
        let Some(target_slot) = req_slots[idx] else {
            continue;
        };
        let field_ident = &param.ident;
        let field_ty = &param.ty;

        let next_req_args: Vec<TokenStream> = req_type_params
            .iter()
            .enumerate()
            .map(|(slot, tp)| {
                if slot == target_slot {
                    quote! { #set_ident<#field_ty> }
                } else {
                    quote! { #tp }
                }
            })
            .collect();
        let next_args = generics.builder_args_tokens(&next_req_args);

        let assign_fields = params.iter().enumerate().map(|(p_idx, p)| {
            let pid = &p.ident;
            if p_idx == idx {
                if param.into {
                    quote! { #pid: #set_ident(::core::convert::Into::into(__mires_value)) }
                } else {
                    quote! { #pid: #set_ident(__mires_value) }
                }
            } else {
                quote! { #pid: self.#pid }
            }
        });

        let lit_setter = format_ident!("__mires_lit_{}", strip_raw_ident(field_ident));
        let val_param = if param.into {
            quote! { __mires_value: impl ::core::convert::Into<#field_ty> }
        } else {
            quote! { __mires_value: #field_ty }
        };

        methods.push(quote! {
            #[doc(hidden)]
            #[inline]
            #[allow(
                dead_code,
                non_snake_case,
                reason = "generated React component required prop setter"
            )]
            pub fn #field_ident(
                self,
                #val_param,
            ) -> #builder_ident #next_args {
                #builder_ident {
                    #(#assign_fields,)*
                    #marker_forward
                }
            }

            #[doc(hidden)]
            #[inline]
            #[allow(
                dead_code,
                non_snake_case,
                reason = "generated React component required string-literal prop setter"
            )]
            pub fn #lit_setter<__MiresS: ::core::convert::Into<#field_ty>>(
                self,
                __mires_value: __MiresS,
            ) -> #builder_ident #next_args {
                let __mires_conv: #field_ty = ::core::convert::Into::into(__mires_value);
                self.#field_ident(__mires_conv)
            }
        });
    }
    quote! {
        #(#cfg_attrs)*
        impl #impl_gen #builder_ident #self_args #where_clause {
            #(#methods)*
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "optional setter emission receives builder, props, generics, and param metadata"
)]
fn emit_optional_setters(
    builder_ident: &Ident,
    props_ident: &Ident,
    set_ident: &Ident,
    generics: &ComponentGenerics,
    params: &[ComponentParam],
    req_slots: &[Option<usize>],
    req_type_params: &[Ident],
    cfg_attrs: &[&Attribute],
) -> TokenStream {
    let is_generic = !generics.is_empty();
    let arg_gen = generics.arg_tokens();
    let where_clause = generics.where_clause_tokens();
    let props_ty = quote! { #props_ident #arg_gen };
    let marker_init = is_generic.then(|| quote! { __mires_marker: ::core::marker::PhantomData, });

    let mut methods: Vec<TokenStream> = Vec::new();

    let set_args: Vec<TokenStream> = params
        .iter()
        .filter(|p| !p.is_optional())
        .map(|p| {
            let ty = &p.ty;
            quote! { #set_ident<#ty> }
        })
        .collect();
    let complete_args = generics.builder_args_tokens(&set_args);
    let complete_ty = quote! { #builder_ident #complete_args };

    let spread_fields = params.iter().enumerate().map(|(idx, p)| {
        let id = &p.ident;
        if req_slots[idx].is_some() {
            quote! { #id: #set_ident(__mires_p.#id) }
        } else if p.default.is_some() {
            quote! { #id: ::core::option::Option::Some(__mires_p.#id) }
        } else {
            quote! { #id: __mires_p.#id }
        }
    });
    methods.push(quote! {
        #[doc(hidden)]
        #[inline]
        #[allow(
            dead_code,
            reason = "called by rsx! {...spread} expansion on Rust components"
        )]
        pub fn __mires_spread(
            self,
            __mires_src: impl ::core::convert::Into<#props_ty>,
        ) -> #complete_ty {
            let __mires_p: #props_ty = ::core::convert::Into::into(__mires_src);
            #builder_ident {
                #(#spread_fields,)*
                #marker_init
            }
        }
    });

    for p in params {
        let field_ident = &p.ident;
        let field_ty = &p.ty;
        let lit_setter = format_ident!("__mires_lit_{}", strip_raw_ident(field_ident));

        if p.default.is_some() {
            let setter = if p.into {
                quote! {
                    #[doc(hidden)]
                    #[inline]
                    #[allow(
                        dead_code,
                        non_snake_case,
                        reason = "generated React component defaulted `into` prop setter"
                    )]
                    pub fn #field_ident(
                        mut self,
                        __mires_value: impl ::core::convert::Into<#field_ty>,
                    ) -> Self {
                        self.#field_ident = ::core::option::Option::Some(
                            ::core::convert::Into::into(__mires_value),
                        );
                        self
                    }
                }
            } else {
                quote! {
                    #[doc(hidden)]
                    #[inline]
                    #[allow(
                        dead_code,
                        non_snake_case,
                        reason = "generated React component defaulted prop setter"
                    )]
                    pub fn #field_ident(mut self, __mires_value: #field_ty) -> Self {
                        self.#field_ident = ::core::option::Option::Some(__mires_value);
                        self
                    }
                }
            };
            methods.push(quote! {
                #setter

                #[doc(hidden)]
                #[inline]
                #[allow(
                    dead_code,
                    non_snake_case,
                    reason = "generated React component defaulted string-literal prop setter"
                )]
                pub fn #lit_setter<__MiresS: ::core::convert::Into<#field_ty>>(
                    mut self,
                    __mires_value: __MiresS,
                ) -> Self {
                    self.#field_ident =
                        ::core::option::Option::Some(::core::convert::Into::into(__mires_value));
                    self
                }
            });
        } else if let Some(inner_ty) = &p.option_inner {
            let setter = if p.into {
                quote! {
                    #[doc(hidden)]
                    #[inline]
                    #[allow(
                        dead_code,
                        non_snake_case,
                        reason = "generated React component optional `into` prop setter"
                    )]
                    pub fn #field_ident<
                        __MiresM,
                        __MiresV: ::mires_react::__private::IntoOptionalPropInto<#inner_ty, __MiresM>,
                    >(
                        mut self,
                        __mires_value: __MiresV,
                    ) -> Self {
                        self.#field_ident =
                            ::mires_react::__private::IntoOptionalPropInto::into_optional_prop_into(
                                __mires_value,
                            );
                        self
                    }
                }
            } else {
                quote! {
                    #[doc(hidden)]
                    #[inline]
                    #[allow(
                        dead_code,
                        non_snake_case,
                        reason = "generated React component optional prop setter"
                    )]
                    pub fn #field_ident<__MiresV: ::core::convert::Into<#field_ty>>(
                        mut self,
                        __mires_value: __MiresV,
                    ) -> Self {
                        self.#field_ident = ::core::convert::Into::into(__mires_value);
                        self
                    }
                }
            };
            methods.push(quote! {
                #setter

                #[doc(hidden)]
                #[inline]
                #[allow(
                    dead_code,
                    non_snake_case,
                    reason = "generated React component optional string-literal prop setter"
                )]
                pub fn #lit_setter<__MiresS: ::core::convert::Into<#inner_ty>>(
                    mut self,
                    __mires_value: __MiresS,
                ) -> Self {
                    self.#field_ident =
                        ::core::option::Option::Some(::core::convert::Into::into(__mires_value));
                    self
                }
            });
        }
    }

    let impl_gen = generics.builder_decl_tokens(req_type_params);
    let req_args: Vec<TokenStream> = req_type_params.iter().map(|tp| quote! { #tp }).collect();
    let self_args = generics.builder_args_tokens(&req_args);

    quote! {
        #(#cfg_attrs)*
        impl #impl_gen #builder_ident #self_args #where_clause {
            #(#methods)*
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "build impl emission takes builder, props, generics, and param metadata"
)]
fn emit_build_impl(
    fn_raw_name: &str,
    builder_ident: &Ident,
    props_ident: &Ident,
    generics: &ComponentGenerics,
    params: &[ComponentParam],
    req_slots: &[Option<usize>],
    req_type_params: &[Ident],
    cfg_attrs: &[&Attribute],
) -> TokenStream {
    let is_generic = !generics.is_empty();
    let arg_gen = generics.arg_tokens();
    let props_ty = quote! { #props_ident #arg_gen };
    let where_clause_impl = generics.where_clause_tokens();
    let marker_init = is_generic.then(|| quote! { __mires_marker: ::core::marker::PhantomData, });

    let mut where_preds = Vec::new();
    let mut build_fields = Vec::with_capacity(params.len());

    for (idx, p) in params.iter().enumerate() {
        let id = &p.ident;
        if let Some(slot) = req_slots[idx] {
            let tp = &req_type_params[slot];
            let prop_raw = strip_raw_ident(id);
            let trait_ident = format_ident!("__MiresProp_{fn_raw_name}_{prop_raw}");
            where_preds.push(quote! { #tp: #trait_ident #arg_gen });
            build_fields.push(quote! { #id: #trait_ident::__mires_unwrap(self.#id) });
        } else if let Some(def) = &p.default {
            let expr = match def {
                PropDefault::DefaultTrait => {
                    quote! { self.#id.unwrap_or_default() }
                }
                PropDefault::Expr(e) => {
                    quote! { self.#id.unwrap_or_else(|| #e) }
                }
            };
            build_fields.push(quote! { #id: #expr });
        } else {
            build_fields.push(quote! { #id: self.#id });
        }
    }

    let impl_gen = generics.builder_decl_tokens(req_type_params);
    let req_args: Vec<TokenStream> = req_type_params.iter().map(|tp| quote! { #tp }).collect();
    let self_args = generics.builder_args_tokens(&req_args);
    let build_where = if where_preds.is_empty() {
        quote! {}
    } else {
        quote! { where #(#where_preds,)* }
    };

    quote! {
        #(#cfg_attrs)*
        impl #impl_gen #builder_ident #self_args #where_clause_impl {
            #[doc(hidden)]
            #[inline]
            #[allow(dead_code, reason = "called by rsx! macro expansion")]
            pub fn build(self) -> #props_ty
            #build_where
            {
                #props_ident {
                    #(#build_fields,)*
                    #marker_init
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn expand_ok(attr: &str, item: &str) -> String {
        let attr_ts: TokenStream = attr.parse().expect("attr lexes");
        let item_ts: TokenStream = item.parse().expect("item lexes");
        let expanded = expand_component(attr_ts, item_ts).expect("component expands");
        // Verify expansion parses as valid Rust items.
        syn::parse2::<syn::File>(expanded.clone()).expect("expansion parses as valid Rust");
        let text = expanded.to_string();
        assert!(
            !text.contains("unsafe"),
            "#[component] expansion must never emit `unsafe`:\n{text}"
        );
        // Every emitted #[allow(...)] must carry a `reason = "..."`.
        let mut rest = text.as_str();
        while let Some(pos) = rest.find("allow (") {
            let after = &rest[pos..];
            let end = after.find(')').expect("closing paren for allow");
            let allow_body = &after[..=end];
            assert!(
                allow_body.contains("reason ="),
                "found #[allow(...)] without reason: {allow_body}"
            );
            rest = &after[end + 1..];
        }
        text
    }

    fn expand_err(attr: &str, item: &str) -> String {
        let attr_ts: TokenStream = attr.parse().expect("attr lexes");
        let item_ts: TokenStream = item.parse().expect("item lexes");
        expand_component(attr_ts, item_ts)
            .expect_err("expected #[component] to fail")
            .to_string()
    }

    #[test]
    fn zero_arg_internal_component_skips_host_box_and_emits_marker_struct() {
        let out = expand_ok("", "pub fn Counter() -> Element { todo!() }");
        assert!(out.contains("pub fn Counter () -> Element"), "{out}");
        assert!(out.contains("pub struct Counter { }"), "{out}");
        assert!(
            out.contains("pub fn __mires_props_builder () -> __MiresBuilder_Counter"),
            "{out}"
        );
        assert!(
            out.contains(
                "pub fn __mires_component () -> :: mires_react :: __private :: Component < () >"
            ),
            "{out}"
        );
        assert!(out.contains("js_once (||"), "{out}");
        assert!(out.contains("register_component :: < () >"), "{out}");
        assert!(out.contains(r#""Counter""#), "{out}");
        assert!(
            out.contains(r#"concat ! (:: core :: module_path ! () , "::Counter")"#),
            "{out}"
        );
        assert!(out.contains("obj0 ()"), "{out}");
        assert!(out.contains("jsx_component_unkeyed"), "{out}");
        assert!(out.contains("jsx_component_keyed"), "{out}");
        assert!(!out.contains("props_new"), "{out}");
        assert!(!out.contains("pack_rust_props"), "{out}");
        assert!(!out.contains("unpack_rust_props"), "{out}");
        assert!(!out.contains("js_export"), "{out}");
    }

    #[test]
    fn flattening_ssr_context_and_no_memo_expand_cleanly() {
        // Pure internal hook-free components flatten in release builds (no `c(0)` in fn body,
        // `c(0)` only in standalone `__mires_component` closure) and emit direct-to-HTML SSR.
        let flattened = expand_ok(
            "",
            r#"fn StatCard(label: &'static str, value: String, test_id: &'static str) -> Element {
                bump_counter("StatCard");
                rsx! {
                    <div class="stat-card" data-testid={test_id}>
                        <span>{label}</span>
                        <strong>{value}</strong>
                    </div>
                }
            }"#,
        );
        let fn_end = flattened
            .find("fn __mires_ssr_StatCard")
            .expect("support tokens follow fn");
        assert!(
            !flattened[..fn_end].contains("MemoCache :: new"),
            "{flattened}"
        );
        assert!(
            flattened[fn_end..].contains("MemoCache :: new (0_u32)"),
            "{flattened}"
        );
        assert!(
            !flattened.contains("__mires_render_keyed_cached"),
            "{flattened}"
        );
        assert!(!flattened.contains("ActiveKeyedList"), "{flattened}");
        assert!(flattened.contains("set_fresh_element_key"), "{flattened}");
        assert!(flattened.contains("__mires_ssr_StatCard"), "{flattened}");
        assert!(flattened.contains("ssr_html_from_str"), "{flattened}");
        assert!(flattened.contains("SsrHtml"), "{flattened}");
        assert!(
            !flattened.contains("ssr_html_element"),
            "direct-tail SSR companion should return SsrHtml directly without Element wrapper:\n{flattened}"
        );

        // Exported prop components emit RawExportProps + c(0) anchor for linker SSA memoization.
        let exported_memo = expand_ok(
            "export",
            r#"pub fn StatCardExport(label: &'static str) -> Element {
                bump_counter("StatCardExport");
                rsx! { <span>{label}</span> }
            }"#,
        );
        assert!(
            exported_memo.contains("MemoCache :: new (0_u32)"),
            "{exported_memo}"
        );
        assert!(
            exported_memo.contains("RawExportProps < StatCardExportProps >"),
            "{exported_memo}"
        );
        assert!(
            exported_memo.contains("assert_props_object"),
            "{exported_memo}"
        );

        // SSR companion fuses static tags and rewrites `ctx.provider(...)` into `ssr_with_context`.
        let ctx_out = expand_ok(
            "export",
            r#"pub fn Checkout() -> Element {
                let (use_eur, set_use_eur) = use_state(|| false);
                let (form, _set_form) = use_state(|| 0_i32);
                let currency = if use_eur.get() { 92_i32 } else { 100_i32 };
                let ctx = currency_context();
                ctx.provider(
                    currency,
                    rsx! {
                        <div>
                            <h1>"Checkout"</h1>
                            <span>{form.get()}</span>
                            <button on_click={move |_| set_use_eur.update(|e| !*e)}>"Toggle"</button>
                        </div>
                    },
                )
            }"#,
        );
        assert!(ctx_out.contains("MemoCache :: new (0_u32)"), "{ctx_out}");
        assert!(ctx_out.contains("ssr_with_context"), "{ctx_out}");
        assert!(ctx_out.contains("register_component_with_ssr"), "{ctx_out}");

        // `no_memo` opts out of flattening, SSA `c(0)`, and Direct-DOM islands.
        let opted_out = expand_ok(
            "no_memo",
            r#"fn StatCard(label: &'static str, value: String, test_id: &'static str) -> Element {
                rsx! { <div data-testid={test_id}><span>{label}</span><strong>{value}</strong></div> }
            }"#,
        );
        assert!(!opted_out.contains("MemoCache"), "{opted_out}");
        assert!(!opted_out.contains("set_fresh_element_key"), "{opted_out}");

        let exported_opted_out = expand_ok(
            "export, no_memo",
            r#"pub fn App() -> Element {
                let (n, set_n) = use_state(|| 0_i32);
                rsx! { <button on_click={move |_| set_n.set(1)}>{n.get()}</button> }
            }"#,
        );
        assert!(
            exported_opted_out.contains("js_export"),
            "{exported_opted_out}"
        );
        assert!(
            !exported_opted_out.contains("MemoCache"),
            "{exported_opted_out}"
        );
        assert!(
            !exported_opted_out.contains("dom_island_dispatch"),
            "{exported_opted_out}"
        );
        assert!(
            !exported_opted_out.contains("__mires_island_body_"),
            "{exported_opted_out}"
        );

        let exported_props_opted_out = expand_ok(
            "export, no_memo",
            r#"pub fn PlainProps(label: String) -> Element {
                rsx! { <span>{label}</span> }
            }"#,
        );
        assert!(
            exported_props_opted_out.contains("js_export"),
            "{exported_props_opted_out}"
        );
        assert!(
            !exported_props_opted_out.contains("MemoCache"),
            "{exported_props_opted_out}"
        );
        assert!(
            !exported_props_opted_out.contains("dom_island_dispatch"),
            "{exported_props_opted_out}"
        );
        assert!(
            !exported_props_opted_out.contains("__mires_island_body_"),
            "{exported_props_opted_out}"
        );

        assert!(
            expand_err("no_memo = true", "pub fn A() -> Element { todo!() }")
                .contains("takes no value")
        );
        assert!(
            expand_err("no_memo, no_memo", "pub fn A() -> Element { todo!() }")
                .contains("duplicate `no_memo`")
        );
    }

    #[test]
    fn multi_arg_component_supports_typestate_required_and_optional_props_and_mut() {
        let out = expand_ok(
            "",
            "pub fn TodoRow(mut title: String, step: Option<i32>, done: bool, children: core::option::Option<ReactNode>) -> Element { todo!() }",
        );
        assert!(out.contains("pub struct __MiresProps_TodoRow"), "{out}");
        assert!(out.contains("pub struct __MiresMissing_TodoRow"), "{out}");
        assert!(
            out.contains("pub struct __MiresSet_TodoRow < __MiresT >"),
            "{out}"
        );
        // Two required params (`title`, `done`), two optional (`step`, `children`).
        assert!(
            out.contains("pub struct __MiresBuilder_TodoRow < __MiresReq0 , __MiresReq1 >"),
            "{out}"
        );
        assert!(
            out.contains("step : :: core :: option :: Option :: None"),
            "{out}"
        );
        assert!(
            out.contains("children : :: core :: option :: Option :: None"),
            "{out}"
        );
        assert!(out.contains("pub trait __MiresProp_TodoRow_title"), "{out}");
        assert!(out.contains("pub trait __MiresProp_TodoRow_done"), "{out}");
        assert!(
            out.contains("missing required prop `title` on component `<TodoRow />`"),
            "{out}"
        );
        assert!(
            out.contains("__MiresReq0 : __MiresProp_TodoRow_title"),
            "{out}"
        );
        assert!(out.contains("unpack_rust_props :: < __MiresP"), "{out}");
        assert!(
            out.contains(":: core :: clone :: Clone :: clone (__mires_p)"),
            "{out}"
        );
        assert!(
            out.contains("TodoRow (__mires_owned . title , __mires_owned . step , __mires_owned . done , __mires_owned . children)"),
            "{out}"
        );
        assert!(out.contains("pack_rust_props (props)"), "{out}");
    }

    #[test]
    fn all_optional_component_has_zero_builder_generics() {
        let out = expand_ok(
            "",
            "fn Badge(label: Option<String>, count: std::option::Option<i32>) -> Element { todo!() }",
        );
        assert!(out.contains("struct __MiresBuilder_Badge {"), "{out}");
        assert!(!out.contains("__MiresMissing_Badge"), "{out}");
        assert!(!out.contains("__MiresSet_Badge"), "{out}");
        assert!(out.contains("impl __MiresBuilder_Badge"), "{out}");
    }

    #[test]
    fn prop_doc_comments_into_default_spread_ssr_and_hook_sig_expand_cleanly() {
        let out = expand_ok(
            "export",
            r#"pub fn ProfileCard(
                /// Visible card heading.
                #[prop(into)]
                title: String,
                /// Optional numeric badge.
                #[prop(default = 1_i32)]
                count: i32,
                #[prop(default)]
                highlighted: bool,
                #[prop(into)]
                subtitle: Option<String>,
            ) -> Element {
                let (clicks, _set_clicks) = use_state(|| count);
                rsx! {
                    <section>
                        <input read_only />
                        <span>"Hello " "World"</span>
                        <span>"Clicks: " {clicks.get()}</span>
                    </section>
                }
            }"#,
        );
        // Doc comments and #[prop(...)] stripped from inner fn signature, forwarded onto ProfileCardProps.
        assert!(
            out.contains("pub fn ProfileCard (title : String , count : i32 , highlighted : bool , subtitle : Option < String > ,)"),
            "{out}"
        );
        assert!(out.contains("Visible card heading"), "{out}");
        assert!(
            out.contains("pub count : :: core :: option :: Option < i32 >"),
            "{out}"
        );
        assert!(
            out.contains("pub highlighted : :: core :: option :: Option < bool >"),
            "{out}"
        );
        // #[prop(into)] on required & optional props, plus __mires_spread and From<ProfileCardProps>.
        assert!(
            out.contains("impl :: core :: convert :: Into < String >"),
            "{out}"
        );
        assert!(out.contains("IntoOptionalPropInto < String"), "{out}");
        assert!(out.contains("pub fn __mires_spread"), "{out}");
        assert!(
            out.contains(
                "impl :: core :: convert :: From < ProfileCardProps > for __MiresProps_ProfileCard"
            ),
            "{out}"
        );
        // SSR fixes: `readOnly` -> `readonly=""`, static adjacent text -> `<!-- -->`, dynamic text -> `ssr_join_child`.
        assert!(out.contains("readonly=\\\"\\\""), "{out}");
        assert!(out.contains("Hello <!-- -->World"), "{out}");
        assert!(out.contains("ssr_join_child"), "{out}");
        // Hook signature registered for both internal & exported Fast Refresh.
        assert!(out.contains("register_component_sig"), "{out}");
        assert!(out.contains("mark_hook_sig"), "{out}");
        assert!(out.contains("__mires_hook_sig:ProfileCard:h:"), "{out}");

        // Invalid #[prop(...)] forms error clearly.
        assert!(
            expand_err("", "fn A(#[prop()] x: i32) -> Element { todo!() }")
                .contains("requires at least one argument")
        );
        assert!(
            expand_err("", "fn A(#[prop(unknown)] x: i32) -> Element { todo!() }")
                .contains("unknown `#[prop(...)]` argument")
        );
    }

    #[test]
    fn export_variants_emit_js_export_with_name_default_chunk_and_role() {
        let named = expand_ok("export", "pub fn App() -> Element { todo!() }");
        assert!(
            named.contains(
                r#"js_export (name = "App" , crate = :: mires_react :: __private :: mires)"#
            ),
            "{named}"
        );
        assert!(
            named.contains(r#"concat ! (:: core :: module_path ! () , "::App")"#),
            "{named}"
        );

        let renamed = expand_ok(
            r#"export = "CustomApp", chunk = "app""#,
            "pub fn App(title: String, on_click: Option<Callback<String>>) -> Element { todo!() }",
        );
        assert!(
            renamed.contains(
                r#"js_export (name = "CustomApp" , chunk = "app" , crate = :: mires_react :: __private :: mires)"#
            ),
            "{renamed}"
        );
        assert!(renamed.contains("pub struct CustomAppProps"), "{renamed}");
        assert!(renamed.contains(r#"rename_all = "camelCase""#), "{renamed}");
        assert!(
            renamed.contains("JsCallback < (String ,) , () >"),
            "{renamed}"
        );
        assert!(renamed.contains("pub fn __mires_export_App"), "{renamed}");
        assert!(renamed.contains(r#""CustomApp""#), "{renamed}");
        assert!(
            renamed.contains(r#"concat ! (:: core :: module_path ! () , "::CustomApp")"#),
            "{renamed}"
        );

        let flat_default = expand_ok(
            r#"export_default, rename_props = "snake_case""#,
            "pub fn Widget(initial_count: u32, on_close: Callback<()>) -> Element { todo!() }",
        );
        assert!(
            flat_default.contains(
                r#"js_export (default , name = "Widget" , crate = :: mires_react :: __private :: mires)"#
            ),
            "{flat_default}"
        );
        assert!(
            flat_default.contains("pub struct WidgetProps"),
            "{flat_default}"
        );
        assert!(
            !flat_default.contains(r#"rename_all = "camelCase""#),
            "{flat_default}"
        );
        assert!(
            flat_default.contains("JsCallback < () , () >"),
            "{flat_default}"
        );
        assert!(
            flat_default.contains("js_callback0_to_callback"),
            "{flat_default}"
        );

        let all_opt = expand_ok(
            "export",
            "pub fn Badge(label: Option<String>) -> Element { todo!() }",
        );
        assert!(
            all_opt.contains("props : :: core :: option :: Option < BadgeProps >"),
            "{all_opt}"
        );

        let def = expand_ok("export_default", "pub fn Root() -> Element { todo!() }");
        assert!(
            def.contains(r#"js_export (default , crate = :: mires_react :: __private :: mires)"#),
            "{def}"
        );

        let def_chunk = expand_ok(
            r#"export_default, chunk = "entry""#,
            "pub fn Root() -> Element { todo!() }",
        );
        assert!(
            def_chunk.contains(
                r#"js_export (default , chunk = "entry" , crate = :: mires_react :: __private :: mires)"#
            ),
            "{def_chunk}"
        );
    }

    #[test]
    fn option_detection_and_raw_ident_and_cfg_forwarding() {
        let out = expand_ok(
            "",
            r#"#[cfg(feature = "ui")]
            pub fn Input(
                r#type: String,
                custom: my_mod::Option<i32>,
                opt_a: ::core::option::Option<u8>,
                opt_b: ::std::option::Option<u16>,
            ) -> Element { todo!() }"#,
        );
        // `r#type` and `my_mod::Option<i32>` are required (2 generic slots); `opt_a` & `opt_b` are optional.
        assert!(
            out.contains("pub struct __MiresBuilder_Input < __MiresReq0 , __MiresReq1 >"),
            "{out}"
        );
        assert!(out.contains("pub fn r#type"), "{out}");
        assert!(
            out.contains("opt_a : :: core :: option :: Option :: None"),
            "{out}"
        );
        assert!(
            out.contains("opt_b : :: core :: option :: Option :: None"),
            "{out}"
        );
        // `#[cfg(feature = "ui")]` is forwarded to companion items.
        assert!(
            out.matches(r#"# [cfg (feature = "ui")]"#).count() >= 5,
            "expected #[cfg] forwarded onto generated support items:\n{out}"
        );
    }

    #[test]
    fn component_rejects_invalid_signatures_and_attributes() {
        assert!(expand_err("", "async fn A() -> Element { todo!() }").contains("async fn"));
        assert!(expand_err("", "const fn A() -> Element { todo!() }").contains("const fn"));
        assert!(expand_err("", "unsafe fn A() -> Element { todo!() }").contains("unsafe fn"));
        assert!(expand_err("", r#"extern "C" fn A() -> Element { todo!() }"#).contains("`extern`"));
        assert!(expand_err("", "fn A(&self) -> Element { todo!() }").contains("`self` receiver"));
        assert!(
            expand_err("", "fn A((a, b): (i32, i32)) -> Element { todo!() }")
                .contains("simple identifiers")
        );
        assert!(expand_err("", "fn A(ref x: i32) -> Element { todo!() }")
            .contains("simple identifiers"));
        assert!(
            expand_err("export", "pub fn A<T>(x: T) -> Element { todo!() }")
                .contains("does not support generic parameters")
        );
        assert!(
            expand_err("", "fn A<'a>(x: &'a str) -> Element { todo!() }")
                .contains("does not support lifetime parameters")
        );
        assert!(expand_err("", "fn A(key: String) -> Element { todo!() }")
            .contains("`key` is reserved"));
        assert!(expand_err("", "fn A(build: String) -> Element { todo!() }")
            .contains("`build` is reserved"));
        assert!(expand_err(
            r#"rename_props = "camelCase""#,
            "pub fn A() -> Element { todo!() }"
        )
        .contains("requires `export` or `export_default`"));
        assert!(expand_err(
            r#"export, rename_props = "bogus""#,
            "pub fn A() -> Element { todo!() }"
        )
        .contains("unknown `rename_props` value"));
        assert!(expand_err(
            r#"export, rename_props = "camelCase", rename_props = "none""#,
            "pub fn A() -> Element { todo!() }"
        )
        .contains("duplicate `rename_props`"));
        assert!(
            expand_err("export, export", "pub fn A() -> Element { todo!() }")
                .contains("duplicate `export`")
        );
        assert!(expand_err(
            "export_default, export_default",
            "pub fn A() -> Element { todo!() }"
        )
        .contains("duplicate `export_default`"));
        assert!(expand_err(
            "export, export_default",
            "pub fn A() -> Element { todo!() }"
        )
        .contains("cannot combine `export` and `export_default`"));
        assert!(
            expand_err(r#"export = """#, "pub fn A() -> Element { todo!() }")
                .contains("must not be empty")
        );
        assert!(
            expand_err(r#"chunk = "x""#, "pub fn A() -> Element { todo!() }")
                .contains("requires `export` or `export_default`")
        );
        assert!(
            expand_err(r#"export, chunk = """#, "pub fn A() -> Element { todo!() }")
                .contains("must not be empty")
        );
        assert!(expand_err(
            r#"export_default = "X""#,
            "pub fn A() -> Element { todo!() }"
        )
        .contains("takes no value"));
        assert!(
            expand_err("unknown_flag", "pub fn A() -> Element { todo!() }")
                .contains("unknown `#[component]` argument")
        );
    }

    #[test]
    fn typestate_builder_pattern_and_namespace_coexistence_compile_and_run() {
        // Directly compile and exercise the exact struct/fn coexistence and builder typestate
        // pattern emitted by `#[component]`, including optional prop omission, `T`, `Some(T)`,
        // and `None`.
        #[expect(
            non_snake_case,
            reason = "verifies PascalCase component function coexists with marker struct"
        )]
        fn Sample(title: String, count: Option<i32>) -> (String, Option<i32>) {
            (title, count)
        }

        struct Sample {}
        struct Missing {}
        struct Set<T>(T);
        struct Props {
            title: String,
            count: Option<i32>,
        }
        struct Builder<R0> {
            title: R0,
            count: Option<i32>,
        }
        impl Builder<Missing> {
            fn title(self, v: String) -> Builder<Set<String>> {
                Builder {
                    title: Set(v),
                    count: self.count,
                }
            }
        }
        impl<R0> Builder<R0> {
            fn count<V: Into<Option<i32>>>(mut self, v: V) -> Self {
                self.count = v.into();
                self
            }
        }
        impl Builder<Set<String>> {
            fn build(self) -> Props {
                Props {
                    title: self.title.0,
                    count: self.count,
                }
            }
        }
        impl Sample {
            fn builder() -> Builder<Missing> {
                Builder {
                    title: Missing {},
                    count: None,
                }
            }
        }

        // Omitted optional prop defaults to None; string literal uses Into::into.
        let p0 = Sample::builder().title(Into::into("hi")).build();
        assert_eq!(Sample(p0.title, p0.count), (String::from("hi"), None));

        // Direct T, Some(T), and None all work cleanly with Into<Option<i32>>.
        let p1 = Sample::builder().title(Into::into("a")).count(5).build();
        assert_eq!(Sample(p1.title, p1.count), (String::from("a"), Some(5)));

        let p2 = Sample::builder()
            .count(Some(7))
            .title(Into::into("b"))
            .build();
        assert_eq!(Sample(p2.title, p2.count), (String::from("b"), Some(7)));

        let p3 = Sample::builder().count(None).title(Into::into("c")).build();
        assert_eq!(Sample(p3.title, p3.count), (String::from("c"), None));
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "verifies default, island, render=auto, render=react, and error cases together"
    )]
    fn linker_driven_ssa_memo_and_dom_island_dispatch() {
        // Default `#[component(export)]` uses lean React VDOM + SSA auto-memoization unless
        // the `direct-dom` feature is enabled.
        let export_zero_default = expand_ok(
            "export",
            r#"pub fn App() -> Element {
                let (count, _set_count) = use_state(|| 0i32);
                rsx! { <div>{count.get()}</div> }
            }"#,
        );
        assert!(
            export_zero_default.contains("MemoCache :: new (0_u32)"),
            "0-param export must emit c(0) anchor:\n{export_zero_default}"
        );
        if cfg!(feature = "direct-dom") {
            assert!(
                export_zero_default.contains("fn __mires_island_body_App")
                    && export_zero_default.contains("dom_island_dispatch")
                    && export_zero_default.contains("0u32"),
                "0-param export with direct-dom feature must emit island dispatch mode 0:\n{export_zero_default}"
            );
        } else {
            assert!(
                !export_zero_default.contains("dom_island_dispatch")
                    && !export_zero_default.contains("__mires_island_body_App"),
                "default 0-param export must stay lean React VDOM without dom_island_dispatch:\n{export_zero_default}"
            );
        }

        // Explicit `island`, `render = "island"`, and `render = "auto"` opt into Direct-DOM island dispatch.
        for opt_in_attr in [
            "export, island",
            r#"export, render = "island""#,
            r#"export, render = "auto""#,
        ] {
            let export_zero = expand_ok(
                opt_in_attr,
                r#"pub fn App() -> Element {
                    let (count, _set_count) = use_state(|| 0i32);
                    rsx! { <div>{count.get()}</div> }
                }"#,
            );
            assert!(
                export_zero.contains("MemoCache :: new (0_u32)"),
                "{opt_in_attr} must emit c(0) anchor:\n{export_zero}"
            );
            assert!(
                export_zero.contains("fn __mires_island_body_App")
                    && export_zero.contains("dom_island_dispatch")
                    && export_zero.contains("0u32"),
                "{opt_in_attr} must emit linker island body fn & mode 0u32:\n{export_zero}"
            );
            assert!(
                !export_zero.contains("dom_island_available")
                    && !export_zero.contains("MIRES_REACT_NO_DOM_ISLAND")
                    && !export_zero.contains("__mires_dom_")
                    && !export_zero.contains("memo_eq_probe"),
                "{opt_in_attr} must not emit retired syntactic memo or macro dom_island code:\n{export_zero}"
            );
        }

        // Default props export stays lean without `dom_island_dispatch` when `direct-dom` is off.
        let export_props_default = expand_ok(
            "export",
            r#"pub fn ParentDefault(items: Vec<i32>, selected: u32) -> Element {
                rsx! { <div>{selected}</div> }
            }"#,
        );
        assert!(
            export_props_default.contains("MemoCache :: new (0_u32)"),
            "default props export must keep SSA MemoCache anchor:\n{export_props_default}"
        );
        if !cfg!(feature = "direct-dom") {
            assert!(
                !export_props_default.contains("dom_island_dispatch")
                    && !export_props_default.contains("__mires_island_body_ParentDefault"),
                "default props export must not force dom_island_dispatch:\n{export_props_default}"
            );
        }

        // Opt-in `island` props export emits both debug direct wrapper and release island dispatch.
        let export_props = expand_ok(
            "export, island",
            r#"pub fn Parent(items: Vec<i32>, selected: u32) -> Element {
                rsx! { <div>{selected}</div> }
            }"#,
        );
        let wrapper_start = export_props
            .find("fn __mires_export_Parent")
            .expect("emits export wrapper");
        let island_body_start = export_props
            .find("fn __mires_island_body_Parent")
            .expect("emits linker island body fn");
        let wrapper_slice = &export_props[wrapper_start..island_body_start];
        let prop_get_pos = wrapper_slice
            .rfind("js_prop_get")
            .expect("extracts raw JS props in debug export wrapper");
        let c0_pos = wrapper_slice
            .find("MemoCache :: new (0_u32)")
            .expect("emits c(0) anchor in debug export wrapper");
        let decode_pos = wrapper_slice
            .find("export_decode_prop")
            .expect("decodes props inside debug export wrapper");
        assert!(
            prop_get_pos < c0_pos && c0_pos < decode_pos,
            "c(0) must sit between raw js_prop_get and export_decode_prop:\n{wrapper_slice}"
        );
        assert!(
            wrapper_slice.contains("dom_island_dispatch"),
            "release props island export wrapper must call dom_island_dispatch:\n{wrapper_slice}"
        );
        let island_body_slice = &export_props[island_body_start..];
        let body_prop_get = island_body_slice
            .rfind("js_prop_get")
            .expect("extracts raw JS props inside island body");
        let body_c0 = island_body_slice
            .find("MemoCache :: new (0_u32)")
            .expect("emits c(0) anchor inside island body");
        let body_decode = island_body_slice
            .find("export_decode_prop")
            .expect("decodes props inside island body");
        assert!(
            body_prop_get < body_c0 && body_c0 < body_decode,
            "island body c(0) must sit between raw js_prop_get and export_decode_prop:\n{island_body_slice}"
        );
        assert!(
            !export_props.contains("dom_island_available")
                && !export_props.contains("__mires_dom_"),
            "props export must not emit retired macro dom_island code:\n{export_props}"
        );

        let all_opt_export = expand_ok(
            "export, island",
            r#"pub fn OptPanel(title: Option<String>) -> Element {
                rsx! { <section>{title.unwrap_or_default()}</section> }
            }"#,
        );
        let opt_body_start = all_opt_export
            .find("fn __mires_island_body_OptPanel")
            .expect("emits linker island body for all-optional island export");
        assert!(
            all_opt_export[opt_body_start..]
                .contains("let __mires_has_props = ! __mires_raw_props . is_undefined () ;"),
            "all-optional island body must guard js_prop_get on is_undefined:\n{}",
            &all_opt_export[opt_body_start..]
        );

        let flat_row = expand_ok(
            "",
            r#"fn Row(label: String) -> Element {
                rsx! { <li>{label}</li> }
            }"#,
        );
        let fn_end = flat_row
            .find("fn __mires_ssr_Row")
            .expect("support tokens follow fn Row");
        assert!(
            !flat_row[..fn_end].contains("MemoCache :: new"),
            "flattened stateless component fn must not emit c(0):\n{flat_row}"
        );
        assert!(
            flat_row[fn_end..].contains("MemoCache :: new (0_u32)"),
            "flattened component standalone __mires_component closure must emit c(0):\n{flat_row}"
        );
        assert!(
            !flat_row.contains("dom_island_dispatch"),
            "internal component must not emit export dom_island_dispatch:\n{flat_row}"
        );

        let stateful_internal = expand_ok(
            "",
            r#"fn Counter() -> Element {
                let (n, _set_n) = use_state(|| 0i32);
                rsx! { <span>{n.get()}</span> }
            }"#,
        );
        let counter_end = stateful_internal
            .find("fn __mires_ssr_Counter")
            .expect("support tokens follow fn Counter");
        assert!(
            stateful_internal[..counter_end].contains("MemoCache :: new (0_u32)"),
            "stateful internal component fn must emit c(0):\n{stateful_internal}"
        );
        assert!(
            !stateful_internal.contains("dom_island_dispatch"),
            "internal component must not emit export dom_island_dispatch:\n{stateful_internal}"
        );

        let no_memo = expand_ok(
            "export, no_memo",
            r#"pub fn Plain() -> Element {
                rsx! { <div /> }
            }"#,
        );
        assert!(
            !no_memo.contains("MemoCache :: new")
                && !no_memo.contains("dom_island_dispatch")
                && !no_memo.contains("__mires_island_body_"),
            "no_memo component must skip c(0) and dom_island_dispatch:\n{no_memo}"
        );

        let exported_react = expand_ok(
            "export, render = \"react\"",
            r#"pub fn ReactOnlyCard(label: String) -> Element {
                rsx! { <section><span>{label}</span></section> }
            }"#,
        );
        assert!(
            exported_react.contains("MemoCache :: new (0_u32)"),
            "render=\"react\" export must preserve SSA MemoCache anchor:\n{exported_react}"
        );
        if cfg!(feature = "direct-dom") {
            assert!(
                exported_react.contains("dom_island_dispatch") && exported_react.contains("5u32"),
                "render=\"react\" export under direct-dom must pass dispatch mode 5u32:\n{exported_react}"
            );
        } else {
            assert!(
                !exported_react.contains("dom_island_dispatch"),
                "render=\"react\" export without direct-dom must avoid dom_island_dispatch:\n{exported_react}"
            );
        }

        let zero_param_react = expand_ok(
            "export, render = \"react\"",
            r#"pub fn StaticReactBadge() -> Element {
                rsx! { <span>"ok"</span> }
            }"#,
        );
        assert!(
            zero_param_react.contains("MemoCache :: new (0_u32)"),
            "zero-param render=\"react\" export must preserve SSA MemoCache anchor:\n{zero_param_react}"
        );
        if cfg!(feature = "direct-dom") {
            assert!(
                zero_param_react.contains("5u32"),
                "zero-param render=\"react\" export under direct-dom must emit mode 5u32:\n{zero_param_react}"
            );
        } else {
            assert!(
                !zero_param_react.contains("dom_island_dispatch"),
                "zero-param render=\"react\" export without direct-dom must avoid dom_island_dispatch:\n{zero_param_react}"
            );
        }

        let internal_react = expand_ok(
            "render = \"react\"",
            r#"fn InnerReactRow(id: i32) -> Element {
                rsx! { <li>{id}</li> }
            }"#,
        );
        assert!(
            internal_react.contains("register_component_react")
                && internal_react.contains("MemoCache :: new (0_u32)"),
            "internal render=\"react\" component must disable flattening, keep c(0), and use register_component_react:\n{internal_react}"
        );

        assert!(
            expand_component(
                quote! { export, render = "invalid" },
                quote! { pub fn Bad() -> Element { rsx! { <div /> } } }
            )
            .is_err(),
            "invalid render mode must be rejected"
        );
        assert!(
            expand_component(
                quote! { render = "react", render = "auto" },
                quote! { fn Dup() -> Element { rsx! { <div /> } } }
            )
            .is_err(),
            "duplicate render attribute must be rejected"
        );
        assert!(
            expand_component(
                quote! { export, island, render = "react" },
                quote! { pub fn Conflict() -> Element { rsx! { <div /> } } }
            )
            .is_err(),
            "conflicting island and render attribute must be rejected"
        );
        assert!(
            expand_component(
                quote! { export, island = true },
                quote! { pub fn BadIsland() -> Element { rsx! { <div /> } } }
            )
            .is_err(),
            "island with value must be rejected"
        );
    }

    #[test]
    fn generic_internal_component_supports_type_const_and_where_clauses() {
        let out = expand_ok(
            "",
            r#"pub fn List<T, const N: usize>(
                items: Vec<T>,
                render_item: Callback<T>,
            ) -> Element
            where
                T: Clone + 'static,
            {
                let _ = (items, render_item, N);
                rsx! { <ul>"items: {N}"</ul> }
            }"#,
        );
        assert!(
            out.contains("pub struct __MiresProps_List < T , const N : usize >"),
            "{out}"
        );
        assert!(
            out.contains(
                "pub struct __MiresBuilder_List < T , __MiresReq0 , __MiresReq1 , const N : usize >"
            ),
            "{out}"
        );
        assert!(
            out.contains("pub fn __mires_props_builder < T , const N : usize > ()"),
            "{out}"
        );
        assert!(out.contains("T : Clone + 'static"), "{out}");
    }

    #[test]
    fn exported_component_prop_validation_includes_component_and_js_prop_context() {
        let out = expand_ok(
            r#"export = "GreetingCard""#,
            r#"pub fn Card(user_name: String, #[prop(default = 1_u32)] retry_count: u32, subtitle: Option<String>) -> Element {
                let _ = (retry_count, subtitle);
                rsx! { <h1>{user_name}</h1> }
            }"#,
        );
        assert!(
            out.contains(r#"assert_props_object_named (__mires_raw_props , "GreetingCard" ,)"#),
            "must pass component display name to assert_props_object_named:\n{out}"
        );
        assert!(
            out.contains(
                r#"export_decode_prop_named :: < String > (__mires_raw_user_name , "GreetingCard" , "userName" ,)"#
            ),
            "must pass component and camelCase JS prop name to export_decode_prop_named:\n{out}"
        );
        assert!(
            out.contains(
                r#"export_decode_prop_named :: < :: core :: option :: Option < u32 > > (__mires_raw_retry_count , "GreetingCard" , "retryCount" ,)"#
            ),
            "default prop decode must carry component and camelCase JS prop name:\n{out}"
        );
        assert!(
            out.contains(
                r#"export_decode_prop_named :: < Option < String > > (__mires_raw_subtitle , "GreetingCard" , "subtitle" ,)"#
            ),
            "optional prop decode must carry component and JS prop name:\n{out}"
        );

        let snake = expand_ok(
            r#"export, rename_props = "none""#,
            r#"pub fn ProfileCard(user_name: Option<String>) -> Element {
                rsx! { <span>{user_name.unwrap_or_default()}</span> }
            }"#,
        );
        assert!(
            snake.contains(r#"assert_props_object_named (__mires_v , "ProfileCard" ,)"#),
            "all-optional export must pass component name to assert_props_object_named:\n{snake}"
        );
        assert!(
            snake.contains(
                r#"export_decode_prop_named :: < Option < String > > (__mires_raw_user_name , "ProfileCard" , "user_name" ,)"#
            ),
            "rename_props = none must preserve snake_case prop name in error context:\n{snake}"
        );
    }
}
