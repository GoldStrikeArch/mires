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
    expand_component_with_ssa_memo(attr, item, ssa_memo_enabled())
}

fn ssa_memo_enabled() -> bool {
    std::env::var_os("MIRES_REACT_SSA_MEMO")
        .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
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

fn expand_component_with_ssa_memo(
    attr: TokenStream,
    item: TokenStream,
    ssa_memo: bool,
) -> syn::Result<TokenStream> {
    let parsed_attr: ComponentAttr = syn::parse2(attr)?;
    let mut item_fn: ItemFn = syn::parse2(item)?;

    validate_signature(&item_fn)?;
    let params = extract_params(&mut item_fn)?;
    let orig_fn = item_fn.clone();
    let hook_sig = collect_hook_signature_hash(&orig_fn.block);
    let support_tokens;
    let js_export_attr;
    let is_flattened;
    let direct_export_sig_marker: Option<String>;
    let direct_export_dom_island: Option<(Ident, Ident, Ident)>;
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
            && !orig_fn.block.stmts.is_empty()
            && !crate::memo::block_has_hook(&orig_fn.block)
            && !crate::memo::contains_early_return(&orig_fn.block)
            && !crate::memo::is_diverging_tail(&orig_fn.block.stmts);

        let (flatten_plan, cached_companion) = if can_flatten {
            build_flatten_plan(&orig_fn, &fn_raw_name, &params, &cfg_attrs, ssa_memo)
        } else {
            (None, quote! {})
        };
        is_flattened = flatten_plan.is_some();

        let stateful_keyed_deps = if !ssa_memo
            && !is_flattened
            && !parsed_attr.no_memo
            && !orig_fn.block.stmts.is_empty()
            && !crate::memo::is_diverging_tail(&orig_fn.block.stmts)
        {
            let param_idents_owned: Vec<Ident> = params.iter().map(|p| p.ident.clone()).collect();
            Some(crate::memo::collect_param_leaf_deps(
                &param_idents_owned,
                &orig_fn.block,
            ))
        } else {
            None
        };

        let export_sig_marker = if parsed_attr.is_exported() {
            hook_sig
                .as_ref()
                .map(|sig| format!("__mires_hook_sig:{display_name}:{sig}"))
        } else {
            None
        };

        let internal_props_ident =
            (!params.is_empty()).then(|| format_ident!("__MiresProps_{fn_raw_name}"));
        let dom_params: Vec<crate::dom_island::DomParam<'_>> = params
            .iter()
            .map(|p| crate::dom_island::DomParam {
                ident: &p.ident,
                ty: &p.ty,
                is_mut: p.is_mut,
            })
            .collect();
        let export_memo_params = if parsed_attr.is_exported() && !params.is_empty() {
            build_export_memo_params(&params)
        } else {
            Vec::new()
        };
        let dom_plan =
            crate::dom_island::plan_dom_component(&crate::dom_island::DomComponentInput {
                orig_fn: &orig_fn,
                fn_raw_name: &fn_raw_name,
                no_memo: parsed_attr.no_memo || ssa_memo,
                is_exported: parsed_attr.is_exported(),
                props_ident: internal_props_ident.as_ref(),
                params: &dom_params,
                export_params: &export_memo_params,
                cfg_attrs: &cfg_attrs,
            });

        let (direct_export_attr, export_wrapper) = if parsed_attr.is_exported() {
            if params.is_empty() {
                direct_export_sig_marker = export_sig_marker;
                direct_export_dom_island = dom_plan.root_island_fn.as_ref().map(|island_fn| {
                    (
                        fn_ident.clone(),
                        dom_plan.root_supported_fn.clone(),
                        island_fn.clone(),
                    )
                });
                (
                    build_js_export_attr(&parsed_attr, &fn_raw_name, false),
                    quote! {},
                )
            } else {
                direct_export_sig_marker = None;
                direct_export_dom_island = None;
                let export_ctx = ExportWrapperCtx {
                    vis,
                    fn_ident,
                    fn_raw_name: &fn_raw_name,
                    display_name: &display_name,
                    attr: &parsed_attr,
                    params: &params,
                    export_memo_params: &export_memo_params,
                    orig_fn: &orig_fn,
                    cfg_attrs: &cfg_attrs,
                    doc_attrs: &doc_attrs,
                    sig_marker: export_sig_marker.as_deref(),
                    dom_root_island_fn: dom_plan.root_island_fn.as_ref(),
                    dom_root_supported_fn: &dom_plan.root_supported_fn,
                    ssa_memo,
                };
                (quote! {}, emit_export_props_wrapper(&export_ctx))
            }
        } else {
            direct_export_sig_marker = None;
            direct_export_dom_island = None;
            (quote! {}, quote! {})
        };
        js_export_attr = direct_export_attr;
        let dom_companions = &dom_plan.companions;
        let dom_impl_methods = &dom_plan.impl_methods;
        let standalone_fiber_anchor = ssa_memo && !parsed_attr.no_memo && is_flattened;
        let main_support = if params.is_empty() {
            emit_zero_param_support(
                vis,
                fn_ident,
                &fn_raw_name,
                &display_name,
                &refresh_suffix,
                hook_sig.as_deref(),
                &cfg_attrs,
                flatten_plan.as_ref(),
                stateful_keyed_deps.is_some(),
                ssr_plan.as_ref(),
                dom_impl_methods,
                standalone_fiber_anchor,
            )
        } else {
            emit_props_support(
                vis,
                fn_ident,
                &fn_raw_name,
                &display_name,
                &refresh_suffix,
                hook_sig.as_deref(),
                &params,
                &cfg_attrs,
                flatten_plan.as_ref(),
                stateful_keyed_deps.as_deref(),
                ssr_plan.as_ref(),
                dom_impl_methods,
                standalone_fiber_anchor,
            )
        };
        support_tokens = quote! {
            const _: ::core::option::Option<&'static str> = ::core::option_env!("MIRES_REACT_SSA_MEMO");
            #ssr_companion
            #cached_companion
            #dom_companions
            #main_support
            #export_wrapper
        };
    }

    if !parsed_attr.no_memo && !is_flattened {
        if ssa_memo {
            let anchor_tokens = emit_ssa_memo_anchor_tokens();
            let anchor_stmt: syn::Stmt = syn::parse_quote! { #anchor_tokens };
            item_fn.block.stmts.insert(0, anchor_stmt);
        } else {
            crate::memo::apply_auto_memo(&mut item_fn);
        }
    }

    if let Some((fn_id, supported_fn, island_fn)) = direct_export_dom_island {
        item_fn.block.stmts.insert(
            0,
            emit_zero_param_dom_dispatch(&fn_id, &supported_fn, &island_fn, &orig_fn.block),
        );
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

/// Export and optimization configuration parsed from `#[component(...)]`.
#[derive(Default)]
struct ComponentAttr {
    export: Option<ComponentExport>,
    no_memo: bool,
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
            other => Err(syn::Error::new(
                key.span(),
                format!(
                    "unknown `#[component]` argument `{other}`; expected `export`, \
                     `export = \"Name\"`, `export_default`, `chunk = \"..\"`, \
                     `rename_props = \"..\"`, or `no_memo`"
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

        Ok(Self { export, no_memo })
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

fn validate_signature(item_fn: &ItemFn) -> syn::Result<()> {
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
    if !sig.generics.params.is_empty() {
        return Err(syn::Error::new(
            sig.generics.span(),
            "`#[component]` does not support generic parameters; wrap generic logic inside a concrete component function",
        ));
    }
    Ok(())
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
    export_memo_params: &'a [crate::memo::ExportMemoParam<'a>],
    orig_fn: &'a ItemFn,
    cfg_attrs: &'a [&'a Attribute],
    doc_attrs: &'a [&'a Attribute],
    sig_marker: Option<&'a str>,
    dom_root_island_fn: Option<&'a Ident>,
    dom_root_supported_fn: &'a Ident,
    ssa_memo: bool,
}

struct ExportPropPlan {
    struct_field: TokenStream,
    fwd_expr: TokenStream,
    none_expr: Option<TokenStream>,
    decode_field_ty: TokenStream,
    wrap: crate::memo::ExportDecodeWrap,
}

fn build_export_memo_params(params: &[ComponentParam]) -> Vec<crate::memo::ExportMemoParam<'_>> {
    params
        .iter()
        .map(|p| {
            let raw_prop_name = strip_raw_ident(&p.ident);
            let raw_ident = format_ident!("__mires_raw_{raw_prop_name}", span = Span::mixed_site());
            let plan = build_export_prop_plan(p);
            crate::memo::ExportMemoParam {
                ident: p.ident.clone(),
                ty: &p.ty,
                is_mut: p.is_mut,
                raw_ident,
                is_cheap_o1: is_cheap_o1_export_prop(&p.ty),
                decode_field_ty: plan.decode_field_ty,
                wrap: plan.wrap,
            }
        })
        .collect()
}

fn build_export_prop_plan(p: &ComponentParam) -> ExportPropPlan {
    let id = &p.ident;
    let p_docs = &p.doc_attrs;
    let default_expr_tokens = p.default.as_ref().map(|d| match d {
        PropDefault::DefaultTrait => quote! { ::core::default::Default::default() },
        PropDefault::Expr(expr) => quote! { (#expr) },
    });

    if let Some(opt_inner) = &p.option_inner {
        let (field, base_fwd, field_ty, base_wrap) = match callback_arg_type(opt_inner) {
            Some(CallbackArg::Unit) => (
                quote! {
                    #(#p_docs)*
                    pub #id: ::core::option::Option<
                        ::mires_react::__private::mires::JsCallback<(), ()>
                    >
                },
                quote! {
                    __mires_props.#id.map(::mires_react::__private::js_callback0_to_callback)
                },
                quote! {
                    ::core::option::Option<::mires_react::__private::mires::JsCallback<(), ()>>
                },
                crate::memo::ExportDecodeWrap::OptionCallback0 {
                    default: default_expr_tokens.clone(),
                },
            ),
            Some(CallbackArg::Typed(arg_ty)) => (
                quote! {
                    #(#p_docs)*
                    pub #id: ::core::option::Option<
                        ::mires_react::__private::mires::JsCallback<(#arg_ty,), ()>
                    >
                },
                quote! {
                    __mires_props.#id.map(::mires_react::__private::js_callback_to_callback)
                },
                quote! {
                    ::core::option::Option<
                        ::mires_react::__private::mires::JsCallback<(#arg_ty,), ()>
                    >
                },
                crate::memo::ExportDecodeWrap::OptionCallback1 {
                    default: default_expr_tokens.clone(),
                },
            ),
            None => {
                let ty = &p.ty;
                let wrap = match &default_expr_tokens {
                    Some(def) => crate::memo::ExportDecodeWrap::OptionDefault {
                        default: def.clone(),
                    },
                    None => crate::memo::ExportDecodeWrap::Direct,
                };
                (
                    quote! {
                        #(#p_docs)*
                        pub #id: #ty
                    },
                    quote! { __mires_props.#id },
                    quote! { #ty },
                    wrap,
                )
            }
        };
        let (fwd, none_val) = match &default_expr_tokens {
            Some(def) => (
                quote! {
                    match #base_fwd {
                        ::core::option::Option::Some(__mires_v) => ::core::option::Option::Some(__mires_v),
                        ::core::option::Option::None => #def,
                    }
                },
                def.clone(),
            ),
            None => (base_fwd, quote! { ::core::option::Option::None }),
        };
        return ExportPropPlan {
            struct_field: field,
            fwd_expr: fwd,
            none_expr: Some(none_val),
            decode_field_ty: field_ty,
            wrap: base_wrap,
        };
    }

    if let Some(def) = &default_expr_tokens {
        let (field, base_opt, field_ty, wrap) = match callback_arg_type(&p.ty) {
            Some(CallbackArg::Unit) => (
                quote! {
                    #(#p_docs)*
                    pub #id: ::core::option::Option<
                        ::mires_react::__private::mires::JsCallback<(), ()>
                    >
                },
                quote! {
                    __mires_props.#id.map(::mires_react::__private::js_callback0_to_callback)
                },
                quote! {
                    ::core::option::Option<::mires_react::__private::mires::JsCallback<(), ()>>
                },
                crate::memo::ExportDecodeWrap::DefaultCallback0 {
                    default: def.clone(),
                },
            ),
            Some(CallbackArg::Typed(arg_ty)) => (
                quote! {
                    #(#p_docs)*
                    pub #id: ::core::option::Option<
                        ::mires_react::__private::mires::JsCallback<(#arg_ty,), ()>
                    >
                },
                quote! {
                    __mires_props.#id.map(::mires_react::__private::js_callback_to_callback)
                },
                quote! {
                    ::core::option::Option<
                        ::mires_react::__private::mires::JsCallback<(#arg_ty,), ()>
                    >
                },
                crate::memo::ExportDecodeWrap::DefaultCallback1 {
                    default: def.clone(),
                },
            ),
            None => {
                let ty = &p.ty;
                (
                    quote! {
                        #(#p_docs)*
                        pub #id: ::core::option::Option<#ty>
                    },
                    quote! { __mires_props.#id },
                    quote! { ::core::option::Option<#ty> },
                    crate::memo::ExportDecodeWrap::Default {
                        default: def.clone(),
                    },
                )
            }
        };
        return ExportPropPlan {
            struct_field: field,
            fwd_expr: quote! { #base_opt.unwrap_or_else(|| #def) },
            none_expr: Some(def.clone()),
            decode_field_ty: field_ty,
            wrap,
        };
    }

    let (field, fwd, field_ty, wrap) = match callback_arg_type(&p.ty) {
        Some(CallbackArg::Unit) => (
            quote! {
                #(#p_docs)*
                pub #id: ::mires_react::__private::mires::JsCallback<(), ()>
            },
            quote! {
                ::mires_react::__private::js_callback0_to_callback(__mires_props.#id)
            },
            quote! { ::mires_react::__private::mires::JsCallback<(), ()> },
            crate::memo::ExportDecodeWrap::Callback0,
        ),
        Some(CallbackArg::Typed(arg_ty)) => (
            quote! {
                #(#p_docs)*
                pub #id: ::mires_react::__private::mires::JsCallback<(#arg_ty,), ()>
            },
            quote! {
                ::mires_react::__private::js_callback_to_callback(__mires_props.#id)
            },
            quote! { ::mires_react::__private::mires::JsCallback<(#arg_ty,), ()> },
            crate::memo::ExportDecodeWrap::Callback1,
        ),
        None => {
            let ty = &p.ty;
            (
                quote! {
                    #(#p_docs)*
                    pub #id: #ty
                },
                quote! { __mires_props.#id },
                quote! { #ty },
                crate::memo::ExportDecodeWrap::Direct,
            )
        }
    };
    ExportPropPlan {
        struct_field: field,
        fwd_expr: fwd,
        none_expr: None,
        decode_field_ty: field_ty,
        wrap,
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

    let mut struct_fields = Vec::with_capacity(params.len());
    let mut forwarded_args = Vec::with_capacity(params.len());
    let mut from_fields = Vec::with_capacity(params.len());
    let mut none_args = Vec::with_capacity(params.len());
    let all_optional = params.iter().all(ComponentParam::is_optional);

    for p in params {
        let id = &p.ident;
        let plan = build_export_prop_plan(p);

        let fwd_expr = plan.fwd_expr;
        struct_fields.push(plan.struct_field);
        from_fields.push(quote! { #id: #fwd_expr });
        forwarded_args.push(fwd_expr);
        if let Some(n) = plan.none_expr {
            none_args.push(n);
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
        ctx.export_memo_params,
        sig_stmt.as_ref(),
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

#[expect(
    clippy::too_many_arguments,
    reason = "mires-target export wrapper emits raw-prop extraction and cached inlined body"
)]
fn emit_export_mires_wrapper(
    ctx: &ExportWrapperCtx<'_>,
    props_struct_ident: &Ident,
    wrapper_ident: &Ident,
    js_export_fn_attr: &TokenStream,
    rename_props: RenameProps,
    all_optional: bool,
    export_memo_params: &[crate::memo::ExportMemoParam<'_>],
    sig_stmt: Option<&TokenStream>,
) -> TokenStream {
    let fn_ident = ctx.fn_ident;
    let cfg_attrs = ctx.cfg_attrs;
    let doc_attrs = ctx.doc_attrs;

    let (param_sig, raw_obj_init, raw_extracts) = if all_optional {
        let extracts: Vec<TokenStream> = export_memo_params
            .iter()
            .map(|p| {
                let raw_ident = &p.raw_ident;
                let js_key = rename_export_prop_key(&p.ident, rename_props);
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
                        ::mires_react::__private::assert_props_object(__mires_v);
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
        let extracts: Vec<TokenStream> = export_memo_params
            .iter()
            .map(|p| {
                let raw_ident = &p.raw_ident;
                let js_key = rename_export_prop_key(&p.ident, rename_props);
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
                ::mires_react::__private::assert_props_object(__mires_raw_props);
            },
            extracts,
        )
    };

    let mut vdom_fallback_fn = quote! {};
    let body_tokens = if !ctx.attr.no_memo {
        if ctx.ssa_memo {
            let plain_body = emit_plain_export_fallback(ctx.orig_fn, export_memo_params);
            quote! {
                let _ = ::mires_react::__private::MemoCache::new(0_u32);
                #plain_body
            }
        } else {
            let milestone_b_tokens = {
                let mut inlined_block = ctx.orig_fn.block.clone();
                if crate::memo::apply_auto_memo_export(
                    &mut inlined_block,
                    export_memo_params,
                    "__mires_c",
                ) {
                    let stmts = &inlined_block.stmts;
                    quote! { #(#stmts)* }
                } else {
                    emit_uncached_export_forward(fn_ident, export_memo_params)
                }
            };
            if let Some(dom_island_fn) = ctx.dom_root_island_fn {
                let supported_fn = ctx.dom_root_supported_fn;
                let fn_raw_name = ctx.fn_raw_name;
                let vdom_fallback_ident = format_ident!("__mires_vdom_fallback_{fn_raw_name}");
                let raw_idents: Vec<&Ident> =
                    export_memo_params.iter().map(|p| &p.raw_ident).collect();
                let raw_params = export_memo_params.iter().map(|p| {
                    let id = &p.raw_ident;
                    quote! { #id: ::mires_react::__private::mires::JsValue }
                });
                let plain_fallback = emit_plain_export_fallback(ctx.orig_fn, export_memo_params);
                vdom_fallback_fn = quote! {
                    #[cfg(all(mires, not(debug_assertions)))]
                    #[cold]
                    #[inline(never)]
                    #[allow(
                        non_snake_case,
                        dead_code,
                        unused_variables,
                        unused_mut,
                        clippy::all,
                        reason = "cold non-DOM VDOM fallback for Direct-DOM exported component"
                    )]
                    #[doc(hidden)]
                    fn #vdom_fallback_ident(
                        #(#raw_params),*
                    ) -> ::mires_react::__private::Element {
                        #plain_fallback
                    }
                };
                quote! {
                    #[cfg(debug_assertions)]
                    {
                        #milestone_b_tokens
                    }
                    #[cfg(not(debug_assertions))]
                    {
                        if #fn_ident::#supported_fn() {
                            if ::mires_react::__private::dom_island_available() {
                                #dom_island_fn(#(#raw_idents),*)
                            } else {
                                #vdom_fallback_ident(#(#raw_idents),*)
                            }
                        } else {
                            #milestone_b_tokens
                        }
                    }
                }
            } else {
                milestone_b_tokens
            }
        }
    } else {
        emit_uncached_export_forward(fn_ident, export_memo_params)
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
                reason = "JS-exported React component raw-prop wrapper with cached decoding"
            )]
            #(#doc_attrs)*
            #js_export_fn_attr
            #[doc(hidden)]
            fn #wrapper_ident(
                #param_sig,
            ) -> ::mires_react::__private::Element {
                #sig_stmt
                #raw_obj_init
                #(#raw_extracts)*
                #body_tokens
            }

            #vdom_fallback_fn
        };
    }
}

fn emit_zero_param_dom_dispatch(
    fn_id: &Ident,
    supported_fn: &Ident,
    island_fn: &Ident,
    orig_block: &syn::Block,
) -> syn::Stmt {
    let fn_raw_name = strip_raw_ident(fn_id);
    let vdom_fallback_ident = format_ident!("__mires_vdom_fallback_{fn_raw_name}");
    let plain_stmts = &orig_block.stmts;
    syn::parse_quote! {
        #[allow(
            unexpected_cfgs,
            unused_variables,
            unused_mut,
            reason = "mires target release Direct-DOM island dispatch"
        )]
        {
            #[cfg(all(mires, not(debug_assertions)))]
            if #fn_id::#supported_fn() {
                if ::mires_react::__private::dom_island_available() {
                    return #island_fn();
                }
                #[cold]
                #[inline(never)]
                #[allow(
                    non_snake_case,
                    unused_variables,
                    unused_mut,
                    clippy::all,
                    reason = "cold non-DOM VDOM fallback for Direct-DOM exported component"
                )]
                fn #vdom_fallback_ident() -> ::mires_react::__private::Element {
                    #(#plain_stmts)*
                }
                return #vdom_fallback_ident();
            }
        }
    }
}

fn emit_plain_export_fallback(
    orig_fn: &ItemFn,
    params: &[crate::memo::ExportMemoParam<'_>],
) -> TokenStream {
    let param_binds = params.iter().map(|p| {
        let id = &p.ident;
        let ty = p.ty;
        let field_ty = &p.decode_field_ty;
        let raw_ident = &p.raw_ident;
        let mut_kw = if p.is_mut {
            quote! { mut }
        } else {
            quote! {}
        };
        let decoded = p
            .wrap
            .wrap(quote! { ::mires_react::__private::export_decode_prop::<#field_ty>(#raw_ident) });
        quote! { let #mut_kw #id: #ty = #decoded; }
    });
    let stmts = &orig_fn.block.stmts;
    quote! {
        #[allow(
            unused_variables,
            unused_mut,
            reason = "plain un-memoized Direct-DOM fallback body"
        )]
        {
            #(#param_binds)*
            #(#stmts)*
        }
    }
}

fn emit_uncached_export_forward(
    fn_ident: &Ident,
    params: &[crate::memo::ExportMemoParam<'_>],
) -> TokenStream {
    let decoded_args = params.iter().map(|p| {
        let field_ty = &p.decode_field_ty;
        let raw_ident = &p.raw_ident;
        p.wrap
            .wrap(quote! { ::mires_react::__private::export_decode_prop::<#field_ty>(#raw_ident) })
    });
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

fn is_cheap_o1_export_prop(ty: &Type) -> bool {
    let Type::Path(tp) = unwrap_type_group(ty) else {
        return false;
    };
    if tp.qself.is_some() {
        return false;
    }
    let Some(last) = tp.path.segments.last() else {
        return false;
    };
    match last.ident.to_string().as_str() {
        "bool" | "i8" | "i16" | "i32" | "i64" | "isize" | "u8" | "u16" | "u32" | "u64"
        | "usize" | "f32" | "f64" | "char" | "JsValue" | "JsString" | "JsObject" | "JsArray"
        | "Element" | "ReactNode" | "NodeRef" | "HostHandle" | "Callback" | "Component"
        | "Style" => true,
        "Option" => option_inner_type(ty).is_some_and(is_cheap_o1_export_prop),
        _ => false,
    }
}

struct SubCachePlan {
    sub_cache_count: usize,
    inner_slots: u32,
    cached_fn_ident: Ident,
    tail_fresh_unkeyed_html: bool,
}

struct FlattenPlan {
    fresh_html_tail: bool,
    leaf_deps: Vec<crate::memo::DepPlace>,
    sub_caches: Option<SubCachePlan>,
}

struct SsrPlan {
    register_root_ssr: bool,
    ssr_fn_ident: Ident,
}

fn build_flatten_plan(
    orig_fn: &ItemFn,
    fn_raw_name: &str,
    params: &[ComponentParam],
    cfg_attrs: &[&Attribute],
    ssa_memo: bool,
) -> (Option<FlattenPlan>, TokenStream) {
    let fresh_html_tail = crate::memo::block_tail_is_fresh_unkeyed_html_rsx(&orig_fn.block);
    if ssa_memo {
        return (
            Some(FlattenPlan {
                fresh_html_tail,
                leaf_deps: Vec::new(),
                sub_caches: None,
            }),
            quote! {},
        );
    }
    let mut cached_fn = orig_fn.clone();
    let inner_plan = crate::memo::apply_auto_memo_inner_only(&mut cached_fn, "__mires_inner_c");
    let (sub_caches, companion) = if inner_plan.sub_cache_count > 0 || inner_plan.inner_slots > 0 {
        let cached_fn_ident = format_ident!("__mires_cached_{fn_raw_name}");
        let companion = emit_cached_companion(
            orig_fn,
            &cached_fn_ident,
            *cached_fn.block,
            inner_plan.sub_cache_count,
            inner_plan.inner_slots > 0,
            cfg_attrs,
        );
        (
            Some(SubCachePlan {
                sub_cache_count: inner_plan.sub_cache_count,
                inner_slots: inner_plan.inner_slots,
                cached_fn_ident,
                tail_fresh_unkeyed_html: inner_plan.tail_fresh_unkeyed_html,
            }),
            companion,
        )
    } else {
        (None, quote! {})
    };
    let param_idents_owned: Vec<Ident> = params.iter().map(|p| p.ident.clone()).collect();
    let leaf_deps = crate::memo::collect_param_leaf_deps(&param_idents_owned, &orig_fn.block);
    (
        Some(FlattenPlan {
            fresh_html_tail,
            leaf_deps,
            sub_caches,
        }),
        companion,
    )
}

fn emit_cached_companion(
    orig_fn: &ItemFn,
    cached_fn_ident: &Ident,
    cached_block: syn::Block,
    sub_cache_count: usize,
    has_inner_cache: bool,
    cfg_attrs: &[&Attribute],
) -> TokenStream {
    let mut cached_fn = orig_fn.clone();
    cached_fn.vis = syn::Visibility::Inherited;
    cached_fn
        .attrs
        .retain(|a| a.path().is_ident("cfg") || a.path().is_ident("cfg_attr"));
    cached_fn.sig.ident = cached_fn_ident.clone();
    for i in 0..sub_cache_count {
        let sub_ident = format_ident!("__mires_sub{i}");
        let arg: FnArg = syn::parse_quote! {
            #sub_ident: ::mires_react::__private::KeyedCache
        };
        cached_fn.sig.inputs.push(arg);
    }
    if has_inner_cache {
        let arg: FnArg = syn::parse_quote! {
            __mires_inner_c: ::mires_react::__private::MemoCache
        };
        cached_fn.sig.inputs.push(arg);
    }
    *cached_fn.block = cached_block;

    quote! {
        #(#cfg_attrs)*
        #[cfg(not(debug_assertions))]
        #[doc(hidden)]
        #[allow(
            non_snake_case,
            unused_variables,
            dead_code,
            reason = "generated flattened component companion with parent-owned KeyedCaches and inner MemoCache"
        )]
        #cached_fn
    }
}

fn emit_keyed_cached_body(
    fn_ident: &Ident,
    param_idents: &[&Ident],
    flatten: Option<&FlattenPlan>,
) -> TokenStream {
    let Some(flatten) = flatten else {
        return quote! {
            let _ = cache;
            Self::__mires_render_keyed(props, key)
        };
    };

    let call_args: Vec<TokenStream> = param_idents.iter().map(|id| quote! { props.#id }).collect();
    let props_ident = Ident::new("props", Span::call_site());
    let dep_count = flatten.leaf_deps.len();
    let header_slots: usize = if flatten.sub_caches.is_some() { 2 } else { 1 };

    let check_vars: Vec<Ident> = (0..dep_count)
        .map(|i| format_ident!("__mires_c{i}", span = Span::mixed_site()))
        .collect();
    let enc_vars: Vec<Ident> = (0..dep_count)
        .map(|i| format_ident!("__mires_e{i}", span = Span::mixed_site()))
        .collect();

    let check_stmts: Vec<TokenStream> = flatten
        .leaf_deps
        .iter()
        .zip(&check_vars)
        .enumerate()
        .map(|(i, (place, cv))| {
            let slot = (header_slots + i) as u32;
            let place_expr = place.to_props_expr_tokens(&props_ident);
            quote! {
                let #cv = ::mires_react::__private::memo_eq_probe(&#place_expr)
                    .check_entry(__mires_prev, #slot);
            }
        })
        .collect();

    let hit_cond = if check_vars.is_empty() {
        quote! { !__mires_prev.is_undefined() }
    } else {
        quote! { !__mires_prev.is_undefined() && #(!#check_vars.is_dirty())&&* }
    };

    let encode_stmts: Vec<TokenStream> = flatten
        .leaf_deps
        .iter()
        .enumerate()
        .map(|(i, place)| {
            let slot = (header_slots + i) as u32;
            let place_expr = place.to_props_expr_tokens(&props_ident);
            let cv = &check_vars[i];
            let ev = &enc_vars[i];
            quote! {
                let #ev = ::mires_react::__private::memo_eq_probe(&#place_expr)
                    .encode_entry(__mires_prev, #slot, #cv);
            }
        })
        .collect();

    let render_and_store = if let Some(sub_plan) = &flatten.sub_caches {
        let key_helper = if sub_plan.tail_fresh_unkeyed_html {
            quote! { ::mires_react::__private::set_fresh_element_key }
        } else {
            quote! { ::mires_react::__private::clone_element_with_key }
        };
        let sub_idents: Vec<Ident> = (0..sub_plan.sub_cache_count)
            .map(|i| format_ident!("__mires_sub{i}", span = Span::mixed_site()))
            .collect();
        let sub_inits: Vec<TokenStream> = sub_idents
            .iter()
            .enumerate()
            .map(|(i, sid)| {
                let idx = i as u32;
                quote! {
                    let #sid = ::mires_react::__private::KeyedCache::entry_child_cache(__mires_prev, #idx);
                }
            })
            .collect();
        let (inner_init, inner_arg, inner_val) = if sub_plan.inner_slots > 0 {
            let inner_idx = sub_plan.sub_cache_count as u32;
            let inner_size = sub_plan.inner_slots;
            (
                quote! {
                    let __mires_inner_c = ::mires_react::__private::KeyedCache::entry_inner_cache(
                        __mires_prev,
                        #inner_idx,
                        #inner_size,
                    );
                },
                quote! { __mires_inner_c },
                Some(quote! { __mires_inner_c.as_value() }),
            )
        } else {
            (quote! {}, quote! {}, None)
        };
        let mut extra_call_args: Vec<TokenStream> =
            sub_idents.iter().map(|sid| quote! { #sid }).collect();
        if sub_plan.inner_slots > 0 {
            extra_call_args.push(inner_arg);
        }
        let mut sub_vals: Vec<TokenStream> = sub_idents
            .iter()
            .map(|sid| quote! { #sid.as_value() })
            .collect();
        if let Some(iv) = inner_val {
            sub_vals.push(iv);
        }
        let subs_arr = crate::memo::emit_js_array_expr(&sub_vals);
        let mut entry_elems = Vec::with_capacity(2 + enc_vars.len());
        entry_elems.push(quote! { __mires_el.as_value() });
        entry_elems.push(subs_arr);
        for ev in &enc_vars {
            entry_elems.push(quote! { #ev });
        }
        let entry_arr = crate::memo::emit_js_array_expr(&entry_elems);
        let cached_fn = &sub_plan.cached_fn_ident;
        quote! {
            #(#encode_stmts)*
            #(#sub_inits)*
            #inner_init
            let __mires_el = #key_helper(#cached_fn(#(#call_args,)* #(#extra_call_args),*), key);
            cache.put_next(key, #entry_arr);
            __mires_el
        }
    } else {
        let key_helper = if flatten.fresh_html_tail {
            quote! { ::mires_react::__private::set_fresh_element_key }
        } else {
            quote! { ::mires_react::__private::clone_element_with_key }
        };
        let mut entry_elems = Vec::with_capacity(1 + enc_vars.len());
        entry_elems.push(quote! { __mires_el.as_value() });
        for ev in &enc_vars {
            entry_elems.push(quote! { #ev });
        }
        let entry_arr = crate::memo::emit_js_array_expr(&entry_elems);
        quote! {
            #(#encode_stmts)*
            let __mires_el = #key_helper(#fn_ident(#(#call_args),*), key);
            cache.put_next(key, #entry_arr);
            __mires_el
        }
    };

    quote! {
        #[cfg(debug_assertions)]
        {
            let _ = cache;
            Self::__mires_render_keyed(props, key)
        }
        #[cfg(not(debug_assertions))]
        {
            let __mires_prev = cache.get_prev(key);
            #(#check_stmts)*
            if #hit_cond {
                cache.touch_hit(key);
                return ::mires_react::__private::KeyedCache::entry_element(__mires_prev);
            }
            #render_and_store
        }
    }
}

fn emit_stateful_keyed_cached_body(
    props_ident: &Ident,
    leaf_deps: &[crate::memo::DepPlace],
) -> TokenStream {
    let owned_ident = Ident::new("__mires_owned", Span::mixed_site());
    let dep_count = leaf_deps.len();
    let check_vars: Vec<Ident> = (0..dep_count)
        .map(|i| format_ident!("__mires_c{i}", span = Span::mixed_site()))
        .collect();
    let enc_vars: Vec<Ident> = (0..dep_count)
        .map(|i| format_ident!("__mires_e{i}", span = Span::mixed_site()))
        .collect();

    let check_stmts: Vec<TokenStream> = leaf_deps
        .iter()
        .zip(&check_vars)
        .enumerate()
        .map(|(i, (place, cv))| {
            let slot = (1 + i) as u32;
            let place_expr = place.to_props_expr_tokens(&owned_ident);
            quote! {
                let #cv = ::mires_react::__private::memo_eq_probe(&#place_expr)
                    .check_entry(__mires_prev, #slot);
            }
        })
        .collect();

    let hit_cond = if check_vars.is_empty() {
        quote! { !__mires_prev.is_undefined() }
    } else {
        quote! { !__mires_prev.is_undefined() && #(!#check_vars.is_dirty())&&* }
    };

    let encode_stmts: Vec<TokenStream> = leaf_deps
        .iter()
        .enumerate()
        .map(|(i, place)| {
            let slot = (1 + i) as u32;
            let place_expr = place.to_props_expr_tokens(&owned_ident);
            let cv = &check_vars[i];
            let ev = &enc_vars[i];
            quote! {
                let #ev = ::mires_react::__private::memo_eq_probe(&#place_expr)
                    .encode_entry(__mires_prev, #slot, #cv);
            }
        })
        .collect();

    let mut entry_elems = Vec::with_capacity(1 + enc_vars.len());
    entry_elems.push(quote! { __mires_el.as_value() });
    for ev in &enc_vars {
        entry_elems.push(quote! { #ev });
    }
    let entry_arr = crate::memo::emit_js_array_expr(&entry_elems);

    quote! {
        #[allow(unexpected_cfgs, reason = "mires target cfg")]
        {
            #[cfg(not(mires))]
            {
                let _ = cache;
                Self::__mires_render_keyed(props, key)
            }
            #[cfg(mires)]
            {
                let #owned_ident: &#props_ident = ::core::borrow::Borrow::borrow(&props);
                let __mires_prev = cache.get_prev(key);
                #(#check_stmts)*
                if #hit_cond {
                    cache.touch_hit(key);
                    return ::mires_react::__private::KeyedCache::entry_element(__mires_prev);
                }
                #(#encode_stmts)*
                let __mires_el = Self::__mires_render_keyed(props, key);
                cache.put_next(key, #entry_arr);
                __mires_el
            }
        }
    }
}

fn emit_zero_param_render_bodies(
    fn_ident: &Ident,
    flatten: Option<&FlattenPlan>,
    enable_stateful_keyed_cache: bool,
) -> (TokenStream, TokenStream, TokenStream) {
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
                        Self::__mires_component(),
                        ::mires_react::__private::obj0(),
                    )
                }
                #[cfg(not(debug_assertions))]
                {
                    #fn_ident()
                }
            },
            quote! {
                #[cfg(debug_assertions)]
                {
                    ::mires_react::__private::jsx_component_keyed(
                        Self::__mires_component(),
                        ::mires_react::__private::obj0(),
                        key,
                    )
                }
                #[cfg(not(debug_assertions))]
                {
                    #key_helper(#fn_ident(), key)
                }
            },
            quote! {
                #[cfg(debug_assertions)]
                {
                    let _ = cache;
                    Self::__mires_render_keyed(_props, key)
                }
                #[cfg(not(debug_assertions))]
                {
                    let __mires_prev = cache.get_prev(key);
                    if !__mires_prev.is_undefined() {
                        cache.touch_hit(key);
                        return ::mires_react::__private::KeyedCache::entry_element(__mires_prev);
                    }
                    let __mires_el = #key_helper(#fn_ident(), key);
                    cache.put_next(key, ::mires_react::__private::arr1(__mires_el.as_value()));
                    __mires_el
                }
            },
        )
    } else {
        let cached_body = if enable_stateful_keyed_cache {
            quote! {
                #[allow(unexpected_cfgs, reason = "mires target cfg")]
                {
                    #[cfg(not(mires))]
                    {
                        let _ = cache;
                        Self::__mires_render_keyed(_props, key)
                    }
                    #[cfg(mires)]
                    {
                        let __mires_prev = cache.get_prev(key);
                        if !__mires_prev.is_undefined() {
                            cache.touch_hit(key);
                            return ::mires_react::__private::KeyedCache::entry_element(__mires_prev);
                        }
                        let __mires_el = Self::__mires_render_keyed(_props, key);
                        cache.put_next(key, ::mires_react::__private::arr1(__mires_el.as_value()));
                        __mires_el
                    }
                }
            }
        } else {
            quote! {
                let _ = cache;
                Self::__mires_render_keyed(_props, key)
            }
        };
        (
            quote! {
                ::mires_react::__private::jsx_component_unkeyed(
                    Self::__mires_component(),
                    ::mires_react::__private::obj0(),
                )
            },
            quote! {
                ::mires_react::__private::jsx_component_keyed(
                    Self::__mires_component(),
                    ::mires_react::__private::obj0(),
                    key,
                )
            },
            cached_body,
        )
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "zero-param component support codegen takes metadata and optimization plans"
)]
fn emit_zero_param_support(
    vis: &syn::Visibility,
    fn_ident: &Ident,
    fn_raw_name: &str,
    display_name: &str,
    refresh_suffix: &str,
    hook_sig: Option<&str>,
    cfg_attrs: &[&Attribute],
    flatten: Option<&FlattenPlan>,
    enable_stateful_keyed_cache: bool,
    ssr: Option<&SsrPlan>,
    dom_impl_methods: &TokenStream,
    standalone_fiber_anchor: bool,
) -> TokenStream {
    let builder_ident = format_ident!("__MiresBuilder_{fn_raw_name}");

    let raw_register = if let Some(ssr_plan) = ssr.filter(|s| s.register_root_ssr) {
        let ssr_fn_ident = &ssr_plan.ssr_fn_ident;
        quote! {{
            let __mires_ssr_func = ::mires_react::__private::mires::JsFn::<
                (::mires_react::__private::mires::JsValue,),
                ::mires_react::__private::mires::JsValue,
            >::new(|_raw: ::mires_react::__private::mires::JsValue| #ssr_fn_ident().as_value());
            ::mires_react::__private::register_component_with_ssr::<()>(
                __mires_func,
                __mires_ssr_func,
                #display_name,
                ::core::concat!(::core::module_path!(), #refresh_suffix),
            )
        }}
    } else {
        quote! {
            ::mires_react::__private::register_component::<()>(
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
        quote! { #ssr_fn_ident() }
    } else {
        quote! { ::mires_react::__private::ssr_bailout() }
    };

    let (render_unkeyed_body, render_keyed_body, render_keyed_cached_body) =
        emit_zero_param_render_bodies(fn_ident, flatten, enable_stateful_keyed_cache);

    let fiber_anchor = standalone_fiber_anchor.then(emit_ssa_memo_anchor_tokens);
    let many_methods = emit_component_many_render_methods(None);

    quote! {
        #(#cfg_attrs)*
        #[doc(hidden)]
        #[allow(
            non_camel_case_types,
            dead_code,
            reason = "generated React component props builder"
        )]
        #vis struct #builder_ident {}

        #(#cfg_attrs)*
        impl #builder_ident {
            #[doc(hidden)]
            #[inline]
            #[allow(dead_code, reason = "called by rsx! {...spread} macro expansion")]
            pub fn __mires_spread(self, _src: ()) -> Self {
                self
            }

            #[doc(hidden)]
            #[inline]
            #[allow(dead_code, reason = "called by rsx! macro expansion")]
            pub fn build(self) {}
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
            pub fn __mires_props_builder() -> #builder_ident {
                #builder_ident {}
            }

            #[doc(hidden)]
            #[cfg_attr(debug_assertions, inline(never))]
            #[cfg_attr(not(debug_assertions), inline)]
            #[allow(dead_code, reason = "called by rsx! macro expansion")]
            pub fn __mires_component() -> ::mires_react::__private::Component<()> {
                ::mires_react::__private::mires::js_once(|| {
                    let __mires_func = ::mires_react::__private::mires::JsFn::<
                        (::mires_react::__private::mires::JsValue,),
                        ::mires_react::__private::Element,
                    >::new(|_raw: ::mires_react::__private::mires::JsValue| {
                        #fiber_anchor
                        #fn_ident()
                    });
                    #register_call
                })
            }

            #[doc(hidden)]
            #[inline]
            #[allow(dead_code, reason = "called by rsx! macro expansion")]
            pub fn __mires_render_unkeyed(_props: ()) -> ::mires_react::__private::Element {
                #render_unkeyed_body
            }

            #[doc(hidden)]
            #[inline]
            #[allow(dead_code, reason = "called by rsx! macro expansion")]
            pub fn __mires_render_keyed(
                _props: (),
                key: ::mires_react::__private::mires::JsValue,
            ) -> ::mires_react::__private::Element {
                #render_keyed_body
            }

            #[doc(hidden)]
            #[inline]
            #[allow(dead_code, reason = "called by rsx! macro expansion inside ErrorBoundary/Suspense")]
            pub fn __mires_render_boundary_unkeyed(_props: ()) -> ::mires_react::__private::Element {
                ::mires_react::__private::jsx_component_unkeyed(
                    Self::__mires_component(),
                    ::mires_react::__private::obj0(),
                )
            }

            #[doc(hidden)]
            #[inline]
            #[allow(dead_code, reason = "called by rsx! macro expansion inside ErrorBoundary/Suspense")]
            pub fn __mires_render_boundary_keyed(
                _props: (),
                key: ::mires_react::__private::mires::JsValue,
            ) -> ::mires_react::__private::Element {
                ::mires_react::__private::jsx_component_keyed(
                    Self::__mires_component(),
                    ::mires_react::__private::obj0(),
                    key,
                )
            }

            #many_methods

            #[doc(hidden)]
            #[inline]
            #[allow(dead_code, reason = "called by keyed-list macro expansion")]
            pub fn __mires_render_keyed_cached(
                cache: &::mires_react::__private::ActiveKeyedList<'_>,
                key: ::mires_react::__private::mires::JsValue,
                _props: (),
            ) -> ::mires_react::__private::Element {
                #render_keyed_cached_body
            }

            #[doc(hidden)]
            #[inline]
            #[allow(dead_code, reason = "called by rsx! macro expansion")]
            pub fn __mires_render(
                _props: (),
                key: ::core::option::Option<::mires_react::__private::mires::JsValue>,
            ) -> ::mires_react::__private::Element {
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
            pub fn __mires_ssr_render(_props: ()) -> ::mires_react::__private::SsrHtml {
                #ssr_render_body
            }

            #dom_impl_methods
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "props component support codegen takes metadata and optimization plans"
)]
fn emit_props_support(
    vis: &syn::Visibility,
    fn_ident: &Ident,
    fn_raw_name: &str,
    display_name: &str,
    refresh_suffix: &str,
    hook_sig: Option<&str>,
    params: &[ComponentParam],
    cfg_attrs: &[&Attribute],
    flatten: Option<&FlattenPlan>,
    stateful_keyed_deps: Option<&[crate::memo::DepPlace]>,
    ssr: Option<&SsrPlan>,
    dom_impl_methods: &TokenStream,
    standalone_fiber_anchor: bool,
) -> TokenStream {
    let props_ident = format_ident!("__MiresProps_{fn_raw_name}");
    let builder_ident = format_ident!("__MiresBuilder_{fn_raw_name}");
    let missing_ident = format_ident!("__MiresMissing_{fn_raw_name}");
    let set_ident = format_ident!("__MiresSet_{fn_raw_name}");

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
                    #vis trait #trait_ident {
                        fn __mires_unwrap(self) -> #field_ty;
                    }

                    #(#cfg_attrs)*
                    impl #trait_ident for #set_ident<#field_ty> {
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

    let builder_generics = if has_required {
        quote! { <#(#req_type_params),*> }
    } else {
        quote! {}
    };

    let builder_fields = params.iter().enumerate().map(|(idx, p)| {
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
    });

    let init_builder_ty = if has_required {
        let missing_args = req_type_params.iter().map(|_| quote! { #missing_ident });
        quote! { #builder_ident<#(#missing_args),*> }
    } else {
        quote! { #builder_ident }
    };

    let init_builder_fields = params.iter().enumerate().map(|(idx, p)| {
        let id = &p.ident;
        if req_slots[idx].is_some() {
            quote! { #id: #missing_ident {} }
        } else {
            quote! { #id: ::core::option::Option::None }
        }
    });

    let required_setter_impls = emit_required_setters(
        &builder_ident,
        &set_ident,
        params,
        &req_slots,
        &req_type_params,
        cfg_attrs,
    );

    let optional_setter_impl = emit_optional_setters(
        &builder_ident,
        &props_ident,
        &set_ident,
        params,
        &req_slots,
        &req_type_params,
        cfg_attrs,
    );

    let build_impl = emit_build_impl(
        fn_raw_name,
        &builder_ident,
        &props_ident,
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
        &init_builder_ty,
        &init_builder_fields.collect::<Vec<_>>(),
        &param_idents,
        display_name,
        refresh_suffix,
        hook_sig,
        cfg_attrs,
        flatten,
        stateful_keyed_deps,
        ssr,
        dom_impl_methods,
        standalone_fiber_anchor,
    );

    quote! {
        #marker_structs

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

        #(#cfg_attrs)*
        #[doc(hidden)]
        #[allow(
            non_camel_case_types,
            non_snake_case,
            dead_code,
            reason = "generated React component props builder"
        )]
        #vis struct #builder_ident #builder_generics {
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

fn emit_props_register_call(
    props_ident: &Ident,
    param_idents: &[&Ident],
    display_name: &str,
    refresh_suffix: &str,
    hook_sig: Option<&str>,
    ssr: Option<&SsrPlan>,
) -> TokenStream {
    let raw_register = if let Some(ssr_plan) = ssr.filter(|s| s.register_root_ssr) {
        let ssr_fn_ident = &ssr_plan.ssr_fn_ident;
        quote! {{
            let __mires_ssr_func = ::mires_react::__private::mires::JsFn::<
                (::mires_react::__private::mires::JsValue,),
                ::mires_react::__private::mires::JsValue,
            >::new(|__mires_raw: ::mires_react::__private::mires::JsValue| {
                ::mires_react::__private::unpack_rust_props::<
                    __MiresP,
                    ::mires_react::__private::SsrHtml,
                >(__mires_raw, |__mires_p: &__MiresP| {
                    let __mires_owned: #props_ident =
                        ::core::convert::Into::into(::core::clone::Clone::clone(__mires_p));
                    #ssr_fn_ident(#(__mires_owned.#param_idents),*)
                })
                .as_value()
            });
            ::mires_react::__private::register_component_with_ssr::<__MiresP>(
                __mires_func,
                __mires_ssr_func,
                #display_name,
                ::core::concat!(::core::module_path!(), #refresh_suffix),
            )
        }}
    } else {
        quote! {
            ::mires_react::__private::register_component::<__MiresP>(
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
    init_builder_ty: &TokenStream,
    init_builder_fields: &[TokenStream],
    param_idents: &[&Ident],
    display_name: &str,
    refresh_suffix: &str,
    hook_sig: Option<&str>,
    cfg_attrs: &[&Attribute],
    flatten: Option<&FlattenPlan>,
    stateful_keyed_deps: Option<&[crate::memo::DepPlace]>,
    ssr: Option<&SsrPlan>,
    dom_impl_methods: &TokenStream,
    standalone_fiber_anchor: bool,
) -> TokenStream {
    let register_call = emit_props_register_call(
        props_ident,
        param_idents,
        display_name,
        refresh_suffix,
        hook_sig,
        ssr,
    );

    let ssr_render_body = if let Some(ssr_plan) = ssr {
        let ssr_fn_ident = &ssr_plan.ssr_fn_ident;
        quote! { #ssr_fn_ident(#(props.#param_idents),*) }
    } else {
        quote! {
            let _ = props;
            ::mires_react::__private::ssr_bailout()
        }
    };

    let (render_unkeyed_body, render_keyed_body, keyed_cached_signature) =
        emit_props_render_and_keyed_bodies(
            fn_ident,
            props_ident,
            param_idents,
            flatten,
            stateful_keyed_deps,
        );

    let fiber_anchor = standalone_fiber_anchor.then(emit_ssa_memo_anchor_tokens);
    let many_methods = emit_component_many_render_methods(Some(props_ident));

    quote! {
        #(#cfg_attrs)*
        impl #fn_ident {
            #[doc(hidden)]
            #[inline]
            #[allow(dead_code, reason = "called by rsx! macro expansion")]
            pub fn __mires_props_builder() -> #init_builder_ty {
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
            pub fn __mires_component<
                __MiresP: ::core::clone::Clone + ::core::convert::Into<#props_ident> + 'static,
            >() -> ::mires_react::__private::Component<__MiresP>
            {
                ::mires_react::__private::mires::js_once(|| {
                    let __mires_func = ::mires_react::__private::mires::JsFn::<
                        (::mires_react::__private::mires::JsValue,),
                        ::mires_react::__private::Element,
                    >::new(|__mires_raw: ::mires_react::__private::mires::JsValue| {
                        #fiber_anchor
                        ::mires_react::__private::unpack_rust_props::<
                            __MiresP,
                            ::mires_react::__private::Element,
                        >(__mires_raw, |__mires_p: &__MiresP| {
                            let __mires_owned: #props_ident =
                                ::core::convert::Into::into(::core::clone::Clone::clone(__mires_p));
                            #fn_ident(#(__mires_owned.#param_idents),*)
                        })
                    });
                    #register_call
                })
            }

            #[doc(hidden)]
            #[inline]
            #[allow(dead_code, reason = "called by rsx! macro expansion")]
            pub fn __mires_render_unkeyed<
                __MiresP: ::core::clone::Clone + ::core::convert::Into<#props_ident> + 'static,
            >(
                props: __MiresP,
            ) -> ::mires_react::__private::Element
            {
                #render_unkeyed_body
            }

            #[doc(hidden)]
            #[inline]
            #[allow(dead_code, reason = "called by rsx! macro expansion")]
            pub fn __mires_render_keyed<
                __MiresP: ::core::clone::Clone + ::core::convert::Into<#props_ident> + 'static,
            >(
                props: __MiresP,
                key: ::mires_react::__private::mires::JsValue,
            ) -> ::mires_react::__private::Element
            {
                #render_keyed_body
            }

            #[doc(hidden)]
            #[inline]
            #[allow(dead_code, reason = "called by rsx! macro expansion inside ErrorBoundary/Suspense")]
            pub fn __mires_render_boundary_unkeyed<
                __MiresP: ::core::clone::Clone + ::core::convert::Into<#props_ident> + 'static,
            >(
                props: __MiresP,
            ) -> ::mires_react::__private::Element
            {
                ::mires_react::__private::jsx_component_unkeyed(
                    Self::__mires_component::<__MiresP>(),
                    ::mires_react::__private::pack_rust_props(props),
                )
            }

            #[doc(hidden)]
            #[inline]
            #[allow(dead_code, reason = "called by rsx! macro expansion inside ErrorBoundary/Suspense")]
            pub fn __mires_render_boundary_keyed<
                __MiresP: ::core::clone::Clone + ::core::convert::Into<#props_ident> + 'static,
            >(
                props: __MiresP,
                key: ::mires_react::__private::mires::JsValue,
            ) -> ::mires_react::__private::Element
            {
                ::mires_react::__private::jsx_component_keyed(
                    Self::__mires_component::<__MiresP>(),
                    ::mires_react::__private::pack_rust_props(props),
                    key,
                )
            }

            #many_methods

            #[doc(hidden)]
            #[inline]
            #[allow(dead_code, reason = "called by keyed-list macro expansion")]
            #keyed_cached_signature

            #[doc(hidden)]
            #[inline]
            #[allow(dead_code, reason = "called by rsx! macro expansion")]
            pub fn __mires_render<
                __MiresP: ::core::clone::Clone + ::core::convert::Into<#props_ident> + 'static,
            >(
                props: __MiresP,
                key: ::core::option::Option<::mires_react::__private::mires::JsValue>,
            ) -> ::mires_react::__private::Element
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
            pub fn __mires_ssr_render(props: #props_ident) -> ::mires_react::__private::SsrHtml {
                #ssr_render_body
            }

            #dom_impl_methods
        }
    }
}

fn emit_props_render_and_keyed_bodies(
    fn_ident: &Ident,
    props_ident: &Ident,
    param_idents: &[&Ident],
    flatten: Option<&FlattenPlan>,
    stateful_keyed_deps: Option<&[crate::memo::DepPlace]>,
) -> (TokenStream, TokenStream, TokenStream) {
    let (render_unkeyed_body, render_keyed_body) = if let Some(flatten) = flatten {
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
                        Self::__mires_component::<__MiresP>(),
                        ::mires_react::__private::pack_rust_props(props),
                    )
                }
                #[cfg(not(debug_assertions))]
                {
                    let props: #props_ident = ::core::convert::Into::into(props);
                    #fn_ident(#(props.#param_idents),*)
                }
            },
            quote! {
                #[cfg(debug_assertions)]
                {
                    ::mires_react::__private::jsx_component_keyed(
                        Self::__mires_component::<__MiresP>(),
                        ::mires_react::__private::pack_rust_props(props),
                        key,
                    )
                }
                #[cfg(not(debug_assertions))]
                {
                    let props: #props_ident = ::core::convert::Into::into(props);
                    #key_helper(#fn_ident(#(props.#param_idents),*), key)
                }
            },
        )
    } else {
        (
            quote! {
                ::mires_react::__private::jsx_component_unkeyed(
                    Self::__mires_component::<__MiresP>(),
                    ::mires_react::__private::pack_rust_props(props),
                )
            },
            quote! {
                ::mires_react::__private::jsx_component_keyed(
                    Self::__mires_component::<__MiresP>(),
                    ::mires_react::__private::pack_rust_props(props),
                    key,
                )
            },
        )
    };

    let render_keyed_cached_body = emit_keyed_cached_body(fn_ident, param_idents, flatten);
    let keyed_cached_signature = if flatten.is_some() {
        quote! {
            pub fn __mires_render_keyed_cached(
                cache: &::mires_react::__private::ActiveKeyedList<'_>,
                key: ::mires_react::__private::mires::JsValue,
                props: #props_ident,
            ) -> ::mires_react::__private::Element
            {
                #render_keyed_cached_body
            }
        }
    } else if let Some(stateful_deps) = stateful_keyed_deps {
        let stateful_body = emit_stateful_keyed_cached_body(props_ident, stateful_deps);
        quote! {
            pub fn __mires_render_keyed_cached<
                __MiresP: ::core::clone::Clone
                    + ::core::convert::Into<#props_ident>
                    + ::core::borrow::Borrow<#props_ident>
                    + 'static,
            >(
                cache: &::mires_react::__private::ActiveKeyedList<'_>,
                key: ::mires_react::__private::mires::JsValue,
                props: __MiresP,
            ) -> ::mires_react::__private::Element
            {
                #stateful_body
            }
        }
    } else {
        quote! {
            pub fn __mires_render_keyed_cached<
                __MiresP: ::core::clone::Clone + ::core::convert::Into<#props_ident> + 'static,
            >(
                cache: &::mires_react::__private::ActiveKeyedList<'_>,
                key: ::mires_react::__private::mires::JsValue,
                props: __MiresP,
            ) -> ::mires_react::__private::Element
            {
                let _ = cache;
                Self::__mires_render_keyed(props, key)
            }
        }
    };

    (
        render_unkeyed_body,
        render_keyed_body,
        keyed_cached_signature,
    )
}

fn emit_component_many_render_methods(props_ident: Option<&Ident>) -> TokenStream {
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
    params: &[ComponentParam],
    req_slots: &[Option<usize>],
    req_type_params: &[Ident],
    cfg_attrs: &[&Attribute],
) -> TokenStream {
    if req_type_params.is_empty() {
        return quote! {};
    }
    let mut methods = Vec::new();
    for (idx, param) in params.iter().enumerate() {
        let Some(target_slot) = req_slots[idx] else {
            continue;
        };
        let field_ident = &param.ident;
        let field_ty = &param.ty;

        let next_ty_args: Vec<TokenStream> = req_type_params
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
            ) -> #builder_ident<#(#next_ty_args),*> {
                #builder_ident {
                    #(#assign_fields,)*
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
            ) -> #builder_ident<#(#next_ty_args),*> {
                let __mires_conv: #field_ty = ::core::convert::Into::into(__mires_value);
                self.#field_ident(__mires_conv)
            }
        });
    }
    quote! {
        #(#cfg_attrs)*
        impl<#(#req_type_params),*> #builder_ident<#(#req_type_params),*> {
            #(#methods)*
        }
    }
}

fn emit_optional_setters(
    builder_ident: &Ident,
    props_ident: &Ident,
    set_ident: &Ident,
    params: &[ComponentParam],
    req_slots: &[Option<usize>],
    req_type_params: &[Ident],
    cfg_attrs: &[&Attribute],
) -> TokenStream {
    let mut methods: Vec<TokenStream> = Vec::new();

    let complete_ty = if req_type_params.is_empty() {
        quote! { #builder_ident }
    } else {
        let set_args = params.iter().filter(|p| !p.is_optional()).map(|p| {
            let ty = &p.ty;
            quote! { #set_ident<#ty> }
        });
        quote! { #builder_ident<#(#set_args),*> }
    };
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
            __mires_src: impl ::core::convert::Into<#props_ident>,
        ) -> #complete_ty {
            let __mires_p: #props_ident = ::core::convert::Into::into(__mires_src);
            #builder_ident {
                #(#spread_fields,)*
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

    let generics = if req_type_params.is_empty() {
        quote! {}
    } else {
        quote! { <#(#req_type_params),*> }
    };

    quote! {
        #(#cfg_attrs)*
        impl #generics #builder_ident #generics {
            #(#methods)*
        }
    }
}

fn emit_build_impl(
    fn_raw_name: &str,
    builder_ident: &Ident,
    props_ident: &Ident,
    params: &[ComponentParam],
    req_slots: &[Option<usize>],
    req_type_params: &[Ident],
    cfg_attrs: &[&Attribute],
) -> TokenStream {
    let mut where_preds = Vec::new();
    let mut build_fields = Vec::with_capacity(params.len());

    for (idx, p) in params.iter().enumerate() {
        let id = &p.ident;
        if let Some(slot) = req_slots[idx] {
            let tp = &req_type_params[slot];
            let prop_raw = strip_raw_ident(id);
            let trait_ident = format_ident!("__MiresProp_{fn_raw_name}_{prop_raw}");
            where_preds.push(quote! { #tp: #trait_ident });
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

    let generics = if req_type_params.is_empty() {
        quote! {}
    } else {
        quote! { <#(#req_type_params),*> }
    };
    let where_clause = if where_preds.is_empty() {
        quote! {}
    } else {
        quote! { where #(#where_preds,)* }
    };

    quote! {
        #(#cfg_attrs)*
        impl #generics #builder_ident #generics {
            #[doc(hidden)]
            #[inline]
            #[allow(dead_code, reason = "called by rsx! macro expansion")]
            pub fn build(self) -> #props_ident
            #where_clause
            {
                #props_ident {
                    #(#build_fields,)*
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
    fn no_memo_opts_out_of_auto_memoization_and_rejects_invalid_forms() {
        // Pure internal hook-free components flatten in release builds (no internal `MemoCache`)
        // and use parent-owned `KeyedCache` + compiled direct-to-HTML SSR companions.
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
        assert!(!flattened.contains("MemoCache :: new"), "{flattened}");
        assert!(
            flattened.contains("__mires_render_keyed_cached"),
            "{flattened}"
        );
        assert!(flattened.contains("ActiveKeyedList"), "{flattened}");
        assert!(flattened.contains("set_fresh_element_key"), "{flattened}");
        assert!(flattened.contains("__mires_ssr_StatCard"), "{flattened}");
        assert!(flattened.contains("ssr_html_from_str"), "{flattened}");
        assert!(flattened.contains("SsrHtml"), "{flattened}");
        assert!(
            !flattened.contains("ssr_html_element"),
            "direct-tail SSR companion should return SsrHtml directly without Element wrapper:\n{flattened}"
        );

        // Exported prop components are NOT flattened and keep whole-component `MemoCache::new`.
        let exported_memo = expand_ok(
            "export",
            r#"pub fn StatCardExport(label: &'static str) -> Element {
                bump_counter("StatCardExport");
                rsx! { <span>{label}</span> }
            }"#,
        );
        assert!(
            exported_memo.contains("MemoCache :: new (2u32)"),
            "{exported_memo}"
        );
        assert!(
            exported_memo.contains("memo_eq_probe (& label)"),
            "{exported_memo}"
        );
        assert!(
            exported_memo.contains(
                "check_dep (__mires_c , :: mires_react :: __private :: DepSlot :: new (0u32))"
            ),
            "{exported_memo}"
        );
        assert!(
            exported_memo
                .contains("set_element (:: mires_react :: __private :: ValueSlot :: new (1u32)"),
            "{exported_memo}"
        );
        assert!(
            exported_memo
                .contains("get_element (:: mires_react :: __private :: ValueSlot :: new (1u32))"),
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
        let bump_pos = exported_memo
            .find(r#"bump_counter ("StatCardExport")"#)
            .unwrap();
        let dep_pos = exported_memo.find("memo_eq_probe (& label)").unwrap();
        let cache_pos = exported_memo.find("MemoCache :: new").unwrap();
        assert!(
            cache_pos < bump_pos && bump_pos < dep_pos,
            "{exported_memo}"
        );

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
            expand_err("no_memo = true", "pub fn A() -> Element { todo!() }")
                .contains("takes no value")
        );
        assert!(
            expand_err("no_memo, no_memo", "pub fn A() -> Element { todo!() }")
                .contains("duplicate `no_memo`")
        );
    }

    #[test]
    fn stateful_auto_memo_caches_stable_callbacks_reactive_scopes_and_static_rsx_while_preserving_refs(
    ) {
        let out = expand_ok(
            "export",
            r#"pub fn Dashboard() -> Element {
                let (items, _set_items) = use_state(|| vec![1_i32, 2, 3]);
                let (dark, set_dark) = use_state(|| false);
                let (selected, set_selected) = use_state(|| 0_i32);
                let render_count = use_ref(|| 0_u32);
                let renders = render_count.with_mut(|n| { *n += 1; *n });

                let on_pick = Callback::new(move |id: i32| {
                    set_selected.set(id);
                });

                let summary_el = {
                    let count = items.with(|v| v.len() as i32);
                    rsx! { <span>{format!("{count} items")}</span> }
                };

                let cls = if dark.get() { "dark" } else { "light" };
                rsx! {
                    <div class={cls}>
                        <h1>"Title"</h1>
                        <span data-testid="renders">{renders}</span>
                        <button on_click={move |_| set_dark.update(|d| !*d)}>"Theme"</button>
                        <p>{format!("{renders} renders")}</p>
                        {summary_el}
                    </div>
                }
            }"#,
        );

        // Unconditional `MemoCache::new` placed before hooks.
        let cache_pos = out.find("MemoCache :: new").expect("emits MemoCache::new");
        let hook_pos = out.find("use_state").expect("keeps use_state");
        assert!(
            cache_pos < hook_pos,
            "MemoCache::new must precede hooks:\n{out}"
        );

        // Stable Callback cached once on sentinel via inline `set_callback`/`get_callback`.
        assert!(
            out.contains("set_callback") && out.contains("get_callback"),
            "{out}"
        );

        // Pure reactive scope `summary_el` memoized via `memo_eval_probe`.
        assert!(out.contains("memo_eval_probe"), "{out}");
        assert!(out.contains("eval_slot"), "{out}");

        // Static `<h1>` and static `<button>` cached via sentinel.
        assert!(out.contains("is_sentinel"), "{out}");
        assert!(out.contains("set_element"), "{out}");
        assert!(out.contains("get_element"), "{out}");

        // `render_count.with_mut` must remain unconditional (NOT inside `memo_eval_probe`), and
        // `{format!("{renders} renders")}` must NOT be sentinel-cached as static!
        let with_mut_pos = out.find("render_count . with_mut").unwrap();
        let eval_pos = out.find("memo_eval_probe").unwrap();
        assert!(with_mut_pos < eval_pos, "{out}");
        assert!(
            !out.contains(r#"is_sentinel (4u32) { let __mires_el = :: mires_react :: __private :: jsx_tag_unkeyed ("p""#),
            "impure `renders` format capture must never be static-cached:\n{out}"
        );
    }

    #[test]
    fn custom_struct_prop_component_flattens_with_leaf_field_keyed_cache_and_fused_ssr() {
        let out = expand_ok(
            "",
            r#"fn DataRow(row: AnalyticsRow, selected: bool, on_select: Callback<i32>) -> Element {
                let row_id = row.id;
                let cls = if selected { "sel" } else { "row" };
                rsx! {
                    <tr class={cls}>
                        <td>{row.title}</td>
                        <td>{row.region}</td>
                        <td>
                            <button on_click={move |_| on_select.emit(row_id)}>"Select"</button>
                        </td>
                    </tr>
                }
            }"#,
        );
        // Must NOT probe `&props.row` whole; MUST probe every accessed field leaf inside KeyedCache!
        assert!(!out.contains("memo_eq_probe (& props . row)"), "{out}");
        assert!(out.contains("memo_eq_probe (& props . row . id)"), "{out}");
        assert!(
            out.contains("memo_eq_probe (& props . row . title)"),
            "{out}"
        );
        assert!(
            out.contains("memo_eq_probe (& props . row . region)"),
            "{out}"
        );
        assert!(out.contains("memo_eq_probe (& props . selected)"), "{out}");
        assert!(out.contains("memo_eq_probe (& props . on_select)"), "{out}");
        assert!(out.contains("cache . touch_hit (key)"), "{out}");
        assert!(out.contains("entry_inner_cache"), "{out}");
        assert!(!out.contains("MemoCache :: new"), "{out}");
        // Compiled SSR companion fuses static tags and omits `on_click` closures completely.
        assert!(out.contains("__mires_ssr_DataRow"), "{out}");
        assert!(
            out.contains(r#""</td><td><button>Select</button></td></tr>""#),
            "expected pre-fused trailing HTML literal in SSR companion:\n{out}"
        );
    }

    #[test]
    fn nested_flattened_keyed_list_and_context_provider_memo_and_static_hoist() {
        let row_out = expand_ok(
            "",
            r#"fn SheetRow(row: SheetRowData, active_cell: i32, on_focus: Callback<i32>) -> Element {
                let row_index = row.row_index;
                let cells: Vec<Element> = row.vals.iter().enumerate().map(|(c, &val)| {
                    rsx! { <SheetCell key={c as i32} value={val} active={row_index == active_cell} on_focus={on_focus.clone()} /> }
                }).collect();
                rsx! { <tr class="sheet-row">{cells}</tr> }
            }"#,
        );
        assert!(row_out.contains("fn __mires_cached_SheetRow"), "{row_out}");
        assert!(row_out.contains("entry_child_cache"), "{row_out}");
        assert!(
            row_out.contains("SheetCell :: __mires_render_keyed_cached"),
            "{row_out}"
        );
        assert!(
            row_out.contains("memo_eq_probe (& props . row . vals)"),
            "{row_out}"
        );
        assert!(row_out.contains("cache . touch_hit (key)"), "{row_out}");
        assert!(row_out.contains("entry_inner_cache"), "{row_out}");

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
        // Zero-capture `<h1>"Checkout"</h1>` hoists to module-level `js_once`.
        assert!(
            ctx_out
                .contains(r#"js_once (| | :: mires_react :: __private :: jsx_tag_unkeyed ("h1""#),
            "{ctx_out}"
        );
        // Context provider value is memoized on `use_eur` via `__mires_encode_provider_val` + `__mires_provider_boxed`.
        assert!(ctx_out.contains("__mires_provider_boxed"), "{ctx_out}");
        assert!(
            ctx_out.contains("__mires_encode_provider_val (currency)"),
            "{ctx_out}"
        );
        // SSR companion rewrites `ctx.provider(...)` into `ssr_with_context`.
        assert!(ctx_out.contains("ssr_with_context"), "{ctx_out}");
        assert!(ctx_out.contains("register_component_with_ssr"), "{ctx_out}");
    }

    #[test]
    fn early_return_in_component_bails_out_conservatively() {
        let out = expand_ok(
            "",
            r#"fn Guarded(show: bool) -> Element {
                if !show {
                    return rsx! { <span /> };
                }
                rsx! { <div>"ok"</div> }
            }"#,
        );
        assert!(!out.contains("MemoCache"), "{out}");

        // Hook AFTER an early return MUST bail out of auto-memoization.
        let hook_after = expand_ok(
            "",
            r#"fn HookAfterReturn(ready: bool, label: String) -> Element {
                if !ready {
                    return rsx! { <span /> };
                }
                let (n, _set_n) = use_state(|| 0_i32);
                rsx! { <div><span>{label}</span><span>{n.get()}</span></div> }
            }"#,
        );
        assert!(!hook_after.contains("MemoCache"), "{hook_after}");

        // Hooks BEFORE an early return allow Transforms 2 & 3 on post-return code.
        let hook_before = expand_ok(
            "",
            r#"fn HookBeforeReturn(items: Vec<RowData>) -> Element {
                let (sel, _set_sel) = use_state(|| 0_i32);
                let (other, _set_other) = use_state(|| 0_i32);
                if items.is_empty() {
                    return rsx! { <p>"empty"</p> };
                }
                let rows: Vec<Element> = items
                    .iter()
                    .map(|it| rsx! { <Row key={it.id} item={it.clone()} selected={it.id == sel.get()} /> })
                    .collect();
                rsx! { <div><span>{other.get()}</span><ul>{rows}</ul></div> }
            }"#,
        );
        assert!(hook_before.contains("MemoCache :: new"), "{hook_before}");
        assert!(
            hook_before.contains("KeyedCache :: from_slot"),
            "{hook_before}"
        );
        let cache_pos = hook_before.find("MemoCache :: new").unwrap();
        let hook_pos = hook_before.find("use_state").unwrap();
        let ret_pos = hook_before.find("if items . is_empty ()").unwrap();
        assert!(cache_pos < hook_pos && hook_pos < ret_pos, "{hook_before}");
    }

    #[test]
    fn memo_overhaul_composes_transforms_preserves_fusion_boundaries_and_tracks_producers() {
        // 1. Prop-only exported component composes Transforms 2 & 3 inside Transform 1 on one cache,
        //    supports tuple destructuring with producer-slot O(1) `get_slot_raw`, and sinks
        //    single-use expensive export props into dirty branches on `#[cfg(mires)]`.
        let analytics = expand_ok(
            "export",
            r#"pub fn Analytics(
                data: Vec<Record>,
                subtitle: String,
                descending: bool,
                unrelated: i32,
            ) -> Element {
                let (groups, months) = aggregate(&data);
                let ordered = ranked(&groups, descending);
                rsx! {
                    <div>
                        <p>{subtitle.clone()}</p>
                        <span>{unrelated}</span>
                        <span>{subtitle}</span>
                        <span>{months.len()}</span>
                        <span>{ordered.len()}</span>
                    </div>
                }
            }"#,
        );
        assert!(analytics.contains("get_slot_raw"), "{analytics}");
        assert!(
            analytics.contains("RawExportProps < AnalyticsProps >"),
            "{analytics}"
        );
        assert!(analytics.contains("export_decode_prop"), "{analytics}");
        assert!(analytics.contains("export_decode_probe"), "{analytics}");
        assert!(analytics.contains("decode_cached"), "{analytics}");
        // `groups` and `ordered` must NOT be fused because `deps(groups) ⊂ deps(ordered)`.
        assert!(
            analytics.matches("memo_eval_probe").count() >= 4,
            "expected separate memo_eval_probe scopes for `(groups, months)` and `ordered` in both bodies:\n{analytics}"
        );

        // 2. Reactive `Callback::new` is cached via `set_callback`/`get_callback` and NOT fused into `rows`.
        let cb_not_fused = expand_ok(
            "export",
            r#"pub fn ItemCallbacks(items: Vec<Row>) -> Element {
                let (step, set_step) = use_state(|| 1_i32);
                let (other, _set_other) = use_state(|| 0_i32);
                let on_bump = Callback::new(move |id: i32| set_step.update(move |s| s + id));
                let rows: Vec<Element> = items
                    .iter()
                    .map(|it| rsx! { <RowItem key={it.id} label={it.label.clone()} on_click={on_bump} /> })
                    .collect();
                rsx! { <div><span>{step.get()}</span><span>{other.get()}</span>{rows}</div> }
            }"#,
        );
        assert!(
            cb_not_fused.contains("set_callback") && cb_not_fused.contains("get_callback"),
            "{cb_not_fused}"
        );
        assert!(
            cb_not_fused.contains("KeyedCache :: from_slot"),
            "{cb_not_fused}"
        );

        // 3. `state.with(|b| rank(&b.items, b.desk))` checks projected fields inside `.with`.
        let struct_state = expand_ok(
            "export",
            r#"pub fn Board() -> Element {
                let (board, _set_board) = use_state(init_board);
                let ranked = board.with(|b| rank(&b.items, b.desk));
                rsx! { <div>{ranked.len()}</div> }
            }"#,
        );
        assert!(
            struct_state.contains("memo_eq_probe (& b . items)"),
            "{struct_state}"
        );
        assert!(
            struct_state.contains("memo_eq_probe (& b . desk)"),
            "{struct_state}"
        );

        // 4. Branch-scoped `if` memoization + 0-dep local sentinel caching.
        let branches = expand_ok(
            "export",
            r#"pub fn PanelView(open: bool, current: i32) -> Element {
                let static_list: Vec<i32> = (0..10).collect();
                let detail = if open {
                    rsx! { <Detail current={current} /> }
                } else {
                    rsx! { <p>"collapsed"</p> }
                };
                rsx! { <div><span>{static_list.len()}</span>{detail}</div> }
            }"#,
        );
        assert!(branches.contains("is_sentinel"), "{branches}");
        assert!(branches.contains("js_once"), "{branches}");

        // 5. Struct destructuring extracts leaf deps cleanly in flattened `KeyedCache`.
        let destructured = expand_ok(
            "",
            r#"fn StructRow(item: Item, selected: bool) -> Element {
                let Item { id, label, score } = item;
                rsx! { <li data-id={id} data-sel={selected}><span>{label}</span><span>{score}</span></li> }
            }"#,
        );
        assert!(
            !destructured.contains("memo_eq_probe (& props . item)"),
            "{destructured}"
        );
        assert!(
            destructured.contains("memo_eq_probe (& props . item . id)"),
            "{destructured}"
        );
        assert!(
            destructured.contains("memo_eq_probe (& props . item . label)"),
            "{destructured}"
        );
        assert!(
            destructured.contains("memo_eq_probe (& props . item . score)"),
            "{destructured}"
        );
    }

    #[test]
    fn keyed_cache_covers_wide_rows_stateful_components_for_push_inline_helper_and_children() {
        // 1. >16 prop flattened row builds entry via `JsArray::new()` (no 16-slot cliff).
        let wide = expand_ok(
            "",
            r#"fn WideRow(
                p0: i32, p1: i32, p2: i32, p3: i32, p4: i32, p5: i32, p6: i32, p7: i32,
                p8: i32, p9: i32, p10: i32, p11: i32, p12: i32, p13: i32, p14: i32, p15: i32,
                p16: i32,
            ) -> Element {
                rsx! { <tr><td>{p0 + p1 + p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9 + p10 + p11 + p12 + p13 + p14 + p15 + p16}</td></tr> }
            }"#,
        );
        assert!(
            wide.contains(
                "JsArray :: < :: mires_react :: __private :: mires :: JsValue > :: new ()"
            ),
            "{wide}"
        );
        assert!(wide.contains("cache . touch_hit (key)"), "{wide}");

        // 2. Non-flattened stateful component gets a real `KeyedCache` with deferred `Clone` bound.
        let stateful = expand_ok(
            "",
            r#"fn ToggleRow(id: i32, label: String, selected: bool) -> Element {
                let (open, set_open) = use_state(|| false);
                rsx! { <li data-id={id} data-sel={selected} on_click={move |_| set_open.update(|v| !*v)}>{label}{open.get()}</li> }
            }"#,
        );
        assert!(stateful.contains("cache . touch_hit (key)"), "{stateful}");
        assert!(
            stateful.contains(":: core :: borrow :: Borrow < __MiresProps_ToggleRow >"),
            "{stateful}"
        );

        // 3. Universal KeyedCache patterns: `for` in `rsx!`, imperative `push`, inline HTML + handler,
        //    plain helper fn returning `Element`, and keyed component with inline children.
        let patterns = expand_ok(
            "export",
            r#"pub fn ListPatterns(items: Vec<Item>) -> Element {
                let (sel, set_sel) = use_state(|| 0_i32);
                let current = sel.get();

                let mut pushed: Vec<Element> = Vec::new();
                for item in &items {
                    pushed.push(rsx! { <Row key={item.id} label={item.label.clone()} active={item.id == current} /> });
                }

                let inline_html: Vec<Element> = items
                    .iter()
                    .map(|item| {
                        let id = item.id;
                        let cls = if id == current { "on" } else { "off" };
                        rsx! { <li key={id} class={cls} on_click={move |_| set_sel.set(id)}>{item.label.clone()}</li> }
                    })
                    .collect();

                let helper_rows: Vec<Element> = items.iter().map(|item| render_row(item, current)).collect();

                let card_rows: Vec<Element> = items
                    .iter()
                    .map(|item| rsx! { <Card key={item.id} title={item.label.clone()}><span>{item.score}</span></Card> })
                    .collect();

                rsx! {
                    <div>
                        <ul>
                            for item in &items {
                                <Row key={item.id} label={item.label.clone()} active={item.id == current} />
                            }
                        </ul>
                        <ul>{pushed}</ul>
                        <ul>{inline_html}</ul>
                        <ul>{helper_rows}</ul>
                        <ul>{card_rows}</ul>
                    </div>
                }
            }"#,
        );
        assert!(
            patterns.matches("KeyedCache :: from_slot").count() >= 6,
            "expected KeyedCache::from_slot for for-loop, push-loop, inline HTML, helper fn, component, and children companion:\n{patterns}"
        );
        assert!(patterns.contains("__mires_kc_ch"), "{patterns}");
        assert!(patterns.contains("__mires_kidx"), "{patterns}");
        assert!(patterns.contains("touch_hit"), "{patterns}");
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
            expand_err("", "fn A<T>(x: T) -> Element { todo!() }").contains("generic parameters")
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
    fn ssa_memo_mode_emits_c0_anchor_without_syntactic_memo_or_dom_island() {
        let export_zero = expand_component_with_ssa_memo(
            quote! { export },
            quote! {
                pub fn App() -> Element {
                    let count = use_state(|| 0i32);
                    rsx! { <div>{count.get()}</div> }
                }
            },
            true,
        )
        .expect("zero-param export expands")
        .to_string();
        assert!(
            export_zero.contains("MemoCache :: new (0_u32)"),
            "0-param export must emit c(0) anchor:\n{export_zero}"
        );
        assert!(
            !export_zero.contains("memo_eq_probe") && !export_zero.contains("dom_island_available"),
            "ssa_memo mode must skip syntactic memo & dom_island:\n{export_zero}"
        );
        assert!(
            export_zero.contains("option_env ! (\"MIRES_REACT_SSA_MEMO\")"),
            "must track MIRES_REACT_SSA_MEMO for Cargo depfile invalidation:\n{export_zero}"
        );

        let export_props = expand_component_with_ssa_memo(
            quote! { export },
            quote! {
                pub fn Parent(items: Vec<i32>, selected: u32) -> Element {
                    rsx! { <div>{selected}</div> }
                }
            },
            true,
        )
        .expect("props export expands")
        .to_string();
        let wrapper_start = export_props
            .find("fn __mires_export_Parent")
            .expect("emits export wrapper");
        let wrapper_tail = &export_props[wrapper_start..];
        let prop_get_pos = wrapper_tail
            .rfind("js_prop_get")
            .expect("extracts raw JS props");
        let c0_pos = wrapper_tail
            .find("MemoCache :: new (0_u32)")
            .expect("emits c(0) anchor in export wrapper");
        let decode_pos = wrapper_tail
            .find("export_decode_prop")
            .expect("decodes props inside export wrapper");
        assert!(
            prop_get_pos < c0_pos && c0_pos < decode_pos,
            "c(0) must sit between raw js_prop_get and export_decode_prop:\n{wrapper_tail}"
        );
        assert!(
            !export_props.contains("dom_island_available"),
            "ssa_memo mode must skip macro dom_island on props export:\n{export_props}"
        );

        let flat_row = expand_component_with_ssa_memo(
            quote! {},
            quote! {
                fn Row(label: String) -> Element {
                    rsx! { <li>{label}</li> }
                }
            },
            true,
        )
        .expect("flattened row expands")
        .to_string();
        let fn_end = flat_row
            .find("const _ :")
            .expect("support tokens follow fn Row");
        assert!(
            !flat_row[..fn_end].contains("MemoCache :: new"),
            "flattened stateless component fn must not emit c(0):\n{flat_row}"
        );
        assert!(
            flat_row[fn_end..].contains("MemoCache :: new (0_u32)"),
            "flattened component standalone __mires_component closure must emit c(0):\n{flat_row}"
        );

        let no_memo = expand_component_with_ssa_memo(
            quote! { export, no_memo },
            quote! {
                pub fn Plain() -> Element {
                    rsx! { <div /> }
                }
            },
            true,
        )
        .expect("no_memo export expands")
        .to_string();
        assert!(
            !no_memo.contains("MemoCache :: new"),
            "no_memo component must not emit c(0):\n{no_memo}"
        );
    }
}
