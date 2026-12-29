//! Implementation of the `#[component]` procedural attribute macro for `mires-react`.

pub(crate) mod analyze;
mod emit;
mod export;
mod parse;
mod props;
#[cfg(test)]
mod tests;

use proc_macro2::TokenStream;
use quote::{format_ident, quote};
#[cfg(feature = "ssr")]
use syn::Type;
use syn::{Attribute, ItemFn};

use crate::props_common::{strip_raw_ident, ParsedGenerics};

use self::analyze::{
    block_has_hook, build_flatten_plan, collect_hook_signature_hash, contains_early_return,
    is_diverging_tail,
};
#[cfg(feature = "ssr")]
use self::emit::SsrPlan;
use self::emit::{
    emit_no_memo_marker_tokens, emit_props_support, emit_ssa_memo_anchor_tokens,
    emit_zero_param_support, ComponentEmitCtx,
};
use self::export::{
    build_js_export_attr, emit_export_props_wrapper, emit_zero_param_export_body, ExportWrapperCtx,
};
use self::parse::{extract_params, validate_signature, ComponentAttr};

/// Expands `#[component(...)]` on a React component function.
pub(crate) fn expand_component(attr: TokenStream, item: TokenStream) -> syn::Result<TokenStream> {
    let parsed_attr: ComponentAttr = syn::parse2(attr)?;
    let mut item_fn: ItemFn = syn::parse2(item)?;

    validate_signature(&item_fn, &parsed_attr)?;
    let generics = ParsedGenerics::from_syn(
        &item_fn.sig.generics,
        "`#[component]` does not support lifetime parameters; use owned types or `'static` references",
    )?;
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

        let has_declared_params = params.iter().any(|p| !p.is_rest());
        let has_rest = params.iter().any(|p| p.is_rest());
        #[cfg(feature = "ssr")]
        let (ssr_plan, ssr_companion) = {
            let param_tys: Vec<&Type> = params.iter().map(|p| p.value_type()).collect();
            if crate::ssr::is_ssr_eligible(&orig_fn) {
                let ssr_fn_ident = format_ident!("__mires_ssr_{fn_raw_name}");
                let register_root_ssr =
                    !has_rest && crate::ssr::can_register_root_ssr(&orig_fn, &param_tys);
                let companion =
                    crate::ssr::generate_ssr_companion(&orig_fn, &ssr_fn_ident, &cfg_attrs);
                (
                    Some(SsrPlan {
                        register_root_ssr,
                        ssr_fn_ident,
                    }),
                    companion,
                )
            } else {
                (None, quote! {})
            }
        };
        #[cfg(not(feature = "ssr"))]
        let ssr_companion = quote! {};

        // Exclude RestProps components from flattening so debug and release builds produce the
        // same React component element under Radix `asChild` / `React.cloneElement` and never
        // attach cloned props to an outer wrapper element instead of where `{...rest}` is spread.
        let can_flatten = !parsed_attr.is_exported()
            && !parsed_attr.no_memo
            && !parsed_attr.explicit_react()
            && !has_rest
            && !orig_fn.block.stmts.is_empty()
            && !block_has_hook(&orig_fn.block)
            && !contains_early_return(&orig_fn.block)
            && !is_diverging_tail(&orig_fn.block.stmts);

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
        let emit_ctx = ComponentEmitCtx {
            vis,
            fn_ident,
            fn_raw_name: &fn_raw_name,
            display_name: &display_name,
            refresh_suffix: &refresh_suffix,
            hook_sig: hook_sig.as_deref(),
            generics: &generics,
            cfg_attrs: &cfg_attrs,
            flatten: flatten_plan.as_ref(),
            #[cfg(feature = "ssr")]
            ssr: ssr_plan.as_ref(),
            standalone_fiber_anchor: !parsed_attr.no_memo && is_flattened,
            no_memo: parsed_attr.no_memo,
            force_react: parsed_attr.explicit_react(),
            export_props_ident: (parsed_attr.is_exported() && has_declared_params)
                .then(|| format_ident!("{display_name}Props")),
        };
        let main_support = if params.is_empty() {
            emit_zero_param_support(&emit_ctx)
        } else {
            emit_props_support(&emit_ctx, &params)
        };
        support_tokens = quote! {
            #ssr_companion
            #main_support
            #export_wrapper
        };
    }

    if parsed_attr.no_memo {
        let marker_tokens = emit_no_memo_marker_tokens();
        let marker_stmt: syn::Stmt = syn::parse_quote! { #marker_tokens };
        item_fn.block.stmts.insert(0, marker_stmt);
    } else if parsed_attr.is_exported() && params.is_empty() {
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
    } else if !is_flattened {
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
