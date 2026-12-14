//! Direct-DOM Island compiler for `#[component]` and `rsx!`.
//!
//! For every `#[component]` (and `extern_components!`), emits the 4-method Direct-DOM protocol on
//! `impl <Name>`:
//! - `__mires_dom_supported() -> bool` (compile-time constant-folded eligibility proof)
//! - `__mires_dom_mount(props) -> DomCtrl`
//! - `__mires_dom_patch(ctrl, props)`
//! - `__mires_dom_unmount(ctrl)`
//!
//! Eligible components compile into pre-baked `<template>` / direct-DOM creation, minimal
//! `firstChild`/`nextSibling` node extraction, `DomCtrl` + `MemoCache` fine-grained dep-gated
//! patching, `DomKeyedList` O(1)-gated keyed reconciliation (supporting `.map().collect()`,
//! imperative/guarded `Vec::push` loops, inline `rsx!` `for` loops, and nested lists), and
//! raw-JS-prop decode sinking for `#[component(export)]` root islands. Any ineligible construct
//! fails closed to Milestone B React VDOM with zero compile regressions.

use std::collections::{BTreeMap, BTreeSet};

use proc_macro2::{Span, TokenStream};
use quote::{format_ident, quote};
use syn::{
    Attribute, Block, Expr, ExprForLoop, ExprIf, ExprLit, Ident, ItemFn, Lit, Pat, Path, Stmt, Type,
};

use crate::memo::{
    self, BindingEnv, BindingState, DepCheckBundle, DepPlace, ExportMemoParam, FnParam,
    PlaceCollector, SlotAlloc,
};
use crate::rsx::{
    self, AttrValue, ComponentAttr, ComponentElement, HtmlAttr, HtmlElement, KeyValue,
    ReactEventKind, RsxChild, RsxElse, RsxIf, RsxNode,
};
use crate::ssr;

// ---------------------------------------------------------------------------------------------
// Public Interface
// ---------------------------------------------------------------------------------------------

pub(crate) struct DomParam<'a> {
    pub(crate) ident: &'a Ident,
    pub(crate) ty: &'a Type,
    pub(crate) is_mut: bool,
}

pub(crate) struct DomComponentInput<'a> {
    pub(crate) orig_fn: &'a ItemFn,
    pub(crate) fn_raw_name: &'a str,
    pub(crate) no_memo: bool,
    pub(crate) is_exported: bool,
    pub(crate) props_ident: Option<&'a Ident>,
    pub(crate) params: &'a [DomParam<'a>],
    pub(crate) export_params: &'a [ExportMemoParam<'a>],
    pub(crate) cfg_attrs: &'a [&'a Attribute],
}

pub(crate) struct DomComponentPlan {
    pub(crate) companions: TokenStream,
    pub(crate) impl_methods: TokenStream,
    pub(crate) root_island_fn: Option<Ident>,
    pub(crate) root_supported_fn: Ident,
}

/// Generates the Direct-DOM protocol methods and (when eligible) Direct-DOM companion functions
/// for a `#[component]`.
pub(crate) fn plan_dom_component(input: &DomComponentInput<'_>) -> DomComponentPlan {
    let props_ty = match input.props_ident {
        Some(id) => quote! { #id },
        None => quote! { () },
    };
    let supported_ident = Ident::new("__mires_dom_supported", Span::call_site());

    let Some(analyzed) = analyze_dom_component(input) else {
        return DomComponentPlan {
            companions: quote! {},
            impl_methods: emit_ineligible_dom_methods(&props_ty),
            root_island_fn: None,
            root_supported_fn: supported_ident,
        };
    };

    let needs_separate_root_supported =
        input.is_exported && analyzed.state_count > 0 && input.props_ident.is_some();
    let root_supported_fn = if needs_separate_root_supported {
        Ident::new("__mires_dom_root_supported", Span::call_site())
    } else {
        supported_ident
    };

    let supported_methods = emit_supported_methods(input, &analyzed, needs_separate_root_supported);
    let child_codegen = emit_child_dom_codegen(input, &analyzed);
    let (root_companions, root_island_fn) = if input.is_exported {
        emit_root_island_codegen(input, &analyzed)
    } else {
        (quote! {}, None)
    };

    let child_companions = child_codegen.companions;
    let child_impl_methods = child_codegen.impl_methods;

    DomComponentPlan {
        companions: quote! {
            #child_companions
            #root_companions
        },
        impl_methods: quote! {
            #supported_methods
            #child_impl_methods
        },
        root_island_fn,
        root_supported_fn,
    }
}

/// Emits fail-closed Direct-DOM protocol stub methods for `extern_components!`.
pub(crate) fn emit_extern_dom_stub_methods() -> TokenStream {
    let props_ty = quote! { (::mires_react::__private::mires::JsObject, bool) };
    emit_ineligible_dom_methods(&props_ty)
}

fn emit_ineligible_dom_methods(props_ty: &TokenStream) -> TokenStream {
    quote! {
        #[doc(hidden)]
        #[inline(always)]
        #[allow(dead_code, reason = "Direct-DOM eligibility protocol")]
        pub fn __mires_dom_supported() -> bool {
            false
        }

        #[doc(hidden)]
        #[inline]
        #[allow(
            dead_code,
            unreachable_code,
            reason = "Direct-DOM mount stub for ineligible component"
        )]
        pub fn __mires_dom_mount(_props: #props_ty) -> ::mires_react::__private::DomCtrl {
            ::core::unreachable!("Direct-DOM called on ineligible component")
        }

        #[doc(hidden)]
        #[inline]
        #[allow(
            dead_code,
            unreachable_code,
            reason = "Direct-DOM patch stub for ineligible component"
        )]
        pub fn __mires_dom_patch(_ctrl: ::mires_react::__private::DomCtrl, _props: #props_ty) {
            ::core::unreachable!("Direct-DOM called on ineligible component")
        }

        #[doc(hidden)]
        #[inline]
        #[allow(
            dead_code,
            unreachable_code,
            reason = "Direct-DOM unmount stub for ineligible component"
        )]
        pub fn __mires_dom_unmount(_ctrl: ::mires_react::__private::DomCtrl) {
            ::core::unreachable!("Direct-DOM called on ineligible component")
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Analyzed IR Types
// ---------------------------------------------------------------------------------------------

struct AnalyzedComponent {
    stmts: Vec<DomStmt>,
    top_lists: Vec<KeyedListSpec>,
    state_count: u32,
    has_render_side_effect: bool,
    root: DomHtmlEl,
    child_components: Vec<Path>,
    has_any_dyn_text: bool,
}

enum DomStmt {
    UseState(Box<UseStateStmt>),
    Plain { orig_idx: usize, stmt: Box<Stmt> },
    KeyedList(usize),
}

struct UseStateStmt {
    state_slot: u32,
    pat: Pat,
    init_expr: Expr,
    orig_stmt: Stmt,
}

struct WithWrapper {
    recv: Expr,
    borrow_pat: Pat,
    setup_stmts: Vec<Stmt>,
}

struct KeyedListSpec {
    sunk_stmts: Vec<Stmt>,
    with_wrapper: Option<WithWrapper>,
    pat: Pat,
    iter_expr: Expr,
    guard_cond: Option<Expr>,
    item: KeyedItemSpec,
}

enum KeyedItemSpec {
    Component(Box<KeyedCompItem>),
    Html(Box<KeyedHtmlItem>),
}

struct KeyedCompItem {
    setup_stmts: Vec<Stmt>,
    key: KeyValue,
    comp: ComponentElement,
}

struct KeyedHtmlItem {
    setup_stmts: Vec<Stmt>,
    key: KeyValue,
    root: DomHtmlEl,
}

struct DomHtmlEl {
    tag: String,
    is_svg: bool,
    static_attrs: Vec<StaticAttr>,
    dyn_attrs: Vec<DynAttr>,
    events: Vec<DomEvent>,
    children: Vec<DomChild>,
}

enum StaticAttr {
    Class(String),
    Title(String),
    BoolAttr(String, bool),
    DataAriaAttr(String, String),
    Attr(String, String),
}

enum DynAttr {
    Class(Expr),
    Title(Expr),
    InputValue(AttrValue),
    InputChecked(AttrValue),
    DefaultValue(AttrValue),
    DefaultChecked(AttrValue),
    Style(AttrValue),
    BoolAttr(String, Expr),
    DataAriaAttr(String, Expr),
    Attr(String, AttrValue),
}

struct DomEvent {
    js_name: String,
    event_kind: ReactEventKind,
    handler: Expr,
}

struct DomIfSpec {
    branches: Vec<DomIfBranch>,
}

struct DomIfBranch {
    cond: Option<Expr>,
    children: Vec<DomChild>,
}

enum DomChild {
    Element(DomHtmlEl),
    StaticText(String),
    DynText(Expr),
    StaticComponent(ComponentElement),
    KeyedList(Box<KeyedListSpec>),
    TopKeyedListRef(usize),
    If(Box<DomIfSpec>),
}

// ---------------------------------------------------------------------------------------------
// Phase 1: Fail-Closed Eligibility Analysis & Keyed-List Extraction
// ---------------------------------------------------------------------------------------------

fn analyze_dom_component(input: &DomComponentInput<'_>) -> Option<AnalyzedComponent> {
    if input.no_memo {
        return None;
    }
    let block = &input.orig_fn.block;
    if block.stmts.is_empty()
        || memo::is_diverging_tail(&block.stmts)
        || memo::contains_early_return(block)
    {
        return None;
    }
    if input
        .params
        .iter()
        .any(|p| ssr::type_mentions_react_node_or_el(p.ty))
    {
        return None;
    }
    if block.stmts.iter().any(memo::stmt_has_cfg) {
        return None;
    }
    if block_has_forbidden_call(block) {
        return None;
    }

    let (tail_stmt, init_stmts) = block.stmts.split_last()?;
    let tail_rsx = extract_direct_tail_html_rsx(tail_stmt)?;
    if tail_rsx.key.is_some() {
        return None;
    }

    // Validate top-level hooks: ONLY top-level `let (s, set_s) = use_state(init);` allowed.
    let mut state_count = 0u32;
    let mut use_state_indices = BTreeMap::<usize, (u32, Pat, Expr)>::new();
    for (idx, stmt) in init_stmts.iter().enumerate() {
        if let Some((pat, init_expr)) = match_top_level_use_state(stmt) {
            if memo::expr_has_hook(&init_expr) || memo::expr_contains_rsx(&init_expr) {
                return None;
            }
            let slot = state_count;
            state_count += 1;
            use_state_indices.insert(idx, (slot, pat, init_expr));
        } else if memo::stmt_has_hook(stmt) {
            return None;
        }
    }

    // Extract candidate Form A, Form B, `.with(...)` keyed lists, and local `if ... { rsx! } else { rsx! }` bindings.
    let mut extracted_lists: BTreeMap<String, (usize, usize, KeyedListSpec)> = BTreeMap::new();
    let mut extracted_ifs: BTreeMap<String, (usize, DomIfSpec)> = BTreeMap::new();
    let mut stmt_consumed = vec![false; init_stmts.len()];
    let mut i = 0;
    while i < init_stmts.len() {
        if use_state_indices.contains_key(&i) {
            i += 1;
            continue;
        }
        if i + 1 < init_stmts.len() && !use_state_indices.contains_key(&(i + 1)) {
            if let Some((list_name, spec)) = try_match_form_b(&init_stmts[i], &init_stmts[i + 1]) {
                if extracted_lists.contains_key(&list_name)
                    || extracted_ifs.contains_key(&list_name)
                {
                    return None;
                }
                stmt_consumed[i] = true;
                stmt_consumed[i + 1] = true;
                extracted_lists.insert(list_name, (i, 2, spec));
                i += 2;
                continue;
            }
        }
        if let Some((list_name, spec)) =
            try_match_form_a(&init_stmts[i]).or_else(|| try_match_with_list(&init_stmts[i]))
        {
            if extracted_lists.contains_key(&list_name) || extracted_ifs.contains_key(&list_name) {
                return None;
            }
            stmt_consumed[i] = true;
            extracted_lists.insert(list_name, (i, 1, spec));
            i += 1;
            continue;
        }
        if let Some((if_name, spec)) = try_match_local_if_rsx(&init_stmts[i]) {
            if extracted_lists.contains_key(&if_name) || extracted_ifs.contains_key(&if_name) {
                return None;
            }
            stmt_consumed[i] = true;
            extracted_ifs.insert(if_name, (i, spec));
            i += 1;
            continue;
        }
        i += 1;
    }

    // Verify no non-extracted statement contains stray `rsx!`, and no extracted ident is
    // referenced or shadowed by any non-extracted statement.
    let mut all_extracted_names: BTreeSet<String> = extracted_lists.keys().cloned().collect();
    all_extracted_names.extend(extracted_ifs.keys().cloned());
    for (idx, stmt) in init_stmts.iter().enumerate() {
        if stmt_consumed[idx] {
            continue;
        }
        if memo::stmt_contains_rsx(stmt) {
            return None;
        }
        if !all_extracted_names.is_empty() && stmt_mentions_or_binds_any(stmt, &all_extracted_names)
        {
            return None;
        }
    }

    // Verify no extracted list or local `if` references another extracted ident, and no later
    // non-consumed statement shadows, mutates, or moves a binding used by an extracted local `if`.
    if !all_extracted_names.is_empty() {
        for (name, (_, _, spec)) in &extracted_lists {
            let mut others = all_extracted_names.clone();
            others.remove(name);
            if !others.is_empty() && keyed_list_mentions_any(spec, &others) {
                return None;
            }
        }
        for (name, (if_stmt_idx, spec)) in &extracted_ifs {
            let mut others = all_extracted_names.clone();
            others.remove(name);
            if !others.is_empty() && if_spec_mentions_any(spec, &others) {
                return None;
            }
            let if_free = collect_if_free_roots(spec);
            for (idx, stmt) in init_stmts.iter().enumerate() {
                if idx <= *if_stmt_idx || stmt_consumed[idx] {
                    continue;
                }
                if stmt_binds_any(stmt, &if_free)
                    || if_free
                        .iter()
                        .any(|n| memo::stmts_mutate_ident(core::slice::from_ref(stmt), n))
                {
                    return None;
                }
                let moved = memo::collect_moved_idents(core::slice::from_ref(stmt));
                if moved.iter().any(|m| if_free.contains(m)) {
                    return None;
                }
            }
        }
    }

    // Convert tail RSX while matching each extracted list / local `if` name to a single direct child.
    let mut name_to_top_id: BTreeMap<String, usize> = BTreeMap::new();
    let mut stmt_to_top_id: BTreeMap<usize, (usize, usize)> = BTreeMap::new();
    let mut top_lists: Vec<KeyedListSpec> = Vec::with_capacity(extracted_lists.len());
    // Preserve deterministic statement order for `top_lists`.
    let mut ordered_lists: Vec<(usize, usize, String, KeyedListSpec)> = extracted_lists
        .into_iter()
        .map(|(name, (stmt_idx, span_len, spec))| (stmt_idx, span_len, name, spec))
        .collect();
    ordered_lists.sort_by_key(|(idx, _, _, _)| *idx);
    for (stmt_idx, span_len, name, spec) in ordered_lists {
        let id = top_lists.len();
        name_to_top_id.insert(name, id);
        stmt_to_top_id.insert(stmt_idx, (id, span_len));
        top_lists.push(spec);
    }

    let mut if_stmt_indices: BTreeSet<usize> = BTreeSet::new();
    let mut if_pool: BTreeMap<String, Option<DomIfSpec>> = BTreeMap::new();
    let mut if_use_counts: BTreeMap<String, usize> = BTreeMap::new();
    for (name, (stmt_idx, spec)) in extracted_ifs {
        if_stmt_indices.insert(stmt_idx);
        if_pool.insert(name.clone(), Some(spec));
        if_use_counts.insert(name, 0);
    }

    let mut list_use_counts = vec![0usize; top_lists.len()];
    let root_is_svg = is_svg_tag(&tail_rsx.tag);
    let mut root = convert_html_el(&tail_rsx, root_is_svg, &all_extracted_names, &mut |name| {
        if let Some(&id) = name_to_top_id.get(name) {
            list_use_counts[id] += 1;
            return Some(DomChild::TopKeyedListRef(id));
        }
        if let Some(cnt) = if_use_counts.get_mut(name) {
            *cnt += 1;
            let spec = if_pool.get_mut(name)?.take()?;
            return Some(DomChild::If(Box::new(spec)));
        }
        None
    })?;

    // Strict single-use check: every extracted list and local `if` must be consumed ONCE as a direct child expr.
    if list_use_counts.iter().any(|&c| c != 1) || if_use_counts.values().any(|&c| c != 1) {
        return None;
    }

    // Build final ordered statement list.
    let mut dom_stmts = Vec::new();
    let mut idx = 0;
    while idx < init_stmts.len() {
        if let Some((slot, pat, init_expr)) = use_state_indices.remove(&idx) {
            dom_stmts.push(DomStmt::UseState(Box::new(UseStateStmt {
                state_slot: slot,
                pat,
                init_expr,
                orig_stmt: init_stmts[idx].clone(),
            })));
            idx += 1;
        } else if let Some(&(list_id, span_len)) = stmt_to_top_id.get(&idx) {
            dom_stmts.push(DomStmt::KeyedList(list_id));
            idx += span_len;
        } else if if_stmt_indices.contains(&idx) {
            idx += 1;
        } else {
            dom_stmts.push(DomStmt::Plain {
                orig_idx: idx,
                stmt: Box::new(init_stmts[idx].clone()),
            });
            idx += 1;
        }
    }

    // Sink single-use `let x = state.get();` bindings into their sole keyed list dirty branch
    // so unrelated state updates never clone large `State<Vec<T>>` collections unnecessarily.
    sink_single_use_state_gets(&mut dom_stmts, &mut top_lists, &mut root);

    // Check render side effects on non-list statements.
    let fn_params: Vec<FnParam<'_>> = input
        .params
        .iter()
        .map(|p| FnParam {
            ident: p.ident.clone(),
            ty: p.ty,
            is_mut: p.is_mut,
        })
        .collect();
    let check_env = BindingEnv::new(&fn_params, init_stmts);
    let has_render_side_effect = dom_stmts.iter().any(|ds| match ds {
        DomStmt::Plain { stmt, .. } => memo::stmt_has_render_side_effect(stmt, &check_env),
        DomStmt::UseState(_) | DomStmt::KeyedList(_) => false,
    });

    // Collect unique child component paths and check whether any DynText exists.
    let mut child_map: BTreeMap<String, Path> = BTreeMap::new();
    let mut has_any_dyn_text = false;
    collect_meta_html(&root, &mut child_map, &mut has_any_dyn_text);
    for list in &top_lists {
        collect_meta_list(list, &mut child_map, &mut has_any_dyn_text);
    }

    Some(AnalyzedComponent {
        stmts: dom_stmts,
        top_lists,
        state_count,
        has_render_side_effect,
        root,
        child_components: child_map.into_values().collect(),
        has_any_dyn_text,
    })
}

fn extract_direct_tail_html_rsx(stmt: &Stmt) -> Option<HtmlElement> {
    let tokens = match stmt {
        Stmt::Expr(expr, None) => match memo::unwrap_expr(expr) {
            Expr::Macro(mac) if memo::is_rsx_macro(mac) => mac.mac.tokens.clone(),
            _ => return None,
        },
        Stmt::Macro(sm) if sm.semi_token.is_none() && memo::path_ends_with(&sm.mac.path, "rsx") => {
            sm.mac.tokens.clone()
        }
        _ => return None,
    };
    match rsx::parse_rsx_tokens(tokens).ok()? {
        RsxNode::Html(el) => Some(el),
        RsxNode::Component(_) | RsxNode::Fragment(_) => None,
    }
}

fn match_top_level_use_state(stmt: &Stmt) -> Option<(Pat, Expr)> {
    let Stmt::Local(local) = stmt else {
        return None;
    };
    let init = local.init.as_ref()?;
    if init.diverge.is_some() {
        return None;
    }
    let Expr::Call(call) = memo::unwrap_expr(&init.expr) else {
        return None;
    };
    if call.args.len() != 1 {
        return None;
    }
    if memo::direct_hook_callee_name(&init.expr).as_deref() != Some("use_state") {
        return None;
    }
    // Validate 2-tuple pattern `(state_ident, setter_ident_or_wild)` with no `mut`/`ref`.
    let inner_pat = match &local.pat {
        Pat::Type(pt) => pt.pat.as_ref(),
        other => other,
    };
    let Pat::Tuple(tup) = inner_pat else {
        return None;
    };
    if tup.elems.len() != 2 {
        return None;
    }
    let first_ok = matches!(
        &tup.elems[0],
        Pat::Ident(pi) if pi.by_ref.is_none() && pi.mutability.is_none() && pi.subpat.is_none()
    );
    let second_ok = matches!(&tup.elems[1], Pat::Wild(_))
        || matches!(
            &tup.elems[1],
            Pat::Ident(pi) if pi.by_ref.is_none() && pi.mutability.is_none() && pi.subpat.is_none()
        );
    if !first_ok || !second_ok {
        return None;
    }
    Some((local.pat.clone(), call.args[0].clone()))
}

fn try_match_form_a_expr(expr: &Expr) -> Option<(Pat, Expr, KeyedItemSpec)> {
    let Expr::MethodCall(collect_mc) = memo::unwrap_expr(expr) else {
        return None;
    };
    if collect_mc.method != "collect" || !collect_mc.args.is_empty() {
        return None;
    }
    if let Some(turbo) = &collect_mc.turbofish {
        if !turbofish_is_vec_element_or_infer(turbo) {
            return None;
        }
    }
    let Expr::MethodCall(map_mc) = memo::unwrap_expr(&collect_mc.receiver) else {
        return None;
    };
    if map_mc.method != "map" || map_mc.args.len() != 1 {
        return None;
    }
    let Expr::Closure(cl) = memo::unwrap_expr(&map_mc.args[0]) else {
        return None;
    };
    if cl.asyncness.is_some()
        || cl.inputs.len() != 1
        || memo::expr_has_hook(&cl.body)
        || memo::expr_has_early_return(&cl.body)
    {
        return None;
    }
    if memo::expr_has_hook(&map_mc.receiver) || memo::expr_contains_rsx(&map_mc.receiver) {
        return None;
    }
    let (setup_stmts, item_rsx) = split_item_closure_body(&cl.body)?;
    let item = build_keyed_item(setup_stmts, &item_rsx)?;
    Some((cl.inputs[0].clone(), (*map_mc.receiver).clone(), item))
}

fn try_match_form_a(stmt: &Stmt) -> Option<(String, KeyedListSpec)> {
    let Stmt::Local(local) = stmt else {
        return None;
    };
    let init = local.init.as_ref()?;
    if init.diverge.is_some() {
        return None;
    }
    let (list_ident, ty_opt) = extract_simple_local_ident(&local.pat, false)?;
    if let Some(ty) = ty_opt {
        if !is_vec_element_or_infer_type(ty) {
            return None;
        }
    }
    let (pat, iter_expr, item) = try_match_form_a_expr(&init.expr)?;
    Some((
        list_ident.to_string(),
        KeyedListSpec {
            sunk_stmts: Vec::new(),
            with_wrapper: None,
            pat,
            iter_expr,
            guard_cond: None,
            item,
        },
    ))
}

fn try_match_with_list(stmt: &Stmt) -> Option<(String, KeyedListSpec)> {
    let Stmt::Local(local) = stmt else {
        return None;
    };
    let init = local.init.as_ref()?;
    if init.diverge.is_some() {
        return None;
    }
    let (list_ident, ty_opt) = extract_simple_local_ident(&local.pat, false)?;
    if let Some(ty) = ty_opt {
        if !is_vec_element_or_infer_type(ty) {
            return None;
        }
    }
    let Expr::MethodCall(with_mc) = memo::unwrap_expr(&init.expr) else {
        return None;
    };
    if with_mc.method != "with" || with_mc.args.len() != 1 || with_mc.turbofish.is_some() {
        return None;
    }
    if memo::expr_has_hook(&with_mc.receiver)
        || memo::expr_contains_rsx(&with_mc.receiver)
        || memo::expr_has_early_return(&with_mc.receiver)
    {
        return None;
    }
    let Expr::Closure(cl) = memo::unwrap_expr(&with_mc.args[0]) else {
        return None;
    };
    if cl.asyncness.is_some()
        || cl.inputs.len() != 1
        || !matches!(cl.output, syn::ReturnType::Default)
        || memo::expr_has_hook(&cl.body)
        || memo::expr_has_early_return(&cl.body)
    {
        return None;
    }

    let borrow_pat = cl.inputs[0].clone();
    let recv = (*with_mc.receiver).clone();

    // Shape 1: direct Form A expression inside `.with(|b| iter.map(...).collect())`.
    if let Some((pat, iter_expr, item)) = try_match_form_a_expr(&cl.body) {
        return Some((
            list_ident.to_string(),
            KeyedListSpec {
                sunk_stmts: Vec::new(),
                with_wrapper: Some(WithWrapper {
                    recv,
                    borrow_pat,
                    setup_stmts: Vec::new(),
                }),
                pat,
                iter_expr,
                guard_cond: None,
                item,
            },
        ));
    }

    // Shape 2: block `{ <setup...>; <Form A tail | let x = Form A; x | Form B; out> }`.
    let Expr::Block(eb) = memo::unwrap_expr(&cl.body) else {
        return None;
    };
    if eb.label.is_some() || eb.block.stmts.is_empty() {
        return None;
    }
    let stmts = &eb.block.stmts;

    // Shape 2a: leading setup stmts + direct Form A tail expression.
    if let Some((Stmt::Expr(tail_expr, None), setup)) = stmts.split_last() {
        if let Some((pat, iter_expr, item)) = try_match_form_a_expr(tail_expr) {
            if setup_stmts_are_clean(setup, None) {
                return Some((
                    list_ident.to_string(),
                    KeyedListSpec {
                        sunk_stmts: Vec::new(),
                        with_wrapper: Some(WithWrapper {
                            recv,
                            borrow_pat,
                            setup_stmts: setup.to_vec(),
                        }),
                        pat,
                        iter_expr,
                        guard_cond: None,
                        item,
                    },
                ));
            }
        }
    }

    // Shape 2b: leading setup stmts + Form B (`let mut out = ...; [if cond {] for ... [}]; out`).
    if stmts.len() >= 3 {
        if let Stmt::Expr(tail_expr, None) = &stmts[stmts.len() - 1] {
            if let Some((inner_name, mut spec)) =
                try_match_form_b(&stmts[stmts.len() - 3], &stmts[stmts.len() - 2])
            {
                let setup = &stmts[..stmts.len() - 3];
                if is_ident_expr(tail_expr, &inner_name)
                    && setup_stmts_are_clean(setup, Some(&inner_name))
                {
                    spec.with_wrapper = Some(WithWrapper {
                        recv,
                        borrow_pat,
                        setup_stmts: setup.to_vec(),
                    });
                    return Some((list_ident.to_string(), spec));
                }
            }
        }
    }

    // Shape 2c: leading setup stmts + `let inner = iter.map(...).collect(); inner`.
    if stmts.len() >= 2 {
        if let Stmt::Expr(tail_expr, None) = &stmts[stmts.len() - 1] {
            if let Some((inner_name, mut spec)) = try_match_form_a(&stmts[stmts.len() - 2]) {
                let setup = &stmts[..stmts.len() - 2];
                if is_ident_expr(tail_expr, &inner_name)
                    && setup_stmts_are_clean(setup, Some(&inner_name))
                {
                    spec.with_wrapper = Some(WithWrapper {
                        recv,
                        borrow_pat,
                        setup_stmts: setup.to_vec(),
                    });
                    return Some((list_ident.to_string(), spec));
                }
            }
        }
    }

    None
}

fn setup_stmts_are_clean(setup: &[Stmt], forbidden_ident: Option<&str>) -> bool {
    let forbidden_set: BTreeSet<String> = forbidden_ident.into_iter().map(str::to_owned).collect();
    setup.iter().all(|s| {
        !memo::stmt_has_hook(s)
            && !memo::stmt_has_cfg(s)
            && !memo::stmt_contains_rsx(s)
            && !stmt_has_forbidden_call(s)
            && (forbidden_set.is_empty() || !stmt_mentions_or_binds_any(s, &forbidden_set))
    })
}

fn sink_single_use_state_gets(
    dom_stmts: &mut Vec<DomStmt>,
    top_lists: &mut [KeyedListSpec],
    root: &mut DomHtmlEl,
) {
    let mut state_pos: BTreeMap<String, usize> = BTreeMap::new();
    for (idx, ds) in dom_stmts.iter().enumerate() {
        if let DomStmt::UseState(us) = ds {
            let inner = match &us.pat {
                Pat::Type(pt) => pt.pat.as_ref(),
                other => other,
            };
            if let Pat::Tuple(tup) = inner {
                if let Some(Pat::Ident(pi)) = tup.elems.first() {
                    state_pos.insert(pi.ident.to_string(), idx);
                }
            }
        }
    }
    if state_pos.is_empty() {
        return;
    }

    let mut top_list_stmt_pos: BTreeMap<usize, usize> = BTreeMap::new();
    for (idx, ds) in dom_stmts.iter().enumerate() {
        if let DomStmt::KeyedList(tid) = ds {
            top_list_stmt_pos.insert(*tid, idx);
        }
    }

    enum SinkTarget {
        Top(usize),
        Inline(usize),
    }

    let mut sunk_indices: BTreeSet<usize> = BTreeSet::new();
    let mut planned: Vec<(usize, SinkTarget, Stmt)> = Vec::new();

    for (idx, ds) in dom_stmts.iter().enumerate() {
        let DomStmt::Plain { stmt, .. } = ds else {
            continue;
        };
        let Stmt::Local(local) = stmt.as_ref() else {
            continue;
        };
        let Some(init) = &local.init else {
            continue;
        };
        if init.diverge.is_some() {
            continue;
        }
        let Some((local_ident, _)) = extract_simple_local_ident(&local.pat, false) else {
            continue;
        };
        let Expr::MethodCall(mc) = memo::unwrap_expr(&init.expr) else {
            continue;
        };
        if mc.method != "get" || !mc.args.is_empty() || mc.turbofish.is_some() {
            continue;
        }
        let Some(state_name) = single_path_ident_name(&mc.receiver) else {
            continue;
        };
        let Some(&s_pos) = state_pos.get(&state_name) else {
            continue;
        };
        if s_pos >= idx {
            continue;
        }
        let local_name = local_ident.to_string();
        if local_name == state_name {
            continue;
        }

        let mut local_set = BTreeSet::new();
        local_set.insert(local_name.clone());
        let mut state_set = BTreeSet::new();
        state_set.insert(state_name.clone());

        // Ensure `local_name` is not mentioned or shadowed in any other non-list statement, and
        // `state_name` is not shadowed or mutated after `idx`.
        let mut blocked = false;
        for (j, other) in dom_stmts.iter().enumerate() {
            if j == idx || sunk_indices.contains(&j) {
                continue;
            }
            match other {
                DomStmt::UseState(us) => {
                    if stmt_mentions_or_binds_any(&us.orig_stmt, &local_set)
                        || (j > idx && stmt_binds_any(&us.orig_stmt, &state_set))
                    {
                        blocked = true;
                        break;
                    }
                }
                DomStmt::Plain { stmt: os, .. } => {
                    if stmt_mentions_or_binds_any(os, &local_set)
                        || (j > idx
                            && (stmt_binds_any(os, &state_set)
                                || memo::stmts_mutate_ident(
                                    core::slice::from_ref(os.as_ref()),
                                    &state_name,
                                )))
                    {
                        blocked = true;
                        break;
                    }
                }
                DomStmt::KeyedList(_) => {}
            }
        }
        if blocked || html_mentions_outside_direct_lists(root, &local_set) {
            continue;
        }

        // Count direct keyed list targets mentioning `local_name` (must be exactly 1).
        let mut target: Option<SinkTarget> = None;
        let mut hit_count = 0usize;
        for (tid, spec) in top_lists.iter().enumerate() {
            if keyed_list_mentions_any(spec, &local_set) {
                if top_list_stmt_pos.get(&tid).is_some_and(|&pos| pos < idx) {
                    hit_count = 2;
                    break;
                }
                hit_count += 1;
                target = Some(SinkTarget::Top(tid));
            }
        }
        if hit_count <= 1 {
            let mut inline_idx = 0usize;
            scan_direct_inline_lists(root, &mut |spec| {
                let cur = inline_idx;
                inline_idx += 1;
                if keyed_list_mentions_any(spec, &local_set) {
                    hit_count += 1;
                    target = Some(SinkTarget::Inline(cur));
                }
            });
        }
        if hit_count == 1 {
            if let Some(t) = target {
                sunk_indices.insert(idx);
                planned.push((idx, t, (**stmt).clone()));
            }
        }
    }

    if planned.is_empty() {
        return;
    }

    for (_, target, stmt) in planned {
        match target {
            SinkTarget::Top(tid) => top_lists[tid].sunk_stmts.push(stmt),
            SinkTarget::Inline(target_idx) => {
                let mut cur = 0usize;
                let mut stmt_opt = Some(stmt);
                visit_direct_inline_lists_mut(root, &mut |spec| {
                    if cur == target_idx {
                        if let Some(s) = stmt_opt.take() {
                            spec.sunk_stmts.push(s);
                        }
                    }
                    cur += 1;
                });
            }
        }
    }

    let mut cur_idx = 0usize;
    dom_stmts.retain(|_| {
        let keep = !sunk_indices.contains(&cur_idx);
        cur_idx += 1;
        keep
    });
}

fn html_mentions_outside_direct_lists(el: &DomHtmlEl, targets: &BTreeSet<String>) -> bool {
    for attr in &el.dyn_attrs {
        let mentioned = match attr {
            DynAttr::Class(e)
            | DynAttr::Title(e)
            | DynAttr::BoolAttr(_, e)
            | DynAttr::DataAriaAttr(_, e)
            | DynAttr::InputValue(AttrValue::Expr(e))
            | DynAttr::InputChecked(AttrValue::Expr(e))
            | DynAttr::DefaultValue(AttrValue::Expr(e))
            | DynAttr::DefaultChecked(AttrValue::Expr(e))
            | DynAttr::Style(AttrValue::Expr(e))
            | DynAttr::Attr(_, AttrValue::Expr(e)) => expr_mentions_any(e, targets),
            _ => false,
        };
        if mentioned {
            return true;
        }
    }
    if el
        .events
        .iter()
        .any(|ev| expr_mentions_any(&ev.handler, targets))
    {
        return true;
    }
    for child in &el.children {
        match child {
            DomChild::Element(sub) => {
                if html_mentions_outside_direct_lists(sub, targets) {
                    return true;
                }
            }
            DomChild::DynText(e) => {
                if expr_mentions_any(e, targets) {
                    return true;
                }
            }
            DomChild::StaticComponent(comp) => {
                if component_attrs_mention_any(comp, targets) {
                    return true;
                }
            }
            DomChild::If(spec) => {
                if if_spec_mentions_any(spec, targets) {
                    return true;
                }
            }
            DomChild::StaticText(_) | DomChild::KeyedList(_) | DomChild::TopKeyedListRef(_) => {}
        }
    }
    false
}

fn scan_direct_inline_lists<F: FnMut(&KeyedListSpec)>(el: &DomHtmlEl, f: &mut F) {
    for child in &el.children {
        match child {
            DomChild::Element(sub) => scan_direct_inline_lists(sub, f),
            DomChild::KeyedList(spec) => f(spec),
            _ => {}
        }
    }
}

fn visit_direct_inline_lists_mut<F: FnMut(&mut KeyedListSpec)>(el: &mut DomHtmlEl, f: &mut F) {
    for child in &mut el.children {
        match child {
            DomChild::Element(sub) => visit_direct_inline_lists_mut(sub, f),
            DomChild::KeyedList(spec) => f(spec),
            _ => {}
        }
    }
}

fn try_match_form_b(stmt0: &Stmt, stmt1: &Stmt) -> Option<(String, KeyedListSpec)> {
    let Stmt::Local(local) = stmt0 else {
        return None;
    };
    let init = local.init.as_ref()?;
    if init.diverge.is_some() || !is_empty_vec_init(&init.expr) {
        return None;
    }
    let (list_ident, ty_opt) = extract_simple_local_ident(&local.pat, true)?;
    if let Some(ty) = ty_opt {
        if !is_vec_element_or_infer_type(ty) {
            return None;
        }
    }
    let list_name = list_ident.to_string();

    let (guard_cond, for_loop): (Option<Expr>, &ExprForLoop) = match stmt1 {
        Stmt::Expr(Expr::ForLoop(ef), _) => (None, ef),
        Stmt::Expr(Expr::If(ei), _) => match_guarded_for_loop(ei)?,
        _ => return None,
    };

    if for_loop.label.is_some()
        || memo::expr_has_hook(&for_loop.expr)
        || memo::expr_contains_rsx(&for_loop.expr)
        || memo::block_has_hook(&for_loop.body)
        || memo::contains_early_return(&for_loop.body)
    {
        return None;
    }
    if let Some(cond) = &guard_cond {
        if expr_has_if_let(cond) || memo::expr_has_hook(cond) || memo::expr_contains_rsx(cond) {
            return None;
        }
    }

    let (setup_stmts, push_rsx) = split_for_push_rsx(&for_loop.body, &list_name)?;
    let mut self_set = BTreeSet::new();
    self_set.insert(list_name.clone());
    if expr_mentions_any(&for_loop.expr, &self_set)
        || guard_cond
            .as_ref()
            .is_some_and(|c| expr_mentions_any(c, &self_set))
        || setup_stmts
            .iter()
            .any(|s| stmt_mentions_or_binds_any(s, &self_set))
        || rsx_node_mentions_any(&push_rsx, &self_set)
    {
        return None;
    }

    let item = build_keyed_item(setup_stmts, &push_rsx)?;
    Some((
        list_name,
        KeyedListSpec {
            sunk_stmts: Vec::new(),
            with_wrapper: None,
            pat: (*for_loop.pat).clone(),
            iter_expr: (*for_loop.expr).clone(),
            guard_cond,
            item,
        },
    ))
}

fn try_match_local_if_rsx(stmt: &Stmt) -> Option<(String, DomIfSpec)> {
    let Stmt::Local(local) = stmt else {
        return None;
    };
    let init = local.init.as_ref()?;
    if init.diverge.is_some() {
        return None;
    }
    let (if_ident, ty_opt) = extract_simple_local_ident(&local.pat, false)?;
    if let Some(ty) = ty_opt {
        if !is_element_or_react_node_type(ty) {
            return None;
        }
    }
    let Expr::If(root_if) = memo::unwrap_expr(&init.expr) else {
        return None;
    };
    let spec = try_convert_expr_if_rsx(root_if, false)?;
    Some((if_ident.to_string(), spec))
}

fn try_convert_expr_if_rsx(root_if: &syn::ExprIf, is_svg: bool) -> Option<DomIfSpec> {
    let mut branches = Vec::new();
    let mut cur = root_if;
    loop {
        if expr_has_if_let(&cur.cond)
            || memo::expr_has_hook(&cur.cond)
            || memo::expr_contains_rsx(&cur.cond)
            || memo::expr_has_early_return(&cur.cond)
        {
            return None;
        }
        if cur.then_branch.stmts.len() != 1 {
            return None;
        }
        let then_node = extract_direct_rsx_stmt(&cur.then_branch.stmts[0])?;
        let then_children = convert_rsx_node_to_dom_children(&then_node, is_svg)?;
        branches.push(DomIfBranch {
            cond: Some((*cur.cond).clone()),
            children: then_children,
        });
        let Some((_, else_expr)) = &cur.else_branch else {
            return None;
        };
        match memo::unwrap_expr(else_expr) {
            Expr::If(next_if) => cur = next_if,
            Expr::Block(eb) if eb.label.is_none() && eb.block.stmts.len() == 1 => {
                let else_node = extract_direct_rsx_stmt(&eb.block.stmts[0])?;
                let else_children = convert_rsx_node_to_dom_children(&else_node, is_svg)?;
                branches.push(DomIfBranch {
                    cond: None,
                    children: else_children,
                });
                break;
            }
            _ => return None,
        }
    }
    Some(DomIfSpec { branches })
}

fn is_element_or_react_node_type(ty: &Type) -> bool {
    let Type::Path(tp) = memo::unwrap_type(ty) else {
        return false;
    };
    tp.qself.is_none()
        && tp
            .path
            .segments
            .last()
            .is_some_and(|s| s.ident == "Element" || s.ident == "ReactNode")
}

fn convert_rsx_node_to_dom_children(node: &RsxNode, is_svg: bool) -> Option<Vec<DomChild>> {
    let empty_names = BTreeSet::new();
    match node {
        RsxNode::Html(el) => {
            if el.key.is_some() {
                return None;
            }
            let sub_svg = is_svg || is_svg_tag(&el.tag);
            let dom_el = convert_html_el(el, sub_svg, &empty_names, &mut |_| None)?;
            Some(vec![DomChild::Element(dom_el)])
        }
        RsxNode::Component(comp) => {
            if comp.key.is_some() {
                return None;
            }
            validate_component_el(comp)?;
            Some(vec![DomChild::StaticComponent(clone_component_el(comp))])
        }
        RsxNode::Fragment(frag) => {
            let mut out = Vec::with_capacity(frag.children.len());
            convert_children(
                &frag.children,
                is_svg,
                &empty_names,
                &mut |_| None,
                &mut out,
            )?;
            Some(out)
        }
    }
}

fn convert_rsx_if(
    rsx_if: &RsxIf,
    is_svg: bool,
    list_names: &BTreeSet<String>,
) -> Option<DomIfSpec> {
    let mut branches = Vec::new();
    let mut cur = rsx_if;
    loop {
        if expr_has_if_let(&cur.cond)
            || memo::expr_has_hook(&cur.cond)
            || memo::expr_contains_rsx(&cur.cond)
            || memo::expr_has_early_return(&cur.cond)
            || (!list_names.is_empty() && expr_mentions_any(&cur.cond, list_names))
        {
            return None;
        }
        let mut then_children = Vec::with_capacity(cur.then_children.len());
        convert_children(
            &cur.then_children,
            is_svg,
            list_names,
            &mut |_| None,
            &mut then_children,
        )?;
        branches.push(DomIfBranch {
            cond: Some(cur.cond.clone()),
            children: then_children,
        });
        match &cur.else_branch {
            None => break,
            Some(RsxElse::ElseIf(next)) => cur = next,
            Some(RsxElse::Else(children)) => {
                let mut else_children = Vec::with_capacity(children.len());
                convert_children(
                    children,
                    is_svg,
                    list_names,
                    &mut |_| None,
                    &mut else_children,
                )?;
                branches.push(DomIfBranch {
                    cond: None,
                    children: else_children,
                });
                break;
            }
        }
    }
    Some(DomIfSpec { branches })
}

fn match_guarded_for_loop(ei: &ExprIf) -> Option<(Option<Expr>, &ExprForLoop)> {
    if ei.else_branch.is_some() {
        return None;
    }
    if ei.then_branch.stmts.len() != 1 {
        return None;
    }
    let Stmt::Expr(Expr::ForLoop(ef), _) = &ei.then_branch.stmts[0] else {
        return None;
    };
    Some((Some((*ei.cond).clone()), ef))
}

fn expr_has_if_let(expr: &Expr) -> bool {
    match memo::unwrap_expr(expr) {
        Expr::Let(_) => true,
        Expr::Binary(eb) => expr_has_if_let(&eb.left) || expr_has_if_let(&eb.right),
        _ => false,
    }
}

fn split_item_closure_body(body: &Expr) -> Option<(&[Stmt], RsxNode)> {
    match memo::unwrap_expr(body) {
        Expr::Block(eb) if eb.label.is_none() => {
            let (last, init) = eb.block.stmts.split_last()?;
            let node = extract_direct_rsx_stmt(last)?;
            Some((init, node))
        }
        Expr::Macro(mac) if memo::is_rsx_macro(mac) => {
            let node = rsx::parse_rsx_tokens(mac.mac.tokens.clone()).ok()?;
            Some((&[], node))
        }
        _ => None,
    }
}

fn extract_direct_rsx_stmt(stmt: &Stmt) -> Option<RsxNode> {
    let tokens = match stmt {
        Stmt::Expr(expr, None) => match memo::unwrap_expr(expr) {
            Expr::Macro(mac) if memo::is_rsx_macro(mac) => mac.mac.tokens.clone(),
            _ => return None,
        },
        Stmt::Macro(sm) if sm.semi_token.is_none() && memo::path_ends_with(&sm.mac.path, "rsx") => {
            sm.mac.tokens.clone()
        }
        _ => return None,
    };
    rsx::parse_rsx_tokens(tokens).ok()
}

fn split_for_push_rsx<'a>(body: &'a Block, vec_name: &str) -> Option<(&'a [Stmt], RsxNode)> {
    let (last, init) = body.stmts.split_last()?;
    let Stmt::Expr(Expr::MethodCall(mc), _) = last else {
        return None;
    };
    if mc.method != "push" || mc.args.len() != 1 {
        return None;
    }
    if !is_ident_expr(&mc.receiver, vec_name) {
        return None;
    }
    let Expr::Macro(mac) = memo::unwrap_expr(&mc.args[0]) else {
        return None;
    };
    if !memo::is_rsx_macro(mac) {
        return None;
    }
    let node = rsx::parse_rsx_tokens(mac.mac.tokens.clone()).ok()?;
    Some((init, node))
}

fn build_keyed_item(setup_stmts: &[Stmt], node: &RsxNode) -> Option<KeyedItemSpec> {
    if setup_stmts
        .iter()
        .any(|s| memo::stmt_has_hook(s) || memo::stmt_has_cfg(s))
    {
        return None;
    }
    match node {
        RsxNode::Component(comp) => {
            if setup_stmts.iter().any(memo::stmt_contains_rsx) {
                return None;
            }
            let key = comp.key.as_ref()?.clone_key();
            validate_component_el(comp)?;
            Some(KeyedItemSpec::Component(Box::new(KeyedCompItem {
                setup_stmts: setup_stmts.to_vec(),
                key,
                comp: clone_component_el(comp),
            })))
        }
        RsxNode::Html(el) => {
            let key = el.key.as_ref()?.clone_key();
            // Recursively extract nested Form A / Form B lists inside `setup_stmts`!
            let mut nested_lists: BTreeMap<String, (usize, KeyedListSpec)> = BTreeMap::new();
            let mut consumed = vec![false; setup_stmts.len()];
            let mut i = 0;
            while i < setup_stmts.len() {
                if i + 1 < setup_stmts.len() {
                    if let Some((name, spec)) =
                        try_match_form_b(&setup_stmts[i], &setup_stmts[i + 1])
                    {
                        if nested_lists.contains_key(&name) {
                            return None;
                        }
                        consumed[i] = true;
                        consumed[i + 1] = true;
                        nested_lists.insert(name, (i, spec));
                        i += 2;
                        continue;
                    }
                }
                if let Some((name, spec)) = try_match_form_a(&setup_stmts[i])
                    .or_else(|| try_match_with_list(&setup_stmts[i]))
                {
                    if nested_lists.contains_key(&name) {
                        return None;
                    }
                    consumed[i] = true;
                    nested_lists.insert(name, (i, spec));
                    i += 1;
                    continue;
                }
                i += 1;
            }

            let nested_names: BTreeSet<String> = nested_lists.keys().cloned().collect();
            let mut kept_setup = Vec::new();
            for (idx, stmt) in setup_stmts.iter().enumerate() {
                if consumed[idx] {
                    continue;
                }
                if memo::stmt_contains_rsx(stmt) {
                    return None;
                }
                if !nested_names.is_empty() && stmt_mentions_or_binds_any(stmt, &nested_names) {
                    return None;
                }
                kept_setup.push(stmt.clone());
            }

            // Ensure no kept_setup statement AFTER a nested list shadows, mutates, or moves a
            // binding used by that nested list (since non-list setup runs before row lookup).
            for (list_stmt_idx, spec) in nested_lists.values() {
                let list_free = collect_keyed_list_free_roots(spec);
                for (idx, stmt) in setup_stmts.iter().enumerate() {
                    if idx <= *list_stmt_idx || consumed[idx] {
                        continue;
                    }
                    if stmt_binds_any(stmt, &list_free)
                        || list_free
                            .iter()
                            .any(|name| memo::stmts_mutate_ident(core::slice::from_ref(stmt), name))
                    {
                        return None;
                    }
                    let moved = memo::collect_moved_idents(core::slice::from_ref(stmt));
                    if moved.iter().any(|m| list_free.contains(m)) {
                        return None;
                    }
                }
            }

            let mut use_counts: BTreeMap<String, usize> =
                nested_names.iter().map(|n| (n.clone(), 0)).collect();
            let mut nested_pool: BTreeMap<String, Option<KeyedListSpec>> = nested_lists
                .into_iter()
                .map(|(k, (_, v))| (k, Some(v)))
                .collect();

            let is_svg = is_svg_tag(&el.tag);
            let root = convert_html_el(el, is_svg, &nested_names, &mut |name| {
                *use_counts.get_mut(name)? += 1;
                let spec = nested_pool.get_mut(name)?.take()?;
                Some(DomChild::KeyedList(Box::new(spec)))
            })?;

            if use_counts.values().any(|&c| c != 1) {
                return None;
            }

            Some(KeyedItemSpec::Html(Box::new(KeyedHtmlItem {
                setup_stmts: kept_setup,
                key,
                root,
            })))
        }
        RsxNode::Fragment(_) => None,
    }
}

fn validate_component_el(comp: &ComponentElement) -> Option<()> {
    if !comp.children.is_empty() {
        return None;
    }
    for attr in &comp.attrs {
        match attr {
            ComponentAttr::Spread(_) => return None,
            ComponentAttr::Prop(p) => {
                if p.ident == "children" {
                    return None;
                }
                if let AttrValue::Expr(e) = &p.value {
                    if memo::expr_has_hook(e) || memo::expr_contains_rsx(e) {
                        return None;
                    }
                }
            }
        }
    }
    Some(())
}

fn convert_html_el<F>(
    el: &HtmlElement,
    is_svg: bool,
    list_names: &BTreeSet<String>,
    take_list: &mut F,
) -> Option<DomHtmlEl>
where
    F: FnMut(&str) -> Option<DomChild>,
{
    let mut static_attrs = Vec::new();
    let mut dyn_attrs = Vec::new();
    let mut events = Vec::new();

    for attr in &el.attrs {
        match attr {
            HtmlAttr::Spread(_) => return None,
            HtmlAttr::Event {
                js_name,
                event_kind,
                handler,
            } => {
                if memo::expr_has_hook(handler)
                    || memo::expr_contains_rsx(handler)
                    || (!list_names.is_empty() && expr_mentions_any(handler, list_names))
                {
                    return None;
                }
                events.push(DomEvent {
                    js_name: js_name.clone(),
                    event_kind: *event_kind,
                    handler: handler.clone(),
                });
            }
            HtmlAttr::Prop { js_name, value } => {
                if matches!(
                    js_name.as_str(),
                    "ref" | "dangerouslySetInnerHTML" | "children" | "key"
                ) {
                    return None;
                }
                if let AttrValue::Expr(e) = value {
                    if memo::expr_has_hook(e)
                        || memo::expr_contains_rsx(e)
                        || (!list_names.is_empty() && expr_mentions_any(e, list_names))
                    {
                        return None;
                    }
                }
                classify_dom_attr(
                    &el.tag,
                    is_svg,
                    js_name,
                    value,
                    &mut static_attrs,
                    &mut dyn_attrs,
                );
            }
        }
    }

    let child_is_svg = if el.tag == "foreignObject" {
        false
    } else {
        is_svg || el.tag == "svg"
    };
    let mut children = Vec::with_capacity(el.children.len());
    convert_children(
        &el.children,
        child_is_svg,
        list_names,
        take_list,
        &mut children,
    )?;

    Some(DomHtmlEl {
        tag: el.tag.clone(),
        is_svg,
        static_attrs,
        dyn_attrs,
        events,
        children,
    })
}

fn convert_children<F>(
    raw_children: &[RsxChild],
    is_svg: bool,
    list_names: &BTreeSet<String>,
    take_list: &mut F,
    out: &mut Vec<DomChild>,
) -> Option<()>
where
    F: FnMut(&str) -> Option<DomChild>,
{
    for child in raw_children {
        match child {
            RsxChild::If(rsx_if) => {
                let spec = convert_rsx_if(rsx_if, is_svg, list_names)?;
                out.push(DomChild::If(Box::new(spec)));
            }
            RsxChild::Text(lit) => {
                let s = lit.value();
                if !s.is_empty() {
                    out.push(DomChild::StaticText(s));
                }
            }
            RsxChild::Expr(expr) => {
                if memo::expr_has_hook(expr) {
                    return None;
                }
                if let Expr::If(root_if) = memo::unwrap_expr(expr) {
                    if memo::expr_contains_rsx(expr) {
                        if !list_names.is_empty() && expr_mentions_any(expr, list_names) {
                            return None;
                        }
                        let spec = try_convert_expr_if_rsx(root_if, is_svg)?;
                        out.push(DomChild::If(Box::new(spec)));
                        continue;
                    }
                }
                if memo::expr_contains_rsx(expr) {
                    return None;
                }
                if let Some(ident_name) = single_path_ident_name(expr) {
                    if list_names.contains(&ident_name) {
                        out.push(take_list(&ident_name)?);
                        continue;
                    }
                }
                if !list_names.is_empty() && expr_mentions_any(expr, list_names) {
                    return None;
                }
                if let Expr::Lit(ExprLit {
                    lit: Lit::Str(ls),
                    attrs,
                }) = memo::unwrap_expr(expr)
                {
                    if attrs.is_empty() {
                        let s = ls.value();
                        if !s.is_empty() {
                            out.push(DomChild::StaticText(s));
                        }
                        continue;
                    }
                }
                out.push(DomChild::DynText(expr.clone()));
            }
            RsxChild::Node(RsxNode::Html(sub)) => {
                if sub.key.is_some() {
                    return None;
                }
                let sub_svg = is_svg || is_svg_tag(&sub.tag);
                out.push(DomChild::Element(convert_html_el(
                    sub, sub_svg, list_names, take_list,
                )?));
            }
            RsxChild::Node(RsxNode::Component(comp)) => {
                if comp.key.is_some() {
                    return None;
                }
                validate_component_el(comp)?;
                if !list_names.is_empty() && component_attrs_mention_any(comp, list_names) {
                    return None;
                }
                out.push(DomChild::StaticComponent(clone_component_el(comp)));
            }
            RsxChild::Node(RsxNode::Fragment(frag)) => {
                convert_children(&frag.children, is_svg, list_names, take_list, out)?;
            }
            RsxChild::For(rsx_for) => {
                if memo::expr_has_hook(&rsx_for.iter)
                    || memo::expr_contains_rsx(&rsx_for.iter)
                    || (!list_names.is_empty() && expr_mentions_any(&rsx_for.iter, list_names))
                {
                    return None;
                }
                let [RsxChild::Node(item_node)] = rsx_for.body.as_slice() else {
                    return None;
                };
                if !list_names.is_empty() && rsx_node_mentions_any(item_node, list_names) {
                    return None;
                }
                let item = build_keyed_item(&[], item_node)?;
                out.push(DomChild::KeyedList(Box::new(KeyedListSpec {
                    sunk_stmts: Vec::new(),
                    with_wrapper: None,
                    pat: rsx_for.pat.clone(),
                    iter_expr: rsx_for.iter.clone(),
                    guard_cond: None,
                    item,
                })));
            }
        }
    }
    Some(())
}

fn classify_dom_attr(
    tag: &str,
    is_svg: bool,
    js_name: &str,
    value: &AttrValue,
    static_attrs: &mut Vec<StaticAttr>,
    dyn_attrs: &mut Vec<DynAttr>,
) {
    if js_name == "style" {
        dyn_attrs.push(DynAttr::Style(clone_attr_value(value)));
        return;
    }
    if js_name == "value" && matches!(tag, "input" | "textarea" | "select") {
        dyn_attrs.push(DynAttr::InputValue(clone_attr_value(value)));
        return;
    }
    if js_name == "checked" && tag == "input" {
        dyn_attrs.push(DynAttr::InputChecked(clone_attr_value(value)));
        return;
    }
    if js_name == "defaultValue" && matches!(tag, "input" | "textarea" | "select") {
        dyn_attrs.push(DynAttr::DefaultValue(clone_attr_value(value)));
        return;
    }
    if js_name == "defaultChecked" && tag == "input" {
        dyn_attrs.push(DynAttr::DefaultChecked(clone_attr_value(value)));
        return;
    }
    if js_name == "className" {
        match static_str_from_attr(value) {
            Some(s) => static_attrs.push(StaticAttr::Class(s)),
            None => dyn_attrs.push(DynAttr::Class(expr_from_attr_value(value))),
        }
        return;
    }
    if js_name == "title" && !is_svg {
        match static_str_from_attr(value) {
            Some(s) => static_attrs.push(StaticAttr::Title(s)),
            None => dyn_attrs.push(DynAttr::Title(expr_from_attr_value(value))),
        }
        return;
    }

    let dom_name = react_prop_to_dom_attr(js_name, is_svg);
    if !is_svg && ssr::is_html_boolean_attr(dom_name) {
        match static_bool_from_attr(value) {
            Some(b) => static_attrs.push(StaticAttr::BoolAttr(dom_name.to_owned(), b)),
            None => dyn_attrs.push(DynAttr::BoolAttr(
                dom_name.to_owned(),
                expr_from_attr_value(value),
            )),
        }
        return;
    }
    if dom_name.starts_with("data-") || dom_name.starts_with("aria-") {
        match static_data_aria_from_attr(value) {
            Some(s) => static_attrs.push(StaticAttr::DataAriaAttr(dom_name.to_owned(), s)),
            None => dyn_attrs.push(DynAttr::DataAriaAttr(
                dom_name.to_owned(),
                expr_from_attr_value(value),
            )),
        }
        return;
    }

    match static_str_or_int_from_attr(value) {
        Some(s) => static_attrs.push(StaticAttr::Attr(dom_name.to_owned(), s)),
        None => dyn_attrs.push(DynAttr::Attr(dom_name.to_owned(), clone_attr_value(value))),
    }
}

// ---------------------------------------------------------------------------------------------
// Phase 2: Compile-Time Type Eligibility Proof (`__mires_dom_supported`)
// ---------------------------------------------------------------------------------------------

fn emit_supported_methods(
    input: &DomComponentInput<'_>,
    analyzed: &AnalyzedComponent,
    separate_root_supported: bool,
) -> TokenStream {
    let base_expr = emit_dom_supported_expr(
        input,
        analyzed,
        !separate_root_supported && analyzed.state_count > 0,
    );

    if separate_root_supported {
        let props_ident = input
            .props_ident
            .expect("invariant: separate_root_supported requires props_ident");
        quote! {
            #[doc(hidden)]
            #[inline(always)]
            #[allow(dead_code, reason = "compile-time root Direct-DOM eligibility proof")]
            pub fn __mires_dom_root_supported() -> bool {
                #base_expr
            }

            #[doc(hidden)]
            #[inline(always)]
            #[allow(dead_code, reason = "compile-time child Direct-DOM eligibility proof")]
            pub fn __mires_dom_supported() -> bool {
                Self::__mires_dom_root_supported()
                    && ::mires_react::__private::eval_dom_probe(|| {
                        ::mires_react::__private::dom_props_probe_ty::<#props_ident>().marker()
                    })
            }
        }
    } else {
        quote! {
            #[doc(hidden)]
            #[inline(always)]
            #[allow(dead_code, reason = "compile-time Direct-DOM eligibility proof")]
            pub fn __mires_dom_supported() -> bool {
                #base_expr
            }
        }
    }
}

fn emit_dom_supported_expr(
    input: &DomComponentInput<'_>,
    analyzed: &AnalyzedComponent,
    include_props_probe: bool,
) -> TokenStream {
    let mut clauses: Vec<TokenStream> = Vec::new();

    if analyzed.has_any_dyn_text {
        let mut probe_stmts: Vec<TokenStream> = Vec::new();
        for p in input.params {
            let id = p.ident;
            let ty = p.ty;
            let mut_kw = if p.is_mut {
                quote! { mut }
            } else {
                quote! {}
            };
            probe_stmts.push(quote! {
                let #mut_kw #id: #ty = ::core::unreachable!();
            });
        }
        let mut markers: Vec<TokenStream> = Vec::new();
        let mut next_marker = 0usize;

        for stmt in &analyzed.stmts {
            match stmt {
                DomStmt::UseState(us) => {
                    let orig_stmt = &us.orig_stmt;
                    probe_stmts.push(quote! { #orig_stmt });
                }
                DomStmt::Plain { stmt: s, .. } => {
                    probe_stmts.push(quote! { #s });
                }
                DomStmt::KeyedList(id) => {
                    emit_list_probe_stmt(
                        &analyzed.top_lists[*id],
                        &mut probe_stmts,
                        &mut markers,
                        &mut next_marker,
                    );
                }
            }
        }

        emit_html_probe_stmts(
            &analyzed.root,
            &mut probe_stmts,
            &mut markers,
            &mut next_marker,
        );

        if include_props_probe {
            if let Some(props_ident) = input.props_ident {
                markers.push(quote! {
                    ::mires_react::__private::dom_props_probe_ty::<#props_ident>().marker()
                });
            }
        }

        let combined = fold_dom_markers(markers);
        clauses.push(quote! {
            ::mires_react::__private::eval_dom_probe(
                #[allow(
                    unreachable_code,
                    unused_variables,
                    unused_mut,
                    unused_parens,
                    dead_code,
                    clippy::all,
                    reason = "compile-time type probe for Direct-DOM text eligibility"
                )]
                || {
                    #(#probe_stmts)*
                    #combined
                }
            )
        });
    } else if include_props_probe {
        if let Some(props_ident) = input.props_ident {
            clauses.push(quote! {
                ::mires_react::__private::eval_dom_probe(|| {
                    ::mires_react::__private::dom_props_probe_ty::<#props_ident>().marker()
                })
            });
        }
    }

    for child_path in &analyzed.child_components {
        clauses.push(quote! { #child_path::__mires_dom_supported() });
    }

    if clauses.is_empty() {
        quote! { true }
    } else {
        quote! { #(#clauses)&&* }
    }
}

fn emit_list_probe_stmt(
    spec: &KeyedListSpec,
    out_stmts: &mut Vec<TokenStream>,
    outer_markers: &mut Vec<TokenStream>,
    next_marker: &mut usize,
) {
    let has_dyn = keyed_list_has_dyn_text(spec);
    let sunk = &spec.sunk_stmts;
    let cond_stmt = spec.guard_cond.as_ref().map(|c| quote! { let _ = #c; });
    let (for_pat, pat_bind) = split_for_loop_pat(&spec.pat);
    let iter = unwrap_for_iter_expr(&spec.iter_expr);

    let mut body_stmts: Vec<TokenStream> = Vec::new();
    let mut item_markers: Vec<TokenStream> = Vec::new();
    match &spec.item {
        KeyedItemSpec::Component(ci) => {
            for s in &ci.setup_stmts {
                body_stmts.push(quote! { #s });
            }
            let key_expr = emit_key_expr(&ci.key);
            let props_expr = emit_comp_props_expr(&ci.comp);
            body_stmts.push(quote! { let _ = #key_expr; });
            body_stmts.push(quote! { let _ = #props_expr; });
        }
        KeyedItemSpec::Html(hi) => {
            for s in &hi.setup_stmts {
                body_stmts.push(quote! { #s });
            }
            let key_expr = emit_key_expr(&hi.key);
            body_stmts.push(quote! { let _ = #key_expr; });
            emit_html_probe_stmts(&hi.root, &mut body_stmts, &mut item_markers, next_marker);
        }
    }

    if has_dyn {
        let m_ident = format_ident!("__mires_pm{}", *next_marker, span = Span::mixed_site());
        *next_marker += 1;
        let combined = fold_dom_markers(item_markers);
        let loop_eval = quote! {
            #cond_stmt
            let mut __mires_lm = ::core::option::Option::None;
            for #for_pat in #iter {
                #pat_bind
                #(#body_stmts)*
                __mires_lm = ::core::option::Option::Some(#combined);
            }
            ::core::option::Option::unwrap(__mires_lm)
        };
        let wrapped = if let Some(ww) = &spec.with_wrapper {
            let recv = &ww.recv;
            let borrow_pat = &ww.borrow_pat;
            let ww_setup = &ww.setup_stmts;
            quote! {
                #recv.with(|#borrow_pat| {
                    #(#ww_setup)*
                    #loop_eval
                })
            }
        } else {
            loop_eval
        };
        out_stmts.push(quote! {
            let #m_ident = {
                #(#sunk)*
                #wrapped
            };
        });
        outer_markers.push(quote! { #m_ident });
    } else {
        let loop_eval = quote! {
            #cond_stmt
            for #for_pat in #iter {
                #pat_bind
                #(#body_stmts)*
            }
        };
        let wrapped = if let Some(ww) = &spec.with_wrapper {
            let recv = &ww.recv;
            let borrow_pat = &ww.borrow_pat;
            let ww_setup = &ww.setup_stmts;
            quote! {
                #recv.with(|#borrow_pat| {
                    #(#ww_setup)*
                    #loop_eval
                });
            }
        } else {
            loop_eval
        };
        out_stmts.push(quote! {
            {
                #(#sunk)*
                #wrapped
            }
        });
    }
}

fn emit_html_probe_stmts(
    el: &DomHtmlEl,
    out_stmts: &mut Vec<TokenStream>,
    markers: &mut Vec<TokenStream>,
    next_marker: &mut usize,
) {
    for attr in &el.dyn_attrs {
        let check = match attr {
            DynAttr::Style(v) => {
                let expr = expr_from_attr_value(v);
                quote! { let _ = ::mires_react::__private::style_val(#expr); }
            }
            DynAttr::Class(e)
            | DynAttr::Title(e)
            | DynAttr::BoolAttr(_, e)
            | DynAttr::DataAriaAttr(_, e) => {
                quote! { let _ = ::mires_react::__private::prop_val(#e); }
            }
            DynAttr::InputValue(v)
            | DynAttr::InputChecked(v)
            | DynAttr::DefaultValue(v)
            | DynAttr::DefaultChecked(v)
            | DynAttr::Attr(_, v) => {
                let expr = expr_from_attr_value(v);
                quote! { let _ = ::mires_react::__private::prop_val(#expr); }
            }
        };
        out_stmts.push(check);
    }

    for ev in &el.events {
        let ev_val = emit_event_handler_val(ev);
        out_stmts.push(quote! { let _ = #ev_val; });
    }

    emit_children_probe_stmts(&el.children, out_stmts, markers, next_marker);
}

fn emit_children_probe_stmts(
    children: &[DomChild],
    out_stmts: &mut Vec<TokenStream>,
    markers: &mut Vec<TokenStream>,
    next_marker: &mut usize,
) {
    for child in children {
        match child {
            DomChild::Element(sub) => {
                emit_html_probe_stmts(sub, out_stmts, markers, next_marker);
            }
            DomChild::StaticText(_) | DomChild::TopKeyedListRef(_) => {}
            DomChild::DynText(expr) => {
                let m_ident =
                    format_ident!("__mires_pm{}", *next_marker, span = Span::mixed_site());
                *next_marker += 1;
                let ref_expr = emit_borrow_expr(expr);
                out_stmts.push(quote! {
                    let #m_ident = ::mires_react::__private::dom_text_probe(#ref_expr).marker();
                });
                markers.push(quote! { #m_ident });
            }
            DomChild::StaticComponent(comp) => {
                let props_expr = emit_comp_props_expr(comp);
                out_stmts.push(quote! { let _ = #props_expr; });
            }
            DomChild::KeyedList(spec) => {
                emit_list_probe_stmt(spec, out_stmts, markers, next_marker);
            }
            DomChild::If(spec) => {
                emit_if_probe_stmt(spec, out_stmts, markers, next_marker);
            }
        }
    }
}

fn emit_if_probe_stmt(
    spec: &DomIfSpec,
    out_stmts: &mut Vec<TokenStream>,
    markers: &mut Vec<TokenStream>,
    next_marker: &mut usize,
) {
    let mut br_marker_vars: Vec<Ident> = Vec::new();
    let mut match_arms: Vec<TokenStream> = Vec::new();
    for (bidx, branch) in spec.branches.iter().enumerate() {
        let mut b_stmts: Vec<TokenStream> = Vec::new();
        let mut b_markers: Vec<TokenStream> = Vec::new();
        if let Some(cond) = &branch.cond {
            b_stmts.push(quote! { let _: bool = #cond; });
        }
        emit_children_probe_stmts(&branch.children, &mut b_stmts, &mut b_markers, next_marker);
        let b_idx_u32 = bidx as u32;
        if !b_markers.is_empty() {
            let mv = format_ident!("__mires_ifm{}", *next_marker, span = Span::mixed_site());
            *next_marker += 1;
            let combined = fold_dom_markers(b_markers);
            br_marker_vars.push(mv.clone());
            match_arms.push(quote! {
                #b_idx_u32 => {
                    #(#b_stmts)*
                    #mv = #combined;
                    ::core::unreachable!()
                }
            });
        } else {
            match_arms.push(quote! {
                #b_idx_u32 => {
                    #(#b_stmts)*
                    ::core::unreachable!()
                }
            });
        }
    }

    if !br_marker_vars.is_empty() {
        let decls = br_marker_vars.iter().map(|mv| quote! { let #mv; });
        let combined = fold_dom_markers(br_marker_vars.iter().map(|mv| quote! { #mv }).collect());
        let out_m = format_ident!("__mires_pm{}", *next_marker, span = Span::mixed_site());
        *next_marker += 1;
        out_stmts.push(quote! {
            let #out_m = {
                #(#decls)*
                if false {
                    match 0_u32 {
                        #(#match_arms)*
                        _ => ::core::unreachable!(),
                    }
                } else {
                    ::core::unreachable!()
                }
                #combined
            };
        });
        markers.push(quote! { #out_m });
    } else {
        out_stmts.push(quote! {
            if false {
                match 0_u32 {
                    #(#match_arms)*
                    _ => ::core::unreachable!(),
                }
            }
        });
    }
}

fn emit_borrow_expr(expr: &Expr) -> TokenStream {
    match memo::unwrap_expr(expr) {
        Expr::Path(_) | Expr::Field(_) | Expr::Index(_) => quote! { &#expr },
        _ => quote! { &(#expr) },
    }
}

fn fold_dom_markers(markers: Vec<TokenStream>) -> TokenStream {
    let mut iter = markers.into_iter().rev();
    let Some(last) = iter.next() else {
        return quote! { ::mires_react::__private::DomTrue };
    };
    iter.fold(last, |acc, m| {
        quote! { ::mires_react::__private::DomPair(#m, #acc) }
    })
}

// ---------------------------------------------------------------------------------------------
// Phase 3: Static Template, Node Extraction & Slot Layout Planner
// ---------------------------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq)]
enum MountMode {
    RootIsland,
    ChildComponent,
    KeyedRow,
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum NodeHandle {
    Root,
    /// In `DomCtrl`: index for `ctrl.get_node(idx)`/`set_node(idx, node)`.
    /// In `KeyedRow` / `DomIf` branch: slot index inside the flat `entry` JS array.
    Indexed(u32),
    /// Parent DOM node passed into a `DomIf` branch as `__mires_if_parent`.
    IfParent,
}

struct TemplatePlan {
    /// Total slot count for `KeyedRow` (`entry[0..row_slot_count]`).
    row_slot_count: u32,
    /// Cleanups array slot in `entry` (KeyedRow with >=1 event only).
    row_cleanups_slot: Option<u32>,
    /// Controller init-flag slot (RootIsland only).
    init_flag_slot: Option<u32>,
    /// Keyed list instances (`top_list_id: Some(id)` for top-level Form A/B, `None` for inline Form C / nested).
    list_plans: Vec<KeyedListMountPlan>,
    /// Conditional `RsxChild::If` / local-if instances.
    if_plans: Vec<DomIfMountPlan>,
    /// Map from `top_list_id` -> index in `list_plans`.
    top_list_plan_idx: BTreeMap<usize, usize>,
    /// Static child components to mount on first patch / unmount on cleanup.
    static_children: Vec<StaticChildPlan>,
    /// Patch operations for this element tree (in DFS pre-order!).
    patch_ops: Vec<DomPatchOp>,
    /// Mount code statements (populating root / walking tree / setting nodes / binding events / creating lists).
    mount_stmts: TokenStream,
}

struct DomIfMountPlan {
    if_slot: u32,
    branch_plans: Vec<BranchPlan>,
}

struct BranchPlan {
    kind: BranchPlanKind,
}

enum BranchPlanKind {
    Empty,
    SingleStaticComponent(Box<ComponentElement>),
    General(Box<GeneralBranchPlan>),
}

struct GeneralBranchPlan {
    slot_count: u32,
    cleanups_slot: Option<u32>,
    /// Direct top-level `StaticComponent` children in this branch: `(child_slot, ch_var, el_var, comp)`.
    top_static_children: Vec<(u32, Ident, Ident, ComponentElement)>,
    /// Nested `StaticComponent` children inside HTML elements of this branch.
    nested_static_children: Vec<StaticChildPlan>,
    /// Keyed lists inside this branch: `(plan, is_direct_top_level)`.
    list_plans: Vec<(KeyedListMountPlan, bool)>,
    /// Nested `DomIf`s inside this branch: `(plan, is_direct_top_level)`.
    if_plans: Vec<(DomIfMountPlan, bool)>,
    /// Ordered top-level DOM node local idents packed into `nodes_arr` for `dom_if_set`.
    top_node_vars: Vec<Ident>,
    pre_entry_stmts: Vec<TokenStream>,
    slot_inits: Vec<(u32, TokenStream)>,
    row_inits: Vec<RowSlotInit>,
    event_inits: Vec<(Ident, String, u32)>,
    patch_ops: Vec<DomPatchOp>,
}

enum RowSlotInit {
    LocalVar(Ident),
    Undefined,
    False,
}

struct KeyedListMountPlan {
    list_slot: u32,
    was_open_slot: Option<u32>,
    /// Unmount JS value expression (`JsValue::null()` or `js_once(|| JsFn)`).
    unmount_fn_expr: TokenStream,
}

struct StaticChildPlan {
    child_slot: u32,
    comp_path: Path,
}

enum DomPatchOp {
    Attr {
        node: NodeHandle,
        is_svg: bool,
        prev_slot: Option<u32>,
        attr: DynAttr,
    },
    Text {
        node: NodeHandle,
        prev_slot: u32,
        expr: Expr,
    },
    Event {
        handler_slot: u32,
        event: DomEvent,
    },
    StaticChild {
        child_slot: u32,
        parent_node: NodeHandle,
        placeholder_node: NodeHandle,
        comp: Box<ComponentElement>,
    },
    InlineKeyedList {
        plan_idx: usize,
        spec: Box<KeyedListSpec>,
    },
    DomIf {
        plan_idx: usize,
        parent_node: Option<NodeHandle>,
        spec: Box<DomIfSpec>,
    },
}

struct SlotCounter {
    next_ctrl_node: u32,
    next_slot: u32,
    row_inits: Vec<RowSlotInit>,
    reset_ctrl_slots: Vec<u32>,
    is_row: bool,
}

impl SlotCounter {
    fn new_ctrl(state_count: u32) -> Self {
        Self {
            next_ctrl_node: 0,
            next_slot: state_count,
            row_inits: Vec::new(),
            reset_ctrl_slots: Vec::new(),
            is_row: false,
        }
    }

    fn new_row(root_var: Ident) -> Self {
        Self {
            next_ctrl_node: 0,
            next_slot: 1,
            row_inits: vec![RowSlotInit::LocalVar(root_var)],
            reset_ctrl_slots: Vec::new(),
            is_row: true,
        }
    }

    fn new_branch() -> Self {
        Self {
            next_ctrl_node: 0,
            next_slot: 0,
            row_inits: Vec::new(),
            reset_ctrl_slots: Vec::new(),
            is_row: true,
        }
    }

    fn alloc_node(&mut self, var: Ident) -> NodeHandle {
        if self.is_row {
            let slot = self.next_slot;
            self.next_slot += 1;
            self.row_inits.push(RowSlotInit::LocalVar(var));
            NodeHandle::Indexed(slot)
        } else {
            let idx = self.next_ctrl_node;
            self.next_ctrl_node += 1;
            NodeHandle::Indexed(idx)
        }
    }

    fn alloc_slot(&mut self, row_init: RowSlotInit, reset_on_remount: bool) -> u32 {
        let slot = self.next_slot;
        self.next_slot += 1;
        if self.is_row {
            self.row_inits.push(row_init);
        } else if reset_on_remount {
            self.reset_ctrl_slots.push(slot);
        }
        slot
    }
}

/// Tree node representation used to serialize template HTML and emit minimal DOM navigation.
struct NavNode {
    kind: NavKind,
    local_var: Ident,
    /// Whether this node needs a saved `NodeHandle` in `ctrl` / `entry` (or is used as a parent/anchor/insert_after ref).
    needs_extract: bool,
    /// Whether this node needs a saved handle in `ctrl.set_node` / `entry[slot]`.
    saved_handle: Option<NodeHandle>,
    /// Index among template children of parent (`None` if created via `dom_insert_after` or direct-create).
    template_idx: Option<usize>,
    /// Children in order.
    children: Vec<NavNode>,
    /// Post-walk `dom_insert_after` text nodes in this element: `(prev_var, initial_text, new_var, saved_handle)`.
    insert_afters: Vec<(Ident, String, Ident, Option<NodeHandle>)>,
    /// Lists created inside this element: `(list_slot, parent_var, anchor_var_opt)`.
    lists_here: Vec<(u32, Ident, Option<Ident>)>,
    /// Conditionals created inside this element: `(if_slot, parent_var, anchor_var)`.
    ifs_here: Vec<(u32, Ident, Ident)>,
    /// Events bound directly on this node during mount: `(node_var, react_name, handler_slot)`.
    events_here: Vec<(Ident, String, u32)>,
    /// Static attrs to apply imperatively on mount (RootIsland root or DirectCreate elements).
    imperative_attrs: Vec<(Ident, bool, StaticAttr)>,
}

enum NavKind {
    Element,
    StaticText(String),
    DynText,
    StaticCompPlaceholder,
    AnchorPlaceholder,
}

impl NavNode {
    fn leaf(
        kind: NavKind,
        local_var: Ident,
        needs_extract: bool,
        saved_handle: Option<NodeHandle>,
        template_idx: Option<usize>,
    ) -> Self {
        Self {
            kind,
            local_var,
            needs_extract,
            saved_handle,
            template_idx,
            children: Vec::new(),
            insert_afters: Vec::new(),
            lists_here: Vec::new(),
            ifs_here: Vec::new(),
            events_here: Vec::new(),
            imperative_attrs: Vec::new(),
        }
    }

    fn has_any_work(&self) -> bool {
        self.needs_extract
            || !self.events_here.is_empty()
            || !self.lists_here.is_empty()
            || !self.ifs_here.is_empty()
            || !self.insert_afters.is_empty()
            || !self.imperative_attrs.is_empty()
            || matches!(self.kind, NavKind::AnchorPlaceholder)
            || self.children.iter().any(Self::has_any_work)
    }
}

struct PlanBuilder<'a> {
    mode: MountMode,
    top_lists: &'a [KeyedListSpec],
    slots: SlotCounter,
    next_var: usize,
    list_plans: Vec<KeyedListMountPlan>,
    if_plans: Vec<DomIfMountPlan>,
    top_list_plan_idx: BTreeMap<usize, usize>,
    static_children: Vec<StaticChildPlan>,
    patch_ops: Vec<DomPatchOp>,
    /// Pre-allocated event handler slots (`state_count .. state_count + event_count`) for Ctrl mode.
    ctrl_event_slots: Vec<u32>,
    next_event_slot_cursor: usize,
}

impl<'a> PlanBuilder<'a> {
    fn fresh_var(&mut self, prefix: &str) -> Ident {
        let id = format_ident!(
            "__mires_{prefix}{}",
            self.next_var,
            span = Span::mixed_site()
        );
        self.next_var += 1;
        id
    }

    fn alloc_event_slot(&mut self) -> u32 {
        if self.mode == MountMode::KeyedRow {
            self.slots.alloc_slot(RowSlotInit::Undefined, false)
        } else {
            let s = self.ctrl_event_slots[self.next_event_slot_cursor];
            self.next_event_slot_cursor += 1;
            s
        }
    }

    fn alloc_list_unmount_expr(&self, spec: &KeyedListSpec) -> TokenStream {
        match &spec.item {
            KeyedItemSpec::Component(ci) => {
                let path = &ci.comp.path;
                quote! {
                    ::mires_react::__private::mires::js_once(|| {
                        ::mires_react::__private::mires::JsFn::<
                            (::mires_react::__private::mires::JsValue,),
                            (),
                        >::new(|__mires_e: ::mires_react::__private::mires::JsValue| {
                            #path::__mires_dom_unmount(
                                ::mires_react::__private::DomCtrl::from_raw(__mires_e),
                            );
                        })
                        .as_value()
                    })
                }
            }
            KeyedItemSpec::Html(hi) => {
                let sub_plan = build_tree_plan(&hi.root, MountMode::KeyedRow, 0, &[]);
                emit_row_unmount_fn_expr(&sub_plan)
            }
        }
    }
}

fn count_events_in_html(el: &DomHtmlEl) -> u32 {
    let mut n = el.events.len() as u32;
    for c in &el.children {
        if let DomChild::Element(sub) = c {
            n += count_events_in_html(sub);
        }
    }
    n
}

fn element_can_direct_create(el: &DomHtmlEl) -> bool {
    !el.children
        .iter()
        .any(|c| matches!(c, DomChild::Element(_) | DomChild::StaticComponent(_)))
}

fn build_tree_plan(
    root: &DomHtmlEl,
    mode: MountMode,
    state_count: u32,
    top_lists: &[KeyedListSpec],
) -> TemplatePlan {
    let root_var = Ident::new("__mires_root", Span::mixed_site());
    let mut slots = if mode == MountMode::KeyedRow {
        SlotCounter::new_row(root_var.clone())
    } else {
        SlotCounter::new_ctrl(state_count)
    };

    // Reserve event handler slots immediately after state_slots for DomCtrl modes.
    let mut ctrl_event_slots = Vec::new();
    let init_flag_slot = if mode != MountMode::KeyedRow {
        let ev_count = count_events_in_html(root);
        for _ in 0..ev_count {
            ctrl_event_slots.push(slots.alloc_slot(RowSlotInit::Undefined, false));
        }
        if mode == MountMode::RootIsland {
            Some(slots.alloc_slot(RowSlotInit::Undefined, false))
        } else {
            None
        }
    } else {
        None
    };

    let row_cleanups_slot = if mode == MountMode::KeyedRow && count_events_in_html(root) > 0 {
        let cleanups_var = Ident::new("__mires_cleanups", Span::call_site());
        Some(slots.alloc_slot(RowSlotInit::LocalVar(cleanups_var), false))
    } else {
        None
    };

    let direct_create = element_can_direct_create(root);
    let mut builder = PlanBuilder {
        mode,
        top_lists,
        slots,
        next_var: 0,
        list_plans: Vec::new(),
        if_plans: Vec::new(),
        top_list_plan_idx: BTreeMap::new(),
        static_children: Vec::new(),
        patch_ops: Vec::new(),
        ctrl_event_slots,
        next_event_slot_cursor: 0,
    };

    let mut template_html = String::new();
    let nav_root = if direct_create {
        plan_direct_create_root(&mut builder, root, root_var)
    } else if mode == MountMode::RootIsland && root.tag == "svg" {
        plan_svg_root_island(&mut builder, root, root_var)
    } else {
        let serialize_root_wrapper = mode != MountMode::RootIsland;
        plan_template_element(
            &mut builder,
            root,
            true,
            serialize_root_wrapper,
            root_var,
            &mut template_html,
        )
    };

    let mount_stmts = emit_mount_stmts(
        mode,
        direct_create,
        root,
        &template_html,
        &nav_root,
        row_cleanups_slot,
        init_flag_slot,
        &builder.slots.reset_ctrl_slots,
        &builder.slots.row_inits,
    );

    TemplatePlan {
        row_slot_count: builder.slots.next_slot,
        row_cleanups_slot,
        init_flag_slot,
        list_plans: builder.list_plans,
        if_plans: builder.if_plans,
        top_list_plan_idx: builder.top_list_plan_idx,
        static_children: builder.static_children,
        patch_ops: builder.patch_ops,
        mount_stmts,
    }
}

fn plan_direct_create_root(b: &mut PlanBuilder<'_>, el: &DomHtmlEl, root_var: Ident) -> NavNode {
    let mut node = NavNode {
        kind: NavKind::Element,
        local_var: root_var.clone(),
        needs_extract: true,
        saved_handle: Some(NodeHandle::Root),
        template_idx: None,
        children: Vec::new(),
        insert_afters: Vec::new(),
        lists_here: Vec::new(),
        ifs_here: Vec::new(),
        events_here: Vec::new(),
        imperative_attrs: el
            .static_attrs
            .iter()
            .map(|a| (root_var.clone(), el.is_svg, clone_static_attr(a)))
            .collect(),
    };

    register_element_attrs_and_events(b, el, NodeHandle::Root, &root_var, &mut node.events_here);

    // Direct-create children: create static/dyn text nodes and any needed anchors in exact order.
    let mut child_anchor_vars: Vec<Option<Ident>> = vec![None; el.children.len()];
    for (idx, child) in el.children.iter().enumerate() {
        match child {
            DomChild::StaticText(s) => {
                let tv = b.fresh_var("st");
                child_anchor_vars[idx] = Some(tv.clone());
                node.children.push(NavNode::leaf(
                    NavKind::StaticText(s.clone()),
                    tv,
                    false,
                    None,
                    None,
                ));
            }
            DomChild::DynText(expr) => {
                let tv = b.fresh_var("dt");
                let handle = b.slots.alloc_node(tv.clone());
                let prev_slot = b.slots.alloc_slot(RowSlotInit::Undefined, true);
                b.patch_ops.push(DomPatchOp::Text {
                    node: handle,
                    prev_slot,
                    expr: expr.clone(),
                });
                child_anchor_vars[idx] = Some(tv.clone());
                node.children.push(NavNode::leaf(
                    NavKind::DynText,
                    tv,
                    true,
                    Some(handle),
                    None,
                ));
            }
            DomChild::KeyedList(_) | DomChild::TopKeyedListRef(_) => {
                let next_needs_anchor = matches!(
                    el.children.get(idx + 1),
                    Some(DomChild::KeyedList(_) | DomChild::TopKeyedListRef(_) | DomChild::If(_))
                );
                if next_needs_anchor {
                    let anc = b.fresh_var("anc");
                    child_anchor_vars[idx] = Some(anc.clone());
                    node.children.push(NavNode::leaf(
                        NavKind::AnchorPlaceholder,
                        anc,
                        true,
                        None,
                        None,
                    ));
                }
            }
            DomChild::If(spec) => {
                let anc = b.fresh_var("anc");
                node.children.push(NavNode::leaf(
                    NavKind::AnchorPlaceholder,
                    anc.clone(),
                    true,
                    None,
                    None,
                ));
                let parent_handle = if_spec_needs_parent(spec).then_some(NodeHandle::Root);
                register_dom_if(b, spec, &root_var, anc, parent_handle, &mut node.ifs_here);
            }
            DomChild::Element(_) | DomChild::StaticComponent(_) => {
                unreachable!("direct_create excludes static elements and components");
            }
        }
    }

    // Wire KeyedLists with their end anchors.
    for (idx, child) in el.children.iter().enumerate() {
        match child {
            DomChild::KeyedList(spec) => {
                let anchor_var = child_anchor_vars[idx].clone().or_else(|| {
                    el.children
                        .get(idx + 1)
                        .and_then(|_| child_anchor_vars[idx + 1].clone())
                });
                register_keyed_list(b, None, spec, &root_var, anchor_var, &mut node.lists_here);
            }
            DomChild::TopKeyedListRef(top_id) => {
                let anchor_var = child_anchor_vars[idx].clone().or_else(|| {
                    el.children
                        .get(idx + 1)
                        .and_then(|_| child_anchor_vars[idx + 1].clone())
                });
                let spec = &b.top_lists[*top_id];
                register_keyed_list(
                    b,
                    Some(*top_id),
                    spec,
                    &root_var,
                    anchor_var,
                    &mut node.lists_here,
                );
            }
            _ => {}
        }
    }

    node
}

fn plan_svg_root_island(b: &mut PlanBuilder<'_>, el: &DomHtmlEl, root_var: Ident) -> NavNode {
    // Root island with `<svg>` tag: React owns the `<svg>` host element; each direct child is
    // created in the SVG namespace individually and appended to `host_el`.
    let mut node = NavNode {
        kind: NavKind::Element,
        local_var: root_var.clone(),
        needs_extract: true,
        saved_handle: Some(NodeHandle::Root),
        template_idx: None,
        children: Vec::new(),
        insert_afters: Vec::new(),
        lists_here: Vec::new(),
        ifs_here: Vec::new(),
        events_here: Vec::new(),
        imperative_attrs: el
            .static_attrs
            .iter()
            .map(|a| (root_var.clone(), true, clone_static_attr(a)))
            .collect(),
    };
    register_element_attrs_and_events(b, el, NodeHandle::Root, &root_var, &mut node.events_here);

    let mut child_node_vars: Vec<Option<Ident>> = vec![None; el.children.len()];
    let mut pending_lists: Vec<(usize, Option<usize>, Option<Ident>)> = Vec::new();

    for (idx, child) in el.children.iter().enumerate() {
        match child {
            DomChild::Element(sub) => {
                let cv = b.fresh_var("svgc");
                child_node_vars[idx] = Some(cv.clone());
                let mut sub_html = String::new();
                let sub_nav = plan_template_element(b, sub, false, true, cv.clone(), &mut sub_html);
                let _ = sub_html;
                node.children.push(sub_nav);
            }
            DomChild::StaticText(s) => {
                let tv = b.fresh_var("st");
                child_node_vars[idx] = Some(tv.clone());
                node.children.push(NavNode::leaf(
                    NavKind::StaticText(s.clone()),
                    tv,
                    false,
                    None,
                    None,
                ));
            }
            DomChild::DynText(expr) => {
                let tv = b.fresh_var("dt");
                let handle = b.slots.alloc_node(tv.clone());
                let prev_slot = b.slots.alloc_slot(RowSlotInit::Undefined, true);
                b.patch_ops.push(DomPatchOp::Text {
                    node: handle,
                    prev_slot,
                    expr: expr.clone(),
                });
                child_node_vars[idx] = Some(tv.clone());
                node.children.push(NavNode::leaf(
                    NavKind::DynText,
                    tv,
                    true,
                    Some(handle),
                    None,
                ));
            }
            DomChild::StaticComponent(comp) => {
                let ph = b.fresh_var("ph");
                let ph_handle = b.slots.alloc_node(ph.clone());
                let child_slot = b.slots.alloc_slot(RowSlotInit::Undefined, true);
                b.static_children.push(StaticChildPlan {
                    child_slot,
                    comp_path: comp.path.clone(),
                });
                b.patch_ops.push(DomPatchOp::StaticChild {
                    child_slot,
                    parent_node: NodeHandle::Root,
                    placeholder_node: ph_handle,
                    comp: Box::new(clone_component_el(comp)),
                });
                node.children.push(NavNode::leaf(
                    NavKind::StaticCompPlaceholder,
                    ph,
                    true,
                    Some(ph_handle),
                    None,
                ));
            }
            DomChild::KeyedList(_) | DomChild::TopKeyedListRef(_) => {
                let needs_anchor = matches!(
                    el.children.get(idx + 1),
                    Some(
                        DomChild::KeyedList(_)
                            | DomChild::TopKeyedListRef(_)
                            | DomChild::StaticComponent(_)
                            | DomChild::If(_)
                    )
                );
                let explicit_anc = if needs_anchor {
                    let anc = b.fresh_var("anc");
                    node.children.push(NavNode::leaf(
                        NavKind::AnchorPlaceholder,
                        anc.clone(),
                        true,
                        None,
                        None,
                    ));
                    Some(anc)
                } else {
                    None
                };
                let top_id = match child {
                    DomChild::TopKeyedListRef(id) => Some(*id),
                    _ => None,
                };
                pending_lists.push((idx, top_id, explicit_anc));
            }
            DomChild::If(spec) => {
                let anc = b.fresh_var("anc");
                node.children.push(NavNode::leaf(
                    NavKind::AnchorPlaceholder,
                    anc.clone(),
                    true,
                    None,
                    None,
                ));
                let parent_handle = if_spec_needs_parent(spec).then_some(NodeHandle::Root);
                register_dom_if(b, spec, &root_var, anc, parent_handle, &mut node.ifs_here);
            }
        }
    }

    for (idx, top_id, explicit_anc) in pending_lists {
        let anchor_var = explicit_anc.or_else(|| {
            el.children
                .get(idx + 1)
                .and_then(|_| child_node_vars[idx + 1].clone())
        });
        match top_id {
            Some(tid) => {
                let spec = &b.top_lists[tid];
                register_keyed_list(
                    b,
                    Some(tid),
                    spec,
                    &root_var,
                    anchor_var,
                    &mut node.lists_here,
                );
            }
            None => {
                if let DomChild::KeyedList(spec) = &el.children[idx] {
                    register_keyed_list(b, None, spec, &root_var, anchor_var, &mut node.lists_here);
                }
            }
        }
    }

    node
}

fn plan_template_element(
    b: &mut PlanBuilder<'_>,
    el: &DomHtmlEl,
    is_root: bool,
    serialize_self: bool,
    el_var: Ident,
    html: &mut String,
) -> NavNode {
    let needs_self_handle = !el.dyn_attrs.is_empty()
        || el.children.iter().any(|c| {
            matches!(c, DomChild::StaticComponent(_))
                || matches!(c, DomChild::If(spec) if if_spec_needs_parent(spec))
        });
    let needs_self_var = is_root
        || needs_self_handle
        || !el.events.is_empty()
        || el.children.iter().any(|c| {
            matches!(
                c,
                DomChild::KeyedList(_) | DomChild::TopKeyedListRef(_) | DomChild::If(_)
            )
        });

    let self_handle = if is_root {
        Some(NodeHandle::Root)
    } else if needs_self_handle {
        Some(b.slots.alloc_node(el_var.clone()))
    } else {
        None
    };

    if serialize_self {
        html.push('<');
        html.push_str(&el.tag);
        for sa in &el.static_attrs {
            write_static_attr_html(sa, html);
        }
        html.push('>');
    }

    let mut nav = NavNode {
        kind: NavKind::Element,
        local_var: el_var.clone(),
        needs_extract: needs_self_var,
        saved_handle: self_handle,
        template_idx: None,
        children: Vec::new(),
        insert_afters: Vec::new(),
        lists_here: Vec::new(),
        ifs_here: Vec::new(),
        events_here: Vec::new(),
        imperative_attrs: if !serialize_self {
            el.static_attrs
                .iter()
                .map(|a| (el_var.clone(), el.is_svg, clone_static_attr(a)))
                .collect()
        } else {
            Vec::new()
        },
    };

    if let Some(h) = self_handle {
        register_element_attrs_and_events(b, el, h, &el_var, &mut nav.events_here);
    } else if !el.events.is_empty() {
        register_element_events_only(b, el, &el_var, &mut nav.events_here);
    }

    if !el.is_svg && ssr::is_void_html_tag(&el.tag) {
        return nav;
    }

    // Track template child indices, adjacent text runs, and list anchors.
    let mut next_tmpl_idx = 0usize;
    let mut prev_tmpl_was_text = false;
    let mut last_text_var: Option<Ident> = None;
    let mut child_stable_var: Vec<Option<Ident>> = vec![None; el.children.len()];
    let mut pending_lists: Vec<(usize, Option<usize>, Option<Ident>)> = Vec::new();

    for (idx, child) in el.children.iter().enumerate() {
        match child {
            DomChild::Element(sub) => {
                let cv = b.fresh_var("el");
                let mut sub_nav = plan_template_element(b, sub, false, true, cv.clone(), html);
                sub_nav.template_idx = Some(next_tmpl_idx);
                next_tmpl_idx += 1;
                prev_tmpl_was_text = false;
                last_text_var = None;
                child_stable_var[idx] = Some(cv);
                nav.children.push(sub_nav);
            }
            DomChild::StaticText(s) => {
                let tv = b.fresh_var("st");
                let next_is_text = matches!(
                    el.children.get(idx + 1),
                    Some(DomChild::StaticText(_) | DomChild::DynText(_))
                );
                let prev_is_list = idx > 0
                    && matches!(
                        el.children[idx - 1],
                        DomChild::KeyedList(_) | DomChild::TopKeyedListRef(_)
                    );
                if prev_tmpl_was_text {
                    let prev_v = last_text_var
                        .clone()
                        .expect("invariant: prev_tmpl_was_text implies last_text_var");
                    mark_nav_var_extracted(&mut nav.children, &prev_v);
                    nav.needs_extract = true;
                    nav.insert_afters
                        .push((prev_v, s.clone(), tv.clone(), None));
                    child_stable_var[idx] = Some(tv.clone());
                    last_text_var = Some(tv);
                } else {
                    html.push_str(&ssr::escape_html_static(s));
                    let tmpl_idx = next_tmpl_idx;
                    next_tmpl_idx += 1;
                    prev_tmpl_was_text = true;
                    last_text_var = Some(tv.clone());
                    child_stable_var[idx] = Some(tv.clone());
                    nav.children.push(NavNode::leaf(
                        NavKind::StaticText(s.clone()),
                        tv,
                        next_is_text || prev_is_list,
                        None,
                        Some(tmpl_idx),
                    ));
                }
            }
            DomChild::DynText(expr) => {
                let tv = b.fresh_var("dt");
                let handle = b.slots.alloc_node(tv.clone());
                let prev_slot = b.slots.alloc_slot(RowSlotInit::Undefined, true);
                b.patch_ops.push(DomPatchOp::Text {
                    node: handle,
                    prev_slot,
                    expr: expr.clone(),
                });
                if prev_tmpl_was_text {
                    let prev_v = last_text_var
                        .clone()
                        .expect("invariant: prev_tmpl_was_text implies last_text_var");
                    mark_nav_var_extracted(&mut nav.children, &prev_v);
                    nav.needs_extract = true;
                    nav.insert_afters
                        .push((prev_v, String::new(), tv.clone(), Some(handle)));
                    child_stable_var[idx] = Some(tv.clone());
                    last_text_var = Some(tv);
                } else {
                    html.push(' ');
                    let tmpl_idx = next_tmpl_idx;
                    next_tmpl_idx += 1;
                    prev_tmpl_was_text = true;
                    last_text_var = Some(tv.clone());
                    child_stable_var[idx] = Some(tv.clone());
                    nav.children.push(NavNode::leaf(
                        NavKind::DynText,
                        tv,
                        true,
                        Some(handle),
                        Some(tmpl_idx),
                    ));
                }
            }
            DomChild::StaticComponent(comp) => {
                let ph = b.fresh_var("ph");
                let ph_handle = b.slots.alloc_node(ph.clone());
                let child_slot = b.slots.alloc_slot(RowSlotInit::Undefined, true);
                let parent_handle =
                    self_handle.expect("invariant: parent of static component has handle");
                b.static_children.push(StaticChildPlan {
                    child_slot,
                    comp_path: comp.path.clone(),
                });
                b.patch_ops.push(DomPatchOp::StaticChild {
                    child_slot,
                    parent_node: parent_handle,
                    placeholder_node: ph_handle,
                    comp: Box::new(clone_component_el(comp)),
                });
                html.push_str("<!---->");
                let tmpl_idx = next_tmpl_idx;
                next_tmpl_idx += 1;
                prev_tmpl_was_text = false;
                last_text_var = None;
                nav.children.push(NavNode::leaf(
                    NavKind::StaticCompPlaceholder,
                    ph,
                    true,
                    Some(ph_handle),
                    Some(tmpl_idx),
                ));
            }
            DomChild::KeyedList(_) | DomChild::TopKeyedListRef(_) => {
                let needs_anchor = matches!(
                    el.children.get(idx + 1),
                    Some(
                        DomChild::KeyedList(_)
                            | DomChild::TopKeyedListRef(_)
                            | DomChild::StaticComponent(_)
                            | DomChild::If(_)
                    )
                );
                let explicit_anc = if needs_anchor {
                    let anc = b.fresh_var("anc");
                    html.push_str("<!---->");
                    let tmpl_idx = next_tmpl_idx;
                    next_tmpl_idx += 1;
                    prev_tmpl_was_text = false;
                    last_text_var = None;
                    nav.needs_extract = true;
                    nav.children.push(NavNode::leaf(
                        NavKind::AnchorPlaceholder,
                        anc.clone(),
                        true,
                        None,
                        Some(tmpl_idx),
                    ));
                    Some(anc)
                } else {
                    None
                };
                let top_id = match child {
                    DomChild::TopKeyedListRef(id) => Some(*id),
                    _ => None,
                };
                pending_lists.push((idx, top_id, explicit_anc));
            }
            DomChild::If(spec) => {
                let anc = b.fresh_var("anc");
                html.push_str("<!---->");
                let tmpl_idx = next_tmpl_idx;
                next_tmpl_idx += 1;
                prev_tmpl_was_text = false;
                last_text_var = None;
                nav.needs_extract = true;
                nav.children.push(NavNode::leaf(
                    NavKind::AnchorPlaceholder,
                    anc.clone(),
                    true,
                    None,
                    Some(tmpl_idx),
                ));
                let parent_handle = if if_spec_needs_parent(spec) {
                    Some(self_handle.expect("invariant: parent of DomIf needing parent has handle"))
                } else {
                    None
                };
                register_dom_if(b, spec, &el_var, anc, parent_handle, &mut nav.ifs_here);
            }
        }
    }

    // Ensure any stable sibling used as a list's `end_anchor` is extracted during mount walk!
    wire_pending_template_lists(b, el, &el_var, &child_stable_var, pending_lists, &mut nav);

    if serialize_self {
        html.push_str("</");
        html.push_str(&el.tag);
        html.push('>');
    }

    nav
}

fn wire_pending_template_lists(
    b: &mut PlanBuilder<'_>,
    el: &DomHtmlEl,
    el_var: &Ident,
    child_stable_var: &[Option<Ident>],
    pending_lists: Vec<(usize, Option<usize>, Option<Ident>)>,
    nav: &mut NavNode,
) {
    for (idx, top_id, explicit_anc) in pending_lists {
        let anchor_var = if let Some(a) = explicit_anc {
            Some(a)
        } else if let Some(Some(next_v)) = el
            .children
            .get(idx + 1)
            .and_then(|_| child_stable_var.get(idx + 1))
        {
            mark_nav_var_extracted(&mut nav.children, next_v);
            Some(next_v.clone())
        } else {
            None
        };
        match top_id {
            Some(tid) => {
                let spec = &b.top_lists[tid];
                register_keyed_list(b, Some(tid), spec, el_var, anchor_var, &mut nav.lists_here);
            }
            None => {
                if let DomChild::KeyedList(spec) = &el.children[idx] {
                    register_keyed_list(b, None, spec, el_var, anchor_var, &mut nav.lists_here);
                }
            }
        }
    }
}

fn mark_nav_var_extracted(children: &mut [NavNode], target: &Ident) {
    for c in children {
        if &c.local_var == target {
            c.needs_extract = true;
            return;
        }
    }
}

fn register_element_attrs_and_events(
    b: &mut PlanBuilder<'_>,
    el: &DomHtmlEl,
    handle: NodeHandle,
    el_var: &Ident,
    events_here: &mut Vec<(Ident, String, u32)>,
) {
    for attr in &el.dyn_attrs {
        let needs_prev = !matches!(
            attr,
            DynAttr::InputValue(_)
                | DynAttr::InputChecked(_)
                | DynAttr::DefaultValue(_)
                | DynAttr::DefaultChecked(_)
        );
        let prev_slot = if needs_prev {
            Some(b.slots.alloc_slot(RowSlotInit::Undefined, true))
        } else {
            None
        };
        b.patch_ops.push(DomPatchOp::Attr {
            node: handle,
            is_svg: el.is_svg,
            prev_slot,
            attr: clone_dyn_attr(attr),
        });
    }
    register_element_events_only(b, el, el_var, events_here);
}

fn register_element_events_only(
    b: &mut PlanBuilder<'_>,
    el: &DomHtmlEl,
    el_var: &Ident,
    events_here: &mut Vec<(Ident, String, u32)>,
) {
    for ev in &el.events {
        let handler_slot = b.alloc_event_slot();
        events_here.push((el_var.clone(), ev.js_name.clone(), handler_slot));
        b.patch_ops.push(DomPatchOp::Event {
            handler_slot,
            event: DomEvent {
                js_name: ev.js_name.clone(),
                event_kind: ev.event_kind,
                handler: ev.handler.clone(),
            },
        });
    }
}

fn register_keyed_list(
    b: &mut PlanBuilder<'_>,
    top_id: Option<usize>,
    spec: &KeyedListSpec,
    parent_var: &Ident,
    anchor_var: Option<Ident>,
    lists_here: &mut Vec<(u32, Ident, Option<Ident>)>,
) {
    let list_var = b.fresh_var("kl");
    let list_slot = b.slots.alloc_slot(RowSlotInit::LocalVar(list_var), false);
    let was_open_slot = if spec.guard_cond.is_some() && spec.with_wrapper.is_none() {
        Some(b.slots.alloc_slot(RowSlotInit::False, true))
    } else {
        None
    };
    let unmount_fn_expr = b.alloc_list_unmount_expr(spec);
    let plan_idx = b.list_plans.len();
    b.list_plans.push(KeyedListMountPlan {
        list_slot,
        was_open_slot,
        unmount_fn_expr,
    });
    lists_here.push((list_slot, parent_var.clone(), anchor_var));
    if let Some(tid) = top_id {
        b.top_list_plan_idx.insert(tid, plan_idx);
    } else {
        b.patch_ops.push(DomPatchOp::InlineKeyedList {
            plan_idx,
            spec: Box::new(clone_keyed_list_spec(spec)),
        });
    }
}

fn if_spec_needs_parent(spec: &DomIfSpec) -> bool {
    spec.branches.iter().any(|b| {
        b.children
            .iter()
            .any(|c| matches!(c, DomChild::KeyedList(_) | DomChild::If(_)))
    })
}

fn register_dom_if(
    b: &mut PlanBuilder<'_>,
    spec: &DomIfSpec,
    parent_var: &Ident,
    anchor_var: Ident,
    parent_node: Option<NodeHandle>,
    ifs_here: &mut Vec<(u32, Ident, Ident)>,
) {
    let if_var = b.fresh_var("if");
    let if_slot = b.slots.alloc_slot(RowSlotInit::LocalVar(if_var), false);
    let branch_plans: Vec<BranchPlan> = spec
        .branches
        .iter()
        .map(|br| build_branch_plan(&br.children))
        .collect();
    let plan_idx = b.if_plans.len();
    b.if_plans.push(DomIfMountPlan {
        if_slot,
        branch_plans,
    });
    ifs_here.push((if_slot, parent_var.clone(), anchor_var));
    b.patch_ops.push(DomPatchOp::DomIf {
        plan_idx,
        parent_node,
        spec: Box::new(clone_dom_if_spec(spec)),
    });
}

fn count_events_in_children(children: &[DomChild]) -> u32 {
    let mut n = 0u32;
    for c in children {
        if let DomChild::Element(el) = c {
            n += count_events_in_html(el);
        }
    }
    n
}

fn build_branch_plan(children: &[DomChild]) -> BranchPlan {
    match children {
        [] => BranchPlan {
            kind: BranchPlanKind::Empty,
        },
        [DomChild::StaticComponent(comp)] => BranchPlan {
            kind: BranchPlanKind::SingleStaticComponent(Box::new(clone_component_el(comp))),
        },
        _ => BranchPlan {
            kind: BranchPlanKind::General(Box::new(build_general_branch_plan(children))),
        },
    }
}

fn build_general_branch_plan(children: &[DomChild]) -> GeneralBranchPlan {
    let mut slots = SlotCounter::new_branch();
    let cleanups_slot = if count_events_in_children(children) > 0 {
        let cleanups_var = Ident::new("__mires_cleanups", Span::call_site());
        Some(slots.alloc_slot(RowSlotInit::LocalVar(cleanups_var), false))
    } else {
        None
    };

    let mut b = PlanBuilder {
        mode: MountMode::KeyedRow,
        top_lists: &[],
        slots,
        next_var: 0,
        list_plans: Vec::new(),
        if_plans: Vec::new(),
        top_list_plan_idx: BTreeMap::new(),
        static_children: Vec::new(),
        patch_ops: Vec::new(),
        ctrl_event_slots: Vec::new(),
        next_event_slot_cursor: 0,
    };

    let mut top_node_vars: Vec<Ident> = Vec::new();
    let mut top_static_children: Vec<(u32, Ident, Ident, ComponentElement)> = Vec::new();
    let mut pre_entry_stmts: Vec<TokenStream> = Vec::new();
    let mut slot_inits: Vec<(u32, TokenStream)> = Vec::new();
    let mut event_inits: Vec<(Ident, String, u32)> = Vec::new();
    let mut list_is_direct: Vec<bool> = Vec::new();
    let mut if_is_direct: Vec<bool> = Vec::new();

    for child in children {
        match child {
            DomChild::Element(el) => {
                let ev = b.fresh_var("el");
                top_node_vars.push(ev.clone());
                if element_can_direct_create(el) {
                    plan_direct_create_branch_element(
                        &mut b,
                        el,
                        ev,
                        &mut pre_entry_stmts,
                        &mut slot_inits,
                        &mut event_inits,
                    );
                } else {
                    let mut html = String::new();
                    let nav = plan_template_element(&mut b, el, false, true, ev.clone(), &mut html);
                    if el.is_svg && el.tag != "svg" {
                        pre_entry_stmts.push(quote! {
                            let #ev = ::mires_react::__private::dom_clone_svg_root(
                                ::mires_react::__private::mires::js_once(|| {
                                    ::mires_react::__private::dom_template_svg(#html)
                                }),
                            );
                        });
                    } else {
                        pre_entry_stmts.push(quote! {
                            let #ev = ::mires_react::__private::dom_clone_root(
                                ::mires_react::__private::mires::js_once(|| {
                                    ::mires_react::__private::dom_template_html(#html)
                                }),
                            );
                        });
                    }
                    emit_nav_walk(&nav, true, &mut pre_entry_stmts);
                    collect_nav_lists_and_events(&nav, &mut slot_inits, &mut event_inits);
                }
                list_is_direct.resize(b.list_plans.len(), false);
                if_is_direct.resize(b.if_plans.len(), false);
            }
            DomChild::StaticText(s) => {
                let tv = b.fresh_var("st");
                top_node_vars.push(tv.clone());
                pre_entry_stmts.push(quote! {
                    let #tv = ::mires_react::__private::dom_create_text(#s);
                });
            }
            DomChild::DynText(expr) => {
                let tv = b.fresh_var("dt");
                top_node_vars.push(tv.clone());
                let handle = b.slots.alloc_node(tv.clone());
                let prev_slot = b.slots.alloc_slot(RowSlotInit::Undefined, false);
                pre_entry_stmts.push(quote! {
                    let #tv = ::mires_react::__private::dom_create_text("");
                });
                b.patch_ops.push(DomPatchOp::Text {
                    node: handle,
                    prev_slot,
                    expr: expr.clone(),
                });
            }
            DomChild::StaticComponent(comp) => {
                let ch_var = b.fresh_var("ch");
                let el_var = b.fresh_var("chel");
                let child_slot = b
                    .slots
                    .alloc_slot(RowSlotInit::LocalVar(ch_var.clone()), false);
                top_node_vars.push(el_var.clone());
                top_static_children.push((child_slot, ch_var, el_var, clone_component_el(comp)));
            }
            DomChild::KeyedList(spec) => {
                let anc = b.fresh_var("anc");
                top_node_vars.push(anc.clone());
                pre_entry_stmts.push(quote! {
                    let #anc = ::mires_react::__private::dom_create_text("");
                });
                let parent_var = Ident::new("__mires_if_parent", Span::mixed_site());
                let mut tmp_lists = Vec::new();
                register_keyed_list(&mut b, None, spec, &parent_var, Some(anc), &mut tmp_lists);
                for (list_slot, pv, anc_opt) in tmp_lists {
                    let anchor = match anc_opt {
                        Some(v) => quote! { #v },
                        None => quote! { ::mires_react::__private::mires::JsValue::null() },
                    };
                    slot_inits.push((
                        list_slot,
                        quote! { ::mires_react::__private::DomKeyedList::new(#pv, #anchor).as_value() },
                    ));
                }
                list_is_direct.push(true);
            }
            DomChild::If(sub_spec) => {
                let anc = b.fresh_var("anc");
                top_node_vars.push(anc.clone());
                pre_entry_stmts.push(quote! {
                    let #anc = ::mires_react::__private::dom_create_text("");
                });
                let parent_var = Ident::new("__mires_if_parent", Span::mixed_site());
                let mut tmp_ifs = Vec::new();
                let parent_handle = if_spec_needs_parent(sub_spec).then_some(NodeHandle::IfParent);
                register_dom_if(
                    &mut b,
                    sub_spec,
                    &parent_var,
                    anc,
                    parent_handle,
                    &mut tmp_ifs,
                );
                for (if_slot, pv, av) in tmp_ifs {
                    slot_inits.push((
                        if_slot,
                        quote! { ::mires_react::__private::dom_if_new(#pv, #av) },
                    ));
                }
                if_is_direct.push(true);
            }
            DomChild::TopKeyedListRef(_) => {
                unreachable!("TopKeyedListRef is excluded from DomIf branches");
            }
        }
    }

    let list_plans = b.list_plans.into_iter().zip(list_is_direct).collect();
    let if_plans = b.if_plans.into_iter().zip(if_is_direct).collect();

    GeneralBranchPlan {
        slot_count: b.slots.next_slot,
        cleanups_slot,
        top_static_children,
        nested_static_children: b.static_children,
        list_plans,
        if_plans,
        top_node_vars,
        pre_entry_stmts,
        slot_inits,
        row_inits: b.slots.row_inits,
        event_inits,
        patch_ops: b.patch_ops,
    }
}

fn plan_direct_create_branch_element(
    b: &mut PlanBuilder<'_>,
    el: &DomHtmlEl,
    el_var: Ident,
    pre_entry_stmts: &mut Vec<TokenStream>,
    slot_inits: &mut Vec<(u32, TokenStream)>,
    event_inits: &mut Vec<(Ident, String, u32)>,
) {
    let tag = &el.tag;
    let create = if el.is_svg {
        quote! { ::mires_react::__private::dom_create_svg_el(#tag) }
    } else {
        quote! { ::mires_react::__private::dom_create_el(#tag) }
    };
    pre_entry_stmts.push(quote! { let #el_var = #create; });
    for sa in &el.static_attrs {
        pre_entry_stmts.push(emit_imperative_static_attr(&el_var, el.is_svg, sa));
    }

    let needs_self_handle = !el.dyn_attrs.is_empty()
        || el
            .children
            .iter()
            .any(|c| matches!(c, DomChild::If(spec) if if_spec_needs_parent(spec)));
    let self_handle = needs_self_handle.then(|| b.slots.alloc_node(el_var.clone()));

    if let Some(h) = self_handle {
        register_element_attrs_and_events(b, el, h, &el_var, event_inits);
    } else if !el.events.is_empty() {
        register_element_events_only(b, el, &el_var, event_inits);
    }

    let mut child_anchor_vars: Vec<Option<Ident>> = vec![None; el.children.len()];
    let mut lists_here = Vec::new();
    let mut ifs_here = Vec::new();
    for (idx, child) in el.children.iter().enumerate() {
        match child {
            DomChild::StaticText(s) => {
                let tv = b.fresh_var("st");
                child_anchor_vars[idx] = Some(tv.clone());
                pre_entry_stmts.push(quote! {
                    let #tv = ::mires_react::__private::dom_append_child(
                        #el_var,
                        ::mires_react::__private::dom_create_text(#s),
                    );
                });
            }
            DomChild::DynText(expr) => {
                let tv = b.fresh_var("dt");
                let handle = b.slots.alloc_node(tv.clone());
                let prev_slot = b.slots.alloc_slot(RowSlotInit::Undefined, false);
                b.patch_ops.push(DomPatchOp::Text {
                    node: handle,
                    prev_slot,
                    expr: expr.clone(),
                });
                child_anchor_vars[idx] = Some(tv.clone());
                pre_entry_stmts.push(quote! {
                    let #tv = ::mires_react::__private::dom_append_child(
                        #el_var,
                        ::mires_react::__private::dom_create_text(""),
                    );
                });
            }
            DomChild::KeyedList(_) | DomChild::TopKeyedListRef(_) => {
                let next_needs_anchor = matches!(
                    el.children.get(idx + 1),
                    Some(DomChild::KeyedList(_) | DomChild::TopKeyedListRef(_) | DomChild::If(_))
                );
                if next_needs_anchor {
                    let anc = b.fresh_var("anc");
                    child_anchor_vars[idx] = Some(anc.clone());
                    pre_entry_stmts.push(quote! {
                        let #anc = ::mires_react::__private::dom_append_child(
                            #el_var,
                            ::mires_react::__private::dom_create_text(""),
                        );
                    });
                }
            }
            DomChild::If(spec) => {
                let anc = b.fresh_var("anc");
                pre_entry_stmts.push(quote! {
                    let #anc = ::mires_react::__private::dom_append_child(
                        #el_var,
                        ::mires_react::__private::dom_create_text(""),
                    );
                });
                let parent_handle = if if_spec_needs_parent(spec) {
                    Some(self_handle.expect("invariant: direct branch el parent has handle"))
                } else {
                    None
                };
                register_dom_if(b, spec, &el_var, anc, parent_handle, &mut ifs_here);
            }
            DomChild::Element(_) | DomChild::StaticComponent(_) => {
                unreachable!("direct_create excludes static elements and components");
            }
        }
    }

    for (idx, child) in el.children.iter().enumerate() {
        if let DomChild::KeyedList(spec) = child {
            let anchor_var = child_anchor_vars[idx].clone().or_else(|| {
                el.children
                    .get(idx + 1)
                    .and_then(|_| child_anchor_vars[idx + 1].clone())
            });
            register_keyed_list(b, None, spec, &el_var, anchor_var, &mut lists_here);
        }
    }

    for (list_slot, pv, anc_opt) in lists_here {
        let anchor = match anc_opt {
            Some(v) => quote! { #v },
            None => quote! { ::mires_react::__private::mires::JsValue::null() },
        };
        slot_inits.push((
            list_slot,
            quote! { ::mires_react::__private::DomKeyedList::new(#pv, #anchor).as_value() },
        ));
    }
    for (if_slot, pv, av) in ifs_here {
        slot_inits.push((
            if_slot,
            quote! { ::mires_react::__private::dom_if_new(#pv, #av) },
        ));
    }
}

fn write_static_attr_html(sa: &StaticAttr, out: &mut String) {
    match sa {
        StaticAttr::Class(v) => {
            out.push_str(" class=\"");
            out.push_str(&ssr::escape_html_static(v));
            out.push('"');
        }
        StaticAttr::Title(v) => {
            out.push_str(" title=\"");
            out.push_str(&ssr::escape_html_static(v));
            out.push('"');
        }
        StaticAttr::BoolAttr(name, true) => {
            out.push(' ');
            out.push_str(name);
            out.push_str("=\"\"");
        }
        StaticAttr::BoolAttr(_, false) => {}
        StaticAttr::DataAriaAttr(name, v) | StaticAttr::Attr(name, v) => {
            out.push(' ');
            out.push_str(name);
            out.push_str("=\"");
            out.push_str(&ssr::escape_html_static(v));
            out.push('"');
        }
    }
}

fn emit_imperative_static_attr(el_var: &Ident, is_svg: bool, sa: &StaticAttr) -> TokenStream {
    match sa {
        StaticAttr::Class(v) => quote! {
            let _ = ::mires_react::__private::dom_patch_class(
                #el_var,
                ::mires_react::__private::mires::JsValue::undefined(),
                ::mires_react::__private::mires::JsValue::erase(#v),
                #is_svg,
            );
        },
        StaticAttr::Title(v) => quote! {
            let _ = ::mires_react::__private::dom_patch_title(
                #el_var,
                ::mires_react::__private::mires::JsValue::undefined(),
                ::mires_react::__private::mires::JsValue::erase(#v),
            );
        },
        StaticAttr::BoolAttr(name, true) => quote! {
            let _ = ::mires_react::__private::dom_patch_bool_attr(
                #el_var,
                #name,
                ::mires_react::__private::mires::JsValue::undefined(),
                ::mires_react::__private::mires::JsValue::erase(true),
            );
        },
        StaticAttr::BoolAttr(_, false) => quote! {},
        StaticAttr::DataAriaAttr(name, v) => quote! {
            let _ = ::mires_react::__private::dom_patch_data_aria_attr(
                #el_var,
                #name,
                ::mires_react::__private::mires::JsValue::undefined(),
                ::mires_react::__private::mires::JsValue::erase(#v),
            );
        },
        StaticAttr::Attr(name, v) => quote! {
            let _ = ::mires_react::__private::dom_patch_attr(
                #el_var,
                #name,
                ::mires_react::__private::mires::JsValue::undefined(),
                ::mires_react::__private::mires::JsValue::erase(#v),
            );
        },
    }
}

// ---------------------------------------------------------------------------------------------
// Mount Statement Emission
// ---------------------------------------------------------------------------------------------

#[expect(
    clippy::too_many_arguments,
    reason = "mount emission coordinates template/direct creation, navigation, events, and slots"
)]
fn emit_mount_stmts(
    mode: MountMode,
    direct_create: bool,
    root: &DomHtmlEl,
    template_html: &str,
    nav_root: &NavNode,
    row_cleanups_slot: Option<u32>,
    init_flag_slot: Option<u32>,
    reset_ctrl_slots: &[u32],
    row_inits: &[RowSlotInit],
) -> TokenStream {
    let root_var = &nav_root.local_var;
    let tag = &root.tag;
    let mut stmts: Vec<TokenStream> = Vec::new();

    if direct_create {
        match mode {
            MountMode::RootIsland => {
                stmts.push(quote! {
                    let #root_var = __mires_host;
                    __mires_ctrl.set_el(#root_var);
                    ::mires_react::__private::dom_clear_el(#root_var);
                });
            }
            MountMode::ChildComponent | MountMode::KeyedRow => {
                let create = if root.is_svg {
                    quote! { ::mires_react::__private::dom_create_svg_el(#tag) }
                } else {
                    quote! { ::mires_react::__private::dom_create_el(#tag) }
                };
                stmts.push(quote! { let #root_var = #create; });
                if mode == MountMode::ChildComponent {
                    stmts.push(quote! { __mires_ctrl.set_el(#root_var); });
                }
            }
        }
        for (ev, is_svg, sa) in &nav_root.imperative_attrs {
            stmts.push(emit_imperative_static_attr(ev, *is_svg, sa));
        }
        for child in &nav_root.children {
            let cv = &child.local_var;
            match &child.kind {
                NavKind::StaticText(s) => {
                    stmts.push(quote! {
                        let #cv = ::mires_react::__private::dom_append_child(
                            #root_var,
                            ::mires_react::__private::dom_create_text(#s),
                        );
                    });
                }
                NavKind::DynText | NavKind::AnchorPlaceholder => {
                    stmts.push(quote! {
                        let #cv = ::mires_react::__private::dom_append_child(
                            #root_var,
                            ::mires_react::__private::dom_create_text(""),
                        );
                    });
                }
                _ => {}
            }
            if mode != MountMode::KeyedRow {
                if let Some(NodeHandle::Indexed(idx)) = child.saved_handle {
                    stmts.push(quote! { __mires_ctrl.set_node(#idx, #cv); });
                }
            }
        }
    } else if mode == MountMode::RootIsland && root.tag == "svg" {
        stmts.push(quote! {
            let #root_var = __mires_host;
            __mires_ctrl.set_el(#root_var);
            ::mires_react::__private::dom_clear_el(#root_var);
        });
        for (ev, is_svg, sa) in &nav_root.imperative_attrs {
            stmts.push(emit_imperative_static_attr(ev, *is_svg, sa));
        }
        emit_svg_root_island_children(root, nav_root, &mut stmts);
    } else {
        match mode {
            MountMode::RootIsland => {
                stmts.push(quote! {
                    let #root_var = __mires_host;
                    __mires_ctrl.set_el(#root_var);
                    ::mires_react::__private::dom_clear_el(#root_var);
                });
                for (ev, is_svg, sa) in &nav_root.imperative_attrs {
                    stmts.push(emit_imperative_static_attr(ev, *is_svg, sa));
                }
                if !template_html.is_empty() {
                    stmts.push(quote! {
                        ::mires_react::__private::dom_mount_fragment(
                            #root_var,
                            ::mires_react::__private::mires::js_once(|| {
                                ::mires_react::__private::dom_template_html(#template_html)
                            }),
                        );
                    });
                }
            }
            MountMode::ChildComponent | MountMode::KeyedRow => {
                if root.is_svg && root.tag != "svg" {
                    stmts.push(quote! {
                        let #root_var = ::mires_react::__private::dom_clone_svg_root(
                            ::mires_react::__private::mires::js_once(|| {
                                ::mires_react::__private::dom_template_svg(#template_html)
                            }),
                        );
                    });
                } else {
                    stmts.push(quote! {
                        let #root_var = ::mires_react::__private::dom_clone_root(
                            ::mires_react::__private::mires::js_once(|| {
                                ::mires_react::__private::dom_template_html(#template_html)
                            }),
                        );
                    });
                }
                if mode == MountMode::ChildComponent {
                    stmts.push(quote! { __mires_ctrl.set_el(#root_var); });
                }
            }
        }
        emit_nav_walk(nav_root, mode == MountMode::KeyedRow, &mut stmts);
    }

    // Create DomKeyedLists and bind events.
    let mut list_inits: Vec<(u32, TokenStream)> = Vec::new();
    let mut event_inits: Vec<(Ident, String, u32)> = Vec::new();
    collect_nav_lists_and_events(nav_root, &mut list_inits, &mut event_inits);

    if mode == MountMode::KeyedRow {
        if row_cleanups_slot.is_some() {
            stmts.push(quote! {
                let __mires_cleanups = ::mires_react::__private::arr0();
            });
        }
        for (slot, init_expr) in &list_inits {
            if let Some(RowSlotInit::LocalVar(v)) = row_inits.get(*slot as usize) {
                stmts.push(quote! { let #v = #init_expr; });
            }
        }
        let elems: Vec<TokenStream> = row_inits
            .iter()
            .map(|init| match init {
                RowSlotInit::LocalVar(v) => quote! { #v },
                RowSlotInit::Undefined => {
                    quote! { ::mires_react::__private::mires::JsValue::undefined() }
                }
                RowSlotInit::False => {
                    quote! { ::mires_react::__private::mires::JsValue::erase(false) }
                }
            })
            .collect();
        let arr_expr = memo::emit_js_array_expr(&elems);
        stmts.push(quote! { let __mires_new_entry = #arr_expr; });
        for (node_var, react_name, handler_slot) in &event_inits {
            stmts.push(quote! {
                ::mires_react::__private::dom_bind_row_event(
                    #node_var,
                    #react_name,
                    __mires_new_entry,
                    #handler_slot,
                    __mires_cleanups,
                );
            });
        }
        stmts.push(quote! { __mires_new_entry });
    } else {
        for (slot, init_expr) in &list_inits {
            stmts.push(quote! { __mires_ctrl.set_slot(#slot, #init_expr); });
        }
        for (node_var, react_name, handler_slot) in &event_inits {
            stmts.push(quote! {
                ::mires_react::__private::dom_bind_event(
                    __mires_ctrl,
                    #node_var,
                    #react_name,
                    #handler_slot,
                );
            });
        }
        if let Some(flag_slot) = init_flag_slot {
            for &rs in reset_ctrl_slots {
                stmts.push(quote! {
                    __mires_ctrl.set_slot(#rs, ::mires_react::__private::mires::JsValue::undefined());
                });
            }
            stmts.push(quote! {
                __mires_ctrl.set_slot(#flag_slot, ::mires_react::__private::mires::JsValue::erase(true));
            });
        }
    }

    quote! { #(#stmts)* }
}

fn emit_svg_root_island_children(
    root: &DomHtmlEl,
    nav_root: &NavNode,
    stmts: &mut Vec<TokenStream>,
) {
    let root_var = &nav_root.local_var;
    let mut nav_idx = 0usize;
    for child in &root.children {
        match child {
            DomChild::Element(sub) => {
                let sub_nav = &nav_root.children[nav_idx];
                nav_idx += 1;
                let cv = &sub_nav.local_var;
                let mut sub_html = String::new();
                serialize_html_only(sub, &mut sub_html);
                stmts.push(quote! {
                    let #cv = ::mires_react::__private::dom_append_child(
                        #root_var,
                        ::mires_react::__private::dom_clone_svg_root(
                            ::mires_react::__private::mires::js_once(|| {
                                ::mires_react::__private::dom_template_svg(#sub_html)
                            }),
                        ),
                    );
                });
                if let Some(NodeHandle::Indexed(idx)) = sub_nav.saved_handle {
                    stmts.push(quote! { __mires_ctrl.set_node(#idx, #cv); });
                }
                emit_nav_walk(sub_nav, false, stmts);
            }
            DomChild::StaticText(s) => {
                let sub_nav = &nav_root.children[nav_idx];
                nav_idx += 1;
                let tv = &sub_nav.local_var;
                stmts.push(quote! {
                    let #tv = ::mires_react::__private::dom_append_child(
                        #root_var,
                        ::mires_react::__private::dom_create_text(#s),
                    );
                });
            }
            DomChild::DynText(_) => {
                let sub_nav = &nav_root.children[nav_idx];
                nav_idx += 1;
                let tv = &sub_nav.local_var;
                stmts.push(quote! {
                    let #tv = ::mires_react::__private::dom_append_child(
                        #root_var,
                        ::mires_react::__private::dom_create_text(""),
                    );
                });
                if let Some(NodeHandle::Indexed(idx)) = sub_nav.saved_handle {
                    stmts.push(quote! { __mires_ctrl.set_node(#idx, #tv); });
                }
            }
            DomChild::StaticComponent(_) => {
                let sub_nav = &nav_root.children[nav_idx];
                nav_idx += 1;
                let ph = &sub_nav.local_var;
                stmts.push(quote! {
                    let #ph = ::mires_react::__private::dom_append_child(
                        #root_var,
                        ::mires_react::__private::dom_create_text(""),
                    );
                });
                if let Some(NodeHandle::Indexed(idx)) = sub_nav.saved_handle {
                    stmts.push(quote! { __mires_ctrl.set_node(#idx, #ph); });
                }
            }
            DomChild::KeyedList(_) | DomChild::TopKeyedListRef(_) | DomChild::If(_) => {
                if nav_idx < nav_root.children.len()
                    && matches!(nav_root.children[nav_idx].kind, NavKind::AnchorPlaceholder)
                {
                    let sub_nav = &nav_root.children[nav_idx];
                    nav_idx += 1;
                    let anc = &sub_nav.local_var;
                    stmts.push(quote! {
                        let #anc = ::mires_react::__private::dom_append_child(
                            #root_var,
                            ::mires_react::__private::dom_create_text(""),
                        );
                    });
                }
            }
        }
    }
}

fn serialize_html_only(el: &DomHtmlEl, html: &mut String) {
    html.push('<');
    html.push_str(&el.tag);
    for sa in &el.static_attrs {
        write_static_attr_html(sa, html);
    }
    html.push('>');
    if !el.is_svg && ssr::is_void_html_tag(&el.tag) {
        return;
    }
    let mut prev_text = false;
    for (idx, child) in el.children.iter().enumerate() {
        match child {
            DomChild::Element(sub) => {
                serialize_html_only(sub, html);
                prev_text = false;
            }
            DomChild::StaticText(s) => {
                if !prev_text {
                    html.push_str(&ssr::escape_html_static(s));
                    prev_text = true;
                }
            }
            DomChild::DynText(_) => {
                if !prev_text {
                    html.push(' ');
                    prev_text = true;
                }
            }
            DomChild::StaticComponent(_) | DomChild::If(_) => {
                html.push_str("<!---->");
                prev_text = false;
            }
            DomChild::KeyedList(_) | DomChild::TopKeyedListRef(_) => {
                if matches!(
                    el.children.get(idx + 1),
                    Some(
                        DomChild::KeyedList(_)
                            | DomChild::TopKeyedListRef(_)
                            | DomChild::StaticComponent(_)
                            | DomChild::If(_)
                    )
                ) {
                    html.push_str("<!---->");
                    prev_text = false;
                }
            }
        }
    }
    html.push_str("</");
    html.push_str(&el.tag);
    html.push('>');
}

fn emit_nav_walk(parent: &NavNode, is_row: bool, stmts: &mut Vec<TokenStream>) {
    let parent_var = &parent.local_var;
    let active_children: Vec<&NavNode> = parent
        .children
        .iter()
        .filter(|c| c.template_idx.is_some() && c.has_any_work())
        .collect();

    if !active_children.is_empty() {
        let cur_var = format_ident!("__mires_cur_{parent_var}", span = Span::mixed_site());
        stmts.push(quote! {
            let mut #cur_var = ::mires_react::__private::dom_first_child(#parent_var);
        });
        let mut cur_idx = 0usize;
        for child in active_children {
            let target = child.template_idx.expect("filtered to Some");
            while cur_idx < target {
                stmts.push(quote! {
                    #cur_var = ::mires_react::__private::dom_next_sibling(#cur_var);
                });
                cur_idx += 1;
            }
            let cv = &child.local_var;
            if matches!(child.kind, NavKind::AnchorPlaceholder) {
                stmts.push(quote! {
                    let #cv = ::mires_react::__private::dom_create_text("");
                    ::mires_react::__private::dom_replace_child(#parent_var, #cv, #cur_var);
                    #cur_var = #cv;
                });
            } else {
                stmts.push(quote! { let #cv = #cur_var; });
                if !is_row {
                    if let Some(NodeHandle::Indexed(idx)) = child.saved_handle {
                        stmts.push(quote! { __mires_ctrl.set_node(#idx, #cv); });
                    }
                }
                emit_nav_walk(child, is_row, stmts);
            }
        }
    }

    for (prev_v, init_text, new_v, saved_handle) in &parent.insert_afters {
        stmts.push(quote! {
            let #new_v = ::mires_react::__private::dom_insert_after(
                #parent_var,
                ::mires_react::__private::dom_create_text(#init_text),
                #prev_v,
            );
        });
        if !is_row {
            if let Some(NodeHandle::Indexed(idx)) = saved_handle {
                stmts.push(quote! { __mires_ctrl.set_node(#idx, #new_v); });
            }
        }
    }
}

fn collect_nav_lists_and_events(
    node: &NavNode,
    lists: &mut Vec<(u32, TokenStream)>,
    events: &mut Vec<(Ident, String, u32)>,
) {
    for ev in &node.events_here {
        events.push(ev.clone());
    }
    for (list_slot, parent_var, anchor_opt) in &node.lists_here {
        let anchor = match anchor_opt {
            Some(v) => quote! { #v },
            None => quote! { ::mires_react::__private::mires::JsValue::null() },
        };
        lists.push((
            *list_slot,
            quote! { ::mires_react::__private::DomKeyedList::new(#parent_var, #anchor).as_value() },
        ));
    }
    for (if_slot, parent_var, anchor_var) in &node.ifs_here {
        lists.push((
            *if_slot,
            quote! { ::mires_react::__private::dom_if_new(#parent_var, #anchor_var) },
        ));
    }
    for c in &node.children {
        collect_nav_lists_and_events(c, lists, events);
    }
}

// ---------------------------------------------------------------------------------------------
// Unmount Codegen
// ---------------------------------------------------------------------------------------------

fn branch_has_teardown(bp: &BranchPlan) -> bool {
    match &bp.kind {
        BranchPlanKind::Empty => false,
        BranchPlanKind::SingleStaticComponent(_) => true,
        BranchPlanKind::General(g) => {
            !g.top_static_children.is_empty()
                || !g.nested_static_children.is_empty()
                || !g.list_plans.is_empty()
                || !g.if_plans.is_empty()
                || g.cleanups_slot.is_some()
        }
    }
}

fn emit_branch_teardown_body(bp: &BranchPlan, state_var: &Ident, is_clear: bool) -> TokenStream {
    match &bp.kind {
        BranchPlanKind::Empty => quote! {},
        BranchPlanKind::SingleStaticComponent(comp) => {
            let path = &comp.path;
            quote! {
                #path::__mires_dom_unmount(::mires_react::__private::DomCtrl::from_raw(#state_var));
            }
        }
        BranchPlanKind::General(g) => {
            let mut stmts: Vec<TokenStream> = Vec::new();
            for (slot, _, _, comp) in &g.top_static_children {
                let path = &comp.path;
                stmts.push(quote! {
                    let __mires_ch =
                        ::mires_react::__private::mires::js_slot_get(#state_var, #slot);
                    if !__mires_ch.is_undefined() {
                        #path::__mires_dom_unmount(
                            ::mires_react::__private::DomCtrl::from_raw(__mires_ch),
                        );
                    }
                });
            }
            for sc in &g.nested_static_children {
                let slot = sc.child_slot;
                let path = &sc.comp_path;
                stmts.push(quote! {
                    let __mires_ch =
                        ::mires_react::__private::mires::js_slot_get(#state_var, #slot);
                    if !__mires_ch.is_undefined() {
                        #path::__mires_dom_unmount(
                            ::mires_react::__private::DomCtrl::from_raw(__mires_ch),
                        );
                    }
                });
            }
            for (lp, is_direct_top) in &g.list_plans {
                let slot = lp.list_slot;
                let unmount_fn = &lp.unmount_fn_expr;
                if is_clear && *is_direct_top {
                    stmts.push(quote! {
                        let __mires_kl =
                            ::mires_react::__private::mires::js_slot_get(#state_var, #slot);
                        if !__mires_kl.is_undefined() {
                            ::mires_react::__private::DomKeyedList::from_raw(__mires_kl)
                                .clear_if_nonempty(#unmount_fn);
                        }
                    });
                } else {
                    stmts.push(quote! {
                        let __mires_kl =
                            ::mires_react::__private::mires::js_slot_get(#state_var, #slot);
                        if !__mires_kl.is_undefined() {
                            ::mires_react::__private::DomKeyedList::from_raw(__mires_kl)
                                .unmount_all(#unmount_fn);
                        }
                    });
                }
            }
            for (ip, is_direct_top) in &g.if_plans {
                let slot = ip.if_slot;
                let sub_var = Ident::new("__mires_sub_if", Span::mixed_site());
                let sub_cleanup = emit_if_teardown_stmts(ip, &sub_var, is_clear && *is_direct_top);
                stmts.push(quote! {
                    {
                        let #sub_var =
                            ::mires_react::__private::mires::js_slot_get(#state_var, #slot);
                        if !#sub_var.is_undefined() {
                            #sub_cleanup
                        }
                    }
                });
            }
            if let Some(cs) = g.cleanups_slot {
                stmts.push(quote! {
                    ::mires_react::__private::dom_cleanup_list(
                        ::mires_react::__private::mires::js_slot_get(#state_var, #cs),
                    );
                });
            }
            quote! { #(#stmts)* }
        }
    }
}

fn emit_if_teardown_stmts(ip: &DomIfMountPlan, if_var: &Ident, is_clear: bool) -> TokenStream {
    let any_teardown = ip.branch_plans.iter().any(branch_has_teardown);
    let teardown_dispatch = if any_teardown {
        let state_var = Ident::new("__mires_prev_st", Span::mixed_site());
        let arms: Vec<TokenStream> = ip
            .branch_plans
            .iter()
            .enumerate()
            .filter(|(_, bp)| branch_has_teardown(bp))
            .map(|(bidx, bp)| {
                let b_i32 = bidx as i32;
                let body = emit_branch_teardown_body(bp, &state_var, is_clear);
                quote! { #b_i32 => { #body } }
            })
            .collect();
        quote! {
            let __mires_tbr = ::mires_react::__private::dom_if_branch(#if_var);
            if __mires_tbr >= 0 {
                let #state_var = ::mires_react::__private::dom_if_state(#if_var);
                match __mires_tbr {
                    #(#arms)*
                    _ => {}
                }
            }
        }
    } else {
        quote! {}
    };

    let finish = if is_clear {
        quote! {
            ::mires_react::__private::dom_if_clear(
                #if_var,
                ::mires_react::__private::mires::JsValue::null(),
            );
        }
    } else {
        quote! {
            ::mires_react::__private::dom_if_unmount(
                #if_var,
                ::mires_react::__private::mires::JsValue::null(),
            );
        }
    };

    quote! {
        #teardown_dispatch
        #finish
    }
}

fn emit_ctrl_unmount_body(plan: &TemplatePlan, clear_host: bool) -> TokenStream {
    let mut stmts: Vec<TokenStream> = Vec::new();
    for sc in &plan.static_children {
        let slot = sc.child_slot;
        let path = &sc.comp_path;
        stmts.push(quote! {
            let __mires_ch = __mires_ctrl.get_slot(#slot);
            if !__mires_ch.is_undefined() {
                #path::__mires_dom_unmount(::mires_react::__private::DomCtrl::from_raw(__mires_ch));
                __mires_ctrl.set_slot(#slot, ::mires_react::__private::mires::JsValue::undefined());
            }
        });
    }
    for lp in &plan.list_plans {
        let slot = lp.list_slot;
        let unmount_fn = &lp.unmount_fn_expr;
        stmts.push(quote! {
            let __mires_kl = __mires_ctrl.get_slot(#slot);
            if !__mires_kl.is_undefined() {
                ::mires_react::__private::DomKeyedList::from_raw(__mires_kl).unmount_all(#unmount_fn);
            }
        });
    }
    for ip in &plan.if_plans {
        let slot = ip.if_slot;
        let if_var = Ident::new("__mires_if", Span::mixed_site());
        let cleanup = emit_if_teardown_stmts(ip, &if_var, false);
        stmts.push(quote! {
            {
                let #if_var = __mires_ctrl.get_slot(#slot);
                if !#if_var.is_undefined() {
                    #cleanup
                }
            }
        });
    }
    if clear_host {
        stmts.push(quote! {
            ::mires_react::__private::dom_clear_el(__mires_ctrl.el());
        });
    }
    stmts.push(quote! { __mires_ctrl.unmount_finish(); });
    quote! { #(#stmts)* }
}

fn emit_row_unmount_fn_expr(plan: &TemplatePlan) -> TokenStream {
    if plan.static_children.is_empty()
        && plan.list_plans.is_empty()
        && plan.if_plans.is_empty()
        && plan.row_cleanups_slot.is_none()
    {
        return quote! { ::mires_react::__private::mires::JsValue::null() };
    }
    let mut stmts: Vec<TokenStream> = Vec::new();
    for sc in &plan.static_children {
        let slot = sc.child_slot;
        let path = &sc.comp_path;
        stmts.push(quote! {
            let __mires_ch = ::mires_react::__private::mires::js_slot_get(__mires_e, #slot);
            if !__mires_ch.is_undefined() {
                #path::__mires_dom_unmount(::mires_react::__private::DomCtrl::from_raw(__mires_ch));
            }
        });
    }
    for lp in &plan.list_plans {
        let slot = lp.list_slot;
        let unmount_fn = &lp.unmount_fn_expr;
        stmts.push(quote! {
            let __mires_kl = ::mires_react::__private::mires::js_slot_get(__mires_e, #slot);
            if !__mires_kl.is_undefined() {
                ::mires_react::__private::DomKeyedList::from_raw(__mires_kl).unmount_all(#unmount_fn);
            }
        });
    }
    for ip in &plan.if_plans {
        let slot = ip.if_slot;
        let if_var = Ident::new("__mires_if", Span::mixed_site());
        let cleanup = emit_if_teardown_stmts(ip, &if_var, false);
        stmts.push(quote! {
            {
                let #if_var = ::mires_react::__private::mires::js_slot_get(__mires_e, #slot);
                if !#if_var.is_undefined() {
                    #cleanup
                }
            }
        });
    }
    if let Some(cs) = plan.row_cleanups_slot {
        stmts.push(quote! {
            ::mires_react::__private::dom_cleanup_list(
                ::mires_react::__private::mires::js_slot_get(__mires_e, #cs),
            );
        });
    }
    quote! {
        ::mires_react::__private::mires::js_once(|| {
            ::mires_react::__private::mires::JsFn::<
                (::mires_react::__private::mires::JsValue,),
                (),
            >::new(|__mires_e: ::mires_react::__private::mires::JsValue| {
                #(#stmts)*
            })
            .as_value()
        })
    }
}

// ---------------------------------------------------------------------------------------------
// Phase 4: Child Component & Root Island Companion Codegen
// ---------------------------------------------------------------------------------------------

struct ChildCodegen {
    companions: TokenStream,
    impl_methods: TokenStream,
}

fn emit_child_dom_codegen(
    input: &DomComponentInput<'_>,
    analyzed: &AnalyzedComponent,
) -> ChildCodegen {
    let raw_name = input.fn_raw_name;
    let cfg_attrs = input.cfg_attrs;
    let props_ty = match input.props_ident {
        Some(id) => quote! { #id },
        None => quote! { () },
    };

    let tree_plan = build_tree_plan(
        &analyzed.root,
        MountMode::ChildComponent,
        analyzed.state_count,
        &analyzed.top_lists,
    );

    let mut alloc = SlotAlloc::default();
    let cache_ident = Ident::new("__mires_c", Span::mixed_site());

    // Reserve outer prop skip dep slots on `ctrl.cache()` for prop components without render side effects.
    let param_idents: Vec<Ident> = input.params.iter().map(|p| p.ident.clone()).collect();
    let leaf_deps = if !analyzed.has_render_side_effect && !param_idents.is_empty() {
        memo::collect_param_leaf_deps(&param_idents, &input.orig_fn.block)
    } else {
        Vec::new()
    };
    let outer_dep_slots: Vec<u32> = leaf_deps.iter().map(|_| alloc.alloc_dep().0).collect();

    // Build patch body using `BindingEnv` + `SlotAlloc`.
    let fn_params: Vec<FnParam<'_>> = input
        .params
        .iter()
        .map(|p| FnParam {
            ident: p.ident.clone(),
            ty: p.ty,
            is_mut: p.is_mut,
        })
        .collect();
    let orig_init_stmts = &input.orig_fn.block.stmts[..input.orig_fn.block.stmts.len() - 1];
    let mut env = BindingEnv::new(&fn_params, orig_init_stmts);
    let patch_stmts = emit_component_patch_stmts(
        analyzed,
        &tree_plan,
        orig_init_stmts,
        &mut env,
        &mut alloc,
        &cache_ident,
    );

    let cache_size = alloc.count();
    let body_fn_ident = format_ident!("__mires_dom_body_{raw_name}");
    let mount_stmts = &tree_plan.mount_stmts;
    let unmount_body = emit_ctrl_unmount_body(&tree_plan, false);

    let body_param_decls: Vec<TokenStream> = input
        .params
        .iter()
        .map(|p| {
            let id = p.ident;
            let ty = p.ty;
            let mut_kw = if p.is_mut {
                quote! { mut }
            } else {
                quote! {}
            };
            quote! { #mut_kw #id: #ty }
        })
        .collect();

    let body_fn = quote! {
        #(#cfg_attrs)*
        #[doc(hidden)]
        #[allow(
            non_snake_case,
            unused_variables,
            unused_mut,
            unused_parens,
            dead_code,
            unreachable_code,
            clippy::all,
            reason = "generated Direct-DOM child patch body"
        )]
        fn #body_fn_ident(
            __mires_ctrl: ::mires_react::__private::DomCtrl,
            #(#body_param_decls,)*
            __mires_force_patch: bool,
        ) {
            let #cache_ident = __mires_ctrl.cache();
            #(#patch_stmts)*
        }
    };

    let props_ident_var = Ident::new("props", Span::call_site());
    let mount_dep_stores =
        emit_outer_props_mount_stores(&leaf_deps, &outer_dep_slots, &props_ident_var);
    let patch_dep_gate = emit_outer_props_patch_gate(
        &leaf_deps,
        &outer_dep_slots,
        &props_ident_var,
        analyzed.has_render_side_effect,
    );

    let (extra_companions, mount_call, patch_call) = if analyzed.state_count > 0 {
        let flush_fn_ident = format_ident!("__mires_dom_flush_{raw_name}");
        let flush_fn = if let Some(props_ident) = input.props_ident {
            let p_ids: Vec<&Ident> = input.params.iter().map(|p| p.ident).collect();
            quote! {
                #(#cfg_attrs)*
                #[doc(hidden)]
                #[allow(
                    non_snake_case,
                    dead_code,
                    unreachable_code,
                    clippy::all,
                    reason = "generated Direct-DOM stateful child flush callback"
                )]
                fn #flush_fn_ident(
                    __mires_ctrl: ::mires_react::__private::DomCtrl,
                    __mires_force_patch: bool,
                ) {
                    let __mires_p: #props_ident =
                        ::mires_react::__private::dom_props_probe_ty::<#props_ident>()
                            .load(__mires_ctrl);
                    #body_fn_ident(__mires_ctrl, #(__mires_p.#p_ids,)* __mires_force_patch);
                }
            }
        } else {
            quote! {
                #(#cfg_attrs)*
                #[doc(hidden)]
                #[allow(
                    non_snake_case,
                    dead_code,
                    unreachable_code,
                    clippy::all,
                    reason = "generated Direct-DOM zero-param stateful child flush callback"
                )]
                fn #flush_fn_ident(
                    __mires_ctrl: ::mires_react::__private::DomCtrl,
                    __mires_force_patch: bool,
                ) {
                    #body_fn_ident(__mires_ctrl, __mires_force_patch);
                }
            }
        };

        let store_props_stmt = if let Some(props_ident) = input.props_ident {
            quote! {
                ::mires_react::__private::dom_props_probe_ty::<#props_ident>()
                    .store(__mires_ctrl, props);
            }
        } else {
            quote! { let _ = props; }
        };

        let patch_body = if !analyzed.has_render_side_effect && leaf_deps.is_empty() {
            quote! { let _ = (__mires_ctrl, props); }
        } else {
            quote! {
                #patch_dep_gate
                #store_props_stmt
                #flush_fn_ident(__mires_ctrl, false);
            }
        };

        (
            flush_fn,
            quote! {
                #mount_dep_stores
                #store_props_stmt
                __mires_ctrl.set_flush(
                    ::mires_react::__private::mires::JsFn::<(), ()>::new(move || {
                        #flush_fn_ident(__mires_ctrl, false);
                    }),
                );
                #flush_fn_ident(__mires_ctrl, true);
            },
            patch_body,
        )
    } else if input.props_ident.is_some() {
        let p_ids: Vec<&Ident> = input.params.iter().map(|p| p.ident).collect();
        let patch_body = if !analyzed.has_render_side_effect && leaf_deps.is_empty() {
            quote! { let _ = (__mires_ctrl, props); }
        } else {
            quote! {
                #patch_dep_gate
                #body_fn_ident(__mires_ctrl, #(props.#p_ids,)* false);
            }
        };
        (
            quote! {},
            quote! {
                #mount_dep_stores
                #body_fn_ident(__mires_ctrl, #(props.#p_ids,)* true);
            },
            patch_body,
        )
    } else {
        let patch_body = if analyzed.has_render_side_effect {
            quote! {
                let _ = props;
                #body_fn_ident(__mires_ctrl, false);
            }
        } else {
            quote! { let _ = (__mires_ctrl, props); }
        };
        (
            quote! {},
            quote! {
                let _ = props;
                #body_fn_ident(__mires_ctrl, true);
            },
            patch_body,
        )
    };

    let impl_methods = quote! {
        #[doc(hidden)]
        #[inline]
        #[allow(
            dead_code,
            unused_variables,
            clippy::all,
            reason = "Direct-DOM child mount entry point"
        )]
        pub fn __mires_dom_mount(props: #props_ty) -> ::mires_react::__private::DomCtrl {
            let __mires_ctrl = ::mires_react::__private::DomCtrl::new(#cache_size);
            #mount_stmts
            #mount_call
            __mires_ctrl
        }

        #[doc(hidden)]
        #[inline]
        #[allow(
            dead_code,
            unused_variables,
            clippy::all,
            reason = "Direct-DOM child patch entry point"
        )]
        pub fn __mires_dom_patch(__mires_ctrl: ::mires_react::__private::DomCtrl, props: #props_ty) {
            #patch_call
        }

        #[doc(hidden)]
        #[inline]
        #[allow(
            dead_code,
            unused_variables,
            clippy::all,
            reason = "Direct-DOM child unmount entry point"
        )]
        pub fn __mires_dom_unmount(__mires_ctrl: ::mires_react::__private::DomCtrl) {
            #unmount_body
        }
    };

    ChildCodegen {
        companions: quote! {
            #body_fn
            #extra_companions
        },
        impl_methods,
    }
}

fn emit_outer_props_mount_stores(
    leaf_deps: &[DepPlace],
    dep_slots: &[u32],
    props_ident: &Ident,
) -> TokenStream {
    if leaf_deps.is_empty() {
        return quote! {};
    }
    let stmts = leaf_deps
        .iter()
        .zip(dep_slots)
        .enumerate()
        .map(|(i, (place, &slot))| {
            let cv = format_ident!("__mires_mc{i}", span = Span::mixed_site());
            let expr = place.to_props_expr_tokens(props_ident);
            quote! {
                let #cv = ::mires_react::__private::memo_eq_probe(&#expr)
                    .check_dep(__mires_c, ::mires_react::__private::DepSlot::new(#slot));
                ::mires_react::__private::memo_eq_probe(&#expr)
                    .store_dep(__mires_c, ::mires_react::__private::DepSlot::new(#slot), #cv);
            }
        });
    quote! {
        {
            let __mires_c = __mires_ctrl.cache();
            #(#stmts)*
        }
    }
}

fn emit_outer_props_patch_gate(
    leaf_deps: &[DepPlace],
    dep_slots: &[u32],
    props_ident: &Ident,
    has_render_side_effect: bool,
) -> TokenStream {
    if has_render_side_effect {
        return quote! {};
    }
    if leaf_deps.is_empty() {
        return quote! {
            let _ = (__mires_ctrl, #props_ident);
            return;
        };
    }
    let check_vars: Vec<Ident> = (0..leaf_deps.len())
        .map(|i| format_ident!("__mires_oc{i}", span = Span::mixed_site()))
        .collect();
    let checks = leaf_deps
        .iter()
        .zip(dep_slots)
        .zip(&check_vars)
        .map(|((place, &slot), cv)| {
            let expr = place.to_props_expr_tokens(props_ident);
            quote! {
                let #cv = ::mires_react::__private::memo_eq_probe(&#expr)
                    .check_dep(__mires_c, ::mires_react::__private::DepSlot::new(#slot));
            }
        });
    let stores = leaf_deps
        .iter()
        .zip(dep_slots)
        .zip(&check_vars)
        .map(|((place, &slot), cv)| {
            let expr = place.to_props_expr_tokens(props_ident);
            quote! {
                if #cv.is_dirty() {
                    ::mires_react::__private::memo_eq_probe(&#expr)
                        .store_dep(__mires_c, ::mires_react::__private::DepSlot::new(#slot), #cv);
                }
            }
        });
    quote! {
        {
            let __mires_c = __mires_ctrl.cache();
            #(#checks)*
            if !(#(#check_vars.is_dirty())||*) {
                return;
            }
            #(#stores)*
        }
    }
}

fn emit_root_island_codegen(
    input: &DomComponentInput<'_>,
    analyzed: &AnalyzedComponent,
) -> (TokenStream, Option<Ident>) {
    let raw_name = input.fn_raw_name;
    let cfg_attrs = input.cfg_attrs;
    let root_tag = &analyzed.root.tag;

    let tree_plan = build_tree_plan(
        &analyzed.root,
        MountMode::RootIsland,
        analyzed.state_count,
        &analyzed.top_lists,
    );
    let init_flag_slot = tree_plan
        .init_flag_slot
        .expect("invariant: RootIsland allocates init_flag_slot");

    let mut alloc = SlotAlloc::default();
    let cache_ident = Ident::new("__mires_c", Span::mixed_site());
    let orig_init_stmts = &input.orig_fn.block.stmts[..input.orig_fn.block.stmts.len() - 1];

    let mut env = if input.export_params.is_empty() {
        BindingEnv::new(&[], orig_init_stmts)
    } else {
        BindingEnv::new_for_export(input.export_params, orig_init_stmts)
    };

    let mut patch_stmts = emit_component_patch_stmts(
        analyzed,
        &tree_plan,
        orig_init_stmts,
        &mut env,
        &mut alloc,
        &cache_ident,
    );

    // Sink raw JS prop decodes for exported prop components, and add outer raw-prop skip when
    // stateless and free of render side effects!
    let mut raw_extract_stmts: Vec<TokenStream> = Vec::new();
    let mut outer_raw_gate = quote! {};
    if !input.export_params.is_empty() {
        let used_indices = memo::sink_export_prop_decodes(
            &mut patch_stmts,
            input.export_params,
            &mut alloc,
            &cache_ident,
        );
        raw_extract_stmts.push(quote! {
            let __mires_props_arr = __mires_ctrl.props();
        });
        for (idx, ep) in input.export_params.iter().enumerate() {
            let raw_id = &ep.raw_ident;
            let idx_u32 = idx as u32;
            raw_extract_stmts.push(quote! {
                let #raw_id = ::mires_react::__private::mires::js_slot_get(__mires_props_arr, #idx_u32);
            });
        }

        if analyzed.state_count == 0 && !analyzed.has_render_side_effect {
            if used_indices.is_empty() {
                outer_raw_gate = quote! {
                    if !__mires_force_patch {
                        return;
                    }
                };
            } else {
                let dep_slots: Vec<u32> =
                    used_indices.iter().map(|_| alloc.alloc_dep().0).collect();
                let dirty_vars: Vec<Ident> = (0..used_indices.len())
                    .map(|i| format_ident!("__mires_ord{i}", span = Span::mixed_site()))
                    .collect();
                let checks = used_indices.iter().zip(&dep_slots).zip(&dirty_vars).map(
                    |((&pidx, &slot), dv)| {
                        let raw_id = &input.export_params[pidx].raw_ident;
                        quote! {
                            let #dv = #cache_ident.dep_changed(
                                ::mires_react::__private::DepSlot::new(#slot),
                                #raw_id,
                            );
                        }
                    },
                );
                let stores = used_indices.iter().zip(&dep_slots).zip(&dirty_vars).map(
                    |((&pidx, &slot), dv)| {
                        let raw_id = &input.export_params[pidx].raw_ident;
                        quote! {
                            if #dv {
                                #cache_ident.set_dep(
                                    ::mires_react::__private::DepSlot::new(#slot),
                                    #raw_id,
                                );
                            }
                        }
                    },
                );
                outer_raw_gate = quote! {
                    #(#checks)*
                    if !__mires_force_patch && !(#(#dirty_vars)||*) {
                        return;
                    }
                    #(#stores)*
                };
            }
        }
    } else if analyzed.state_count == 0 && !analyzed.has_render_side_effect {
        outer_raw_gate = quote! {
            if !__mires_force_patch {
                return;
            }
        };
    }

    let cache_size = alloc.count();
    let mount_fn_ident = format_ident!("__mires_dom_root_mount_{raw_name}");
    let patch_fn_ident = format_ident!("__mires_dom_root_patch_{raw_name}");
    let unmount_fn_ident = format_ident!("__mires_dom_root_unmount_{raw_name}");
    let island_fn_ident = format_ident!("__mires_dom_island_{raw_name}");

    let mount_stmts = &tree_plan.mount_stmts;
    let unmount_body = emit_ctrl_unmount_body(&tree_plan, true);

    let (island_sig_params, set_props_stmt) =
        emit_root_island_prop_sync(input.export_params, analyzed.has_render_side_effect);

    let (patch_cache_param, island_cache_init, patch_call_args) = if cache_size > 0 {
        (
            quote! { , #cache_ident: ::mires_react::__private::MemoCache },
            quote! {
                let #cache_ident = ::mires_react::__private::MemoCache::new(#cache_size);
            },
            quote! { __mires_ic, #cache_ident },
        )
    } else {
        (quote! {}, quote! {}, quote! { __mires_ic })
    };

    let companions = quote! {
        #(#cfg_attrs)*
        #[doc(hidden)]
        #[allow(
            non_snake_case,
            unused_variables,
            unused_mut,
            dead_code,
            clippy::all,
            reason = "generated Direct-DOM root island mount callback"
        )]
        fn #mount_fn_ident(
            __mires_ctrl: ::mires_react::__private::DomCtrl,
            __mires_host: ::mires_react::__private::mires::JsValue,
        ) {
            #mount_stmts
        }

        #(#cfg_attrs)*
        #[doc(hidden)]
        #[allow(
            non_snake_case,
            unused_variables,
            unused_mut,
            unused_parens,
            dead_code,
            unreachable_code,
            clippy::all,
            reason = "generated Direct-DOM root island patch callback"
        )]
        fn #patch_fn_ident(
            __mires_ctrl: ::mires_react::__private::DomCtrl
            #patch_cache_param
        ) {
            let __mires_force_patch = __mires_ctrl
                .get_slot(#init_flag_slot)
                .strictly_equals(::mires_react::__private::mires::JsValue::erase(true));
            if __mires_force_patch {
                __mires_ctrl.set_slot(
                    #init_flag_slot,
                    ::mires_react::__private::mires::JsValue::erase(false),
                );
            }
            #(#raw_extract_stmts)*
            #outer_raw_gate
            #(#patch_stmts)*
        }

        #(#cfg_attrs)*
        #[doc(hidden)]
        #[allow(
            non_snake_case,
            unused_variables,
            dead_code,
            clippy::all,
            reason = "generated Direct-DOM root island unmount callback"
        )]
        fn #unmount_fn_ident(__mires_ctrl: ::mires_react::__private::DomCtrl) {
            #unmount_body
        }

        #(#cfg_attrs)*
        #[doc(hidden)]
        #[allow(
            non_snake_case,
            unused_variables,
            dead_code,
            clippy::all,
            reason = "generated Direct-DOM root island React entry point"
        )]
        fn #island_fn_ident(#island_sig_params) -> ::mires_react::__private::Element {
            #island_cache_init
            let __mires_ctrl = ::mires_react::__private::dom_island_ensure_ctrl(
                #root_tag,
                0_u32,
                |__mires_ic: ::mires_react::__private::DomCtrl| {
                    (
                        ::mires_react::__private::mires::JsFn::<
                            (::mires_react::__private::mires::JsValue,),
                            (),
                        >::new(move |__mires_h: ::mires_react::__private::mires::JsValue| {
                            #mount_fn_ident(__mires_ic, __mires_h);
                        }),
                        ::mires_react::__private::mires::JsFn::<(), ()>::new(move || {
                            #patch_fn_ident(#patch_call_args);
                        }),
                        ::mires_react::__private::mires::JsFn::<(), ()>::new(move || {
                            #unmount_fn_ident(__mires_ic);
                        }),
                    )
                },
            );
            #set_props_stmt
            ::mires_react::__private::dom_island_commit(__mires_ctrl)
        }
    };

    (companions, Some(island_fn_ident))
}

fn emit_root_island_prop_sync(
    export_params: &[ExportMemoParam<'_>],
    has_render_side_effect: bool,
) -> (TokenStream, TokenStream) {
    if export_params.is_empty() {
        return (quote! {}, quote! {});
    }
    let raw_params: Vec<TokenStream> = export_params
        .iter()
        .map(|p| {
            let id = &p.raw_ident;
            quote! { #id: ::mires_react::__private::mires::JsValue }
        })
        .collect();
    let raw_args: Vec<TokenStream> = export_params
        .iter()
        .map(|p| {
            let id = &p.raw_ident;
            quote! { #id }
        })
        .collect();
    let arr_expr = memo::emit_js_array_expr(&raw_args);
    let raw_changed_checks: Vec<TokenStream> = export_params
        .iter()
        .enumerate()
        .map(|(i, p)| {
            let id = &p.raw_ident;
            let idx = i as u32;
            quote! {
                !::mires_react::__private::mires::js_slot_get(__mires_prev_p, #idx)
                    .strictly_equals(#id)
            }
        })
        .collect();
    let sync_stmt = if has_render_side_effect {
        quote! {
            __mires_ctrl.set_props(#arr_expr);
            __mires_ctrl.mark_dirty();
        }
    } else {
        quote! {
            let __mires_prev_p = __mires_ctrl.props();
            if __mires_prev_p.is_undefined() || #(#raw_changed_checks)||* {
                __mires_ctrl.set_props(#arr_expr);
                __mires_ctrl.mark_dirty();
            }
        }
    };
    (quote! { #(#raw_params),* }, sync_stmt)
}

// ---------------------------------------------------------------------------------------------
// Patch Body Emission (Component & Inline Keyed Row)
// ---------------------------------------------------------------------------------------------

fn emit_component_patch_stmts(
    analyzed: &AnalyzedComponent,
    tree_plan: &TemplatePlan,
    orig_init_stmts: &[Stmt],
    env: &mut BindingEnv,
    alloc: &mut SlotAlloc,
    cache_ident: &Ident,
) -> Vec<Stmt> {
    let mut out: Vec<Stmt> = Vec::new();

    for dom_stmt in &analyzed.stmts {
        match dom_stmt {
            DomStmt::UseState(us) => {
                let state_slot = us.state_slot;
                let pat = &us.pat;
                let init_expr = &us.init_expr;
                register_use_state_pat(pat, env);
                let s: Stmt = syn::parse_quote! {
                    let #pat = ::mires_react::__private::dom_use_state(
                        __mires_ctrl,
                        #state_slot,
                        #init_expr,
                    );
                };
                out.push(s);
            }
            DomStmt::Plain { orig_idx, stmt } => {
                if let Stmt::Local(local) = stmt.as_ref() {
                    let rest = if *orig_idx + 1 < orig_init_stmts.len() {
                        &orig_init_stmts[*orig_idx + 1..]
                    } else {
                        &[]
                    };
                    let transformed = memo::transform_dom_local_stmt(
                        local.clone(),
                        rest,
                        env,
                        alloc,
                        cache_ident,
                    );
                    out.push(Stmt::Local(transformed));
                } else {
                    out.push((**stmt).clone());
                }
            }
            DomStmt::KeyedList(top_id) => {
                let plan_idx = tree_plan.top_list_plan_idx[top_id];
                let list_plan = &tree_plan.list_plans[plan_idx];
                let spec = &analyzed.top_lists[*top_id];
                let ts = emit_ctrl_keyed_list_patch(spec, list_plan, env, alloc, cache_ident);
                if let Ok(stmt) = syn::parse2::<Stmt>(ts) {
                    out.push(stmt);
                }
            }
        }
    }

    for op in &tree_plan.patch_ops {
        let ts = emit_ctrl_patch_op(op, tree_plan, env, alloc, cache_ident);
        if let Ok(stmt) = syn::parse2::<Stmt>(ts) {
            out.push(stmt);
        }
    }

    out
}

fn register_use_state_pat(pat: &Pat, env: &mut BindingEnv) {
    let inner = match pat {
        Pat::Type(pt) => pt.pat.as_ref(),
        other => other,
    };
    if let Pat::Tuple(tup) = inner {
        if tup.elems.len() == 2 {
            if let Pat::Ident(state_pi) = &tup.elems[0] {
                env.register_reactive_root(state_pi.ident.to_string(), false);
            }
            if let Pat::Ident(setter_pi) = &tup.elems[1] {
                env.register_state(
                    setter_pi.ident.to_string(),
                    BindingState::Stable { is_setter: true },
                );
            }
        }
    }
}

fn emit_ctrl_patch_op(
    op: &DomPatchOp,
    tree_plan: &TemplatePlan,
    env: &BindingEnv,
    alloc: &mut SlotAlloc,
    cache_ident: &Ident,
) -> TokenStream {
    match op {
        DomPatchOp::Attr {
            node,
            is_svg,
            prev_slot,
            attr,
        } => {
            if matches!(attr, DynAttr::DefaultValue(_) | DynAttr::DefaultChecked(_)) {
                let node_expr = ctrl_node_expr(*node);
                let body = emit_attr_patch_core(&node_expr, *is_svg, None, attr, false);
                return quote! {
                    {
                        if __mires_force_patch {
                            #body
                        }
                    }
                };
            }
            let node_expr = ctrl_node_expr(*node);
            let body = emit_attr_patch_core(&node_expr, *is_svg, *prev_slot, attr, false);
            let raw_places = collect_dyn_attr_places(attr, &env.known_locals());
            let worth_gate = dyn_attr_worth_gate(attr, env, &raw_places);
            if worth_gate {
                wrap_ctrl_dep_gate(&raw_places, env, alloc, cache_ident, body)
            } else {
                quote! { { #body } }
            }
        }
        DomPatchOp::Text {
            node,
            prev_slot,
            expr,
        } => {
            let node_expr = ctrl_node_expr(*node);
            let body = emit_text_patch_core(&node_expr, *prev_slot, expr, false);
            let raw_places = memo::collect_free_places_expr(expr, &env.known_locals());
            let worth_gate = expr_worth_gate(expr, env, &raw_places);
            if worth_gate {
                wrap_ctrl_dep_gate(&raw_places, env, alloc, cache_ident, body)
            } else {
                quote! { { #body } }
            }
        }
        DomPatchOp::Event {
            handler_slot,
            event,
        } => {
            let handler_val = emit_event_handler_val(event);
            let body = quote! {
                ::mires_react::__private::dom_set_event_handler(
                    __mires_ctrl,
                    #handler_slot,
                    #handler_val,
                );
            };
            let raw_places = memo::collect_free_places_expr(&event.handler, &env.known_locals());
            wrap_ctrl_dep_gate(&raw_places, env, alloc, cache_ident, body)
        }
        DomPatchOp::StaticChild {
            child_slot,
            parent_node,
            placeholder_node,
            comp,
        } => {
            let path = &comp.path;
            let parent_expr = ctrl_node_expr(*parent_node);
            let ph_expr = ctrl_node_expr(*placeholder_node);
            let props_expr = emit_comp_props_expr(comp);
            let body = quote! {
                let __mires_p = #props_expr;
                let __mires_ch_raw = __mires_ctrl.get_slot(#child_slot);
                if __mires_ch_raw.is_undefined() {
                    let __mires_ch = #path::__mires_dom_mount(__mires_p);
                    ::mires_react::__private::dom_replace_child(
                        #parent_expr,
                        __mires_ch.el(),
                        #ph_expr,
                    );
                    __mires_ctrl.set_slot(#child_slot, __mires_ch.as_value());
                } else {
                    #path::__mires_dom_patch(
                        ::mires_react::__private::DomCtrl::from_raw(__mires_ch_raw),
                        __mires_p,
                    );
                }
            };
            let raw_places = collect_comp_props_places(comp, &env.known_locals());
            wrap_ctrl_dep_gate(&raw_places, env, alloc, cache_ident, body)
        }
        DomPatchOp::InlineKeyedList { plan_idx, spec } => {
            let list_plan = &tree_plan.list_plans[*plan_idx];
            emit_ctrl_keyed_list_patch(spec, list_plan, env, alloc, cache_ident)
        }
        DomPatchOp::DomIf {
            plan_idx,
            parent_node,
            spec,
        } => {
            let if_plan = &tree_plan.if_plans[*plan_idx];
            let if_slot = if_plan.if_slot;
            let parent_expr = parent_node.map(ctrl_node_expr);
            let known = env.known_locals();
            let empty_locals = BTreeSet::new();
            let body = emit_if_patch_core(
                spec,
                if_plan,
                quote! { __mires_ctrl.get_slot(#if_slot) },
                parent_expr,
                env,
                &known,
                &empty_locals,
            );
            let raw_places = collect_dom_if_places(spec, &known);
            wrap_ctrl_dep_gate(&raw_places, env, alloc, cache_ident, body)
        }
    }
}

fn emit_ctrl_keyed_list_patch(
    spec: &KeyedListSpec,
    list_plan: &KeyedListMountPlan,
    env: &BindingEnv,
    alloc: &mut SlotAlloc,
    cache_ident: &Ident,
) -> TokenStream {
    let list_slot = list_plan.list_slot;
    let unmount_fn = &list_plan.unmount_fn_expr;
    let loop_body = emit_keyed_list_loop(
        spec,
        quote! { __mires_ctrl.get_slot(#list_slot) },
        unmount_fn,
        env,
    );

    if let (Some(cond), Some(open_slot)) = (&spec.guard_cond, list_plan.was_open_slot) {
        let inner_places = collect_keyed_list_body_places(spec, &env.known_locals());
        let gated_loop = wrap_ctrl_dep_gate_with_extra(
            &inner_places,
            env,
            alloc,
            cache_ident,
            quote! { !__mires_was_open },
            quote! {
                __mires_ctrl.set_slot(#open_slot, ::mires_react::__private::mires::JsValue::erase(true));
                #loop_body
            },
        );
        return quote! {
            {
                let __mires_was_open = __mires_ctrl
                    .get_slot(#open_slot)
                    .strictly_equals(::mires_react::__private::mires::JsValue::erase(true));
                if #cond {
                    #gated_loop
                } else if __mires_was_open {
                    ::mires_react::__private::DomKeyedList::from_raw(__mires_ctrl.get_slot(#list_slot))
                        .clear_if_nonempty(#unmount_fn);
                    __mires_ctrl.set_slot(#open_slot, ::mires_react::__private::mires::JsValue::erase(false));
                }
            }
        };
    }

    let raw_places = collect_keyed_list_body_places(spec, &env.known_locals());
    wrap_ctrl_dep_gate(&raw_places, env, alloc, cache_ident, loop_body)
}

fn emit_keyed_list_loop(
    spec: &KeyedListSpec,
    list_raw_expr: TokenStream,
    unmount_fn: &TokenStream,
    outer_env: &BindingEnv,
) -> TokenStream {
    let (for_pat, pat_bind) = split_for_loop_pat(&spec.pat);
    let iter = unwrap_for_iter_expr(&spec.iter_expr);
    let sunk = &spec.sunk_stmts;

    let item_body = match &spec.item {
        KeyedItemSpec::Component(ci) => {
            let setup = &ci.setup_stmts;
            let key_expr = emit_key_expr(&ci.key);
            let props_expr = emit_comp_props_expr(&ci.comp);
            let path = &ci.comp.path;
            quote! {
                #(#setup)*
                let __mires_k = #key_expr;
                let __mires_existing = __mires_kl.get_existing(__mires_k);
                let __mires_props = #props_expr;
                if !__mires_existing.is_undefined() {
                    #path::__mires_dom_patch(
                        ::mires_react::__private::DomCtrl::from_raw(__mires_existing),
                        __mires_props,
                    );
                    __mires_kl.record_hit(__mires_k, __mires_existing);
                } else {
                    let __mires_ch = #path::__mires_dom_mount(__mires_props);
                    __mires_kl.record_new(__mires_k, __mires_ch.as_value());
                }
            }
        }
        KeyedItemSpec::Html(hi) => emit_keyed_html_row_iter_body(
            hi,
            &spec.pat,
            &spec.sunk_stmts,
            spec.with_wrapper.as_ref(),
            outer_env,
        ),
    };

    let for_loop = quote! {
        for #for_pat in #iter {
            #pat_bind
            #item_body
        }
    };

    if let Some(ww) = &spec.with_wrapper {
        let recv = &ww.recv;
        let borrow_pat = &ww.borrow_pat;
        let ww_setup = &ww.setup_stmts;
        let inner = if let Some(cond) = &spec.guard_cond {
            quote! {
                if #cond {
                    #for_loop
                }
            }
        } else {
            for_loop
        };
        quote! {
            #(#sunk)*
            let __mires_kl = ::mires_react::__private::DomKeyedList::from_raw(#list_raw_expr);
            __mires_kl.begin();
            #recv.with(|#borrow_pat| {
                #(#ww_setup)*
                #inner
            });
            __mires_kl.commit(#unmount_fn);
        }
    } else {
        quote! {
            #(#sunk)*
            let __mires_kl = ::mires_react::__private::DomKeyedList::from_raw(#list_raw_expr);
            __mires_kl.begin();
            #for_loop
            __mires_kl.commit(#unmount_fn);
        }
    }
}

fn emit_keyed_html_row_iter_body(
    hi: &KeyedHtmlItem,
    loop_pat: &Pat,
    sunk_stmts: &[Stmt],
    with_wrapper: Option<&WithWrapper>,
    outer_env: &BindingEnv,
) -> TokenStream {
    let row_plan = build_tree_plan(&hi.root, MountMode::KeyedRow, 0, &[]);

    // Collect known locals in scope inside this row (outer non-stable reactive locals + sunk/with
    // wrapper locals + loop pat + setup stmts).
    let mut row_known = outer_env.known_locals();
    let mut loop_local_names = BTreeSet::new();
    for stmt in sunk_stmts {
        if let Stmt::Local(l) = stmt {
            let mut ids = Vec::new();
            memo::collect_pat_idents(&l.pat, &mut ids);
            for (id, _) in ids {
                let s = id.to_string();
                loop_local_names.insert(s.clone());
                row_known.insert(s);
            }
        }
    }
    if let Some(ww) = with_wrapper {
        let mut w_ids = Vec::new();
        memo::collect_pat_idents(&ww.borrow_pat, &mut w_ids);
        for (id, _) in w_ids {
            let s = id.to_string();
            loop_local_names.insert(s.clone());
            row_known.insert(s);
        }
        for stmt in &ww.setup_stmts {
            if let Stmt::Local(l) = stmt {
                let mut ids = Vec::new();
                memo::collect_pat_idents(&l.pat, &mut ids);
                for (id, _) in ids {
                    let s = id.to_string();
                    loop_local_names.insert(s.clone());
                    row_known.insert(s);
                }
            }
        }
    }
    let mut pat_ids = Vec::new();
    memo::collect_pat_idents(loop_pat, &mut pat_ids);
    for (id, _) in pat_ids {
        let s = id.to_string();
        loop_local_names.insert(s.clone());
        row_known.insert(s);
    }
    for stmt in &hi.setup_stmts {
        if let Stmt::Local(l) = stmt {
            let mut ids = Vec::new();
            memo::collect_pat_idents(&l.pat, &mut ids);
            for (id, _) in ids {
                let s = id.to_string();
                loop_local_names.insert(s.clone());
                row_known.insert(s);
            }
        }
    }

    // Allocate extra row entry dep slots for row event handlers and nested keyed lists BEFORE
    // finalizing the row mount array!
    let mut row_patch_stmts: Vec<TokenStream> = Vec::new();
    let mut extra_row_dep_slots = 0u32;
    let base_slot_count = row_plan.row_slot_count;

    let mut alloc_row_dep_slot = || -> u32 {
        let s = base_slot_count + extra_row_dep_slots;
        extra_row_dep_slots += 1;
        s
    };

    let list_plans_refs: Vec<&KeyedListMountPlan> = row_plan.list_plans.iter().collect();
    let if_plans_refs: Vec<&DomIfMountPlan> = row_plan.if_plans.iter().collect();
    emit_row_patch_ops(
        &row_plan.patch_ops,
        &list_plans_refs,
        &if_plans_refs,
        outer_env,
        &row_known,
        &loop_local_names,
        &mut alloc_row_dep_slot,
        &mut row_patch_stmts,
    );

    // If we allocated extra dep slots on `entry`, initialize them with `memo_sentinel()`!
    let mount_stmts = if extra_row_dep_slots > 0 {
        let extra_pushes = (0..extra_row_dep_slots).map(|i| {
            let slot = base_slot_count + i;
            quote! {
                ::mires_react::__private::mires::js_slot_set(
                    __mires_re,
                    #slot,
                    ::mires_react::__private::memo_sentinel(),
                );
            }
        });
        let base_mount = &row_plan.mount_stmts;
        quote! {
            let __mires_re = { #base_mount };
            #(#extra_pushes)*
            __mires_re
        }
    } else {
        row_plan.mount_stmts
    };

    let setup = &hi.setup_stmts;
    let key_expr = emit_key_expr(&hi.key);

    quote! {
        #(#setup)*
        let __mires_k = #key_expr;
        let __mires_existing = __mires_kl.get_existing(__mires_k);
        let __mires_is_new = __mires_existing.is_undefined();
        let __mires_entry = if __mires_is_new {
            #mount_stmts
        } else {
            __mires_existing
        };
        #(#row_patch_stmts)*
        if __mires_is_new {
            __mires_kl.record_new(__mires_k, __mires_entry);
        } else {
            __mires_kl.record_hit(__mires_k, __mires_entry);
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "row/branch patch emission threads plans, dep scopes, and extra slot allocator"
)]
fn emit_row_patch_ops<F: FnMut() -> u32>(
    patch_ops: &[DomPatchOp],
    list_plans: &[&KeyedListMountPlan],
    if_plans: &[&DomIfMountPlan],
    outer_env: &BindingEnv,
    row_known: &BTreeSet<String>,
    loop_local_names: &BTreeSet<String>,
    alloc_row_dep_slot: &mut F,
    out_stmts: &mut Vec<TokenStream>,
) {
    for op in patch_ops {
        match op {
            DomPatchOp::Attr {
                node,
                is_svg,
                prev_slot,
                attr,
            } => {
                let node_expr = row_node_expr(*node);
                if matches!(attr, DynAttr::DefaultValue(_) | DynAttr::DefaultChecked(_)) {
                    let body = emit_attr_patch_core(&node_expr, *is_svg, None, attr, true);
                    out_stmts.push(quote! {
                        if __mires_is_new {
                            #body
                        }
                    });
                } else {
                    out_stmts.push(emit_attr_patch_core(
                        &node_expr, *is_svg, *prev_slot, attr, true,
                    ));
                }
            }
            DomPatchOp::Text {
                node,
                prev_slot,
                expr,
            } => {
                let node_expr = row_node_expr(*node);
                out_stmts.push(emit_text_patch_core(&node_expr, *prev_slot, expr, true));
            }
            DomPatchOp::Event {
                handler_slot,
                event,
            } => {
                let handler_val = emit_event_handler_val(event);
                let raw_places = memo::collect_free_places_expr(&event.handler, row_known);
                let dep_places = filter_row_dep_places(&raw_places, outer_env, loop_local_names);
                match dep_places {
                    None => {
                        out_stmts.push(quote! {
                            ::mires_react::__private::mires::js_slot_set(
                                __mires_entry,
                                #handler_slot,
                                #handler_val,
                            );
                        });
                    }
                    Some(places) if places.is_empty() => {
                        out_stmts.push(quote! {
                            if __mires_is_new {
                                ::mires_react::__private::mires::js_slot_set(
                                    __mires_entry,
                                    #handler_slot,
                                    #handler_val,
                                );
                            }
                        });
                    }
                    Some(places) => {
                        let dep_slots: Vec<u32> =
                            places.iter().map(|_| alloc_row_dep_slot()).collect();
                        let gated = emit_row_entry_dep_gate(
                            &places,
                            &dep_slots,
                            quote! { __mires_is_new },
                            quote! {
                                ::mires_react::__private::mires::js_slot_set(
                                    __mires_entry,
                                    #handler_slot,
                                    #handler_val,
                                );
                            },
                        );
                        out_stmts.push(gated);
                    }
                }
            }
            DomPatchOp::StaticChild {
                child_slot,
                parent_node,
                placeholder_node,
                comp,
            } => {
                let path = &comp.path;
                let parent_expr = row_node_expr(*parent_node);
                let ph_expr = row_node_expr(*placeholder_node);
                let props_expr = emit_comp_props_expr(comp);
                out_stmts.push(quote! {
                    let __mires_p = #props_expr;
                    let __mires_ch_raw =
                        ::mires_react::__private::mires::js_slot_get(__mires_entry, #child_slot);
                    if __mires_ch_raw.is_undefined() {
                        let __mires_ch = #path::__mires_dom_mount(__mires_p);
                        ::mires_react::__private::dom_replace_child(
                            #parent_expr,
                            __mires_ch.el(),
                            #ph_expr,
                        );
                        ::mires_react::__private::mires::js_slot_set(
                            __mires_entry,
                            #child_slot,
                            __mires_ch.as_value(),
                        );
                    } else {
                        #path::__mires_dom_patch(
                            ::mires_react::__private::DomCtrl::from_raw(__mires_ch_raw),
                            __mires_p,
                        );
                    }
                });
            }
            DomPatchOp::InlineKeyedList { plan_idx, spec } => {
                let lp = list_plans[*plan_idx];
                out_stmts.push(emit_row_nested_list_patch(
                    spec,
                    lp,
                    outer_env,
                    row_known,
                    loop_local_names,
                    alloc_row_dep_slot,
                ));
            }
            DomPatchOp::DomIf {
                plan_idx,
                parent_node,
                spec,
            } => {
                let ip = if_plans[*plan_idx];
                let if_slot = ip.if_slot;
                let parent_expr = parent_node.map(row_node_expr);
                let inner = emit_if_patch_core(
                    spec,
                    ip,
                    quote! { ::mires_react::__private::mires::js_slot_get(__mires_entry, #if_slot) },
                    parent_expr,
                    outer_env,
                    row_known,
                    loop_local_names,
                );
                let raw_places = collect_dom_if_places(spec, row_known);
                let filtered = filter_row_dep_places(&raw_places, outer_env, loop_local_names);
                match filtered {
                    None => out_stmts.push(quote! { { #inner } }),
                    Some(places) if places.is_empty() => out_stmts.push(quote! {
                        if __mires_is_new {
                            #inner
                        }
                    }),
                    Some(places) => {
                        let dep_slots: Vec<u32> =
                            places.iter().map(|_| alloc_row_dep_slot()).collect();
                        out_stmts.push(emit_row_entry_dep_gate(
                            &places,
                            &dep_slots,
                            quote! { __mires_is_new },
                            inner,
                        ));
                    }
                }
            }
        }
    }
}

fn emit_if_patch_core(
    spec: &DomIfSpec,
    if_plan: &DomIfMountPlan,
    if_raw_expr: TokenStream,
    parent_expr: Option<TokenStream>,
    outer_env: &BindingEnv,
    row_known: &BTreeSet<String>,
    loop_local_names: &BTreeSet<String>,
) -> TokenStream {
    let mut br_expr = quote! { -1_i32 };
    for (bidx, br) in spec.branches.iter().enumerate().rev() {
        let val = if matches!(if_plan.branch_plans[bidx].kind, BranchPlanKind::Empty) {
            quote! { -1_i32 }
        } else {
            let i = bidx as i32;
            quote! { #i }
        };
        if let Some(cond) = &br.cond {
            br_expr = quote! { if #cond { #val } else { #br_expr } };
        } else {
            br_expr = val;
        }
    }

    let if_var = Ident::new("__mires_if", Span::call_site());
    let prev_br_var = Ident::new("__mires_prev_br", Span::mixed_site());
    let switch_clear = emit_if_switch_clear(if_plan, &if_var, &prev_br_var);

    let arms: Vec<TokenStream> = if_plan
        .branch_plans
        .iter()
        .enumerate()
        .filter(|(_, bp)| !matches!(bp.kind, BranchPlanKind::Empty))
        .map(|(bidx, bp)| {
            let br_i32 = bidx as i32;
            let body = emit_branch_arm(br_i32, bp, outer_env, row_known, loop_local_names);
            quote! { #br_i32 => { #body } }
        })
        .collect();

    let parent_bind = parent_expr
        .map(|pe| quote! { let __mires_if_parent = #pe; })
        .unwrap_or_default();

    quote! {
        #parent_bind
        let #if_var = #if_raw_expr;
        let __mires_br: i32 = #br_expr;
        let #prev_br_var = ::mires_react::__private::dom_if_branch(#if_var);
        let __mires_is_new = __mires_br != #prev_br_var;
        if __mires_is_new && #prev_br_var >= 0 {
            #switch_clear
        }
        match __mires_br {
            #(#arms)*
            _ => {}
        }
    }
}

fn emit_if_switch_clear(ip: &DomIfMountPlan, if_var: &Ident, prev_br_var: &Ident) -> TokenStream {
    let any_teardown = ip.branch_plans.iter().any(branch_has_teardown);
    let teardown_dispatch = if any_teardown {
        let state_var = Ident::new("__mires_prev_st", Span::mixed_site());
        let arms: Vec<TokenStream> = ip
            .branch_plans
            .iter()
            .enumerate()
            .filter(|(_, bp)| branch_has_teardown(bp))
            .map(|(bidx, bp)| {
                let b_i32 = bidx as i32;
                let body = emit_branch_teardown_body(bp, &state_var, true);
                quote! { #b_i32 => { #body } }
            })
            .collect();
        quote! {
            let #state_var = ::mires_react::__private::dom_if_state(#if_var);
            match #prev_br_var {
                #(#arms)*
                _ => {}
            }
        }
    } else {
        quote! {}
    };
    quote! {
        #teardown_dispatch
        ::mires_react::__private::dom_if_clear(
            #if_var,
            ::mires_react::__private::mires::JsValue::null(),
        );
    }
}

fn emit_branch_arm(
    br_i32: i32,
    bp: &BranchPlan,
    outer_env: &BindingEnv,
    row_known: &BTreeSet<String>,
    loop_local_names: &BTreeSet<String>,
) -> TokenStream {
    match &bp.kind {
        BranchPlanKind::Empty => quote! {},
        BranchPlanKind::SingleStaticComponent(comp) => {
            let path = &comp.path;
            let props_expr = emit_comp_props_expr(comp);
            quote! {
                let __mires_p = #props_expr;
                if __mires_is_new {
                    let __mires_ch = #path::__mires_dom_mount(__mires_p);
                    ::mires_react::__private::dom_if_set(
                        __mires_if,
                        #br_i32,
                        __mires_ch.as_value(),
                        ::mires_react::__private::arr1(__mires_ch.el()),
                    );
                } else {
                    #path::__mires_dom_patch(
                        ::mires_react::__private::DomCtrl::from_raw(
                            ::mires_react::__private::dom_if_state(__mires_if),
                        ),
                        __mires_p,
                    );
                }
            }
        }
        BranchPlanKind::General(g) => {
            let node_exprs: Vec<TokenStream> =
                g.top_node_vars.iter().map(|v| quote! { #v }).collect();
            let nodes_arr = memo::emit_js_array_expr(&node_exprs);

            if g.slot_count == 0 && g.patch_ops.is_empty() && g.top_static_children.is_empty() {
                let pre = &g.pre_entry_stmts;
                return quote! {
                    if __mires_is_new {
                        #(#pre)*
                        ::mires_react::__private::dom_if_set(
                            __mires_if,
                            #br_i32,
                            ::mires_react::__private::mires::JsValue::undefined(),
                            #nodes_arr,
                        );
                    }
                };
            }

            let mut branch_patch_stmts: Vec<TokenStream> = Vec::new();
            let mut extra_dep_slots = 0u32;
            let base_slot_count = g.slot_count;
            let mut alloc_dep_slot = || -> u32 {
                let s = base_slot_count + extra_dep_slots;
                extra_dep_slots += 1;
                s
            };
            let list_plans_refs: Vec<&KeyedListMountPlan> =
                g.list_plans.iter().map(|(lp, _)| lp).collect();
            let if_plans_refs: Vec<&DomIfMountPlan> = g.if_plans.iter().map(|(ip, _)| ip).collect();
            emit_row_patch_ops(
                &g.patch_ops,
                &list_plans_refs,
                &if_plans_refs,
                outer_env,
                row_known,
                loop_local_names,
                &mut alloc_dep_slot,
                &mut branch_patch_stmts,
            );

            let pre = &g.pre_entry_stmts;
            let top_mounts: Vec<TokenStream> = g
                .top_static_children
                .iter()
                .map(|(_, ch_var, el_var, comp)| {
                    let path = &comp.path;
                    let props_expr = emit_comp_props_expr(comp);
                    quote! {
                        let __mires_tc = #path::__mires_dom_mount(#props_expr);
                        let #el_var = __mires_tc.el();
                        let #ch_var = __mires_tc.as_value();
                    }
                })
                .collect();
            let cleanups_init = if g.cleanups_slot.is_some() {
                quote! { let __mires_cleanups = ::mires_react::__private::arr0(); }
            } else {
                quote! {}
            };
            let slot_var_inits: Vec<TokenStream> = g
                .slot_inits
                .iter()
                .filter_map(|(slot, init_expr)| {
                    if let Some(RowSlotInit::LocalVar(v)) = g.row_inits.get(*slot as usize) {
                        Some(quote! { let #v = #init_expr; })
                    } else {
                        None
                    }
                })
                .collect();
            let mut elems: Vec<TokenStream> = g
                .row_inits
                .iter()
                .map(|init| match init {
                    RowSlotInit::LocalVar(v) => quote! { #v },
                    RowSlotInit::Undefined => {
                        quote! { ::mires_react::__private::mires::JsValue::undefined() }
                    }
                    RowSlotInit::False => {
                        quote! { ::mires_react::__private::mires::JsValue::erase(false) }
                    }
                })
                .collect();
            for _ in 0..extra_dep_slots {
                elems.push(quote! { ::mires_react::__private::memo_sentinel() });
            }
            let entry_arr = memo::emit_js_array_expr(&elems);
            let event_binds: Vec<TokenStream> = g
                .event_inits
                .iter()
                .map(|(node_var, react_name, handler_slot)| {
                    quote! {
                        ::mires_react::__private::dom_bind_row_event(
                            #node_var,
                            #react_name,
                            __mires_new_entry,
                            #handler_slot,
                            __mires_cleanups,
                        );
                    }
                })
                .collect();
            let top_patches: Vec<TokenStream> = g
                .top_static_children
                .iter()
                .map(|(child_slot, _, _, comp)| {
                    let path = &comp.path;
                    let props_expr = emit_comp_props_expr(comp);
                    quote! {
                        #path::__mires_dom_patch(
                            ::mires_react::__private::DomCtrl::from_raw(
                                ::mires_react::__private::mires::js_slot_get(__mires_e, #child_slot),
                            ),
                            #props_expr,
                        );
                    }
                })
                .collect();

            if branch_patch_stmts.is_empty() {
                quote! {
                    if __mires_is_new {
                        #(#pre)*
                        #(#top_mounts)*
                        #cleanups_init
                        #(#slot_var_inits)*
                        let __mires_new_entry = #entry_arr;
                        #(#event_binds)*
                        ::mires_react::__private::dom_if_set(
                            __mires_if,
                            #br_i32,
                            __mires_new_entry,
                            #nodes_arr,
                        );
                    } else {
                        let __mires_e = ::mires_react::__private::dom_if_state(__mires_if);
                        #(#top_patches)*
                    }
                }
            } else {
                quote! {
                    let __mires_entry = if __mires_is_new {
                        #(#pre)*
                        #(#top_mounts)*
                        #cleanups_init
                        #(#slot_var_inits)*
                        let __mires_new_entry = #entry_arr;
                        #(#event_binds)*
                        ::mires_react::__private::dom_if_set(
                            __mires_if,
                            #br_i32,
                            __mires_new_entry,
                            #nodes_arr,
                        );
                        __mires_new_entry
                    } else {
                        let __mires_e = ::mires_react::__private::dom_if_state(__mires_if);
                        #(#top_patches)*
                        __mires_e
                    };
                    #(#branch_patch_stmts)*
                }
            }
        }
    }
}

fn emit_row_nested_list_patch<F: FnMut() -> u32>(
    spec: &KeyedListSpec,
    lp: &KeyedListMountPlan,
    outer_env: &BindingEnv,
    row_known: &BTreeSet<String>,
    loop_local_names: &BTreeSet<String>,
    alloc_row_dep_slot: &mut F,
) -> TokenStream {
    let list_slot = lp.list_slot;
    let unmount_fn = &lp.unmount_fn_expr;
    let nested_loop = emit_keyed_list_loop(
        spec,
        quote! { ::mires_react::__private::mires::js_slot_get(__mires_entry, #list_slot) },
        unmount_fn,
        outer_env,
    );
    let inner_places = collect_keyed_list_body_places(spec, row_known);
    let filtered = filter_row_dep_places(&inner_places, outer_env, loop_local_names);

    if let (Some(cond), Some(open_slot)) = (&spec.guard_cond, lp.was_open_slot) {
        let run_when_open = match filtered {
            None => quote! {
                ::mires_react::__private::mires::js_slot_set(
                    __mires_entry,
                    #open_slot,
                    ::mires_react::__private::mires::JsValue::erase(true),
                );
                #nested_loop
            },
            Some(places) if places.is_empty() => quote! {
                if !__mires_was_open {
                    ::mires_react::__private::mires::js_slot_set(
                        __mires_entry,
                        #open_slot,
                        ::mires_react::__private::mires::JsValue::erase(true),
                    );
                    #nested_loop
                }
            },
            Some(places) => {
                let dep_slots: Vec<u32> = places.iter().map(|_| alloc_row_dep_slot()).collect();
                emit_row_entry_dep_gate(
                    &places,
                    &dep_slots,
                    quote! { !__mires_was_open },
                    quote! {
                        ::mires_react::__private::mires::js_slot_set(
                            __mires_entry,
                            #open_slot,
                            ::mires_react::__private::mires::JsValue::erase(true),
                        );
                        #nested_loop
                    },
                )
            }
        };
        return quote! {
            let __mires_was_open = ::mires_react::__private::mires::js_slot_get(
                __mires_entry,
                #open_slot,
            )
            .strictly_equals(::mires_react::__private::mires::JsValue::erase(true));
            if #cond {
                #run_when_open
            } else if __mires_was_open {
                ::mires_react::__private::DomKeyedList::from_raw(
                    ::mires_react::__private::mires::js_slot_get(__mires_entry, #list_slot),
                )
                .clear_if_nonempty(#unmount_fn);
                ::mires_react::__private::mires::js_slot_set(
                    __mires_entry,
                    #open_slot,
                    ::mires_react::__private::mires::JsValue::erase(false),
                );
            }
        };
    }

    match filtered {
        None => nested_loop,
        Some(places) if places.is_empty() => quote! {
            if __mires_is_new {
                #nested_loop
            }
        },
        Some(places) => {
            let dep_slots: Vec<u32> = places.iter().map(|_| alloc_row_dep_slot()).collect();
            emit_row_entry_dep_gate(&places, &dep_slots, quote! { __mires_is_new }, nested_loop)
        }
    }
}

fn filter_row_dep_places(
    raw: &[DepPlace],
    outer_env: &BindingEnv,
    loop_locals: &BTreeSet<String>,
) -> Option<Vec<DepPlace>> {
    let mut out = Vec::new();
    for place in raw {
        let root = place.root_name();
        if loop_locals.contains(&root) {
            memo::push_unique_place(&mut out, place.clone());
            continue;
        }
        match outer_env.bindings.get(&root) {
            Some(BindingState::Stable { .. }) => continue,
            Some(BindingState::Reactive { raw_js_dep, .. }) => {
                if let Some(raw_id) = raw_js_dep {
                    memo::push_unique_place(&mut out, DepPlace::Ident(raw_id.clone()));
                } else {
                    memo::push_unique_place(&mut out, place.clone());
                }
            }
            Some(_) => return None,
            None => continue,
        }
    }
    Some(out)
}

fn emit_row_entry_dep_gate(
    places: &[DepPlace],
    dep_slots: &[u32],
    force_expr: TokenStream,
    body: TokenStream,
) -> TokenStream {
    let check_vars: Vec<Ident> = (0..places.len())
        .map(|i| format_ident!("__mires_rc{i}", span = Span::mixed_site()))
        .collect();
    let checks = places
        .iter()
        .zip(dep_slots)
        .zip(&check_vars)
        .map(|((place, &slot), cv)| {
            let expr = place.to_expr_tokens();
            quote! {
                let #cv = ::mires_react::__private::memo_eq_probe(&#expr)
                    .check_entry(__mires_prev_chk, #slot);
            }
        });
    let stores = places
        .iter()
        .zip(dep_slots)
        .zip(&check_vars)
        .map(|((place, &slot), cv)| {
            let expr = place.to_expr_tokens();
            quote! {
                if #cv.is_dirty() {
                    let __mires_enc = ::mires_react::__private::memo_eq_probe(&#expr)
                        .encode_entry(__mires_prev_chk, #slot, #cv);
                    ::mires_react::__private::mires::js_slot_set(__mires_entry, #slot, __mires_enc);
                }
            }
        });
    quote! {
        {
            let __mires_force = #force_expr;
            let __mires_prev_chk = if __mires_force {
                ::mires_react::__private::mires::JsValue::undefined()
            } else {
                __mires_entry
            };
            #(#checks)*
            if __mires_force || #(#check_vars.is_dirty())||* {
                #(#stores)*
                #body
            }
        }
    }
}

fn wrap_ctrl_dep_gate(
    raw_places: &[DepPlace],
    env: &BindingEnv,
    alloc: &mut SlotAlloc,
    cache_ident: &Ident,
    body: TokenStream,
) -> TokenStream {
    wrap_ctrl_dep_gate_with_extra(raw_places, env, alloc, cache_ident, quote! {}, body)
}

fn wrap_ctrl_dep_gate_with_extra(
    raw_places: &[DepPlace],
    env: &BindingEnv,
    alloc: &mut SlotAlloc,
    cache_ident: &Ident,
    extra_force: TokenStream,
    body: TokenStream,
) -> TokenStream {
    let Some(eff) = env.resolve_effective_deps(raw_places) else {
        return quote! { { #body } };
    };
    let force_cond = if extra_force.is_empty() {
        quote! { __mires_force_patch }
    } else {
        quote! { __mires_force_patch || #extra_force }
    };
    if eff.places.is_empty() {
        return quote! {
            {
                if #force_cond {
                    #body
                }
            }
        };
    }
    let DepCheckBundle {
        check_stmts,
        dirty_exprs,
        store_stmts,
    } = memo::emit_dep_checks(&eff.places, env, alloc, cache_ident);
    if dirty_exprs.is_empty() {
        return quote! {
            {
                if #force_cond {
                    #body
                }
            }
        };
    }
    quote! {
        {
            #(#check_stmts)*
            if #force_cond || #(#dirty_exprs)||* {
                #(#store_stmts)*
                #body
            }
        }
    }
}

fn ctrl_node_expr(handle: NodeHandle) -> TokenStream {
    match handle {
        NodeHandle::Root => quote! { __mires_ctrl.el() },
        NodeHandle::Indexed(idx) => quote! { __mires_ctrl.get_node(#idx) },
        NodeHandle::IfParent => {
            unreachable!("invariant: IfParent only appears inside DomIf branches")
        }
    }
}

fn row_node_expr(handle: NodeHandle) -> TokenStream {
    match handle {
        NodeHandle::Root => {
            quote! { ::mires_react::__private::mires::js_slot_get(__mires_entry, 0u32) }
        }
        NodeHandle::Indexed(slot) => {
            quote! { ::mires_react::__private::mires::js_slot_get(__mires_entry, #slot) }
        }
        NodeHandle::IfParent => quote! { __mires_if_parent },
    }
}

fn emit_prev_read(slot: u32, is_row: bool) -> TokenStream {
    if is_row {
        quote! { ::mires_react::__private::mires::js_slot_get(__mires_entry, #slot) }
    } else {
        quote! { __mires_ctrl.get_slot(#slot) }
    }
}

fn emit_prev_write(slot: u32, val: TokenStream, is_row: bool) -> TokenStream {
    if is_row {
        quote! { ::mires_react::__private::mires::js_slot_set(__mires_entry, #slot, #val); }
    } else {
        quote! { __mires_ctrl.set_slot(#slot, #val); }
    }
}

fn emit_text_patch_core(
    node_expr: &TokenStream,
    prev_slot: u32,
    expr: &Expr,
    is_row: bool,
) -> TokenStream {
    let prev_read = emit_prev_read(prev_slot, is_row);
    let prev_write = emit_prev_write(prev_slot, quote! { __mires_np }, is_row);
    quote! {
        let __mires_tv = #expr;
        let __mires_tp = ::mires_react::__private::dom_text_probe(&__mires_tv);
        let __mires_next = __mires_tp.to_dom_text(__mires_tv);
        let __mires_np = ::mires_react::__private::dom_patch_text(
            #node_expr,
            #prev_read,
            __mires_next,
        );
        #prev_write
    }
}

fn emit_attr_patch_core(
    node_expr: &TokenStream,
    is_svg: bool,
    prev_slot: Option<u32>,
    attr: &DynAttr,
    is_row: bool,
) -> TokenStream {
    match attr {
        DynAttr::InputValue(v) | DynAttr::DefaultValue(v) => {
            let expr = expr_from_attr_value(v);
            quote! {
                ::mires_react::__private::dom_patch_input_value(
                    #node_expr,
                    ::mires_react::__private::prop_val(#expr),
                );
            }
        }
        DynAttr::InputChecked(v) | DynAttr::DefaultChecked(v) => {
            let expr = expr_from_attr_value(v);
            quote! {
                ::mires_react::__private::dom_patch_input_checked(
                    #node_expr,
                    ::mires_react::__private::prop_val(#expr),
                );
            }
        }
        DynAttr::Class(e) => {
            let slot = prev_slot.expect("invariant: Class has prev_slot");
            let pr = emit_prev_read(slot, is_row);
            let pw = emit_prev_write(slot, quote! { __mires_np }, is_row);
            quote! {
                let __mires_np = ::mires_react::__private::dom_patch_class(
                    #node_expr,
                    #pr,
                    ::mires_react::__private::prop_val(#e),
                    #is_svg,
                );
                #pw
            }
        }
        DynAttr::Title(e) => {
            let slot = prev_slot.expect("invariant: Title has prev_slot");
            let pr = emit_prev_read(slot, is_row);
            let pw = emit_prev_write(slot, quote! { __mires_np }, is_row);
            quote! {
                let __mires_np = ::mires_react::__private::dom_patch_title(
                    #node_expr,
                    #pr,
                    ::mires_react::__private::prop_val(#e),
                );
                #pw
            }
        }
        DynAttr::Style(v) => {
            let slot = prev_slot.expect("invariant: Style has prev_slot");
            let pr = emit_prev_read(slot, is_row);
            let pw = emit_prev_write(slot, quote! { __mires_np }, is_row);
            let expr = expr_from_attr_value(v);
            quote! {
                let __mires_np = ::mires_react::__private::dom_patch_style(
                    #node_expr,
                    #pr,
                    ::mires_react::__private::style_val(#expr),
                );
                #pw
            }
        }
        DynAttr::BoolAttr(name, e) => {
            let slot = prev_slot.expect("invariant: BoolAttr has prev_slot");
            let pr = emit_prev_read(slot, is_row);
            let pw = emit_prev_write(slot, quote! { __mires_np }, is_row);
            quote! {
                let __mires_np = ::mires_react::__private::dom_patch_bool_attr(
                    #node_expr,
                    #name,
                    #pr,
                    ::mires_react::__private::prop_val(#e),
                );
                #pw
            }
        }
        DynAttr::DataAriaAttr(name, e) => {
            let slot = prev_slot.expect("invariant: DataAriaAttr has prev_slot");
            let pr = emit_prev_read(slot, is_row);
            let pw = emit_prev_write(slot, quote! { __mires_np }, is_row);
            quote! {
                let __mires_np = ::mires_react::__private::dom_patch_data_aria_attr(
                    #node_expr,
                    #name,
                    #pr,
                    ::mires_react::__private::prop_val(#e),
                );
                #pw
            }
        }
        DynAttr::Attr(name, v) => {
            let slot = prev_slot.expect("invariant: Attr has prev_slot");
            let pr = emit_prev_read(slot, is_row);
            let pw = emit_prev_write(slot, quote! { __mires_np }, is_row);
            let expr = expr_from_attr_value(v);
            quote! {
                let __mires_np = ::mires_react::__private::dom_patch_attr(
                    #node_expr,
                    #name,
                    #pr,
                    ::mires_react::__private::prop_val(#expr),
                );
                #pw
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Helpers: Dependency Collection, AST Predicates, SVG/HTML Mapping, Cloning
// ---------------------------------------------------------------------------------------------

fn collect_dyn_attr_places(attr: &DynAttr, known: &BTreeSet<String>) -> Vec<DepPlace> {
    match attr {
        DynAttr::Class(e)
        | DynAttr::Title(e)
        | DynAttr::BoolAttr(_, e)
        | DynAttr::DataAriaAttr(_, e) => memo::collect_free_places_expr(e, known),
        DynAttr::InputValue(AttrValue::Expr(e))
        | DynAttr::InputChecked(AttrValue::Expr(e))
        | DynAttr::DefaultValue(AttrValue::Expr(e))
        | DynAttr::DefaultChecked(AttrValue::Expr(e))
        | DynAttr::Style(AttrValue::Expr(e))
        | DynAttr::Attr(_, AttrValue::Expr(e)) => memo::collect_free_places_expr(e, known),
        _ => Vec::new(),
    }
}

fn dyn_attr_worth_gate(attr: &DynAttr, env: &BindingEnv, raw_places: &[DepPlace]) -> bool {
    if matches!(attr, DynAttr::Style(_)) {
        return true;
    }
    if env.has_expensive_export_dep(raw_places) || raw_places.is_empty() {
        return true;
    }
    match attr {
        DynAttr::Class(e)
        | DynAttr::Title(e)
        | DynAttr::BoolAttr(_, e)
        | DynAttr::DataAriaAttr(_, e)
        | DynAttr::InputValue(AttrValue::Expr(e))
        | DynAttr::InputChecked(AttrValue::Expr(e))
        | DynAttr::Attr(_, AttrValue::Expr(e)) => expr_worth_gate(e, env, raw_places),
        _ => false,
    }
}

fn expr_worth_gate(expr: &Expr, env: &BindingEnv, raw_places: &[DepPlace]) -> bool {
    if env.has_expensive_export_dep(raw_places) || raw_places.is_empty() {
        return true;
    }
    // Gate allocating / call-heavy expressions when they depend on a strict subset of root sources.
    let allocates_or_calls = matches!(
        memo::unwrap_expr(expr),
        Expr::Macro(_) | Expr::Call(_) | Expr::MethodCall(_) | Expr::Block(_)
    );
    if !allocates_or_calls {
        return false;
    }
    env.resolve_effective_deps(raw_places)
        .is_some_and(|eff| env.is_strict_subset(&eff.root_sources))
}

fn collect_comp_props_places(comp: &ComponentElement, known: &BTreeSet<String>) -> Vec<DepPlace> {
    let mut places = Vec::new();
    for attr in &comp.attrs {
        if let ComponentAttr::Prop(p) = attr {
            if let AttrValue::Expr(e) = &p.value {
                for pl in memo::collect_free_places_expr(e, known) {
                    memo::push_unique_place(&mut places, pl);
                }
            }
        }
    }
    places
}

fn collect_keyed_list_body_places(spec: &KeyedListSpec, known: &BTreeSet<String>) -> Vec<DepPlace> {
    let mut col = PlaceCollector::new(known);
    visit_keyed_list_places(spec, &mut col, spec.with_wrapper.is_some());
    col.places
}

fn visit_keyed_list_places(
    spec: &KeyedListSpec,
    col: &mut PlaceCollector<'_>,
    include_guard: bool,
) {
    let has_sunk = !spec.sunk_stmts.is_empty();
    if has_sunk {
        col.shadowed.push(BTreeSet::new());
        for stmt in &spec.sunk_stmts {
            col.visit_stmt(stmt);
        }
    }
    let has_with = if let Some(ww) = &spec.with_wrapper {
        col.visit_expr(&ww.recv);
        let mut frame = BTreeSet::new();
        let mut w_ids = Vec::new();
        memo::collect_pat_idents(&ww.borrow_pat, &mut w_ids);
        for (id, _) in w_ids {
            frame.insert(id.to_string());
        }
        col.shadowed.push(frame);
        for stmt in &ww.setup_stmts {
            col.visit_stmt(stmt);
        }
        true
    } else {
        false
    };
    if include_guard {
        if let Some(c) = &spec.guard_cond {
            col.visit_expr(c);
        }
    }
    col.visit_expr(&spec.iter_expr);
    let mut frame = BTreeSet::new();
    let mut pat_ids = Vec::new();
    memo::collect_pat_idents(&spec.pat, &mut pat_ids);
    for (id, _) in pat_ids {
        frame.insert(id.to_string());
    }
    col.shadowed.push(frame);
    match &spec.item {
        KeyedItemSpec::Component(ci) => {
            for stmt in &ci.setup_stmts {
                col.visit_stmt(stmt);
            }
            if let KeyValue::Expr(e) = &ci.key {
                col.visit_expr(e);
            }
            for attr in &ci.comp.attrs {
                if let ComponentAttr::Prop(p) = attr {
                    if let AttrValue::Expr(e) = &p.value {
                        col.visit_expr(e);
                    }
                }
            }
        }
        KeyedItemSpec::Html(hi) => {
            for stmt in &hi.setup_stmts {
                col.visit_stmt(stmt);
            }
            if let KeyValue::Expr(e) = &hi.key {
                col.visit_expr(e);
            }
            visit_dom_html_places(&hi.root, col);
        }
    }
    col.shadowed.pop();
    if has_with {
        col.shadowed.pop();
    }
    if has_sunk {
        col.shadowed.pop();
    }
}

fn visit_dom_html_places(el: &DomHtmlEl, col: &mut PlaceCollector<'_>) {
    for attr in &el.dyn_attrs {
        match attr {
            DynAttr::Class(e)
            | DynAttr::Title(e)
            | DynAttr::BoolAttr(_, e)
            | DynAttr::DataAriaAttr(_, e)
            | DynAttr::InputValue(AttrValue::Expr(e))
            | DynAttr::InputChecked(AttrValue::Expr(e))
            | DynAttr::DefaultValue(AttrValue::Expr(e))
            | DynAttr::DefaultChecked(AttrValue::Expr(e))
            | DynAttr::Style(AttrValue::Expr(e))
            | DynAttr::Attr(_, AttrValue::Expr(e)) => col.visit_expr(e),
            _ => {}
        }
    }
    for ev in &el.events {
        col.visit_expr(&ev.handler);
    }
    for child in &el.children {
        match child {
            DomChild::Element(sub) => visit_dom_html_places(sub, col),
            DomChild::DynText(e) => col.visit_expr(e),
            DomChild::StaticComponent(comp) => {
                for attr in &comp.attrs {
                    if let ComponentAttr::Prop(p) = attr {
                        if let AttrValue::Expr(e) = &p.value {
                            col.visit_expr(e);
                        }
                    }
                }
            }
            DomChild::KeyedList(sub_spec) => visit_keyed_list_places(sub_spec, col, true),
            DomChild::If(sub_if) => visit_dom_if_places(sub_if, col),
            DomChild::StaticText(_) | DomChild::TopKeyedListRef(_) => {}
        }
    }
}

fn collect_dom_if_places(spec: &DomIfSpec, known: &BTreeSet<String>) -> Vec<DepPlace> {
    let mut col = PlaceCollector::new(known);
    visit_dom_if_places(spec, &mut col);
    col.places
}

fn visit_dom_if_places(spec: &DomIfSpec, col: &mut PlaceCollector<'_>) {
    for br in &spec.branches {
        if let Some(cond) = &br.cond {
            col.visit_expr(cond);
        }
        for child in &br.children {
            match child {
                DomChild::Element(sub) => visit_dom_html_places(sub, col),
                DomChild::DynText(e) => col.visit_expr(e),
                DomChild::StaticComponent(comp) => {
                    for attr in &comp.attrs {
                        if let ComponentAttr::Prop(p) = attr {
                            if let AttrValue::Expr(e) = &p.value {
                                col.visit_expr(e);
                            }
                        }
                    }
                }
                DomChild::KeyedList(sub_spec) => visit_keyed_list_places(sub_spec, col, true),
                DomChild::If(sub_if) => visit_dom_if_places(sub_if, col),
                DomChild::StaticText(_) | DomChild::TopKeyedListRef(_) => {}
            }
        }
    }
}

fn collect_if_free_roots(spec: &DomIfSpec) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    collect_all_if_idents(spec, &mut out);
    out
}

fn collect_all_if_idents(spec: &DomIfSpec, out: &mut BTreeSet<String>) {
    for br in &spec.branches {
        if let Some(cond) = &br.cond {
            collect_all_expr_idents(cond, out);
        }
        for child in &br.children {
            match child {
                DomChild::Element(sub) => collect_all_html_idents(sub, out),
                DomChild::DynText(e) => collect_all_expr_idents(e, out),
                DomChild::StaticComponent(comp) => {
                    for attr in &comp.attrs {
                        if let ComponentAttr::Prop(p) = attr {
                            if let AttrValue::Expr(e) = &p.value {
                                collect_all_expr_idents(e, out);
                            }
                        }
                    }
                }
                DomChild::KeyedList(sub) => {
                    out.extend(collect_keyed_list_free_roots(sub));
                }
                DomChild::If(sub_if) => collect_all_if_idents(sub_if, out),
                DomChild::StaticText(_) | DomChild::TopKeyedListRef(_) => {}
            }
        }
    }
}

fn collect_keyed_list_free_roots(spec: &KeyedListSpec) -> BTreeSet<String> {
    let mut all_idents = BTreeSet::new();
    collect_all_idents_list(spec, &mut all_idents);
    let mut pat_ids = Vec::new();
    memo::collect_pat_idents(&spec.pat, &mut pat_ids);
    for (id, _) in pat_ids {
        all_idents.remove(&id.to_string());
    }
    if let Some(ww) = &spec.with_wrapper {
        let mut w_ids = Vec::new();
        memo::collect_pat_idents(&ww.borrow_pat, &mut w_ids);
        for (id, _) in w_ids {
            all_idents.remove(&id.to_string());
        }
    }
    all_idents
}

fn collect_all_idents_list(spec: &KeyedListSpec, out: &mut BTreeSet<String>) {
    for s in &spec.sunk_stmts {
        collect_all_stmt_idents(s, out);
    }
    if let Some(ww) = &spec.with_wrapper {
        collect_all_expr_idents(&ww.recv, out);
        for s in &ww.setup_stmts {
            collect_all_stmt_idents(s, out);
        }
    }
    if let Some(c) = &spec.guard_cond {
        collect_all_expr_idents(c, out);
    }
    collect_all_expr_idents(&spec.iter_expr, out);
    match &spec.item {
        KeyedItemSpec::Component(ci) => {
            for s in &ci.setup_stmts {
                collect_all_stmt_idents(s, out);
            }
            if let KeyValue::Expr(e) = &ci.key {
                collect_all_expr_idents(e, out);
            }
            for attr in &ci.comp.attrs {
                if let ComponentAttr::Prop(p) = attr {
                    if let AttrValue::Expr(e) = &p.value {
                        collect_all_expr_idents(e, out);
                    }
                }
            }
        }
        KeyedItemSpec::Html(hi) => {
            for s in &hi.setup_stmts {
                collect_all_stmt_idents(s, out);
            }
            if let KeyValue::Expr(e) = &hi.key {
                collect_all_expr_idents(e, out);
            }
            collect_all_html_idents(&hi.root, out);
        }
    }
}

fn collect_all_html_idents(el: &DomHtmlEl, out: &mut BTreeSet<String>) {
    for attr in &el.dyn_attrs {
        match attr {
            DynAttr::Class(e)
            | DynAttr::Title(e)
            | DynAttr::BoolAttr(_, e)
            | DynAttr::DataAriaAttr(_, e)
            | DynAttr::InputValue(AttrValue::Expr(e))
            | DynAttr::InputChecked(AttrValue::Expr(e))
            | DynAttr::DefaultValue(AttrValue::Expr(e))
            | DynAttr::DefaultChecked(AttrValue::Expr(e))
            | DynAttr::Style(AttrValue::Expr(e))
            | DynAttr::Attr(_, AttrValue::Expr(e)) => collect_all_expr_idents(e, out),
            _ => {}
        }
    }
    for ev in &el.events {
        collect_all_expr_idents(&ev.handler, out);
    }
    for child in &el.children {
        match child {
            DomChild::Element(sub) => collect_all_html_idents(sub, out),
            DomChild::DynText(e) => collect_all_expr_idents(e, out),
            DomChild::StaticComponent(comp) => {
                for attr in &comp.attrs {
                    if let ComponentAttr::Prop(p) = attr {
                        if let AttrValue::Expr(e) = &p.value {
                            collect_all_expr_idents(e, out);
                        }
                    }
                }
            }
            DomChild::KeyedList(sub) => collect_all_idents_list(sub, out),
            DomChild::If(sub_if) => collect_all_if_idents(sub_if, out),
            DomChild::StaticText(_) | DomChild::TopKeyedListRef(_) => {}
        }
    }
}

fn collect_all_stmt_idents(stmt: &Stmt, out: &mut BTreeSet<String>) {
    let ts = quote! { #stmt };
    collect_idents_from_tokens(ts, out);
}

fn collect_all_expr_idents(expr: &Expr, out: &mut BTreeSet<String>) {
    let ts = quote! { #expr };
    collect_idents_from_tokens(ts, out);
}

fn collect_idents_from_tokens(ts: TokenStream, out: &mut BTreeSet<String>) {
    for tt in ts {
        match tt {
            proc_macro2::TokenTree::Ident(id) => {
                out.insert(id.to_string());
            }
            proc_macro2::TokenTree::Group(g) => collect_idents_from_tokens(g.stream(), out),
            _ => {}
        }
    }
}

fn split_for_loop_pat(pat: &Pat) -> (TokenStream, TokenStream) {
    if matches!(pat, Pat::Type(_)) {
        let tmp = Ident::new("__mires_it", Span::mixed_site());
        (quote! { #tmp }, quote! { let #pat = #tmp; })
    } else {
        (quote! { #pat }, quote! {})
    }
}

fn unwrap_for_iter_expr(mut expr: &Expr) -> &Expr {
    loop {
        match expr {
            Expr::Group(g) => expr = &g.expr,
            Expr::Paren(p) if p.attrs.is_empty() && expr_safe_without_for_parens(&p.expr) => {
                expr = &p.expr;
            }
            _ => return expr,
        }
    }
}

fn expr_safe_without_for_parens(expr: &Expr) -> bool {
    match expr {
        Expr::Struct(_) => false,
        Expr::Range(r) => {
            r.start.as_deref().is_none_or(expr_safe_without_for_parens)
                && r.end.as_deref().is_none_or(expr_safe_without_for_parens)
        }
        Expr::Reference(r) => expr_safe_without_for_parens(&r.expr),
        Expr::Unary(u) => expr_safe_without_for_parens(&u.expr),
        Expr::Binary(b) => {
            expr_safe_without_for_parens(&b.left) && expr_safe_without_for_parens(&b.right)
        }
        Expr::Cast(c) => expr_safe_without_for_parens(&c.expr),
        Expr::Paren(p) => expr_safe_without_for_parens(&p.expr),
        Expr::Group(g) => expr_safe_without_for_parens(&g.expr),
        Expr::Path(_)
        | Expr::Field(_)
        | Expr::Call(_)
        | Expr::MethodCall(_)
        | Expr::Index(_)
        | Expr::Lit(_)
        | Expr::Array(_)
        | Expr::Tuple(_)
        | Expr::Block(_) => true,
        _ => false,
    }
}

fn emit_key_expr(key: &KeyValue) -> TokenStream {
    match key {
        KeyValue::Lit(lit) => quote! { ::mires_react::__private::into_key(#lit) },
        KeyValue::Expr(expr) => quote! { ::mires_react::__private::into_key(#expr) },
    }
}

fn emit_comp_props_expr(comp: &ComponentElement) -> TokenStream {
    let mut plain = rsx::PlainExpander::default();
    rsx::expand_component_props(comp, &mut plain)
}

fn emit_event_handler_val(ev: &DomEvent) -> TokenStream {
    let event_ty = ev.event_kind.type_ident();
    let handler = &ev.handler;
    let val_fn = if rsx::is_closure_expr(handler) {
        quote! { ::mires_react::__private::event_closure_val }
    } else {
        quote! { ::mires_react::__private::event_val }
    };
    quote! { #val_fn::<::mires_react::__private::#event_ty, _>(#handler) }
}

fn block_has_forbidden_call(block: &Block) -> bool {
    block.stmts.iter().any(stmt_has_forbidden_call)
}

fn stmt_has_forbidden_call(stmt: &Stmt) -> bool {
    match stmt {
        Stmt::Local(l) => l.init.as_ref().is_some_and(|i| {
            expr_has_forbidden_call(&i.expr)
                || i.diverge
                    .as_ref()
                    .is_some_and(|(_, d)| expr_has_forbidden_call(d))
        }),
        Stmt::Expr(e, _) => expr_has_forbidden_call(e),
        Stmt::Macro(m) if memo::path_ends_with(&m.mac.path, "rsx") => {
            rsx::parse_rsx_tokens(m.mac.tokens.clone())
                .ok()
                .is_some_and(|n| rsx_node_has_forbidden_call(&n))
        }
        Stmt::Item(_) | Stmt::Macro(_) => false,
    }
}

fn expr_has_forbidden_call(expr: &Expr) -> bool {
    match expr {
        Expr::MethodCall(mc) => {
            if mc.method == "provider" && mc.args.len() == 2 {
                return true;
            }
            expr_has_forbidden_call(&mc.receiver) || mc.args.iter().any(expr_has_forbidden_call)
        }
        Expr::Call(ec) => {
            if let Expr::Path(p) = memo::unwrap_expr(&ec.func) {
                if p.path
                    .segments
                    .last()
                    .is_some_and(|s| s.ident == "create_portal")
                {
                    return true;
                }
            }
            expr_has_forbidden_call(&ec.func) || ec.args.iter().any(expr_has_forbidden_call)
        }
        Expr::Macro(mac) if memo::is_rsx_macro(mac) => {
            rsx::parse_rsx_tokens(mac.mac.tokens.clone())
                .ok()
                .is_some_and(|n| rsx_node_has_forbidden_call(&n))
        }
        Expr::Block(eb) => block_has_forbidden_call(&eb.block),
        Expr::If(ei) => {
            expr_has_forbidden_call(&ei.cond)
                || block_has_forbidden_call(&ei.then_branch)
                || ei
                    .else_branch
                    .as_ref()
                    .is_some_and(|(_, e)| expr_has_forbidden_call(e))
        }
        Expr::Match(em) => {
            expr_has_forbidden_call(&em.expr)
                || em.arms.iter().any(|a| {
                    a.guard
                        .as_ref()
                        .is_some_and(|(_, g)| expr_has_forbidden_call(g))
                        || expr_has_forbidden_call(&a.body)
                })
        }
        Expr::Closure(cl) => expr_has_forbidden_call(&cl.body),
        Expr::ForLoop(ef) => {
            expr_has_forbidden_call(&ef.expr) || block_has_forbidden_call(&ef.body)
        }
        Expr::While(ew) => expr_has_forbidden_call(&ew.cond) || block_has_forbidden_call(&ew.body),
        Expr::Loop(el) => block_has_forbidden_call(&el.body),
        Expr::Paren(p) => expr_has_forbidden_call(&p.expr),
        Expr::Group(g) => expr_has_forbidden_call(&g.expr),
        Expr::Tuple(t) => t.elems.iter().any(expr_has_forbidden_call),
        Expr::Array(a) => a.elems.iter().any(expr_has_forbidden_call),
        Expr::Binary(b) => expr_has_forbidden_call(&b.left) || expr_has_forbidden_call(&b.right),
        Expr::Unary(u) => expr_has_forbidden_call(&u.expr),
        Expr::Reference(r) => expr_has_forbidden_call(&r.expr),
        Expr::Field(f) => expr_has_forbidden_call(&f.base),
        Expr::Index(i) => expr_has_forbidden_call(&i.expr) || expr_has_forbidden_call(&i.index),
        Expr::Cast(c) => expr_has_forbidden_call(&c.expr),
        Expr::Assign(a) => expr_has_forbidden_call(&a.left) || expr_has_forbidden_call(&a.right),
        Expr::Struct(s) => {
            s.fields.iter().any(|f| expr_has_forbidden_call(&f.expr))
                || s.rest.as_ref().is_some_and(|r| expr_has_forbidden_call(r))
        }
        _ => false,
    }
}

fn rsx_node_has_forbidden_call(node: &RsxNode) -> bool {
    match node {
        RsxNode::Html(el) => {
            el.attrs.iter().any(|a| match a {
                HtmlAttr::Prop {
                    value: AttrValue::Expr(e),
                    ..
                } => expr_has_forbidden_call(e),
                HtmlAttr::Event { handler, .. } => expr_has_forbidden_call(handler),
                HtmlAttr::Spread(e) => expr_has_forbidden_call(e),
                HtmlAttr::Prop { .. } => false,
            }) || el.children.iter().any(rsx_child_has_forbidden_call)
        }
        RsxNode::Component(c) => {
            c.attrs.iter().any(|a| match a {
                ComponentAttr::Prop(p) => {
                    matches!(&p.value, AttrValue::Expr(e) if expr_has_forbidden_call(e))
                }
                ComponentAttr::Spread(e) => expr_has_forbidden_call(e),
            }) || c.children.iter().any(rsx_child_has_forbidden_call)
        }
        RsxNode::Fragment(f) => f.children.iter().any(rsx_child_has_forbidden_call),
    }
}

fn rsx_child_has_forbidden_call(child: &RsxChild) -> bool {
    match child {
        RsxChild::Node(n) => rsx_node_has_forbidden_call(n),
        RsxChild::Expr(e) => expr_has_forbidden_call(e),
        RsxChild::For(f) => {
            expr_has_forbidden_call(&f.iter) || f.body.iter().any(rsx_child_has_forbidden_call)
        }
        RsxChild::If(ri) => rsx_if_has_forbidden_call(ri),
        RsxChild::Text(_) => false,
    }
}

fn rsx_if_has_forbidden_call(rsx_if: &RsxIf) -> bool {
    if expr_has_forbidden_call(&rsx_if.cond)
        || rsx_if
            .then_children
            .iter()
            .any(rsx_child_has_forbidden_call)
    {
        return true;
    }
    match &rsx_if.else_branch {
        None => false,
        Some(RsxElse::ElseIf(next)) => rsx_if_has_forbidden_call(next),
        Some(RsxElse::Else(children)) => children.iter().any(rsx_child_has_forbidden_call),
    }
}

fn extract_simple_local_ident(pat: &Pat, require_mut: bool) -> Option<(Ident, Option<&Type>)> {
    let (inner, ty) = match pat {
        Pat::Type(pt) => (pt.pat.as_ref(), Some(pt.ty.as_ref())),
        other => (other, None),
    };
    let Pat::Ident(pi) = inner else {
        return None;
    };
    if pi.by_ref.is_some() || pi.subpat.is_some() {
        return None;
    }
    if require_mut && pi.mutability.is_none() {
        return None;
    }
    if !require_mut && pi.mutability.is_some() {
        return None;
    }
    Some((pi.ident.clone(), ty))
}

fn is_vec_element_or_infer_type(ty: &Type) -> bool {
    let Type::Path(tp) = memo::unwrap_type(ty) else {
        return false;
    };
    if tp.qself.is_some() {
        return false;
    }
    let Some(last) = tp.path.segments.last() else {
        return false;
    };
    if last.ident != "Vec" {
        return false;
    }
    let syn::PathArguments::AngleBracketed(ab) = &last.arguments else {
        return false;
    };
    if ab.args.len() != 1 {
        return false;
    }
    match ab.args.first() {
        Some(syn::GenericArgument::Type(inner)) => match memo::unwrap_type(inner) {
            Type::Infer(_) => true,
            Type::Path(itp) => {
                itp.qself.is_none()
                    && itp
                        .path
                        .segments
                        .last()
                        .is_some_and(|s| s.ident == "Element")
            }
            _ => false,
        },
        _ => false,
    }
}

fn turbofish_is_vec_element_or_infer(turbo: &syn::AngleBracketedGenericArguments) -> bool {
    if turbo.args.len() != 1 {
        return false;
    }
    matches!(
        turbo.args.first(),
        Some(syn::GenericArgument::Type(ty)) if is_vec_element_or_infer_type(ty)
    )
}

fn is_empty_vec_init(expr: &Expr) -> bool {
    match memo::unwrap_expr(expr) {
        Expr::Call(ec) => {
            let Expr::Path(p) = memo::unwrap_expr(&ec.func) else {
                return false;
            };
            let segs: Vec<String> = p
                .path
                .segments
                .iter()
                .map(|s| s.ident.to_string())
                .collect();
            let is_vec_new = segs.len() >= 2
                && segs[segs.len() - 2] == "Vec"
                && segs[segs.len() - 1] == "new"
                && ec.args.is_empty();
            let is_vec_cap = segs.len() >= 2
                && segs[segs.len() - 2] == "Vec"
                && segs[segs.len() - 1] == "with_capacity"
                && ec.args.len() == 1
                && !memo::expr_has_hook(&ec.args[0])
                && !memo::expr_contains_rsx(&ec.args[0])
                && !memo::expr_has_early_return(&ec.args[0]);
            is_vec_new || is_vec_cap
        }
        Expr::Macro(m) => memo::path_ends_with(&m.mac.path, "vec") && m.mac.tokens.is_empty(),
        _ => false,
    }
}

fn single_path_ident_name(expr: &Expr) -> Option<String> {
    let Expr::Path(p) = memo::unwrap_expr(expr) else {
        return None;
    };
    if p.qself.is_none() && p.path.leading_colon.is_none() && p.path.segments.len() == 1 {
        Some(p.path.segments[0].ident.to_string())
    } else {
        None
    }
}

fn is_ident_expr(expr: &Expr, target: &str) -> bool {
    single_path_ident_name(expr).as_deref() == Some(target)
}

fn stmt_binds_any(stmt: &Stmt, targets: &BTreeSet<String>) -> bool {
    if let Stmt::Local(l) = stmt {
        let mut ids = Vec::new();
        memo::collect_pat_idents(&l.pat, &mut ids);
        return ids.iter().any(|(id, _)| targets.contains(&id.to_string()));
    }
    false
}

fn stmt_mentions_or_binds_any(stmt: &Stmt, targets: &BTreeSet<String>) -> bool {
    if stmt_binds_any(stmt, targets) {
        return true;
    }
    let mut col = PlaceCollector::new(targets);
    col.visit_stmt(stmt);
    !col.places.is_empty()
}

fn expr_mentions_any(expr: &Expr, targets: &BTreeSet<String>) -> bool {
    !memo::collect_free_places_expr(expr, targets).is_empty()
}

fn rsx_node_mentions_any(node: &RsxNode, targets: &BTreeSet<String>) -> bool {
    !memo::collect_free_places_rsx(node, targets).is_empty()
}

fn component_attrs_mention_any(comp: &ComponentElement, targets: &BTreeSet<String>) -> bool {
    comp.attrs.iter().any(|a| match a {
        ComponentAttr::Prop(p) => {
            matches!(&p.value, AttrValue::Expr(e) if expr_mentions_any(e, targets))
        }
        ComponentAttr::Spread(e) => expr_mentions_any(e, targets),
    })
}

fn keyed_list_mentions_any(spec: &KeyedListSpec, targets: &BTreeSet<String>) -> bool {
    let mut col = PlaceCollector::new(targets);
    visit_keyed_list_places(spec, &mut col, true);
    !col.places.is_empty()
}

fn if_spec_mentions_any(spec: &DomIfSpec, targets: &BTreeSet<String>) -> bool {
    let mut col = PlaceCollector::new(targets);
    visit_dom_if_places(spec, &mut col);
    !col.places.is_empty()
}

fn collect_meta_html(
    el: &DomHtmlEl,
    child_map: &mut BTreeMap<String, Path>,
    has_dyn_text: &mut bool,
) {
    for child in &el.children {
        match child {
            DomChild::Element(sub) => collect_meta_html(sub, child_map, has_dyn_text),
            DomChild::DynText(_) => *has_dyn_text = true,
            DomChild::StaticComponent(comp) => {
                let p = &comp.path;
                let key = quote! { #p }.to_string();
                child_map.entry(key).or_insert_with(|| comp.path.clone());
            }
            DomChild::KeyedList(spec) => collect_meta_list(spec, child_map, has_dyn_text),
            DomChild::If(spec) => collect_meta_if(spec, child_map, has_dyn_text),
            DomChild::StaticText(_) | DomChild::TopKeyedListRef(_) => {}
        }
    }
}

fn collect_meta_if(
    spec: &DomIfSpec,
    child_map: &mut BTreeMap<String, Path>,
    has_dyn_text: &mut bool,
) {
    for br in &spec.branches {
        for child in &br.children {
            match child {
                DomChild::Element(sub) => collect_meta_html(sub, child_map, has_dyn_text),
                DomChild::DynText(_) => *has_dyn_text = true,
                DomChild::StaticComponent(comp) => {
                    let p = &comp.path;
                    let key = quote! { #p }.to_string();
                    child_map.entry(key).or_insert_with(|| comp.path.clone());
                }
                DomChild::KeyedList(sub_list) => {
                    collect_meta_list(sub_list, child_map, has_dyn_text);
                }
                DomChild::If(sub_if) => collect_meta_if(sub_if, child_map, has_dyn_text),
                DomChild::StaticText(_) | DomChild::TopKeyedListRef(_) => {}
            }
        }
    }
}

fn collect_meta_list(
    spec: &KeyedListSpec,
    child_map: &mut BTreeMap<String, Path>,
    has_dyn_text: &mut bool,
) {
    match &spec.item {
        KeyedItemSpec::Component(ci) => {
            let p = &ci.comp.path;
            let key = quote! { #p }.to_string();
            child_map.entry(key).or_insert_with(|| ci.comp.path.clone());
        }
        KeyedItemSpec::Html(hi) => collect_meta_html(&hi.root, child_map, has_dyn_text),
    }
}

fn keyed_list_has_dyn_text(spec: &KeyedListSpec) -> bool {
    let mut dummy = BTreeMap::new();
    let mut has = false;
    collect_meta_list(spec, &mut dummy, &mut has);
    has
}

fn is_svg_tag(tag: &str) -> bool {
    matches!(
        tag,
        "svg"
            | "g"
            | "rect"
            | "circle"
            | "ellipse"
            | "line"
            | "polyline"
            | "polygon"
            | "path"
            | "text"
            | "tspan"
            | "textPath"
            | "defs"
            | "use"
            | "symbol"
            | "clipPath"
            | "mask"
            | "pattern"
            | "linearGradient"
            | "radialGradient"
            | "stop"
            | "image"
            | "foreignObject"
            | "marker"
            | "filter"
            | "feBlend"
            | "feColorMatrix"
            | "feComponentTransfer"
            | "feComposite"
            | "feConvolveMatrix"
            | "feDiffuseLighting"
            | "feDisplacementMap"
            | "feDropShadow"
            | "feFlood"
            | "feFuncA"
            | "feFuncB"
            | "feFuncG"
            | "feFuncR"
            | "feGaussianBlur"
            | "feImage"
            | "feMerge"
            | "feMergeNode"
            | "feMorphology"
            | "feOffset"
            | "fePointLight"
            | "feSpecularLighting"
            | "feSpotLight"
            | "feTile"
            | "feTurbulence"
            | "animate"
            | "animateMotion"
            | "animateTransform"
            | "set"
            | "desc"
            | "metadata"
            | "switch"
            | "view"
    )
}

fn react_prop_to_dom_attr(js_name: &str, is_svg: bool) -> &str {
    if is_svg {
        match js_name {
            "className" => return "class",
            "strokeWidth" => return "stroke-width",
            "strokeOpacity" => return "stroke-opacity",
            "fillOpacity" => return "fill-opacity",
            "strokeDasharray" => return "stroke-dasharray",
            "strokeDashoffset" => return "stroke-dashoffset",
            "strokeLinecap" => return "stroke-linecap",
            "strokeLinejoin" => return "stroke-linejoin",
            "strokeMiterlimit" => return "stroke-miterlimit",
            "fillRule" => return "fill-rule",
            "clipRule" => return "clip-rule",
            "clipPath" => return "clip-path",
            "fontSize" => return "font-size",
            "fontWeight" => return "font-weight",
            "fontFamily" => return "font-family",
            "fontStyle" => return "font-style",
            "textAnchor" => return "text-anchor",
            "dominantBaseline" => return "dominant-baseline",
            "alignmentBaseline" => return "alignment-baseline",
            "baselineShift" => return "baseline-shift",
            "letterSpacing" => return "letter-spacing",
            "wordSpacing" => return "word-spacing",
            "stopColor" => return "stop-color",
            "stopOpacity" => return "stop-opacity",
            "floodColor" => return "flood-color",
            "floodOpacity" => return "flood-opacity",
            "lightingColor" => return "lighting-color",
            "colorInterpolation" => return "color-interpolation",
            "colorInterpolationFilters" => return "color-interpolation-filters",
            "pointerEvents" => return "pointer-events",
            "shapeRendering" => return "shape-rendering",
            "imageRendering" => return "image-rendering",
            "textRendering" => return "text-rendering",
            "vectorEffect" => return "vector-effect",
            "paintOrder" => return "paint-order",
            "markerStart" => return "marker-start",
            "markerMid" => return "marker-mid",
            "markerEnd" => return "marker-end",
            other => return other,
        }
    }
    ssr::react_prop_to_html_attr(js_name)
}

fn static_str_from_attr(value: &AttrValue) -> Option<String> {
    match value {
        AttrValue::Lit(lit) => Some(lit.value()),
        AttrValue::Expr(expr) => match memo::unwrap_expr(expr) {
            Expr::Lit(ExprLit {
                lit: Lit::Str(ls),
                attrs,
            }) if attrs.is_empty() => Some(ls.value()),
            _ => None,
        },
        AttrValue::BoolTrue(_) => None,
    }
}

fn static_bool_from_attr(value: &AttrValue) -> Option<bool> {
    match value {
        AttrValue::BoolTrue(_) => Some(true),
        AttrValue::Expr(expr) => match memo::unwrap_expr(expr) {
            Expr::Lit(ExprLit {
                lit: Lit::Bool(lb),
                attrs,
            }) if attrs.is_empty() => Some(lb.value),
            _ => None,
        },
        AttrValue::Lit(_) => None,
    }
}

fn static_data_aria_from_attr(value: &AttrValue) -> Option<String> {
    match value {
        AttrValue::Lit(lit) => Some(lit.value()),
        AttrValue::BoolTrue(_) => Some(String::from("true")),
        AttrValue::Expr(expr) => match memo::unwrap_expr(expr) {
            Expr::Lit(ExprLit { lit, attrs }) if attrs.is_empty() => match lit {
                Lit::Str(ls) => Some(ls.value()),
                Lit::Bool(lb) => Some(if lb.value {
                    String::from("true")
                } else {
                    String::from("false")
                }),
                Lit::Int(li) => Some(li.base10_digits().to_owned()),
                _ => None,
            },
            _ => None,
        },
    }
}

fn static_str_or_int_from_attr(value: &AttrValue) -> Option<String> {
    match value {
        AttrValue::Lit(lit) => Some(lit.value()),
        AttrValue::Expr(expr) => match memo::unwrap_expr(expr) {
            Expr::Lit(ExprLit { lit, attrs }) if attrs.is_empty() => match lit {
                Lit::Str(ls) => Some(ls.value()),
                Lit::Int(li) => Some(li.base10_digits().to_owned()),
                _ => None,
            },
            _ => None,
        },
        AttrValue::BoolTrue(_) => None,
    }
}

fn expr_from_attr_value(value: &AttrValue) -> Expr {
    match value {
        AttrValue::Lit(lit) => Expr::Lit(ExprLit {
            attrs: Vec::new(),
            lit: Lit::Str(lit.clone()),
        }),
        AttrValue::Expr(expr) => expr.clone(),
        AttrValue::BoolTrue(span) => Expr::Lit(ExprLit {
            attrs: Vec::new(),
            lit: Lit::Bool(syn::LitBool::new(true, *span)),
        }),
    }
}

trait KeyCloneExt {
    fn clone_key(&self) -> KeyValue;
}

impl KeyCloneExt for KeyValue {
    fn clone_key(&self) -> KeyValue {
        match self {
            Self::Lit(l) => Self::Lit(l.clone()),
            Self::Expr(e) => Self::Expr(e.clone()),
        }
    }
}

fn clone_attr_value(v: &AttrValue) -> AttrValue {
    match v {
        AttrValue::Lit(l) => AttrValue::Lit(l.clone()),
        AttrValue::Expr(e) => AttrValue::Expr(e.clone()),
        AttrValue::BoolTrue(s) => AttrValue::BoolTrue(*s),
    }
}

fn clone_component_el(c: &ComponentElement) -> ComponentElement {
    ComponentElement {
        path: c.path.clone(),
        attrs: c
            .attrs
            .iter()
            .map(|a| match a {
                ComponentAttr::Prop(p) => ComponentAttr::Prop(rsx::ComponentProp {
                    ident: p.ident.clone(),
                    value: clone_attr_value(&p.value),
                }),
                ComponentAttr::Spread(e) => ComponentAttr::Spread(e.clone()),
            })
            .collect(),
        key: c.key.as_ref().map(KeyCloneExt::clone_key),
        children: Vec::new(),
    }
}

fn clone_static_attr(a: &StaticAttr) -> StaticAttr {
    match a {
        StaticAttr::Class(s) => StaticAttr::Class(s.clone()),
        StaticAttr::Title(s) => StaticAttr::Title(s.clone()),
        StaticAttr::BoolAttr(n, b) => StaticAttr::BoolAttr(n.clone(), *b),
        StaticAttr::DataAriaAttr(n, v) => StaticAttr::DataAriaAttr(n.clone(), v.clone()),
        StaticAttr::Attr(n, v) => StaticAttr::Attr(n.clone(), v.clone()),
    }
}

fn clone_dyn_attr(a: &DynAttr) -> DynAttr {
    match a {
        DynAttr::Class(e) => DynAttr::Class(e.clone()),
        DynAttr::Title(e) => DynAttr::Title(e.clone()),
        DynAttr::InputValue(v) => DynAttr::InputValue(clone_attr_value(v)),
        DynAttr::InputChecked(v) => DynAttr::InputChecked(clone_attr_value(v)),
        DynAttr::DefaultValue(v) => DynAttr::DefaultValue(clone_attr_value(v)),
        DynAttr::DefaultChecked(v) => DynAttr::DefaultChecked(clone_attr_value(v)),
        DynAttr::Style(v) => DynAttr::Style(clone_attr_value(v)),
        DynAttr::BoolAttr(n, e) => DynAttr::BoolAttr(n.clone(), e.clone()),
        DynAttr::DataAriaAttr(n, e) => DynAttr::DataAriaAttr(n.clone(), e.clone()),
        DynAttr::Attr(n, v) => DynAttr::Attr(n.clone(), clone_attr_value(v)),
    }
}

fn clone_dom_html_el(el: &DomHtmlEl) -> DomHtmlEl {
    DomHtmlEl {
        tag: el.tag.clone(),
        is_svg: el.is_svg,
        static_attrs: el.static_attrs.iter().map(clone_static_attr).collect(),
        dyn_attrs: el.dyn_attrs.iter().map(clone_dyn_attr).collect(),
        events: el
            .events
            .iter()
            .map(|e| DomEvent {
                js_name: e.js_name.clone(),
                event_kind: e.event_kind,
                handler: e.handler.clone(),
            })
            .collect(),
        children: el.children.iter().map(clone_dom_child).collect(),
    }
}

fn clone_dom_child(c: &DomChild) -> DomChild {
    match c {
        DomChild::Element(e) => DomChild::Element(clone_dom_html_el(e)),
        DomChild::StaticText(s) => DomChild::StaticText(s.clone()),
        DomChild::DynText(e) => DomChild::DynText(e.clone()),
        DomChild::StaticComponent(comp) => DomChild::StaticComponent(clone_component_el(comp)),
        DomChild::KeyedList(spec) => DomChild::KeyedList(Box::new(clone_keyed_list_spec(spec))),
        DomChild::If(spec) => DomChild::If(Box::new(clone_dom_if_spec(spec))),
        DomChild::TopKeyedListRef(id) => DomChild::TopKeyedListRef(*id),
    }
}

fn clone_dom_if_spec(spec: &DomIfSpec) -> DomIfSpec {
    DomIfSpec {
        branches: spec
            .branches
            .iter()
            .map(|br| DomIfBranch {
                cond: br.cond.clone(),
                children: br.children.iter().map(clone_dom_child).collect(),
            })
            .collect(),
    }
}

fn clone_keyed_list_spec(s: &KeyedListSpec) -> KeyedListSpec {
    KeyedListSpec {
        sunk_stmts: s.sunk_stmts.clone(),
        with_wrapper: s.with_wrapper.as_ref().map(|ww| WithWrapper {
            recv: ww.recv.clone(),
            borrow_pat: ww.borrow_pat.clone(),
            setup_stmts: ww.setup_stmts.clone(),
        }),
        pat: s.pat.clone(),
        iter_expr: s.iter_expr.clone(),
        guard_cond: s.guard_cond.clone(),
        item: match &s.item {
            KeyedItemSpec::Component(ci) => KeyedItemSpec::Component(Box::new(KeyedCompItem {
                setup_stmts: ci.setup_stmts.clone(),
                key: ci.key.clone_key(),
                comp: clone_component_el(&ci.comp),
            })),
            KeyedItemSpec::Html(hi) => KeyedItemSpec::Html(Box::new(KeyedHtmlItem {
                setup_stmts: hi.setup_stmts.clone(),
                key: hi.key.clone_key(),
                root: clone_dom_html_el(&hi.root),
            })),
        },
    }
}

// ---------------------------------------------------------------------------------------------
// Unit Tests
// ---------------------------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use proc_macro2::TokenStream;

    fn expand_ok(attr: &str, item: &str) -> String {
        let attr_ts: TokenStream = attr.parse().expect("attr lexes");
        let item_ts: TokenStream = item.parse().expect("item lexes");
        let expanded = crate::component::expand_component(attr_ts, item_ts)
            .expect("component expands cleanly");
        syn::parse2::<syn::File>(expanded.clone()).expect("expansion parses as valid Rust");
        let text = expanded.to_string();
        assert!(!text.contains("unsafe"), "must never emit unsafe:\n{text}");
        text
    }

    #[test]
    fn stateless_html_with_dynamic_text_attr_and_style_compiles_to_direct_dom() {
        let out = expand_ok(
            "export",
            r#"pub fn Card(title: String, active: bool, color: &'static str) -> Element {
                let cls = if active { "card on" } else { "card" };
                rsx! {
                    <section class={cls} data-active={active} style={Style::new().color(color)}>
                        <h2>{title}</h2>
                        <span>"Static"</span>
                    </section>
                }
            }"#,
        );
        assert!(
            out.contains("pub fn __mires_dom_supported () -> bool"),
            "{out}"
        );
        assert!(out.contains("eval_dom_probe"), "{out}");
        assert!(out.contains("dom_text_probe"), "{out}");
        assert!(out.contains("dom_island_ensure_ctrl"), "{out}");
        assert!(out.contains("dom_island_commit"), "{out}");
        assert!(out.contains("dom_template_html"), "{out}");
        assert!(out.contains("dom_patch_class"), "{out}");
        assert!(out.contains("dom_patch_data_aria_attr"), "{out}");
        assert!(out.contains("dom_patch_style"), "{out}");
        assert!(out.contains("dom_patch_text"), "{out}");
        assert!(out.contains("dom_island_available"), "{out}");
    }

    #[test]
    fn stateful_component_rewrites_use_state_and_binds_events() {
        let out = expand_ok(
            "export",
            r#"pub fn Counter(label: String) -> Element {
                let (count, set_count) = use_state(|| 0_i32);
                let (text, set_text) = use_state(|| String::new());
                rsx! {
                    <div>
                        <input type="text" value={text.get()} on_change={move |e| set_text.set(e.value())} />
                        <button on_click={move |_| set_count.update(|n| n + 1)}>{label}{": "}{count.get()}</button>
                    </div>
                }
            }"#,
        );
        assert!(out.contains("dom_use_state"), "{out}");
        assert!(out.contains("dom_bind_event"), "{out}");
        assert!(out.contains("dom_set_event_handler"), "{out}");
        assert!(out.contains("dom_patch_input_value"), "{out}");
        assert!(out.contains("dom_insert_after"), "{out}");
        assert!(out.contains("dom_props_probe_ty"), "{out}");
        assert!(out.contains("__mires_dom_root_supported"), "{out}");
    }

    #[test]
    fn svg_component_and_keyed_rect_list_use_svg_namespace_and_kebab_attrs() {
        let out = expand_ok(
            "",
            r#"fn BarChart(bars: Vec<(i32, i32)>) -> Element {
                let rects: Vec<Element> = bars
                    .iter()
                    .map(|&(id, h)| {
                        rsx! {
                            <rect key={id} x={id * 10} y={0} width={8} height={h} strokeWidth={2} fill="blue" />
                        }
                    })
                    .collect();
                rsx! {
                    <svg viewBox="0 0 200 100" class="chart">
                        {rects}
                    </svg>
                }
            }"#,
        );
        assert!(out.contains("dom_create_svg_el (\"svg\")"), "{out}");
        assert!(out.contains("dom_create_svg_el (\"rect\")"), "{out}");
        assert!(out.contains("stroke-width"), "{out}");
        assert!(out.contains("DomKeyedList :: new"), "{out}");
        assert!(
            out.contains("dom_patch_class") && out.contains("true"),
            "{out}"
        );
    }

    #[test]
    fn nested_guarded_form_b_inside_form_a_compiles_with_clear_if_nonempty() {
        let out = expand_ok(
            "",
            r#"fn Tree(folders: Vec<Vec<i32>>, expanded: i32) -> Element {
                let nodes: Vec<Element> = folders
                    .iter()
                    .enumerate()
                    .map(|(idx, ids)| {
                        let mut entries: Vec<Element> = Vec::new();
                        if idx == 0 || idx as i32 == expanded {
                            for &fid in ids {
                                entries.push(rsx! { <li key={fid}>{fid}</li> });
                            }
                        }
                        rsx! {
                            <li key={idx}>
                                <span>{idx}</span>
                                <ul>{entries}</ul>
                            </li>
                        }
                    })
                    .collect();
                rsx! { <ul>{nodes}</ul> }
            }"#,
        );
        assert!(out.contains("DomKeyedList :: new"), "{out}");
        assert!(out.contains("clear_if_nonempty"), "{out}");
        assert!(out.contains("check_entry"), "{out}");
        assert!(out.contains("unmount_all"), "{out}");
    }

    #[test]
    fn ineligible_components_fail_closed_with_false_supported_and_no_dom_runtime() {
        let cases = [
            ("no_memo", "fn A() -> Element { rsx! { <div>\"x\"</div> } }"),
            (
                "",
                "fn B() -> Element { use_effect(|| {}); rsx! { <div>\"x\"</div> } }",
            ),
            (
                "",
                "fn C() -> Element { let v = use_context(&CTX); rsx! { <div>{v}</div> } }",
            ),
            (
                "",
                "fn D(ok: bool) -> Element { if !ok { return rsx! { <span /> }; } rsx! { <div>\"x\"</div> } }",
            ),
            (
                "",
                "fn E(children: ReactNode) -> Element { rsx! { <div>{children}</div> } }",
            ),
            (
                "",
                "fn F(extra: JsObject) -> Element { rsx! { <div {...extra}>\"x\"</div> } }",
            ),
            (
                "",
                "fn G() -> Element { let r = use_dom_ref(); rsx! { <div ref={r}>\"x\"</div> } }",
            ),
            (
                "",
                "fn H(html: JsObject) -> Element { rsx! { <div dangerouslySetInnerHTML={html} /> } }",
            ),
            (
                "",
                "fn I() -> Element { rsx! { <><span>\"a\"</span><span>\"b\"</span></> } }",
            ),
            (
                "",
                "fn J(opt: Option<i32>) -> Element { rsx! { <div>if let Some(x) = opt { <span>{x}</span> }</div> } }",
            ),
            (
                "",
                "fn K(show: bool) -> Element { rsx! { <div>if show { {CTX.provider(1, rsx! { <span /> })} }</div> } }",
            ),
        ];

        for (attr, src) in cases {
            let out = expand_ok(attr, src);
            assert!(
                out.contains("pub fn __mires_dom_supported () -> bool { false }"),
                "expected fail-closed false for `{src}`:\n{out}"
            );
            assert!(
                !out.contains("dom_template_html"),
                "ineligible component must not emit DOM template for `{src}`:\n{out}"
            );
        }
    }

    #[test]
    fn child_components_inline_for_typed_closure_and_adjacent_text_with_list_compile_cleanly() {
        // Static child component + Form A keyed child component + typed closure param + Form C inline for
        // + adjacent text separated by a keyed list + exported 0-param dispatch + extern stub.
        let out = expand_ok(
            "export",
            r#"pub fn Dashboard(data: Vec<Row>, subtitle: String, descending: bool) -> Element {
                let (groups, months) = aggregate(&data);
                let ordered = ranked(&groups, descending);
                let rows: Vec<Element> = ordered
                    .iter()
                    .map(|r: &Row| rsx! { <RowComp key={r.id} name={r.name.clone()} /> })
                    .collect();
                rsx! {
                    <main>
                        <p>{subtitle}</p>
                        <BarChart groups={groups.clone()} months={months.clone()} />
                        <div>"["{rows}"]"</div>
                        <ul>
                            for w in &months {
                                <span key={w.id}>{w.label.clone()}{" "}</span>
                            }
                        </ul>
                    </main>
                }
            }"#,
        );
        assert!(
            out.contains("BarChart :: __mires_dom_supported ()"),
            "{out}"
        );
        assert!(out.contains("RowComp :: __mires_dom_supported ()"), "{out}");
        assert!(out.contains("BarChart :: __mires_dom_mount"), "{out}");
        assert!(out.contains("BarChart :: __mires_dom_patch"), "{out}");
        assert!(out.contains("BarChart :: __mires_dom_unmount"), "{out}");
        assert!(out.contains("RowComp :: __mires_dom_mount"), "{out}");
        assert!(out.contains("RowComp :: __mires_dom_patch"), "{out}");
        assert!(out.contains("RowComp :: __mires_dom_unmount"), "{out}");
        assert!(out.contains("dom_replace_child"), "{out}");
        assert!(out.contains("let r : & Row = __mires_it"), "{out}");
        assert!(out.contains("dom_insert_after"), "{out}");
        assert!(out.contains("dom_create_el (\"span\")"), "{out}");
        assert!(out.contains("dom_create_text (\" \")"), "{out}");

        // Exported 0-param stateful component dispatches to root island under release mires.
        let zero = expand_ok(
            "export",
            r#"pub fn App() -> Element {
                let (n, set_n) = use_state(|| 0_i32);
                rsx! { <button on_click={move |_| set_n.update(|v| v + 1)}>{n.get()}</button> }
            }"#,
        );
        assert!(zero.contains("__mires_dom_island_App ()"), "{zero}");
        assert!(zero.contains("dom_island_available ()"), "{zero}");

        // Extern components emit fail-closed Direct-DOM protocol stubs.
        let ext_ts: TokenStream = r#"
            module = "ui-kit";
            pub fn ExtCard(title: String);
        "#
        .parse()
        .expect("extern lexes");
        let ext_out = crate::extern_components::expand_extern_components(ext_ts)
            .expect("extern expands")
            .to_string();
        assert!(
            ext_out.contains("pub fn __mires_dom_supported () -> bool { false }"),
            "{ext_out}"
        );
        assert!(ext_out.contains("pub fn __mires_dom_mount"), "{ext_out}");
        assert!(ext_out.contains("pub fn __mires_dom_patch"), "{ext_out}");
        assert!(ext_out.contains("pub fn __mires_dom_unmount"), "{ext_out}");
    }

    #[test]
    fn root_island_uses_direct_memo_cache_plain_fallback_and_unwraps_for_parens() {
        // 1. Exported prop component with `cache_size > 0` + `mut` param + parenthesized range iter:
        //    - Island fn allocates `MemoCache::new(N)` directly before `dom_island_ensure_ctrl(..., 0_u32, ...)`.
        //    - Patch fn takes `MemoCache` param (no `__mires_ctrl.cache()`).
        //    - Release `!dom_island_available()` fallback inlines plain un-memoized body without calling `Grid(...)`.
        //    - Parenthesized `(0..20)` unwraps to `for idx in 0..20 {` with `unused_parens` allowed.
        let out = expand_ok(
            "export",
            r#"pub fn Grid(mut label: String, count: usize) -> Element {
                let rows: Vec<Element> = (0..count)
                    .map(|idx| rsx! { <li key={idx}>{idx}</li> })
                    .collect();
                rsx! { <div><span>{label}</span><ul>{rows}</ul></div> }
            }"#,
        );
        let island_start = out.find("fn __mires_dom_island_Grid").expect("island fn");
        let island_slice = &out[island_start..];
        let cache_new_pos = island_slice
            .find(":: mires_react :: __private :: MemoCache :: new (")
            .expect("island allocates MemoCache::new");
        let ensure_pos = island_slice
            .find("dom_island_ensure_ctrl (\"div\" , 0_u32")
            .expect("dom_island_ensure_ctrl receives 0_u32");
        assert!(
            cache_new_pos < ensure_pos,
            "MemoCache::new must precede dom_island_ensure_ctrl:\n{island_slice}"
        );
        assert!(
            out.contains(
                "fn __mires_dom_root_patch_Grid (__mires_ctrl : :: mires_react :: __private :: DomCtrl , __mires_c : :: mires_react :: __private :: MemoCache)"
            ),
            "{out}"
        );
        assert!(
            out.contains("__mires_dom_root_patch_Grid (__mires_ic , __mires_c)"),
            "{out}"
        );
        let patch_start = out
            .find("fn __mires_dom_root_patch_Grid")
            .expect("patch fn");
        let patch_end = out[patch_start..]
            .find("fn __mires_dom_root_unmount_Grid")
            .expect("unmount fn");
        let patch_slice = &out[patch_start..patch_start + patch_end];
        assert!(
            !patch_slice.contains("__mires_ctrl . cache ()"),
            "root patch must use direct MemoCache param:\n{patch_slice}"
        );
        assert!(out.contains("for idx in 0 .. count {"), "{out}");
        assert!(!out.contains("for idx in (0 .. count)"), "{out}");
        assert!(out.contains("unused_parens"), "{out}");

        // Export mires wrapper extracts the non-DOM VDOM fallback into a `#[cold] #[inline(never)]`
        // companion fn so the hot export wrapper stays lean and free of VDOM symbol constants.
        let mires_wrap_pos = out
            .find("const _ : () = { # [cfg (mires)]")
            .expect("const wrapper enclosing cfg(mires)");
        let mires_wrap = &out[mires_wrap_pos..];
        let export_fn_pos = mires_wrap
            .find("fn __mires_export_Grid")
            .expect("export wrapper fn");
        let fallback_start = mires_wrap
            .find("# [cold] # [inline (never)]")
            .expect("cold inline(never) fallback fn");
        assert!(
            export_fn_pos < fallback_start,
            "cold fallback helper must be emitted as sibling fn after export wrapper:\n{mires_wrap}"
        );
        let export_slice = &mires_wrap[export_fn_pos..fallback_start];
        assert!(
            export_slice
                .contains("__mires_vdom_fallback_Grid (__mires_raw_label , __mires_raw_count)"),
            "hot export wrapper must call cold fallback fn:\n{export_slice}"
        );
        let fallback_slice = &mires_wrap[fallback_start..];
        assert!(
            fallback_slice.contains("fn __mires_vdom_fallback_Grid"),
            "{fallback_slice}"
        );
        assert!(
            fallback_slice.contains("let mut label : String ="),
            "{fallback_slice}"
        );
        assert!(
            fallback_slice.contains("let count : usize ="),
            "{fallback_slice}"
        );
        assert!(
            !fallback_slice.contains("MemoCache") && !fallback_slice.contains("KeyedCache"),
            "plain fallback must stay un-memoized:\n{fallback_slice}"
        );
        let fallback_body_pos = fallback_slice
            .find("plain un-memoized Direct-DOM fallback body")
            .expect("plain fallback body");
        let fallback_body = &fallback_slice[fallback_body_pos..];
        assert!(
            !fallback_body.contains("Grid ("),
            "release Direct-DOM fallback must not call memoized `Grid(...)`:\n{fallback_body}"
        );

        // 2. Exported 0-param purely static component (`cache_size == 0`) skips `MemoCache::new`
        //    and takes only `DomCtrl` in its root patch fn; 0-param dispatch calls a cold
        //    `#[cold] #[inline(never)]` fallback helper when `!dom_island_available()`.
        let static_zero = expand_ok(
            "export",
            r#"pub fn Banner() -> Element {
                rsx! { <div>"Static"</div> }
            }"#,
        );
        let static_patch_start = static_zero
            .find("fn __mires_dom_root_patch_Banner")
            .expect("static patch fn");
        let static_island_start = static_zero
            .find("fn __mires_dom_island_Banner")
            .expect("static island fn");
        assert!(
            static_zero[static_patch_start..].starts_with(
                "fn __mires_dom_root_patch_Banner (__mires_ctrl : :: mires_react :: __private :: DomCtrl)"
            ),
            "{static_zero}"
        );
        let static_island = &static_zero[static_island_start
            ..static_island_start + 900.min(static_zero.len() - static_island_start)];
        assert!(
            !static_island.contains("MemoCache :: new"),
            "cache_size == 0 island must not call MemoCache::new:\n{static_island}"
        );
        let banner_dispatch_pos = static_zero
            .find("if Banner :: __mires_dom_supported ()")
            .expect("zero-param dom dispatch");
        let banner_dispatch = &static_zero[banner_dispatch_pos
            ..banner_dispatch_pos + 700.min(static_zero.len() - banner_dispatch_pos)];
        assert!(
            banner_dispatch.contains("if :: mires_react :: __private :: dom_island_available () { return __mires_dom_island_Banner () ; }"),
            "{banner_dispatch}"
        );
        assert!(
            banner_dispatch.contains("# [cold] # [inline (never)]")
                && banner_dispatch.contains("fn __mires_vdom_fallback_Banner ()")
                && banner_dispatch.contains("return __mires_vdom_fallback_Banner () ;"),
            "{banner_dispatch}"
        );

        // 3. Parenthesized struct-literal iterator retains parens so generated `for` stays valid Rust.
        let struct_iter = expand_ok(
            "",
            r#"fn StructIter() -> Element {
                let items: Vec<Element> = (RangeIter { end: 4 })
                    .map(|i| rsx! { <span key={i}>{i}</span> })
                    .collect();
                rsx! { <div>{items}</div> }
            }"#,
        );
        assert!(
            struct_iter.contains("for i in (RangeIter { end : 4 })"),
            "{struct_iter}"
        );
    }

    #[test]
    fn state_with_keyed_lists_and_event_callbacks_compile_to_direct_dom() {
        // Form A inside `state.with(|list| ...)` + `Callback::new` using `eval_event_callback`.
        let form_a = expand_ok(
            "export",
            r#"pub fn FilteredWithList() -> Element {
                let (items, _set_items) = use_state(|| Vec::<Item>::new());
                let (selected, set_selected) = use_state(|| 0_u32);
                let (ticks, set_ticks) = use_state(|| 0_u32);
                let current = selected.get();
                let on_pick = Callback::new(move |id: u32| set_selected.set(id + current));
                let rows: Vec<Element> = items.with(|list| {
                    list.iter()
                        .filter(|item| item.score > 10)
                        .map(|item| {
                            rsx! {
                                <ActionRow
                                    key={item.id}
                                    id={item.id}
                                    selected={item.id == current}
                                    on_pick={on_pick.clone()}
                                />
                            }
                        })
                        .collect()
                });
                rsx! {
                    <section>
                        <output>{ticks.get()}</output>
                        <button on_click={move |_| set_ticks.update(|n| n + 1)}>"tick"</button>
                        <table><tbody>{rows}</tbody></table>
                    </section>
                }
            }"#,
        );
        assert!(
            form_a.contains("ActionRow :: __mires_dom_supported ()"),
            "{form_a}"
        );
        assert!(form_a.contains("items . with (| list |"), "{form_a}");
        assert!(form_a.contains("DomKeyedList :: new"), "{form_a}");
        assert!(form_a.contains("eval_event_callback"), "{form_a}");
        assert!(
            form_a.contains("__mires_dom_island_FilteredWithList"),
            "{form_a}"
        );

        // Form B imperative push inside `state.with(|list| { ... })` + inline HTML row events.
        let form_b = expand_ok(
            "export",
            r#"pub fn ImperativeWithList() -> Element {
                let (items, _set_items) = use_state(|| Vec::<Item>::new());
                let (show, set_show) = use_state(|| true);
                let (selected, set_selected) = use_state(|| 0_u32);
                let current = selected.get();
                let visible = show.get();
                let rows: Vec<Element> = items.with(|list| {
                    let threshold = current + 1;
                    let mut out: Vec<Element> = Vec::with_capacity(list.len());
                    if visible {
                        for item in list.iter() {
                            let id = item.id;
                            out.push(rsx! {
                                <li key={id} data-hot={item.score > threshold}>
                                    <button on_click={move |_| set_selected.set(id)}>{item.label.clone()}</button>
                                </li>
                            });
                        }
                    }
                    out
                });
                rsx! {
                    <section>
                        <button on_click={move |_| set_show.update(|v| !*v)}>"toggle"</button>
                        <ul>{rows}</ul>
                    </section>
                }
            }"#,
        );
        assert!(form_b.contains("items . with (| list |"), "{form_b}");
        assert!(form_b.contains("let threshold = current + 1 ;"), "{form_b}");
        assert!(form_b.contains("if visible {"), "{form_b}");
        assert!(form_b.contains("dom_bind_row_event"), "{form_b}");
        assert!(
            form_b.contains("__mires_dom_island_ImperativeWithList"),
            "{form_b}"
        );
    }

    #[test]
    fn single_use_state_get_sinks_into_keyed_list_dirty_gate() {
        let out = expand_ok(
            "export",
            r#"pub fn ListRsxFor() -> Element {
                let (items, _set_items) = use_state(|| Vec::<Item>::new());
                let (ticks, set_ticks) = use_state(|| 0_u32);
                let list = items.get();
                rsx! {
                    <section>
                        <output>{ticks.get()}</output>
                        <button on_click={move |_| set_ticks.update(|n| n + 1)}>"tick"</button>
                        <ul>
                            for item in &list {
                                <li key={item.id}>{item.label.clone()}</li>
                            }
                        </ul>
                    </section>
                }
            }"#,
        );
        let patch_start = out
            .find("fn __mires_dom_root_patch_ListRsxFor")
            .expect("root patch fn");
        let patch_end = out[patch_start..]
            .find("fn __mires_dom_root_unmount_ListRsxFor")
            .expect("root unmount fn");
        let patch_slice = &out[patch_start..patch_start + patch_end];
        let get_pos = patch_slice
            .find("let list = items . get () ;")
            .expect("sunk items.get() inside root patch");
        let begin_pos = patch_slice
            .find("__mires_kl . begin () ;")
            .expect("keyed list begin");
        let dep_check_pos = patch_slice
            .find("memo_eq_probe (& items)")
            .expect("keyed list dep check on items");
        assert!(
            dep_check_pos < get_pos && get_pos < begin_pos,
            "items.get() must run AFTER the items dep gate and BEFORE __mires_kl.begin():\n{patch_slice}"
        );
    }

    #[test]
    fn rsx_if_and_local_if_rsx_compile_to_direct_dom_with_dom_if_runtime() {
        // 1. Inline `RsxChild::If` with `if / else if / else`, dynamic text, event, child comp,
        //    keyed list inside a branch, plus an `if` without `else`.
        let inline_if = expand_ok(
            "export",
            r#"pub fn BranchDemo(mode: u8, items: Vec<Item>) -> Element {
                let (count, set_count) = use_state(|| 0_i32);
                let n = count.get();
                rsx! {
                    <div>
                        if mode == 0 {
                            <Panel name="zero" value={n} />
                        } else if mode == 1 {
                            <button on_click={move |_| set_count.update(|v| v + 1)}>{n}</button>
                            for item in &items {
                                <span key={item.id}>{item.label.clone()}</span>
                            }
                        } else {
                            <p>"fallback"</p>
                        }
                        if n > 0 {
                            <em>{n}</em>
                        }
                    </div>
                }
            }"#,
        );
        assert!(
            inline_if.contains("Panel :: __mires_dom_supported ()"),
            "{inline_if}"
        );
        assert!(inline_if.contains("dom_if_new"), "{inline_if}");
        assert!(inline_if.contains("dom_if_branch"), "{inline_if}");
        assert!(inline_if.contains("dom_if_state"), "{inline_if}");
        assert!(inline_if.contains("dom_if_set"), "{inline_if}");
        assert!(inline_if.contains("dom_if_clear"), "{inline_if}");
        assert!(inline_if.contains("dom_if_unmount"), "{inline_if}");
        assert!(
            inline_if.contains("Panel :: __mires_dom_mount"),
            "{inline_if}"
        );
        assert!(
            inline_if.contains("Panel :: __mires_dom_patch"),
            "{inline_if}"
        );
        assert!(
            inline_if.contains("Panel :: __mires_dom_unmount"),
            "{inline_if}"
        );
        assert!(inline_if.contains("dom_bind_row_event"), "{inline_if}");
        assert!(inline_if.contains("dom_cleanup_list"), "{inline_if}");
        assert!(inline_if.contains("clear_if_nonempty"), "{inline_if}");
        assert!(inline_if.contains("- 1_i32"), "{inline_if}");

        // 2. Local `let detail = if is_open { rsx! { <Panel ... /> } } else { rsx! { <p>...</p> } };`
        //    alongside a `state.with(...)` keyed list (`ConditionalBranch` pattern).
        let local_if = expand_ok(
            "export",
            r#"pub fn ConditionalBranch() -> Element {
                let (items, _set_items) = use_state(|| Vec::<Item>::new());
                let (selected, set_selected) = use_state(|| 0_u32);
                let (open, set_open) = use_state(|| false);
                let current = selected.get();
                let is_open = open.get();
                let rows: Vec<Element> = items.with(|list| {
                    list.iter()
                        .map(|item| rsx! { <Row key={item.id} id={item.id} selected={item.id == current} /> })
                        .collect()
                });
                let detail = if is_open {
                    rsx! { <Panel name="details" value={current} /> }
                } else {
                    rsx! { <p data-m="panel">"collapsed"</p> }
                };
                rsx! {
                    <section>
                        <button on_click={move |_| set_selected.update(|s| s + 1)}>"select"</button>
                        <button on_click={move |_| set_open.update(|v| !*v)}>"toggle"</button>
                        {detail}
                        <table><tbody>{rows}</tbody></table>
                    </section>
                }
            }"#,
        );
        assert!(
            local_if.contains("Panel :: __mires_dom_supported ()"),
            "{local_if}"
        );
        assert!(
            local_if.contains("Row :: __mires_dom_supported ()"),
            "{local_if}"
        );
        assert!(local_if.contains("dom_if_new"), "{local_if}");
        assert!(local_if.contains("dom_if_set"), "{local_if}");
        assert!(local_if.contains("dom_if_clear"), "{local_if}");
        assert!(local_if.contains("dom_if_unmount"), "{local_if}");
        assert!(local_if.contains("items . with (| list |"), "{local_if}");
        assert!(
            local_if.contains("__mires_dom_island_ConditionalBranch"),
            "{local_if}"
        );
    }
}
