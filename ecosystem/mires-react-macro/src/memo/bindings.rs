//! Hook & derived-local binding registration, type/cost heuristics, and pattern helpers.

use std::collections::BTreeSet;

use syn::{
    Expr, ExprCall, FnArg, GenericArgument, Ident, Local, Pat, PathArguments, Signature, Stmt, Type,
};

use crate::rsx::{HtmlAttr, RsxChild, RsxNode};

use super::places::{
    collect_free_places_expr, collect_pat_idents, is_rsx_macro, path_ends_with, single_type_arg,
    unwrap_expr, unwrap_type,
};
use super::purity::{direct_hook_callee_name, expr_contains_rsx, expr_is_impure, is_assign_binop};
use super::{BindingEnv, BindingState, DepPlace, FnParam};

impl BindingEnv {
    pub(super) fn clone_for_child_block(&self) -> Self {
        Self {
            bindings: self.bindings.clone(),
            all_root_sources: self.all_root_sources.clone(),
            moved_idents: self.moved_idents.clone(),
        }
    }
}

pub(super) fn prescan_hook_roots(stmts: &[Stmt], roots: &mut BTreeSet<String>) {
    for stmt in stmts {
        let Stmt::Local(local) = stmt else {
            continue;
        };
        let Some(init) = &local.init else {
            continue;
        };
        if expr_is_use_context_get(&init.expr) {
            let mut ids = Vec::new();
            collect_pat_idents(&local.pat, &mut ids);
            for (id, _) in ids {
                roots.insert(id.to_string());
            }
            continue;
        }
        let Some(hook_name) = direct_hook_callee_name(&init.expr) else {
            continue;
        };
        match hook_name.as_str() {
            "use_state" | "use_reducer" | "use_transition" => {
                if let Some((state_id, _)) = extract_tuple2_idents(&local.pat) {
                    roots.insert(state_id.to_string());
                }
            }
            "use_id"
            | "use_context"
            | "use_context_value"
            | "use_memo"
            | "use_callback"
            | "use_deferred_value"
            | "use_sync_external_store"
            | "use_promise"
            | "use_js" => {
                let mut ids = Vec::new();
                collect_pat_idents(&local.pat, &mut ids);
                for (id, _) in ids {
                    roots.insert(id.to_string());
                }
            }
            _ => {}
        }
    }
}

pub(super) fn register_hook_local(pat: &Pat, expr: &Expr, env: &mut BindingEnv) {
    if let Some(hook_name) = direct_hook_callee_name(expr) {
        match hook_name.as_str() {
            "use_state" | "use_reducer" | "use_transition" => {
                if let Some((state_id, setter_id)) = extract_tuple2_idents(pat) {
                    env.register_reactive_root(state_id.to_string(), false);
                    env.register_state(setter_id.to_string(), BindingState::Stable);
                    return;
                }
            }
            "use_ref" | "use_dom_ref" | "use_typed_dom_ref" => {
                let mut ids = Vec::new();
                collect_pat_idents(pat, &mut ids);
                for (id, _) in ids {
                    env.register_state(id.to_string(), BindingState::ImpureRef);
                }
                return;
            }
            "use_id"
            | "use_context"
            | "use_context_value"
            | "use_memo"
            | "use_callback"
            | "use_deferred_value"
            | "use_sync_external_store"
            | "use_promise"
            | "use_js" => {
                let mut ids = Vec::new();
                collect_pat_idents(pat, &mut ids);
                for (id, _) in ids {
                    env.register_reactive_root(id.to_string(), false);
                }
                return;
            }
            _ => {}
        }
    }

    // Complex expression containing a nested hook (e.g. `#[cfg(feature = "memo")] let (...) = { ... use_memo ... };`
    // or `let currency = use_context(&ctx).get();`).
    // A hook reads React fiber/context state beyond its syntactic arguments, so NEVER attach
    // syntactic `provenance_deps` from its arguments (e.g. `&ctx` is a constant Context handle
    // while `use_context(&ctx).get()` changes on every provider update!).
    let known = env.known_locals();
    let places = collect_free_places_expr(expr, &known);
    let mut ids = Vec::new();
    collect_pat_idents(pat, &mut ids);

    let mut roots = BTreeSet::new();
    let is_context_get = expr_is_use_context_get(expr);
    if !is_context_get {
        for p in &places {
            if let Some(info_roots) = env
                .bindings
                .get(&p.root_name())
                .and_then(BindingState::root_sources)
            {
                roots.extend(info_roots.iter().cloned());
            }
        }
    }
    let known_non_dep =
        extract_pat_type(pat).is_some_and(|ty| !is_known_memo_dep_type(ty)) || is_context_get;

    for (id, is_mut) in ids {
        let name = id.to_string();
        if is_mut {
            env.register_state(name, BindingState::Mutable);
            continue;
        }
        let mut my_roots = roots.clone();
        if my_roots.is_empty() {
            my_roots.insert(name.clone());
            env.all_root_sources.insert(name.clone());
        }
        // Merge root sources if the binding already exists (e.g. sibling `#[cfg]` arms).
        if let Some(BindingState::Reactive { root_sources, .. }) = env.bindings.get_mut(&name) {
            root_sources.extend(my_roots);
        } else {
            env.register_state(
                name,
                BindingState::Reactive {
                    known_non_dep,
                    root_sources: my_roots,
                    fallback_origin: None,
                    provenance_deps: None,
                },
            );
        }
    }
}

pub(super) fn register_pat_as_unknown(pat: &Pat, env: &mut BindingEnv) {
    let mut ids = Vec::new();
    collect_pat_idents(pat, &mut ids);
    for (id, is_mut) in ids {
        let state = if is_mut {
            BindingState::Mutable
        } else {
            BindingState::ImpureDerived
        };
        env.register_state(id.to_string(), state);
    }
}

pub(super) fn register_derived_local(
    pat: &Pat,
    init_expr: &Expr,
    raw_places: &[DepPlace],
    env: &mut BindingEnv,
    has_mut_pat: bool,
    memoized_deps: Option<Vec<DepPlace>>,
) {
    let mut ids = Vec::new();
    collect_pat_idents(pat, &mut ids);

    let refs_impure_ref = raw_places.iter().any(|p| {
        env.bindings
            .get(&p.root_name())
            .is_some_and(|b| matches!(b, BindingState::ImpureRef))
    });
    let refs_impure_or_mut = raw_places.iter().any(|p| {
        env.bindings
            .get(&p.root_name())
            .is_some_and(BindingState::is_impure_or_mut)
    });

    let is_ref_clone = refs_impure_ref && is_clone_call(init_expr);
    let expr_impure = expr_is_impure(init_expr, env, false);

    let mut roots = BTreeSet::new();
    for p in raw_places {
        if let Some(info_roots) = env
            .bindings
            .get(&p.root_name())
            .and_then(BindingState::root_sources)
        {
            roots.extend(info_roots.iter().cloned());
        }
    }

    let fallback_origin = detect_fallback_origin(init_expr, raw_places, env);
    let ty_non_dep = extract_pat_type(pat).is_some_and(|ty| !is_known_memo_dep_type(ty));
    let known_non_dep = ty_non_dep || matches!(unwrap_expr(init_expr), Expr::Closure(_));

    let prov = memoized_deps.or_else(|| {
        if !refs_impure_or_mut && !expr_impure {
            env.resolve_effective_deps(raw_places)
                .filter(|e| !e.places.is_empty())
                .map(|e| e.places)
        } else {
            None
        }
    });

    for (id, is_mut) in ids {
        let name = id.to_string();
        let state = if is_mut || has_mut_pat {
            BindingState::Mutable
        } else if is_ref_clone {
            BindingState::ImpureRef
        } else if refs_impure_or_mut || expr_impure {
            BindingState::ImpureDerived
        } else if roots.is_empty() && is_pure_constant_expr(init_expr) {
            BindingState::Stable
        } else {
            // Preserve union of root sources and fallback origin across sibling `#[cfg]` arms.
            let mut my_roots = roots.clone();
            let mut my_fallback = fallback_origin.clone();
            if let Some(BindingState::Reactive {
                root_sources: existing_roots,
                fallback_origin: existing_fallback,
                ..
            }) = env.bindings.get(&name)
            {
                my_roots.extend(existing_roots.iter().cloned());
                if my_fallback.is_none() {
                    my_fallback.clone_from(existing_fallback);
                }
            }
            BindingState::Reactive {
                known_non_dep,
                root_sources: my_roots,
                fallback_origin: my_fallback,
                provenance_deps: prov.clone(),
            }
        };

        env.register_state(name, state);
    }
}

/// Finds a single unmoved `MemoDep`-capable ancestor ident for `init_expr` (for example `filter`
/// for `let current_filter = filter.get()`, `form` for `let evaluation = form.with(...)`, or
/// `revision` for `let sheet = evaluate_sheet(rev_val)`).
pub(super) fn detect_fallback_origin(
    expr: &Expr,
    raw_places: &[DepPlace],
    env: &BindingEnv,
) -> Option<Ident> {
    if let Some(origin) = detect_state_get_origin(expr, env) {
        return Some(origin);
    }
    let reactive_places: Vec<&DepPlace> = raw_places
        .iter()
        .filter(|p| {
            env.bindings
                .get(&p.root_name())
                .is_some_and(|b| matches!(b, BindingState::Reactive { .. }))
        })
        .collect();
    let [only] = reactive_places.as_slice() else {
        return None;
    };
    let DepPlace::Ident(dep_id) = only else {
        return None;
    };
    let dep_name = dep_id.to_string();
    let BindingState::Reactive {
        known_non_dep,
        fallback_origin,
        ..
    } = env.bindings.get(&dep_name)?
    else {
        return None;
    };
    if env.is_unmoved(&dep_name) && !known_non_dep {
        return Some(dep_id.clone());
    }
    fallback_origin
        .as_ref()
        .filter(|origin| env.is_unmoved(&origin.to_string()))
        .cloned()
}

pub(super) fn detect_state_get_origin(expr: &Expr, env: &BindingEnv) -> Option<Ident> {
    let Expr::MethodCall(mc) = unwrap_expr(expr) else {
        return None;
    };
    if mc.method != "get" || !mc.args.is_empty() {
        return None;
    }
    let Expr::Path(p) = unwrap_expr(&mc.receiver) else {
        return None;
    };
    if p.qself.is_some() || p.path.leading_colon.is_some() || p.path.segments.len() != 1 {
        return None;
    }
    let ident = &p.path.segments[0].ident;
    let name = ident.to_string();
    let state = env.bindings.get(&name)?;
    if matches!(state, BindingState::Reactive { .. }) && env.is_unmoved(&name) {
        Some(ident.clone())
    } else {
        None
    }
}

// ---------------------------------------------------------------------------------------------
// Classification heuristics (syntactic — always guarded by autoref probes)
// ---------------------------------------------------------------------------------------------

pub(super) fn extract_fn_params(sig: &Signature) -> Vec<FnParam<'_>> {
    let mut params = Vec::new();
    for arg in &sig.inputs {
        if let FnArg::Typed(pat_type) = arg {
            if let Pat::Ident(pat_ident) = pat_type.pat.as_ref() {
                params.push(FnParam {
                    ident: pat_ident.ident.clone(),
                    ty: pat_type.ty.as_ref(),
                    is_mut: pat_ident.mutability.is_some(),
                });
            }
        }
    }
    params
}

pub(super) fn is_known_memo_dep_type(ty: &Type) -> bool {
    match unwrap_type(ty) {
        Type::Reference(r) => {
            if r.mutability.is_some() {
                return false;
            }
            if let Type::Path(tp) = unwrap_type(&r.elem) {
                if tp.qself.is_none() && tp.path.is_ident("str") {
                    return true;
                }
            }
            is_known_memo_dep_type(&r.elem)
        }
        Type::Path(tp) => {
            if tp.qself.is_some() {
                return false;
            }
            let Some(last) = tp.path.segments.last() else {
                return false;
            };
            let ident = last.ident.to_string();
            match ident.as_str() {
                "bool" | "i8" | "i16" | "i32" | "i64" | "isize" | "u8" | "u16" | "u32" | "u64"
                | "usize" | "f32" | "f64" | "char" | "String" | "JsString" | "JsValue"
                | "JsObject" | "Element" | "ReactNode" | "NodeRef" | "HostHandle" | "Callback"
                | "State" | "Memo" | "StateSetter" | "Context" | "Component" => true,
                "Option" => {
                    let Some(inner) = single_type_arg(&last.arguments) else {
                        return false;
                    };
                    // Exclude Option<Option<_>> and Option<JsValue> to prevent `None` / `undefined`
                    // collisions.
                    !is_option_or_js_value(inner) && is_known_memo_dep_type(inner)
                }
                _ => false,
            }
        }
        _ => false,
    }
}

pub(super) fn is_option_or_js_value(ty: &Type) -> bool {
    let Type::Path(tp) = unwrap_type(ty) else {
        return false;
    };
    tp.path
        .segments
        .last()
        .is_some_and(|s| s.ident == "Option" || s.ident == "JsValue")
}

pub(super) fn is_known_static_owned_type(ty: &Type) -> bool {
    match unwrap_type(ty) {
        Type::Reference(r) => {
            r.mutability.is_none() && r.lifetime.as_ref().is_some_and(|lt| lt.ident == "static")
        }
        Type::Tuple(tup) => tup.elems.iter().all(is_known_static_owned_type),
        Type::Array(arr) => is_known_static_owned_type(&arr.elem),
        Type::Path(tp) => {
            if tp.qself.is_some() {
                return false;
            }
            let Some(last) = tp.path.segments.last() else {
                return false;
            };
            match &last.arguments {
                PathArguments::None => true,
                PathArguments::AngleBracketed(ab) => ab.args.iter().all(|arg| match arg {
                    GenericArgument::Type(inner) => is_known_static_owned_type(inner),
                    GenericArgument::Lifetime(lt) => lt.ident == "static",
                    _ => true,
                }),
                PathArguments::Parenthesized(_) => false,
            }
        }
        _ => false,
    }
}

pub(super) fn is_worth_and_safe_to_memoize(local: &Local, component_has_hooks: bool) -> bool {
    let Some(init) = &local.init else {
        return false;
    };
    let expr = unwrap_expr(&init.expr);

    // Never wrap closures, bare references, or borrowing methods (`trim`, `as_str`, `iter`, etc.).
    if matches!(expr, Expr::Closure(_) | Expr::Reference(_)) || is_borrowing_expr(expr) {
        return false;
    }

    // If the binding has an explicit owned `'static` type annotation and non-trivial work,
    // allow memoizing (e.g. `let todo_rows: Vec<Element> = ...;`).
    if let Some(ty) = extract_pat_type(&local.pat) {
        if !is_known_static_owned_type(ty) {
            return false;
        }
        return is_nontrivial_expr(expr);
    }

    // Multi-statement `{ ... }` block whose tail expression is owned (not a ref/closure).
    if let Expr::Block(eb) = expr {
        if eb.label.is_none() && eb.block.stmts.len() >= 2 {
            if let Some(Stmt::Expr(tail, None)) = eb.block.stmts.last() {
                return !matches!(unwrap_expr(tail), Expr::Reference(_) | Expr::Closure(_))
                    && !is_borrowing_expr(tail);
            }
        }
    }

    // Expressions constructing `rsx!(...)` (including `if cond { Some(rsx!{...}) } else { None }`).
    if expr_contains_rsx(expr) {
        return true;
    }

    // `state.with(...)` / `memo.with(...)` reading a HostBox state without returning a local ref.
    if let Expr::MethodCall(mc) = expr {
        if mc.method == "with" && mc.args.len() == 1 && !method_closure_returns_ref(&mc.args[0]) {
            return true;
        }
    }

    // Inside stateful components, memoize direct function calls with owned/Copy arguments (such as
    // `evaluate_sheet(rev_val)`), excluding tiny constructors and hookless leaf formatters.
    if component_has_hooks {
        if let Expr::Call(call) = expr {
            if !call.args.is_empty()
                && !is_trivial_constructor_call(call)
                && call
                    .args
                    .iter()
                    .all(|a| !matches!(unwrap_expr(a), Expr::Reference(_)))
            {
                return true;
            }
        }
    }

    false
}

/// Returns `true` when `node` is substantial enough to justify Case 3B dynamic slot caching
/// (custom components, event-handler elements, multi-child / nested-element subtrees, or elements
/// rendering formatted/collection expressions).
pub(super) fn rsx_node_worth_dynamic_cache(node: &RsxNode, env: &BindingEnv) -> bool {
    match node {
        RsxNode::Component(_) => true,
        RsxNode::Fragment(f) => f.children.len() >= 2,
        RsxNode::Html(el) => {
            if el
                .attrs
                .iter()
                .any(|a| matches!(a, HtmlAttr::Event { .. } | HtmlAttr::Spread(_)))
            {
                return true;
            }
            if el.children.len() >= 2 {
                return true;
            }
            match el.children.as_slice() {
                [RsxChild::Node(_) | RsxChild::If(_) | RsxChild::For(_)] => true,
                [RsxChild::Expr(e)] => {
                    // Cache single-expr children that invoke macros/calls (e.g. `format!(...)`)
                    // or render a cached collection/element (`{todo_rows}`, `{sidebar_el}`).
                    if matches!(
                        unwrap_expr(e),
                        Expr::Macro(_) | Expr::Call(_) | Expr::MethodCall(_)
                    ) {
                        return true;
                    }
                    if let Expr::Path(p) = unwrap_expr(e) {
                        if p.qself.is_none()
                            && p.path.leading_colon.is_none()
                            && p.path.segments.len() == 1
                        {
                            let name = p.path.segments[0].ident.to_string();
                            if let Some(BindingState::Reactive {
                                known_non_dep,
                                provenance_deps,
                                ..
                            }) = env.bindings.get(&name)
                            {
                                return *known_non_dep || provenance_deps.is_some();
                            }
                        }
                    }
                    false
                }
                _ => false,
            }
        }
    }
}

/// Detects `base.collection_field.iter() / .into_iter()` when `base` has no `fallback_origin`,
/// avoiding wasted always-miss memo slots on non-`MemoDep` collection fields like `evaluation.errors`.
pub(super) fn expr_iterates_unbacked_field(expr: &Expr, env: &BindingEnv) -> bool {
    match unwrap_expr(expr) {
        Expr::MethodCall(mc) => {
            if matches!(mc.method.to_string().as_str(), "iter" | "into_iter") {
                if let Expr::Field(ef) = unwrap_expr(&mc.receiver) {
                    if let Expr::Path(p) = unwrap_expr(&ef.base) {
                        if p.qself.is_none()
                            && p.path.leading_colon.is_none()
                            && p.path.segments.len() == 1
                        {
                            let base_name = p.path.segments[0].ident.to_string();
                            if env
                                .bindings
                                .get(&base_name)
                                .is_some_and(|b| b.fallback_origin().is_none())
                            {
                                return true;
                            }
                        }
                    }
                }
            }
            expr_iterates_unbacked_field(&mc.receiver, env)
                || mc.args.iter().any(|a| expr_iterates_unbacked_field(a, env))
        }
        Expr::Block(eb) => eb.block.stmts.iter().any(|s| match s {
            Stmt::Local(l) => l
                .init
                .as_ref()
                .is_some_and(|i| expr_iterates_unbacked_field(&i.expr, env)),
            Stmt::Expr(e, _) => expr_iterates_unbacked_field(e, env),
            _ => false,
        }),
        Expr::Call(ec) => ec.args.iter().any(|a| expr_iterates_unbacked_field(a, env)),
        _ => false,
    }
}

pub(super) fn is_borrowing_expr(expr: &Expr) -> bool {
    let Expr::MethodCall(mc) = unwrap_expr(expr) else {
        return false;
    };
    matches!(
        mc.method.to_string().as_str(),
        "as_str"
            | "as_ref"
            | "as_slice"
            | "as_bytes"
            | "trim"
            | "trim_start"
            | "trim_end"
            | "iter"
            | "iter_mut"
            | "chars"
            | "bytes"
            | "lines"
            | "split"
            | "get"
    )
}

pub(super) fn is_nontrivial_expr(expr: &Expr) -> bool {
    match unwrap_expr(expr) {
        Expr::Block(eb) => {
            eb.block.stmts.len() >= 2 || eb.block.stmts.iter().any(stmt_is_nontrivial)
        }
        Expr::MethodCall(mc) => {
            matches!(
                mc.method.to_string().as_str(),
                "with" | "collect" | "map" | "filter" | "fold" | "iter" | "into_iter"
            ) || is_nontrivial_expr(&mc.receiver)
                || mc.args.iter().any(is_nontrivial_expr)
        }
        Expr::Call(call) => !is_trivial_constructor_call(call),
        Expr::Macro(mac) => is_rsx_macro(mac),
        Expr::ForLoop(_) | Expr::While(_) | Expr::Loop(_) => true,
        Expr::If(ei) => {
            ei.then_branch.stmts.iter().any(stmt_is_nontrivial)
                || ei
                    .else_branch
                    .as_ref()
                    .is_some_and(|(_, e)| is_nontrivial_expr(e))
        }
        _ => false,
    }
}

pub(super) fn stmt_is_nontrivial(stmt: &Stmt) -> bool {
    match stmt {
        Stmt::Local(l) => l.init.as_ref().is_some_and(|i| is_nontrivial_expr(&i.expr)),
        Stmt::Expr(e, _) => is_nontrivial_expr(e),
        Stmt::Macro(m) => path_ends_with(&m.mac.path, "rsx"),
        Stmt::Item(_) => false,
    }
}

pub(super) fn is_trivial_constructor_call(call: &ExprCall) -> bool {
    let Expr::Path(p) = unwrap_expr(&call.func) else {
        return false;
    };
    let Some(last) = p.path.segments.last() else {
        return false;
    };
    matches!(
        last.ident.to_string().as_str(),
        "Some" | "Ok" | "Err" | "from" | "new" | "clone"
    )
}

pub(super) fn method_closure_returns_ref(arg: &Expr) -> bool {
    let Expr::Closure(cl) = unwrap_expr(arg) else {
        return false;
    };
    matches!(unwrap_expr(&cl.body), Expr::Reference(_))
}

pub(super) fn expr_is_use_context_get(expr: &Expr) -> bool {
    let Expr::MethodCall(mc) = unwrap_expr(expr) else {
        return false;
    };
    mc.method == "get"
        && direct_hook_callee_name(&mc.receiver)
            .is_some_and(|n| matches!(n.as_str(), "use_context" | "use_context_value"))
}

pub(super) fn is_callback_new_call(expr: &Expr) -> bool {
    let Expr::Call(call) = unwrap_expr(expr) else {
        return false;
    };
    let Expr::Path(p) = unwrap_expr(&call.func) else {
        return false;
    };
    let segs: Vec<String> = p
        .path
        .segments
        .iter()
        .map(|s| s.ident.to_string())
        .collect();
    matches!(
        segs.as_slice(),
        [a, b] if a == "Callback" && b == "new"
    ) || (segs.len() >= 2 && segs[segs.len() - 2] == "Callback" && segs[segs.len() - 1] == "new")
}

pub(super) fn is_clone_call(expr: &Expr) -> bool {
    matches!(unwrap_expr(expr), Expr::MethodCall(mc) if mc.method == "clone" && mc.args.is_empty())
}

pub(super) fn is_pure_constant_expr(expr: &Expr) -> bool {
    match unwrap_expr(expr) {
        Expr::Lit(_) | Expr::Path(_) => true,
        Expr::Unary(u) => is_pure_constant_expr(&u.expr),
        Expr::Binary(b) => {
            !is_assign_binop(&b.op)
                && is_pure_constant_expr(&b.left)
                && is_pure_constant_expr(&b.right)
        }
        Expr::Cast(c) => is_pure_constant_expr(&c.expr),
        Expr::Tuple(t) => t.elems.iter().all(is_pure_constant_expr),
        Expr::Array(a) => a.elems.iter().all(is_pure_constant_expr),
        Expr::Paren(p) => is_pure_constant_expr(&p.expr),
        Expr::Group(g) => is_pure_constant_expr(&g.expr),
        _ => false,
    }
}

pub(super) fn is_simple_ident_or_tuple_pat(pat: &Pat) -> bool {
    match pat {
        Pat::Type(pt) => is_simple_ident_or_tuple_pat(&pt.pat),
        Pat::Ident(pi) => pi.by_ref.is_none() && pi.subpat.is_none(),
        Pat::Tuple(pt) => {
            !pt.elems.is_empty()
                && pt.elems.iter().all(
                    |e| matches!(e, Pat::Ident(pi) if pi.by_ref.is_none() && pi.subpat.is_none()),
                )
        }
        _ => false,
    }
}

pub(super) fn extract_pat_type(pat: &Pat) -> Option<&Type> {
    if let Pat::Type(pt) = pat {
        Some(pt.ty.as_ref())
    } else {
        None
    }
}

pub(super) fn extract_tuple2_idents(pat: &Pat) -> Option<(Ident, Ident)> {
    let inner = match pat {
        Pat::Type(pt) => pt.pat.as_ref(),
        other => other,
    };
    let Pat::Tuple(tup) = inner else {
        return None;
    };
    if tup.elems.len() != 2 {
        return None;
    }
    let (Pat::Ident(a), Pat::Ident(b)) = (&tup.elems[0], &tup.elems[1]) else {
        return None;
    };
    Some((a.ident.clone(), b.ident.clone()))
}
