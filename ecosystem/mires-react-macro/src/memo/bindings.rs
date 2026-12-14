//! Hook & derived-local binding registration, type/cost heuristics, and pattern helpers.

use std::collections::BTreeSet;

use syn::{
    Expr, ExprCall, FnArg, GenericArgument, Ident, Local, Pat, PathArguments, Signature, Stmt, Type,
};

use crate::rsx::RsxNode;

use super::places::{
    collect_free_places_expr, collect_pat_idents, is_rsx_macro, path_ends_with, single_type_arg,
    unwrap_expr, unwrap_type,
};
use super::purity::{direct_hook_callee_name, expr_contains_rsx, expr_is_impure, is_assign_binop};
use super::{BindingEnv, BindingState, DepPlace, FnParam};

pub(super) struct DerivedLocalMeta {
    pub(super) has_mut_pat: bool,
    pub(super) memoized_deps: Option<Vec<DepPlace>>,
    pub(super) producer_slot: Option<u32>,
    pub(super) is_value_derived: bool,
}

impl DerivedLocalMeta {
    pub(super) fn unmemoized(has_mut_pat: bool) -> Self {
        Self {
            has_mut_pat,
            memoized_deps: None,
            producer_slot: None,
            is_value_derived: false,
        }
    }
}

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
                    env.register_state(
                        setter_id.to_string(),
                        BindingState::Stable { is_setter: true },
                    );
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
                    producer_slot: None,
                    raw_js_dep: None,
                    is_value_derived: false,
                    is_closure: false,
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

pub(super) fn expr_is_value_narrowing(expr: &Expr) -> bool {
    match unwrap_expr(expr) {
        Expr::MethodCall(mc) => {
            matches!(
                mc.method.to_string().as_str(),
                "with" | "collect" | "fold" | "sum" | "count" | "len" | "is_empty"
            ) || expr_contains_rsx(expr)
        }
        Expr::Call(call) => !is_trivial_constructor_call(call),
        Expr::If(_) | Expr::Match(_) | Expr::Block(_) => true,
        other => expr_contains_rsx(other),
    }
}

pub(super) fn register_derived_local(
    pat: &Pat,
    init_expr: &Expr,
    raw_places: &[DepPlace],
    env: &mut BindingEnv,
    meta: DerivedLocalMeta,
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
    let is_closure = matches!(unwrap_expr(init_expr), Expr::Closure(_));
    let ty_non_dep = extract_pat_type(pat).is_some_and(|ty| !is_known_memo_dep_type(ty));
    let known_non_dep = ty_non_dep || is_closure;
    let is_value_derived = meta.is_value_derived
        || meta.producer_slot.is_some()
        || (!is_closure && expr_is_value_narrowing(init_expr));

    let prov = meta.memoized_deps.or_else(|| {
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
        let state = if is_mut || meta.has_mut_pat {
            BindingState::Mutable
        } else if is_ref_clone {
            BindingState::ImpureRef
        } else if refs_impure_or_mut || expr_impure {
            BindingState::ImpureDerived
        } else if roots.is_empty() && is_pure_constant_expr(init_expr) {
            BindingState::Stable { is_setter: false }
        } else {
            let mut my_roots = roots.clone();
            let mut my_fallback = fallback_origin.clone();
            let mut my_producer = meta.producer_slot;
            let mut my_derived = is_value_derived;
            if let Some(BindingState::Reactive {
                root_sources: existing_roots,
                fallback_origin: existing_fallback,
                producer_slot: existing_producer,
                is_value_derived: existing_derived,
                ..
            }) = env.bindings.get(&name)
            {
                my_roots.extend(existing_roots.iter().cloned());
                if my_fallback.is_none() {
                    my_fallback.clone_from(existing_fallback);
                }
                if my_producer.is_none() {
                    my_producer = *existing_producer;
                }
                my_derived |= *existing_derived;
            }
            BindingState::Reactive {
                known_non_dep,
                root_sources: my_roots,
                fallback_origin: my_fallback,
                provenance_deps: prov.clone(),
                producer_slot: my_producer,
                raw_js_dep: None,
                is_value_derived: my_derived,
                is_closure,
            }
        };

        env.register_state(name, state);
    }
}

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
        raw_js_dep,
        ..
    } = env.bindings.get(&dep_name)?
    else {
        return None;
    };
    // Never fall back to an expensive exported prop (which may be sunk into a dirty branch).
    if raw_js_dep.is_some() && *known_non_dep {
        return None;
    }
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
// Classification heuristics (syntactic — always guarded by deref-chain probes)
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
                | "JsObject" | "JsArray" | "Element" | "ReactNode" | "NodeRef" | "HostHandle"
                | "Callback" | "State" | "Memo" | "StateSetter" | "Context" | "Component" => true,
                "Option" => {
                    let Some(inner) = single_type_arg(&last.arguments) else {
                        return false;
                    };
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

pub(super) fn is_worth_and_safe_to_memoize(
    local: &Local,
    env: &BindingEnv,
    raw_places: &[DepPlace],
) -> bool {
    let Some(init) = &local.init else {
        return false;
    };
    let expr = unwrap_expr(&init.expr);

    if matches!(expr, Expr::Closure(_) | Expr::Reference(_)) || is_borrowing_expr(expr) {
        return false;
    }

    if let Some(ty) = extract_pat_type(&local.pat) {
        if !is_known_static_owned_type(ty) {
            return false;
        }
        return is_nontrivial_expr(expr) || env.has_expensive_export_dep(raw_places);
    }

    if let Expr::Block(eb) = expr {
        if eb.label.is_none() && eb.block.stmts.len() >= 2 {
            if let Some(Stmt::Expr(tail, None)) = eb.block.stmts.last() {
                return !matches!(unwrap_expr(tail), Expr::Reference(_) | Expr::Closure(_))
                    && !is_borrowing_expr(tail);
            }
        }
    }

    if expr_contains_rsx(expr) {
        return true;
    }

    if let Expr::MethodCall(mc) = expr {
        if mc.method == "with" && mc.args.len() == 1 && !method_closure_returns_ref(&mc.args[0]) {
            return true;
        }
        if mc.method == "collect" && mc.args.is_empty() {
            return true;
        }
    }

    // Pure function calls with 1+ arguments (including immutable `&expr` args, since
    // `MemoEvalProbe` safely bypasses `&'b U` / `Option<&'b U>` return types).
    if let Expr::Call(call) = expr {
        if !call.args.is_empty()
            && !is_trivial_constructor_call(call)
            && call
                .args
                .iter()
                .all(|a| !matches!(unwrap_expr(a), Expr::Reference(r) if r.mutability.is_some()))
        {
            return true;
        }
    }

    // Any non-borrowing read of an expensive JS-exported prop (e.g. `let count = tabs.len();`)
    // is worth memoizing so the prop itself can be sunk cleanly into dirty branches.
    if env.has_expensive_export_dep(raw_places) {
        return true;
    }

    false
}

pub(super) fn rsx_node_worth_dynamic_cache(node: &RsxNode) -> bool {
    match node {
        RsxNode::Component(_) => true,
        RsxNode::Fragment(f) => f.children.len() >= 2,
        RsxNode::Html(el) => !el.attrs.is_empty() || !el.children.is_empty(),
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
            | "first"
            | "last"
            | "deref"
            | "borrow"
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
        Expr::Match(em) => em.arms.iter().any(|a| is_nontrivial_expr(&a.body)),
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
                && pt.elems.iter().all(|e| {
                    matches!(e, Pat::Wild(_))
                        || matches!(e, Pat::Ident(pi) if pi.by_ref.is_none() && pi.subpat.is_none())
                })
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
