//! Region-scoped fat-string partition solver (`ActiveFatStrRegion` computation).

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::ops::ControlFlow;

use crate::jir::decline::Decline;
use mires_jir_ssa::repr::{Func, OpKind, RCallee};
use mires_object::jir::interns::Interns;
use mires_object::jir::semantic::{
    Body, BodySemantic, CastKind, ConstTree, DropGlue, GlobalReference, StandardOperation,
    VtableMethod,
};
use mires_object::jir::types::{AdtKind, TypeId, TypeKind, TypeTable};

use crate::analysis::byte_views::collect_unsize_vtables_with;
use crate::analysis::reach;
use crate::analysis::std_index::{visit_const_fn_names, visit_const_tree_refs, ConstTreeRef};
use crate::item::{JsName, LinkItem};
use crate::lower::js::value;
use crate::plan::native_types::NativeBody;

use super::demand::{
    check_demand_op, func_param_str_leaves_cached, propagate_bool_origin, propagate_demand_taint,
    BoolOriginMode, LazyFlags, StrLeafCache,
};
use super::summary::{ActiveFunc, SummaryTable};
use super::{
    analyze_plan_with_state, env_mode, is_const_str_ref, is_owned_string,
    merge_sorted_active_funcs, str_prov_debug_enabled, str_prov_debug_level, ActiveFatStrRegion,
    AnalysisState, FatStrRegion, StrProvenanceMode,
};

pub(super) fn ty_may_carry_str(table: &TypeTable, ty: TypeId) -> bool {
    let mut seen = BTreeSet::new();
    let mut stack = vec![ty];
    while let Some(cur) = stack.pop() {
        let peeled = table.peeled(cur);
        if !seen.insert(peeled) {
            continue;
        }
        if value::is_const_str_ptr(table, peeled) {
            return true;
        }
        let Some(desc) = table.get(peeled) else {
            continue;
        };
        match &desc.kind {
            TypeKind::Dynamic { .. } | TypeKind::FnPtr { .. } => return true,
            // Bare unsized `str` (behind `&mut str`, `*const str`, `*mut str`, `Box<str>`,
            // `Rc<str>`, `Arc<str>`, or a DST struct tail) always uses fat-slice representation in
            // both modes; only shared `&str` (`is_const_str_ptr` above) changes across `R`/`!R`.
            TypeKind::Str => {}
            TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. } => {
                stack.push(*pointee);
            }
            TypeKind::Tuple(elems) => stack.extend(elems.iter().copied()),
            TypeKind::Array { element, .. } | TypeKind::Slice(element) => {
                stack.push(*element);
            }
            TypeKind::Adt { args, kind, .. } => {
                if !is_owned_string(table, peeled) {
                    stack.extend(args.iter().copied());
                    match kind {
                        AdtKind::Struct { fields, .. } | AdtKind::Union { fields, .. } => {
                            stack.extend(fields.iter().map(|f| f.ty));
                        }
                        AdtKind::Enum { variants, .. } => {
                            for v in variants {
                                stack.extend(v.fields.iter().map(|f| f.ty));
                            }
                        }
                        AdtKind::Opaque => {}
                    }
                }
            }
            TypeKind::Closure { upvars, .. } | TypeKind::CoroutineClosure { upvars, .. } => {
                stack.extend(upvars.iter().copied());
            }
            TypeKind::Coroutine(coro) => {
                stack.extend(coro.upvars.iter().copied());
                stack.extend(coro.saved_locals.iter().map(|s| s.ty));
            }
            _ => {}
        }
    }
    false
}

fn func_has_mut_str_param(af: &ActiveFunc<'_>) -> bool {
    let table = &af.interns.types;
    af.func.params().iter().any(|&p| {
        let ty = table.peeled(af.func.values[p].ty);
        matches!(
            table.get(ty).map(|d| &d.kind),
            Some(TypeKind::Reference { pointee, mutable: true } | TypeKind::RawPointer { pointee, mutable: true })
                if ty_may_carry_str(table, *pointee)
        )
    })
}

fn func_sig_may_carry_str(af: &ActiveFunc<'_>) -> bool {
    let table = &af.interns.types;
    ty_may_carry_str(table, af.func.sig.result)
        || af
            .func
            .params()
            .iter()
            .any(|&p| ty_may_carry_str(table, af.func.values[p].ty))
}

fn region_disabled_by_env() -> bool {
    std::env::var("MIRES_FAT_STR_REGION").ok().is_some_and(|v| {
        matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "0" | "off" | "false"
        )
    })
}

fn collect_const_region_refs<'a>(
    tree: &ConstTree,
    interns: &'a Interns,
    vtables: &mut BTreeSet<&'a str>,
    statics: &mut BTreeSet<&'a str>,
    fn_ptrs: &mut BTreeSet<&'a str>,
) {
    let _ = visit_const_tree_refs(tree, &mut |r| {
        match r {
            ConstTreeRef::Vtable(vtable) => {
                if let Some(name) = interns.str(vtable) {
                    vtables.insert(name);
                }
            }
            ConstTreeRef::Global(GlobalReference::Function(target)) => {
                if let Some(name) = interns.str(target.link_name) {
                    fn_ptrs.insert(name);
                }
            }
            ConstTreeRef::Global(GlobalReference::Static(stat))
            | ConstTreeRef::StaticAccess(stat) => {
                if let Some(name) = interns.str(stat.link_name) {
                    statics.insert(name);
                }
            }
            _ => {}
        }
        ControlFlow::<()>::Continue(())
    });
}

fn collect_unsize_vtables<'a>(
    ty_table: &TypeTable,
    vtables_index: &crate::lower::js::unsize::VtableIndex,
    all_vtable_names: &HashSet<&'a str>,
    src_ty: TypeId,
    dst_ty: TypeId,
    out: &mut BTreeSet<&'a str>,
    depth: u32,
) {
    collect_unsize_vtables_with(
        ty_table,
        src_ty,
        dst_ty,
        &mut |concrete, principal| {
            vtables_index
                .get(&(concrete, principal))
                .and_then(|vname| all_vtable_names.get(vname.as_str()).copied())
        },
        out,
        depth,
    );
}

fn native_body_mentions_any(stmts: &[crate::jsast::Stmt], targets: &BTreeSet<JsName>) -> bool {
    struct Finder<'a> {
        targets: &'a BTreeSet<JsName>,
        found: bool,
    }
    impl crate::jsast::Visit for Finder<'_> {
        fn visit_assign_target(&mut self, target: &crate::jsast::AssignTarget) {
            if self.found {
                return;
            }
            if let crate::jsast::AssignTarget::Ident(name) = target {
                if self.targets.contains(name.as_str()) {
                    self.found = true;
                    return;
                }
            }
            crate::jsast::walk_assign_target(self, target);
        }
        fn visit_expr(&mut self, expr: &crate::jsast::Expr) {
            if self.found {
                return;
            }
            if let crate::jsast::Expr::Ident(name) = expr {
                if self.targets.contains(name.as_str()) {
                    self.found = true;
                    return;
                }
            }
            crate::jsast::walk_expr(self, expr);
        }
    }
    let mut finder = Finder {
        targets,
        found: false,
    };
    for stmt in stmts {
        crate::jsast::Visit::visit_stmt(&mut finder, stmt);
        if finder.found {
            return true;
        }
    }
    false
}

fn is_pure_non_ptr_scalar(table: &TypeTable, ty: TypeId) -> bool {
    let peeled = table.peeled(ty);
    if table.is_zst(peeled) {
        return true;
    }
    matches!(
        value::kind(table, peeled),
        Some(
            TypeKind::Bool
                | TypeKind::Char
                | TypeKind::Integer { .. }
                | TypeKind::Float { .. }
                | TypeKind::Never
        )
    )
}

/// Checks whether any constant `&str` or `static` reference flows into a provenance demand inside
/// any trigger function. Used to prove that a single-`&str`-parameter `$b2f` entry adapter cannot
/// disturb comparisons against module-level constants/statics.
fn any_const_or_static_str_in_demands(
    active_funcs: &[ActiveFunc<'_>],
    trigger_funcs: &BTreeSet<JsName>,
    std_crate_ids: &BTreeSet<u64>,
    summaries: &SummaryTable<'_>,
) -> bool {
    for af in active_funcs {
        if !trigger_funcs.contains(af.name) {
            continue;
        }
        let func = af.func;
        let facts = &af.facts;
        let val_cs = propagate_bool_origin(af, facts, summaries, BoolOriginMode::ConstOrStaticStr);
        let (val_taint, addr_taint) = propagate_demand_taint(af, facts, std_crate_ids, summaries);
        let mut flags = LazyFlags::Fixed(&val_cs);
        for &b_idx in facts.flow.reached_blocks() {
            for (o_idx, op) in func.blocks[b_idx].all_ops().enumerate() {
                if let Some(hit) = check_demand_op(
                    func,
                    af.interns,
                    &af.interns.types,
                    facts,
                    &val_taint,
                    &addr_taint,
                    &mut flags,
                    summaries,
                    b_idx,
                    o_idx,
                    op,
                ) {
                    if hit.may_observe_string {
                        return true;
                    }
                }
            }
        }
    }
    false
}

/// Computes a sound region-scoped `fat_str` partition over the post-Phase-O reachable call graph.
///
/// Fails closed (`FatStrRegion::default()`, `enabled = false`) whenever:
/// - `MIRES_STR_PROVENANCE=fat` or `MIRES_FAT_STR_REGION=off` is set;
/// - any exported or root item is pulled into `R`;
/// - any non-entry function in `R_up` is address-taken or lacks callers;
/// - any `&str`-carrying non-vtable function pointer or `static` is shared across `R` and `!R`;
/// - any shared downward callee is missing an `Ok(Func)` body or already committed in `native_bodies`;
/// - or no functions remain outside `R`.
pub fn compute_fat_region<F: std::borrow::Borrow<Func>>(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<F, Decline>>,
    native_bodies: &BTreeMap<JsName, NativeBody>,
    vtables_index: &crate::lower::js::unsize::VtableIndex,
    extra_roots: &[String],
    native_string_enabled: bool,
    fast_str_hooks_enabled: bool,
) -> FatStrRegion {
    compute_fat_region_with_mode(
        table,
        funcs,
        native_bodies,
        vtables_index,
        extra_roots,
        native_string_enabled,
        fast_str_hooks_enabled,
        env_mode(),
    )
}

struct FuncRegionRefs<'a, 'n> {
    callees: BTreeSet<&'a str>,
    repr_refs: BTreeSet<&'n str>,
    vtables: BTreeSet<&'a str>,
    statics: BTreeSet<&'a str>,
    fn_ptrs: BTreeSet<&'a str>,
}

fn collect_func_region_refs<'a, 'n>(
    active_funcs: &[ActiveFunc<'a>],
    by_name: &HashMap<&'a str, &ActiveFunc<'a>>,
    native_bodies: &'n BTreeMap<JsName, NativeBody>,
    vtables_index: &crate::lower::js::unsize::VtableIndex,
    all_vtable_names: &HashSet<&'a str>,
) -> Vec<FuncRegionRefs<'a, 'n>> {
    crate::par::map(active_funcs, |af| {
        let ty_table = &af.interns.types;
        let mut callees: BTreeSet<&'a str> = BTreeSet::new();
        let mut repr_refs: BTreeSet<&'n str> = BTreeSet::new();
        let mut vtables: BTreeSet<&'a str> = BTreeSet::new();
        let mut statics: BTreeSet<&'a str> = BTreeSet::new();
        let mut fn_ptrs: BTreeSet<&'a str> = BTreeSet::new();
        for &b_idx in af.facts.flow.reached_blocks() {
            for op in af.func.blocks[b_idx].all_ops() {
                match &op.kind {
                    OpKind::Call {
                        callee: RCallee::Direct { link_name, .. },
                        ..
                    } => {
                        if let Some(callee) = af.interns.str(*link_name) {
                            if by_name.contains_key(callee) {
                                callees.insert(callee);
                            } else if !native_bodies.is_empty() {
                                if let Some((rk, _)) = native_bodies.get_key_value(callee) {
                                    repr_refs.insert(rk.as_str());
                                }
                            }
                        }
                    }
                    OpKind::Drop {
                        glue: DropGlue::Direct(target),
                        ..
                    } => {
                        if let Some(callee) = af.interns.str(target.link_name) {
                            if by_name.contains_key(callee) {
                                callees.insert(callee);
                            } else if !native_bodies.is_empty() {
                                if let Some((rk, _)) = native_bodies.get_key_value(callee) {
                                    repr_refs.insert(rk.as_str());
                                }
                            }
                        }
                    }
                    OpKind::Const(tree) => {
                        collect_const_region_refs(
                            tree,
                            af.interns,
                            &mut vtables,
                            &mut statics,
                            &mut fn_ptrs,
                        );
                    }
                    OpKind::VtableEq { vtable, .. } => {
                        if let Some(name) = af.interns.str(*vtable) {
                            vtables.insert(name);
                        }
                    }
                    OpKind::Cast {
                        kind: CastKind::PointerCoercion,
                        v,
                        from,
                        to,
                    } => {
                        let src_ty = af.func.values[*v].ty;
                        let peeled_src = ty_table.peeled(src_ty);
                        if let Some(TypeKind::FnDef {
                            instance: Some(d), ..
                        }) = ty_table.get(peeled_src).map(|d| &d.kind)
                        {
                            if let Some(name) = af.interns.str(d.link_name) {
                                fn_ptrs.insert(name);
                            }
                        }
                        collect_unsize_vtables(
                            ty_table,
                            vtables_index,
                            all_vtable_names,
                            *from,
                            *to,
                            &mut vtables,
                            0,
                        );
                    }
                    _ => {}
                }
            }
        }
        FuncRegionRefs {
            callees,
            repr_refs,
            vtables,
            statics,
            fn_ptrs,
        }
    })
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "explicit mode parameter for unit testing region soundness"
)]
pub fn compute_fat_region_with_mode<F: std::borrow::Borrow<Func>>(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<F, Decline>>,
    native_bodies: &BTreeMap<JsName, NativeBody>,
    vtables_index: &crate::lower::js::unsize::VtableIndex,
    extra_roots: &[String],
    native_string_enabled: bool,
    fast_str_hooks_enabled: bool,
    mode: StrProvenanceMode,
) -> FatStrRegion {
    if mode != StrProvenanceMode::Auto || region_disabled_by_env() {
        return FatStrRegion::default();
    }
    let debug = str_prov_debug_enabled();
    let AnalysisState {
        plan,
        std_crate_ids,
        active_funcs,
        host_delegated_funcs,
        mut summaries,
    } = analyze_plan_with_state(table, funcs, native_bodies, extra_roots, mode, true);
    let Some((string_provenance_observed, trigger_funcs)) = plan.fat_details() else {
        return FatStrRegion::Disabled;
    };
    if trigger_funcs.is_empty() {
        return FatStrRegion::Disabled;
    }

    for af in &host_delegated_funcs {
        summaries.insert_default(af.name.as_str());
    }
    let active_funcs = merge_sorted_active_funcs(active_funcs, host_delegated_funcs);
    if active_funcs.is_empty() {
        return FatStrRegion::default();
    }

    let by_name: HashMap<&str, &ActiveFunc<'_>> = active_funcs
        .iter()
        .map(|af| (af.name.as_str(), af))
        .collect();

    // Build all live vtable & static metadata, plus address-taken functions from vtables/statics.
    let mut all_vtable_names: HashSet<&str> = HashSet::new();
    let mut all_static_names: HashSet<&str> = HashSet::new();
    let mut address_taken: HashSet<&str> = HashSet::new();
    for (name, item) in table {
        let Some(body) = item.jir.body() else {
            continue;
        };
        match body {
            Body::Vtable(vtable) => {
                all_vtable_names.insert(name.as_str());
                if let Some(interns) = item.jir.interns() {
                    if let Some(d) = &vtable.drop_in_place {
                        if let Some(mname) = interns.str(d.link_name) {
                            address_taken.insert(mname);
                        }
                    }
                    for entry in &vtable.methods {
                        if let VtableMethod::Method(d) = entry {
                            if let Some(mname) = interns.str(d.link_name) {
                                address_taken.insert(mname);
                            }
                        }
                    }
                }
            }
            Body::Static(static_body) => {
                all_static_names.insert(name.as_str());
                if let Some(interns) = item.jir.interns() {
                    visit_const_fn_names(&static_body.init, interns, &mut |fname| {
                        address_taken.insert(fname);
                    });
                }
            }
            Body::Function(_) => {}
        }
    }

    // Build call graph (including `DropGlue::Direct`), per-func vtable refs, static refs,
    // bare fn-pointer refs, and address-taken function set in parallel across all active funcs.
    let per_func_refs = collect_func_region_refs(
        &active_funcs,
        &by_name,
        native_bodies,
        vtables_index,
        &all_vtable_names,
    );
    let mut callers_of: HashMap<&str, BTreeSet<&str>> = HashMap::with_capacity(active_funcs.len());
    let mut callees_of: HashMap<&str, BTreeSet<&str>> = HashMap::with_capacity(active_funcs.len());
    let mut func_vtables: HashMap<&str, BTreeSet<&str>> =
        HashMap::with_capacity(active_funcs.len());
    let mut func_statics: HashMap<&str, BTreeSet<&str>> =
        HashMap::with_capacity(active_funcs.len());
    let mut func_fn_ptrs: HashMap<&str, BTreeSet<&str>> =
        HashMap::with_capacity(active_funcs.len());
    let mut func_repr_refs: HashMap<&str, BTreeSet<&str>> =
        HashMap::with_capacity(active_funcs.len());

    for (af, refs) in active_funcs.iter().zip(per_func_refs) {
        let fname = af.name.as_str();
        for &callee in &refs.callees {
            callers_of.entry(callee).or_default().insert(fname);
        }
        if !refs.callees.is_empty() {
            callees_of.insert(fname, refs.callees);
        }
        for &fp in &refs.fn_ptrs {
            address_taken.insert(fp);
        }
        if !refs.vtables.is_empty() {
            func_vtables.insert(fname, refs.vtables);
        }
        if !refs.statics.is_empty() {
            func_statics.insert(fname, refs.statics);
        }
        if !refs.fn_ptrs.is_empty() {
            func_fn_ptrs.insert(fname, refs.fn_ptrs);
        }
        if !refs.repr_refs.is_empty() {
            func_repr_refs.insert(fname, refs.repr_refs);
        }
    }

    // Helper: is `callee` a bridged `NativeString` or `fast_str_op` standard operation whose body
    // is handled per-region without pulling its Rust fallback into `R`?
    let is_bridged_std_op = |name: &str| -> bool {
        let Some(item) = by_name.get(name).and_then(|af| table.get(af.name)) else {
            return false;
        };
        matches!(
            item.jir.semantic(),
            Some(BodySemantic::Standard(op))
                if (fast_str_hooks_enabled && op.is_fast_str_op())
                    || (native_string_enabled
                        && (op.is_native_string()
                            || matches!(
                                op,
                                StandardOperation::StringAsStr
                                    | StandardOperation::StrToLowercase
                                    | StandardOperation::StrToUppercase
                            )))
        )
    };

    let is_root_or_exported = |name: &str| -> bool {
        extra_roots.iter().any(|r| r == name)
            || by_name
                .get(name)
                .and_then(|af| table.get(af.name))
                .is_some_and(|item| item.linkage.is_exported())
    };

    let const_str_in_demands = !string_provenance_observed
        && any_const_or_static_str_in_demands(
            &active_funcs,
            trigger_funcs,
            &std_crate_ids,
            &summaries,
        );

    // Valid `!R -> R` entry check: non-addr-taken, non-exported, zero or one direct `&str` param,
    // zero `&mut` `&str`-carrying params, zero `&str` in return type, and no cross-parameter or
    // absolute-address provenance observations that a `$b2f` entry adapter could alter.
    let mut leaf_cache = StrLeafCache::default();
    let entry_direct_str_param = |name: &str,
                                  leaf_cache: &mut StrLeafCache|
     -> Option<Option<usize>> {
        let af = *by_name.get(name)?;
        if address_taken.contains(name) || is_root_or_exported(name) {
            return None;
        }
        if func_has_mut_str_param(af) || func_param_str_leaves_cached(af, leaf_cache).is_many() {
            return None;
        }
        if ty_may_carry_str(&af.interns.types, af.func.sig.result) {
            return None;
        }
        if af.func.params().first().is_some_and(|&p| {
            let ty = af.func.values[p].ty;
            af.interns.types.is_zst(ty)
                && matches!(
                    value::kind(&af.interns.types, af.interns.types.peeled(ty)),
                    Some(TypeKind::Closure { .. })
                )
        }) {
            return None;
        }
        let mut str_param_idx = None;
        for (idx, &p) in af.func.params().iter().enumerate() {
            let pty = af.func.values[p].ty;
            if ty_may_carry_str(&af.interns.types, pty) {
                if !is_const_str_ref(&af.interns.types, pty) || str_param_idx.is_some() {
                    return None;
                }
                str_param_idx = Some(idx);
            }
        }
        let sum = summaries.get(af.name.as_str());
        if sum.is_some_and(|s| s.param_pair_obs.iter().any(|&(a, b)| a != b)) {
            return None;
        }
        if let Some(s) = sum {
            if s.param_solo_obs != 0 {
                let single_buffer_internal_only = str_param_idx.is_some_and(|idx| {
                    idx < 64
                        && !string_provenance_observed
                        && !const_str_in_demands
                        && (s.param_solo_obs & !(1u64 << idx)) == 0
                        && s.param_ret_addr == 0
                        && s.param_ret_str_raw == 0
                        && s.param_ret_str_bytes == 0
                        && !s.returns_str_raw
                        && af.func.params().iter().enumerate().all(|(j, &p)| {
                            j == idx
                                || is_pure_non_ptr_scalar(&af.interns.types, af.func.values[p].ty)
                        })
                });
                if !single_buffer_internal_only {
                    if debug {
                        eprintln!(
                            "[str-prov.region] entry reject `{name}`: solo={:#x} pair={:?} const_obs={const_str_in_demands}",
                            s.param_solo_obs, s.param_pair_obs
                        );
                    }
                    return None;
                }
            }
        }
        Some(str_param_idx)
    };

    // Step 1: Upward provenance closure (`r_up`).
    let mut r_up: BTreeSet<&str> = trigger_funcs
        .iter()
        .filter_map(|n| by_name.get(n.as_str()).map(|af| af.name.as_str()))
        .collect();
    if r_up.is_empty() {
        return FatStrRegion::default();
    }
    let mut up_q: VecDeque<&str> = r_up.iter().copied().collect();
    while let Some(cur) = up_q.pop_front() {
        if entry_direct_str_param(cur, &mut leaf_cache).is_some() {
            continue;
        }
        if address_taken.contains(cur) || is_root_or_exported(cur) {
            if debug {
                eprintln!(
                    "[str-prov.region] fail-closed: non-entry `{cur}` is addr-taken/exported"
                );
            }
            return FatStrRegion::default();
        }
        let Some(callers) = callers_of.get(cur) else {
            if debug {
                eprintln!("[str-prov.region] fail-closed: non-entry `{cur}` has no direct callers");
            }
            return FatStrRegion::default();
        };
        if callers.is_empty() {
            return FatStrRegion::default();
        }
        for &caller in callers {
            if r_up.insert(caller) {
                up_q.push_back(caller);
            }
        }
    }

    // Helper: inspect a vtable item's methods/super-vtables and whether it carries `&str`.
    // Also records `has_unmanaged_str_method` if any `&str`-carrying method is absent from
    // `by_name` (e.g. declined or pre-committed native body) so region analysis fails closed.
    let vtable_info = |vname: &str| -> (bool, bool, Vec<&str>, Vec<&str>) {
        let Some((_, item)) = table.get_key_value(vname) else {
            return (false, false, Vec::new(), Vec::new());
        };
        let (Some(vtable), Some(interns)) = (
            item.jir.body().and_then(Body::as_vtable),
            item.jir.interns(),
        ) else {
            return (false, false, Vec::new(), Vec::new());
        };
        let mut carries_str = ty_may_carry_str(&interns.types, vtable.concrete);
        let mut has_unmanaged_str_method = false;
        let mut methods = Vec::new();
        let mut supers = Vec::new();
        let mut record_method = |link_name| {
            if let Some(mname) = interns.str(link_name) {
                if let Some(&maf) = by_name.get(mname) {
                    if func_sig_may_carry_str(maf) {
                        carries_str = true;
                    }
                    methods.push(maf.name.as_str());
                } else if let Some(mitem) = table.get(mname) {
                    let sig_carries = mitem
                        .jir
                        .body()
                        .and_then(Body::as_fn)
                        .zip(mitem.jir.interns())
                        .is_some_and(|(mb, mi)| {
                            ty_may_carry_str(&mi.types, mb.signature.result)
                                || mb
                                    .signature
                                    .arguments
                                    .iter()
                                    .any(|&a| ty_may_carry_str(&mi.types, a))
                        });
                    if sig_carries {
                        carries_str = true;
                        has_unmanaged_str_method = true;
                    }
                }
            }
        };
        if let Some(d) = &vtable.drop_in_place {
            record_method(d.link_name);
        }
        for entry in &vtable.methods {
            match entry {
                VtableMethod::Method(d) => record_method(d.link_name),
                VtableMethod::TraitVPtr(sv) => {
                    if let Some(sname) = interns.str(*sv) {
                        if let Some(&k) = all_vtable_names.get(sname) {
                            supers.push(k);
                        }
                    }
                }
                VtableMethod::Vacant => {}
            }
        }
        (carries_str, has_unmanaged_str_method, methods, supers)
    };

    // Step 2: Downward + vtable + fn-ptr closure (`r_all`), with a second pass that keeps large
    // shared single-`&str`-param downward callees outside `R` behind thin `$f2b` adapters instead
    // of duplicating their entire bodies into `shared_clones`.
    const EXIT_ADAPTER_MIN_BLOCKS: usize = 24;
    let exit_direct_str_param = |name: &str, leaf_cache: &mut StrLeafCache| -> Option<usize> {
        let af = *by_name.get(name)?;
        if r_up.contains(name)
            || address_taken.contains(name)
            || is_root_or_exported(name)
            || native_bodies.contains_key(af.name)
            || af.func.blocks.len() < EXIT_ADAPTER_MIN_BLOCKS
            || table
                .get(af.name)
                .is_some_and(|item| reach::is_host_delegated_body(item, true))
        {
            return None;
        }
        if func_has_mut_str_param(af) || func_param_str_leaves_cached(af, leaf_cache).is_many() {
            return None;
        }
        if ty_may_carry_str(&af.interns.types, af.func.sig.result) {
            return None;
        }
        if af.func.params().first().is_some_and(|&p| {
            let ty = af.func.values[p].ty;
            af.interns.types.is_zst(ty)
                && matches!(
                    value::kind(&af.interns.types, af.interns.types.peeled(ty)),
                    Some(TypeKind::Closure { .. })
                )
        }) {
            return None;
        }
        let mut str_param_idx = None;
        for (idx, &p) in af.func.params().iter().enumerate() {
            let pty = af.func.values[p].ty;
            if ty_may_carry_str(&af.interns.types, pty) {
                if !is_const_str_ref(&af.interns.types, pty) || str_param_idx.is_some() {
                    return None;
                }
                str_param_idx = Some(idx);
            }
        }
        let idx = str_param_idx?;
        let sum = summaries.get(af.name.as_str())?;
        if sum.param_solo_obs != 0
            || !sum.param_pair_obs.is_empty()
            || sum.param_ret_addr != 0
            || sum.param_ret_str_raw != 0
            || sum.param_ret_str_bytes != 0
            || sum.returns_str_raw
        {
            return None;
        }
        Some(idx)
    };

    let run_downward = |skip_exits: &BTreeSet<&str>| -> (BTreeSet<&str>, BTreeSet<&str>) {
        let mut r_all = r_up.clone();
        let mut fat_vtables_all: BTreeSet<&str> = BTreeSet::new();
        let mut down_q: VecDeque<&str> = r_all.iter().copied().collect();
        while let Some(cur) = down_q.pop_front() {
            if let Some(callees) = callees_of.get(cur) {
                for &callee in callees {
                    if is_bridged_std_op(callee) || skip_exits.contains(callee) {
                        continue;
                    }
                    if by_name
                        .get(callee)
                        .is_some_and(|af| func_sig_may_carry_str(af))
                        && r_all.insert(callee)
                    {
                        down_q.push_back(callee);
                    }
                }
            }
            if let Some(fps) = func_fn_ptrs.get(cur) {
                for &fp in fps {
                    if is_bridged_std_op(fp) || skip_exits.contains(fp) {
                        continue;
                    }
                    if by_name.get(fp).is_some_and(|af| func_sig_may_carry_str(af))
                        && r_all.insert(fp)
                    {
                        down_q.push_back(fp);
                    }
                }
            }
            if let Some(vts) = func_vtables.get(cur) {
                let mut vt_q: VecDeque<&str> = vts.iter().copied().collect();
                while let Some(vt) = vt_q.pop_front() {
                    let (carries_str, _, methods, supers) = vtable_info(vt);
                    if !carries_str {
                        continue;
                    }
                    if fat_vtables_all.insert(vt) {
                        for m in methods {
                            if !is_bridged_std_op(m)
                                && !skip_exits.contains(m)
                                && by_name.get(m).is_some_and(|af| func_sig_may_carry_str(af))
                                && r_all.insert(m)
                            {
                                down_q.push_back(m);
                            }
                        }
                        for sv in supers {
                            vt_q.push_back(sv);
                        }
                    }
                }
            }
        }
        (r_all, fat_vtables_all)
    };

    let (r_all_pass1, fat_vtables_pass1) = run_downward(&BTreeSet::new());
    let mut exit_candidates: BTreeMap<&str, usize> = BTreeMap::new();
    for &f in &r_all_pass1 {
        let called_from_outside = callers_of
            .get(f)
            .is_some_and(|cs| cs.iter().any(|c| !r_all_pass1.contains(c)));
        if called_from_outside {
            if let Some(pidx) = exit_direct_str_param(f, &mut leaf_cache) {
                exit_candidates.insert(f, pidx);
            } else if str_prov_debug_level() >= 2
                && by_name.get(f).is_some_and(|af| af.func.blocks.len() >= 24)
            {
                let af = by_name[f];
                eprintln!(
                    "[str-prov.region] exit reject `{f}` (blks={}): r_up={} addr={} mut={} leaves={:?} ret_str={} sum={:?}",
                    af.func.blocks.len(),
                    r_up.contains(f),
                    address_taken.contains(f),
                    func_has_mut_str_param(af),
                    func_param_str_leaves_cached(af, &mut leaf_cache),
                    ty_may_carry_str(&af.interns.types, af.func.sig.result),
                    summaries.get(af.name.as_str()),
                );
            }
        }
    }
    let (r_all, fat_vtables_all, exit_str_params) = if exit_candidates.is_empty() {
        (r_all_pass1, fat_vtables_pass1, BTreeMap::new())
    } else {
        let skip_set: BTreeSet<&str> = exit_candidates.keys().copied().collect();
        let (r_all_2, fat_vtables_2) = run_downward(&skip_set);
        let mut live_exits: BTreeMap<JsName, usize> = BTreeMap::new();
        for (&f, &pidx) in &exit_candidates {
            let called_from_r = callers_of
                .get(f)
                .is_some_and(|cs| cs.iter().any(|c| r_all_2.contains(c)));
            if called_from_r && !r_all_2.contains(f) {
                live_exits.insert(by_name[f].name.clone(), pidx);
            }
        }
        (r_all_2, fat_vtables_2, live_exits)
    };

    // Step 3: Fail-closed soundness validation.
    if r_all.len() >= active_funcs.len() {
        return FatStrRegion::default();
    }
    for &f in &r_all {
        if is_root_or_exported(f) {
            if debug {
                eprintln!("[str-prov.region] fail-closed: exported/root `{f}` is in R");
            }
            return FatStrRegion::default();
        }
    }

    // Collect all functions that stay in `!R` (`bstr`), plus their vtables, statics, and bare
    // fn-ptrs. Crucially, any `f ∈ r_all \ r_up` called from `!R` becomes a `shared_clone` whose
    // original body stays in `!R` (`fat_str = false`), so its callees, vtables, statics, and
    // fn-ptrs are ALSO reachable in `!R` and must be closed transitively.
    let mut bstr_funcs: BTreeSet<&str> = BTreeSet::new();
    let mut bstr_q: VecDeque<&str> = VecDeque::new();
    for af in &active_funcs {
        if !r_all.contains(af.name.as_str()) && bstr_funcs.insert(af.name.as_str()) {
            bstr_q.push_back(af.name.as_str());
        }
    }
    let mut bstr_vtables: BTreeSet<&str> = BTreeSet::new();
    let mut bstr_vtable_methods: BTreeSet<&str> = BTreeSet::new();
    let mut bstr_statics: BTreeSet<&str> = BTreeSet::new();
    let mut bstr_fn_ptrs: BTreeSet<&str> = BTreeSet::new();
    let mut bstr_vt_q: VecDeque<&str> = VecDeque::new();
    let mut bstr_st_q: VecDeque<&str> = VecDeque::new();
    loop {
        let mut progressed = false;
        while let Some(cur) = bstr_q.pop_front() {
            progressed = true;
            if let Some(vts) = func_vtables.get(cur) {
                for &vt in vts {
                    if bstr_vtables.insert(vt) {
                        bstr_vt_q.push_back(vt);
                    }
                }
            }
            if let Some(sts) = func_statics.get(cur) {
                for &st in sts {
                    if bstr_statics.insert(st) {
                        bstr_st_q.push_back(st);
                    }
                }
            }
            if let Some(fps) = func_fn_ptrs.get(cur) {
                for &fp in fps {
                    bstr_fn_ptrs.insert(fp);
                    if r_all.contains(fp) && !r_up.contains(fp) && bstr_funcs.insert(fp) {
                        bstr_q.push_back(fp);
                    }
                }
            }
            if let Some(callees) = callees_of.get(cur) {
                for &callee in callees {
                    if r_all.contains(callee) && !r_up.contains(callee) && bstr_funcs.insert(callee)
                    {
                        bstr_q.push_back(callee);
                    }
                }
            }
        }
        while let Some(vt) = bstr_vt_q.pop_front() {
            progressed = true;
            let (_, _, methods, supers) = vtable_info(vt);
            for m in methods {
                bstr_vtable_methods.insert(m);
                if r_all.contains(m) && !r_up.contains(m) && bstr_funcs.insert(m) {
                    bstr_q.push_back(m);
                }
            }
            for sv in supers {
                if bstr_vtables.insert(sv) {
                    bstr_vt_q.push_back(sv);
                }
            }
        }
        while let Some(st) = bstr_st_q.pop_front() {
            progressed = true;
            let Some(st_item) = table.get(st) else {
                continue;
            };
            let Some((body, interns)) = st_item.jir.body().zip(st_item.jir.interns()) else {
                continue;
            };
            if let Some(static_body) = body.as_static() {
                let mut init_vts = BTreeSet::new();
                let mut init_sts = BTreeSet::new();
                let mut init_fps = BTreeSet::new();
                collect_const_region_refs(
                    &static_body.init,
                    interns,
                    &mut init_vts,
                    &mut init_sts,
                    &mut init_fps,
                );
                for vt in init_vts {
                    if let Some(&k) = all_vtable_names.get(vt) {
                        if bstr_vtables.insert(k) {
                            bstr_vt_q.push_back(k);
                        }
                    }
                }
                for sub_st in init_sts {
                    if let Some(&k) = all_static_names.get(sub_st) {
                        if bstr_statics.insert(k) {
                            bstr_st_q.push_back(k);
                        }
                    }
                }
                for fp in init_fps {
                    if let Some(af) = by_name.get(fp) {
                        let k = af.name.as_str();
                        bstr_fn_ptrs.insert(k);
                        if r_all.contains(k) && !r_up.contains(k) && bstr_funcs.insert(k) {
                            bstr_q.push_back(k);
                        }
                    }
                }
            }
        }
        if !progressed {
            break;
        }
    }

    // Check statics whose type carries `&str`: must not be shared between `R` and `!R`, and must
    // not reference uncloned vtables or shared `&str` statics in their own initializer.
    let mut fat_statics_set: BTreeSet<JsName> = BTreeSet::new();
    let mut static_q: VecDeque<&str> = VecDeque::new();
    for &f in &r_all {
        if let Some(sts) = func_statics.get(f) {
            for &st in sts {
                static_q.push_back(st);
            }
        }
    }
    let mut seen_fat_statics: BTreeSet<&str> = BTreeSet::new();
    while let Some(st) = static_q.pop_front() {
        if !seen_fat_statics.insert(st) {
            continue;
        }
        let Some((st_key, st_item)) = table.get_key_value(st) else {
            continue;
        };
        let Some((static_body, interns)) = st_item
            .jir
            .body()
            .and_then(Body::as_static)
            .zip(st_item.jir.interns())
        else {
            continue;
        };
        if !ty_may_carry_str(&interns.types, static_body.ty) {
            continue;
        }
        if bstr_statics.contains(st) {
            if debug {
                eprintln!("[str-prov.region] fail-closed: shared `&str` static `{st}`");
            }
            return FatStrRegion::default();
        }
        fat_statics_set.insert(st_key.clone());
        {
            let mut init_vts = BTreeSet::new();
            let mut init_sts = BTreeSet::new();
            let mut init_fps = BTreeSet::new();
            collect_const_region_refs(
                &static_body.init,
                interns,
                &mut init_vts,
                &mut init_sts,
                &mut init_fps,
            );
            for vt in init_vts {
                let (carries, _, _, _) = vtable_info(vt);
                if carries && !fat_vtables_all.contains(vt) {
                    if debug {
                        eprintln!(
                            "[str-prov.region] fail-closed: fat static `{st}` references vtable `{vt}`"
                        );
                    }
                    return FatStrRegion::default();
                }
            }
            for fp in init_fps {
                if let Some(af) = by_name.get(fp) {
                    if func_sig_may_carry_str(af) && !r_all.contains(af.name.as_str()) {
                        if debug {
                            eprintln!(
                                "[str-prov.region] fail-closed: fat static `{st}` references !R fn `{fp}`"
                            );
                        }
                        return FatStrRegion::default();
                    }
                }
            }
            for sub_st in init_sts {
                if let Some(&k) = all_static_names.get(sub_st) {
                    static_q.push_back(k);
                }
            }
        }
    }

    // Check bridged std ops: fail closed if any bridged op is address-taken in `!R` or `R`.
    for &fp in bstr_fn_ptrs.iter().chain(bstr_vtable_methods.iter()) {
        if is_bridged_std_op(fp) {
            if debug {
                eprintln!("[str-prov.region] fail-closed: bridged op `{fp}` addr-taken in !R");
            }
            return FatStrRegion::default();
        }
    }
    for &f in &r_all {
        if let Some(fps) = func_fn_ptrs.get(f) {
            for &fp in fps {
                if is_bridged_std_op(fp) {
                    if debug {
                        eprintln!(
                            "[str-prov.region] fail-closed: bridged op `{fp}` addr-taken in R"
                        );
                    }
                    return FatStrRegion::default();
                }
            }
        }
    }
    for &vt in &fat_vtables_all {
        let (_, has_unmanaged_str_method, methods, _) = vtable_info(vt);
        if has_unmanaged_str_method {
            if debug {
                eprintln!(
                    "[str-prov.region] fail-closed: unmanaged `&str` method in R vtable `{vt}`"
                );
            }
            return FatStrRegion::default();
        }
        for m in methods {
            if is_bridged_std_op(m) {
                if debug {
                    eprintln!("[str-prov.region] fail-closed: bridged op `{m}` in R vtable `{vt}`");
                }
                return FatStrRegion::default();
            }
        }
    }

    // Check already-committed `native_bodies` (e.g. `NativeMap` / `NativeBox`): they were emitted
    // against `fat_str = true`, so `!R` must never reference one whose signature carries `&str`.
    for af in &active_funcs {
        if !bstr_funcs.contains(af.name.as_str()) {
            continue;
        }
        let Some(rrefs) = func_repr_refs.get(af.name.as_str()) else {
            continue;
        };
        for &rname in rrefs {
            let carries = table
                .get(rname)
                .and_then(|item| {
                    item.jir
                        .body()
                        .and_then(Body::as_fn)
                        .zip(item.jir.interns())
                })
                .is_some_and(|(b, i)| {
                    ty_may_carry_str(&i.types, b.signature.result)
                        || b.signature
                            .arguments
                            .iter()
                            .any(|&a| ty_may_carry_str(&i.types, a))
                });
            if carries {
                if debug {
                    eprintln!(
                        "[str-prov.region] fail-closed: !R `{}` calls `&str`-carrying native body `{rname}`",
                        af.name.as_str()
                    );
                }
                return FatStrRegion::default();
            }
        }
    }

    // Classify every `f ∈ r_all`: `fat_only` vs `shared_clones`, and record `entry_str_params`.
    let mut fat_only: BTreeSet<JsName> = BTreeSet::new();
    let mut shared_clones: BTreeSet<JsName> = BTreeSet::new();
    let mut entry_str_params: BTreeMap<JsName, usize> = BTreeMap::new();

    for &f in &r_all {
        let af = by_name[f];
        let called_from_bstr = bstr_funcs.contains(f)
            || callers_of
                .get(f)
                .is_some_and(|cs| cs.iter().any(|c| bstr_funcs.contains(c)))
            || bstr_vtable_methods.contains(f)
            || bstr_fn_ptrs.contains(f);
        if r_up.contains(f) {
            if called_from_bstr {
                let Some(param_opt) = entry_direct_str_param(f, &mut leaf_cache) else {
                    if debug {
                        eprintln!(
                            "[str-prov.region] fail-closed: invalid entry `{f}` called from !R"
                        );
                    }
                    return FatStrRegion::default();
                };
                if let Some(pidx) = param_opt {
                    entry_str_params.insert(af.name.clone(), pidx);
                }
            }
            fat_only.insert(af.name.clone());
        } else if called_from_bstr {
            if native_bodies.contains_key(af.name) || !funcs.get(af.name).is_some_and(Result::is_ok)
            {
                if debug {
                    eprintln!("[str-prov.region] fail-closed: unclonable shared callee `{f}`");
                }
                return FatStrRegion::default();
            }
            shared_clones.insert(af.name.clone());
        } else {
            fat_only.insert(af.name.clone());
        }
    }

    // Guard clone budget to prevent pathological code bloat.
    if shared_clones.len() > 96 {
        if debug {
            eprintln!(
                "[str-prov.region] fail-closed: shared_clones={} exceeds budget",
                shared_clones.len()
            );
        }
        return FatStrRegion::default();
    }

    // Fail closed if any pre-committed `native_bodies` (e.g. `NativeBox` drop glue) directly
    // calls a `shared_clones` item whose `&str` ABI splits across `R` and `!R`.
    if !shared_clones.is_empty() {
        for (rname, body) in native_bodies {
            if native_body_mentions_any(&body.statements, &shared_clones) {
                if debug {
                    eprintln!(
                        "[str-prov.region] fail-closed: native body `{}` references shared clone",
                        rname.as_str()
                    );
                }
                return FatStrRegion::default();
            }
        }
    }

    let mut fat_only_vtables: BTreeSet<JsName> = BTreeSet::new();
    let mut shared_vtables: BTreeSet<JsName> = BTreeSet::new();
    for &vt in &fat_vtables_all {
        if let Some((vt_key, _)) = table.get_key_value(vt) {
            if bstr_vtables.contains(vt) {
                shared_vtables.insert(vt_key.clone());
            } else {
                fat_only_vtables.insert(vt_key.clone());
            }
        }
    }

    // Check that no `fat_only` function is inside a `!R` vtable or `!R` bare fn-ptr.
    for &m in bstr_vtable_methods.iter().chain(bstr_fn_ptrs.iter()) {
        if let Some(af) = by_name.get(m) {
            if fat_only.contains(af.name) {
                if debug {
                    eprintln!("[str-prov.region] fail-closed: fat_only `{m}` in !R vtable/fn-ptr");
                }
                return FatStrRegion::default();
            }
        }
    }

    if debug {
        eprintln!(
            "[str-prov.region] ENABLED: fat_only={} shared_clones={} bstr_funcs={} entry_adapters={} exit_adapters={} fat_vtables={} shared_vtables={} fat_statics={}",
            fat_only.len(),
            shared_clones.len(),
            active_funcs.len() - fat_only.len(),
            entry_str_params.len(),
            exit_str_params.len(),
            fat_only_vtables.len(),
            shared_vtables.len(),
            fat_statics_set.len(),
        );
        if str_prov_debug_level() >= 2 {
            for sc in &shared_clones {
                let blks = funcs
                    .get(sc)
                    .and_then(|r| r.as_ref().ok())
                    .map_or(0, |f| f.borrow().blocks.len());
                eprintln!(
                    "[str-prov.region]   shared_clone: {} ({blks} blocks)",
                    sc.as_str()
                );
            }
            for (ex, pidx) in &exit_str_params {
                let blks = funcs
                    .get(ex)
                    .and_then(|r| r.as_ref().ok())
                    .map_or(0, |f| f.borrow().blocks.len());
                eprintln!(
                    "[str-prov.region]   exit_adapter: {} (param {pidx}, {blks} blocks)",
                    ex.as_str()
                );
            }
        }
    }

    FatStrRegion::Active(Box::new(ActiveFatStrRegion {
        fat_only,
        shared_clones,
        entry_str_params,
        exit_str_params,
        fat_statics: fat_statics_set,
        fat_only_vtables,
        shared_vtables,
    }))
}
