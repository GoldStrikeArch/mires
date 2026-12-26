//! Phases 1 & 2: Structural discovery of Direct-DOM island runtime, root dispatch sites,
//! and internal registered component sites.

use std::collections::{BTreeMap, BTreeSet};

use mires_marker_abi::host::HostIntrinsic;
use mires_object::index_vec::IndexVec;
use mires_object::jir::semantic::{CallSemantic, ConstTree, HostPayload, ItemId};

use crate::item::{JsName, LinkItem};
use crate::jir::interns::Interns;
use crate::jir::repr::{Func, Op, OpKind, RBlockId, RCallee, RTerm, ValueId};
use crate::lower::js::host::ItemIndex;
use crate::opt::memo_slots::call_host_intrinsic;

use super::super::analysis::{match_react_element_objlit, ProgramReactFacts};
use super::super::callbacks::is_js_arg_prop_get;
use super::super::common::{
    build_defs_and_uses, const_u32_val, is_host_handle_like, is_jsx_element_creation_call,
    resolve_closure_fn_name,
};
use super::ir_util::{
    const_bool_val, is_unsupported_hook_call, peel_value, raw_block_text, static_str_peeled,
    supported_hook_method, unique_return_value,
};
use super::{
    DirectBodyCall, DiscoveredDispatch, DispatchRequest, FuncTable, IslandPluginSite,
    IslandRuntime, ProgramCtx, RegHelperEligibility, RegisteredComponentSite, RootCallSite,
    BROWSER_ONLY_MARKER_PROP, DISPATCH_MARKER_PROP, PLUGINS_MARKER_STR, PLUGIN_ARRAY_LEN,
};

// =================================================================================================
// Phase 1: Structural Runtime Discovery
// =================================================================================================

pub(super) fn discover_island_runtime(
    ctx: ProgramCtx<'_>,
    live: &BTreeSet<JsName>,
    facts: &ProgramReactFacts,
) -> Option<IslandRuntime> {
    let mut found = None;
    for name in live {
        let Some((func, interns)) = ctx.func_and_interns(name) else {
            continue;
        };
        if let Some(discovered) = match_dispatch_fn(func, interns, ctx.funcs) {
            found = Some((name.clone(), discovered));
            break;
        }
    }
    let (
        dispatch_fn,
        DiscoveredDispatch {
            run_pure: (run_pure_item, run_pure_name),
            run_hybrid: (run_hybrid_item, run_hybrid_name),
            rt: (rt_item, rt_name),
            browser_dom_only,
        },
    ) = found?;

    let register_component_raw = discover_register_component_raw(ctx.table, ctx.funcs, live);

    let mut roots = vec![
        dispatch_fn.clone(),
        run_pure_name.clone(),
        run_hybrid_name.clone(),
        rt_name.clone(),
    ];
    if let Some((ref reg, _)) = register_component_raw {
        roots.push(reg.clone());
    }
    let runtime_fns = collect_runtime_fns(ctx, facts, &roots);
    let plugins_site = discover_plugins_site(ctx.table, ctx.funcs, &runtime_fns);

    Some(IslandRuntime {
        dispatch_fn,
        run_pure_item,
        run_pure_name,
        run_hybrid_item,
        run_hybrid_name,
        rt_item,
        rt_name,
        register_component_raw,
        plugins_site,
        runtime_fns,
        browser_dom_only,
    })
}

fn discover_plugins_site(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &FuncTable,
    runtime_fns: &BTreeSet<JsName>,
) -> Option<IslandPluginSite> {
    for name in runtime_fns {
        let (Some(Ok(func)), Some(interns)) = (
            funcs.get(name),
            table.get(name).and_then(|it| it.jir.interns()),
        ) else {
            continue;
        };
        let du = build_defs_and_uses(func);
        for (bi, blk) in func.blocks.iter_enumerated() {
            for (oi, op) in blk.plain_ops.iter().enumerate() {
                if is_plugins_arrlit_op(op, func, interns, &du.defs) {
                    return Some(IslandPluginSite {
                        fn_name: name.clone(),
                        block: bi,
                        op_idx: oi,
                        is_invoke: false,
                    });
                }
            }
            if let Some(inv) = blk.invoke_op() {
                if is_plugins_arrlit_op(inv.as_op(), func, interns, &du.defs) {
                    return Some(IslandPluginSite {
                        fn_name: name.clone(),
                        block: bi,
                        op_idx: blk.plain_ops.len(),
                        is_invoke: true,
                    });
                }
            }
        }
    }
    None
}

pub(super) fn is_plugins_arrlit_op(
    op: &Op,
    func: &Func,
    interns: &Interns,
    defs: &IndexVec<ValueId, Option<(RBlockId, usize)>>,
) -> bool {
    if call_host_intrinsic(op, interns) != Some(HostIntrinsic::ArrLit) {
        return false;
    }
    let OpKind::Call { args, .. } = &op.kind else {
        return false;
    };
    args.len() == PLUGIN_ARRAY_LEN
        && static_str_peeled(func, interns, defs, args[0]).as_deref() == Some(PLUGINS_MARKER_STR)
}

fn match_dispatch_fn(
    func: &Func,
    interns: &Interns,
    funcs: &FuncTable,
) -> Option<DiscoveredDispatch> {
    let params = &func.blocks[RBlockId(0)].params;
    if params.len() != 3 {
        return None;
    }
    let has_marker_str = func.blocks.iter().any(|blk| {
        blk.all_ops().any(|op| match &op.kind {
            OpKind::Const(ConstTree::Str(sid)) => interns.str(*sid) == Some(DISPATCH_MARKER_PROP),
            OpKind::Const(ConstTree::Reference(inner)) => matches!(
                inner.as_ref(),
                ConstTree::Str(sid) if interns.str(*sid) == Some(DISPATCH_MARKER_PROP)
            ),
            _ => is_js_arg_prop_get(op, interns, DISPATCH_MARKER_PROP),
        })
    });
    if !has_marker_str {
        return None;
    }

    let du = build_defs_and_uses(func);
    let raw_props_param = params[0];
    let render_fn_param = params[1];
    let mode_param = params[2];

    for blk in &func.blocks {
        let RTerm::Switch { scrut, cases, .. } = &blk.term else {
            continue;
        };
        if peel_value(func, interns, &du.defs, *scrut) != mode_param {
            continue;
        }
        let case1 = cases
            .iter()
            .find(|c| c.value == 1)
            .map(|c| c.target.block)?;
        let case2 = cases
            .iter()
            .find(|c| c.value == 2)
            .map(|c| c.target.block)?;
        let case3 = cases
            .iter()
            .find(|c| c.value == 3)
            .map(|c| c.target.block)?;

        let run_pure = find_direct_2arg_call_in_arm(
            func,
            interns,
            &du.defs,
            case1,
            raw_props_param,
            render_fn_param,
            funcs,
        )?;
        let run_hybrid = find_direct_2arg_call_in_arm(
            func,
            interns,
            &du.defs,
            case2,
            raw_props_param,
            render_fn_param,
            funcs,
        )?;
        let rt = find_rt_call_in_marker_arm(func, interns, &du.defs, case3, funcs)?;

        if run_pure.1 == run_hybrid.1 {
            continue;
        }
        let browser_dom_only = cases.iter().any(|c| c.value == 4)
            && func_has_marker_prop(func, interns, &du.defs, BROWSER_ONLY_MARKER_PROP);
        return Some(DiscoveredDispatch {
            run_pure,
            run_hybrid,
            rt,
            browser_dom_only,
        });
    }
    None
}

fn func_has_marker_prop(
    func: &Func,
    interns: &Interns,
    defs: &IndexVec<ValueId, Option<(RBlockId, usize)>>,
    marker_prop: &str,
) -> bool {
    func.blocks.iter().any(|blk| {
        blk.all_ops().any(|op| match &op.kind {
            OpKind::Const(ConstTree::Str(sid)) => interns.str(*sid) == Some(marker_prop),
            OpKind::Const(ConstTree::Reference(inner)) => matches!(
                inner.as_ref(),
                ConstTree::Str(sid) if interns.str(*sid) == Some(marker_prop)
            ),
            OpKind::Call { args, .. }
                if call_host_intrinsic(op, interns) == Some(HostIntrinsic::PropGet)
                    && args.len() == 2 =>
            {
                static_str_peeled(func, interns, defs, args[1]).as_deref() == Some(marker_prop)
            }
            _ => is_js_arg_prop_get(op, interns, marker_prop),
        })
    })
}

fn find_direct_2arg_call_in_arm(
    func: &Func,
    interns: &Interns,
    defs: &IndexVec<ValueId, Option<(RBlockId, usize)>>,
    start: RBlockId,
    expected_arg0: ValueId,
    expected_arg1: ValueId,
    funcs: &FuncTable,
) -> Option<(ItemId, JsName)> {
    let mut cur = start;
    let mut seen = BTreeSet::new();
    let mut fallback: Option<(ItemId, JsName)> = None;

    for _ in 0..8 {
        if !seen.insert(cur) {
            break;
        }
        let blk = &func.blocks[cur];
        for op in blk.all_ops() {
            if let OpKind::Call {
                callee: RCallee::Direct { item, link_name },
                args,
                semantic: CallSemantic::Ordinary,
                ..
            } = &op.kind
            {
                if args.len() == 2 {
                    let Some(cname) = interns.str(*link_name) else {
                        continue;
                    };
                    let js_name = JsName::new(cname.to_owned());
                    let resolved_item = funcs
                        .get(&js_name)
                        .and_then(|r| r.as_ref().ok())
                        .map_or(*item, |f| f.item);
                    let a0 = peel_value(func, interns, defs, args[0]);
                    let a1 = peel_value(func, interns, defs, args[1]);
                    if a0 == expected_arg0 && a1 == expected_arg1 {
                        return Some((resolved_item, js_name));
                    }
                    if fallback.is_none() {
                        fallback = Some((resolved_item, js_name));
                    }
                }
            }
        }
        match &blk.term {
            RTerm::Goto(t) => cur = t.block,
            RTerm::Invoke { normal, .. } => cur = normal.block,
            _ => break,
        }
    }
    fallback
}

fn find_rt_call_in_marker_arm(
    func: &Func,
    interns: &Interns,
    defs: &IndexVec<ValueId, Option<(RBlockId, usize)>>,
    start: RBlockId,
    funcs: &FuncTable,
) -> Option<(ItemId, JsName)> {
    let mut work = vec![start];
    let mut seen = BTreeSet::from([start]);
    while let Some(bi) = work.pop() {
        let blk = &func.blocks[bi];
        for op in blk.all_ops() {
            let obj_val = if call_host_intrinsic(op, interns) == Some(HostIntrinsic::PropGet) {
                if let OpKind::Call { args, .. } = &op.kind {
                    if args.len() == 2
                        && static_str_peeled(func, interns, defs, args[1]).as_deref()
                            == Some(DISPATCH_MARKER_PROP)
                    {
                        Some(args[0])
                    } else {
                        None
                    }
                } else {
                    None
                }
            } else if is_js_arg_prop_get(op, interns, DISPATCH_MARKER_PROP) {
                if let OpKind::Call { args, .. } = &op.kind {
                    args.first().copied()
                } else {
                    None
                }
            } else {
                None
            };
            if let Some(obj) = obj_val {
                let root_obj = peel_value(func, interns, defs, obj);
                if let Some((def_bi, def_oi)) = defs[root_obj] {
                    if let Some(Op {
                        kind:
                            OpKind::Call {
                                callee: RCallee::Direct { item, link_name },
                                semantic: CallSemantic::Ordinary,
                                ..
                            },
                        ..
                    }) = func.blocks[def_bi].op(def_oi)
                    {
                        let cname = interns.str(*link_name)?;
                        let js_name = JsName::new(cname.to_owned());
                        let resolved_item = funcs
                            .get(&js_name)
                            .and_then(|r| r.as_ref().ok())
                            .map_or(*item, |f| f.item);
                        return Some((resolved_item, js_name));
                    }
                }
            }
        }
        blk.term.for_each_succ(|s| {
            if seen.insert(s) {
                work.push(s);
            }
        });
    }
    None
}

fn discover_register_component_raw(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &FuncTable,
    live: &BTreeSet<JsName>,
) -> Option<(JsName, bool)> {
    for name in live {
        let (Some(Ok(func)), Some(interns)) = (
            funcs.get(name),
            table.get(name).and_then(|it| it.jir.interns()),
        ) else {
            continue;
        };
        let param_len = func.blocks[RBlockId(0)].params.len();
        if param_len != 4 && param_len != 3 {
            continue;
        }
        let mut saw_display_name = false;
        let mut saw_refresh_reg = false;
        let mut check_str = |s: &str| {
            if s.contains("displayName") {
                saw_display_name = true;
            }
            if s.contains("__miresRefreshRegister") {
                saw_refresh_reg = true;
            }
        };
        for blk in &func.blocks {
            for op in blk.all_ops() {
                match &op.kind {
                    OpKind::Call { semantic, .. } => {
                        if let Some(HostPayload::Block(bytes_id)) = semantic.host_payload() {
                            if let Some(text) = raw_block_text(interns, *bytes_id) {
                                check_str(&text);
                            }
                        }
                    }
                    OpKind::Const(ConstTree::Str(sid)) => {
                        if let Some(s) = interns.str(*sid) {
                            check_str(s);
                        }
                    }
                    OpKind::Const(ConstTree::Reference(inner)) => {
                        if let ConstTree::Str(sid) = inner.as_ref() {
                            if let Some(s) = interns.str(*sid) {
                                check_str(s);
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        if saw_display_name && saw_refresh_reg {
            return Some((name.clone(), param_len == 4));
        }
    }
    None
}

fn collect_runtime_fns(
    ctx: ProgramCtx<'_>,
    facts: &ProgramReactFacts,
    roots: &[JsName],
) -> BTreeSet<JsName> {
    let mut visited: BTreeSet<JsName> = roots.iter().cloned().collect();
    let mut work: Vec<JsName> = visited.iter().cloned().collect();

    while let Some(cur) = work.pop() {
        if let Some(callees) = facts.graph.callees.get(&cur) {
            for c in callees {
                if visited.insert(c.clone()) {
                    work.push(c.clone());
                }
            }
        }
        let Some((func, interns)) = ctx.func_and_interns(&cur) else {
            continue;
        };
        for blk in &func.blocks {
            for op in blk.all_ops() {
                if let Some(intr) = call_host_intrinsic(op, interns) {
                    if let OpKind::Call { args, .. } = &op.kind {
                        if matches!(
                            intr,
                            HostIntrinsic::Once
                                | HostIntrinsic::Init
                                | HostIntrinsic::Callback0
                                | HostIntrinsic::Callback1
                                | HostIntrinsic::Callback2
                                | HostIntrinsic::Callback3
                                | HostIntrinsic::Callback4
                                | HostIntrinsic::CallbackMut
                                | HostIntrinsic::CallbackOnce
                                | HostIntrinsic::CallbackDisposable
                                | HostIntrinsic::CallbackScoped
                                | HostIntrinsic::CallbackScopedMut
                                | HostIntrinsic::CallbackScopedOnce
                                | HostIntrinsic::BoxRef
                                | HostIntrinsic::BoxMut
                                | HostIntrinsic::Try
                                | HostIntrinsic::Settled
                                | HostIntrinsic::Task
                        ) {
                            for &arg in args {
                                if let Some(cfn) =
                                    resolve_closure_fn_name(func.values[arg].ty, interns, ctx.items)
                                {
                                    if visited.insert(cfn.clone()) {
                                        work.push(cfn);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    visited
}

// =================================================================================================
// Phase 2: Discover Root Call Sites & Internal Component Registrations
// =================================================================================================

/// Discovers `register_component_raw` and any thin wrappers (e.g. `register_component<P>`,
/// `register_component_react<P>`, `register_component_with_ssr<P>`,
/// `register_component_react_with_ssr<P>`) that forward parameter 0 to it and tracks whether each
/// wrapper permits Direct-DOM child lowering (`_dom_eligible: bool`, failing closed to `false`).
pub(in super::super) fn discover_standalone_registered_components(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &FuncTable,
    live: &BTreeSet<JsName>,
    items: &ItemIndex,
) -> Vec<(JsName, Option<String>)> {
    discover_standalone_registered_components_with_callers(table, funcs, live, items).0
}

pub(in super::super) fn discover_standalone_registered_components_with_callers(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &FuncTable,
    live: &BTreeSet<JsName>,
    items: &ItemIndex,
) -> (Vec<(JsName, Option<String>)>, BTreeSet<JsName>) {
    let Some(raw_reg) = discover_register_component_raw(table, funcs, live) else {
        return (Vec::new(), BTreeSet::new());
    };
    let skip_fns = BTreeSet::from([raw_reg.0.clone()]);
    let reg_helpers = discover_reg_helpers(table, funcs, live, Some(&raw_reg), &skip_fns);
    let ctx = ProgramCtx {
        table,
        funcs,
        items,
    };
    let sites = discover_registered_components(ctx, live, &skip_fns, &reg_helpers);
    let mut callers = BTreeSet::new();
    let mut pairs = Vec::with_capacity(sites.len());
    for s in sites {
        callers.insert(s.reg_caller);
        pairs.push((s.comp_body, s.display_name));
    }
    (pairs, callers)
}

pub(super) fn discover_reg_helpers(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &FuncTable,
    live: &BTreeSet<JsName>,
    register_component_raw: Option<&(JsName, bool)>,
    skip_fns: &BTreeSet<JsName>,
) -> BTreeMap<JsName, RegHelperEligibility> {
    let Some((raw_reg, has_dom_eligible_param)) = register_component_raw else {
        return BTreeMap::new();
    };
    let raw_elig = if *has_dom_eligible_param {
        RegHelperEligibility::FromArg3
    } else {
        RegHelperEligibility::Fixed(true)
    };
    let mut helpers = BTreeMap::from([(raw_reg.clone(), raw_elig)]);
    for _ in 0..4 {
        let mut changed = false;
        for name in live {
            if helpers.contains_key(name) || skip_fns.contains(name) {
                continue;
            }
            let (Some(Ok(func)), Some(interns)) = (
                funcs.get(name),
                table.get(name).and_then(|it| it.jir.interns()),
            ) else {
                continue;
            };
            let params = &func.blocks[RBlockId(0)].params;
            let Some(&p0) = params.first() else {
                continue;
            };
            let calls_helper = func.blocks.iter().any(|blk| {
                blk.all_ops().any(|op| {
                    matches!(
                        &op.kind,
                        OpKind::Call {
                            callee: RCallee::Direct { link_name, .. },
                            semantic: CallSemantic::Ordinary,
                            ..
                        } if interns.str(*link_name).is_some_and(|s| helpers.contains_key(s))
                    )
                })
            });
            if !calls_helper {
                continue;
            }
            let du = build_defs_and_uses(func);
            let mut inferred: Option<RegHelperEligibility> = None;
            for blk in &func.blocks {
                for op in blk.all_ops() {
                    let OpKind::Call {
                        callee: RCallee::Direct { link_name, .. },
                        args,
                        semantic: CallSemantic::Ordinary,
                        ..
                    } = &op.kind
                    else {
                        continue;
                    };
                    let Some(cname) = interns.str(*link_name) else {
                        continue;
                    };
                    let Some(&callee_elig) = helpers.get(cname) else {
                        continue;
                    };
                    if !args
                        .first()
                        .is_some_and(|&a0| peel_value(func, interns, &du.defs, a0) == p0)
                    {
                        continue;
                    }
                    let call_elig = match callee_elig {
                        RegHelperEligibility::Fixed(b) => RegHelperEligibility::Fixed(b),
                        RegHelperEligibility::FromArg3 => {
                            if let Some(&a3) = args.get(3) {
                                if let Some(b) = const_bool_val(func, &interns.types, &du.defs, a3)
                                {
                                    RegHelperEligibility::Fixed(b)
                                } else if params.get(3).is_some_and(|&p3| {
                                    peel_value(func, interns, &du.defs, a3) == p3
                                }) {
                                    RegHelperEligibility::FromArg3
                                } else {
                                    RegHelperEligibility::Fixed(false)
                                }
                            } else {
                                RegHelperEligibility::Fixed(false)
                            }
                        }
                    };
                    inferred = Some(match inferred {
                        None => call_elig,
                        Some(prev) if prev == call_elig => prev,
                        Some(_) => RegHelperEligibility::Fixed(false),
                    });
                }
            }
            if let Some(elig) = inferred {
                helpers.insert(name.clone(), elig);
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    helpers
}

pub(super) fn discover_registered_components(
    ctx: ProgramCtx<'_>,
    live: &BTreeSet<JsName>,
    skip_fns: &BTreeSet<JsName>,
    reg_helpers: &BTreeMap<JsName, RegHelperEligibility>,
) -> Vec<RegisteredComponentSite> {
    if reg_helpers.is_empty() {
        return Vec::new();
    }
    let mut sites = Vec::new();
    for name in live {
        if skip_fns.contains(name) || reg_helpers.contains_key(name) {
            continue;
        }
        let Some((func, interns)) = ctx.func_and_interns(name) else {
            continue;
        };
        let calls_reg = func.blocks.iter().any(|blk| {
            blk.all_ops().any(|op| {
                matches!(
                    &op.kind,
                    OpKind::Call {
                        callee: RCallee::Direct { link_name, .. },
                        semantic: CallSemantic::Ordinary,
                        ..
                    } if interns.str(*link_name).is_some_and(|s| reg_helpers.contains_key(s))
                )
            })
        });
        if !calls_reg {
            continue;
        }
        let du = build_defs_and_uses(func);
        for (bi, blk) in func.blocks.iter_enumerated() {
            for (oi, op) in blk.plain_ops.iter().enumerate() {
                if let Some((comp_body, display_name, force_react)) =
                    match_reg_call(op, func, interns, &du.defs, ctx.items, reg_helpers)
                {
                    sites.push(RegisteredComponentSite {
                        reg_caller: name.clone(),
                        block: bi,
                        op_idx: oi,
                        is_invoke: false,
                        result_val: op.result,
                        comp_body,
                        display_name,
                        force_react,
                    });
                }
            }
            if let Some(inv) = blk.invoke_op() {
                if let Some((comp_body, display_name, force_react)) =
                    match_reg_call(inv.as_op(), func, interns, &du.defs, ctx.items, reg_helpers)
                {
                    sites.push(RegisteredComponentSite {
                        reg_caller: name.clone(),
                        block: bi,
                        op_idx: blk.plain_ops.len(),
                        is_invoke: true,
                        result_val: inv.result(),
                        comp_body,
                        display_name,
                        force_react,
                    });
                }
            }
        }
    }
    sites
}

fn match_reg_call(
    op: &Op,
    func: &Func,
    interns: &Interns,
    defs: &IndexVec<ValueId, Option<(RBlockId, usize)>>,
    items: &ItemIndex,
    reg_helpers: &BTreeMap<JsName, RegHelperEligibility>,
) -> Option<(JsName, Option<String>, bool)> {
    let OpKind::Call {
        callee: RCallee::Direct { link_name, .. },
        args,
        semantic: CallSemantic::Ordinary,
        ..
    } = &op.kind
    else {
        return None;
    };
    let cname = interns.str(*link_name)?;
    let &elig = reg_helpers.get(cname)?;
    let &fn_arg = args.first()?;
    let peeled = peel_value(func, interns, defs, fn_arg);
    let (def_bi, def_oi) = defs[peeled]?;
    let def_op = func.blocks[def_bi].op(def_oi)?;
    if call_host_intrinsic(def_op, interns) != Some(HostIntrinsic::Callback1) {
        return None;
    }
    let OpKind::Call { args: cb_args, .. } = &def_op.kind else {
        return None;
    };
    let &clos_val = cb_args.first()?;
    let comp_body = resolve_closure_fn_name(func.values[clos_val].ty, interns, items)?;
    let display_name = args
        .iter()
        .skip(1)
        .find_map(|&a| static_str_peeled(func, interns, defs, a))
        .filter(|s| !s.is_empty());
    let dom_eligible = match elig {
        RegHelperEligibility::Fixed(b) => b,
        RegHelperEligibility::FromArg3 => args
            .get(3)
            .and_then(|&a3| const_bool_val(func, &interns.types, defs, a3))
            .unwrap_or(false),
    };
    Some((comp_body, display_name, !dom_eligible))
}

struct DispatchCallerCtx<'a> {
    caller: &'a JsName,
    func: &'a Func,
    interns: &'a Interns,
    defs: &'a IndexVec<ValueId, Option<(RBlockId, usize)>>,
    prog: ProgramCtx<'a>,
    runtime: &'a IslandRuntime,
}

pub(super) fn discover_root_call_sites(
    ctx: ProgramCtx<'_>,
    live: &BTreeSet<JsName>,
    runtime: &IslandRuntime,
) -> Vec<RootCallSite> {
    let mut sites = Vec::new();
    for caller in live {
        if runtime.runtime_fns.contains(caller) {
            continue;
        }
        let Some((func, interns)) = ctx.func_and_interns(caller) else {
            continue;
        };
        let calls_dispatch = func.blocks.iter().any(|blk| {
            blk.all_ops().any(|op| {
                matches!(
                    &op.kind,
                    OpKind::Call {
                        callee: RCallee::Direct { link_name, .. },
                        semantic: CallSemantic::Ordinary,
                        ..
                    } if interns.str(*link_name) == Some(runtime.dispatch_fn.as_str())
                )
            })
        });
        if !calls_dispatch {
            continue;
        }
        let du = build_defs_and_uses(func);
        let dctx = DispatchCallerCtx {
            caller,
            func,
            interns,
            defs: &du.defs,
            prog: ctx,
            runtime,
        };
        for (bi, blk) in func.blocks.iter_enumerated() {
            for (oi, op) in blk.plain_ops.iter().enumerate() {
                if let Some(site) = match_dispatch_call_site(&dctx, bi, oi, false, op) {
                    sites.push(site);
                }
            }
            if let Some(inv) = blk.invoke_op() {
                if let Some(site) =
                    match_dispatch_call_site(&dctx, bi, blk.plain_ops.len(), true, inv.as_op())
                {
                    sites.push(site);
                }
            }
        }
    }
    sites
}

fn match_dispatch_call_site(
    dctx: &DispatchCallerCtx<'_>,
    block: RBlockId,
    op_idx: usize,
    is_invoke: bool,
    op: &Op,
) -> Option<RootCallSite> {
    let OpKind::Call {
        callee: RCallee::Direct { link_name, .. },
        args,
        semantic: CallSemantic::Ordinary,
        ..
    } = &op.kind
    else {
        return None;
    };
    if dctx.interns.str(*link_name) != Some(dctx.runtime.dispatch_fn.as_str()) {
        return None;
    }
    if args.len() != 3 {
        return None;
    }
    let request = match const_u32_val(dctx.func, &dctx.interns.types, dctx.defs, args[2]) {
        Some(0) => DispatchRequest::Auto,
        Some(5) => DispatchRequest::ForceReact,
        _ => return None,
    };
    let (cb_fn_name, body_name, direct_call) =
        trace_body_fn(dctx.prog, dctx.func, dctx.interns, dctx.defs, args[1], 0)?;

    // Check caller result type compatibility for direct VdomOnly rewrite.
    let direct_call = match direct_call {
        DirectBodyCall::Fallback => DirectBodyCall::Fallback,
        other => {
            let res_ok = op
                .result
                .is_none_or(|r| is_host_handle_like(&dctx.interns.types, dctx.func.values[r].ty));
            if res_ok {
                other
            } else {
                DirectBodyCall::Fallback
            }
        }
    };

    Some(RootCallSite {
        caller: dctx.caller.clone(),
        block,
        op_idx,
        is_invoke,
        body_name,
        cb_fn_name,
        direct_call,
        request,
    })
}

fn trace_body_fn(
    ctx: ProgramCtx<'_>,
    func: &Func,
    interns: &Interns,
    defs: &IndexVec<ValueId, Option<(RBlockId, usize)>>,
    val: ValueId,
    depth: u8,
) -> Option<(JsName, JsName, DirectBodyCall)> {
    if depth >= 4 {
        return None;
    }
    let peeled = peel_value(func, interns, defs, val);
    let (def_bi, def_oi) = defs[peeled]?;
    let def_op = func.blocks[def_bi].op(def_oi)?;
    match call_host_intrinsic(def_op, interns) {
        Some(HostIntrinsic::Once | HostIntrinsic::Init) => {
            let OpKind::Call { args, .. } = &def_op.kind else {
                return None;
            };
            let once_fn =
                resolve_closure_fn_name(func.values[*args.first()?].ty, interns, ctx.items)?;
            let (of, oi) = ctx.func_and_interns(&once_fn)?;
            let ret_v = unique_return_value(of)?;
            let odu = build_defs_and_uses(of);
            trace_body_fn(ctx, of, oi, &odu.defs, ret_v, depth + 1)
        }
        Some(HostIntrinsic::Callback1) => {
            let OpKind::Call { args, .. } = &def_op.kind else {
                return None;
            };
            let cb_fn_name =
                resolve_closure_fn_name(func.values[*args.first()?].ty, interns, ctx.items)?;
            let (body_name, direct_call) =
                unwrap_forwarding_body(&cb_fn_name, ctx.table, ctx.funcs);
            Some((cb_fn_name, body_name, direct_call))
        }
        _ => {
            // Follow zero-arg helper getters returning the Once/Callback1 handle.
            let OpKind::Call {
                callee: RCallee::Direct { link_name, .. },
                args,
                semantic: CallSemantic::Ordinary,
                ..
            } = &def_op.kind
            else {
                return None;
            };
            if !args.is_empty() {
                return None;
            }
            let helper_name = JsName::new(interns.str(*link_name)?.to_owned());
            let (hf, hi) = ctx.func_and_interns(&helper_name)?;
            let ret_v = unique_return_value(hf)?;
            let hdu = build_defs_and_uses(hf);
            trace_body_fn(ctx, hf, hi, &hdu.defs, ret_v, depth + 1)
        }
    }
}

/// If `cb_fn_name` is a thin forwarding closure simply delegating to a direct component body
/// function `body_name(raw_props)` or `body_name()`, unwraps to `body_name` and classifies how
/// `VdomOnly` can directly call it.
fn unwrap_forwarding_body(
    cb_fn_name: &JsName,
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &FuncTable,
) -> (JsName, DirectBodyCall) {
    let (Some(Ok(cb_func)), Some(cb_interns)) = (
        funcs.get(cb_fn_name),
        table.get(cb_fn_name).and_then(|it| it.jir.interns()),
    ) else {
        return (cb_fn_name.clone(), DirectBodyCall::Fallback);
    };

    let du = build_defs_and_uses(cb_func);
    let mut ordinary_calls = 0usize;
    let mut has_hook_or_jsx = false;
    for blk in &cb_func.blocks {
        for op in blk.all_ops() {
            if supported_hook_method(op, cb_interns).is_some()
                || is_unsupported_hook_call(op, cb_interns)
                || is_jsx_element_creation_call(op, cb_interns)
                || match_react_element_objlit(op, cb_func, cb_interns, &du.defs).is_some()
            {
                has_hook_or_jsx = true;
            }
            if matches!(
                op.kind,
                OpKind::Call {
                    semantic: CallSemantic::Ordinary,
                    ..
                }
            ) {
                ordinary_calls += 1;
            }
        }
    }

    if !has_hook_or_jsx && ordinary_calls == 1 {
        if let Some(ret_v) = unique_return_value(cb_func) {
            let ret_root = peel_value(cb_func, cb_interns, &du.defs, ret_v);
            if let Some((bi, oi)) = du.defs[ret_root] {
                if let Some(Op {
                    kind:
                        OpKind::Call {
                            callee: RCallee::Direct { link_name, .. },
                            args,
                            semantic: CallSemantic::Ordinary,
                            ..
                        },
                    ..
                }) = cb_func.blocks[bi].op(oi)
                {
                    if let Some(cname) = cb_interns.str(*link_name) {
                        let inner_name = JsName::new(cname.to_owned());
                        let last_param = cb_func.blocks[RBlockId(0)].params.last().copied();
                        let forwards_raw = args.len() == 1
                            && last_param.is_some_and(|lp| {
                                peel_value(cb_func, cb_interns, &du.defs, args[0]) == lp
                            });
                        if (args.is_empty() || forwards_raw) && funcs.contains_key(&inner_name) {
                            let direct = direct_body_call_for(&inner_name, table, funcs);
                            return (inner_name, direct);
                        }
                    }
                }
            }
        }
    }

    let direct = direct_body_call_for(cb_fn_name, table, funcs);
    (cb_fn_name.clone(), direct)
}

fn direct_body_call_for(
    body_name: &JsName,
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &FuncTable,
) -> DirectBodyCall {
    let (Some(Ok(bf)), Some(bi)) = (
        funcs.get(body_name),
        table.get(body_name).and_then(|it| it.jir.interns()),
    ) else {
        return DirectBodyCall::Fallback;
    };
    if !is_host_handle_like(&bi.types, bf.sig.result) {
        return DirectBodyCall::Fallback;
    }
    let params = &bf.blocks[RBlockId(0)].params;
    match params.as_slice() {
        [] => DirectBodyCall::ZeroArg(bf.item, body_name.clone()),
        [p0] if is_host_handle_like(&bi.types, bf.values[*p0].ty) => {
            DirectBodyCall::OneArgRawProps(bf.item, body_name.clone())
        }
        _ => DirectBodyCall::Fallback,
    }
}
